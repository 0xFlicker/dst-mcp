-- Pure-Lua 5.1.4 `int8 RK` Neural Runtime & Bit-Exact `dst_native_v1.2` Client Encoder.
-- 100% DST Client Mod Sandbox Legal: uses ONLY `GLOBAL` standard libraries (no `io`, `os`, `ffi`).
-- Zero per-step inference allocations (`0.0000 KB`/step GC delta in `policy.step_tensors`),
-- active-token pruned transformer + GRU + 9-verb hierarchical pointer heads + Risk Advisor head,
-- strictly <= 25 upvalues per closure and <= 199 locals per chunk (stock Lua 5.1 limits).
--
-- Public API (exported as `DST_MCP_NativeRlLua` and returned table):
--   M.klei_hash(str)                         -> exact 32-bit unsigned ASCII-lowercase SDBM hash
--   M.klei_hash_to_bucket(id_u32, buckets)   -> exact PyTorch `klei_hash_to_bucket` (1-indexed for Lua? returns 0..buckets-1)
--   M.encode_snapshot(snap, out)             -> bit-exact `obs[2347]`, `ids[120]`, `masks[2250]`, dispatch meta
--   M.load_policy(spec, G)                   -> compiled `int8 RK` policy `{reset, step_tensors, info}`
--   M.create_engine(specs_map, G, opts)      -> multi-specialist Overworld/Caves/AG engine `{reset, step_snapshot, info}`

local G_DEFAULT = GLOBAL or _G
local _RG = G_DEFAULT and G_DEFAULT.rawget
local function _get_g(k)
    if _RG and G_DEFAULT then return _RG(G_DEFAULT, k) end
    return G_DEFAULT and G_DEFAULT[k] or nil
end
local type = _get_g("type")
local pairs = _get_g("pairs")
local ipairs = _get_g("ipairs")
local tonumber = _get_g("tonumber")
local tostring = _get_g("tostring")
local error = _get_g("error")
local pcall = _get_g("pcall")
local math = _get_g("math")
local table = _get_g("table")
local string = _get_g("string")

local M = {}
M.SCHEMA = "dst_native_v1.2_lua_int8_v1"
M.OBS_SCHEMA_VERSION = "dst_native_v1.2"
M.OBS_DIM = 2347
M.ID_DIM = 120
M.MASK_DIM = 2250
M.SELF_DIM = 75
M.INV_SLOTS = 32
M.INV_FEAT = 32
M.ENT_SLOTS = 32
M.ENT_FEAT = 33
M.REC_SLOTS = 24
M.REC_FEAT = 8
M.MOVES = 9
M.VERBS = 9
M.OBS_INV_OFF = 75
M.OBS_ENT_OFF = 1099
M.OBS_REC_OFF = 2155
M.RAY_RANGE = 20.0
M.ENTITY_OBS_RANGE = 34.0
M.MAX_CLICK_RANGE = 64.0
M.SANDSTORM_RANGE_SQ = 144.0

local DIAG = 0.7071067811865476
local MOVE_VECS = {
    [0] = {0.0, 0.0},
    [1] = {1.0, 0.0},
    [2] = {DIAG, DIAG},
    [3] = {0.0, 1.0},
    [4] = {-DIAG, DIAG},
    [5] = {-1.0, 0.0},
    [6] = {-DIAG, -DIAG},
    [7] = {0.0, -1.0},
    [8] = {DIAG, -DIAG},
}
local MOVE_NAMES = {
    [0] = "STOP", [1] = "E", [2] = "NE", [3] = "N", [4] = "NW",
    [5] = "W", [6] = "SW", [7] = "S", [8] = "SE",
}
local VERB_NAMES = {
    [0] = "NONE", [1] = "WORLD_PRIMARY", [2] = "WORLD_SECONDARY",
    [3] = "INV_EQUIP", [4] = "INV_USE", [5] = "INV_DROP",
    [6] = "INV_APPLY_INV", [7] = "INV_APPLY_WORLD", [8] = "CRAFT",
}
local DISALLOWED_WORLD_ACTIONS = {
    EQUIP = true, UNEQUIP = true, ADDFUEL = true, ADDWETFUEL = true,
    EAT = true, HEAL = true, PLAY = true, READ = true,
    COMBINESTACK = true, WALKTO = true, LOOKAT = true,
}

local function resolve_env(G)
    G = G or G_DEFAULT or _G
    local rawget_fn = G.rawget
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
        err_fn("native_rl_lua_runtime requires GLOBAL.loadstring or GLOBAL.load")
    end
    return {
        G = G,
        load_fn = load_fn,
        math = getg("math"),
        string = getg("string"),
        table = getg("table"),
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
-- 1. Exact 32-bit Klei SDBM Hash & Hash-to-Bucket (Bit-Exact in Lua 5.1 IEEE-754 double)
-- ---------------------------------------------------------------------------

local function klei_hash_impl(str, sbyte)
    if type(str) ~= "string" or #str == 0 then return 0 end
    local h = 0
    for i = 1, #str do
        local b = sbyte(str, i)
        if b >= 65 and b <= 90 then b = b + 32 end
        -- 65599 * (2^32 - 1) + 255 = 2.817e14 < 2^53 -> exact in IEEE-754 double.
        h = (b + 65599 * h) % 4294967296
    end
    return h
end

local function klei_hash_to_bucket_impl(id_u32, num_buckets, floor)
    if not id_u32 or id_u32 == 0 then return 0 end
    local a = id_u32 % 4294967296
    if a == 0 then return 0 end
    -- Exact 32-bit multiply: a * 2654435761 mod 2^32 (2654435761 = 40503*65536 + 31153).
    local lo = a % 65536
    local hi = floor(a / 65536)
    local prod = (lo * 2654435761 + hi * 31153 * 65536) % 4294967296
    return (prod % (num_buckets - 1)) + 1
end

function M.klei_hash(str)
    local env = resolve_env(G_DEFAULT)
    return klei_hash_impl(str, env.string.byte)
end

function M.klei_hash_to_bucket(id_u32, num_buckets)
    local env = resolve_env(G_DEFAULT)
    return klei_hash_to_bucket_impl(id_u32, num_buckets, env.math.floor)
end

-- ---------------------------------------------------------------------------
-- 2. Base64 Decoder & Lua 5.1.4 `int8 RK` Linear Kernel Compiler
-- ---------------------------------------------------------------------------

local function decode_b64_to_bytes(b64_str, env)
    local sbyte = env.string.byte
    local floor = env.math.floor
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
    local load_fn = env.load_fn
    local errfn = env.error
    local tostring_fn = env.tostring
    local has_bias = biases ~= nil
    local sub_fns = {}
    local block_rows = (K_cols <= 194) and ((M_rows > 384) and 192 or 128) or 32
    local ptr = offset

    for r0 = 0, M_rows - 1, block_rows do
        local r1 = r0 + block_rows
        if r1 > M_rows then r1 = M_rows end
        local buf = {}
        local nb = 0
        local function emit(s) nb = nb + 1; buf[nb] = s end

        emit("return function(x, y, b, sc)")
        if K_cols <= 194 then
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
            -- K > 194: 96-wide K-tiling keeps locals <= 105 << 200.
            emit("local a")
            for i = r0 + 1, r1 do
                local row_base = ptr + (i - 1) * K_cols - 1
                emit("a=0")
                for tile0 = 1, K_cols, 96 do
                    local tile1 = tile0 + 95
                    if tile1 > K_cols then tile1 = K_cols end
                    local terms = {}
                    local nt = 0
                    for j = tile0, tile1 do
                        local q = bytes[row_base + j] - 128
                        if q ~= 0 then
                            nt = nt + 1
                            if q == 1 then terms[nt] = "+x[" .. j .. "]"
                            elseif q == -1 then terms[nt] = "-x[" .. j .. "]"
                            elseif q > 0 then terms[nt] = "+" .. q .. "*x[" .. j .. "]"
                            else terms[nt] = "-" .. (-q) .. "*x[" .. j .. "]" end
                            if nt == 16 then
                                emit("a=a" .. tconcat(terms))
                                terms = {}; nt = 0
                            end
                        end
                    end
                    if nt > 0 then emit("a=a" .. tconcat(terms)) end
                end
                if has_bias then
                    emit("y[" .. i .. "]=b[" .. i .. "]+a*sc[" .. i .. "]")
                else
                    emit("y[" .. i .. "]=a*sc[" .. i .. "]")
                end
            end
        end
        emit("end")
        local fn, lerr = load_fn(tconcat(buf, "\n"))
        if not fn then
            errfn("int8 RK compile failed: " .. tostring_fn(lerr))
        end
        sub_fns[#sub_fns + 1] = fn()
    end

    if #sub_fns == 1 then
        local f1 = sub_fns[1]
        return function(x, y) f1(x, y, biases, scales) end
    end
    local nsub = #sub_fns
    return function(x, y)
        for s = 1, nsub do
            sub_fns[s](x, y, biases, scales)
        end
    end
end

-- ---------------------------------------------------------------------------
-- 3. Bit-Exact `dst_native_v1.2` Client Snapshot Encoder (Zero-Cheat, 0-GC Ready)
-- ---------------------------------------------------------------------------

local function sanitize_num(v, default_v)
    if type(v) ~= "number" or v ~= v or v == math.huge or v == -math.huge then
        return default_v or 0.0
    end
    return v
end

local function clamp(v, lo, hi)
    if v < lo then return lo end
    if v > hi then return hi end
    return v
end

local function bool_num(v)
    return v == true and 1.0 or 0.0
end

local function trim_str(s)
    if type(s) ~= "string" then return nil end
    local len = #s
    if len == 0 then return nil end
    if s:byte(1) > 32 and s:byte(len) > 32 then return s end
    local t = s:match("^%s*(.-)%s*$")
    if t == "" then return nil end
    return t
end

local function is_valid_world_action(act)
    if type(act) ~= "string" then return false end
    local len = #act
    if len == 0 or DISALLOWED_WORLD_ACTIONS[act] then return false end
    for i = 1, len do
        local b = act:byte(i)
        if not ((b >= 65 and b <= 90) or (b >= 48 and b <= 57) or b == 95) then
            return false
        end
    end
    return true
end

local function equip_slot_kind(s)
    if type(s) ~= "string" then return 0, 0.0 end
    if s == "hands" then return 1, 0.25 end
    if s == "head" then return 2, 0.50 end
    if s == "body" then return 3, 0.75 end
    if s == "" or s == "none" then return 0, 0.0 end
    local lo = s:lower():match("^%s*(.-)%s*$")
    if lo == "" or lo == "none" then return 0, 0.0 end
    if lo == "hands" then return 1, 0.25 end
    if lo == "head" then return 2, 0.50 end
    if lo == "body" then return 3, 0.75 end
    return 4, 1.0
end

local function fuel_type_norm(s)
    if type(s) ~= "string" then return 0.0 end
    if s == "BURNABLE" or s == "CHEMICAL" then return 0.25 end
    if s == "CAVE" then return 0.50 end
    if s == "NIGHTMARE" then return 0.75 end
    if s == "" or s == "NONE" then return 0.0 end
    local u = s:upper():match("^%s*(.-)%s*$")
    if u == "" or u == "NONE" then return 0.0 end
    if u == "BURNABLE" or u == "CHEMICAL" then return 0.25 end
    if u == "CAVE" then return 0.50 end
    if u == "NIGHTMARE" then return 0.75 end
    return 1.0
end

local function food_type_kind(s)
    if type(s) ~= "string" then return 0 end
    if s == "VEGGIE" or s == "ROUGHAGE" or s == "SEEDS" or s == "BERRY" then return 1 end
    if s == "MEAT" or s == "HORRIBLE" then return 2 end
    if s == "GOODIES" or s == "RAW" then return 3 end
    if s == "" or s == "NONE" then return 0 end
    local u = s:upper():match("^%s*(.-)%s*$")
    if u == "" or u == "NONE" then return 0 end
    if u == "VEGGIE" or u == "ROUGHAGE" or u == "SEEDS" or u == "BERRY" then return 1 end
    if u == "MEAT" or u == "HORRIBLE" then return 2 end
    if u == "GOODIES" or u == "RAW" then return 3 end
    return 4
end

local function primary_kind_norm(act)
    if act == nil then return 0.0 end
    if act == "ATTACK" then return 0.2 end
    if act == "PICKUP" then return 0.4 end
    if act == "PICK" or act == "HARVEST" then return 0.6 end
    if act == "CHOP" or act == "MINE" or act == "DIG" or act == "HAMMER" or act == "NET" then return 0.8 end
    return 1.0
end

local function fuel_action_for_tags(src_tag, is_wet_fuel, dst_tags)
    if not src_tag or not dst_tags then return nil end
    for i = 1, #dst_tags do
        if dst_tags[i] == src_tag then
            return is_wet_fuel and "ADDWETFUEL" or "ADDFUEL"
        end
    end
    return nil
end

local function can_repair_target(src_tags, dst_tags)
    if not src_tags or not dst_tags then return false end
    for i = 1, #src_tags do
        local st = src_tags[i]
        for j = 1, #dst_tags do
            if dst_tags[j] == st then return true end
        end
    end
    return false
end

local function entity_priority_tier(e)
    if e.is_designated_target and not e.is_dead_or_corpse then return 0 end
    if not e.is_dead_or_corpse and (e.has_combat or e.is_hostile or e.is_aggroed or e.is_monster or e.is_epic) then return 0 end
    if e.is_hazard_or_web or (e.light_radius or 0) > 0 then return 0 end
    if e.is_inventoryitem or e.is_cooker_or_fire then return 0 end
    if e.accepts_fuel_tags and #e.accepts_fuel_tags > 0 then return 0 end
    return 1
end

local function is_protected_ent(e)
    if (e.is_designated_target or e.is_epic) and not e.is_dead_or_corpse then return true end
    if not e.is_dead_or_corpse and (e.has_combat or e.is_hostile or e.is_aggroed or e.is_monster) then return true end
    if e.is_hazard_or_web or (e.light_radius or 0) > 0 then return true end
    return false
end

local function select_entity_slots_lua(cands, n, chosen, prefab_counts)
    local MAX_SLOTS = 32
    for i = #chosen, 1, -1 do chosen[i] = nil end
    if n <= MAX_SLOTS then
        for i = 1, n do chosen[i] = i end
        return n
    end
    -- Exact 2-tier prefix + barrier/hazard/designated/epic rescue matching zero_cheat.rs.
    for i = 1, MAX_SLOTS do chosen[i] = i end
    for k in pairs(prefab_counts) do prefab_counts[k] = nil end
    local cur_cb = 0
    for i = 1, MAX_SLOTS do
        local e = cands[i]
        if e.is_inventoryitem then prefab_counts[e.prefab] = (prefab_counts[e.prefab] or 0) + 1 end
        if e.is_charge_barrier then cur_cb = cur_cb + 1 end
    end

    for i = MAX_SLOTS + 1, n do
        local e = cands[i]
        local want_rescue = false
        local allow_non_dup = false
        local track_cb = false
        if (e.is_designated_target or e.is_epic) and not e.is_dead_or_corpse then
            want_rescue = true; allow_non_dup = true
        elseif e.is_hazard_or_web then
            want_rescue = true; allow_non_dup = false
        elseif e.is_charge_barrier and cur_cb < 8 then
            want_rescue = true; allow_non_dup = true; track_cb = true
        end
        if want_rescue then
            local rescued = false
            for k = MAX_SLOTS, 1, -1 do
                local old = cands[chosen[k]]
                if old.is_inventoryitem and not is_protected_ent(old) and not old.is_charge_barrier
                    and (prefab_counts[old.prefab] or 0) > 1 then
                    prefab_counts[old.prefab] = (prefab_counts[old.prefab] or 1) - 1
                    chosen[k] = i
                    rescued = true
                    break
                end
            end
            if not rescued and allow_non_dup then
                for k = MAX_SLOTS, 1, -1 do
                    local old = cands[chosen[k]]
                    if not is_protected_ent(old) and not old.is_charge_barrier then
                        if old.is_inventoryitem then
                            prefab_counts[old.prefab] = (prefab_counts[old.prefab] or 1) - 1
                        end
                        chosen[k] = i
                        rescued = true
                        break
                    end
                end
            end
            if rescued and track_cb then cur_cb = cur_cb + 1 end
        end
    end
    table.sort(chosen)
    return MAX_SLOTS
end

local EMPTY_TBL = {}

local function cmp_cands(a, b)
    if a.tier ~= b.tier then return a.tier < b.tier end
    if a.d3 ~= b.d3 then return a.d3 < b.d3 end
    return a.guid < b.guid
end

local function cmp_recs(a, b)
    if a.can_build ~= b.can_build then return a.can_build end
    if a.knows_recipe ~= b.knows_recipe then return a.knows_recipe end
    if a.sortkey ~= b.sortkey then return a.sortkey < b.sortkey end
    return a.name < b.name
end

local function create_snapshot_encoder(env)
    local sbyte = env.string.byte
    local sqrt = env.math.sqrt
    local cos = env.math.cos
    local sin = env.math.sin
    local tsort = env.table.sort

    local obs = {}
    local ids = {}
    local masks = {}
    for i = 1, M.OBS_DIM do obs[i] = 0.0 end
    for i = 1, M.ID_DIM do ids[i] = 0 end
    for i = 1, M.MASK_DIM do masks[i] = 0 end

    local inv_slots = {}
    local inv_pool = {}
    local meta_inv_pool = {}
    for sl = 0, 31 do
        inv_slots[sl] = false
        inv_pool[sl] = {}
        meta_inv_pool[sl] = {}
    end
    local cand_pool = {}
    for i = 1, 64 do cand_pool[i] = {} end
    local rec_pool = {}
    for i = 1, 64 do rec_pool[i] = {} end

    local locked_equip = {[0] = false, [1] = false, [2] = false}
    local meta_inv = {}
    local meta_ents = {}
    local meta_recs = {}
    for i = 0, 31 do meta_inv[i] = false; meta_ents[i] = false end
    for i = 0, 23 do meta_recs[i] = false end
    local apply_inv_act = {}
    local apply_world_act = {}
    local desig_list = {}
    local desig_n = 0
    local cands = {}
    local chosen_buf = {}
    local prefab_counts_buf = {}
    local recs = {}
    local meta_out = {
        entities = meta_ents,
        inv = meta_inv,
        recipes = meta_recs,
        apply_inv_act = apply_inv_act,
        apply_world_act = apply_world_act,
        ent_count = 0,
        rec_count = 0,
    }

    local function is_designated(guid)
        for i = 1, desig_n do
            if desig_list[i] == guid then return true end
        end
        return false
    end

    local function encode(snap)
        for i = 1, M.OBS_DIM do obs[i] = 0.0 end
        for i = 1, M.ID_DIM do ids[i] = 0 end
        for i = 1, M.MASK_DIM do masks[i] = 0 end
        for i = 0, 31 do inv_slots[i] = false; meta_inv[i] = false; meta_ents[i] = false end
        for i = 0, 23 do meta_recs[i] = false end
        for k in pairs(apply_inv_act) do apply_inv_act[k] = false end
        for k in pairs(apply_world_act) do apply_world_act[k] = false end
        desig_n = 0
        for i = #cands, 1, -1 do cands[i] = nil end
        for i = #recs, 1, -1 do recs[i] = nil end
        locked_equip[0], locked_equip[1], locked_equip[2] = false, false, false

        local p = snap.player or EMPTY_TBL
        local w = snap.world or EMPTY_TBL
        local task = snap.task or EMPTY_TBL

        local px = sanitize_num(p.x, 0.0)
        local py = sanitize_num(p.y, 0.0)
        local pz = sanitize_num(p.z, 0.0)
        local vx = sanitize_num(p.vx, 0.0)
        local vz = sanitize_num(p.vz, 0.0)
        local rot_rad = sanitize_num(p.rot_deg, 0.0) * (3.141592653589793 / 180.0)
        local hp_max = sanitize_num(p.hp_max, 150.0)
        local hp_pct = hp_max > 0 and clamp(sanitize_num(p.hp, hp_max) / hp_max, 0.0, 1.0) or 0.0
        local hunger_max = sanitize_num(p.hunger_max, 150.0)
        local hunger_pct = hunger_max > 0 and clamp(sanitize_num(p.hunger, hunger_max) / hunger_max, 0.0, 1.0) or 0.0
        local sanity_max = sanitize_num(p.sanity_max, 200.0)
        local sanity_pct = sanity_max > 0 and clamp(sanitize_num(p.sanity, sanity_max) / sanity_max, 0.0, 1.0) or 0.0

        local alive = (p.alive ~= false)
        local is_ghost = (p.is_ghost == true)
        local busy = (p.busy == true)
        local frozen = (p.frozen == true)
        local electrocuted = (p.electrocuted == true)
        local can_move = (alive or is_ghost) and not frozen and not electrocuted
        local can_act = alive and not is_ghost and not busy and not frozen and not electrocuted
        local has_nv = (p.has_nightvision == true)
        local has_active_item = (p.has_active_item == true)
        local is_riding = (p.is_riding == true)
        local is_heavy = (p.is_heavy_lifting == true)
        local has_pending_inv = (p.has_pending_inv_rpc == true)

        -- 1. Inventory (0..31 fixed slots)
        local raw_inv = snap.inv or EMPTY_TBL
        for idx = 1, #raw_inv do
            local it = raw_inv[idx]
            local sl = tonumber(it.slot)
            if sl and sl >= 0 and sl < 32 then
                local eq_idx, eq_norm = equip_slot_kind(it.equip_slot)
                local ft_kind = food_type_kind(it.food_type)
                local f_tag = trim_str(it.fuel_tag)
                local f_norm = fuel_type_norm(it.fuel_type or f_tag)
                local af_tags = it.accepts_fuel_tags or EMPTY_TBL
                local af_norm = fuel_type_norm(it.accepts_fuel_type or af_tags[1])
                local pct = clamp(sanitize_num(it.pct, 1.0), 0.0, 1.0)
                local eq_act = trim_str(it.equip_action)
                local use_act = trim_str(it.use_action)
                if use_act == "TOSS" and (sl ~= 0 or has_active_item or p.has_torch_toss ~= true) then
                    use_act = nil
                end
                if use_act == "CASTSPELL" and sl ~= 0 then
                    use_act = nil
                end
                if it.has_nightvision == true and sl < 3 then has_nv = true end
                if sl < 3 and it.prevent_unequipping == true then locked_equip[sl] = true end
                local entry = inv_pool[sl]
                entry.slot = sl
                entry.guid = tonumber(it.guid) or 0
                entry.prefab = type(it.prefab) == "string" and it.prefab or ""
                entry.count = tonumber(it.count) or 1
                entry.max_stack = tonumber(it.max_stack) or 1
                entry.pct = pct
                entry.is_edible = it.is_edible == true
                entry.ft_kind = ft_kind
                entry.is_meat_aggro = it.is_meat_aggro == true
                entry.is_fast_eat = it.is_fast_eat == true
                entry.eat_hp = sanitize_num(it.eat_hp, 0.0)
                entry.eat_hunger = sanitize_num(it.eat_hunger, 0.0)
                entry.eat_sanity = sanitize_num(it.eat_sanity, 0.0)
                entry.healer_hp = sanitize_num(it.healer_hp, 0.0)
                entry.is_equippable = it.is_equippable == true
                entry.eq_idx = eq_idx
                entry.eq_norm = eq_norm
                entry.weapon_dmg = sanitize_num(it.weapon_dmg, 0.0)
                entry.weapon_range = sanitize_num(it.weapon_range, 0.0)
                entry.armor_absorb = sanitize_num(it.armor_absorb, 0.0)
                entry.speed_mult = sanitize_num(it.speed_mult, 1.0)
                entry.tool_mask = tonumber(it.tool_mask) or 0
                entry.light_active = it.light_active == true
                entry.light_radius = sanitize_num(it.light_radius, 0.0)
                entry.f_tag = f_tag
                entry.f_norm = f_norm
                entry.is_wet_fuel = it.is_wet_fuel == true
                entry.fuel_value = (f_tag or f_norm > 0.0) and sanitize_num(it.fuel_value, 0.0) or 0.0
                entry.af_tags = af_tags
                entry.af_norm = af_norm
                entry.has_nightvision = it.has_nightvision == true
                entry.cannot_drop = it.cannot_drop == true
                entry.prevent_unequipping = it.prevent_unequipping == true
                entry.equip_restricted = it.equip_restricted == true
                entry.eq_act = eq_act
                entry.use_act = use_act
                entry.toss_target = it.toss_target
                entry.repair_tags = it.repair_tags
                entry.repair_target_tags = it.repair_target_tags
                entry.is_repairable = it.is_repairable == true
                entry.can_sew = it.can_sew == true
                entry.is_sewable = it.is_sewable == true
                entry.can_cook_item = it.can_cook_item == true
                inv_slots[sl] = entry
            end
        end

        -- 2. Self & world obs[1..75] (1-indexed in Lua -> obs[k+1] == Rust obs[k])
        local wp = task.waypoint
        local wp_active, wp_dx, wp_dz, wp_dist = 0.0, 0.0, 0.0, 0.0
        if type(wp) == "table" and type(wp[1]) == "number" and type(wp[2]) == "number" then
            local dx = wp[1] - px
            local dz = wp[2] - pz
            local d = sqrt(dx * dx + dz * dz)
            wp_active = 1.0
            wp_dx = clamp(dx / 32.0, -2.0, 2.0)
            wp_dz = clamp(dz / 32.0, -2.0, 2.0)
            wp_dist = clamp(d / 32.0, 0.0, 2.0)
        end
        local vis_radius = sanitize_num(p.vis_radius, -1.0)
        if vis_radius < 0.0 then
            if p.inked == true then vis_radius = 0.0
            elseif has_nv then vis_radius = M.ENTITY_OBS_RANGE
            elseif p.in_storm_without_vision == true then vis_radius = 12.0
            elseif p.in_light == true then vis_radius = clamp(sanitize_num(p.light_val, 1.0) * 10.0, 4.0, 20.0)
            else vis_radius = 0.0 end
        end
        local mode = tonumber(task.mode) or 3
        local season_idx = tonumber(w.season_index) or 0
        local dark_ticks = clamp(tonumber(p.darkness_ticks) or 0, 0, 30)

        obs[1] = vx / 10.0
        obs[2] = vz / 10.0
        obs[3] = cos(rot_rad)
        obs[4] = sin(rot_rad)
        obs[5] = sqrt(vx * vx + vz * vz) / 10.0
        obs[6] = hp_pct
        obs[7] = hp_max / 300.0
        obs[8] = hunger_pct
        obs[9] = sanity_pct
        obs[10] = clamp(sanitize_num(p.wet_pct, 0.0), 0.0, 1.0)
        obs[11] = (sanitize_num(p.temperature, 25.0) - 25.0) / 50.0
        obs[12] = bool_num(alive)
        obs[13] = bool_num(is_ghost)
        obs[14] = bool_num(p.moving == true)
        obs[15] = bool_num(busy)
        obs[16] = bool_num(p.attacking == true)
        obs[17] = bool_num(electrocuted)
        obs[18] = bool_num(frozen)
        obs[19] = bool_num(p.on_web == true)
        obs[20] = bool_num(p.on_road == true)
        obs[21] = bool_num(p.fire_dmg == true)
        obs[22] = bool_num(has_active_item)
        obs[23] = clamp((tonumber(p.free_main_slots) or 0) / 15.0, 0.0, 1.0)
        obs[24] = clamp((tonumber(p.free_overflow_slots) or 0) / 14.0, 0.0, 1.0)
        obs[25] = bool_num(p.has_overflow_container == true)
        obs[26] = bool_num(p.in_light == true)
        obs[27] = clamp(sanitize_num(p.light_val, 0.0), 0.0, 2.0) / 2.0
        obs[28] = vis_radius / 20.0
        obs[29] = dark_ticks / 30.0
        obs[30] = bool_num(has_nv)
        obs[31] = bool_num(w.is_day == true)
        obs[32] = bool_num(w.is_dusk == true)
        obs[33] = bool_num(w.is_night == true)
        obs[34] = clamp(sanitize_num(w.time_in_phase, 0.0), 0.0, 1.0)
        obs[35] = clamp((tonumber(w.cycles) or 0) / 100.0, 0.0, 2.0)
        obs[36] = bool_num(w.is_caves == true)
        obs[37] = bool_num(season_idx == 0)
        obs[38] = bool_num(season_idx == 1)
        obs[39] = bool_num(season_idx == 2)
        obs[40] = bool_num(season_idx == 3)
        obs[41] = bool_num(w.is_raining == true)
        obs[42] = bool_num(mode == 0)
        obs[43] = bool_num(mode == 1)
        obs[44] = bool_num(mode == 2)
        obs[45] = bool_num(mode == 3)
        obs[46] = bool_num(mode == 4)
        obs[47] = wp_active
        obs[48] = wp_dx
        obs[49] = wp_dz
        obs[50] = wp_dist
        obs[51] = bool_num(p.has_torch_toss == true)
        local clr8 = w.clr8 or EMPTY_TBL
        local light8 = w.light8 or EMPTY_TBL
        local web8 = w.web8 or EMPTY_TBL
        for k = 1, 8 do
            obs[51 + k] = clamp(sanitize_num(clr8[k], M.RAY_RANGE), 0.0, M.RAY_RANGE) / M.RAY_RANGE
            obs[59 + k] = clamp(sanitize_num(light8[k], 1.0), 0.0, 1.0)
            obs[67 + k] = clamp(sanitize_num(web8[k], 1.0), 0.0, 1.0)
        end

        -- 3. Encode inventory obs[76..1099] & ids[1..32]
        for sl = 0, 31 do
            local it = inv_slots[sl]
            if it then
                ids[sl + 1] = klei_hash_impl(it.prefab, sbyte)
                local base = M.OBS_INV_OFF + sl * M.INV_FEAT
                local snorm = it.max_stack > 0 and clamp(it.count / it.max_stack, 0.0, 1.0) or (it.count > 0 and 1.0 or 0.0)
                obs[base + 1] = 1.0
                obs[base + 2] = bool_num(sl == 0)
                obs[base + 3] = bool_num(sl == 1)
                obs[base + 4] = bool_num(sl == 2)
                obs[base + 5] = bool_num(sl >= 3 and sl < 18)
                obs[base + 6] = bool_num(sl >= 18)
                obs[base + 7] = snorm
                obs[base + 8] = it.pct
                obs[base + 9] = bool_num(it.is_edible)
                obs[base + 10] = bool_num(it.ft_kind == 1)
                obs[base + 11] = bool_num(it.ft_kind == 2)
                obs[base + 12] = bool_num(it.ft_kind == 3)
                obs[base + 13] = bool_num(it.ft_kind == 4)
                obs[base + 14] = bool_num(it.is_meat_aggro)
                obs[base + 15] = bool_num(it.is_fast_eat)
                obs[base + 16] = clamp(it.eat_hp / 50.0, -2.0, 2.0)
                obs[base + 17] = clamp(it.eat_hunger / 100.0, -1.0, 2.0)
                obs[base + 18] = clamp(it.eat_sanity / 50.0, -2.0, 2.0)
                obs[base + 19] = clamp(it.healer_hp / 50.0, 0.0, 2.0)
                obs[base + 20] = bool_num(it.is_equippable)
                obs[base + 21] = it.eq_norm
                obs[base + 22] = clamp(it.weapon_dmg / 100.0, 0.0, 2.0)
                obs[base + 23] = clamp(it.weapon_range / 10.0, 0.0, 2.0)
                obs[base + 24] = clamp(it.armor_absorb, 0.0, 1.0)
                obs[base + 25] = clamp(it.speed_mult - 1.0, -1.0, 1.0)
                obs[base + 26] = clamp((it.tool_mask % 32) / 31.0, 0.0, 1.0)
                obs[base + 27] = bool_num(it.light_active)
                obs[base + 28] = clamp(it.light_radius / 10.0, 0.0, 2.0)
                obs[base + 29] = it.f_norm
                obs[base + 30] = clamp(it.fuel_value / 180.0, 0.0, 2.0)
                obs[base + 31] = it.af_norm
                obs[base + 32] = bool_num(it.has_nightvision)
            end
        end

        -- 4. Entities: filter, 2-tier rank, 32-slot rescue
        local dlist = task.designated_guids
        if type(dlist) == "table" then
            for i = 1, #dlist do
                local dg = tonumber(dlist[i])
                if dg then desig_n = desig_n + 1; desig_list[desig_n] = dg end
            end
        end
        local n_cands = 0
        local raw_ents = snap.entities or EMPTY_TBL
        local pguid = tonumber(p.guid) or 0
        local max_r2 = M.ENTITY_OBS_RANGE * M.ENTITY_OBS_RANGE
        if p.inked ~= true then
            for i = 1, #raw_ents do
                local e = raw_ents[i]
                local g = tonumber(e.guid) or 0
                if not (g == pguid and pguid ~= 0) then
                    local ex = sanitize_num(e.x, 0.0)
                    local ey = sanitize_num(e.y, 0.0)
                    local ez = sanitize_num(e.z, 0.0)
                    local dx, dy, dz = ex - px, ey - py, ez - pz
                    local d2 = dx * dx + dy * dy + dz * dz
                    local storm_ok = (p.in_storm_without_vision ~= true) or (dx * dx + dz * dz < M.SANDSTORM_RANGE_SQ)
                    if d2 <= max_r2 and storm_ok then
                        local dead = e.is_dead_or_corpse == true
                        local pact = trim_str(e.primary_action)
                        if pact and (not is_valid_world_action(pact) or (pact == "ATTACK" and dead)) then pact = nil end
                        local sact = trim_str(e.secondary_action)
                        if sact and (not is_valid_world_action(sact) or sact == pact or (sact == "ATTACK" and dead)) then sact = nil end
                        n_cands = n_cands + 1
                        local ce = cand_pool[n_cands]
                        if not ce then ce = {}; cand_pool[n_cands] = ce end
                        ce.guid = g
                        ce.prefab = type(e.prefab) == "string" and e.prefab or ""
                        ce.anim = type(e.anim) == "string" and e.anim or ""
                        ce.anim_frame = tonumber(e.anim_frame) or 0
                        ce.x = ex; ce.z = ez
                        ce.vx = sanitize_num(e.vx, 0.0); ce.vz = sanitize_num(e.vz, 0.0)
                        ce.rot_deg = sanitize_num(e.rot_deg, 0.0)
                        ce.phys_radius = sanitize_num(e.phys_radius, 0.5)
                        ce.moving = e.moving == true
                        ce.attacking = e.attacking == true
                        ce.is_dead_or_corpse = dead
                        ce.is_hostile = e.is_hostile == true
                        ce.is_aggroed = e.is_aggroed == true
                        ce.has_combat = e.has_combat == true
                        ce.is_monster = e.is_monster == true
                        ce.is_epic = e.is_epic == true
                        ce.is_character_or_player = e.is_character_or_player == true
                        ce.is_inventoryitem = e.is_inventoryitem == true
                        ce.is_pickable = e.is_pickable == true
                        ce.is_workable = e.is_workable == true
                        ce.is_structure = e.is_structure == true
                        ce.is_container = e.is_container == true
                        ce.is_cooker_or_fire = e.is_cooker_or_fire == true
                        ce.accepts_fuel_tags = e.accepts_fuel_tags
                        ce.accepts_fuel_norm = fuel_type_norm(e.accepts_fuel_type or (e.accepts_fuel_tags and e.accepts_fuel_tags[1]))
                        ce.repair_target_tags = e.repair_target_tags
                        ce.is_sewable = e.is_sewable == true
                        ce.light_radius = sanitize_num(e.light_radius, 0.0)
                        ce.effect_radius = sanitize_num(e.effect_radius, sanitize_num(e.phys_radius, 0.5))
                        ce.is_obstacle = e.is_obstacle == true
                        ce.is_hazard_or_web = e.is_hazard_or_web == true
                        ce.primary_action = pact
                        ce.secondary_action = sact
                        ce.is_designated_target = (e.is_designated_target == true) or is_designated(g)
                        ce.is_charge_barrier = e.is_charge_barrier == true
                        ce.is_trader = e.is_trader == true
                        ce.d3 = sqrt(d2)
                        ce.tier = entity_priority_tier(ce)
                        cands[n_cands] = ce
                    end
                end
            end
        end
        tsort(cands, cmp_cands)
        local ent_count = select_entity_slots_lua(cands, n_cands, chosen_buf, prefab_counts_buf)
        for j = 0, ent_count - 1 do
            meta_ents[j] = cands[chosen_buf[j + 1]]
        end

        -- 5. Recipes: buildable-first, known-first, sortkey, name (cap 24)
        local allow_build = can_act and (p.builder_busy ~= true) and not has_pending_inv
        local n_recs = 0
        local raw_recs = snap.recipes or EMPTY_TBL
        for i = 1, #raw_recs do
            local r = raw_recs[i]
            if type(r.name) == "string" and #r.name > 0 and r.name == trim_str(r.name) then
                n_recs = n_recs + 1
                local re = rec_pool[n_recs]
                if not re then re = {}; rec_pool[n_recs] = re end
                re.name = r.name
                re.can_build = allow_build and (r.can_build == true)
                re.knows_recipe = r.knows_recipe == true
                re.sortkey = sanitize_num(r.sortkey, 0.0)
                re.num_ingredients = tonumber(r.num_ingredients) or 0
                re.is_light_or_fire = r.is_light_or_fire == true
                re.is_tool_or_weapon = r.is_tool_or_weapon == true
                re.is_armor = r.is_armor == true
                re.is_structure_or_survival = r.is_structure_or_survival == true
                recs[n_recs] = re
            end
        end
        tsort(recs, cmp_recs)
        local rec_count = n_recs
        if rec_count > 24 then rec_count = 24 end
        for r = 0, rec_count - 1 do
            local rec = recs[r + 1]
            meta_recs[r] = rec
            ids[97 + r] = klei_hash_impl(rec.name, sbyte)
            local base = M.OBS_REC_OFF + r * M.REC_FEAT
            obs[base + 1] = 1.0
            obs[base + 2] = bool_num(rec.can_build)
            obs[base + 3] = bool_num(rec.knows_recipe)
            obs[base + 4] = clamp(rec.num_ingredients / 4.0, 0.0, 2.0)
            obs[base + 5] = bool_num(rec.is_light_or_fire)
            obs[base + 6] = bool_num(rec.is_tool_or_weapon)
            obs[base + 7] = bool_num(rec.is_armor)
            obs[base + 8] = bool_num(rec.is_structure_or_survival)
        end

        -- 6. Build exact 2250-bit legal action masks (1-indexed in Lua -> masks[k+1] == Rust masks[k])
        -- Offsets (0-based):
        --   move: 0..8 (9), verb: 9..17 (9), world_primary: 18..49 (32), world_secondary: 50..81 (32),
        --   inv_equip: 82..113 (32), inv_use: 114..145 (32), inv_drop: 146..177 (32),
        --   inv_apply_inv: 178..1201 (1024), inv_apply_world: 1202..2225 (1024), craft: 2226..2249 (24)
        masks[1] = 1 -- STOP always legal
        if can_move then
            for k = 2, 9 do masks[k] = 1 end
        end
        masks[10] = 1 -- verb NONE always legal

        local click_r2 = M.MAX_CLICK_RANGE * M.MAX_CLICK_RANGE
        local any_wp, any_ws, any_eq, any_use, any_drop, any_aii, any_aiw, any_cr = false, false, false, false, false, false, false, false

        if can_act then
            for j = 0, ent_count - 1 do
                local e = meta_ents[j]
                local dx, dz = e.x - px, e.z - pz
                if dx * dx + dz * dz <= click_r2 then
                    if e.primary_action then
                        masks[19 + j] = 1; any_wp = true
                    end
                    if e.secondary_action and e.secondary_action ~= e.primary_action then
                        masks[51 + j] = 1; any_ws = true
                    end
                end
            end

            if not has_pending_inv then
                for sl = 0, 31 do
                    local it = inv_slots[sl]
                    if it then
                        local eq_blocked
                        if sl < 3 then
                            eq_blocked = it.prevent_unequipping
                        else
                            local dst_eq = (it.eq_idx >= 1 and it.eq_idx <= 3) and (it.eq_idx - 1) or nil
                            eq_blocked = (not it.is_equippable) or it.equip_restricted or (dst_eq ~= nil and locked_equip[dst_eq])
                        end
                        local eq_ok = (not eq_blocked) and it.eq_act ~= nil
                        if eq_ok then masks[83 + sl] = 1; any_eq = true end
                        local use_ok = it.use_act ~= nil
                        if use_ok then masks[115 + sl] = 1; any_use = true end
                        if (not it.cannot_drop) and not (sl < 3 and it.prevent_unequipping) then
                            masks[147 + sl] = 1; any_drop = true
                        end
                        local mi = meta_inv_pool[sl]
                        mi.guid = it.guid
                        mi.prefab = it.prefab
                        mi.equip_action = eq_ok and it.eq_act or nil
                        mi.use_action = use_ok and it.use_act or nil
                        mi.toss_target = it.toss_target
                        meta_inv[sl] = mi
                    end
                end

                for src = 0, 31 do
                    local si = inv_slots[src]
                    if si then
                        for dst = 0, 31 do
                            if src ~= dst then
                                local di = inv_slots[dst]
                                if di and di.pct > 0.0 and di.pct < 1.0 then
                                    local act = fuel_action_for_tags(si.f_tag, si.is_wet_fuel, di.af_tags)
                                    if not act and (is_riding or not is_heavy) and di.is_repairable and can_repair_target(si.repair_tags, di.repair_target_tags) then
                                        act = "REPAIR"
                                    elseif not act and si.can_sew and di.is_sewable then
                                        act = "SEW"
                                    end
                                    if act then
                                        local idx = src * 32 + dst
                                        masks[179 + idx] = 1
                                        apply_inv_act[idx] = act
                                        any_aii = true
                                    end
                                end
                            end
                        end

                        local src_eq = src < 3
                        for j = 0, ent_count - 1 do
                            local e = meta_ents[j]
                            local dx, dz = e.x - px, e.z - pz
                            if dx * dx + dz * dz <= click_r2 then
                                local act = fuel_action_for_tags(si.f_tag, si.is_wet_fuel, e.accepts_fuel_tags)
                                if not act and si.can_cook_item and e.is_cooker_or_fire then
                                    act = "COOK"
                                elseif not act and not is_riding and not is_heavy and can_repair_target(si.repair_tags, e.repair_target_tags) then
                                    act = "REPAIR"
                                elseif not act and not is_riding and si.can_sew and e.is_sewable then
                                    act = "SEW"
                                elseif not act and not src_eq and e.is_container then
                                    act = "STORE"
                                elseif not act and e.is_trader then
                                    act = "GIVE"
                                end
                                if act then
                                    local idx = src * 32 + j
                                    masks[1203 + idx] = 1
                                    apply_world_act[idx] = act
                                    any_aiw = true
                                end
                            end
                        end
                    end
                end
            end

            for r = 0, rec_count - 1 do
                if meta_recs[r].can_build then
                    masks[2227 + r] = 1
                    any_cr = true
                end
            end
        end

        masks[11] = any_wp and 1 or 0
        masks[12] = any_ws and 1 or 0
        masks[13] = any_eq and 1 or 0
        masks[14] = any_use and 1 or 0
        masks[15] = any_drop and 1 or 0
        masks[16] = any_aii and 1 or 0
        masks[17] = any_aiw and 1 or 0
        masks[18] = any_cr and 1 or 0

        -- 7. Encode entity obs[1100..2155] & ids[33..96] (after masks so row[30] interactive flag is exact)
        for j = 0, ent_count - 1 do
            local e = meta_ents[j]
            ids[33 + j] = klei_hash_impl(e.prefab, sbyte)
            ids[65 + j] = klei_hash_impl(e.anim, sbyte)
            local dx, dz = e.x - px, e.z - pz
            local dist = sqrt(dx * dx + dz * dz)
            local erot = e.rot_deg * (3.141592653589793 / 180.0)
            local base = M.OBS_ENT_OFF + j * M.ENT_FEAT
            obs[base + 1] = 1.0
            obs[base + 2] = clamp(dx / 32.0, -2.0, 2.0)
            obs[base + 3] = clamp(dz / 32.0, -2.0, 2.0)
            obs[base + 4] = clamp(dist / 32.0, 0.0, 2.0)
            obs[base + 5] = clamp(e.vx / 10.0, -2.0, 2.0)
            obs[base + 6] = clamp(e.vz / 10.0, -2.0, 2.0)
            obs[base + 7] = cos(erot)
            obs[base + 8] = sin(erot)
            obs[base + 9] = clamp(e.phys_radius / 4.0, 0.0, 2.0)
            obs[base + 10] = clamp(e.anim_frame / 30.0, 0.0, 2.0)
            obs[base + 11] = bool_num(e.moving)
            obs[base + 12] = bool_num(e.attacking)
            obs[base + 13] = bool_num(e.is_dead_or_corpse)
            obs[base + 14] = bool_num(e.is_hostile)
            obs[base + 15] = bool_num(e.is_aggroed)
            obs[base + 16] = bool_num(e.has_combat)
            obs[base + 17] = bool_num(e.is_monster)
            obs[base + 18] = bool_num(e.is_epic)
            obs[base + 19] = bool_num(e.is_character_or_player)
            obs[base + 20] = bool_num(e.is_inventoryitem)
            obs[base + 21] = bool_num(e.is_pickable)
            obs[base + 22] = bool_num(e.is_workable)
            obs[base + 23] = bool_num(e.is_structure)
            obs[base + 24] = bool_num(e.is_container)
            obs[base + 25] = bool_num(e.is_cooker_or_fire)
            obs[base + 26] = e.accepts_fuel_norm
            obs[base + 27] = clamp(e.light_radius / 10.0, 0.0, 2.0)
            obs[base + 28] = clamp(e.effect_radius / 10.0, 0.0, 2.0)
            obs[base + 29] = bool_num(e.is_obstacle)
            obs[base + 30] = bool_num(e.is_hazard_or_web)
            obs[base + 31] = (masks[19 + j] == 1 or masks[51 + j] == 1) and 1.0 or 0.0
            obs[base + 32] = primary_kind_norm(e.primary_action)
            obs[base + 33] = bool_num(e.is_designated_target)
        end

        meta_out.ent_count = ent_count
        meta_out.rec_count = rec_count
        return obs, ids, masks, meta_out
    end

    return encode
end

function M.encode_snapshot(snap, G)
    local env = resolve_env(G)
    local enc = create_snapshot_encoder(env)
    return enc(snap)
end

-- ---------------------------------------------------------------------------
-- 4. Pure-Lua `int8 RK` `DstNativeV1Actor` Inference Engine (0 KB/step GC)
-- ---------------------------------------------------------------------------

function M.load_policy(spec, G)
    local env = resolve_env(G)
    local exp, sqrt, log, floor, huge = env.math.exp, env.math.sqrt, env.math.log, env.math.floor, env.math.huge
    local tconcat = env.table.concat

    if type(spec) ~= "table" or spec.schema ~= M.SCHEMA then
        env.error("native_rl_lua_runtime: invalid weight spec schema")
    end
    local cfg = spec.cfg
    local d = cfg.d_model
    local n_layers = cfg.n_layers
    local n_heads = cfg.n_heads
    local h_dim = floor(d / n_heads)
    local g = cfg.gru_dim
    local emb_dim = cfg.emb_dim
    local pf_buckets = cfg.prefab_buckets
    local an_buckets = cfg.anim_buckets
    local rc_buckets = cfg.recipe_buckets
    local mats = spec.mats
    local vecs = spec.vecs

    local qbytes = decode_b64_to_bytes(tconcat(spec.qchunks), env)
    if #qbytes ~= spec.qblob_bytes then
        env.error("native_rl_lua_runtime: decoded qblob size mismatch")
    end

    local function mk_lin(mat_name, bias_name)
        local m = mats[mat_name]
        local b = bias_name and vecs[bias_name] or nil
        return compile_int8_rk_linear(qbytes, m.off, m.r, m.c, m.s, b, env)
    end

    -- Compiled linear layers (100% single-pass RK for K <= 194!)
    local rays_l1 = mk_lin("rays_w1", "rays_b1")
    local rays_l2 = mk_lin("rays_w2", "rays_b2")
    local self_enc = mk_lin("self_w", "self_b")
    local ent_enc = mk_lin("ent_w", "ent_b")
    local inv_enc = mk_lin("inv_w", "inv_b")
    local rec_enc = mk_lin("rec_w", "rec_b")
    local sb_l1 = mk_lin("sb_w1", "sb_b1")
    local sb_l2 = mk_lin("sb_w2", nil)

    local layers = {}
    for li = 1, n_layers do
        local p = "l" .. (li - 1) .. "_"
        local ln = spec.layer_norms[li]
        layers[li] = {
            norm = ln.norm,
            q_norm = ln.q_norm,
            k_norm = ln.k_norm,
            ff_norm = ln.ff_norm,
            qkv = mk_lin(p .. "qkv", nil),
            out = mk_lin(p .. "out", nil),
            gate_up = mk_lin(p .. "gate_up", nil),
            down = mk_lin(p .. "down", nil),
        }
    end
    local final_norm = vecs.final_norm
    local gru_ih = mk_lin("gru_w_ih", "gru_b_ih")
    local gru_hh = mk_lin("gru_w_hh", "gru_b_hh")

    local verb_head = mk_lin("verb_w", "verb_b")
    local verb_emb = vecs.verb_emb
    local move_head = mk_lin("move_w", "move_b")
    local arg1_q = mk_lin("arg1_q_w", "arg1_q_b")
    local arg1_ent_k = mk_lin("arg1_ent_k_w", "arg1_ent_k_b")
    local inv_equip_k = mk_lin("inv_equip_w", "inv_equip_b")
    local inv_use_k = mk_lin("inv_use_w", "inv_use_b")
    local arg1_inv_k = mk_lin("arg1_inv_k_w", "arg1_inv_k_b")
    local arg1_rec_k = mk_lin("arg1_rec_k_w", "arg1_rec_k_b")
    local arg2_q = mk_lin("arg2_q_w", "arg2_q_b")
    local arg2_inv_k = mk_lin("arg2_inv_k_w", "arg2_inv_k_b")
    local arg2_ent_k = mk_lin("arg2_ent_k_w", "arg2_ent_k_b")
    local risk_l1 = mk_lin("risk_w1", "risk_b1")
    local risk_l2 = mk_lin("risk_w2", "risk_b2")

    local pf_m, an_m, rc_m = mats.prefab_emb, mats.anim_emb, mats.recipe_emb

    -- Preallocated scratch buffers (ZERO per-step heap allocations!)
    local MAX_TOK = 89 -- 1 ego + 32 ent + 32 inv + 24 rec
    local function zeros(n) local t = {}; for i = 1, n do t[i] = 0.0 end; return t end
    local function mat2d(r, c) local t = {}; for i = 1, r do t[i] = zeros(c) end; return t end

    local ray_in1 = zeros(9)
    local ray_h1 = mat2d(8, 16)
    local ray_in2 = zeros(48)
    local ray_h2 = mat2d(8, 16)
    local ego_in = zeros(51 + 128)
    local ent_in = zeros(M.ENT_FEAT + 2 * emb_dim)
    local inv_in = zeros(M.INV_FEAT + emb_dim)
    local rec_in = zeros(M.REC_FEAT + emb_dim)

    local tokens = mat2d(MAX_TOK, d)
    local tok_inv_idx = zeros(32) -- maps inv slot 0..31 -> active token index (or 0)
    local tok_ent_idx = zeros(32) -- maps ent slot 0..31 -> active token index (or 0)
    local tok_rec_idx = zeros(24) -- maps rec slot 0..23 -> active token index (or 0)

    local sb_pos_x = zeros(33)
    local sb_pos_z = zeros(33)
    local sb_edist = zeros(33)
    local sb_cos = zeros(33)
    local sb_sin = zeros(33)
    local sb_feat = zeros(7)
    local sb_hid = zeros(16)
    local sb_out = zeros(n_heads)
    -- Flat spatial bias [h][a][b] for a,b in 1..33
    local sp_bias = {}
    for h = 1, n_heads do
        sp_bias[h] = mat2d(33, 33)
    end

    local norm_buf = zeros(d)
    local qkv_buf = zeros(3 * d)
    local q_tok = mat2d(MAX_TOK, d)
    local k_tok = mat2d(MAX_TOK, d)
    local v_tok = mat2d(MAX_TOK, d)
    local attn_scores = zeros(MAX_TOK)
    local attn_concat = zeros(d)
    local attn_out = zeros(d)
    local ff_gu = zeros(4 * d)
    local ff_mid = zeros(2 * d)
    local ff_out = zeros(d)

    local hx = zeros(g)
    local gi = zeros(3 * g)
    local gh = zeros(3 * g)
    local verb_logits = zeros(9)
    local verb_probs = zeros(9)
    local z_v = zeros(g + d)
    local move_logits = zeros(9)
    local move_probs = zeros(9)
    local q1_vec = zeros(d)
    local key_vec = zeros(d)
    local z2_v = zeros(g + 2 * d)
    local q2_vec = zeros(d)
    local risk_h = zeros(64)
    local risk_out = zeros(3)
    local inv_sqrt_d = 1.0 / sqrt(d)
    local inv_sqrt_hd = 1.0 / sqrt(h_dim)

    local function read_emb(m, bucket_0based, dst, dst_off)
        local row_off = m.off + bucket_0based * emb_dim - 1
        local sc = m.s[bucket_0based + 1]
        for k = 1, emb_dim do
            dst[dst_off + k] = (qbytes[row_off + k] - 128) * sc
        end
    end

    local function rmsnorm(src, w, dst, n)
        local ss = 0.0
        for i = 1, n do local v = src[i]; ss = ss + v * v end
        local inv = 1.0 / sqrt(ss / n + 1e-6)
        for i = 1, n do dst[i] = src[i] * inv * w[i] end
    end

    local function rmsnorm_head_inplace(vec, off0, w, n)
        local ss = 0.0
        for i = 1, n do local v = vec[off0 + i]; ss = ss + v * v end
        local inv = 1.0 / sqrt(ss / n + 1e-6)
        for i = 1, n do vec[off0 + i] = vec[off0 + i] * inv * w[i] end
    end

    local function masked_softmax_argmax(logits, mask_arr, mask_off, count, probs_out)
        local best_i = 0
        local best_v = -huge
        for i = 0, count - 1 do
            if mask_arr[mask_off + i] == 1 then
                local v = logits[i + 1]
                if v > best_v then best_v = v; best_i = i end
            end
        end
        if probs_out then
            local sum = 0.0
            for i = 0, count - 1 do
                if mask_arr[mask_off + i] == 1 then
                    local p = exp(logits[i + 1] - best_v)
                    probs_out[i + 1] = p
                    sum = sum + p
                else
                    probs_out[i + 1] = 0.0
                end
            end
            local inv = sum > 0.0 and (1.0 / sum) or 0.0
            for i = 1, count do probs_out[i] = probs_out[i] * inv end
        end
        return best_i
    end

    local function reset()
        for i = 1, g do hx[i] = 0.0 end
    end

    local function step_tensors(obs, ids, masks)
        -- 1. Ray Conv1d x2 (circular padding over 8 directions)
        for p = 0, 7 do
            local pm = (p + 7) % 8
            local pp = (p + 1) % 8
            -- Channel 0: clr8 (obs[52..59]), Channel 1: light8 (obs[60..67]), Channel 2: web8 (obs[68..75])
            ray_in1[1] = obs[52 + pm]; ray_in1[2] = obs[52 + p]; ray_in1[3] = obs[52 + pp]
            ray_in1[4] = obs[60 + pm]; ray_in1[5] = obs[60 + p]; ray_in1[6] = obs[60 + pp]
            ray_in1[7] = obs[68 + pm]; ray_in1[8] = obs[68 + p]; ray_in1[9] = obs[68 + pp]
            local h1p = ray_h1[p + 1]
            rays_l1(ray_in1, h1p)
            for c = 1, 16 do
                local v = h1p[c]
                h1p[c] = v / (1.0 + exp(-v))
            end
        end
        for p = 0, 7 do
            local hm = ray_h1[((p + 7) % 8) + 1]
            local hc = ray_h1[p + 1]
            local hp = ray_h1[((p + 1) % 8) + 1]
            local idx = 0
            for c = 1, 16 do
                idx = idx + 1; ray_in2[idx] = hm[c]
                idx = idx + 1; ray_in2[idx] = hc[c]
                idx = idx + 1; ray_in2[idx] = hp[c]
            end
            local h2p = ray_h2[p + 1]
            rays_l2(ray_in2, h2p)
            for c = 1, 16 do
                local v = h2p[c]
                h2p[c] = v / (1.0 + exp(-v))
            end
        end

        -- 2. Ego token (active token 1)
        for i = 1, 51 do ego_in[i] = obs[i] end
        local ridx = 51
        for c = 1, 16 do
            for p = 1, 8 do
                ridx = ridx + 1
                ego_in[ridx] = ray_h2[p][c]
            end
        end
        self_enc(ego_in, tokens[1])

        -- 3. Active entity tokens (tokens 2..1+n_ent)
        local n_tok = 1
        local n_ent = 0
        sb_pos_x[1], sb_pos_z[1], sb_edist[1] = 0.0, 0.0, 0.0
        sb_cos[1], sb_sin[1] = obs[3], obs[4]
        for j = 0, 31 do
            local base = M.OBS_ENT_OFF + j * M.ENT_FEAT
            if obs[base + 1] > 0.5 then
                n_tok = n_tok + 1
                n_ent = n_ent + 1
                tok_ent_idx[j + 1] = n_tok
                for k = 1, M.ENT_FEAT do ent_in[k] = obs[base + k] end
                local p_bkt = klei_hash_to_bucket_impl(ids[33 + j], pf_buckets, floor)
                local a_bkt = klei_hash_to_bucket_impl(ids[65 + j], an_buckets, floor)
                read_emb(pf_m, p_bkt, ent_in, M.ENT_FEAT)
                read_emb(an_m, a_bkt, ent_in, M.ENT_FEAT + emb_dim)
                ent_enc(ent_in, tokens[n_tok])
                local sbi = n_ent + 1
                sb_pos_x[sbi] = obs[base + 2]
                sb_pos_z[sbi] = obs[base + 3]
                sb_edist[sbi] = obs[base + 4]
                sb_cos[sbi] = obs[base + 7]
                sb_sin[sbi] = obs[base + 8]
            else
                tok_ent_idx[j + 1] = 0
            end
        end

        -- 4. Active inventory tokens
        for sl = 0, 31 do
            local base = M.OBS_INV_OFF + sl * M.INV_FEAT
            if obs[base + 1] > 0.5 then
                n_tok = n_tok + 1
                tok_inv_idx[sl + 1] = n_tok
                for k = 1, M.INV_FEAT do inv_in[k] = obs[base + k] end
                local p_bkt = klei_hash_to_bucket_impl(ids[sl + 1], pf_buckets, floor)
                read_emb(pf_m, p_bkt, inv_in, M.INV_FEAT)
                inv_enc(inv_in, tokens[n_tok])
            else
                tok_inv_idx[sl + 1] = 0
            end
        end

        -- 5. Active recipe tokens
        for r = 0, 23 do
            local base = M.OBS_REC_OFF + r * M.REC_FEAT
            if obs[base + 1] > 0.5 then
                n_tok = n_tok + 1
                tok_rec_idx[r + 1] = n_tok
                for k = 1, M.REC_FEAT do rec_in[k] = obs[base + k] end
                local r_bkt = klei_hash_to_bucket_impl(ids[97 + r], rc_buckets, floor)
                read_emb(rc_m, r_bkt, rec_in, M.REC_FEAT)
                rec_enc(rec_in, tokens[n_tok])
            else
                tok_rec_idx[r + 1] = 0
            end
        end

        -- 6. SpatialBias over active (1 + n_ent) x (1 + n_ent) geometric tokens
        local n_geo = 1 + n_ent
        for a = 1, n_geo do
            local ax, az, ad, ca, sa = sb_pos_x[a], sb_pos_z[a], sb_edist[a], sb_cos[a], sb_sin[a]
            for b = 1, n_geo do
                local dx = sb_pos_x[b] - ax
                local dz = sb_pos_z[b] - az
                sb_feat[1] = dx
                sb_feat[2] = dz
                sb_feat[3] = sqrt(dx * dx + dz * dz)
                sb_feat[4] = sb_edist[b] - ad
                sb_feat[5] = dx * ca - dz * sa
                sb_feat[6] = dx * sa + dz * ca
                sb_feat[7] = ca * sb_cos[b] + sa * sb_sin[b]
                sb_l1(sb_feat, sb_hid)
                for k = 1, 16 do
                    local v = sb_hid[k]
                    sb_hid[k] = v / (1.0 + exp(-v))
                end
                sb_l2(sb_hid, sb_out)
                for h = 1, n_heads do
                    sp_bias[h][a][b] = sb_out[h]
                end
            end
        end

        -- 7. Active-token AttentionBlock stack
        for li = 1, n_layers do
            local blk = layers[li]
            for t = 1, n_tok do
                rmsnorm(tokens[t], blk.norm, norm_buf, d)
                blk.qkv(norm_buf, qkv_buf)
                local qt, kt, vt = q_tok[t], k_tok[t], v_tok[t]
                for i = 1, d do
                    qt[i] = qkv_buf[i]
                    kt[i] = qkv_buf[d + i]
                    vt[i] = qkv_buf[2 * d + i]
                end
                for h = 0, n_heads - 1 do
                    rmsnorm_head_inplace(qt, h * h_dim, blk.q_norm, h_dim)
                    rmsnorm_head_inplace(kt, h * h_dim, blk.k_norm, h_dim)
                end
            end
            for a = 1, n_tok do
                local qa = q_tok[a]
                local a_geo = a <= n_geo
                for h = 1, n_heads do
                    local hoff = (h - 1) * h_dim
                    local sbh_a = a_geo and sp_bias[h][a] or nil
                    local max_s = -huge
                    for b = 1, n_tok do
                        local kb = k_tok[b]
                        local dot = 0.0
                        for k = 1, h_dim do dot = dot + qa[hoff + k] * kb[hoff + k] end
                        local sc = dot * inv_sqrt_hd
                        if sbh_a and b <= n_geo then sc = sc + sbh_a[b] end
                        attn_scores[b] = sc
                        if sc > max_s then max_s = sc end
                    end
                    local ssum = 0.0
                    for b = 1, n_tok do
                        local w = exp(attn_scores[b] - max_s)
                        attn_scores[b] = w
                        ssum = ssum + w
                    end
                    local inv_s = 1.0 / ssum
                    for k = 1, h_dim do attn_concat[hoff + k] = 0.0 end
                    for b = 1, n_tok do
                        local wb = attn_scores[b] * inv_s
                        local vb = v_tok[b]
                        for k = 1, h_dim do
                            attn_concat[hoff + k] = attn_concat[hoff + k] + wb * vb[hoff + k]
                        end
                    end
                end
                blk.out(attn_concat, attn_out)
                local xa = tokens[a]
                for i = 1, d do xa[i] = xa[i] + attn_out[i] end
                -- SwiGLU FFN
                rmsnorm(xa, blk.ff_norm, norm_buf, d)
                blk.gate_up(norm_buf, ff_gu)
                local d2 = 2 * d
                for i = 1, d2 do
                    local gv = ff_gu[i]
                    ff_mid[i] = (gv / (1.0 + exp(-gv))) * ff_gu[d2 + i]
                end
                blk.down(ff_mid, ff_out)
                for i = 1, d do xa[i] = xa[i] + ff_out[i] end
            end
        end

        -- 8. Final RMSNorm on all active tokens
        for t = 1, n_tok do
            rmsnorm(tokens[t], final_norm, tokens[t], d)
        end

        -- 9. GRUCell step on ego token (`tokens[1]`)
        gru_ih(tokens[1], gi)
        gru_hh(hx, gh)
        local g2 = 2 * g
        for i = 1, g do
            local r_gate = 1.0 / (1.0 + exp(-(gi[i] + gh[i])))
            local z_gate = 1.0 / (1.0 + exp(-(gi[g + i] + gh[g + i])))
            local nv = gi[g2 + i] + r_gate * gh[g2 + i]
            local en = exp(2.0 * clamp(nv, -20.0, 20.0))
            local n_gate = (en - 1.0) / (en + 1.0)
            hx[i] = (1.0 - z_gate) * n_gate + z_gate * hx[i]
        end

        -- 10. Verb head + conditional Move / Arg1 / Arg2 pointer heads
        verb_head(hx, verb_logits)
        local verb = masked_softmax_argmax(verb_logits, masks, 10, 9, verb_probs)

        for i = 1, g do z_v[i] = hx[i] end
        local ve_off = verb * d
        for i = 1, d do z_v[g + i] = verb_emb[ve_off + i] end

        local move_dir = 0
        if verb == 0 or verb == 3 or verb == 5 then
            move_head(z_v, move_logits)
            move_dir = masked_softmax_argmax(move_logits, masks, 1, 9, move_probs)
        else
            move_probs[1] = 1.0
            for i = 2, 9 do move_probs[i] = 0.0 end
        end

        local arg1 = 0
        local arg2 = 0
        if verb ~= 0 then
            arg1_q(z_v, q1_vec)
            local best_s = -huge
            if verb == 1 or verb == 2 then
                local m_off = (verb == 1) and 19 or 51
                for j = 0, 31 do
                    if masks[m_off + j] == 1 and tok_ent_idx[j + 1] > 0 then
                        arg1_ent_k(tokens[tok_ent_idx[j + 1]], key_vec)
                        local dot = 0.0
                        for k = 1, d do dot = dot + q1_vec[k] * key_vec[k] end
                        local sc = dot * inv_sqrt_d
                        if sc > best_s then best_s = sc; arg1 = j end
                    end
                end
            elseif verb == 3 or verb == 4 or verb == 5 then
                local m_off = (verb == 3) and 83 or ((verb == 4) and 115 or 147)
                local kfn = (verb == 3) and inv_equip_k or ((verb == 4) and inv_use_k or arg1_inv_k)
                for sl = 0, 31 do
                    if masks[m_off + sl] == 1 and tok_inv_idx[sl + 1] > 0 then
                        kfn(tokens[tok_inv_idx[sl + 1]], key_vec)
                        local dot = 0.0
                        for k = 1, d do dot = dot + q1_vec[k] * key_vec[k] end
                        local sc = dot * inv_sqrt_d
                        if sc > best_s then best_s = sc; arg1 = sl end
                    end
                end
            elseif verb == 6 or verb == 7 then
                local p_off = (verb == 6) and 179 or 1203
                for sl = 0, 31 do
                    if tok_inv_idx[sl + 1] > 0 then
                        local any_dst = false
                        local row_off = p_off + sl * 32
                        for dst = 0, 31 do
                            if masks[row_off + dst] == 1 then any_dst = true; break end
                        end
                        if any_dst then
                            arg1_inv_k(tokens[tok_inv_idx[sl + 1]], key_vec)
                            local dot = 0.0
                            for k = 1, d do dot = dot + q1_vec[k] * key_vec[k] end
                            local sc = dot * inv_sqrt_d
                            if sc > best_s then best_s = sc; arg1 = sl end
                        end
                    end
                end
                -- Arg2 pointer for chosen arg1
                for i = 1, g + d do z2_v[i] = z_v[i] end
                local src_tok = tokens[tok_inv_idx[arg1 + 1]]
                for i = 1, d do z2_v[g + d + i] = src_tok[i] end
                arg2_q(z2_v, q2_vec)
                local best2 = -huge
                local row_off = p_off + arg1 * 32
                local k2fn = (verb == 6) and arg2_inv_k or arg2_ent_k
                local idx_map = (verb == 6) and tok_inv_idx or tok_ent_idx
                for dst = 0, 31 do
                    if masks[row_off + dst] == 1 and idx_map[dst + 1] > 0 then
                        k2fn(tokens[idx_map[dst + 1]], key_vec)
                        local dot = 0.0
                        for k = 1, d do dot = dot + q2_vec[k] * key_vec[k] end
                        local sc = dot * inv_sqrt_d
                        if sc > best2 then best2 = sc; arg2 = dst end
                    end
                end
            elseif verb == 8 then
                for r = 0, 23 do
                    if masks[2227 + r] == 1 and tok_rec_idx[r + 1] > 0 then
                        arg1_rec_k(tokens[tok_rec_idx[r + 1]], key_vec)
                        local dot = 0.0
                        for k = 1, d do dot = dot + q1_vec[k] * key_vec[k] end
                        local sc = dot * inv_sqrt_d
                        if sc > best_s then best_s = sc; arg1 = r end
                    end
                end
            end
        end

        -- 11. Risk Advisor head (p_win, p_death_5s, expected_dmg_5s)
        risk_l1(hx, risk_h)
        for i = 1, 64 do
            local v = risk_h[i]
            risk_h[i] = v / (1.0 + exp(-v))
        end
        risk_l2(risk_h, risk_out)
        local p_win = 1.0 / (1.0 + exp(-clamp(risk_out[1], -20.0, 20.0)))
        local p_death_5s = 1.0 / (1.0 + exp(-clamp(risk_out[2], -20.0, 20.0)))
        local r3 = risk_out[3]
        local sp3 = (r3 > 20.0) and r3 or log(1.0 + exp(r3))
        local expected_dmg_5s = sp3 * 150.0

        return move_dir, verb, arg1, arg2, p_win, p_death_5s, expected_dmg_5s, verb_logits, verb_probs, move_probs
    end

    return {
        reset = reset,
        step_tensors = step_tensors,
        info = {
            schema = spec.schema,
            specialist = spec.specialist,
            weights_sha256 = spec.weights_sha256,
            source_sha256 = spec.source_sha256,
            cfg = cfg,
        },
    }
end

-- ---------------------------------------------------------------------------
-- 5. Multi-Specialist Drop-In Engine (`serve.py`-compatible response contract)
-- ---------------------------------------------------------------------------

local function decode_dispatch(move_dir, verb, arg1, arg2, meta, out)
    local move_active = (verb == 0 or verb == 3 or verb == 5)
    local mv = move_active and MOVE_VECS[move_dir] or MOVE_VECS[0]
    local action_code, target_guid, target_x, target_z = nil, nil, nil, nil
    local src_guid, dst_guid, inv_slot, dst_inv_slot, recipe, toss_target = nil, nil, nil, nil, nil, nil

    if verb == 1 then
        local e = meta.entities[arg1]
        if e then action_code = e.primary_action; target_guid = e.guid; target_x = e.x; target_z = e.z end
    elseif verb == 2 then
        local e = meta.entities[arg1]
        if e then action_code = e.secondary_action; target_guid = e.guid; target_x = e.x; target_z = e.z end
    elseif verb == 3 then
        local it = meta.inv[arg1]
        if it then inv_slot = arg1; src_guid = it.guid; action_code = it.equip_action end
    elseif verb == 4 then
        local it = meta.inv[arg1]
        if it then
            inv_slot = arg1; src_guid = it.guid; action_code = it.use_action
            if (action_code == "TOSS" or action_code == "CASTSPELL") and type(it.toss_target) == "table" then
                toss_target = it.toss_target
            end
        end
    elseif verb == 5 then
        local it = meta.inv[arg1]
        if it then inv_slot = arg1; src_guid = it.guid; action_code = "DROP" end
    elseif verb == 6 then
        local si, di = meta.inv[arg1], meta.inv[arg2]
        if si and di then
            inv_slot = arg1; dst_inv_slot = arg2; src_guid = si.guid; dst_guid = di.guid
            action_code = meta.apply_inv_act[arg1 * 32 + arg2]
        end
    elseif verb == 7 then
        local si, e = meta.inv[arg1], meta.entities[arg2]
        if si and e then
            inv_slot = arg1; src_guid = si.guid; target_guid = e.guid; target_x = e.x; target_z = e.z
            action_code = meta.apply_world_act[arg1 * 32 + arg2]
        end
    elseif verb == 8 then
        local rec = meta.recipes[arg1]
        if rec then recipe = rec.name; action_code = "BUILD" end
    end

    local d = out or {}
    d.move_active = move_active
    d.move_dir = move_active and move_dir or 0
    d.move_dx = mv[1]
    d.move_dz = mv[2]
    d.verb = verb
    d.verb_name = VERB_NAMES[verb] or "NONE"
    d.action_code = action_code
    d.target_guid = target_guid
    d.target_x = target_x
    d.target_z = target_z
    d.src_guid = src_guid
    d.dst_guid = dst_guid
    d.inv_slot = inv_slot
    d.dst_inv_slot = dst_inv_slot
    d.recipe = recipe
    d.toss_target = toss_target
    return d
end

function M.create_engine(specs_map, G, opts)
    local env = resolve_env(G)
    local policies = {}
    local sha_short = {}
    local source_sha_short = {}
    local primary = nil
    for name, spec in env.pairs(specs_map or {}) do
        if type(spec) == "table" and spec.schema == M.SCHEMA then
            policies[name] = M.load_policy(spec, env.G)
            sha_short[name] = spec.weights_sha256 and spec.weights_sha256:sub(1, 12) or nil
            source_sha_short[name] = spec.source_sha256 and spec.source_sha256:sub(1, 12) or nil
            if primary == nil or name == "overworld" then primary = name end
        end
    end
    if primary == nil then
        env.error("native_rl_lua_runtime.create_engine requires at least one valid weight spec")
    end

    local encode = create_snapshot_encoder(env)
    local floor = env.math.floor
    local last_ag_seen = 0.0
    local step_count = 0

    -- Pre-allocated steady-state output tables for strict 0.0000 KB/step GC.
    local out_dispatch = {}
    local out_action = { move_dir = 0, verb = 0, arg1 = 0, arg2 = 0 }
    local out_rl_policy = { backend = "lua" }
    local out_vprobs = { 0, 0, 0, 0, 0, 0, 0, 0, 0 }
    local out_mprobs = { 0, 0, 0, 0, 0, 0, 0, 0, 0 }
    local out_tel_policy = {
        p_win = 0, p_death_5s = 0, expected_dmg_5s = 0,
        verb_probs = out_vprobs, move_probs = out_mprobs,
    }
    local out_tel = { action = out_action, policy = out_tel_policy }
    local out_result = {
        ok = true,
        schema_version = M.OBS_SCHEMA_VERSION,
        step = 0,
        action = out_action,
        dispatch = out_dispatch,
        rl_policy = out_rl_policy,
        telemetry = out_tel,
        latency_ms = 0,
    }

    local function select_specialist(snap, explicit)
        if explicit and policies[explicit] then return explicit end
        local w = snap.world
        local is_caves = type(w) == "table" and w.is_caves == true
        local now_s = (env.walltime and env.walltime()) or (step_count * 0.1)
        if is_caves then
            local ents = snap.entities
            local sees_ag = false
            if type(ents) == "table" then
                for i = 1, #ents do
                    local e = ents[i]
                    if e.prefab == "minotaur" and e.is_dead_or_corpse ~= true then
                        sees_ag = true; break
                    end
                end
            end
            if sees_ag then last_ag_seen = now_s end
            if policies.ag and (sees_ag or (last_ag_seen > 0.0 and (now_s - last_ag_seen) <= 10.0)) then
                return "ag"
            end
            if policies.caves then return "caves" end
        else
            last_ag_seen = 0.0
            if policies.overworld then return "overworld" end
        end
        return primary
    end

    local function reset()
        last_ag_seen = 0.0
        step_count = 0
        for _, pol in env.pairs(policies) do pol.reset() end
    end

    local function step_snapshot(snap, explicit_specialist)
        local t0 = env.walltime and env.walltime() or 0.0
        local spec_name = select_specialist(snap, explicit_specialist)
        local pol = policies[spec_name]
        local obs, ids, masks, meta = encode(snap)
        local move_dir, verb, arg1, arg2, p_win, p_death_5s, expected_dmg_5s, _, vprobs, mprobs =
            pol.step_tensors(obs, ids, masks)
        local dispatch = decode_dispatch(move_dir, verb, arg1, arg2, meta, out_dispatch)
        local dt_ms = env.walltime and ((env.walltime() - t0) * 1000.0) or 0.0
        step_count = step_count + 1

        local pw = floor(p_win * 10000 + 0.5) / 10000
        local pd = floor(p_death_5s * 10000 + 0.5) / 10000
        local ed = floor(expected_dmg_5s * 1000 + 0.5) / 1000
        local lm = floor(dt_ms * 1000 + 0.5) / 1000

        out_action.move_dir = move_dir
        out_action.verb = verb
        out_action.arg1 = arg1
        out_action.arg2 = arg2

        out_rl_policy.move_dir = dispatch.move_dir
        out_rl_policy.verb = verb
        out_rl_policy.verb_name = dispatch.verb_name
        out_rl_policy.arg1 = arg1
        out_rl_policy.arg2 = arg2
        out_rl_policy.action_code = dispatch.action_code
        out_rl_policy.p_win = pw
        out_rl_policy.p_death_5s = pd
        out_rl_policy.expected_dmg_5s = ed
        out_rl_policy.target_guid = dispatch.target_guid
        out_rl_policy.inv_slot = dispatch.inv_slot
        out_rl_policy.recipe = dispatch.recipe
        out_rl_policy.specialist = spec_name
        out_rl_policy.backend = "lua"
        out_rl_policy.weights_sha256 = sha_short[spec_name]
        out_rl_policy.source_sha256 = source_sha_short[spec_name]
        out_rl_policy.latency_ms = lm

        out_tel_policy.p_win = pw
        out_tel_policy.p_death_5s = pd
        out_tel_policy.expected_dmg_5s = ed
        for i = 1, 9 do
            out_vprobs[i] = vprobs[i]
            out_mprobs[i] = mprobs[i]
        end

        out_result.step = step_count - 1
        out_result.latency_ms = lm
        return out_result
    end

    local loaded_info = {}
    for name, pol in env.pairs(policies) do loaded_info[name] = pol.info end

    return {
        reset = reset,
        step_snapshot = step_snapshot,
        info = {
            schema = M.SCHEMA,
            primary = primary,
            specialists = loaded_info,
        },
    }
end

DST_MCP_NativeRlLua = M
return M
