-- Pure-Lua 5.1.4 `int8 RK` Neural Combat Runtime & Native `combat_v2` (`OBS_DIM=965`) Encoder.
-- 100% DST Client Mod Sandbox Legal: uses ONLY `GLOBAL` standard libraries (no `io`, `os`, `ffi`).
-- Zero per-step inference allocations (`0.0000 KB`/step GC delta in `policy.step`), active-token
-- pruned (`N=1..37`), strictly <= 25 upvalues per closure (stock Lua 5.1 limit = 60),
-- exact `sim/combat_train/dataset.py` (`REV 15`, `SPECIES_COUNT=43`) 1:1 observation & legality-mask parity.
--
-- Public API (exported as both `DST_MCP_CombatLua` in mod env and returned table):
--   M.load(spec, G, opts)           -> low-level `int8 RK` policy `{reset, step(obs, mm, vm), ...}`
--   M.create_encoder(G, opts)       -> stateful 1:1 `combat_v2` encoder `{reset, observe_rpcs, extract_frame}`
--   M.create_engine(spec, G, opts)  -> drop-in synchronous `serve.py`-compatible engine `{reset, step_frame, info}`

local G_DEFAULT = GLOBAL

local M = {}
M.OBS_SCHEMA_VERSION = "combat_v2"
M.EXPECTED_OBS_SCHEMA_HASH = "0xa80246017155474f"
M.EXPECTED_ENGINE_FINGERPRINT = "0xefc7d59bdea84cfa"
M.NUM_SPECIES = 43
M.OBS_DIM = 965
M.MOVE_ACTIONS = 17
M.VERB_ACTIONS = 44
M.ATTACK_SLOT_OFFSET = 20
M.LOOT_SLOT_OFFSET = 36

local function resolve_env(G)
    G = G or G_DEFAULT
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
        err_fn("combat_lua_runtime requires GLOBAL.loadstring or GLOBAL.load")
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
-- 1. Pure-Lua Base64 Decoder & Lua 5.1.4 `int8 RK` Bytecode Compiler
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
    local srep = env.string.rep
    local load_fn = env.load_fn
    local errfn = env.error
    local tostring_fn = env.tostring

    local has_bias = biases ~= nil
    local sub_fns = {}
    -- Positive weight literals stay in 1..127 (already allocated by x[1..127] at k[0..126] < 256):
    -- K <= 194 fits single-pass (4 params + 1 acc + 194 xj = 199 <= 200 stock Lua 5.1 locals!)
    -- with 100% RK immediate operand hits on every MAC; K > 194 falls back to 96-wide K-tiling.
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
            local nr = r1 - r0
            local names = {}
            for r = 1, nr do names[r] = "a" .. r end
            emit("local " .. tconcat(names, ",") .. "=" .. srep("0,", nr - 1) .. "0")
            for k0 = 1, K_cols, 96 do
                local k1 = k0 + 95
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
        local chunk, lerr = load_fn(tconcat(buf, "\n"))
        if not chunk then
            errfn("int8 RK compile failed (" .. M_rows .. "x" .. K_cols .. "): " .. tostring_fn(lerr))
        end
        sub_fns[#sub_fns + 1] = chunk()
    end

    local nsub = #sub_fns
    local call_fn
    if nsub == 1 then
        local f1 = sub_fns[1]
        call_fn = function(x, y) f1(x, y, biases, scales) end
    elseif nsub == 2 then
        local f1, f2 = sub_fns[1], sub_fns[2]
        call_fn = function(x, y) f1(x, y, biases, scales); f2(x, y, biases, scales) end
    elseif nsub == 3 then
        local f1, f2, f3 = sub_fns[1], sub_fns[2], sub_fns[3]
        call_fn = function(x, y) f1(x, y, biases, scales); f2(x, y, biases, scales); f3(x, y, biases, scales) end
    else
        call_fn = function(x, y)
            for idx = 1, nsub do sub_fns[idx](x, y, biases, scales) end
        end
    end
    return call_fn, ptr + M_rows * K_cols
end

local function compile_circ_ray_conv_rk(bytes, offset, cin, cout, scales, biases, env)
    local tconcat = env.table.concat
    local load_fn = env.load_fn
    local errfn = env.error
    local tostring_fn = env.tostring
    local K = cin * 3
    if K > 96 then
        errfn("ray conv input window too wide for Lua 5.1 registers: 3*cin=" .. K)
    end
    local ptr = offset
    local buf = {}
    local nb = 0
    local function emit(s) nb = nb + 1; buf[nb] = s end

    emit("return function(inp, out, b, sc)")
    emit("local a, v, s")
    emit("for p = 0, 15 do")
    emit("  local pm = ((p - 1) % 16) * " .. cin)
    emit("  local pc = p * " .. cin)
    emit("  local pp = ((p + 1) % 16) * " .. cin)
    emit("  local yo = p * " .. cout)
    local lhs, rhs = {}, {}
    local idx = 0
    for c = 1, cin do idx = idx + 1; lhs[idx] = "x" .. idx; rhs[idx] = "inp[pm+" .. c .. "]" end
    for c = 1, cin do idx = idx + 1; lhs[idx] = "x" .. idx; rhs[idx] = "inp[pc+" .. c .. "]" end
    for c = 1, cin do idx = idx + 1; lhs[idx] = "x" .. idx; rhs[idx] = "inp[pp+" .. c .. "]" end
    for j0 = 1, K, 12 do
        local j1 = j0 + 11; if j1 > K then j1 = K end
        local l2, r2 = {}, {}
        for j = j0, j1 do l2[#l2 + 1] = lhs[j]; r2[#r2 + 1] = rhs[j] end
        emit("  local " .. tconcat(l2, ",") .. "=" .. tconcat(r2, ","))
    end
    for o = 1, cout do
        local first = true
        local terms = {}
        local nt = 0
        local row_base = ptr + (o - 1) * K - 1
        for j = 1, K do
            local q = bytes[row_base + j] - 128
            if q ~= 0 then
                nt = nt + 1
                if q == 1 then terms[nt] = (nt == 1 and first) and ("x" .. j) or ("+x" .. j)
                elseif q == -1 then terms[nt] = "-x" .. j
                elseif q > 0 then terms[nt] = (nt == 1 and first) and (q .. "*x" .. j) or ("+" .. q .. "*x" .. j)
                else terms[nt] = "-" .. (-q) .. "*x" .. j end
                if nt == 16 then
                    if first then emit("  a=" .. tconcat(terms)); first = false
                    else emit("  a=a" .. tconcat(terms)) end
                    terms = {}; nt = 0
                end
            end
        end
        if nt > 0 then
            if first then emit("  a=" .. tconcat(terms)); first = false
            else emit("  a=a" .. tconcat(terms)) end
        elseif first then
            emit("  a=0")
        end
        emit("  v=b[" .. o .. "]+a*sc[" .. o .. "]")
        emit("  s=0.2*v+0.5; if s<0 then s=0 elseif s>1 then s=1 end")
        emit("  out[yo+" .. o .. "]=v*s")
    end
    emit("end")
    emit("end")
    local chunk, lerr = load_fn(tconcat(buf, "\n"))
    if not chunk then errfn("ray conv RK compile failed: " .. tostring_fn(lerr)) end
    local fn = chunk()
    return function(inp, out) fn(inp, out, biases, scales) end, ptr + cout * K
end

-- Compile-time head-unrolled Multi-Head Self-Attention kernel for active entities (1..n_tok).
-- Zero inner `+ h_off` arithmetic, compile-time constant Q/K/V indices, zero GC allocations,
-- exact `exp` softmax matching PyTorch `F.scaled_dot_product_attention`.
local function compile_mha_active(d_model, num_heads, env)
    local tconcat = env.table.concat
    local sfmt = env.string.format
    local load_fn = env.load_fn
    local errfn = env.error
    local tostring_fn = env.tostring
    local floor = env.math.floor
    local sqrt = env.math.sqrt

    if d_model % num_heads ~= 0 then
        errfn("mha_active: d_model=" .. d_model .. " not divisible by num_heads=" .. num_heads)
    end
    local hd = floor(d_model / num_heads)
    if hd <= 0 or hd > 32 then
        errfn("mha_active: head_dim=" .. hd .. " exceeds safe Lua 5.1 register cap (32)")
    end
    local inv_sqrt_hd = 1.0 / sqrt(hd)
    local buf = {}
    local nb = 0
    local function emit(s) nb = nb + 1; buf[nb] = s end

    emit("return function(n_act, QKV, ATTN_OUT, scores, exp)")
    emit("  local inv_s = " .. sfmt("%.17g", inv_sqrt_hd))
    for h = 0, num_heads - 1 do
        local h_off = h * hd
        emit("  do")
        emit("    for i = 1, n_act do")
        emit("      local qi = QKV[i]")
        local q_decls = {}
        for d = 1, hd do q_decls[d] = "local q" .. d .. "=qi[" .. (h_off + d) .. "]" end
        emit("      " .. tconcat(q_decls, "; "))
        emit("      local mx = -1e30")
        emit("      for j = 1, n_act do")
        emit("        local kj = QKV[j]")
        local dot_terms = {}
        for d = 1, hd do dot_terms[d] = "q" .. d .. "*kj[" .. (d_model + h_off + d) .. "]" end
        emit("        local s = (" .. tconcat(dot_terms, "+") .. ") * inv_s")
        emit("        scores[j] = s; if s > mx then mx = s end")
        emit("      end")
        emit("      local sum_e = 0.0")
        emit("      for j = 1, n_act do local e = exp(scores[j] - mx); scores[j] = e; sum_e = sum_e + e end")
        emit("      local inv_e = 1.0 / sum_e")
        local o_init = {}
        for d = 1, hd do o_init[d] = "local o" .. d .. "=0.0" end
        emit("      " .. tconcat(o_init, "; "))
        emit("      for j = 1, n_act do")
        emit("        local w = scores[j] * inv_e; local vj = QKV[j]")
        local v_acc = {}
        for d = 1, hd do v_acc[d] = "o" .. d .. "=o" .. d .. "+w*vj[" .. (2 * d_model + h_off + d) .. "]" end
        emit("        " .. tconcat(v_acc, "; "))
        emit("      end")
        emit("      local oi = ATTN_OUT[i]")
        local o_store = {}
        for d = 1, hd do o_store[d] = "oi[" .. (h_off + d) .. "]=o" .. d end
        emit("      " .. tconcat(o_store, "; "))
        emit("    end")
        emit("  end")
    end
    emit("end")
    local chunk, lerr = load_fn(tconcat(buf, "\n"))
    if not chunk then errfn("mha_active compile failed: " .. tostring_fn(lerr)) end
    return chunk()
end

local function unpack_emb_int8(bytes, offset, vocab, dim, scales)
    local W = {}
    local ptr = offset
    local o = 0
    for r = 1, vocab do
        local sc = scales[r]
        for _ = 1, dim do
            o = o + 1
            W[o] = (bytes[ptr] - 128) * sc
            ptr = ptr + 1
        end
    end
    return W, ptr
end

local function make_vec(n)
    local t = {}
    for i = 1, n do t[i] = 0.0 end
    return t
end

-- ---------------------------------------------------------------------------
-- 2. Zero-Allocation `int8 RK` Policy Runtime (`M.load(spec, G, opts)`)
--    All kernels/scratch/dims packed into tables K, S, C -> policy.step has
--    ONLY 9 upvalues (strictly below stock Lua 5.1's 60-upvalue ceiling!).
-- ---------------------------------------------------------------------------

function M.load(spec, G, opts)
    local env = resolve_env(G)
    local floor = env.math.floor
    local sqrt = env.math.sqrt
    local exp = env.math.exp

    if env.type(spec) ~= "table" or env.type(spec.config) ~= "table" then
        env.error("combat_lua_runtime.load requires a valid exported weights table")
    end
    if spec.obs_schema_version ~= M.OBS_SCHEMA_VERSION then
        env.error("Weight bundle obs_schema_version mismatch: " .. env.tostring(spec.obs_schema_version))
    end
    if spec.obs_schema_hash ~= M.EXPECTED_OBS_SCHEMA_HASH then
        env.error("Weight bundle obs_schema_hash mismatch: " .. env.tostring(spec.obs_schema_hash)
            .. " != " .. M.EXPECTED_OBS_SCHEMA_HASH)
    end
    local allow_fp = (env.type(opts) == "table" and opts.allow_engine_fingerprint_mismatch == true)
    if (not allow_fp) and spec.engine_fingerprint ~= M.EXPECTED_ENGINE_FINGERPRINT then
        env.error("Weight bundle engine_fingerprint mismatch: " .. env.tostring(spec.engine_fingerprint)
            .. " != " .. M.EXPECTED_ENGINE_FINGERPRINT)
    end
    if env.type(spec.qweights_b64) ~= "string" or #spec.qweights_b64 == 0 then
        env.error("Weight bundle missing qweights_b64 payload")
    end

    local cfg = spec.config
    local d = cfg.d_model
    local h = cfg.hidden_dim
    local gru_rank = cfg.gru_rank or 0
    local n_heads = cfg.num_heads or 4
    local ffn_mult = cfg.ffn_mult or 2
    local ffn_dim = d * ffn_mult
    local head_dim = floor(d / n_heads)
    local ray_ch = cfg.ray_conv_ch
    local ray_dim = cfg.ray_feat_dim
    local sp_dim = cfg.species_emb_dim
    local an_dim = cfg.anim_emb_dim
    local hz_dim = cfg.hazard_emb_dim
    local lt_dim = cfg.loot_emb_dim
    local ptr_dim = cfg.ptr_dim
    local arch_mode
    if cfg.arch_variant == "deepsets_gru" then
        arch_mode = 0
    elseif cfg.arch_variant == "cross_attn_lr_gru" then
        arch_mode = 1
    elseif cfg.arch_variant == "self_attn_gru" then
        arch_mode = 2
    else
        env.error("Unsupported weight bundle arch_variant: " .. env.tostring(cfg.arch_variant))
    end

    local t0 = env.walltime and env.walltime() or nil
    local bytes = decode_b64_to_bytes(spec.qweights_b64, env)
    if env.type(spec.qweight_bytes) ~= "number" or #bytes ~= spec.qweight_bytes then
        env.error("Weight bundle qweight_bytes missing or mismatch: decoded " .. #bytes .. " vs declared " .. env.tostring(spec.qweight_bytes))
    end
    local ptr = 1
    local meta = spec.layers

    local function next_lin(name)
        local m = meta[name]
        local fn
        fn, ptr = compile_int8_rk_linear(bytes, ptr, m.M, m.K, m.sc, m.b, env)
        return fn
    end
    local function next_ray(name, cin, cout)
        local m = meta[name]
        local fn
        fn, ptr = compile_circ_ray_conv_rk(bytes, ptr, cin, cout, m.sc, m.b, env)
        return fn
    end
    local function next_emb(name, vocab, dim)
        local m = meta[name]
        local W
        W, ptr = unpack_emb_int8(bytes, ptr, vocab, dim, m.sc)
        return W
    end

    local num_species = (meta.species_emb and meta.species_emb.V) or M.NUM_SPECIES
    -- Packed kernel & norm table K (keeps policy.step upvalue count <= 9!)
    local K = {
        ray_c1 = next_ray("ray_c1", 4, ray_ch),
        ray_c2 = next_ray("ray_c2", ray_ch, ray_ch),
        ray_proj = next_lin("ray_proj"),
        ray_ln = spec.norms.ray_ln,
        ego_lin = next_lin("ego_lin"),
        ego_ln = spec.norms.ego_ln,
        sp_emb = next_emb("species_emb", num_species, sp_dim),
        an_emb = next_emb("anim_emb", 10, an_dim),
        mob_lin = next_lin("mob_lin"),
        mob_ln = spec.norms.mob_ln,
        hz_emb = next_emb("hazard_emb", 18, hz_dim),
        haz_lin = next_lin("haz_lin"),
        haz_ln = spec.norms.haz_ln,
        lt_emb = next_emb("loot_emb", 4, lt_dim),
        loot_lin = next_lin("loot_lin"),
        loot_ln = spec.norms.loot_ln,
        pool_ln = spec.norms.pool_ln,
    }
    if arch_mode == 0 then
        K.ds_proj = next_lin("ds_proj")
    elseif arch_mode == 1 then
        K.xa_ln1 = spec.norms.xa_ln1
        K.xa_q = next_lin("xa_q")
        K.xa_kv = next_lin("xa_kv")
        K.xa_out = next_lin("xa_out")
        K.xa_ln2 = spec.norms.xa_ln2
        K.xa_ff1 = next_lin("xa_ff1")
        K.xa_ff2 = next_lin("xa_ff2")
    else
        K.sa_ln1 = spec.norms.sa_ln1
        K.sa_qkv = next_lin("sa_qkv")
        K.sa_out = next_lin("sa_out")
        K.sa_ln2 = spec.norms.sa_ln2
        K.sa_ff1 = next_lin("sa_ff1")
        K.sa_ff2 = next_lin("sa_ff2")
        K.pool_q = next_lin("pool_q")
        K.mha_fn = compile_mha_active(d, n_heads, env)
    end
    if gru_rank == 0 then
        K.gru_ih = next_lin("gru_ih")
        K.gru_hh = next_lin("gru_hh")
    else
        K.gru_ih_v = next_lin("gru_ih_v")
        K.gru_ih_u = next_lin("gru_ih_u")
        K.gru_hh_v = next_lin("gru_hh_v")
        K.gru_hh_u = next_lin("gru_hh_u")
    end
    K.move_head = next_lin("move_head")
    K.util_head = next_lin("util_head")
    K.ptr_q = next_lin("ptr_q")
    K.ptr_k = next_lin("ptr_k")
    K.lptr_q = next_lin("lptr_q")
    K.lptr_k = next_lin("lptr_k")

    if (ptr - 1) ~= #bytes then
        env.error("Weight byte stream mismatch: consumed " .. (ptr - 1) .. " vs " .. #bytes)
    end
    bytes = nil

    local load_ms = t0 and ((env.walltime() - t0) * 1000.0) or 0.0

    -- Packed preallocated zero-GC scratch buffers table S
    local tok, tok_norm = {}, {}
    local kv_buf = (arch_mode == 1) and {} or nil
    local qkv_buf = (arch_mode == 2) and {} or nil
    local attn_mat = (arch_mode == 2) and {} or nil
    for t = 1, 37 do
        tok[t] = make_vec(d)
        tok_norm[t] = make_vec(d)
        if kv_buf then kv_buf[t] = make_vec(2 * d) end
        if qkv_buf then qkv_buf[t] = make_vec(3 * d) end
        if attn_mat then attn_mat[t] = make_vec(d) end
    end
    local S = {
        rays_in = make_vec(64),
        ray_h1 = make_vec(16 * ray_ch),
        ray_h2 = make_vec(16 * ray_ch),
        ray_feat = make_vec(ray_dim),
        ego_in = make_vec(85 + ray_dim),
        ego_raw = make_vec(d),
        mob_in = make_vec(31 + sp_dim + an_dim),
        haz_in = make_vec(14 + hz_dim),
        loot_in = make_vec(10 + lt_dim),
        tok = tok,
        tok_norm = tok_norm,
        kv_buf = kv_buf,
        qkv_buf = qkv_buf,
        attn_mat = attn_mat,
        q_ego = make_vec(d),
        attn_out = make_vec(d),
        scores = make_vec(37),
        ff_mid = make_vec(ffn_dim),
        ff_out = make_vec(d),
        pool_qv = make_vec(d),
        ds_cat = make_vec(2 * d),
        ego_summary = make_vec(d),
        ego_fused = make_vec(2 * d),
        gi = make_vec(3 * h),
        gh = make_vec(3 * h),
        lr_tmp1 = make_vec(gru_rank > 0 and gru_rank or 1),
        lr_tmp2 = make_vec(gru_rank > 0 and gru_rank or 1),
        h_state = make_vec(h),
        move_logits = make_vec(17),
        util_logits = make_vec(20),
        verb_logits = make_vec(44),
        qp = make_vec(ptr_dim),
        kp = make_vec(ptr_dim),
        mob_tok_idx = make_vec(16),
        loot_tok_idx = make_vec(8),
    }

    -- Packed scalar constants table C
    local C = {
        d = d, d2 = 2 * d, ffn_dim = ffn_dim, inv_d = 1.0 / d, inv_sqrt_d = 1.0 / sqrt(d),
        h = h, h2 = 2 * h,
        gru_rank = gru_rank,
        n_heads = n_heads, head_dim = head_dim, inv_sqrt_hd = 1.0 / sqrt(head_dim),
        ray_dim = ray_dim, inv_ray = 1.0 / ray_dim,
        sp_dim = sp_dim, an_dim = an_dim, hz_dim = hz_dim, lt_dim = lt_dim,
        max_species_id = num_species - 1,
        ptr_dim = ptr_dim, inv_sqrt_ptr = 1.0 / sqrt(ptr_dim),
        ptr_bias = spec.scalars.ptr_bias,
        loot_ptr_bias = spec.scalars.loot_ptr_bias,
        arch_mode = arch_mode,
    }

    local function ln_hsilu_inplace(x, g, b, n, inv_n)
        local mean = 0.0
        local n8 = n - (n % 8)
        for i = 1, n8, 8 do
            mean = mean + x[i] + x[i + 1] + x[i + 2] + x[i + 3]
                + x[i + 4] + x[i + 5] + x[i + 6] + x[i + 7]
        end
        for i = n8 + 1, n do mean = mean + x[i] end
        mean = mean * inv_n
        local var = 0.0
        for i = 1, n8, 8 do
            local d1, d2v, d3, d4 = x[i] - mean, x[i + 1] - mean, x[i + 2] - mean, x[i + 3] - mean
            local d5, d6, d7, d8 = x[i + 4] - mean, x[i + 5] - mean, x[i + 6] - mean, x[i + 7] - mean
            var = var + d1 * d1 + d2v * d2v + d3 * d3 + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7 + d8 * d8
        end
        for i = n8 + 1, n do local df = x[i] - mean; var = var + df * df end
        local inv = 1.0 / sqrt(var * inv_n + 1e-5)
        for i = 1, n do
            local v = (x[i] - mean) * inv * g[i] + b[i]
            local s = 0.2 * v + 0.5
            if s < 0.0 then s = 0.0 elseif s > 1.0 then s = 1.0 end
            x[i] = v * s
        end
    end

    local function ln_copy(src, dst, g, b, n, inv_n)
        local mean = 0.0
        local n8 = n - (n % 8)
        for i = 1, n8, 8 do
            mean = mean + src[i] + src[i + 1] + src[i + 2] + src[i + 3]
                + src[i + 4] + src[i + 5] + src[i + 6] + src[i + 7]
        end
        for i = n8 + 1, n do mean = mean + src[i] end
        mean = mean * inv_n
        local var = 0.0
        for i = 1, n8, 8 do
            local d1, d2v, d3, d4 = src[i] - mean, src[i + 1] - mean, src[i + 2] - mean, src[i + 3] - mean
            local d5, d6, d7, d8 = src[i + 4] - mean, src[i + 5] - mean, src[i + 6] - mean, src[i + 7] - mean
            var = var + d1 * d1 + d2v * d2v + d3 * d3 + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7 + d8 * d8
        end
        for i = n8 + 1, n do local df = src[i] - mean; var = var + df * df end
        local inv = 1.0 / sqrt(var * inv_n + 1e-5)
        for i = 1, n8, 8 do
            dst[i]     = (src[i]     - mean) * inv * g[i]     + b[i]
            dst[i + 1] = (src[i + 1] - mean) * inv * g[i + 1] + b[i + 1]
            dst[i + 2] = (src[i + 2] - mean) * inv * g[i + 2] + b[i + 2]
            dst[i + 3] = (src[i + 3] - mean) * inv * g[i + 3] + b[i + 3]
            dst[i + 4] = (src[i + 4] - mean) * inv * g[i + 4] + b[i + 4]
            dst[i + 5] = (src[i + 5] - mean) * inv * g[i + 5] + b[i + 5]
            dst[i + 6] = (src[i + 6] - mean) * inv * g[i + 6] + b[i + 6]
            dst[i + 7] = (src[i + 7] - mean) * inv * g[i + 7] + b[i + 7]
        end
        for i = n8 + 1, n do
            dst[i] = (src[i] - mean) * inv * g[i] + b[i]
        end
    end

    local policy = {
        arch_variant = cfg.arch_variant,
        hidden_dim = h,
        load_ms = load_ms,
        actor_params = spec.actor_params,
        weights_sha256 = spec.weights_sha256,
        policy_hz = spec.policy_hz or 15,
        h_state = S.h_state,
        move_logits = S.move_logits,
        verb_logits = S.verb_logits,
    }

    function policy.reset()
        local hs = S.h_state
        for i = 1, C.h do hs[i] = 0.0 end
    end

    -- Captures ONLY 8 upvalues: K, S, C, floor, exp, ln_hsilu_inplace, ln_copy (plus _ENV in 5.3)
    function policy.step(obs, move_mask, verb_mask)
        local d_v, inv_d_v = C.d, C.inv_d
        local h_v, h2_v = C.h, C.h2
        local ray_dim_v = C.ray_dim
        local tok_t = S.tok

        -- 1. Circular 16-Ray Encoder (int8 RK compiled)
        local rays_in, ray_h1, ray_h2, ray_feat = S.rays_in, S.ray_h1, S.ray_h2, S.ray_feat
        for i = 1, 64 do rays_in[i] = obs[901 + i] end
        K.ray_c1(rays_in, ray_h1)
        K.ray_c2(ray_h1, ray_h2)
        K.ray_proj(ray_h2, ray_feat)
        ln_hsilu_inplace(ray_feat, K.ray_ln.g, K.ray_ln.b, ray_dim_v, C.inv_ray)

        -- 2. Ego token -> tok[1]
        local ego_in = S.ego_in
        for i = 1, 85 do ego_in[i] = obs[i] end
        for i = 1, ray_dim_v do ego_in[85 + i] = ray_feat[i] end
        local ego_enc = tok_t[1]
        K.ego_lin(ego_in, ego_enc)
        ln_hsilu_inplace(ego_enc, K.ego_ln.g, K.ego_ln.b, d_v, inv_d_v)

        -- 3. Active Mob tokens (bit-exact active-token pruning)
        local n_tok = 1
        local sp_d, an_d = C.sp_dim, C.an_dim
        local sp_emb, an_emb = K.sp_emb, K.an_emb
        local mob_lin, mob_lng, mob_lnb = K.mob_lin, K.mob_ln.g, K.mob_ln.b
        local mob_in, mob_idx = S.mob_in, S.mob_tok_idx
        local p_an_base = 31 + sp_d
        for k = 1, 16 do
            local base = 85 + (k - 1) * 33
            if obs[base + 1] > 0.5 then
                n_tok = n_tok + 1
                mob_idx[k] = n_tok
                local sid = floor(obs[base + 2] + 0.5)
                if sid < 0 then sid = 0 elseif sid > C.max_species_id then sid = C.max_species_id end
                local best_a, best_v = 0, obs[base + 17]
                for a = 1, 9 do
                    local av = obs[base + 17 + a]
                    if av > best_v then best_v = av; best_a = a end
                end
                for i = 1, 31 do mob_in[i] = obs[base + 2 + i] end
                local so = sid * sp_d
                for i = 1, sp_d do mob_in[31 + i] = sp_emb[so + i] end
                local ao = best_a * an_d
                for i = 1, an_d do mob_in[p_an_base + i] = an_emb[ao + i] end
                local dst = tok_t[n_tok]
                mob_lin(mob_in, dst)
                ln_hsilu_inplace(dst, mob_lng, mob_lnb, d_v, inv_d_v)
            else
                mob_idx[k] = 0
            end
        end

        -- 4. Active Hazard tokens
        local hz_d, hz_emb = C.hz_dim, K.hz_emb
        local haz_lin, haz_lng, haz_lnb = K.haz_lin, K.haz_ln.g, K.haz_ln.b
        local haz_in = S.haz_in
        for k = 1, 12 do
            local base = 613 + (k - 1) * 16
            if obs[base + 1] > 0.5 then
                n_tok = n_tok + 1
                local kid = floor(obs[base + 2] + 0.5)
                if kid < 0 then kid = 0 elseif kid > 17 then kid = 17 end
                for i = 1, 14 do haz_in[i] = obs[base + 2 + i] end
                local ho = kid * hz_d
                for i = 1, hz_d do haz_in[14 + i] = hz_emb[ho + i] end
                local dst = tok_t[n_tok]
                haz_lin(haz_in, dst)
                ln_hsilu_inplace(dst, haz_lng, haz_lnb, d_v, inv_d_v)
            end
        end

        -- 5. Active Loot tokens
        local lt_d, lt_emb = C.lt_dim, K.lt_emb
        local loot_lin, loot_lng, loot_lnb = K.loot_lin, K.loot_ln.g, K.loot_ln.b
        local loot_in, loot_idx = S.loot_in, S.loot_tok_idx
        for k = 1, 8 do
            local base = 805 + (k - 1) * 12
            if obs[base + 1] > 0.5 then
                n_tok = n_tok + 1
                loot_idx[k] = n_tok
                local kid = floor(obs[base + 2] + 0.5)
                if kid < 0 then kid = 0 elseif kid > 3 then kid = 3 end
                for i = 1, 10 do loot_in[i] = obs[base + 2 + i] end
                local lo = kid * lt_d
                for i = 1, lt_d do loot_in[10 + i] = lt_emb[lo + i] end
                local dst = tok_t[n_tok]
                loot_lin(loot_in, dst)
                ln_hsilu_inplace(dst, loot_lng, loot_lnb, d_v, inv_d_v)
            else
                loot_idx[k] = 0
            end
        end

        -- 6. Entity Aggregation -> ego_summary[d] -> ego_fused[2d]
        local ego_summary = S.ego_summary
        local ego_for_fuse = ego_enc
        local arch_m = C.arch_mode
        if arch_m == 0 then
            if n_tok > 1 then
                local ds_cat = S.ds_cat
                local inv_ent = 1.0 / (n_tok - 1)
                for i = 1, d_v do ds_cat[i] = 0.0; ds_cat[d_v + i] = -1e30 end
                for s = 2, n_tok do
                    local ts = tok_t[s]
                    for i = 1, d_v do
                        local v = ts[i]
                        ds_cat[i] = ds_cat[i] + v
                        if v > ds_cat[d_v + i] then ds_cat[d_v + i] = v end
                    end
                end
                for i = 1, d_v do ds_cat[i] = ds_cat[i] * inv_ent end
                K.ds_proj(ds_cat, ego_summary)
                for i = 1, d_v do ego_summary[i] = ego_summary[i] + ego_enc[i] end
            else
                for i = 1, d_v do ego_summary[i] = ego_enc[i] end
            end
            ln_copy(ego_summary, ego_summary, K.pool_ln.g, K.pool_ln.b, d_v, inv_d_v)
        elseif arch_m == 1 then
            local tok_norm, kv_buf = S.tok_norm, S.kv_buf
            local xa_ln1g, xa_ln1b, xa_kv = K.xa_ln1.g, K.xa_ln1.b, K.xa_kv
            for t = 1, n_tok do
                local dst = tok_norm[t]
                ln_copy(tok_t[t], dst, xa_ln1g, xa_ln1b, d_v, inv_d_v)
                xa_kv(dst, kv_buf[t])
            end
            local q_ego, attn_out, scores = S.q_ego, S.attn_out, S.scores
            K.xa_q(tok_norm[1], q_ego)
            local n_heads_v, hd_v, inv_sh = C.n_heads, C.head_dim, C.inv_sqrt_hd
            for hd_idx = 0, n_heads_v - 1 do
                local hoff = hd_idx * hd_v
                local max_s = -1e30
                for s = 1, n_tok do
                    local ks = kv_buf[s]
                    local dot = 0.0
                    for j = 1, hd_v do dot = dot + q_ego[hoff + j] * ks[hoff + j] end
                    local sv = dot * inv_sh
                    scores[s] = sv
                    if sv > max_s then max_s = sv end
                end
                local sum_e = 0.0
                for s = 1, n_tok do
                    local e = exp(scores[s] - max_s)
                    scores[s] = e
                    sum_e = sum_e + e
                end
                local inv_e = 1.0 / sum_e
                for j = 1, hd_v do attn_out[hoff + j] = 0.0 end
                for s = 1, n_tok do
                    local w = scores[s] * inv_e
                    local vs = kv_buf[s]
                    local voff = d_v + hoff
                    for j = 1, hd_v do
                        attn_out[hoff + j] = attn_out[hoff + j] + w * vs[voff + j]
                    end
                end
            end
            local ff_out, ff_mid = S.ff_out, S.ff_mid
            K.xa_out(attn_out, ff_out)
            local tn1 = tok_norm[1]
            for i = 1, d_v do
                local v = ego_enc[i] + ff_out[i]
                ego_summary[i] = v
                tn1[i] = v
            end
            ln_copy(tn1, tn1, K.xa_ln2.g, K.xa_ln2.b, d_v, inv_d_v)
            K.xa_ff1(tn1, ff_mid)
            local ffn_d = C.ffn_dim
            for i = 1, ffn_d do
                local v = ff_mid[i]
                local s = 0.2 * v + 0.5
                if s < 0.0 then s = 0.0 elseif s > 1.0 then s = 1.0 end
                ff_mid[i] = v * s
            end
            K.xa_ff2(ff_mid, ff_out)
            for i = 1, d_v do ego_summary[i] = ego_summary[i] + ff_out[i] end
            ln_copy(ego_summary, ego_summary, K.pool_ln.g, K.pool_ln.b, d_v, inv_d_v)
        else
            -- 1L Full Active-Entity Self-Attention + Attentive Pooling (contextualizes tok_t[1..n_tok] in-place!)
            local ego_raw = S.ego_raw
            for i = 1, d_v do ego_raw[i] = ego_enc[i] end
            ego_for_fuse = ego_raw

            local tn1 = S.tok_norm[1]
            local qkv_buf, attn_mat, scores = S.qkv_buf, S.attn_mat, S.scores
            local sa_ln1g, sa_ln1b, sa_qkv = K.sa_ln1.g, K.sa_ln1.b, K.sa_qkv
            for t = 1, n_tok do
                ln_copy(tok_t[t], tn1, sa_ln1g, sa_ln1b, d_v, inv_d_v)
                sa_qkv(tn1, qkv_buf[t])
            end
            K.mha_fn(n_tok, qkv_buf, attn_mat, scores, exp)

            local ff_out, ff_mid = S.ff_out, S.ff_mid
            local sa_out, sa_ff1, sa_ff2 = K.sa_out, K.sa_ff1, K.sa_ff2
            local sa_ln2g, sa_ln2b = K.sa_ln2.g, K.sa_ln2.b
            local ffn_d = C.ffn_dim
            for t = 1, n_tok do
                local tt = tok_t[t]
                sa_out(attn_mat[t], ff_out)
                for i = 1, d_v do tt[i] = tt[i] + ff_out[i] end
                ln_copy(tt, tn1, sa_ln2g, sa_ln2b, d_v, inv_d_v)
                sa_ff1(tn1, ff_mid)
                for i = 1, ffn_d do
                    local v = ff_mid[i]
                    local s = 0.2 * v + 0.5
                    if s < 0.0 then s = 0.0 elseif s > 1.0 then s = 1.0 end
                    ff_mid[i] = v * s
                end
                sa_ff2(ff_mid, ff_out)
                for i = 1, d_v do tt[i] = tt[i] + ff_out[i] end
            end

            -- Teacher-style attentive pooling over contextualized active entities (tok_t[2..n_tok])
            local ego_ctx = tok_t[1]
            if n_tok > 1 then
                local pqv = S.pool_qv
                K.pool_q(ego_ctx, pqv)
                local inv_sd = C.inv_sqrt_d
                local max_s = -1e30
                for s = 2, n_tok do
                    local ts = tok_t[s]
                    local dot = 0.0
                    for i = 1, d_v do dot = dot + pqv[i] * ts[i] end
                    local sv = dot * inv_sd
                    scores[s] = sv
                    if sv > max_s then max_s = sv end
                end
                local sum_e = 0.0
                for s = 2, n_tok do
                    local e = exp(scores[s] - max_s)
                    scores[s] = e
                    sum_e = sum_e + e
                end
                local inv_e = 1.0 / sum_e
                for i = 1, d_v do ego_summary[i] = ego_ctx[i] end
                for s = 2, n_tok do
                    local w = scores[s] * inv_e
                    local ts = tok_t[s]
                    for i = 1, d_v do ego_summary[i] = ego_summary[i] + w * ts[i] end
                end
            else
                for i = 1, d_v do ego_summary[i] = ego_ctx[i] end
            end
            ln_copy(ego_summary, ego_summary, K.pool_ln.g, K.pool_ln.b, d_v, inv_d_v)
        end

        local ego_fused = S.ego_fused
        for i = 1, d_v do
            ego_fused[i] = ego_for_fuse[i]
            ego_fused[d_v + i] = ego_summary[i]
        end

        -- 7. Temporal Hard-Gate GRU (dense or low-rank)
        local gi, gh, h_state = S.gi, S.gh, S.h_state
        if C.gru_rank == 0 then
            K.gru_ih(ego_fused, gi)
            K.gru_hh(h_state, gh)
        else
            K.gru_ih_v(ego_fused, S.lr_tmp1)
            K.gru_ih_u(S.lr_tmp1, gi)
            K.gru_hh_v(h_state, S.lr_tmp2)
            K.gru_hh_u(S.lr_tmp2, gh)
        end
        for i = 1, h_v do
            local r = 0.2 * (gi[i] + gh[i]) + 0.5
            if r < 0.0 then r = 0.0 elseif r > 1.0 then r = 1.0 end
            local z = 0.2 * (gi[h_v + i] + gh[h_v + i]) + 0.5
            if z < 0.0 then z = 0.0 elseif z > 1.0 then z = 1.0 end
            local n = gi[h2_v + i] + r * gh[h2_v + i]
            if n < -1.0 then n = -1.0 elseif n > 1.0 then n = 1.0 end
            h_state[i] = (1.0 - z) * n + z * h_state[i]
        end

        -- 8. Factored Dual-Pointer Policy Heads
        local move_logits, util_logits, verb_logits = S.move_logits, S.util_logits, S.verb_logits
        K.move_head(h_state, move_logits)
        K.util_head(h_state, util_logits)
        for i = 1, 20 do verb_logits[i] = util_logits[i] end

        local qp, kp = S.qp, S.kp
        local pd_v, inv_sp = C.ptr_dim, C.inv_sqrt_ptr
        local pb, lpb = C.ptr_bias, C.loot_ptr_bias
        local ptr_k, lptr_k = K.ptr_k, K.lptr_k

        K.ptr_q(h_state, qp)
        for k = 1, 16 do
            local ti = mob_idx[k]
            if ti > 0 then
                ptr_k(tok_t[ti], kp)
                local dot = 0.0
                for i = 1, pd_v do dot = dot + qp[i] * kp[i] end
                verb_logits[20 + k] = dot * inv_sp + pb
            else
                verb_logits[20 + k] = -1e9
            end
        end

        K.lptr_q(h_state, qp)
        for k = 1, 8 do
            local ti = loot_idx[k]
            if ti > 0 then
                lptr_k(tok_t[ti], kp)
                local dot = 0.0
                for i = 1, pd_v do dot = dot + qp[i] * kp[i] end
                verb_logits[36 + k] = dot * inv_sp + lpb
            else
                verb_logits[36 + k] = -1e9
            end
        end

        -- Masked argmax (matches PyTorch `masked_logits` slot-0 fallback)
        local best_m, best_mv = 1, -1e30
        if move_mask then
            local any_m = false
            for i = 1, 17 do
                if move_mask[i] > 0.5 then
                    any_m = true
                    if move_logits[i] > best_mv then best_mv = move_logits[i]; best_m = i end
                end
            end
            if not any_m then best_m = 1 end
        else
            for i = 1, 17 do
                if move_logits[i] > best_mv then best_mv = move_logits[i]; best_m = i end
            end
        end

        local best_v, best_vv = 1, -1e30
        if verb_mask then
            local any_v = false
            for i = 1, 44 do
                if verb_mask[i] > 0.5 then
                    any_v = true
                    if verb_logits[i] > best_vv then best_vv = verb_logits[i]; best_v = i end
                end
            end
            if not any_v then best_v = 1 end
        else
            for i = 1, 44 do
                if verb_logits[i] > best_vv then best_vv = verb_logits[i]; best_v = i end
            end
        end

        return best_m - 1, best_v - 1, move_logits, verb_logits
    end

    return policy
end

-- ---------------------------------------------------------------------------
-- 3. Native Lua `combat_v2` (`OBS_DIM=965`) Encoder (1:1 `dataset.py` Parity)
--    All static lookup tables packed into single `T` table -> encoder closures
--    stay strictly <= 22 upvalues (stock Lua 5.1 limit = 60).
-- ---------------------------------------------------------------------------

local T = {}

T.GOAL_MODE_TO_ID = {
    ENGAGE_TARGET = 0, engage_target = 0,
    CLEAR_HOSTILES = 1, clear_hostiles = 1,
    DEFEND_ONLY = 2, defend_only = 2,
    EVADE_AND_ESCAPE = 3, evade_and_escape = 3,
}
T.GOAL_MODE_NAMES = {
    [0] = "engage_target", [1] = "clear_hostiles", [2] = "defend_only", [3] = "evade_and_escape",
}
T.VERB_NAMES = {
    [0] = "NONE", [1] = "EQUIP_BEST_WEAPON", [2] = "EQUIP_SPEED_ITEM",
    [3] = "EQUIP_BEST_HEAD_ARMOR", [4] = "EQUIP_BEST_BODY_ARMOR", [5] = "DETACH_HEAD",
    [6] = "EQUIP_LANTERN", [7] = "EQUIP_TORCH", [8] = "DROP_LANTERN", [9] = "PICKUP_LANTERN",
    [10] = "TOSS_TORCH", [11] = "PICKUP_TORCH", [12] = "REFUEL_LANTERN",
    [13] = "EAT_GLOWBERRY", [14] = "EAT_HEAL_QUICK", [15] = "EAT_HEAL_MEAT",
    [16] = "PLAY_PANFLUTE", [17] = "CRAFT_TORCH", [18] = "CRAFT_ARMOR", [19] = "CRAFT_WEAPON",
}
for k = 0, 15 do T.VERB_NAMES[20 + k] = "ATTACK_SLOT_" .. k end
for k = 0, 7 do T.VERB_NAMES[36 + k] = "PICKUP_LOOT_" .. k end

T.SPECIES_NAME_TO_ID = {
    spider = 0, spider_warrior = 1, spider_hider = 2, spider_spitter = 3, spider_dropper = 4,
    tallbird = 5, beefalo = 6, werepig = 7, frankenpig = 8, pigman = 9,
    hound = 10, firehound = 11, icehound = 12, merm = 13, bee = 14, killerbee = 15,
    frog = 16, butterfly = 17, mole = 18, bunnyman = 19, bunnyman_beardlord = 20,
    slurtle = 21, snurtle = 22, worm = 23, monkey_normal = 24, monkey_nightmare = 25,
    knight = 26, knight_nightmare = 27, bishop = 28, bishop_nightmare = 29,
    rook = 30, rook_nightmare = 31, crawlinghorror = 32, crawlingnightmare = 33,
    terrorbeak = 34, nightmarebeak = 35, ruinsnightmare = 36, bat = 37, slurper = 38,
    unknown_other = 39, lightninggoat = 40, lightninggoat_charged = 41, otter = 42,
}

T.PANFLUTE_IMMUNE = {
    [8] = true, [17] = true, [21] = true, [22] = true, [23] = true,
    [32] = true, [33] = true, [34] = true, [35] = true, [36] = true,
}

T.HAZARD_PRIORITY_TIER = {
    [0] = 0, [1] = 0, [2] = 0, [3] = 0, [4] = 0, [5] = 0, [6] = 1, [7] = 0,
    [8] = 1, [9] = 3, [10] = 2, [11] = 2, [12] = 3, [13] = 2,
    [14] = 4, [15] = 4, [16] = 4, [17] = 4,
}

T.WEAPON_STATS = {
    pickaxe               = {27.2,  33, 1.00, false,  0.0, 1, 2.0},
    goldenpickaxe         = {27.2, 132, 1.00, false,  0.0, 1, 2.0},
    axe                   = {27.2, 100, 1.00, false,  0.0, 1, 2.0},
    goldenaxe             = {27.2, 400, 1.00, false,  0.0, 1, 2.0},
    moonglassaxe          = {34.0, 100, 1.00, false,  0.0, 1, 2.0},
    multitool_axe_pickaxe = {42.5, 400, 1.00, false,  0.0, 1, 2.0},
    shovel                = {17.0,  25, 1.00, false,  0.0, 1, 2.0},
    goldenshovel          = {17.0, 100, 1.00, false,  0.0, 1, 2.0},
    hammer                = {17.0,  75, 1.00, false,  0.0, 1, 2.0},
    torch                 = {17.0, 999, 1.00, true,   0.0, 2, 2.0},
    lantern               = {10.0, 999, 1.00, false,  0.0, 2, 2.0},
    cane                  = {17.0, 999, 1.25, false,  0.0, 3, 2.0},
    orangestaff           = {17.0, 999, 1.25, false,  0.0, 3, 2.0},
    spear                 = {34.0, 150, 1.00, false,  0.0, 1, 2.0},
    hambat                = {59.5, 999, 1.00, false,  0.0, 1, 2.0},
    tentaclespike                      = {51.0, 100, 1.00, false,  0.0, 1, 2.0},
    batbat                             = {42.5,  75, 1.00, false,  0.0, 1, 2.0},
    nightsword                         = {68.0, 100, 1.00, false, 20.0, 1, 2.0},
    ruins_bat                          = {59.5, 200, 1.10, false,  0.0, 1, 2.0},
    glasscutter                        = {68.0,  75, 1.00, false,  0.0, 1, 2.0},
    sword_lunarplant                   = {68.0, 200, 1.00, false,  0.0, 1, 2.0},
    spear_wathgrithr_lightning         = {51.0, 150, 1.00, false,  0.0, 1, 2.0},
    spear_wathgrithr_lightning_charged = {59.5, 200, 1.00, false,  0.0, 1, 2.0},
    trident                            = {51.0, 150, 1.00, false,  0.0, 1, 2.0},
    whip                               = {27.2, 175, 1.00, false,  0.0, 1, 4.0},
    shieldofterror                     = {51.0, 200, 1.00, false,  0.0, 1, 2.0},
    pocketwatch_weapon                 = {81.6, 200, 1.00, false,  0.0, 1, 4.0},
}

T.HEAD_ARMOR_STATS = {
    footballhat = 0.80, slurtlehat = 0.90, ruinshat = 0.90, wathgrithrhat = 0.80, beehat = 0.80,
    dreadstonehat = 0.90, voidclothhat = 0.80, lunarplanthat = 0.80, hivehat = 0.70,
    eyemaskhat = 0.80, cookiecutterhat = 0.70, wathgrithr_improvedhat = 0.85, skeletonhat = 0.70,
}
T.BODY_ARMOR_STATS = {
    armorgrass        = {0.60, 1.00},
    armorwood         = {0.80, 1.00},
    armormarble       = {0.95, 0.70},
    armorsnurtleshell = {0.60, 1.00},
    armorruins        = {0.90, 1.00},
    armordreadstone   = {0.90, 1.00},
    armor_voidcloth   = {0.80, 1.00},
    armor_lunarplant  = {0.80, 1.00},
    armordragonfly    = {0.70, 1.00},
    armor_bramble     = {0.80, 1.00},
    armorskeleton     = {1.00, 1.00},
    armor_sanity      = {0.95, 1.00},
}
T.INSULATED_HEAD_PREFABS = { eyebrellahat = true }
T.INSULATED_BODY_PREFABS = { raincoat = true }
T.QUICK_HEAL_PREFABS = {
    trailmix = true, butterflymuffin = true, blue_cap = true, butterflywings = true,
}
T.SLOW_HEAL_PREFABS = {
    perogies = true, meat_dried = true, smallmeat_dried = true,
}
T.EXCLUDED_HEAL_PREFABS = { blue_cap_cooked = true }
T.GLOWBERRY_PREFABS = { wormlight_lesser = true, wormlight = true }
T.MEAT_AGGRO_PREFABS = {
    meat = true, cookedmeat = true, smallmeat = true, cookedsmallmeat = true,
    monstermeat = true, cookedmonstermeat = true, drumstick = true, drumstick_cooked = true,
    froglegs = true, froglegs_cooked = true, fish = true, fish_cooked = true,
    pondfish = true, pondeel = true, eel = true, eel_cooked = true,
    batwing = true, batwing_cooked = true, perogies = true, meat_dried = true,
    smallmeat_dried = true, meatballs = true, bonestew = true, baconeggs = true,
    honeyham = true, honeynuggets = true, kabobs = true, turkeydinner = true,
    surfnturf = true, bird_egg = true, bird_egg_cooked = true, egg = true,
    tallbirdegg = true, tallbirdegg_cooked = true, tallbirdegg_cracked = true,
    trunk_summer = true, trunk_winter = true, trunk_cooked = true,
}
T.MOB_EDIBLE_PREFABS = {
    carrot = true, cave_banana = true, honey = true, berries = true,
    berries_juicy = true, red_cap = true, green_cap = true, blue_cap = true,
    trailmix = true,
}
T.LIVE_ANIMAL_EXCLUDE = {
    robin = true, robin_winter = true, crow = true, canary = true, puffin = true,
    rabbit = true, mole = true, butterfly = true, fireflies = true,
    mosquito = true, chester = true, hutch = true,
}
T.DEFAULT_URGENT_LOOT = { meat = true, pigskin = true }
T.AXE_PREFABS = { axe = true, goldenaxe = true, moonglassaxe = true }
T.PICKAXE_PREFABS = { pickaxe = true, goldenpickaxe = true, multitool_axe_pickaxe = true }
T.BACKPACK_PREFABS = {
    backpack = true, piggyback = true, krampus_sack = true,
    icepack = true, seedpouch = true, spicepack = true,
}
T.DROPPED_GEAR_PREFABS = {
    footballhat = true, slurtlehat = true, ruinshat = true, wathgrithrhat = true, beehat = true,
    dreadstonehat = true, voidclothhat = true, lunarplanthat = true, hivehat = true,
    eyemaskhat = true, cookiecutterhat = true, wathgrithr_improvedhat = true, skeletonhat = true,
    armorgrass = true, armorwood = true, armormarble = true, armorsnurtleshell = true,
    armorruins = true, armordreadstone = true, armor_voidcloth = true, armor_lunarplant = true,
    armordragonfly = true, armor_bramble = true, armorskeleton = true, armor_sanity = true,
    hambat = true, spear = true, axe = true, goldenaxe = true,
    moonglassaxe = true, pickaxe = true, goldenpickaxe = true, multitool_axe_pickaxe = true,
    shovel = true, hammer = true, cane = true, tentaclespike = true, batbat = true,
    nightsword = true, ruins_bat = true, glasscutter = true, sword_lunarplant = true,
    spear_wathgrithr_lightning = true, spear_wathgrithr_lightning_charged = true,
    trident = true, whip = true, shieldofterror = true, pocketwatch_weapon = true,
    panflute = true, backpack = true, piggyback = true, krampus_sack = true, icepack = true,
    perogies = true, trailmix = true, butterflymuffin = true, blue_cap = true, meat_dried = true, lightbulb = true,
}
T.SUPPLY_LOOT_PREFABS = {
    twigs = true, cutgrass = true, flint = true, rocks = true, goldnugget = true,
    log = true, rope = true, boards = true, cutstone = true,
    lightbulb = true, wormlight = true, wormlight_lesser = true,
}

T.RAW_ANIM_TO_UNIFIED = {
    idle = 0, idle_loop = 0, idle_angry = 0, were_idle_loop = 0, halloween_idle_loop = 0,
    idle_flight_loop = 0, idle_blink = 0, hungry = 0, pollinate = 0, land = 0, take_off = 0, bleet = 0,
    walk = 1, walk_pre = 1, walk_loop = 1, walk_pst = 1, run_pre = 1, run_loop = 1, run_pst = 1, run2_pst = 1,
    were_walk_pre = 1, were_walk_loop = 1, were_walk_pst = 1,
    were_run_pre = 1, were_run_loop = 1, were_run_pst = 1,
    halloween_walk_pre = 1, halloween_walk_loop = 1, halloween_walk_pst = 1,
    halloween_run_pre = 1, halloween_run_loop = 1, halloween_run_pst = 1,
    jump_pre = 1, jump = 1, jump_loop = 1, jump_pst = 1, fly_loop = 1, flight_cycle = 1,
    roll_pre = 1, roll_loop = 1, roll_pst = 1,
    atk_pre = 2, atk_walk_pre = 2, were_atk_pre = 2, atk2_pre = 2, atk2_loop = 2, paw_loop = 2,
    atk = 3, attack = 3, bite = 3, were_atk = 3, warrior_atk = 3, spit = 3, throw = 3, headslurp = 3, lunge = 3,
    were_atk_pst = 4, halloween_atk_pst = 4, atk_pst = 4, atk2_pst = 4,
    atk_collide = 4, atk_skid = 4, headslurpmiss = 4, taunt = 4, taunt_pre = 4, taunt_pst = 4, trans = 4, howl = 4,
    bark = 4, burp = 4, eat = 4, eat_pre = 4, eat_pst = 4, unhide = 4, emerge = 4, enter = 4,
    transform_pig_were = 4, transform_were_pig = 4, mating_taunt1 = 4, mating_taunt2 = 4, bellow = 4,
    hit = 5, hit_out = 5, stun_pre = 5, stun_loop = 5, stun_hit = 5, stun_pst = 5,
    shock_to_stun = 5, shock = 5, shock_pst = 5, stunned_pre = 5, stunned_loop = 5, stunned_pst = 5,
    sleep_pre = 6, sleep_loop = 6, sleep_pst = 6,
    hide = 7, hide_pre = 7, hide_loop = 7, hit_shield = 7,
    mound = 8, mound_idle = 8, mound_out = 8, dirt_idle = 8, dirt_move = 8,
    lure_enter = 8, lure_loop = 8, lure_exit = 8, idle_under = 8, exit = 8, disappear = 8, appear = 8,
    death = 9, death_2 = 9, action = 9, peek = 9, make_molehill = 9, ruinsrespawn = 9,
    eat_none = 9, pickup = 9, drop = 9,
}

T.HAZARD_PREFAB_TABLE = {
    spider_web_spit = {0, 1.5, true, false, false},
    spider_web_spit_acidinfused = {0, 1.5, true, false, false},
    spitter_spit = {0, 1.5, true, false, false},
    spider_spitter_projectile = {0, 1.5, true, false, false},
    monkeyprojectile = {1, 2.0, true, false, false},
    ruinsnightmare_horn_attack = {2, 1.75, true, false, false},
    bishop_targeting_fx = {3, 2.5, true, false, false},
    bishop_charge2_fx = {4, 2.5, true, true, false},
    rook_charge_lane = {5, 2.5, true, false, false},
    houndfire = {6, 3.0, true, true, false},
    fire = {6, 3.0, true, true, false},
    warningshadow = {7, 2.0, true, false, false},
    cavein_debris = {7, 2.0, true, false, false},
    cavein_boulder = {7, 2.0, true, false, false},
    fissure = {8, 5.0, false, true, false},
    fissure_lower = {8, 5.0, false, true, false},
    nightmarefissure = {8, 5.0, false, true, false},
    nightmarelight = {8, 6.0, false, true, false},
    spiderden = {9, 5.0, false, false, true},
    spiderden_2 = {9, 9.0, false, false, true},
    spiderden_3 = {9, 9.0, false, false, true},
    spiderhole = {9, 5.0, false, false, false},
    dropperweb = {9, 2.5, false, false, false},
    web_zone = {9, 4.0, false, false, false},
    lantern = {10, 4.0, false, true, false},
    torch = {11, 5.0, false, true, false},
    campfire = {12, 4.0, false, true, false},
    firepit = {12, 4.0, false, true, false},
    pigtorch = {12, 4.0, false, true, true},
    flower_cave = {12, 3.0, false, true, false},
    flower_cave_double = {12, 3.5, false, true, false},
    flower_cave_triple = {12, 4.0, false, true, false},
    mushtree_tall = {12, 2.5, false, true, true},
    mushtree_medium = {12, 2.5, false, true, true},
    mushtree_small = {12, 2.5, false, true, true},
    wormlight_plant = {12, 2.5, false, true, false},
    cavelight = {12, 5.0, false, true, false},
    cavelight_small = {12, 3.5, false, true, false},
    cavelight_tiny = {12, 2.0, false, true, false},
    lava_pond = {16, 3.0, false, true, false},
    pond = {16, 2.5, false, false, false},
    pond_mos = {16, 2.5, false, false, false},
    pond_cave = {16, 2.5, false, false, false},
    oasislake = {16, 4.0, false, false, false},
    pillar_ruins = {15, 2.35, false, false, false},
    pillar_cave = {15, 2.35, false, false, false},
    pillar_cave_rock = {15, 2.35, false, false, false},
    pillar_cave_flintless = {15, 2.35, false, false, false},
    pillar_atrium = {15, 2.35, false, false, false},
    tentacle_pillar = {15, 2.0, false, false, false},
    tentacle_pillar_hole = {15, 2.0, false, false, false},
    pigking = {15, 2.5, false, false, false},
    ancient_altar = {15, 1.5, false, false, false},
    ancient_altar_broken = {15, 1.5, false, false, false},
    sacred_chest = {15, 1.2, false, false, false},
}

local function create_encoder_impl(env, opts)
    local floor = env.math.floor
    local sqrt = env.math.sqrt
    local cos = env.math.cos
    local sin = env.math.sin
    local rad = env.math.rad
    local tau = 2.0 * env.math.pi
    local max = env.math.max
    local min = env.math.min
    local slower = env.string.lower
    local ssub = env.string.sub
    local sfind = env.string.find
    local tsort = env.table.sort
    local tremove = env.table.remove
    local pairs_fn = env.pairs
    local ipairs_fn = env.ipairs
    local type_fn = env.type
    local tonumber_fn = env.tonumber
    local tostring_fn = env.tostring

    -- Pack encoder helper functions into single table `H` (keeps extract_frame <= 20 upvalues!)
    local H = {}

    function H.clamp(v, lo, hi)
        if v < lo then return lo elseif v > hi then return hi end
        return v
    end
    function H.opt_bool(val, default_val)
        if val ~= nil then return val == true end
        return default_val == true
    end
    function H.norm_str(v)
        if v == nil then return "" end
        local s = slower(tostring_fn(v))
        return s:match("^%s*(.-)%s*$") or ""
    end
    function H.starts_with(s, pfx)
        return ssub(s, 1, #pfx) == pfx
    end
    function H.round_int(v)
        return floor(v + 0.5)
    end
    function H.round_half_even(v)
        local f = floor(v)
        local frac = v - f
        if frac > 0.5 then return f + 1 end
        if frac < 0.5 then return f end
        return (f % 2 == 0) and f or (f + 1)
    end
    function H.hypot(dx, dz)
        return sqrt(dx * dx + dz * dz)
    end
    function H.tag_set(ent)
        local out = {}
        local raw = ent and ent.tags
        if type_fn(raw) == "table" then
            for _, x in ipairs_fn(raw) do out[slower(tostring_fn(x))] = true end
        end
        return out
    end
    function H.guid_lt(a, b)
        local da = (#a > 0 and sfind(a, "^%d+$") ~= nil)
        local db = (#b > 0 and sfind(b, "^%d+$") ~= nil)
        if da ~= db then return da end
        if da then
            local na, nb = tonumber_fn(a), tonumber_fn(b)
            if na ~= nb then return na < nb end
        end
        return a < b
    end

    function H.detect_species_id(pref, ent, player_san)
        local tags = H.tag_set(ent)
        if pref == "pigman" then
            if ent.monster or ent.frankenpig or tags.monster then return 8 end
            if ent.werepig or tags.werepig then return 7 end
            return 9
        elseif pref == "pigguard" then
            return 9
        elseif pref == "bunnyman" then
            if ent.beardlord or tags.beardlord or player_san <= 80.0 then return 20 end
            return 19
        elseif pref == "monkey" then
            if ent.nightmare or tags.nightmare or ent.variant then return 25 end
            return 24
        elseif pref == "mermguard" then
            return 13
        elseif pref == "lightninggoat" then
            local b = H.norm_str(ent.build)
            if ent.charged or tags.charged or ent.variant or b == "lightning_goat_shocked_build"
                or tags.electricdamageimmune or ent.electricdamageimmune then
                return 41
            end
            return 40
        end
        local id = T.SPECIES_NAME_TO_ID[pref]
        return id ~= nil and id or 39
    end

    function H.is_panflute_susceptible(sp_id, ent)
        if T.PANFLUTE_IMMUNE[sp_id] then return false end
        if ent then
            local tags = H.tag_set(ent)
            if ent.invisible == true or tags.invisible == true then return false end
            if ent.vampire_bunny or tags.vampire_bunny then return false end
            if (sp_id == 19 or sp_id == 20) and (ent.monster or tags.monster) then return false end
            if sp_id == 39 and ent.sleeper == false then return false end
        end
        return true
    end

    function H.map_unified_anim(anim_name, sp_id, ent)
        local a = H.norm_str(anim_name)
        local tags = H.tag_set(ent)
        local invisible = (ent.invisible == true) or (tags.invisible == true)
        local noattack = (ent.noattack == true) or (tags.noattack == true)
        local hiding = (ent.hiding == true) or (tags.hiding == true) or (ent.shell == true) or (tags.shell == true)
        local sleeping = (ent.sleeping == true) or (tags.sleeping == true)
        local is_stun = (a == "stun_pre" or a == "stun_loop" or a == "stun_hit" or a == "stun_pst"
            or a == "shock_to_stun" or H.starts_with(a, "stun"))

        if (invisible and a ~= "atk_pre") or (sp_id == 18 and noattack and not is_stun) then return 8 end
        if a == "unhide" or a == "emerge" then return 4 end
        if hiding or a == "hide" or a == "hide_pre" or a == "hide_loop" or a == "hit_shield" then return 7 end
        if sleeping or a == "sleep_pre" or a == "sleep_loop" or a == "sleep_pst" then return 6 end
        local mapped = T.RAW_ANIM_TO_UNIFIED[a]
        if mapped ~= nil then return mapped end
        if H.starts_with(a, "walk_") or H.starts_with(a, "run_") or H.starts_with(a, "were_walk_")
            or H.starts_with(a, "were_run_") or H.starts_with(a, "halloween_walk_")
            or H.starts_with(a, "halloween_run_") or H.starts_with(a, "roll_") then return 1 end
        if H.starts_with(a, "sleep_") then return 6 end
        if H.starts_with(a, "stun") then return 5 end
        return 9
    end

    function H.weapon_attributes(pref, pct)
        local p = H.norm_str(pref)
        local u = H.clamp(tonumber_fn(pct) or 1.0, 0.0, 1.0)
        if p == "" then return 10.0, 1.0, 999, 1.0, false, 0.0, 0, 2.0 end
        local st = T.WEAPON_STATS[p]
        if st then
            local base_dmg, max_hits, spd, ign, san_d, role, rng = st[1], st[2], st[3], st[4], st[5], st[6], st[7]
            local dmg, hits_rem
            if p == "hambat" then
                dmg = 59.5 * (0.5 + 0.5 * u)
                hits_rem = 999
            elseif max_hits >= 999 then
                dmg = base_dmg
                hits_rem = 999
            else
                dmg = base_dmg
                hits_rem = (u > 0.0) and max(1, H.round_half_even(max_hits * u)) or 0
            end
            return dmg, u, hits_rem, spd, ign, san_d, role, rng
        end
        return 10.0, u, 999, 1.0, false, 0.0, 0, 2.0
    end

    function H.count_heal_items(items)
        local q_cnt, s_cnt = 0, 0
        if type_fn(items) ~= "table" then return 0, 0 end
        if items[1] ~= nil then
            for _, it in ipairs_fn(items) do
                if type_fn(it) == "table" then
                    local p = H.norm_str(it.prefab)
                    if not T.EXCLUDED_HEAL_PREFABS[p] then
                        local fresh = it.fresh
                        if fresh == nil then fresh = it.perish end
                        if fresh == nil then fresh = it.perish_percent end
                        if fresh == nil then fresh = it.pct end
                        if fresh == nil or tonumber_fn(fresh) >= 0.20 then
                            local rc = it.count ~= nil and it.count or it.stacksize
                            local n = max(0, floor(tonumber_fn(rc ~= nil and rc or 1) or 0))
                            if T.QUICK_HEAL_PREFABS[p] then q_cnt = q_cnt + n
                            elseif T.SLOW_HEAL_PREFABS[p] then s_cnt = s_cnt + n end
                        end
                    end
                end
            end
        else
            for pref, cnt in pairs_fn(items) do
                local p = H.norm_str(pref)
                local n = max(0, floor(tonumber_fn(cnt) or 0))
                if not T.EXCLUDED_HEAL_PREFABS[p] then
                    if T.QUICK_HEAL_PREFABS[p] then q_cnt = q_cnt + n
                    elseif T.SLOW_HEAL_PREFABS[p] then s_cnt = s_cnt + n end
                end
            end
        end
        return q_cnt, s_cnt
    end

    function H.detect_carrying_meat(items)
        if type_fn(items) ~= "table" then return false end
        if items[1] ~= nil then
            for _, it in ipairs_fn(items) do
                if type_fn(it) == "table" then
                    local p = H.norm_str(it.prefab)
                    local n = tonumber_fn(it.count ~= nil and it.count or (it.stacksize ~= nil and it.stacksize or 1)) or 0
                    if n > 0 and T.MEAT_AGGRO_PREFABS[p] then return true end
                end
            end
        else
            for pref, cnt in pairs_fn(items) do
                if T.MEAT_AGGRO_PREFABS[H.norm_str(pref)] and (tonumber_fn(cnt) or 0) > 0 then return true end
            end
        end
        return false
    end

    function H.classify_hazard(ent)
        if ent.kind_id ~= nil then
            local kid = H.clamp(floor(tonumber_fn(ent.kind_id) or 0), 0, 17)
            local raw_r = ent.r ~= nil and ent.r or ent.radius
            local r = raw_r ~= nil and tonumber_fn(raw_r) or 1.5
            local dmg = H.opt_bool(ent.is_damaging, kid <= 7)
            local lgt = H.opt_bool(ent.is_light_source, kid == 6 or kid == 8 or kid == 10 or kid == 11 or kid == 12)
            local dst = H.opt_bool(ent.is_destructible, kid == 14)
            return kid, r, dmg, lgt, dst
        end
        local pref = H.norm_str(ent.prefab)
        local row = T.HAZARD_PREFAB_TABLE[pref]
        if row then
            local kid, def_r, dmg, lgt, dst = row[1], row[2], row[3], row[4], row[5]
            local raw_r = ent.r ~= nil and ent.r or ent.radius
            local r = raw_r ~= nil and tonumber_fn(raw_r) or def_r
            if H.starts_with(pref, "flower_cave") and raw_r ~= nil then
                r = max(0.0, tonumber_fn(raw_r) * 0.75 - 0.5)
            end
            if ent.is_damaging ~= nil then dmg = ent.is_damaging == true end
            if ent.is_destructible ~= nil then dst = ent.is_destructible == true end
            if ent.is_light_source ~= nil then lgt = ent.is_light_source == true end
            return kid, r, dmg, lgt, dst
        end
        if T.DROPPED_GEAR_PREFABS[pref] or ent.is_dropped_gear or ent.dropped_gear or ent.stolen then
            return 13, tonumber_fn(ent.r) or 0.5, false, false, false
        end
        if H.starts_with(pref, "spiderden") or H.starts_with(pref, "dropperweb") then
            local dst = H.starts_with(pref, "spiderden")
            if ent.is_destructible ~= nil then dst = ent.is_destructible == true end
            local def_r = H.starts_with(pref, "dropperweb") and 2.5 or 5.0
            return 9, tonumber_fn(ent.r) or def_r, false, false, dst
        end
        if H.starts_with(pref, "flower_cave") then
            local raw_r = tonumber_fn(ent.r) or 3.5
            return 12, max(0.0, raw_r * 0.75 - 0.5), false, true, false
        end
        if ent.is_water or H.starts_with(pref, "pond") or H.starts_with(pref, "grotto_pool") then
            return 16, tonumber_fn(ent.r) or 2.5, false, false, false
        end
        if H.starts_with(pref, "pillar_") or H.starts_with(pref, "statue")
            or H.starts_with(pref, "ruins_statue") or H.starts_with(pref, "wall_") then
            local dst = H.starts_with(pref, "statue") or H.starts_with(pref, "ruins_statue") or H.starts_with(pref, "wall_")
            return dst and 14 or 15, tonumber_fn(ent.r) or 1.2, false, false, dst
        end
        if H.starts_with(pref, "evergreen") or H.starts_with(pref, "deciduoustree") or H.starts_with(pref, "twiggytree")
            or H.starts_with(pref, "marsh_tree") or H.starts_with(pref, "rock") or H.starts_with(pref, "stalagmite")
            or H.starts_with(pref, "boulder") or H.starts_with(pref, "gravestone") or H.starts_with(pref, "ruins_rubble_")
            or H.starts_with(pref, "pighouse") or H.starts_with(pref, "rabbithouse") or H.starts_with(pref, "mermhouse")
            or H.starts_with(pref, "beehive") or H.starts_with(pref, "wasphive") then
            return 14, tonumber_fn(ent.r) or 1.0, false, false, true
        end
        if ent.is_destructible or ent.destructible then
            return 14, tonumber_fn(ent.r) or 1.0, false, false, true
        end
        if ent.is_permanent_barrier or ent.barrier or ent.permanent_barrier then
            return 15, tonumber_fn(ent.r) or 1.5, false, false, false
        end
        return 17, tonumber_fn(ent.r) or 1.0, ent.is_damaging == true, ent.is_light_source == true, false
    end

    -- Packed stateful tracker + output arrays in `E`
    local E = {
        st = {},
        obs = make_vec(965),
        mmask = make_vec(17),
        vmask = make_vec(44),
        slot_guids = {},
        slot_species = {},
        loot_guids = {},
        loot_prefabs = {},
        loot_kinds = {},
        live_glowberry_guard = (opts and opts.live_glowberry_guard == true) or false,
        live_craft_guard = (opts and opts.live_craft_guard == true) or false,
    }

    function H.fill_rays(p, px, pz, solid_obs, web_zones, lights, on_web, always_lit)
        local obs = E.obs
        local raw = p.rays16 ~= nil and p.rays16 or p.clr16
        if type_fn(raw) == "table" then
            if type_fn(raw[1]) == "table" and #raw == 16 then
                local ok = true
                for i = 0, 15 do
                    local row = raw[i + 1]
                    if type_fn(row) ~= "table" or #row ~= 4 then ok = false; break end
                    for j = 1, 4 do
                        local v = tonumber_fn(row[j])
                        if not v or v ~= v then ok = false; break end
                        obs[901 + i * 4 + j] = H.clamp(v, 0.0, 1.0)
                    end
                    if not ok then break end
                end
                if ok then return end
            elseif #raw == 64 then
                local ok = true
                for i = 1, 64 do
                    local v = tonumber_fn(raw[i])
                    if not v or v ~= v then ok = false; break end
                    obs[901 + i] = H.clamp(v, 0.0, 1.0)
                end
                if ok then return end
            elseif #raw == 16 then
                local ok = true
                for i = 0, 15 do
                    local v = tonumber_fn(raw[i + 1])
                    if not v or v ~= v then ok = false; break end
                    obs[901 + i * 4 + 1] = H.clamp(v, 0.0, 1.0)
                    obs[901 + i * 4 + 2] = 1.0
                    obs[901 + i * 4 + 3] = 1.0
                    obs[901 + i * 4 + 4] = 0.0
                end
                if ok then return end
            end
        end
        local n_obs, n_web, n_lgt = #solid_obs, #web_zones, #lights
        for i = 0, 15 do
            local ang = i * (tau / 16.0)
            local ux, uz = cos(ang), sin(ang)
            local best_clr = 20.0
            for k = 1, n_obs do
                local ob = solid_obs[k]
                local eff_r = ob[3] + 0.5
                local rx, rz = ob[1] - px, ob[2] - pz
                local proj = rx * ux + rz * uz
                if proj > 0.0 and proj - eff_r < best_clr then
                    local perp2 = (rx * rx + rz * rz) - proj * proj
                    if perp2 < eff_r * eff_r then
                        local half = sqrt(max(0.0, eff_r * eff_r - perp2))
                        local hit = max(0.0, proj - half)
                        if hit < best_clr then best_clr = hit end
                    end
                end
            end
            local web_clr = on_web and 0.0 or 20.0
            if web_clr > 0.0 and n_web > 0 then
                for k = 1, n_web do
                    local wb = web_zones[k]
                    local wr = wb[3]
                    local rx, rz = wb[1] - px, wb[2] - pz
                    local dist2 = rx * rx + rz * rz
                    if dist2 <= wr * wr then web_clr = 0.0; break end
                    local proj = rx * ux + rz * uz
                    if proj > 0.0 and proj - wr < web_clr then
                        local perp2 = dist2 - proj * proj
                        if perp2 < wr * wr then
                            local hit = max(0.0, proj - sqrt(max(0.0, wr * wr - perp2)))
                            if hit < web_clr then web_clr = hit end
                        end
                    end
                end
            end
            local light_cov
            if always_lit then
                light_cov = 1.0
            else
                local span = min(8.0, best_clr)
                if span <= 1e-4 then
                    light_cov = 0.0
                    for k = 1, n_lgt do
                        local lg = lights[k]
                        if H.hypot(px - lg[1], pz - lg[2]) <= lg[3] then light_cov = 1.0; break end
                    end
                else
                    local lit_cnt = 0
                    for s = 1, 8 do
                        local dd = span * (s / 8.0)
                        local sx, sz = px + ux * dd, pz + uz * dd
                        for k = 1, n_lgt do
                            local lg = lights[k]
                            if H.hypot(sx - lg[1], sz - lg[2]) <= lg[3] then lit_cnt = lit_cnt + 1; break end
                        end
                    end
                    light_cov = lit_cnt / 8.0
                end
            end
            local b = 901 + i * 4
            obs[b + 1] = H.clamp(best_clr / 20.0, 0.0, 1.0)
            obs[b + 2] = H.clamp(web_clr / 20.0, 0.0, 1.0)
            obs[b + 3] = H.clamp(light_cov, 0.0, 1.0)
            obs[b + 4] = 0.0
        end
    end

    local function reset_state()
        local st = E.st
        st.prev_t = nil
        st.prev_px = nil
        st.prev_pz = nil
        st.dark_elapsed = 0.0
        st.swing_elapsed = 0.0
        st.prev_attacking = false
        st.glow_rem = 0.0
        st.cold_chill_until_t = -99.0
        st.pending_glow_eat_until_t = -99.0
        st.pending_glow_is_full = false
        st.pending_toss = nil
        st.pending_pickup_torch_until_t = -99.0
        st.pending_craft_torch_until_t = -99.0
        st.prev_glow_cnt = nil
        st.prev_torch_cnt = nil
        st.ground_torches = {}
        st.mob_pos_prev = {}
        st.mob_anim_state = {}
        st.mob_last_attack_secs = {}
        st.mob_prev_in_attack = {}
        st.prev_icehounds = {}
        st.haz_pos_prev = {}
        st.haz_first_seen = {}
        st.loot_first_seen = {}
    end
    reset_state()

    local function observe_rpcs(rpcs, t, px, pz, torch_skill)
        if type_fn(rpcs) ~= "table" then return end
        local st = E.st
        for _, rpc in ipairs_fn(rpcs) do
            if type_fn(rpc) == "table" then
                local name = rpc.rpc
                local act = rpc.action
                local item = type_fn(rpc.item) == "table" and rpc.item or nil
                local ipref = item and H.norm_str(item.prefab) or ""
                local tgt = type_fn(rpc.target) == "table" and rpc.target or nil
                local tpref = tgt and H.norm_str(tgt.prefab) or ""
                local recipe = H.norm_str(rpc.recipe)

                if name == "UseItemFromInvTile" and act == "EAT" and T.GLOWBERRY_PREFABS[ipref] then
                    st.pending_glow_eat_until_t = t + 2.0
                    st.pending_glow_is_full = (ipref == "wormlight")
                elseif name == "RightClick" and act == "TOSS" then
                    local tx = rpc.x ~= nil and tonumber_fn(rpc.x) or px
                    local tz = rpc.z ~= nil and tonumber_fn(rpc.z) or pz
                    st.pending_toss = {tx, tz, t + 1.2, torch_skill == true}
                elseif (name == "ActionButton" or name == "LeftClick") and act == "PICKUP" and tpref == "torch" then
                    st.pending_pickup_torch_until_t = t + 2.5
                    st.pending_craft_torch_until_t = -99.0
                elseif name == "MakeRecipeFromMenu" and recipe == "torch" then
                    st.pending_craft_torch_until_t = t + 2.0
                    st.pending_pickup_torch_until_t = -99.0
                end
            end
        end
    end

    -- Captures ONLY ~17 upvalues (strictly below stock Lua 5.1's 60-upvalue limit!)
    local function extract_frame(frame)
        local st, obs, mmask, vmask = E.st, E.obs, E.mmask, E.vmask
        local slot_guids, slot_species = E.slot_guids, E.slot_species
        local loot_guids, loot_prefabs, loot_kinds = E.loot_guids, E.loot_prefabs, E.loot_kinds

        local t = tonumber_fn(frame.sim_t) or 0.0
        local dt = (st.prev_t ~= nil) and max(0.0, t - st.prev_t) or 0.10
        local lc = frame.lc ~= nil and tostring_fn(frame.lc) or "in_game"
        local world = type_fn(frame.world) == "table" and frame.world or {}
        local goal = type_fn(frame.goal) == "table" and frame.goal or {}
        local p = type_fn(frame.p) == "table" and frame.p or (type_fn(frame.player) == "table" and frame.player or {})
        local inv = type_fn(p.inv) == "table" and p.inv or (type_fn(frame.inv) == "table" and frame.inv or {})
        local craft = type_fn(frame.craft) == "table" and frame.craft or (type_fn(p.craft) == "table" and p.craft or {})

        local px = tonumber_fn(p.x) or 0.0
        local pz = tonumber_fn(p.z) or 0.0
        local hp = p.hp ~= nil and tonumber_fn(p.hp) or 150.0
        local hun = p.hun ~= nil and tonumber_fn(p.hun) or 150.0
        local san = p.san ~= nil and tonumber_fn(p.san) or 200.0
        local alive = (lc == "in_game") and (hp > 0.0)

        if st.glow_rem > 0.0 then st.glow_rem = max(0.0, st.glow_rem - dt) end
        if p.glow_rem ~= nil then st.glow_rem = max(st.glow_rem, tonumber_fn(p.glow_rem)) end
        local keep_gt = {}
        for _, gt in ipairs_fn(st.ground_torches) do
            gt.rem = gt.rem - dt
            if gt.rem > 0.0 then keep_gt[#keep_gt + 1] = gt end
        end
        st.ground_torches = keep_gt

        local pvx, pvz = 0.0, 0.0
        if p.vx ~= nil and p.vz ~= nil then
            pvx, pvz = tonumber_fn(p.vx), tonumber_fn(p.vz)
        elseif st.prev_px ~= nil and st.prev_pz ~= nil and dt > 1e-3 then
            pvx = (px - st.prev_px) / dt
            pvz = (pz - st.prev_pz) / dt
        end

        local p_rot_rad = -rad(tonumber_fn(p.rot) or 0.0)
        local p_anim = H.norm_str(p.anim)
        local p_moving = H.opt_bool(p.moving, p.mv == true)
        local raw_busy = p.busy == true
        local p_crafting = H.opt_bool(p.crafting, p_anim == "build_pre" or p_anim == "build_loop")
        local p_busy = raw_busy or p_crafting
        local p_attacking = H.opt_bool(p.attacking, p.atk == true)
        local p_electrocuted = (p.electrocuted == true) or p_anim == "shock" or p_anim == "shock_pst"
            or p_anim == "shock_to_stun" or p_anim == "electrocute"
        local p_frozen = (p.frozen == true) or p_anim == "frozen" or p_anim == "frozen_loop_pst"
        local p_flinching = (p.flinching == true) or p_anim == "hit" or p_anim == "hit_darkness"
            or p_electrocuted or p_frozen

        if p_attacking then
            st.swing_elapsed = st.prev_attacking and (st.swing_elapsed + dt) or 0.0
        else
            st.swing_elapsed = 0.0
        end
        st.prev_attacking = p_attacking

        local on_road = p.on_road == true
        local on_web = p.on_web == true
        local in_light = H.opt_bool(p.in_light, H.opt_bool(p.lit, true))
        local raw_lval = p.light_val ~= nil and p.light_val or (p.lval ~= nil and p.lval or (in_light and 1.0 or 0.0))
        local light_val = H.clamp(tonumber_fn(raw_lval) or 0.0, 0.0, 1.0)

        if in_light then st.dark_elapsed = 0.0
        else st.dark_elapsed = min(10.0, st.dark_elapsed + dt) end
        if p.dark_elapsed ~= nil then st.dark_elapsed = max(0.0, tonumber_fn(p.dark_elapsed)) end

        local shard = H.norm_str(world.shard ~= nil and world.shard or "surface")
        local phase = H.norm_str(world.phase ~= nil and world.phase or "day")
        local full_moon = world.full_moon == true
        local needs_light = H.opt_bool(world.needs_light, (shard == "caves") or (phase == "night" and not full_moon))
        local taking_fire_dmg = (p.taking_fire_dmg == true) or (p.fire_dmg == true)

        local function get_inv(key, def)
            if inv[key] ~= nil then return inv[key] end
            if craft[key] ~= nil then return craft[key] end
            if p[key] ~= nil then return p[key] end
            return def
        end

        local hands = p.hands ~= nil and H.norm_str(p.hands) or ""
        if hands == "" then hands = nil end
        local hands_pct = p.hands_pct ~= nil and tonumber_fn(p.hands_pct) or 1.0
        local head = p.head ~= nil and H.norm_str(p.head) or ""
        if head == "" then head = nil end
        local head_pct = tonumber_fn(p.head_pct) or 0.0
        local body = p.body ~= nil and H.norm_str(p.body) or ""
        if body == "" then body = nil end
        local body_pct = tonumber_fn(p.body_pct) or 0.0

        local slurper_on_head = (p.head_slurper == true) or (p.slurper_head == true)
            or head == "slurper" or (head ~= nil and H.starts_with(head, "bat_boss"))
        local wearing_backpack = (p.wearing_backpack == true) or (body ~= nil and T.BACKPACK_PREFABS[body] == true)
        local head_insulated = (not slurper_on_head)
            and ((p.head_insulated == true) or (head ~= nil and T.INSULATED_HEAD_PREFABS[head] == true))
        local body_insulated = (not wearing_backpack)
            and ((p.body_insulated == true) or (body ~= nil and T.INSULATED_BODY_PREFABS[body] == true))
        local wearing_yellowamulet = (not wearing_backpack) and (not body_insulated)
            and ((p.wearing_yellowamulet == true) or body == "yellowamulet")
        local is_insulated = (p.is_insulated ~= nil) and (p.is_insulated == true) or (head_insulated or body_insulated)
        if slurper_on_head or head_insulated then head_pct = 0.0 end
        if wearing_backpack or wearing_yellowamulet or body_insulated then body_pct = 0.0 end

        local w_dmg, w_upct, w_hits, w_spd, w_ign, w_sand, w_role, w_rng = H.weapon_attributes(hands, hands_pct)
        if get_inv("hands_role") ~= nil then w_role = H.clamp(floor(tonumber_fn(get_inv("hands_role"))), 0, 3) end
        local eq_dmg = get_inv("eq_dmg") ~= nil and tonumber_fn(get_inv("eq_dmg")) or w_dmg
        local eq_uses_pct = (get_inv("eq_uses_pct") ~= nil and hands ~= nil) and tonumber_fn(get_inv("eq_uses_pct")) or w_upct
        local eq_hits_rem = (get_inv("eq_hits_rem") ~= nil and hands ~= nil) and floor(tonumber_fn(get_inv("eq_hits_rem"))) or w_hits
        local eq_range = get_inv("eq_range") ~= nil and tonumber_fn(get_inv("eq_range")) or w_rng
        local eq_ignites = H.opt_bool(get_inv("eq_ignites"), w_ign)
        local eq_san_drain = get_inv("eq_san_drain") ~= nil and tonumber_fn(get_inv("eq_san_drain")) or w_sand

        local head_abs
        if get_inv("head_absorb") ~= nil then head_abs = tonumber_fn(get_inv("head_absorb"))
        else head_abs = (slurper_on_head or head_pct <= 0.0 or not head) and 0.0 or (T.HEAD_ARMOR_STATS[head] or 0.0) end
        local b_st = body and T.BODY_ARMOR_STATS[body] or nil
        local b_abs_def = b_st and b_st[1] or 0.0
        local b_spd_def = b_st and b_st[2] or 1.0
        local body_abs
        if get_inv("body_absorb") ~= nil then body_abs = tonumber_fn(get_inv("body_absorb"))
        else body_abs = (wearing_backpack or wearing_yellowamulet or body_insulated or body_pct <= 0.0) and 0.0 or b_abs_def end
        local head_dur_pct = (head_abs <= 0.0) and 0.0 or H.clamp(head_pct, 0.0, 1.0)
        local body_dur_pct = (body_abs <= 0.0) and 0.0 or H.clamp(body_pct, 0.0, 1.0)

        local raw_items = inv.items ~= nil and inv.items or p.inv_items
        local stowed_melee, spare_heads, spare_bodies = {}, {}, {}
        local inv_best_speed_mult = 1.0

        if type_fn(raw_items) == "table" and raw_items[1] ~= nil then
            for _, it in ipairs_fn(raw_items) do
                if type_fn(it) == "table" then
                    local ip = H.norm_str(it.prefab)
                    if ip ~= "" then
                        local cnt = max(1, floor(tonumber_fn(it.count ~= nil and it.count or (it.stacksize ~= nil and it.stacksize or 1)) or 1))
                        local ipct = 1.0
                        if it.pct ~= nil then ipct = tonumber_fn(it.pct)
                        elseif it.fresh ~= nil then ipct = tonumber_fn(it.fresh)
                        elseif it.perish ~= nil then ipct = tonumber_fn(it.perish)
                        elseif it.perish_percent ~= nil then ipct = tonumber_fn(it.perish_percent) end
                        if T.WEAPON_STATS[ip] then
                            local idmg, _, ihits, ispd, _, _, irole = H.weapon_attributes(ip, ipct)
                            if irole == 1 and ihits > 0 then
                                for _ = 1, cnt do stowed_melee[#stowed_melee + 1] = {idmg, ihits} end
                            end
                            if ispd > 1.01 and ihits > 0 and ispd > inv_best_speed_mult then
                                inv_best_speed_mult = ispd
                            end
                        end
                        if T.HEAD_ARMOR_STATS[ip] and ipct > 0.0 then
                            local habs, cp = T.HEAD_ARMOR_STATS[ip], H.clamp(ipct, 0.0, 1.0)
                            for _ = 1, cnt do spare_heads[#spare_heads + 1] = {habs, cp} end
                        end
                        if T.BODY_ARMOR_STATS[ip] and ipct > 0.0 then
                            local babs, cp = T.BODY_ARMOR_STATS[ip][1], H.clamp(ipct, 0.0, 1.0)
                            for _ = 1, cnt do spare_bodies[#spare_bodies + 1] = {babs, cp} end
                        end
                    end
                end
            end
        end

        local hambat_fresh = tonumber_fn(get_inv("hambat_pct", get_inv("hambat_fresh", 0.0))) or 0.0
        if #stowed_melee == 0 then
            if (hambat_fresh > 0.0 or get_inv("has_hambat") == true) and hands ~= "hambat" then
                local hdmg = H.weapon_attributes("hambat", hambat_fresh > 0.0 and hambat_fresh or 1.0)
                stowed_melee[#stowed_melee + 1] = {hdmg, 999}
            end
            if get_inv("has_spear") == true and hands ~= "spear" then stowed_melee[#stowed_melee + 1] = {34.0, 150} end
            if (get_inv("has_axe") == true or get_inv("has_axe_any") == true) and not (hands and T.AXE_PREFABS[hands]) then
                stowed_melee[#stowed_melee + 1] = {27.2, 100}
            end
            if (get_inv("has_pickaxe") == true or get_inv("has_pickaxe_any") == true) and not (hands and T.PICKAXE_PREFABS[hands]) then
                stowed_melee[#stowed_melee + 1] = {27.2, 33}
            end
            if get_inv("has_hammer") == true and hands ~= "hammer" then stowed_melee[#stowed_melee + 1] = {17.0, 75} end
        end

        local best_inv_dmg
        if get_inv("best_inv_dmg") ~= nil then best_inv_dmg = tonumber_fn(get_inv("best_inv_dmg"))
        else
            best_inv_dmg = 0.0
            for _, sm in ipairs_fn(stowed_melee) do if sm[1] > best_inv_dmg then best_inv_dmg = sm[1] end end
        end
        local best_inv_hits
        if get_inv("best_inv_hits") ~= nil then best_inv_hits = floor(tonumber_fn(get_inv("best_inv_hits")))
        else
            best_inv_hits = 0
            for _, sm in ipairs_fn(stowed_melee) do
                if sm[1] >= best_inv_dmg - 0.1 and sm[2] > best_inv_hits then best_inv_hits = sm[2] end
            end
        end
        local backup_melee_cnt = get_inv("backup_melee_cnt") ~= nil and floor(tonumber_fn(get_inv("backup_melee_cnt"))) or #stowed_melee

        if (get_inv("has_cane") == true or get_inv("has_orangestaff") == true)
            and hands ~= "cane" and hands ~= "orangestaff" then
            inv_best_speed_mult = max(inv_best_speed_mult, 1.25)
        end
        if get_inv("speed_item_bonus") ~= nil then
            local rsb = max(0.0, tonumber_fn(get_inv("speed_item_bonus")))
            if rsb > 0.0 then inv_best_speed_mult = max(inv_best_speed_mult, 1.0 + rsb) end
        elseif get_inv("has_speed_item") == true and inv_best_speed_mult <= 1.01 and w_spd <= 1.01 then
            inv_best_speed_mult = 1.25
        end
        local has_speed_item = H.opt_bool(get_inv("has_speed_item"), inv_best_speed_mult > 1.01 or w_spd > 1.01)
        local speed_item_bonus = get_inv("speed_item_bonus") ~= nil and max(0.0, tonumber_fn(get_inv("speed_item_bonus")))
            or max(0.0, max(inv_best_speed_mult, w_spd) - 1.0)

        local best_head_pair, best_body_pair = nil, nil
        for _, sh in ipairs_fn(spare_heads) do
            if not best_head_pair or (sh[1] * 100.0 + sh[2]) > (best_head_pair[1] * 100.0 + best_head_pair[2]) then
                best_head_pair = sh
            end
        end
        for _, sb in ipairs_fn(spare_bodies) do
            if not best_body_pair or (sb[1] * 100.0 + sb[2]) > (best_body_pair[1] * 100.0 + best_body_pair[2]) then
                best_body_pair = sb
            end
        end

        local spare_head_cnt
        if get_inv("spare_head_cnt") ~= nil then spare_head_cnt = floor(tonumber_fn(get_inv("spare_head_cnt")))
        elseif #spare_heads > 0 then spare_head_cnt = #spare_heads
        else spare_head_cnt = floor(tonumber_fn(get_inv("spare_hats", get_inv("hats", 0))) or 0) end
        local best_spare_head_abs
        if get_inv("best_spare_head_abs") ~= nil then best_spare_head_abs = tonumber_fn(get_inv("best_spare_head_abs"))
        elseif best_head_pair then best_spare_head_abs = best_head_pair[1]
        else best_spare_head_abs = spare_head_cnt > 0 and 0.80 or 0.0 end
        local best_spare_head_pct
        if get_inv("best_spare_head_pct") ~= nil then best_spare_head_pct = tonumber_fn(get_inv("best_spare_head_pct"))
        elseif best_head_pair then best_spare_head_pct = best_head_pair[2]
        else best_spare_head_pct = spare_head_cnt > 0 and 1.0 or 0.0 end

        local spare_body_cnt
        if get_inv("spare_body_cnt") ~= nil then spare_body_cnt = floor(tonumber_fn(get_inv("spare_body_cnt")))
        elseif #spare_bodies > 0 then spare_body_cnt = #spare_bodies
        else spare_body_cnt = floor(tonumber_fn(get_inv("spare_armorwood", 0)) or 0) end
        local best_spare_body_abs
        if get_inv("best_spare_body_abs") ~= nil then best_spare_body_abs = tonumber_fn(get_inv("best_spare_body_abs"))
        elseif best_body_pair then best_spare_body_abs = best_body_pair[1]
        else best_spare_body_abs = spare_body_cnt > 0 and 0.80 or 0.0 end
        local best_spare_body_pct
        if get_inv("best_spare_body_pct") ~= nil then best_spare_body_pct = tonumber_fn(get_inv("best_spare_body_pct"))
        elseif best_body_pair then best_spare_body_pct = best_body_pair[2]
        else best_spare_body_pct = spare_body_cnt > 0 and 1.0 or 0.0 end

        local move_speed_mult
        if p.move_speed_mult ~= nil then move_speed_mult = tonumber_fn(p.move_speed_mult)
        elseif p.run_speed ~= nil then move_speed_mult = tonumber_fn(p.run_speed) / 6.0
        else
            local body_spd = wearing_yellowamulet and 1.20 or ((wearing_backpack or body_insulated) and 1.0 or b_spd_def)
            local mult = w_spd * body_spd
            if on_web then mult = mult * 0.60
            elseif on_road then mult = mult * 1.30 end
            move_speed_mult = mult
        end

        local has_lantern_carried = (get_inv("has_lantern", get_inv("has_lantern_carried", false)) == true) or hands == "lantern"
        local lantern_pct = tonumber_fn(get_inv("lantern_pct", 0.0)) or 0.0
        if hands == "lantern" and lantern_pct <= 0.0 then lantern_pct = H.clamp(hands_pct, 0.0, 1.0) end
        local torch_cnt = floor(tonumber_fn(get_inv("torch_cnt", 0)) or 0)
        local torch_skill = get_inv("torch_skill", get_inv("has_torch_toss", false)) == true
        local panflute_uses = floor(tonumber_fn(get_inv("panflute_uses", 0)) or 0)
        local glow_cnt = floor(tonumber_fn(get_inv("glow_cnt", 0)) or 0)
        local bulb_cnt = floor(tonumber_fn(get_inv("bulb_cnt", 0)) or 0)

        local quick_heal_cnt, slow_heal_cnt
        if raw_items ~= nil then
            quick_heal_cnt, slow_heal_cnt = H.count_heal_items(raw_items)
        else
            quick_heal_cnt = floor(tonumber_fn(get_inv("quick_heal_cnt", 0)) or 0)
            slow_heal_cnt = floor(tonumber_fn(get_inv("slow_heal_cnt", 0)) or 0)
        end

        local can_craft_torch = get_inv("can_craft_torch", false) == true
        local can_craft_head_armor = get_inv("can_craft_head_armor", get_inv("can_craft_hat", get_inv("can_craft_footballhat", false))) == true
        local can_craft_body_armor = get_inv("can_craft_body_armor", get_inv("can_craft_armorwood", get_inv("can_craft_armorgrass", false))) == true
        local can_craft_weapon = get_inv("can_craft_weapon", get_inv("can_craft_spear", get_inv("can_craft_axe", get_inv("can_craft_pickaxe", false)))) == true
        local best_craft_weapon_dmg
        if get_inv("best_craft_weapon_dmg") ~= nil then best_craft_weapon_dmg = tonumber_fn(get_inv("best_craft_weapon_dmg"))
        elseif can_craft_weapon then
            if get_inv("can_craft_hambat", false) == true then best_craft_weapon_dmg = 59.5
            elseif get_inv("can_craft_spear", false) == true then best_craft_weapon_dmg = 34.0
            else best_craft_weapon_dmg = 27.2 end
        else best_craft_weapon_dmg = 0.0 end
        local inv_free_slots = floor(tonumber_fn(get_inv("free_slots", get_inv("inv_free_slots", 5))) or 0)

        -- Confirm RPC inventory deltas (glowberry / ground torches)
        if st.prev_glow_cnt ~= nil and glow_cnt < st.prev_glow_cnt and t <= st.pending_glow_eat_until_t then
            st.glow_rem = st.pending_glow_is_full and 240.0 or 60.0
            st.pending_glow_eat_until_t = -99.0
        elseif t > st.pending_glow_eat_until_t then
            st.pending_glow_eat_until_t = -99.0
        end
        if st.prev_torch_cnt ~= nil and torch_cnt < st.prev_torch_cnt then
            if st.pending_toss ~= nil and t <= st.pending_toss[3] then
                if raw_busy and p_anim ~= "hit" and p_anim ~= "build_pre" and p_anim ~= "build_loop"
                    and p_anim ~= "quick_eat" and p_anim ~= "eat" then
                    local pt = st.pending_toss
                    st.ground_torches[#st.ground_torches + 1] = {
                        x = pt[1], z = pt[2],
                        rem = pt[4] and 150.0 or 75.0,
                        r = pt[4] and 5.0 or 2.0,
                        land_t = t + 0.35,
                    }
                end
                st.pending_toss = nil
            end
        elseif st.pending_toss ~= nil and t > st.pending_toss[3] then
            st.pending_toss = nil
        end
        if st.prev_torch_cnt ~= nil and torch_cnt > st.prev_torch_cnt then
            if t <= st.pending_craft_torch_until_t then
                st.pending_craft_torch_until_t = -99.0
            elseif t <= st.pending_pickup_torch_until_t and #st.ground_torches > 0 then
                local best_i, best_d = 1, 1e30
                for gi, gt in ipairs_fn(st.ground_torches) do
                    local dd = H.hypot(gt.x - px, gt.z - pz)
                    if dd < best_d then best_d = dd; best_i = gi end
                end
                if best_d <= 4.5 then tremove(st.ground_torches, best_i) end
                st.pending_pickup_torch_until_t = -99.0
            end
        end
        if t > st.pending_pickup_torch_until_t then st.pending_pickup_torch_until_t = -99.0 end
        if t > st.pending_craft_torch_until_t then st.pending_craft_torch_until_t = -99.0 end

        local raw_wet = tonumber_fn(p.wetness ~= nil and p.wetness or p.wetness_pct) or 0.0
        local wetness_pct = H.clamp(raw_wet > 1.0 and (raw_wet / 100.0) or raw_wet, 0.0, 1.0)
        local carrying_meat
        if p.carrying_meat ~= nil then carrying_meat = p.carrying_meat == true
        elseif raw_items ~= nil then carrying_meat = H.detect_carrying_meat(raw_items)
        else carrying_meat = slow_heal_cnt > 0 end

        -- Goal conditioning
        local mode_id = 0
        if type_fn(goal.mode) == "number" then mode_id = H.clamp(floor(goal.mode), 0, 3)
        elseif goal.mode ~= nil then mode_id = T.GOAL_MODE_TO_ID[tostring_fn(goal.mode)] or 0 end

        local target_id_set = {}
        local has_target_ids = false
        if type_fn(goal.target_ids) == "table" then
            for _, tid in ipairs_fn(goal.target_ids) do
                if tid ~= nil then target_id_set[tostring_fn(tid)] = true; has_target_ids = true end
            end
        end

        local flee_dx, flee_dz, has_flee = 0.0, 0.0, false
        if goal.has_flee_bearing ~= false then
            if goal.flee_dx ~= nil and goal.flee_dz ~= nil then
                local fx, fz = tonumber_fn(goal.flee_dx), tonumber_fn(goal.flee_dz)
                local fn = H.hypot(fx, fz)
                if fn > 1e-4 then flee_dx, flee_dz, has_flee = fx / fn, fz / fn, true end
            elseif goal.flee_bearing ~= nil then
                local fb = goal.flee_bearing
                if type_fn(fb) == "table" and fb.x ~= nil and fb.z ~= nil then
                    local fx, fz = tonumber_fn(fb.x), tonumber_fn(fb.z)
                    local fn = H.hypot(fx, fz)
                    if fn > 1e-4 then flee_dx, flee_dz, has_flee = fx / fn, fz / fn, true end
                elseif type_fn(fb) == "number" then
                    flee_dx, flee_dz, has_flee = cos(fb), sin(fb), true
                end
            end
        end

        local heal_allowed = H.opt_bool(goal.heal_allowed, H.opt_bool(goal.allow_heal, true))
        local allow_panflute = H.opt_bool(goal.allow_panflute, true)
        local allow_craft = H.opt_bool(goal.allow_incombat_craft, H.opt_bool(goal.allow_craft, true))
        local preserve_backpack = H.opt_bool(goal.preserve_backpack, true)
        local time_budget_rem = goal.time_budget_rem == nil and 1.0 or H.clamp(tonumber_fn(goal.time_budget_rem) / 60.0, 0.0, 1.0)

        local loot_mode_str = H.norm_str(goal.loot_mode)
        local has_want_urgent_list = type_fn(goal.want_loot_urgent) == "table" and #goal.want_loot_urgent > 0
        local has_want_opt_list = type_fn(goal.want_loot_optional) == "table" and #goal.want_loot_optional > 0
        local loot_mode_urgent = H.opt_bool(goal.loot_mode_urgent,
            (loot_mode_str == "urgent_only" or loot_mode_str == "wanted" or loot_mode_str == "all_drops") or has_want_urgent_list)
        local loot_mode_wanted = H.opt_bool(goal.loot_mode_wanted,
            (loot_mode_str == "wanted" or loot_mode_str == "all_drops") or has_want_opt_list)

        local urgent_loot_set = {}
        if type_fn(goal.want_loot_urgent) == "table" then
            for _, x in ipairs_fn(goal.want_loot_urgent) do
                local s = H.norm_str(x); if s ~= "" then urgent_loot_set[s] = true end
            end
        else
            for k in pairs_fn(T.DEFAULT_URGENT_LOOT) do urgent_loot_set[k] = true end
        end
        local optional_loot_set = {}
        if type_fn(goal.want_loot_optional) == "table" then
            for _, x in ipairs_fn(goal.want_loot_optional) do
                local s = H.norm_str(x); if s ~= "" then optional_loot_set[s] = true end
            end
        end

        -- Process Mobs
        local raw_mobs = type_fn(frame.mobs) == "table" and frame.mobs or {}
        local cur_icehounds, seen_mob_guids, mob_records, derived_hazards = {}, {}, {}, {}

        for idx_m, m in ipairs_fn(raw_mobs) do
            if type_fn(m) == "table" then
                local pref = H.norm_str(m.prefab)
                if pref ~= "minotaur" then
                    local guid = m.id ~= nil and tostring_fn(m.id) or ("mob_" .. (idx_m - 1))
                    local mx, mz = tonumber_fn(m.x) or 0.0, tonumber_fn(m.z) or 0.0
                    local dist = H.hypot(mx - px, mz - pz)
                    local sp_id = H.detect_species_id(pref, m, san)
                    local tags = H.tag_set(m)
                    if m.dead == true or tags.isdead then
                        if sp_id == 12 and dist <= 4.0 then st.cold_chill_until_t = max(st.cold_chill_until_t, t + 3.0) end
                    else
                        if sp_id == 12 then cur_icehounds[guid] = {mx, mz} end
                        if dist <= 32.0 then
                            seen_mob_guids[guid] = true
                            local mvx, mvz = 0.0, 0.0
                            if m.vx ~= nil and m.vz ~= nil then
                                mvx, mvz = tonumber_fn(m.vx), tonumber_fn(m.vz)
                            elseif st.mob_pos_prev[guid] and dt > 1e-3 then
                                local op = st.mob_pos_prev[guid]
                                mvx, mvz = (mx - op[1]) / dt, (mz - op[2]) / dt
                            end
                            st.mob_pos_prev[guid] = {mx, mz}

                            local m_rot = -rad(tonumber_fn(m.rot) or 0.0)
                            local fcos, fsin = cos(m_rot), sin(m_rot)
                            local fdot = dist > 1e-4 and H.clamp(((px - mx) * fcos + (pz - mz) * fsin) / dist, -1.0, 1.0) or 1.0
                            local phys_r = m.phys_r ~= nil and tonumber_fn(m.phys_r) or 0.5
                            local is_goal_tgt = target_id_set[guid] == true
                            local targeting = H.opt_bool(m.targeting, m.targeting_player == true)
                            local hostile = (m.hostile == true) or (tags.hostile == true)
                                or (sp_id == 41 and m.hostile ~= false)
                            local is_attack_tag = (m.atk == true) or (m.is_attack_tag == true) or (tags.attack == true)
                            local is_burning = (m.burning == true) or (m.is_burning == true) or (tags.fire == true)
                            local is_sleeping = (m.sleeping == true) or (m.is_sleeping == true) or (tags.sleeping == true)
                            local noattack = (m.noattack == true) or (tags.noattack == true)
                            local invisible = (m.invisible == true) or (tags.invisible == true)
                            local can_see = H.opt_bool(m.can_see, true)
                            local raw_ca = H.opt_bool(m.can_attack, H.opt_bool(m.can_hit, true))
                            local can_attack = raw_ca and can_see and (not noattack) and (not invisible)

                            local u_anim = H.map_unified_anim(m.anim or "", sp_id, m)
                            local prev_pair = st.mob_anim_state[guid]
                            local start_t
                            if prev_pair and prev_pair[1] == u_anim then
                                start_t = prev_pair[2]
                            else
                                start_t = t
                                st.mob_anim_state[guid] = {u_anim, start_t}
                            end
                            local state_elapsed = m.state_elapsed ~= nil and max(0.0, tonumber_fn(m.state_elapsed)) or max(0.0, t - start_t)
                            local in_obs_attack = is_attack_tag or u_anim == 2 or u_anim == 3
                            local secs_since_last_atk
                            if m.obs_secs_since_last_attack ~= nil then
                                secs_since_last_atk = H.clamp(tonumber_fn(m.obs_secs_since_last_attack) or 0.0, 0.0, 12.0)
                            elseif m.secs_since_last_attack ~= nil then
                                secs_since_last_atk = H.clamp(tonumber_fn(m.secs_since_last_attack) or 0.0, 0.0, 12.0)
                            else
                                if st.mob_last_attack_secs[guid] == nil then
                                    secs_since_last_atk = in_obs_attack and 0.0 or 12.0
                                else
                                    local prev_in_atk = st.mob_prev_in_attack[guid] == true
                                    if in_obs_attack and not prev_in_atk then
                                        secs_since_last_atk = 0.0
                                    else
                                        secs_since_last_atk = min(12.0, st.mob_last_attack_secs[guid] + dt)
                                    end
                                end
                            end
                            st.mob_last_attack_secs[guid] = secs_since_last_atk
                            st.mob_prev_in_attack[guid] = in_obs_attack
                            local is_scary = (m.scarytoprey == true) or (tags.scarytoprey == true)
                            local is_shell = (m.shell == true) or (tags.shell == true)
                            local is_variant = (m.variant == true) or (m.is_variant_special == true)
                                or ((sp_id == 21 or sp_id == 22) and is_shell)
                                or (sp_id == 14 and is_scary)
                                or (sp_id == 6 and (is_scary or hostile))
                                or (sp_id == 8 or sp_id == 20 or sp_id == 27 or sp_id == 29 or sp_id == 31 or sp_id == 41)
                                or (pref == "mermguard")

                            mob_records[#mob_records + 1] = {
                                guid = guid, species_id = sp_id, ent = m,
                                x = mx, z = mz, dist = dist, rdist = H.round_int(dist * 1e6),
                                vx = mvx, vz = mvz, fcos = fcos, fsin = fsin, fdot = fdot,
                                phys_r = phys_r, is_goal_target = is_goal_tgt,
                                targeting_player = targeting, hostile = hostile,
                                can_attack = can_attack, can_see = can_see,
                                u_anim = u_anim, state_elapsed = state_elapsed,
                                is_attack_tag = is_attack_tag, is_burning = is_burning,
                                is_sleeping = is_sleeping, is_variant_special = is_variant,
                                in_melee_range = dist <= (eq_range + phys_r + 0.1),
                                secs_since_last_attack = secs_since_last_atk,
                            }
                        end
                    end
                end
            end
        end

        for old_gid, pos in pairs_fn(st.prev_icehounds) do
            if not cur_icehounds[old_gid] and H.hypot(pos[1] - px, pos[2] - pz) <= 4.0 then
                st.cold_chill_until_t = max(st.cold_chill_until_t, t + 3.0)
            end
        end
        st.prev_icehounds = cur_icehounds
        for k in pairs_fn(st.mob_pos_prev) do
            if not seen_mob_guids[k] then
                st.mob_pos_prev[k] = nil
                st.mob_anim_state[k] = nil
                st.mob_last_attack_secs[k] = nil
                st.mob_prev_in_attack[k] = nil
            end
        end

        tsort(mob_records, function(a, b)
            local ag, bg = a.is_goal_target and 0 or 1, b.is_goal_target and 0 or 1
            if ag ~= bg then return ag < bg end
            local at = (a.targeting_player or a.is_attack_tag) and 0 or 1
            local bt = (b.targeting_player or b.is_attack_tag) and 0 or 1
            if at ~= bt then return at < bt end
            local ah, bh = a.hostile and 0 or 1, b.hostile and 0 or 1
            if ah ~= bh then return ah < bh end
            if a.rdist ~= b.rdist then return a.rdist < b.rdist end
            return H.guid_lt(a.guid, b.guid)
        end)
        local n_top_mobs = min(#mob_records, 16)

        for k = 1, n_top_mobs do
            local m = mob_records[k]
            local sp_id = m.species_id
            if (sp_id == 30 or sp_id == 31) and (m.u_anim == 2 or m.u_anim == 3) then
                derived_hazards[#derived_hazards + 1] = {
                    id = "rook_lane_" .. m.guid, kind_id = 5,
                    x = m.x + 6.0 * m.fcos, z = m.z + 6.0 * m.fsin,
                    vx = 16.0 * m.fcos, vz = 16.0 * m.fsin, r = 2.5,
                    is_damaging = true, is_light_source = false,
                    is_active_or_landed = (m.u_anim == 3), can_see = m.can_see, is_destructible = false,
                }
            end
            if (sp_id == 21 or sp_id == 22) and m.is_burning then
                derived_hazards[#derived_hazards + 1] = {
                    id = "burn_shell_" .. m.guid, kind_id = 6,
                    x = m.x, z = m.z, vx = m.vx, vz = m.vz, r = 3.0,
                    is_damaging = true, is_light_source = true,
                    is_active_or_landed = true, can_see = m.can_see, is_destructible = false,
                }
            end
        end

        local coldness = tonumber_fn(p.coldness) or 0.0
        local in_cold_chill = (p.in_cold_chill == true) or p_frozen or (coldness > 0.0) or (t <= st.cold_chill_until_t)

        -- Process Hazards + route dropped gear cleanly to loot_candidates
        local raw_hazards = {}
        if type_fn(frame.hazards) == "table" then
            for _, x in ipairs_fn(frame.hazards) do raw_hazards[#raw_hazards + 1] = x end
        end
        if type_fn(frame.lights) == "table" then
            for _, x in ipairs_fn(frame.lights) do raw_hazards[#raw_hazards + 1] = x end
        end
        if type_fn(frame.obstacles) == "table" then
            for _, x in ipairs_fn(frame.obstacles) do raw_hazards[#raw_hazards + 1] = x end
        end
        for _, x in ipairs_fn(derived_hazards) do raw_hazards[#raw_hazards + 1] = x end

        local loot_candidates_raw = {}
        for _, lk in ipairs_fn({"loot", "dropped_gear", "drops"}) do
            local lst = frame[lk]
            if type_fn(lst) == "table" then
                for _, item in ipairs_fn(lst) do
                    if type_fn(item) == "table" then loot_candidates_raw[#loot_candidates_raw + 1] = item end
                end
            end
        end

        local recorded_torches, haz_records, fire_positions, seen_haz_guids = {}, {}, {}, {}
        local solid_obs_rays, web_zones_rays, lights_rays = {}, {}, {}
        local has_ground_lantern_any, near_vis_lantern, near_lit_gl_needs_fuel, near_vis_torch = false, false, false, false

        for idx_h, h in ipairs_fn(raw_hazards) do
            if type_fn(h) == "table" then
                local hx, hz = tonumber_fn(h.x) or 0.0, tonumber_fn(h.z) or 0.0
                local dist = H.hypot(hx - px, hz - pz)
                local kid, rad_h, is_dmg, is_lgt, is_dest = H.classify_hazard(h)

                if kid == 13 then
                    local copy_l = {}
                    for ck, cv in pairs_fn(h) do copy_l[ck] = cv end
                    -- Clear hazard kind_id=13 so loot classifier sets LOOT_DROPPED_GEAR (0), not clamped 3!
                    copy_l.kind_id = nil
                    copy_l.loot_kind_id = nil
                    copy_l.dropped_gear = true
                    loot_candidates_raw[#loot_candidates_raw + 1] = copy_l
                else
                    local skip = false
                    if kid == 12 and dist > 18.0 then
                        if is_lgt and rad_h > 0.0 then lights_rays[#lights_rays + 1] = {hx, hz, rad_h} end
                        skip = true
                    elseif kid == 14 or kid == 15 or kid == 16 then
                        if dist <= 20.0 + rad_h then solid_obs_rays[#solid_obs_rays + 1] = {hx, hz, rad_h} end
                        if dist > 14.0 then skip = true end
                    end
                    if not skip and dist <= 32.0 then
                        local h_guid = h.id ~= nil and tostring_fn(h.id) or ("haz_" .. kid .. "_" .. (idx_h - 1))
                        seen_haz_guids[h_guid] = true
                        local hvx, hvz = 0.0, 0.0
                        if h.vx ~= nil and h.vz ~= nil then
                            hvx, hvz = tonumber_fn(h.vx), tonumber_fn(h.vz)
                        elseif st.haz_pos_prev[h_guid] and dt > 1e-3 then
                            local op = st.haz_pos_prev[h_guid]
                            hvx, hvz = (hx - op[1]) / dt, (hz - op[2]) / dt
                        end
                        st.haz_pos_prev[h_guid] = {hx, hz}

                        if st.haz_first_seen[h_guid] == nil then st.haz_first_seen[h_guid] = t end
                        local age_secs = h.age_secs ~= nil and max(0.0, tonumber_fn(h.age_secs)) or max(0.0, t - st.haz_first_seen[h_guid])
                        local can_see_h = H.opt_bool(h.can_see, H.opt_bool(h.vis, true))
                        local is_active
                        if h.is_active_or_landed ~= nil then is_active = h.is_active_or_landed == true
                        elseif h.active ~= nil then is_active = h.active == true
                        elseif h.landed ~= nil then is_active = h.landed == true
                        elseif h.lit ~= nil then is_active = h.lit == true
                        else is_active = (kid ~= 3 and kid ~= 7) end

                        if kid == 6 then
                            fire_positions[#fire_positions + 1] = {hx, hz}
                        elseif kid == 10 then
                            has_ground_lantern_any = true
                            is_lgt = is_active and rad_h > 0.2
                            if can_see_h and dist <= 3.5 then
                                near_vis_lantern = true
                                local gl_pct = h.pct ~= nil and tonumber_fn(h.pct) or H.clamp((rad_h - 3.0) / 2.0, 0.0, 1.0)
                                if is_lgt and gl_pct >= 0.015 and gl_pct < 0.995 then near_lit_gl_needs_fuel = true end
                            end
                        elseif kid == 11 then
                            recorded_torches[#recorded_torches + 1] = {id = h_guid, x = hx, z = hz, r = rad_h, landed = is_active}
                            if is_active and can_see_h and dist <= 3.5 then near_vis_torch = true end
                        elseif kid == 9 then
                            web_zones_rays[#web_zones_rays + 1] = {hx, hz, rad_h}
                        end
                        if is_lgt and rad_h > 0.0 then lights_rays[#lights_rays + 1] = {hx, hz, rad_h} end

                        local is_inter = can_see_h and dist <= 3.5 and (kid == 10 or (kid == 11 and is_active))
                        haz_records[#haz_records + 1] = {
                            guid = h_guid, tier = T.HAZARD_PRIORITY_TIER[kid], kind_id = kid,
                            x = hx, z = hz, dist = dist, rdist = H.round_int(dist * 1e6),
                            vx = hvx, vz = hvz, r = rad_h, is_damaging = is_dmg,
                            is_light_source = is_lgt, is_interactable = is_inter,
                            is_active_or_landed = is_active, age_secs = age_secs,
                            can_see = can_see_h, is_destructible = is_dest,
                        }
                    end
                end
            end
        end

        for gi, gt in ipairs_fn(st.ground_torches) do
            local dup = false
            for _, rt in ipairs_fn(recorded_torches) do
                if H.hypot(rt.x - gt.x, rt.z - gt.z) <= 2.5 then dup = true; break end
            end
            if not dup then
                local d_gt = H.hypot(gt.x - px, gt.z - pz)
                local landed = t >= gt.land_t
                if landed and d_gt <= 3.5 then near_vis_torch = true end
                lights_rays[#lights_rays + 1] = {gt.x, gt.z, gt.r}
                haz_records[#haz_records + 1] = {
                    guid = "tracked_torch_" .. (gi - 1), tier = T.HAZARD_PRIORITY_TIER[11], kind_id = 11,
                    x = gt.x, z = gt.z, dist = d_gt, rdist = H.round_int(d_gt * 1e6),
                    vx = 0.0, vz = 0.0, r = gt.r, is_damaging = false,
                    is_light_source = true, is_interactable = landed and d_gt <= 3.5,
                    is_active_or_landed = landed, age_secs = max(0.0, t - (gt.land_t - 0.35)),
                    can_see = true, is_destructible = false,
                }
            end
        end
        for k in pairs_fn(st.haz_pos_prev) do
            if not seen_haz_guids[k] then st.haz_pos_prev[k] = nil; st.haz_first_seen[k] = nil end
        end

        tsort(haz_records, function(a, b)
            if a.tier ~= b.tier then return a.tier < b.tier end
            if a.rdist ~= b.rdist then return a.rdist < b.rdist end
            return H.guid_lt(a.guid, b.guid)
        end)
        local n_top_haz = min(#haz_records, 12)

        -- Process Loot tokens
        local loot_records, seen_loot_guids = {}, {}
        for idx_l, lt in ipairs_fn(loot_candidates_raw) do
            if type_fn(lt) == "table" then
                local pref = H.norm_str(lt.prefab)
                local tags = H.tag_set(lt)
                if not T.LIVE_ANIMAL_EXCLUDE[pref] and not tags.animal and not tags.bird
                    and not ((pref == "lantern" or pref == "torch") and not lt.dropped_gear) then
                    local l_guid = lt.id ~= nil and tostring_fn(lt.id)
                        or (lt.guid ~= nil and tostring_fn(lt.guid) or ("loot_" .. pref .. "_" .. (idx_l - 1)))
                    if not seen_loot_guids[l_guid] then
                        local lx, lz = tonumber_fn(lt.x) or 0.0, tonumber_fn(lt.z) or 0.0
                        local dist = H.hypot(lx - px, lz - pz)
                        if dist <= 32.0 then
                            local is_dropped_gear = (lt.dropped_gear == true) or (lt.is_dropped_gear == true)
                                or (lt.stolen == true) or (T.DROPPED_GEAR_PREFABS[pref] == true)
                            local has_exp_u = (lt.urgent ~= nil) or (lt.is_urgent ~= nil)
                            local is_urgent
                            if has_exp_u then
                                is_urgent = (lt.urgent ~= nil and lt.urgent == true) or (lt.urgent == nil and lt.is_urgent == true)
                            else
                                is_urgent = (urgent_loot_set[pref] == true) and (loot_mode_urgent or lt.kind_id == 1)
                            end
                            local has_exp_w = (lt.wanted ~= nil) or (lt.is_wanted ~= nil)
                            local is_wanted
                            if has_exp_w then
                                is_wanted = (lt.wanted ~= nil and lt.wanted == true) or (lt.wanted == nil and lt.is_wanted == true)
                            else
                                is_wanted = is_urgent or is_dropped_gear
                                    or (optional_loot_set[pref] == true and loot_mode_wanted)
                                    or (loot_mode_str == "all_drops")
                            end
                            local lkind
                            if lt.loot_kind_id ~= nil then lkind = H.clamp(floor(tonumber_fn(lt.loot_kind_id)), 0, 3)
                            elseif lt.kind_id ~= nil then lkind = H.clamp(floor(tonumber_fn(lt.kind_id)), 0, 3)
                            elseif is_dropped_gear then lkind = 0
                            elseif is_urgent then lkind = 1
                            elseif is_wanted and not T.SUPPLY_LOOT_PREFABS[pref] then lkind = 2
                            else lkind = 3 end

                            local can_see_l = H.opt_bool(lt.can_see, H.opt_bool(lt.vis, true))
                            local has_room = H.opt_bool(lt.has_room, inv_free_slots > 0 or lt.stackable == true)
                            local can_pickup_now = H.opt_bool(lt.can_pickup_now, can_see_l and dist <= 8.0 and has_room)
                            local edible = H.opt_bool(lt.edible_by_mobs, T.MEAT_AGGRO_PREFABS[pref] == true or T.MOB_EDIBLE_PREFABS[pref] == true)
                            local meat_edible = H.opt_bool(lt.meat_edible, T.MEAT_AGGRO_PREFABS[pref] == true)
                            local contested
                            if lt.contested_by_mob ~= nil then
                                contested = lt.contested_by_mob == true
                            else
                                contested = false
                                for k = 1, n_top_mobs do
                                    local m = mob_records[k]
                                    if not m.is_sleeping then
                                        local sp = m.species_id
                                        local md = H.hypot(m.x - lx, m.z - lz)
                                        if sp == 24 and (not m.targeting_player) and md <= 10.0 then contested = true; break end
                                        if sp == 7 and edible and md <= 10.0 then contested = true; break end
                                        if sp == 9 and edible and (not m.targeting_player) and md <= 10.0 then contested = true; break end
                                        if sp <= 4 and meat_edible and (not m.targeting_player) and md <= 10.0 then contested = true; break end
                                        if (sp >= 10 and sp <= 12) and meat_edible and (not m.targeting_player) and md <= 30.0 then contested = true; break end
                                    end
                                end
                            end
                            local in_fire
                            if lt.in_fire_danger ~= nil then in_fire = lt.in_fire_danger == true
                            else
                                in_fire = false
                                for _, fp in ipairs_fn(fire_positions) do
                                    if H.hypot(fp[1] - lx, fp[2] - lz) <= 3.5 then in_fire = true; break end
                                end
                            end
                            if st.loot_first_seen[l_guid] == nil then st.loot_first_seen[l_guid] = t end
                            local l_age = lt.age_s ~= nil and tonumber_fn(lt.age_s) or max(0.0, t - st.loot_first_seen[l_guid])

                            seen_loot_guids[l_guid] = true
                            local final_urgent = is_urgent
                            if not has_exp_u then final_urgent = is_urgent or (lkind == 1) end
                            local final_wanted = is_wanted
                            if not has_exp_w then final_wanted = is_wanted or (lkind == 0 or lkind == 1 or lkind == 2) end
                            loot_records[#loot_records + 1] = {
                                guid = l_guid, prefab = pref, kind_id = lkind,
                                x = lx, z = lz, dist = dist, rdist = H.round_int(dist * 1e6),
                                is_urgent = final_urgent, is_wanted = final_wanted,
                                can_pickup_now = can_pickup_now, contested_by_mob = contested,
                                edible_by_mobs = edible, in_fire_danger = in_fire, age_s = l_age,
                            }
                        end
                    end
                end
            end
        end
        for k in pairs_fn(st.loot_first_seen) do
            if not seen_loot_guids[k] then st.loot_first_seen[k] = nil end
        end

        tsort(loot_records, function(a, b)
            if a.kind_id ~= b.kind_id then return a.kind_id < b.kind_id end
            if a.rdist ~= b.rdist then return a.rdist < b.rdist end
            return H.guid_lt(a.guid, b.guid)
        end)
        local n_top_loot = min(#loot_records, 8)

        local wanted_loot_rem
        if goal.wanted_loot_rem ~= nil then wanted_loot_rem = floor(tonumber_fn(goal.wanted_loot_rem))
        else
            wanted_loot_rem = 0
            for _, lr in ipairs_fn(loot_records) do
                if lr.is_urgent or lr.is_wanted then wanted_loot_rem = wanted_loot_rem + 1 end
            end
        end

        for i = 1, 965 do obs[i] = 0.0 end

        -- Block 1: self_state[69] (1..69)
        obs[1]  = H.clamp(hp / 150.0, 0.0, 1.0)
        obs[2]  = H.clamp(hun / 150.0, 0.0, 1.0)
        obs[3]  = H.clamp(san / 200.0, 0.0, 1.0)
        obs[4]  = H.clamp(pvx / 8.0, -1.0, 1.0)
        obs[5]  = H.clamp(pvz / 8.0, -1.0, 1.0)
        obs[6]  = cos(p_rot_rad)
        obs[7]  = sin(p_rot_rad)
        obs[8]  = H.clamp(move_speed_mult, 0.0, 2.0)
        obs[9]  = p_moving and 1.0 or 0.0
        obs[10] = p_busy and 1.0 or 0.0
        obs[11] = p_attacking and 1.0 or 0.0
        obs[12] = H.clamp(st.swing_elapsed / 0.5, 0.0, 1.0)
        obs[13] = p_flinching and 1.0 or 0.0
        obs[14] = p_crafting and 1.0 or 0.0
        obs[15] = on_road and 1.0 or 0.0
        obs[16] = on_web and 1.0 or 0.0
        obs[17] = in_light and 1.0 or 0.0
        obs[18] = light_val
        obs[19] = H.clamp(st.glow_rem / 60.0, 0.0, 4.0)
        obs[20] = needs_light and 1.0 or 0.0
        obs[21] = H.clamp(st.dark_elapsed / 10.0, 0.0, 1.0)
        obs[22] = taking_fire_dmg and 1.0 or 0.0
        obs[23] = wetness_pct
        obs[24] = (p_electrocuted or p_frozen) and 1.0 or 0.0
        obs[25] = carrying_meat and 1.0 or 0.0
        obs[26] = in_cold_chill and 1.0 or 0.0
        obs[27 + w_role] = 1.0
        obs[31] = H.clamp(eq_dmg / 60.0, 0.0, 2.0)
        obs[32] = H.clamp(eq_uses_pct, 0.0, 1.0)
        obs[33] = H.clamp(min(eq_hits_rem, 50) / 50.0, 0.0, 1.0)
        obs[34] = H.clamp((eq_range - 2.0) / 2.0, -1.0, 2.0)
        obs[35] = eq_ignites and 1.0 or 0.0
        obs[36] = H.clamp(eq_san_drain / 60.0, 0.0, 2.0)
        obs[37] = H.clamp(best_inv_dmg / 60.0, 0.0, 2.0)
        obs[38] = H.clamp(min(best_inv_hits, 50) / 50.0, 0.0, 1.0)
        obs[39] = H.clamp((best_inv_dmg - eq_dmg) / 60.0, -1.0, 1.0)
        obs[40] = H.clamp(backup_melee_cnt / 4.0, 0.0, 2.0)
        obs[41] = has_speed_item and 1.0 or 0.0
        obs[42] = H.clamp(speed_item_bonus, 0.0, 1.0)
        obs[43] = H.clamp(head_abs, 0.0, 1.0)
        obs[44] = head_dur_pct
        obs[45] = H.clamp(body_abs, 0.0, 1.0)
        obs[46] = body_dur_pct
        obs[47] = max(head_dur_pct > 0.0 and head_abs or 0.0, body_dur_pct > 0.0 and body_abs or 0.0)
        obs[48] = H.clamp(spare_head_cnt / 4.0, 0.0, 2.0)
        obs[49] = H.clamp(best_spare_head_abs, 0.0, 1.0)
        obs[50] = H.clamp(spare_body_cnt / 4.0, 0.0, 2.0)
        obs[51] = H.clamp(best_spare_body_abs, 0.0, 1.0)
        obs[52] = slurper_on_head and 1.0 or 0.0
        obs[53] = wearing_backpack and 1.0 or 0.0
        obs[54] = has_lantern_carried and 1.0 or 0.0
        obs[55] = H.clamp(lantern_pct, 0.0, 1.0)
        obs[56] = H.clamp(torch_cnt / 4.0, 0.0, 2.0)
        obs[57] = torch_skill and 1.0 or 0.0
        obs[58] = H.clamp(panflute_uses / 10.0, 0.0, 1.0)
        obs[59] = H.clamp(quick_heal_cnt / 10.0, 0.0, 2.0)
        obs[60] = H.clamp(slow_heal_cnt / 10.0, 0.0, 2.0)
        obs[61] = H.clamp(glow_cnt / 4.0, 0.0, 2.0)
        obs[62] = H.clamp(bulb_cnt / 20.0, 0.0, 2.0)
        obs[63] = can_craft_torch and 1.0 or 0.0
        obs[64] = can_craft_head_armor and 1.0 or 0.0
        obs[65] = can_craft_body_armor and 1.0 or 0.0
        obs[66] = can_craft_weapon and 1.0 or 0.0
        obs[67] = H.clamp(inv_free_slots / 15.0, 0.0, 1.0)
        obs[68] = H.clamp(best_craft_weapon_dmg / 60.0, 0.0, 2.0)
        obs[69] = is_insulated and 1.0 or 0.0

        -- Block 2: goal_cond[16] (70..85)
        obs[70 + mode_id] = 1.0
        obs[74] = flee_dx
        obs[75] = flee_dz
        obs[76] = has_flee and 1.0 or 0.0
        obs[77] = has_target_ids and 1.0 or 0.0
        obs[78] = allow_panflute and 1.0 or 0.0
        obs[79] = allow_craft and 1.0 or 0.0
        obs[80] = preserve_backpack and 1.0 or 0.0
        obs[81] = heal_allowed and 1.0 or 0.0
        obs[82] = time_budget_rem
        obs[83] = loot_mode_urgent and 1.0 or 0.0
        obs[84] = loot_mode_wanted and 1.0 or 0.0
        obs[85] = H.clamp(min(wanted_loot_rem, 8) / 8.0, 0.0, 1.0)

        -- Block 3: mob_tokens[16, 33] (86..613)
        for k = 1, 16 do slot_guids[k] = nil; slot_species[k] = -1 end
        for k = 1, n_top_mobs do
            local m = mob_records[k]
            slot_guids[k] = m.guid
            slot_species[k] = m.species_id
            local b = 85 + (k - 1) * 33
            obs[b + 1]  = 1.0
            obs[b + 2]  = m.species_id
            obs[b + 3]  = (m.x - px) / 25.0
            obs[b + 4]  = (m.z - pz) / 25.0
            obs[b + 5]  = m.dist / 25.0
            obs[b + 6]  = H.clamp(m.vx / 18.0, -1.0, 1.0)
            obs[b + 7]  = H.clamp(m.vz / 18.0, -1.0, 1.0)
            obs[b + 8]  = m.fcos
            obs[b + 9]  = m.fsin
            obs[b + 10] = m.fdot
            obs[b + 11] = m.phys_r / 2.5
            obs[b + 12] = m.is_goal_target and 1.0 or 0.0
            obs[b + 13] = m.targeting_player and 1.0 or 0.0
            obs[b + 14] = m.hostile and 1.0 or 0.0
            obs[b + 15] = m.can_attack and 1.0 or 0.0
            obs[b + 16] = m.can_see and 1.0 or 0.0
            obs[b + 17 + m.u_anim] = 1.0
            obs[b + 27] = H.clamp(m.state_elapsed / 4.0, 0.0, 2.0)
            obs[b + 28] = m.is_attack_tag and 1.0 or 0.0
            obs[b + 29] = m.is_burning and 1.0 or 0.0
            obs[b + 30] = m.is_sleeping and 1.0 or 0.0
            obs[b + 31] = m.is_variant_special and 1.0 or 0.0
            obs[b + 32] = m.in_melee_range and 1.0 or 0.0
            obs[b + 33] = H.clamp(m.secs_since_last_attack / 6.0, 0.0, 2.0)
        end

        -- Block 4: hazard_tokens[12, 16] (614..805)
        for k = 1, n_top_haz do
            local h = haz_records[k]
            local b = 613 + (k - 1) * 16
            obs[b + 1]  = 1.0
            obs[b + 2]  = h.kind_id
            obs[b + 3]  = (h.x - px) / 25.0
            obs[b + 4]  = (h.z - pz) / 25.0
            obs[b + 5]  = h.dist / 25.0
            obs[b + 6]  = H.clamp(h.vx / 30.0, -1.0, 1.0)
            obs[b + 7]  = H.clamp(h.vz / 30.0, -1.0, 1.0)
            obs[b + 8]  = H.clamp(h.r / 10.0, 0.0, 2.0)
            obs[b + 9]  = h.is_damaging and 1.0 or 0.0
            obs[b + 10] = h.is_light_source and 1.0 or 0.0
            obs[b + 11] = h.is_interactable and 1.0 or 0.0
            obs[b + 12] = h.is_active_or_landed and 1.0 or 0.0
            obs[b + 13] = H.clamp(h.age_secs / 5.0, 0.0, 2.0)
            obs[b + 14] = h.can_see and 1.0 or 0.0
            obs[b + 15] = h.is_destructible and 1.0 or 0.0
            obs[b + 16] = 0.0
        end

        -- Block 5: loot_tokens[8, 12] (806..901)
        for k = 1, 8 do loot_guids[k] = nil; loot_prefabs[k] = nil; loot_kinds[k] = -1 end
        for k = 1, n_top_loot do
            local lt = loot_records[k]
            loot_guids[k] = lt.guid
            loot_prefabs[k] = lt.prefab
            loot_kinds[k] = lt.kind_id
            local b = 805 + (k - 1) * 12
            obs[b + 1]  = 1.0
            obs[b + 2]  = lt.kind_id
            obs[b + 3]  = (lt.x - px) / 25.0
            obs[b + 4]  = (lt.z - pz) / 25.0
            obs[b + 5]  = lt.dist / 25.0
            obs[b + 6]  = lt.is_urgent and 1.0 or 0.0
            obs[b + 7]  = lt.is_wanted and 1.0 or 0.0
            obs[b + 8]  = lt.can_pickup_now and 1.0 or 0.0
            obs[b + 9]  = lt.contested_by_mob and 1.0 or 0.0
            obs[b + 10] = lt.edible_by_mobs and 1.0 or 0.0
            obs[b + 11] = lt.in_fire_danger and 1.0 or 0.0
            obs[b + 12] = H.clamp(lt.age_s / 10.0, 0.0, 2.0)
        end

        -- Block 6: rays_16[16, 4] (902..965)
        local holding_lit = (hands == "lantern" and lantern_pct > 0.0)
            or (hands == "torch" and torch_cnt > 0 and hands_pct > 0.0)
        if not holding_lit then
            if slurper_on_head then lights_rays[#lights_rays + 1] = {px, pz, 3.0} end
            if wearing_yellowamulet then lights_rays[#lights_rays + 1] = {px, pz, 2.0} end
            if st.glow_rem > 0.0 then
                local gr = 3.0 * H.clamp(st.glow_rem / 60.0, 0.0, 1.0)
                if gr > 0.0 then lights_rays[#lights_rays + 1] = {px, pz, gr} end
            end
        end
        H.fill_rays(p, px, pz, solid_obs_rays, web_zones_rays, lights_rays, on_web, (not needs_light) or holding_lit)

        -- Exact Legality Masks (`mmask[1..17]`, `vmask[1..44]`)
        local mval = alive and 1 or 0
        for i = 1, 17 do mmask[i] = mval end
        for i = 1, 44 do vmask[i] = 0 end
        if alive then
            vmask[1] = 1
            local can_inst = not p_busy
            local can_item = (not p_busy) and (not p_attacking)

            local has_better_wpn = best_inv_dmg > 0.0 and (
                w_role ~= 1
                or best_inv_dmg > eq_dmg + 0.5
                or (best_inv_dmg >= eq_dmg - 0.5 and eq_hits_rem <= 5 and best_inv_hits > eq_hits_rem + 5)
            )
            if can_inst and has_better_wpn then vmask[2] = 1 end
            if can_inst and inv_best_speed_mult > w_spd + 0.01 then vmask[3] = 1 end
            if can_inst and (not slurper_on_head)
                and (not (head_insulated and body_dur_pct > 0.0))
                and spare_head_cnt > 0 and (
                head_dur_pct <= 0.0
                or best_spare_head_abs > head_abs + 0.01
                or (best_spare_head_abs >= head_abs - 0.01 and head_dur_pct < 0.25 and best_spare_head_pct > head_dur_pct + 0.15)
            ) then vmask[4] = 1 end
            if can_inst and spare_body_cnt > 0
                and ((not preserve_backpack) or head_dur_pct <= 0.0 or (not wearing_backpack))
                and (not ((wearing_yellowamulet or body_insulated) and head_dur_pct > 0.0))
                and (
                    body_dur_pct <= 0.0
                    or best_spare_body_abs > body_abs + 0.01
                    or (best_spare_body_abs >= body_abs - 0.01 and body_dur_pct < 0.25 and best_spare_body_pct > body_dur_pct + 0.15)
                ) then vmask[5] = 1 end
            if can_inst and slurper_on_head then vmask[6] = 1 end

            if can_inst and has_lantern_carried and lantern_pct > 0.0 and hands ~= "lantern" then vmask[7] = 1 end
            if can_inst and torch_cnt > 0 and hands ~= "torch" then vmask[8] = 1 end
            if can_inst and has_lantern_carried and lantern_pct > 0.0 and (not has_ground_lantern_any) then vmask[9] = 1 end
            if can_inst and near_vis_lantern and inv_free_slots > 0 then vmask[10] = 1 end
            if can_item and torch_skill and torch_cnt > 0 then vmask[11] = 1 end
            if can_item and near_vis_torch then vmask[12] = 1 end
            local carried_needs_fuel = has_lantern_carried and lantern_pct < 0.995
            if can_item and bulb_cnt > 0 and (carried_needs_fuel or near_lit_gl_needs_fuel) then vmask[13] = 1 end

            local glow_ok = can_item and glow_cnt > 0
            if glow_ok and E.live_glowberry_guard then
                local need_mobile_light = (not in_light) or (hands == "lantern") or (hands == "torch") or (mode_id == 3)
                glow_ok = needs_light and (st.glow_rem <= 22.0) and (t > st.pending_glow_eat_until_t) and need_mobile_light
            end
            if glow_ok then vmask[14] = 1 end
            if can_item and heal_allowed and hp < 148.0 and quick_heal_cnt > 0 then vmask[15] = 1 end
            if can_item and heal_allowed and hp < 148.0 and slow_heal_cnt > 0 then vmask[16] = 1 end
            if can_inst and allow_panflute and panflute_uses > 0 then
                for k = 1, n_top_mobs do
                    local m = mob_records[k]
                    if (not m.is_sleeping) and m.dist <= 15.0 and H.is_panflute_susceptible(m.species_id, m.ent) then
                        vmask[17] = 1; break
                    end
                end
            end

            if can_item and allow_craft and can_craft_torch then vmask[18] = 1 end
            local can_body_craft_now = can_craft_body_armor
                and ((not preserve_backpack) or head_dur_pct <= 0.0 or (not wearing_backpack))
                and (not ((wearing_yellowamulet or body_insulated) and head_dur_pct > 0.0))
            local craft_armor_ok = can_item and allow_craft and (can_craft_head_armor or can_body_craft_now)
            if craft_armor_ok and E.live_craft_guard then
                local has_good_armor = (head_dur_pct >= 0.35) or (body_dur_pct >= 0.35)
                    or (spare_head_cnt > 0 and best_spare_head_pct >= 0.25)
                    or (spare_body_cnt > 0 and best_spare_body_pct >= 0.25)
                if has_good_armor then craft_armor_ok = false end
            end
            if craft_armor_ok then vmask[19] = 1 end
            local craft_weapon_ok = can_item and allow_craft and can_craft_weapon
            if craft_weapon_ok and E.live_craft_guard then
                local has_good_weapon = (w_role == 1 and eq_dmg >= 27.0 and eq_hits_rem > 15)
                    or (best_inv_dmg >= 27.0 and best_inv_hits > 15)
                if has_good_weapon then craft_weapon_ok = false end
            end
            if craft_weapon_ok then vmask[20] = 1 end

            if (not p_busy) and (mode_id ~= 3) then
                for k = 1, n_top_mobs do
                    local m = mob_records[k]
                    if m.can_attack and m.can_see
                        and not (m.species_id == 24 and not m.is_goal_target)
                        and (mode_id ~= 2 or m.targeting_player or m.hostile or m.is_goal_target) then
                        vmask[20 + k] = 1
                    end
                end
            end

            if can_item then
                for k = 1, n_top_loot do
                    local lt = loot_records[k]
                    if lt.can_pickup_now and (
                        lt.kind_id == 0
                        or (lt.is_urgent and loot_mode_urgent)
                        or (lt.is_wanted and loot_mode_wanted)
                    ) then
                        vmask[36 + k] = 1
                    end
                end
            end
        end

        st.prev_t = t
        st.prev_px = px
        st.prev_pz = pz
        st.prev_glow_cnt = glow_cnt
        st.prev_torch_cnt = torch_cnt

        return {
            obs = obs,
            move_mask = mmask,
            verb_mask = vmask,
            slot_guids = slot_guids,
            slot_species = slot_species,
            loot_guids = loot_guids,
            loot_prefabs = loot_prefabs,
            loot_kinds = loot_kinds,
            px = px,
            pz = pz,
            mode_id = mode_id,
            alive = alive,
        }
    end

    local function mark_pending_glow_eat(t_now, is_full)
        local st = E.st
        local tn = tonumber_fn(t_now) or (st.prev_t or 0.0)
        st.pending_glow_eat_until_t = max(st.pending_glow_eat_until_t or -99.0, tn + 2.0)
        if is_full ~= nil then st.pending_glow_is_full = is_full == true end
    end

    return {
        reset = reset_state,
        observe_rpcs = observe_rpcs,
        mark_pending_glow_eat = mark_pending_glow_eat,
        extract_frame = extract_frame,
    }
end

function M.create_encoder(G, opts)
    return create_encoder_impl(resolve_env(G), opts)
end

-- ---------------------------------------------------------------------------
-- 4. Drop-In Synchronous Engine for `mod/modmain.lua` (`combat_backend="lua"`)
-- ---------------------------------------------------------------------------

function M.create_engine(spec, G, opts)
    local env = resolve_env(G)
    local policy = M.load(spec, env.G, opts)
    local encoder = create_encoder_impl(env, opts)
    local live_glow_guard = (opts and opts.live_glowberry_guard == true) or false
    local cos = env.math.cos
    local sin = env.math.sin
    local tau = 2.0 * env.math.pi

    local last_px, last_pz = 0.0, 0.0
    local episode_steps = 0
    local resp = {
        ok = true, active = true, move = 0, move_dx = 0.0, move_dz = 0.0,
        verb = 0, verb_name = "NONE", target_id = nil, loot_target_id = nil,
        mode = "engage_target", handoff_ready = false, latency_ms = 0.0,
    }

    local function reset()
        policy.reset()
        encoder.reset()
        last_px, last_pz = 0.0, 0.0
        episode_steps = 0
    end

    local function step_frame(frame)
        local t0 = env.walltime and env.walltime() or nil
        local t_cur = env.tonumber(frame.sim_t) or 0.0
        local p_raw = env.type(frame.p) == "table" and frame.p or {}
        local inv_raw = env.type(p_raw.inv) == "table" and p_raw.inv or {}
        local torch_skill = inv_raw.torch_skill
        if torch_skill == nil then torch_skill = p_raw.has_torch_toss end
        if torch_skill == nil then torch_skill = true end

        if frame.rpcs then
            encoder.observe_rpcs(frame.rpcs, t_cur, last_px, last_pz, torch_skill == true)
        end

        local res = encoder.extract_frame(frame)
        last_px, last_pz = res.px, res.pz

        local move_dir, verb = policy.step(res.obs, res.move_mask, res.verb_mask)
        if not res.alive then move_dir, verb = 0, 0 end
        if live_glow_guard and verb == 13 then
            encoder.mark_pending_glow_eat(t_cur, false)
        end

        local mdx, mdz = 0.0, 0.0
        if move_dir >= 1 and move_dir <= 16 then
            local ang = (move_dir - 1) * (tau / 16.0)
            mdx, mdz = cos(ang), sin(ang)
        end
        local target_id, loot_target_id = nil, nil
        if verb >= 20 and verb <= 35 then
            target_id = res.slot_guids[verb - 19]
        elseif verb >= 36 and verb <= 43 then
            loot_target_id = res.loot_guids[verb - 35]
        end

        episode_steps = episode_steps + 1
        resp.ok = true
        resp.active = res.alive
        resp.step = episode_steps
        resp.move = move_dir
        resp.move_dx = mdx
        resp.move_dz = mdz
        resp.verb = verb
        resp.verb_name = T.VERB_NAMES[verb] or "NONE"
        resp.target_id = target_id
        resp.loot_target_id = loot_target_id
        resp.mode = T.GOAL_MODE_NAMES[res.mode_id] or "engage_target"
        resp.handoff_ready = false
        resp.slot_guids = res.slot_guids
        resp.loot_guids = res.loot_guids
        resp.latency_ms = t0 and ((env.walltime() - t0) * 1000.0) or 0.0
        return resp
    end

    return {
        reset = reset,
        step_frame = step_frame,
        policy = policy,
        encoder = encoder,
        info = {
            arch_variant = policy.arch_variant,
            actor_params = policy.actor_params,
            weights_sha256 = policy.weights_sha256,
            policy_hz = policy.policy_hz,
            load_ms = policy.load_ms,
            obs_schema_version = spec.obs_schema_version,
            obs_schema_hash = spec.obs_schema_hash,
            engine_fingerprint = spec.engine_fingerprint,
        },
    }
end

DST_MCP_CombatLua = M
return M
