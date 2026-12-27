-- Pure-Lua 5.1.4 `int8 RK` Ancient Guardian (`ag_v2`, `OBS_DIM=196`) Policy Runtime.
-- 100% DST Client Mod Sandbox Legal: uses ONLY `GLOBAL` standard libraries (no `io`, `os`, `ffi`).
-- Zero per-step inference allocations (`0.000000 KB`/step GC), zero `math.exp` calls,
-- strictly <= 15 upvalues per closure (stock Lua 5.1 hard cap = 60),
-- exact `sim/train/lua_ag_student.py` (`fake_int8=True`) 1:1 logit & argmax parity.
--
-- Public API (exported as both `DST_MCP_AgLua` in mod env and returned table):
--   M.load(spec, G, opts) -> `{reset, step(obs, move_mask, verb_mask), move_logits, verb_logits, hidden, load_ms, info}`

local G_DEFAULT = GLOBAL

local M = {}
M.OBS_SCHEMA_VERSION = "ag_v2"
M.EXPECTED_OBS_SCHEMA_HASH = "0x14506574103c945d"
M.EXPECTED_ENGINE_FINGERPRINT = "0x46a13b7a2321dd7d"
M.OBS_DIM = 196
M.MOVE_ACTIONS = 17
M.VERB_ACTIONS = 18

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
    return {
        G = G,
        load_fn = load_fn,
        math = getg("math"),
        string = getg("string"),
        table = getg("table"),
        error = err_fn,
        type = getg("type"),
        tostring = getg("tostring"),
        walltime = getg("walltime"),
    }
end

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
    -- Using closure-bound upvalues `(b, sc)`, `function(x, y)` has 2 params + 1 `a` + K locals:
    -- K <= 196 uses 199 <= 200 locals (single-pass 100% RK immediate hits, even for OBS_DIM=196!).
    local single_pass = (K_cols <= 196)
    local block_rows = single_pass and ((M_rows > 384) and 192 or 128) or 32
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

function M.load(spec, G, opts)
    local env = resolve_env(G)
    local sqrt = env.math.sqrt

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
    local C = {
        enc_dim = enc_dim,
        inv_enc = 1.0 / enc_dim,
        hidden_dim = hidden_dim,
        h2 = 2 * hidden_dim,
        gru_rank = gru_rank,
        move_n = M.MOVE_ACTIONS,
        verb_n = M.VERB_ACTIONS,
    }

    local load_ms = env.walltime and (env.walltime() * 1000.0 - t0) or 0.0

    local function reset()
        local h = S.h
        for i = 1, C.hidden_dim do h[i] = 0.0 end
    end

    -- Strictly <= 6 upvalues (K, S, C, sqrt)! Zero allocations per step!
    local function step(obs, move_mask, verb_mask)
        local ed = C.enc_dim
        local inv_e = C.inv_enc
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
        if C.gru_rank == 0 then
            K.gru_ih(z2, gi)
            K.gru_hh(h, gh)
        else
            local tr = S.tmp_r
            K.gru_ih_v(z2, tr)
            K.gru_ih_u(tr, gi)
            K.gru_hh_v(h, tr)
            K.gru_hh_u(tr, gh)
        end
        local H = C.hidden_dim
        local H2 = C.h2
        for i = 1, H do
            local r = 0.2 * (gi[i] + gh[i]) + 0.5
            if r < 0.0 then r = 0.0 elseif r > 1.0 then r = 1.0 end
            local z = 0.2 * (gi[H + i] + gh[H + i]) + 0.5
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
        for i = 1, C.move_n do
            local ok = (move_mask == nil) or (move_mask[i] == true) or (move_mask[i] ~= false and move_mask[i] ~= nil and move_mask[i] > 0)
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
        for i = 1, C.verb_n do
            local ok = (verb_mask == nil) or (verb_mask[i] == true) or (verb_mask[i] ~= false and verb_mask[i] ~= nil and verb_mask[i] > 0)
            if ok then
                any_v = true
                local v = vl[i]
                if v > best_vv then best_vv = v; best_v = i - 1 end
            end
        end
        if not any_v then best_v = 0 end

        return best_m, best_v, ml, vl
    end

    return {
        reset = reset,
        step = step,
        move_logits = S.move_logits,
        verb_logits = S.verb_logits,
        hidden = S.h,
        load_ms = load_ms,
        info = {
            obs_schema_version = spec.obs_schema_version,
            obs_schema_hash = spec.obs_schema_hash,
            engine_fingerprint = spec.engine_fingerprint,
            weights_sha256 = spec.weights_sha256,
            policy_hz = spec.policy_hz,
            actor_params = spec.actor_params,
            enc_dim = enc_dim,
            hidden_dim = hidden_dim,
            gru_rank = gru_rank,
        },
    }
end

DST_MCP_AgLua = M
return M
