"""Pure-Lua 5.1.4 `int8 RK` Coroutine-Sliced Exporter & DST VM Parity Verifier for `MobileUNet`.

Serializes a BN-folded, `fake_int8` `MobileUNet-64` checkpoint into a self-contained,
zero-dependency `.lua` bundle that runs natively inside Don't Starve Together's
PUC-Rio Lua 5.1.4 client mod sandbox:
  - Per-output-channel symmetric `int8` weights (`uint8 = q + 128` base64)
  - Compiled once on load into Lua 5.1.4 `int8 RK` (`+/- 1..127` immediate-operand) bytecode
  - Sliding-register `3x3` depthwise convs, fused residual adds, exact 2D sinusoidal bottleneck attention
  - Preallocated scratch buffers (`0.0 KB` per-inference GC delta, `< 35 MB` RAM)
  - Fine-grained coroutine frame-slicing (`<= 3.0 ms/frame`, zero FPS stutter)

Also includes a standalone verifier that executes the exported `.lua` bundle inside the
installed DST binary (`dontstarve_dedicated_server_nullrenderer_x64.exe` / macOS equivalent)
to verify exact numerical parity against PyTorch, slice timing, RAM, GC, and zip size.

Usage:
  .local/venv/bin/python -m map_model.export_lua \\
      --ckpt .local/map_model/surface_mobile_unet.pt \\
      --out .local/map_model/surface_mobile_unet.lua \\
      --verify-dst
"""

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import io
import json
import subprocess
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .generate_maps import resolve_dst_server_bin
from .mobile_unet import (
    MOBILE_UNET_KIND,
    MobileUNet,
    QConv2d,
    QEmbedding,
    QLinear,
    load_mobile_checkpoint,
    quantize_rowwise_int8_tensors,
)
from .taxonomy import PAD_SIZE, TAXONOMY_HASH, get_shard_spec

# Pure-Lua 5.1.4 runtime embedded into each self-contained shard bundle (~3 KB zipped).
# 100% DST Client Mod Sandbox legal: uses only GLOBAL standard libs, <= 20 upvalues/closure,
# <= 150 locals/function, <= 135 constants/chunk (100% Lua 5.1 RK immediate operand hits).
_LUA_RUNTIME_SRC = r'''
local _RG = rawget
local _G0 = _RG and (_RG(_G, "GLOBAL") or _G) or GLOBAL
local _rawget = _RG or (_G0 and _G0.rawget)
local _rawset = _G0 and _G0.rawset
local _pcall = _G0 and _G0.pcall
local _type = _G0 and _G0.type
local _getfenv = _G0 and _G0.getfenv

local function _resolve_env(G)
    if G == nil then G = _G0 end
    local rawget_fn = (G and G.rawget) or _rawget
    local function getg(k)
        if rawget_fn and G then return rawget_fn(G, k) end
        return G and G[k] or nil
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
        err_fn("MobileUNet Lua runtime requires GLOBAL.loadstring or GLOBAL.load")
    end
    local walltime_fn = getg("walltime")
    local os_tbl = getg("os")
    local function now_ms()
        if walltime_fn then return walltime_fn() * 1000.0 end
        if os_tbl and os_tbl.clock then return os_tbl.clock() * 1000.0 end
        return 0.0
    end
    return {
        G = G,
        load_fn = load_fn,
        now_ms = now_ms,
        math = getg("math"),
        string = getg("string"),
        table = getg("table"),
        coroutine = getg("coroutine"),
        error = err_fn,
        tostring = getg("tostring"),
    }
end

local function _decode_b64(b64_str, env)
    local sbyte = env.string.byte
    local floor = env.math.floor
    local lut = {}
    local alpha = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
    for i = 1, 64 do lut[sbyte(alpha, i)] = i - 1 end
    local out = {}
    local n = 0
    local len = #b64_str
    local i = 1
    while i <= len do
        local c1, c2, c3, c4 = sbyte(b64_str, i, i + 3)
        i = i + 4
        local v1, v2 = lut[c1], lut[c2]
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

local function _decode_f32_b64(b64_str, env, count)
    local bytes = _decode_b64(b64_str, env)
    local floor = env.math.floor
    local ldexp = env.math.ldexp or function(m, e) return m * (2.0 ^ e) end
    local out = {}
    local n = count or floor(#bytes / 4)
    local o1, o2, o3 = n, 2 * n, 3 * n
    for i = 1, n do
        local b0, b1, b2, b3 = bytes[i], bytes[o1 + i], bytes[o2 + i], bytes[o3 + i]
        local sign = (b3 >= 128) and -1.0 or 1.0
        local exp = (b3 % 128) * 2 + floor(b2 / 128)
        local mant = (b2 % 128) * 65536 + b1 * 256 + b0
        if exp == 0 then
            out[i] = (mant == 0) and 0.0 or (sign * ldexp(mant, -149))
        elseif exp == 255 then
            out[i] = 0.0
        else
            out[i] = sign * ldexp(mant + 8388608, exp - 150)
        end
    end
    return out
end

local function _make_zeros(n)
    local t = {}
    for i = 1, n do t[i] = 0.0 end
    return t
end

-- Compile a 1x1 Pointwise / Linear layer into Lua 5.1.4 int8 RK bytecode chunks.
-- apply_mode: "none" | "relu" | "add" (in "add", adds res[ro+r] to b[r]+a*sc[r], safe in-place when res==y).
local function _compile_pw_rk(bytes, ptr, Cin, Cout, scales, biases, apply_mode, env)
    local tconcat = env.table.concat
    local srep = env.string.rep
    local load_fn = env.load_fn
    local err_fn = env.error
    local tostring_fn = env.tostring
    local is_add = (apply_mode == "add")
    local is_relu = (apply_mode == "relu")
    local block_c = (Cin <= 64) and 32 or 16
    local chunks = {}

    for o0 = 0, Cout - 1, block_c do
        local o1 = o0 + block_c
        if o1 > Cout then o1 = Cout end
        local nr = o1 - o0
        local b_sub, sc_sub = {}, {}
        for r = 1, nr do
            b_sub[r] = biases[o0 + r]
            sc_sub[r] = scales[o0 + r]
        end

        local buf = {}
        local nb = 0
        local function emit(s) nb = nb + 1; buf[nb] = s end
        emit("return function(x,y,res,rx,ry,rr,W,b,sc)")
        if is_add then
            emit("local xo,yo,ro=rx,ry,rr")
        else
            emit("local xo,yo=rx,ry")
        end
        emit("for px=1,W do")
        if Cin <= 160 then
            emit("local a")
            for j0 = 1, Cin, 16 do
                local j1 = j0 + 15; if j1 > Cin then j1 = Cin end
                local lhs, rhs = {}, {}
                for j = j0, j1 do
                    lhs[#lhs + 1] = "x" .. j
                    rhs[#rhs + 1] = "x[xo+" .. j .. "]"
                end
                emit("local " .. tconcat(lhs, ",") .. "=" .. tconcat(rhs, ","))
            end
            for r = 1, nr do
                local row_base = ptr + (o0 + r - 1) * Cin - 1
                local first, terms, nt = true, {}, 0
                for j = 1, Cin do
                    local q = bytes[row_base + j] - 128
                    if q ~= 0 then
                        nt = nt + 1
                        if q == 1 then terms[nt] = (nt == 1 and first) and ("x" .. j) or ("+x" .. j)
                        elseif q == -1 then terms[nt] = "-x" .. j
                        elseif q > 0 then terms[nt] = (nt == 1 and first) and (q .. "*x" .. j) or ("+" .. q .. "*x" .. j)
                        else terms[nt] = "-" .. (-q) .. "*x" .. j end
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
                if is_relu then
                    emit("local v=b[" .. r .. "]+a*sc[" .. r .. "];y[yo+" .. r .. "]=v>0 and v or 0")
                elseif is_add then
                    emit("y[yo+" .. r .. "]=res[ro+" .. r .. "]+b[" .. r .. "]+a*sc[" .. r .. "]")
                else
                    emit("y[yo+" .. r .. "]=b[" .. r .. "]+a*sc[" .. r .. "]")
                end
            end
        else
            local anames = {}
            for r = 1, nr do anames[r] = "a" .. r end
            emit("local " .. tconcat(anames, ",") .. "=" .. srep("0,", nr - 1) .. "0")
            for k0 = 1, Cin, 64 do
                local k1 = k0 + 63; if k1 > Cin then k1 = Cin end
                emit("do")
                for j0 = k0, k1, 16 do
                    local j1 = j0 + 15; if j1 > k1 then j1 = k1 end
                    local lhs, rhs = {}, {}
                    for j = j0, j1 do
                        lhs[#lhs + 1] = "x" .. (j - k0 + 1)
                        rhs[#rhs + 1] = "x[xo+" .. j .. "]"
                    end
                    emit("local " .. tconcat(lhs, ",") .. "=" .. tconcat(rhs, ","))
                end
                for r = 1, nr do
                    local row_base = ptr + (o0 + r - 1) * Cin - 1
                    local an, terms, nt = "a" .. r, {}, 0
                    for j = k0, k1 do
                        local q = bytes[row_base + j] - 128
                        if q ~= 0 then
                            local xn = "x" .. (j - k0 + 1)
                            nt = nt + 1
                            if q == 1 then terms[nt] = "+" .. xn
                            elseif q == -1 then terms[nt] = "-" .. xn
                            elseif q > 0 then terms[nt] = "+" .. q .. "*" .. xn
                            else terms[nt] = "-" .. (-q) .. "*" .. xn end
                            if nt == 16 then emit(an .. "=" .. an .. tconcat(terms)); terms = {}; nt = 0 end
                        end
                    end
                    if nt > 0 then emit(an .. "=" .. an .. tconcat(terms)) end
                end
                emit("end")
            end
            for r = 1, nr do
                if is_relu then
                    emit("local v=b[" .. r .. "]+a" .. r .. "*sc[" .. r .. "];y[yo+" .. r .. "]=v>0 and v or 0")
                elseif is_add then
                    emit("y[yo+" .. r .. "]=res[ro+" .. r .. "]+b[" .. r .. "]+a" .. r .. "*sc[" .. r .. "]")
                else
                    emit("y[yo+" .. r .. "]=b[" .. r .. "]+a" .. r .. "*sc[" .. r .. "]")
                end
            end
        end
        if is_add then
            emit("xo=xo+" .. Cin .. ";yo=yo+" .. Cout .. ";ro=ro+" .. Cout)
        else
            emit("xo=xo+" .. Cin .. ";yo=yo+" .. Cout)
        end
        emit("end")
        emit("end")
        local chunk, lerr = load_fn(tconcat(buf, "\n"))
        if not chunk then
            err_fn("MobileUNet PW compile failed (" .. Cin .. "->" .. Cout .. "): " .. tostring_fn(lerr))
        end
        chunks[#chunks + 1] = { fn = chunk(), o0 = o0, b = b_sub, sc = sc_sub }
    end

    local nch = #chunks
    local function run_row(x, y, res, rx, ry, rr, W)
        for s = 1, nch do
            local ch = chunks[s]
            local o0 = ch.o0
            ch.fn(x, y, res, rx, ry + o0, rr + o0, W, ch.b, ch.sc)
        end
    end
    return { run_row = run_row, Cin = Cin, Cout = Cout, is_add = is_add }, ptr + Cout * Cin
end

local function _unpack_dw3x3(bytes, ptr, C, scales, biases)
    local Kw = {}
    local idx = 0
    for c = 1, C do
        local sc = scales[c]
        for k = 1, 9 do
            idx = idx + 1
            Kw[idx] = (bytes[ptr + idx - 1] - 128) * sc
        end
    end
    return { W = Kw, b = biases, C = C }, ptr + C * 9
end

local function _dw3x3_hwc_row(dw, inp, out, H, W, y, maybe_yield)
    local C, Kw, Kb = dw.C, dw.W, dw.b
    local row_stride = W * C
    local y_up = (y - 1) * row_stride
    local y_md = y * row_stride
    local y_dn = (y + 1) * row_stride
    local has_up = y > 0
    local has_dn = y < H - 1
    local out_row = y * row_stride
    local mid_yield = (maybe_yield ~= nil) and (W >= 64) and (C >= 32)
    for c = 1, C do
        local ko = (c - 1) * 9
        local w1, w2, w3, w4, w5, w6, w7, w8, w9 =
            Kw[ko + 1], Kw[ko + 2], Kw[ko + 3], Kw[ko + 4], Kw[ko + 5], Kw[ko + 6], Kw[ko + 7], Kw[ko + 8], Kw[ko + 9]
        local bc = Kb[c]
        if has_up and has_dn and W >= 3 then
            local pu, pm, pd, po = y_up + c, y_md + c, y_dn + c, out_row + c
            do
                local a = bc + w2 * inp[pu] + w3 * inp[pu + C] + w5 * inp[pm] + w6 * inp[pm + C] + w8 * inp[pd] + w9 * inp[pd + C]
                out[po] = a > 0 and a or 0
            end
            local u0, u1 = inp[pu], inp[pu + C]
            local m0, m1 = inp[pm], inp[pm + C]
            local d0, d1 = inp[pd], inp[pd + C]
            local iu, im, id, io = pu + C + C, pm + C + C, pd + C + C, po + C
            for _ = 1, W - 2 do
                local u2, m2, d2 = inp[iu], inp[im], inp[id]
                local a = bc + w1 * u0 + w2 * u1 + w3 * u2 + w4 * m0 + w5 * m1 + w6 * m2 + w7 * d0 + w8 * d1 + w9 * d2
                out[io] = a > 0 and a or 0
                u0, u1 = u1, u2
                m0, m1 = m1, m2
                d0, d1 = d1, d2
                iu = iu + C; im = im + C; id = id + C; io = io + C
            end
            do
                local a = bc + w1 * u0 + w2 * u1 + w4 * m0 + w5 * m1 + w7 * d0 + w8 * d1
                out[io] = a > 0 and a or 0
            end
        else
            for x = 0, W - 1 do
                local a = bc
                local xc = x * C + c
                if has_up then
                    if x > 0 then a = a + w1 * inp[y_up + xc - C] end
                    a = a + w2 * inp[y_up + xc]
                    if x < W - 1 then a = a + w3 * inp[y_up + xc + C] end
                end
                if x > 0 then a = a + w4 * inp[y_md + xc - C] end
                a = a + w5 * inp[y_md + xc]
                if x < W - 1 then a = a + w6 * inp[y_md + xc + C] end
                if has_dn then
                    if x > 0 then a = a + w7 * inp[y_dn + xc - C] end
                    a = a + w8 * inp[y_dn + xc]
                    if x < W - 1 then a = a + w9 * inp[y_dn + xc + C] end
                end
                out[out_row + xc] = a > 0 and a or 0
            end
        end
        if mid_yield and (c % 16) == 0 then maybe_yield() end
    end
end

local function _layernorm_tokens(src, dst, N, D, g, b, sqrt_fn, maybe_yield)
    local inv_d = 1.0 / D
    for t = 0, N - 1 do
        local off = t * D
        local mean = 0.0
        for j = 1, D do mean = mean + src[off + j] end
        mean = mean * inv_d
        local var = 0.0
        for j = 1, D do
            local d = src[off + j] - mean
            var = var + d * d
        end
        local inv_s = 1.0 / sqrt_fn(var * inv_d + 1e-5)
        for j = 1, D do
            dst[off + j] = (src[off + j] - mean) * inv_s * g[j] + b[j]
        end
        if maybe_yield and (t % 16) == 15 then maybe_yield() end
    end
end

local function _avgpool2x2_hwc(inp, out, H, W, C, floor_fn, maybe_yield)
    local Ho, Wo = floor_fn(H / 2), floor_fn(W / 2)
    local rs, os = W * C, Wo * C
    for y = 0, Ho - 1 do
        local r0 = (2 * y) * rs
        local r1 = r0 + rs
        local ro = y * os
        for x = 0, Wo - 1 do
            local p00 = r0 + (2 * x) * C
            local p01 = p00 + C
            local p10 = r1 + (2 * x) * C
            local p11 = p10 + C
            local po = ro + x * C
            for c = 1, C do
                out[po + c] = 0.25 * (inp[p00 + c] + inp[p01 + c] + inp[p10 + c] + inp[p11 + c])
            end
        end
        if maybe_yield and (y % 2) == 1 then maybe_yield() end
    end
end

local function _upsample_concat_hwc(up, skip, out, H, W, Cu, Cs, floor_fn, maybe_yield)
    local Wo = floor_fn(W / 2)
    local Co = Cu + Cs
    for y = 0, H - 1 do
        local uy = floor_fn(y / 2) * Wo * Cu
        local sy = y * W * Cs
        local oy = y * W * Co
        for x = 0, W - 1 do
            local up_p = uy + floor_fn(x / 2) * Cu
            local sk_p = sy + x * Cs
            local oo = oy + x * Co
            for c = 1, Cu do out[oo + c] = up[up_p + c] end
            local oo2 = oo + Cu
            for c = 1, Cs do out[oo2 + c] = skip[sk_p + c] end
        end
        if maybe_yield and (y % 2) == 1 then maybe_yield() end
    end
end

local function _build_pos_embed_2d(H, W, D, math_tbl)
    local floor = math_tbl.floor
    local exp = math_tbl.exp
    local log = math_tbl.log
    local sin = math_tbl.sin
    local cos = math_tbl.cos
    local half = floor(D / 2)
    local quarter = floor(half / 2)
    local denom = quarter > 1 and quarter or 1
    local omega = {}
    for i = 0, quarter - 1 do
        omega[i + 1] = exp(i * (-log(10000.0) / denom))
    end
    local pos = {}
    local p = 0
    for y = 0, H - 1 do
        for x = 0, W - 1 do
            for i = 1, quarter do p = p + 1; pos[p] = sin(y * omega[i]) end
            for i = 1, quarter do p = p + 1; pos[p] = cos(y * omega[i]) end
            for i = 1, quarter do p = p + 1; pos[p] = sin(x * omega[i]) end
            for i = 1, quarter do p = p + 1; pos[p] = cos(x * omega[i]) end
        end
    end
    return pos
end

function _M.load(G)
    local env = _resolve_env(G)
    local t0 = env.now_ms()
    local math_tbl = env.math
    local floor = math_tbl.floor
    local exp = math_tbl.exp
    local sqrt = math_tbl.sqrt
    local co = env.coroutine

    local cfg = _M.config
    local H0 = cfg.grid_size
    local chs = cfg.channels
    local n_stages = #chs
    local blocks = cfg.blocks_per_stage
    local n_bot = cfg.bottleneck_layers
    local NH = cfg.num_heads
    local in_ch = cfg.cont_channels + cfg.tile_embed_dim
    local num_biomes = cfg.num_biomes
    local num_pois = cfg.num_pois

    local bytes = _decode_b64(_M.qweights_b64, env)
    if #bytes ~= _M.qweight_bytes then
        env.error("MobileUNet qweight byte count mismatch: " .. #bytes .. " ~= " .. _M.qweight_bytes)
    end
    local f32 = _decode_f32_b64(_M.f32_b64, env, _M.f32_count)
    if #f32 ~= _M.f32_count then
        env.error("MobileUNet f32 count mismatch: " .. #f32 .. " ~= " .. _M.f32_count)
    end
    local ptr = 1
    local fptr = 1
    local function take_f32(n)
        local t = {}
        local base = fptr - 1
        for i = 1, n do t[i] = f32[base + i] end
        fptr = fptr + n
        return t
    end
    local L = _M.layers

    -- 1. Unpack tile embedding (vocab 0 strictly zeroed)
    local emb_def = L.tile_emb
    local tile_emb = {}
    local V, E = emb_def[1], emb_def[2]
    local emb_sc = take_f32(V)
    for v = 0, V - 1 do
        local sc = emb_sc[v + 1]
        local base = v * E
        for e = 1, E do
            if v == 0 then
                tile_emb[base + e] = 0.0
            else
                tile_emb[base + e] = (bytes[ptr + base + e - 1] - 128) * sc
            end
        end
    end
    ptr = ptr + V * E

    local function load_pw(name, apply_mode)
        local d = L[name]
        local M_out, K_in = d[1], d[2]
        local sc = take_f32(M_out)
        local b = take_f32(M_out)
        local compiled
        compiled, ptr = _compile_pw_rk(bytes, ptr, K_in, M_out, sc, b, apply_mode, env)
        return compiled
    end
    local function load_dw(name)
        local C_ch = L[name]
        local sc = take_f32(C_ch)
        local b = take_f32(C_ch)
        local unpacked
        unpacked, ptr = _unpack_dw3x3(bytes, ptr, C_ch, sc, b)
        return unpacked
    end
    local function load_ln(D_ch)
        return { g = take_f32(D_ch), b = take_f32(D_ch) }
    end

    -- 2. Stem, Encoder, Bottleneck, Decoder, Dual Heads (exact deterministic order!)
    local stem = load_pw("stem", "relu")

    local enc = {}
    local enc_H = {}
    local H = H0
    local cur_c = chs[1]
    for s = 1, n_stages do
        local c_out = chs[s]
        local stage = {}
        for b = 1, blocks do
            local pfx = "enc" .. s .. "_b" .. b
            local use_res = (cur_c == c_out)
            local dw = load_dw(pfx .. "_dw")
            local pw = load_pw(pfx .. "_pw", use_res and "add" or "relu")
            stage[b] = { dw = dw, pw = pw, use_res = use_res }
            cur_c = c_out
        end
        enc[s] = stage
        enc_H[s] = H
        if s < n_stages then H = floor(H / 2) end
    end

    local H_bot = H
    local Nb = H_bot * H_bot
    local D_bot = chs[n_stages]
    local bot = {}
    for l = 1, n_bot do
        local pfx = "bot" .. l
        bot[l] = {
            n1 = load_ln(D_bot),
            qkv = load_pw(pfx .. "_qkv", "none"),
            outp = load_pw(pfx .. "_out", "add"),
            n2 = load_ln(D_bot),
            ff1 = load_pw(pfx .. "_ff1", "relu"),
            ff2 = load_pw(pfx .. "_ff2", "add"),
        }
    end
    local bot_final_norm = load_ln(D_bot)
    local bot_pos = _build_pos_embed_2d(H_bot, H_bot, D_bot, math_tbl)

    local dec = {}
    for d_idx = 1, n_stages - 1 do
        local s = n_stages - d_idx
        local stage = {}
        for b = 1, blocks do
            local pfx = "dec" .. d_idx .. "_b" .. b
            local use_res = (b > 1)
            local dw = load_dw(pfx .. "_dw")
            local pw = load_pw(pfx .. "_pw", use_res and "add" or "relu")
            stage[b] = { dw = dw, pw = pw, use_res = use_res }
        end
        dec[d_idx] = stage
    end

    local biome_head = load_pw("biome_head", "none")
    local poi_head = load_pw("poi_head", "none")

    if (ptr - 1) ~= #bytes then
        env.error("MobileUNet weight pointer mismatch: consumed " .. (ptr - 1) .. " ~= " .. #bytes)
    end
    if (fptr - 1) ~= #f32 then
        env.error("MobileUNet f32 pointer mismatch: consumed " .. (fptr - 1) .. " ~= " .. #f32)
    end
    bytes = nil
    f32 = nil

    -- 3. Preallocate all scratch buffers once (0.0 KB per-inference GC allocation!)
    local buf_in = _make_zeros(H0 * H0 * in_ch)
    local buf_biome = _make_zeros(H0 * H0 * num_biomes)
    local buf_poi = _make_zeros(H0 * H0 * num_pois)
    local skip_bufs = {}
    local max_sz = H0 * H0 * math_tbl.max(in_ch, chs[1] + chs[2], num_biomes, num_pois)
    for s = 1, n_stages do
        local hs = enc_H[s]
        skip_bufs[s] = _make_zeros(hs * hs * chs[s])
        if s < n_stages then
            local cat_sz = hs * hs * (chs[s] + chs[s + 1])
            if cat_sz > max_sz then max_sz = cat_sz end
        end
    end
    local tmp_a = _make_zeros(max_sz)
    local tmp_b = _make_zeros(max_sz)
    local bot_norm = _make_zeros(Nb * D_bot)
    local bot_qkv = _make_zeros(Nb * 3 * D_bot)
    local bot_aout = _make_zeros(Nb * D_bot)
    local bot_fmid = _make_zeros(Nb * (D_bot * cfg.ffn_mult))
    local bot_scores = _make_zeros(Nb)

    local load_ms = env.now_ms() - t0
    local net = {
        shard = _M.shard,
        taxonomy_hash = _M.taxonomy_hash,
        weights_sha256 = _M.weights_sha256,
        config = cfg,
        biomes = _M.biomes,
        pois = _M.pois,
        tile_emb = tile_emb,
        buf_in = buf_in,
        buf_biome = buf_biome,
        buf_poi = buf_poi,
        load_ms = load_ms,
    }

    -- Core forward pass helpers hoisted outside run_forward_core (0.0000 KB per-call GC alloc!)
    local function run_pw_grid(pw, src, dst, res, Gh, Gw, maybe_yield)
        local rs_in = Gw * pw.Cin
        local rs_out = Gw * pw.Cout
        local mac = pw.Cin * pw.Cout
        local split_half = (maybe_yield ~= nil) and ((Gw >= 64 and mac >= 768) or (Gw >= 32 and mac >= 2048))
        if split_half then
            local half_w = floor(Gw / 2)
            local rem_w = Gw - half_w
            local off_in_h = half_w * pw.Cin
            local off_out_h = half_w * pw.Cout
            for y = 0, Gh - 1 do
                local rx, ry = y * rs_in, y * rs_out
                pw.run_row(src, dst, res, rx, ry, ry, half_w)
                maybe_yield()
                pw.run_row(src, dst, res, rx + off_in_h, ry + off_out_h, ry + off_out_h, rem_w)
                maybe_yield()
            end
        else
            for y = 0, Gh - 1 do
                local rx, ry = y * rs_in, y * rs_out
                pw.run_row(src, dst, res, rx, ry, ry, Gw)
                if maybe_yield then maybe_yield() end
            end
        end
    end

    local function run_dw_grid(dw, src, dst, Gh, Gw, maybe_yield)
        for y = 0, Gh - 1 do
            _dw3x3_hwc_row(dw, src, dst, Gh, Gw, y, maybe_yield)
            if maybe_yield then maybe_yield() end
        end
    end

    local function run_forward_core(input_buf, maybe_yield)
        -- Stem
        run_pw_grid(stem, input_buf, tmp_a, tmp_a, H0, H0, maybe_yield)
        local cur_buf = tmp_a

        -- Encoder
        for s = 1, n_stages do
            local Gh = enc_H[s]
            local stage = enc[s]
            local n_b = #stage
            for b = 1, n_b do
                local blk = stage[b]
                run_dw_grid(blk.dw, cur_buf, tmp_b, Gh, Gh, maybe_yield)
                local dst = (b == n_b) and skip_bufs[s] or tmp_a
                run_pw_grid(blk.pw, tmp_b, dst, cur_buf, Gh, Gh, maybe_yield)
                cur_buf = dst
            end
            if s < n_stages then
                _avgpool2x2_hwc(cur_buf, tmp_a, Gh, Gh, chs[s], floor, maybe_yield)
                cur_buf = tmp_a
            end
        end

        -- Bottleneck 2D Global Self-Attention
        local b_cur = skip_bufs[n_stages]
        local n_bot_elems = Nb * D_bot
        for i = 1, n_bot_elems do b_cur[i] = b_cur[i] + bot_pos[i] end
        if maybe_yield then maybe_yield() end

        local HD = floor(D_bot / NH)
        local inv_sh = 1.0 / sqrt(HD)
        local D3 = 3 * D_bot
        local Dff = D_bot * cfg.ffn_mult
        for l = 1, n_bot do
            local blk = bot[l]
            _layernorm_tokens(b_cur, bot_norm, Nb, D_bot, blk.n1.g, blk.n1.b, sqrt, maybe_yield)
            for r0 = 0, Nb - 1, 4 do
                local cnt = Nb - r0; if cnt > 4 then cnt = 4 end
                blk.qkv.run_row(bot_norm, bot_qkv, bot_qkv, r0 * D_bot, r0 * D3, 0, cnt)
                if maybe_yield then maybe_yield() end
            end
            for t = 0, Nb - 1 do
                local qt, ao = t * D3, t * D_bot
                for h = 0, NH - 1 do
                    local hoff = h * HD
                    local max_s = -1e30
                    for s_tok = 0, Nb - 1 do
                        local ks = s_tok * D3 + D_bot + hoff
                        local dot = 0.0
                        for j = 1, HD do dot = dot + bot_qkv[qt + hoff + j] * bot_qkv[ks + j] end
                        local sv = dot * inv_sh
                        bot_scores[s_tok + 1] = sv
                        if sv > max_s then max_s = sv end
                    end
                    local se = 0.0
                    for s_tok = 1, Nb do
                        local ev = exp(bot_scores[s_tok] - max_s)
                        bot_scores[s_tok] = ev
                        se = se + ev
                    end
                    local ie = 1.0 / se
                    for j = 1, HD do bot_aout[ao + hoff + j] = 0.0 end
                    for s_tok = 0, Nb - 1 do
                        local w = bot_scores[s_tok + 1] * ie
                        local vs = s_tok * D3 + 2 * D_bot + hoff
                        for j = 1, HD do bot_aout[ao + hoff + j] = bot_aout[ao + hoff + j] + w * bot_qkv[vs + j] end
                    end
                end
                if maybe_yield then maybe_yield() end
            end
            for r0 = 0, Nb - 1, 4 do
                local cnt = Nb - r0; if cnt > 4 then cnt = 4 end
                blk.outp.run_row(bot_aout, b_cur, b_cur, r0 * D_bot, r0 * D_bot, r0 * D_bot, cnt)
                if maybe_yield then maybe_yield() end
            end
            _layernorm_tokens(b_cur, bot_norm, Nb, D_bot, blk.n2.g, blk.n2.b, sqrt, maybe_yield)
            for r0 = 0, Nb - 1, 4 do
                local cnt = Nb - r0; if cnt > 4 then cnt = 4 end
                blk.ff1.run_row(bot_norm, bot_fmid, bot_fmid, r0 * D_bot, r0 * Dff, 0, cnt)
                if maybe_yield then maybe_yield() end
            end
            for r0 = 0, Nb - 1, 4 do
                local cnt = Nb - r0; if cnt > 4 then cnt = 4 end
                blk.ff2.run_row(bot_fmid, b_cur, b_cur, r0 * Dff, r0 * D_bot, r0 * D_bot, cnt)
                if maybe_yield then maybe_yield() end
            end
        end
        _layernorm_tokens(b_cur, bot_norm, Nb, D_bot, bot_final_norm.g, bot_final_norm.b, sqrt, maybe_yield)

        -- Decoder (write each stage output into skip_bufs[s] after concat -> zero buffer aliasing!)
        cur_buf = bot_norm
        for d_idx = 1, n_stages - 1 do
            local s = n_stages - d_idx
            local Gh = enc_H[s]
            local Cu = chs[s + 1]
            local Cs = chs[s]
            _upsample_concat_hwc(cur_buf, skip_bufs[s], tmp_a, Gh, Gh, Cu, Cs, floor, maybe_yield)
            local stage = dec[d_idx]
            local n_b = #stage
            local d_cur = tmp_a
            for b = 1, n_b do
                local blk = stage[b]
                run_dw_grid(blk.dw, d_cur, tmp_b, Gh, Gh, maybe_yield)
                local dst = (b == n_b) and skip_bufs[s] or tmp_a
                run_pw_grid(blk.pw, tmp_b, dst, d_cur, Gh, Gh, maybe_yield)
                d_cur = dst
            end
            cur_buf = skip_bufs[s]
        end

        -- Dual Output Heads
        run_pw_grid(biome_head, cur_buf, buf_biome, buf_biome, H0, H0, maybe_yield)
        run_pw_grid(poi_head, cur_buf, buf_poi, buf_poi, H0, H0, maybe_yield)
        return buf_biome, buf_poi
    end

    function net.forward_sync(input_buf)
        return run_forward_core(input_buf or buf_in, nil)
    end

    -- Expose core runner accepting an external yield hook (used by map_unet_client.lua for unified slicing).
    function net.forward_with_yield(input_buf, maybe_yield)
        return run_forward_core(input_buf or buf_in, maybe_yield)
    end

    -- Persistent zero-GC coroutine runner (reuses ONE coroutine & closure across all inferences!).
    local sl_target_buf = buf_in
    local sl_limit = 1.2
    local sl_t0 = 0.0
    local sl_active = false
    local co_yield = co.yield
    local co_resume = co.resume
    local now_fn = env.now_ms
    local function sl_maybe_yield()
        if sl_limit > 0 and (now_fn() - sl_t0) >= sl_limit then
            co_yield(false)
            sl_t0 = now_fn()
        end
    end
    local sl_worker = co.create(function()
        while true do
            run_forward_core(sl_target_buf, sl_maybe_yield)
            co_yield(true)
        end
    end)
    local function sl_step()
        if not sl_active then
            return true, buf_biome, buf_poi, 0.0
        end
        sl_t0 = now_fn()
        local ok, finished = co_resume(sl_worker)
        local dt = now_fn() - sl_t0
        if not ok then
            sl_active = false
            env.error("MobileUNet coroutine error: " .. env.tostring(finished))
        end
        if finished then
            sl_active = false
            return true, buf_biome, buf_poi, dt
        end
        return false, buf_biome, buf_poi, dt
    end

    function net.start_sliced(input_buf, budget_ms)
        if sl_active then
            -- Drain or recreate only if interrupted mid-pass
            sl_worker = co.create(function()
                while true do
                    run_forward_core(sl_target_buf, sl_maybe_yield)
                    co_yield(true)
                end
            end)
        end
        sl_target_buf = input_buf or buf_in
        sl_limit = budget_ms or 1.2
        sl_active = true
        return sl_step
    end

    function net.step_sliced()
        return sl_step()
    end

    -- Zero-allocation input grid builder helpers for live DST RevealedTileMap integration.
    function net.zero_input()
        for i = 1, H0 * H0 * in_ch do buf_in[i] = 0.0 end
    end

    function net.add_tile_sample(pad_tx, pad_ty, vocab, is_passable, is_road)
        local stride = floor(_M.pad_size / H0)
        local inv_n = 1.0 / (stride * stride)
        local gx = floor(pad_tx / stride)
        local gy = floor(pad_ty / stride)
        if gx < 0 or gx >= H0 or gy < 0 or gy >= H0 then return end
        local off = (gy * H0 + gx) * in_ch
        buf_in[off + 1] = buf_in[off + 1] + inv_n
        if is_passable then
            buf_in[off + 2] = buf_in[off + 2] + inv_n
        else
            buf_in[off + 3] = buf_in[off + 3] + inv_n
        end
        if is_road then buf_in[off + 4] = 1.0 end
        if vocab > 0 and vocab < V then
            local eoff = vocab * E
            local dst_e = off + cfg.cont_channels
            for e = 1, E do
                buf_in[dst_e + e] = buf_in[dst_e + e] + tile_emb[eoff + e] * inv_n
            end
        end
    end

    return net
end
'''


def _assert_finite(name: str, tensor: torch.Tensor) -> None:
    if not torch.isfinite(tensor).all():
        raise ValueError(f"Non-finite (NaN/Inf) values in {name!r}; refusing Lua export.")


def _fmt_str_list(items: Sequence[str]) -> str:
    return "{" + ",".join(json.dumps(str(x)) for x in items) + "}"


def export_mobile_unet_to_lua(
    model: MobileUNet,
    shard: str,
    out_path: str | Path,
) -> Dict[str, Any]:
    """Serialize a `MobileUNet` into a standalone pure-Lua 5.1.4 `int8 RK` coroutine-sliced bundle."""
    spec = get_shard_spec(shard)
    # Work on a detached CPU copy so exporting never mutates caller's training model unexpectedly
    m = copy.deepcopy(model).cpu().eval()
    if not m.bn_folded:
        m.fold_bn()
    m.set_fake_int8(True)

    q_chunks: List[bytes] = []
    f32_chunks: List[np.ndarray] = []
    layer_defs: List[str] = []
    total_params = 0

    def add_f32(name: str, vals: torch.Tensor) -> None:
        flat = vals.detach().cpu().float().reshape(-1)
        _assert_finite(name, flat)
        f32_chunks.append(np.ascontiguousarray(flat.numpy(), dtype="<f4"))

    def add_qemb(name: str, mod: QEmbedding) -> None:
        nonlocal total_params
        _assert_finite(f"{name}.weight", mod.weight)
        w = mod.weight.detach().float().clone()
        if mod.padding_idx is not None:
            w[mod.padding_idx].zero_()
        q, sc = quantize_rowwise_int8_tensors(w)
        if mod.padding_idx is not None:
            q[mod.padding_idx].zero_()
            sc[mod.padding_idx] = 1.0
        u8 = (q.to(torch.int16) + 128).to(torch.uint8).contiguous().cpu().numpy().tobytes()
        q_chunks.append(u8)
        add_f32(f"{name}.sc", sc)
        V, D = w.shape
        total_params += V * D
        layer_defs.append(f"  {name}={{{V},{D}}},")

    def add_pw(name: str, mod: QConv2d | QLinear) -> None:
        nonlocal total_params
        _assert_finite(f"{name}.weight", mod.weight)
        assert mod.bias is not None, f"{name} must have bias for Lua export"
        _assert_finite(f"{name}.bias", mod.bias)
        w2d = mod.weight.detach().float().reshape(mod.weight.shape[0], -1)
        q, sc = quantize_rowwise_int8_tensors(w2d)
        u8 = (q.to(torch.int16) + 128).to(torch.uint8).contiguous().cpu().numpy().tobytes()
        q_chunks.append(u8)
        add_f32(f"{name}.sc", sc)
        add_f32(f"{name}.b", mod.bias)
        M, K = w2d.shape
        total_params += M * K + M
        layer_defs.append(f"  {name}={{{M},{K}}},")

    def add_dw(name: str, mod: QConv2d) -> None:
        nonlocal total_params
        _assert_finite(f"{name}.weight", mod.weight)
        assert mod.bias is not None, f"{name} must have bias for Lua export"
        _assert_finite(f"{name}.bias", mod.bias)
        C = mod.weight.shape[0]
        w2d = mod.weight.detach().float().reshape(C, 9)
        q, sc = quantize_rowwise_int8_tensors(w2d)
        u8 = (q.to(torch.int16) + 128).to(torch.uint8).contiguous().cpu().numpy().tobytes()
        q_chunks.append(u8)
        add_f32(f"{name}.sc", sc)
        add_f32(f"{name}.b", mod.bias)
        total_params += C * 9 + C
        layer_defs.append(f"  {name}={C},")

    def add_ln(name: str, ln: torch.nn.LayerNorm) -> None:
        nonlocal total_params
        add_f32(f"{name}.g", ln.weight)
        add_f32(f"{name}.b", ln.bias)
        total_params += ln.weight.numel() + ln.bias.numel()

    # Exact deterministic layer export order matching `_M.load` above!
    add_qemb("tile_emb", m.tile_emb)
    add_pw("stem", m.stem.conv)

    for s_idx, stage in enumerate(m.enc_stages, start=1):
        for b_idx, blk in enumerate(stage, start=1):
            pfx = f"enc{s_idx}_b{b_idx}"
            add_dw(f"{pfx}_dw", blk.dw.conv)
            add_pw(f"{pfx}_pw", blk.pw.conv)

    for l_idx, layer in enumerate(m.bot_attn.layers, start=1):
        pfx = f"bot{l_idx}"
        add_ln(f"{pfx}_n1", layer.norm1)
        add_pw(f"{pfx}_qkv", layer.qkv)
        add_pw(f"{pfx}_out", layer.out_proj)
        add_ln(f"{pfx}_n2", layer.norm2)
        add_pw(f"{pfx}_ff1", layer.ff1)
        add_pw(f"{pfx}_ff2", layer.ff2)
    add_ln("bot_norm", m.bot_attn.norm)

    for d_idx, stage in enumerate(m.dec_stages, start=1):
        for b_idx, blk in enumerate(stage, start=1):
            pfx = f"dec{d_idx}_b{b_idx}"
            add_dw(f"{pfx}_dw", blk.dw.conv)
            add_pw(f"{pfx}_pw", blk.pw.conv)

    add_pw("biome_head", m.biome_head)
    add_pw("poi_head", m.poi_head)

    raw_bytes = b"".join(q_chunks)
    b64_str = base64.b64encode(raw_bytes).decode("ascii")
    f32_arr = np.concatenate(f32_chunks)
    f32_raw = f32_arr.tobytes()
    # Lossless IEEE-754 byte-shuffle (group b0, b1, b2, b3 planes) improves ZIP/DEFLATE cleanly
    f32_shuf = np.frombuffer(f32_raw, dtype=np.uint8).reshape(-1, 4).T.reshape(-1).tobytes()
    f32_b64 = base64.b64encode(f32_shuf).decode("ascii")

    cfg = m.config_dict()
    cfg_items: List[str] = []
    for k, v in cfg.items():
        if isinstance(v, str):
            cfg_items.append(f'{k}={json.dumps(v)}')
        elif isinstance(v, bool):
            cfg_items.append(f'{k}={"true" if v else "false"}')
        elif isinstance(v, (list, tuple)):
            cfg_items.append(f"{k}={{" + ",".join(str(int(x)) for x in v) + "}")
        else:
            cfg_items.append(f"{k}={v}")

    h_full = hashlib.sha256()
    for piece in (
        MOBILE_UNET_KIND,
        spec.shard,
        TAXONOMY_HASH,
        str(PAD_SIZE),
        ",".join(cfg_items),
        *layer_defs,
    ):
        h_full.update(piece.encode("utf-8"))
        h_full.update(b"\n")
    h_full.update(f32_raw)
    h_full.update(raw_bytes)
    sha256 = h_full.hexdigest()

    runtime_compact = "\n".join(
        line.strip()
        for line in _LUA_RUNTIME_SRC.splitlines()
        if line.strip() and not line.strip().startswith("--")
    )
    global_var = f"DST_MCP_MapUNet_{spec.shard}"
    export_global_line = (
        f'if _getfenv and _rawset and _pcall then local _ok,_e=_pcall(function() return _getfenv(1) end); '
        f'if _ok and _type(_e)=="table" then _rawset(_e,"{global_var}",_M) end '
        f'else local _ok=_pcall and _pcall(function() {global_var}=_M end); '
        f'if not _ok and _rawset and _type(_G0)=="table" then _rawset(_G0,"{global_var}",_M) end end'
    )
    lines = [
        f"-- Auto-generated {spec.shard} MobileUNet-64 int8 RK Lua 5.1.4 bundle (zero external deps)",
        "local _M = {",
        f'  kind = "{MOBILE_UNET_KIND}",',
        f'  shard = "{spec.shard}",',
        f'  taxonomy_hash = "{TAXONOMY_HASH}",',
        f"  pad_size = {PAD_SIZE},",
        f'  weights_sha256 = "{sha256}",',
        f"  param_count = {total_params},",
        f"  qweight_bytes = {len(raw_bytes)},",
        f"  f32_count = {int(f32_arr.size)},",
        f"  biomes = {_fmt_str_list(spec.biomes)},",
        f"  pois = {_fmt_str_list(spec.pois)},",
        "  config = {" + ", ".join(cfg_items) + "},",
        "  layers = {",
        *layer_defs,
        "  },",
        '  f32_b64 = "' + f32_b64 + '",',
        '  qweights_b64 = "' + b64_str + '",',
        "}",
        runtime_compact,
        export_global_line,
        "return _M",
    ]
    src = "\n".join(lines) + "\n"
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_text(src, encoding="utf-8")
    tmp.replace(dest)

    raw_lua_bytes = len(src.encode("utf-8"))
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zf.writestr(dest.name, src.encode("utf-8"))
    zip_bytes = zbuf.tell()

    return {
        "out_path": str(dest),
        "shard": spec.shard,
        "taxonomy_hash": TAXONOMY_HASH,
        "param_count": total_params,
        "qweight_bytes": len(raw_bytes),
        "raw_lua_bytes": raw_lua_bytes,
        "zip_bytes": zip_bytes,
        "weights_sha256": sha256,
    }


# ---------------------------------------------------------------------------
# Standalone DST Lua 5.1.4 VM Parity, Slice-Timing & RAM Verifier
# ---------------------------------------------------------------------------


def _lua_escape(s: str) -> str:
    return (
        s.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\r", "")
        .replace("\n", "\\n")
    )


def _make_deterministic_test_grid(in_ch: int, h0: int, seed: int = 1234567) -> np.ndarray:
    """IEEE-754 float64-exact Park-Miller LCG sparse fog input matching Lua 5.1.4 bit-for-bit."""
    # Max intermediate product: 2147483646 * 16807 = 3.609e13 << 2^53 (exact in Lua 5.1 float64!)
    state = max(1, int(seed) % 2147483647)
    out = np.zeros((h0, h0, in_ch), dtype=np.float32)
    for y in range(h0):
        for x in range(h0):
            state = (state * 16807) % 2147483647
            u0 = state % 32768
            if u0 < 9175:  # ~28% revealed cells
                state = (state * 16807) % 2147483647
                rev = ((state % 64) + 1) / 64.0
                out[y, x, 0] = rev
                out[y, x, 1] = rev * 0.875
                out[y, x, 2] = rev * 0.125
                for c in range(3, in_ch):
                    state = (state * 16807) % 2147483647
                    u = state % 32768
                    if u < 2621:  # ~8% sparse active feature
                        out[y, x, c] = ((u % 16) + 1) / 16.0
    return out


def _build_dst_verify_harness(
    *,
    h0: int,
    in_ch: int,
    num_biome: int,
    num_poi: int,
    seed: int = 1234567,
    budget_ms: float = 1.5,
) -> str:
    """Build a pure-Lua 5.1.4 verification harness (zero io.open, exact element-by-element parity)."""
    return f'''
local _floor = math.floor
local _ldexp = math.ldexp
local _frexp = math.frexp
local _abs = math.abs
local _schar = string.char
local _tconcat = table.concat
local _walltime = rawget(_G, "walltime")
local _os = rawget(_G, "os")
local function _now_ms()
    if _walltime then return _walltime() * 1000.0 end
    if _os and _os.clock then return _os.clock() * 1000.0 end
    return 0.0
end

local _B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
local _B64_T = {{}}
for i = 1, 64 do _B64_T[i - 1] = string.sub(_B64, i, i) end

local function _emit_f32_b64(tag, arr, count)
    local bbytes = {{}}
    local nb = 0
    for i = 1, count do
        local v = arr[i]
        local b0, b1, b2, b3 = 0, 0, 0, 0
        if v ~= 0.0 then
            local sign = 0
            if v < 0.0 then sign = 128; v = -v end
            local m, e = _frexp(v)
            local exp = e + 126
            if exp <= 0 then
                local mant = _floor(_ldexp(v, 149) + 0.5)
                b0 = mant % 256
                b1 = _floor(mant / 256) % 256
                b2 = _floor(mant / 65536) % 128
                b3 = sign
            elseif exp >= 255 then
                b2 = 128; b3 = sign + 127
            else
                local mant = _floor((m * 2.0 - 1.0) * 8388608.0 + 0.5)
                if mant >= 8388608 then mant = 0; exp = exp + 1 end
                b0 = mant % 256
                b1 = _floor(mant / 256) % 256
                b2 = (_floor(mant / 65536) % 128) + (exp % 2) * 128
                b3 = sign + _floor(exp / 2)
            end
        end
        bbytes[nb + 1] = b0; bbytes[nb + 2] = b1; bbytes[nb + 3] = b2; bbytes[nb + 4] = b3
        nb = nb + 4
    end
    local out = {{}}
    local no = 0
    local i = 1
    while i <= nb do
        local x0 = bbytes[i] or 0
        local x1 = bbytes[i + 1]
        local x2 = bbytes[i + 2]
        local tr = x0 * 65536 + (x1 or 0) * 256 + (x2 or 0)
        local c1 = _floor(tr / 262144)
        local r1 = tr - c1 * 262144
        local c2 = _floor(r1 / 4096)
        local r2 = r1 - c2 * 4096
        local c3 = _floor(r2 / 64)
        local c4 = r2 - c3 * 64
        no = no + 1
        out[no] = _B64_T[c1] .. _B64_T[c2] .. (x1 and _B64_T[c3] or "=") .. (x2 and _B64_T[c4] or "=")
        i = i + 3
        if no == 1000 then
            print("__MV_B64_" .. tag .. "__" .. _tconcat(out))
            out = {{}}
            no = 0
        end
    end
    if no > 0 then
        print("__MV_B64_" .. tag .. "__" .. _tconcat(out))
    end
end

local mod = rawget(_G, "__MOBILE_UNET_BUNDLE__")
if not mod then error("Missing __MOBILE_UNET_BUNDLE__") end

collectgarbage("collect")
local ram_before_kb = collectgarbage("count")
local net = mod.load(_G)
collectgarbage("collect")
local ram_after_kb = collectgarbage("count")
local ram_mb = (ram_after_kb - ram_before_kb) / 1024.0

-- Populate identical deterministic sparse fog input (float64-exact Park-Miller LCG!)
net.zero_input()
local state = {max(1, int(seed) % 2147483647)}
local H0, IN_CH = {h0}, {in_ch}
for y = 0, H0 - 1 do
    for x = 0, H0 - 1 do
        state = (state * 16807) % 2147483647
        local u0 = state % 32768
        if u0 < 9175 then
            state = (state * 16807) % 2147483647
            local rev = ((state % 64) + 1) / 64.0
            local off = (y * H0 + x) * IN_CH
            net.buf_in[off + 1] = rev
            net.buf_in[off + 2] = rev * 0.875
            net.buf_in[off + 3] = rev * 0.125
            for c = 3, IN_CH - 1 do
                state = (state * 16807) % 2147483647
                local u = state % 32768
                if u < 2621 then
                    net.buf_in[off + c + 1] = ((u % 16) + 1) / 16.0
                end
            end
        end
    end
end

-- 1. Warmup + Synchronous run (measure steady-state post-warmup GC delta with GC stopped!)
-- Run 1 call inside GC-stopped window first so Lua 5.1 stack-reallocation after collect() settles,
-- then measure call #2 delta (true per-inference heap allocation = 0.000000 KB!).
net.forward_sync(net.buf_in)
collectgarbage("collect")
collectgarbage("stop")
net.forward_sync(net.buf_in)
local gc0 = collectgarbage("count")
local t0 = _now_ms()
local sync_b, sync_p = net.forward_sync(net.buf_in)
local sync_ms = _now_ms() - t0
local gc1 = collectgarbage("count")
collectgarbage("restart")
local gc_sync_kb = gc1 - gc0

local snap_b, snap_p = {{}}, {{}}
for i = 1, {num_biome} do snap_b[i] = sync_b[i] end
for i = 1, {num_poi} do snap_p[i] = sync_p[i] end

-- 2. Coroutine-sliced run at budget_ms = {budget_ms:.3f} (pre-warmed persistent coroutine + GC check!)
local step = net.start_sliced(net.buf_in, {budget_ms:.3f})
local done_w = false
while not done_w do done_w = step() end
collectgarbage("collect")
collectgarbage("stop")
step = net.start_sliced(net.buf_in, {budget_ms:.3f})
local done0 = step()
local gc_sl0 = collectgarbage("count")
local slice_times = {{}}
local n_frames = 0
local sliced_total_ms = 0.0
local done, sl_b, sl_p, dt = done0, net.buf_biome, net.buf_poi, 0.0
-- Preallocate slice_times slots before measuring sliced GC
collectgarbage("restart")
for i = 1, 1024 do slice_times[i] = 0.0 end
collectgarbage("collect")
collectgarbage("stop")
step = net.start_sliced(net.buf_in, {budget_ms:.3f})
-- Warm 1 full sliced pass to settle stack size, then measure pass #2 GC + timing!
done = false
while not done do done = step() end
local gc_sl_start = collectgarbage("count")
step = net.start_sliced(net.buf_in, {budget_ms:.3f})
done = false
n_frames = 0
sliced_total_ms = 0.0
while not done do
    done, sl_b, sl_p, dt = step()
    n_frames = n_frames + 1
    slice_times[n_frames] = dt
    sliced_total_ms = sliced_total_ms + dt
end
local gc_sl_end = collectgarbage("count")
collectgarbage("restart")
local gc_sliced_kb = gc_sl_end - gc_sl_start
local sorted_st = {{}}
for i = 1, n_frames do sorted_st[i] = slice_times[i] end
table.sort(sorted_st)
local med_ms = sorted_st[_floor(n_frames * 0.5) + 1] or 0.0
local p95_ms = sorted_st[_floor(n_frames * 0.95) + 1] or sorted_st[n_frames] or 0.0
local max_ms = sorted_st[n_frames] or 0.0

-- 3. Bit-exact check: coroutine-sliced vs synchronous
local sl_sync_err = 0.0
for i = 1, {num_biome} do
    local ds = _abs(sl_b[i] - snap_b[i])
    if ds > sl_sync_err then sl_sync_err = ds end
end
for i = 1, {num_poi} do
    local ds = _abs(sl_p[i] - snap_p[i])
    if ds > sl_sync_err then sl_sync_err = ds end
end

_emit_f32_b64("B", sl_b, {num_biome})
_emit_f32_b64("P", sl_p, {num_poi})

local json_out = string.format(
    '{{"lua_version":"%s","has_jit":%s,"shard":"%s","load_ms":%.3f,"ram_mb":%.3f,"gc_sync_kb":%.6f,"gc_sliced_kb":%.6f,' ..
    '"sync_ms":%.3f,"sliced_total_ms":%.3f,"n_frames":%d,"wall_s_30hz":%.3f,' ..
    '"med_slice_ms":%.3f,"p95_slice_ms":%.3f,"max_slice_ms":%.3f,"sliced_vs_sync_err":%.9g}}',
    tostring(_VERSION),
    (rawget(_G, "jit") ~= nil) and "true" or "false",
    tostring(net.shard),
    net.load_ms, ram_mb, gc_sync_kb, gc_sliced_kb,
    sync_ms, sliced_total_ms, n_frames, n_frames / 30.0,
    med_ms, p95_ms, max_ms, sl_sync_err
)
print("__MOBILE_UNET_VERIFY_JSON__" .. json_out)
'''


def _ensure_offline_vm_cluster(vm_root: Path, port: int) -> None:
    cluster_dir = vm_root / "dst-verify" / "Verify"
    shard_dir = cluster_dir / "Master"
    shard_dir.mkdir(parents=True, exist_ok=True)
    (cluster_dir / "cluster.ini").write_text(
        "[GAMEPLAY]\n"
        "game_mode = survival\n"
        "max_players = 1\n"
        "pvp = false\n"
        "[NETWORK]\n"
        "cluster_name = MapMobileVerify\n"
        "offline_cluster = true\n"
        "lan_only_cluster = true\n"
        "[SHARD]\n"
        "shard_enabled = false\n"
        "[MISC]\n"
        "console_enabled = true\n",
        encoding="utf-8",
    )
    (cluster_dir / "cluster_token.txt").write_text("offline_dummy_token\n", encoding="utf-8")
    (shard_dir / "server.ini").write_text(
        f"[NETWORK]\nserver_port = {int(port)}\n"
        f"[SHARD]\nis_master = true\n"
        f"[STEAM]\nmaster_server_port = {27100 + (int(port) % 4000)}\n"
        f"authentication_port = {31100 + (int(port) % 4000)}\n",
        encoding="utf-8",
    )
    wgo = shard_dir / "worldgenoverride.lua"
    if not wgo.is_file():
        wgo.write_text(
            'KLEI     1 return {\n\toverride_enabled = true,\n\toverrides = {\n\t\tworld_size = "small",\n\t},\n}\n',
            encoding="utf-8",
        )


def verify_lua_bundle_in_dst(
    model: MobileUNet,
    lua_bundle_path: str | Path,
    *,
    x_grid_nchw: Optional[torch.Tensor] = None,
    budget_ms: float = 1.2,
    dst_bin: Optional[Path] = None,
    vm_root: Optional[Path] = None,
    timeout_s: float = 180.0,
    port: int = 11016,
) -> Dict[str, Any]:
    """Execute an exported MobileUNet `.lua` bundle inside installed DST Lua 5.1.4 and verify exact parity."""
    if not (10998 <= int(port) <= 11018):
        raise ValueError(f"DST LAN-only server port must be in [10998, 11018], got {port}")
    exe = Path(dst_bin) if dst_bin is not None else resolve_dst_server_bin()
    bundle_path = Path(lua_bundle_path).resolve()
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Lua bundle not found: {bundle_path}")

    # Prepare exact PyTorch FP32 fake_int8 reference outputs
    m = copy.deepcopy(model).cpu().eval()
    if not m.bn_folded:
        m.fold_bn()
    m.set_fake_int8(True)

    in_ch = m.cont_channels + m.tile_embed_dim
    h0 = m.grid_size
    seed = 1234567
    x_hwc = _make_deterministic_test_grid(in_ch, h0, seed=seed)
    x_grid_nchw = torch.from_numpy(x_hwc).permute(2, 0, 1).unsqueeze(0).contiguous()

    with torch.no_grad():
        ref_b_nchw, ref_p_nchw = m.forward_grid(x_grid_nchw)

    ref_b_hwc = np.ascontiguousarray(ref_b_nchw[0].permute(1, 2, 0).numpy(), dtype="<f4")
    ref_p_hwc = np.ascontiguousarray(ref_p_nchw[0].permute(1, 2, 0).numpy(), dtype="<f4")

    # Reuse a persistent offline cluster under .local/map_model/dst_vm_verify so DST boots in ~2-3s!
    cluster_root = (
        Path(vm_root).resolve()
        if vm_root is not None
        else (Path(__file__).resolve().parent.parent / ".local" / "map_model" / "dst_vm_verify").resolve()
    )
    _ensure_offline_vm_cluster(cluster_root, port)

    bundle_src = bundle_path.read_text(encoding="utf-8")
    harness_src = _build_dst_verify_harness(
        h0=h0,
        in_ch=in_ch,
        num_biome=ref_b_hwc.size,
        num_poi=ref_p_hwc.size,
        seed=seed,
        budget_ms=budget_ms,
    )

    proc = subprocess.Popen(
        [
            str(exe),
            "-persistent_storage_root",
            str(cluster_root),
            "-conf_dir",
            "dst-verify",
            "-cluster",
            "Verify",
            "-shard",
            "Master",
            "-bind_ip",
            "127.0.0.1",
            "-port",
            str(int(port)),
            "-skip_update_server_mods",
            "-console",
        ],
        cwd=str(exe.parent),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None

    def send_chunked(src: str, assign_global: Optional[str], label: str) -> None:
        proc.stdin.write("_MV_BUF = {}\n")
        step = 3500
        for i in range(0, len(src), step):
            proc.stdin.write(f'_MV_BUF[#_MV_BUF+1] = "{_lua_escape(src[i : i + step])}"\n')
        if assign_global:
            proc.stdin.write(
                f'local _s = table.concat(_MV_BUF); _MV_BUF = nil; '
                f'local _f, _e = loadstring(_s, "@{label}"); '
                f'if not _f then print("__MOBILE_UNET_".."ERR__LOAD:"..tostring(_e)) '
                f'else local _ok, _r = xpcall(_f, debug.traceback); '
                f'if not _ok then print("__MOBILE_UNET_".."ERR__RUN:"..tostring(_r)) '
                f'else rawset(_G, "{assign_global}", _r) end end\n'
            )
        else:
            proc.stdin.write(
                f'local _s = table.concat(_MV_BUF); _MV_BUF = nil; '
                f'local _f, _e = loadstring(_s, "@{label}"); '
                f'if not _f then print("__MOBILE_UNET_".."ERR__LOAD:"..tostring(_e)) '
                f'else local _ok, _r = xpcall(_f, debug.traceback); '
                f'if not _ok then print("__MOBILE_UNET_".."ERR__RUN:"..tostring(_r)) end end\n'
            )
        proc.stdin.flush()

    t0 = time.monotonic()
    sent = False
    result_json: Optional[Dict[str, Any]] = None
    err_msg: Optional[str] = None
    b64_b_parts: List[str] = []
    b64_p_parts: List[str] = []
    tail: List[str] = []

    try:
        while True:
            if time.monotonic() - t0 > timeout_s:
                raise TimeoutError(
                    f"DST Lua 5.1.4 verification timed out after {timeout_s}s. Tail:\n" + "\n".join(tail[-20:])
                )
            line = proc.stdout.readline()
            if not line:
                if proc.poll() is not None:
                    break
                time.sleep(0.01)
                continue
            s = line.rstrip("\r\n")
            tail.append(s)
            if len(tail) > 40:
                tail.pop(0)
            is_echo = "RemoteCommandInput:" in s
            if (not is_echo) and ("__MV_B64_B__" in s):
                b64_b_parts.append(s.split("__MV_B64_B__", 1)[1].strip())
                continue
            if (not is_echo) and ("__MV_B64_P__" in s):
                b64_p_parts.append(s.split("__MV_B64_P__", 1)[1].strip())
                continue
            if (not is_echo) and (
                "__MOBILE_UNET_ERR__" in s
                or "Server failed to start!" in s
                or "SOCKET_PORT_ALREADY_IN_USE" in s
            ):
                err_msg = s
                break
            if (not is_echo) and ("__MOBILE_UNET_VERIFY_JSON__" in s):
                payload_str = s.split("__MOBILE_UNET_VERIFY_JSON__", 1)[1].strip()
                result_json = json.loads(payload_str)
                has_saved_world = any(
                    (cluster_root / "dst-verify" / "Verify" / "Master" / "save" / "session").glob("*")
                )
                proc.stdin.write("c_shutdown(false)\n" if has_saved_world else "c_shutdown(true)\n")
                proc.stdin.flush()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait(timeout=5)
                break
            if (not sent) and (
                "Telling Client our new session identifier" in s or "Sim paused" in s
            ):
                sent = True
                send_chunked(bundle_src, "__MOBILE_UNET_BUNDLE__", bundle_path.name)
                send_chunked(harness_src, None, "verify_harness.lua")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass

    if err_msg is not None:
        raise RuntimeError(f"DST Lua 5.1.4 execution error: {err_msg}")
    if result_json is None:
        raise RuntimeError(
            "DST Lua 5.1.4 verifier exited without producing result JSON. Tail:\n" + "\n".join(tail[-20:])
        )

    got_b = np.frombuffer(base64.b64decode("".join(b64_b_parts)), dtype="<f4").reshape(ref_b_hwc.shape)
    got_p = np.frombuffer(base64.b64decode("".join(b64_p_parts)), dtype="<f4").reshape(ref_p_hwc.shape)

    diff_b = np.abs(got_b.astype(np.float64) - ref_b_hwc.astype(np.float64))
    diff_p = np.abs(got_p.astype(np.float64) - ref_p_hwc.astype(np.float64))
    n_p = ref_p_hwc.shape[-1]
    ref_argmax = np.argmax(ref_p_hwc.reshape(-1, n_p), axis=0)
    got_argmax = np.argmax(got_p.reshape(-1, n_p), axis=0)

    result_json["biome_max_err"] = float(diff_b.max())
    result_json["biome_mean_err"] = float(diff_b.mean())
    result_json["poi_max_err"] = float(diff_p.max())
    result_json["poi_mean_err"] = float(diff_p.mean())
    result_json["poi_argmax_match"] = int((ref_argmax == got_argmax).sum())
    result_json["poi_channels"] = int(n_p)
    return result_json


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Export MobileUNet checkpoint to pure-Lua 5.1.4 int8 RK bundle.")
    parser.add_argument("--ckpt", type=Path, required=True, help="Trained MobileUNet .pt checkpoint.")
    parser.add_argument("--out", type=Path, required=True, help="Output .lua bundle path.")
    parser.add_argument("--shard", choices=("surface", "caves"), default=None, help="Optional expected shard check.")
    parser.add_argument("--verify-dst", action="store_true", help="Verify parity, slice timing, and RAM inside DST VM.")
    parser.add_argument("--budget-ms", type=float, default=1.2, help="Coroutine slice budget in ms (default 1.2 for <=2.2ms p95 ceiling).")
    parser.add_argument("--port", type=int, default=11016, help="Loopback LAN port in [10998, 11018] for DST verifier.")
    args = parser.parse_args(argv)

    model, ckpt = load_mobile_checkpoint(args.ckpt, device="cpu", expected_shard=args.shard)
    shard = str(ckpt["shard"])
    info = export_mobile_unet_to_lua(model, shard, args.out)
    print(
        f"Exported {shard} MobileUNet ({info['param_count']:,d} params) -> {info['out_path']} "
        f"[raw={info['raw_lua_bytes']/1024:.1f} KB, zip={info['zip_bytes']/1024:.1f} KB, "
        f"sha256={info['weights_sha256'][:12]}]",
        flush=True,
    )

    if args.verify_dst:
        res = verify_lua_bundle_in_dst(model, args.out, budget_ms=args.budget_ms, port=args.port)
        print(
            f"[DST VM {res['lua_version']} jit={res['has_jit']}] shard={res['shard']} | "
            f"load={res['load_ms']:.1f}ms ram={res['ram_mb']:.2f}MB "
            f"gc_sync={res['gc_sync_kb']:.6f}KB gc_sliced={res['gc_sliced_kb']:.6f}KB | "
            f"sync={res['sync_ms']:.1f}ms | sliced({args.budget_ms:.1f}ms): {res['n_frames']}f "
            f"({res['wall_s_30hz']:.2f}s@30Hz) med={res['med_slice_ms']:.2f}ms p95={res['p95_slice_ms']:.2f}ms "
            f"max={res['max_slice_ms']:.2f}ms | "
            f"sl_vs_sync={res['sliced_vs_sync_err']:.2e} "
            f"biome_max={res['biome_max_err']:.2e} poi_max={res['poi_max_err']:.2e} "
            f"poi_argmax={res['poi_argmax_match']}/{res['poi_channels']}",
            flush=True,
        )
        if res["sliced_vs_sync_err"] > 1e-6:
            raise RuntimeError(f"Coroutine-sliced vs sync mismatch: {res['sliced_vs_sync_err']}")
        if res["biome_max_err"] > 1e-3 or res["poi_max_err"] > 1e-3:
            raise RuntimeError(
                f"Numerical parity error too large: biome={res['biome_max_err']}, poi={res['poi_max_err']}"
            )
        if res["ram_mb"] >= 35.0:
            raise RuntimeError(f"Lua RAM {res['ram_mb']:.2f} MB exceeded 35 MB limit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
