"""Unit, QAT, and 1:1 Lua 5.1.4 sandbox parity tests for `AGLuaStudent`, `export_ag_lua`, and `ag_lua_runtime.lua`."""

from __future__ import annotations

import io
import json
import math
import shutil
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import torch

from . import (
    EXPECTED_ENGINE_FINGERPRINT,
    EXPECTED_OBS_SCHEMA_HASH,
    MOVE_ACTIONS,
    OBS_DIM,
    VERB_ACTIONS,
)
from .export_ag_lua import export_ag_student_to_lua
from .lua_ag_student import (
    AGDistillConfig,
    AGLuaStudent,
    OBS_SCHEMA_VERSION,
    distill_ag_lua_student,
    load_ag_lua_student_checkpoint,
    save_ag_lua_student_checkpoint,
    train_ag_lua_ppo,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
LUA_RUNTIME_PATH = REPO_ROOT / "sim" / "train" / "ag_lua_runtime.lua"


def _make_sample_ag_obs(batch_size: int = 2, seed: int = 42) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    obs = torch.randn((batch_size, OBS_DIM), generator=g) * 0.35
    obs[:, 0] = 0.85
    obs[:, 8] = 1.0
    obs[:, 11] = 1.0
    obs[:, 14] = 1.0
    obs[:, 20] = 2.0
    obs[:, 36] = 1.0
    return obs


class TestAGLuaStudent(unittest.TestCase):
    def test_fake_int8_qat_sequence_parity_and_gradients(self) -> None:
        torch.manual_seed(7)
        for enc_dim, hidden_dim, gru_rank in ((128, 128, 0), (160, 128, 0), (128, 192, 48)):
            model = AGLuaStudent(enc_dim=enc_dim, hidden_dim=hidden_dim, gru_rank=gru_rank).train()
            model.set_fake_int8(True)
            T, B = 6, 3
            obs_seq = torch.stack([_make_sample_ag_obs(B, seed=10 + t) for t in range(T)], dim=0)
            prev_dones = torch.zeros((T, B), dtype=torch.float32)
            prev_dones[2, 1] = 1.0
            prev_dones[4, 0] = 1.0

            m_seq, v_seq, h_end = model.actor.forward_sequence(obs_seq, prev_dones)
            h_cur = model.actor.init_hidden(B, torch.device("cpu"))
            for t in range(T):
                h_cur = h_cur * (1.0 - prev_dones[t]).view(1, B, 1)
                mt, vt, h_cur = model.actor.forward_step(obs_seq[t], h_cur)
                self.assertLess(float((m_seq[t] - mt).detach().abs().max()), 1e-5)
                self.assertLess(float((v_seq[t] - vt).detach().abs().max()), 1e-5)
            self.assertLess(float((h_end - h_cur).detach().abs().max()), 1e-5)

            loss = m_seq.pow(2).mean() + v_seq.pow(2).mean()
            loss.backward()
            for name, p in model.actor.named_parameters():
                self.assertIsNotNone(p.grad, f"missing grad on {name}")
                self.assertTrue(torch.isfinite(p.grad).all(), f"non-finite grad on {name}")

    def test_checkpoint_save_load_and_export_guards(self) -> None:
        torch.manual_seed(11)
        m = AGLuaStudent(enc_dim=128, hidden_dim=128, gru_rank=0)
        m.set_fake_int8(True)
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "ag_stu.pt"
            save_ag_lua_student_checkpoint(ckpt, m, metadata={"policy_hz": 15})
            loaded, meta = load_ag_lua_student_checkpoint(ckpt)
            self.assertTrue(loaded.is_fake_int8())
            self.assertEqual(meta["policy_hz"], 15)
            obs = _make_sample_ag_obs(1, seed=55)
            with torch.no_grad():
                m1, v1, _ = m.actor.forward_step(obs)
                m2, v2, _ = loaded.actor.forward_step(obs)
            self.assertLess(float((m1 - m2).abs().max()), 1e-6)
            self.assertLess(float((v1 - v2).abs().max()), 1e-6)

            with self.assertRaises(RuntimeError):
                load_ag_lua_student_checkpoint(ckpt, expected_obs_schema_hash=EXPECTED_OBS_SCHEMA_HASH ^ 1)
            with self.assertRaises(RuntimeError):
                load_ag_lua_student_checkpoint(ckpt, expected_engine_fingerprint=EXPECTED_ENGINE_FINGERPRINT ^ 1)

            lua_out = Path(td) / "ag_lua_weights.lua"
            info = export_ag_student_to_lua(m, lua_out, policy_hz=15)
            self.assertEqual(info["obs_schema_version"], OBS_SCHEMA_VERSION)
            self.assertEqual(info["obs_schema_hash"], f"0x{EXPECTED_OBS_SCHEMA_HASH:016x}")
            self.assertEqual(info["engine_fingerprint"], f"0x{EXPECTED_ENGINE_FINGERPRINT:016x}")
            self.assertLess(info["zip_bytes"], 180 * 1024)
            lua_text = lua_out.read_text(encoding="utf-8")
            self.assertIn("DST_MCP_AgLuaWeights = _M", lua_text)
            self.assertIn("return _M", lua_text)

            # NaN rejection
            with torch.no_grad():
                m.actor.move_head.weight[0, 0] = float("nan")
            with self.assertRaises(ValueError):
                export_ag_student_to_lua(m, Path(td) / "bad.lua", policy_hz=15)

    def test_lua_int8_rk_runtime_1to1_parity_fengari(self) -> None:
        node_bin = shutil.which("node")
        if not node_bin or not (REPO_ROOT / "node_modules" / "fengari").is_dir():
            self.skipTest("Node + fengari not available")

        torch.manual_seed(314)
        rng = np.random.default_rng(2026)
        steps = []
        for ep in range(3):
            for st in range(10):
                obs = (rng.standard_normal(OBS_DIM) * 0.4).astype(np.float32)
                mm = np.ones((MOVE_ACTIONS,), dtype=np.uint8)
                vm = (rng.random(VERB_ACTIONS) > 0.35).astype(np.uint8)
                vm[0] = 1
                steps.append({"reset": st == 0, "obs": obs.tolist(), "mm": mm.tolist(), "vm": vm.tolist()})

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            configs = [("dense128", 128, 128, 0), ("lr192", 128, 192, 48)]
            exported = {}
            refs = {}
            for tag, ed, hd, gr in configs:
                m = AGLuaStudent(enc_dim=ed, hidden_dim=hd, gru_rank=gr).eval()
                with torch.no_grad():
                    for name, p in m.actor.named_parameters():
                        if "bias" in name:
                            p.normal_(0.0, 0.15)
                        elif "ln" in name and "weight" in name:
                            p.uniform_(0.85, 1.15)
                m.set_fake_int8(True)
                out_lua = td_p / f"{tag}.lua"
                export_ag_student_to_lua(m, out_lua, policy_hz=15)
                exported[tag] = str(out_lua)

                h = m.actor.init_hidden(1, torch.device("cpu"))
                tag_refs = []
                with torch.no_grad():
                    for s in steps:
                        if s["reset"]:
                            h.zero_()
                        obs_t = torch.tensor(s["obs"], dtype=torch.float32).unsqueeze(0)
                        ml, vl, h = m.actor.forward_step(obs_t, h)
                        ml_np = ml.squeeze(0).numpy().astype(np.float64)
                        vl_np = vl.squeeze(0).numpy().astype(np.float64)
                        mm_np = np.array(s["mm"], dtype=np.uint8)
                        vm_np = np.array(s["vm"], dtype=np.uint8)
                        tag_refs.append({
                            "m": int(np.argmax(np.where(mm_np > 0, ml_np, -1e9))),
                            "v": int(np.argmax(np.where(vm_np > 0, vl_np, -1e9))),
                            "ml": ml_np,
                            "vl": vl_np,
                        })
                refs[tag] = tag_refs

            steps_json = td_p / "steps.json"
            steps_json.write_text(json.dumps(steps), encoding="utf-8")
            harness = td_p / "run_ag_parity.mjs"
            harness.write_text(
                f"""
import {{ readFileSync }} from 'node:fs';
import fengari from '{(REPO_ROOT / "node_modules" / "fengari" / "src" / "fengari.js").as_uri()}';
const {{ lua, lauxlib, lualib, to_luastring, to_jsstring }} = fengari;

function pushJs(L, v) {{
  if (v === null || v === undefined) {{ lua.lua_pushnil(L); return; }}
  if (typeof v === 'boolean') {{ lua.lua_pushboolean(L, v ? 1 : 0); return; }}
  if (typeof v === 'number') {{ lua.lua_pushnumber(L, v); return; }}
  if (typeof v === 'string') {{ lua.lua_pushstring(L, to_luastring(v)); return; }}
  if (Array.isArray(v)) {{
    lua.lua_createtable(L, v.length, 0);
    for (let i = 0; i < v.length; i++) {{ pushJs(L, v[i]); lua.lua_rawseti(L, -2, i + 1); }}
    return;
  }}
  lua.lua_createtable(L, 0, Object.keys(v).length);
  for (const [k, val] of Object.entries(v)) {{ lua.lua_pushstring(L, to_luastring(k)); pushJs(L, val); lua.lua_rawset(L, -3); }}
}}

const L = lauxlib.luaL_newstate();
lualib.luaL_openlibs(L);
lua.lua_pushstring(L, to_luastring(readFileSync({json.dumps(str(LUA_RUNTIME_PATH))}, 'utf8'))); lua.lua_setglobal(L, to_luastring('RT_SRC'));
lua.lua_pushstring(L, to_luastring(readFileSync({json.dumps(exported["dense128"])}, 'utf8'))); lua.lua_setglobal(L, to_luastring('W_DENSE'));
lua.lua_pushstring(L, to_luastring(readFileSync({json.dumps(exported["lr192"])}, 'utf8'))); lua.lua_setglobal(L, to_luastring('W_LR'));
pushJs(L, JSON.parse(readFileSync({json.dumps(str(steps_json))}, 'utf8'))); lua.lua_setglobal(L, to_luastring('STEPS'));

const driver = `
local rg = {{
  load = load, math = math, string = string, table = table,
  error = error, pairs = pairs, ipairs = ipairs, type = type,
  tostring = tostring, rawget = rawget, pcall = pcall,
}}
local mod_env = {{ GLOBAL = rg }}
local rt = assert(load(RT_SRC, "@ag_lua_runtime.lua", "t", mod_env))()
assert(mod_env.DST_MCP_AgLua == rt)

local d_env = {{}}; local d_spec = assert(load(W_DENSE, "@dense128.lua", "t", d_env))()
assert(d_env.DST_MCP_AgLuaWeights == d_spec)
local l_env = {{}}; local l_spec = assert(load(W_LR, "@lr192.lua", "t", l_env))()
assert(l_env.DST_MCP_AgLuaWeights == l_spec)

-- Lock checks
local bad_h = {{}}; for k,v in pairs(d_spec) do bad_h[k]=v end; bad_h.obs_schema_hash = "0x0"
assert(not pcall(rt.load, bad_h, rg), "must reject bad obs_schema_hash")
local bad_f = {{}}; for k,v in pairs(d_spec) do bad_f[k]=v end; bad_f.engine_fingerprint = "0x0"
assert(not pcall(rt.load, bad_f, rg), "must reject bad engine_fingerprint")
assert(pcall(rt.load, bad_f, rg, {{ allow_engine_fingerprint_mismatch = true }}))

local pd = rt.load(d_spec, rg)
local pl = rt.load(l_spec, rg)
local lines = {{}}
lines[#lines+1] = "NUPS dense_step " .. debug.getinfo(pd.step, "u").nups
lines[#lines+1] = "NUPS lr_step " .. debug.getinfo(pl.step, "u").nups

local function csv(arr, n)
  local p = {{}}
  for i=1,n do p[i] = string.format("%.8g", arr[i]) end
  return table.concat(p, ",")
end

for _, pair in ipairs({{{{"dense128", pd}}, {{"lr192", pl}}}}) do
  local tag, pol = pair[1], pair[2]
  for i = 1, #STEPS do
    local s = STEPS[i]
    if s.reset then pol.reset() end
    local ma, va, ml, vl = pol.step(s.obs, s.mm, s.vm)
    lines[#lines+1] = string.format("RES %s %d %d %d | %s | %s", tag, i, ma, va, csv(ml, 17), csv(vl, 18))
  end
end
OUT = table.concat(lines, string.char(10))
`;
const st = lauxlib.luaL_dostring(L, to_luastring(driver));
if (st !== lua.LUA_OK) {{ console.error(to_jsstring(lua.lua_tolstring(L, -1))); process.exit(1); }}
lua.lua_getglobal(L, to_luastring('OUT'));
console.log(to_jsstring(lua.lua_tolstring(L, -1)));
lua.lua_close(L);
""",
                encoding="utf-8",
            )
            proc = subprocess.run([node_bin, str(harness)], capture_output=True, text=True, timeout=30, check=False)
            self.assertEqual(proc.returncode, 0, f"Fengari AG parity failed:\n{proc.stderr}\n{proc.stdout}")

            seen = 0
            for ln in proc.stdout.splitlines():
                if ln.startswith("NUPS "):
                    _, name, nv = ln.split()
                    self.assertLessEqual(int(nv), 20, f"{name} exceeded upvalue cap: {nv}")
                elif ln.startswith("RES "):
                    hdr, m_csv, v_csv = ln.split(" | ")
                    _, tag, idx_s, ma_s, va_s = hdr.split()
                    ref = refs[tag][int(idx_s) - 1]
                    self.assertEqual(int(ma_s), ref["m"], f"{tag} step {idx_s} move mismatch")
                    self.assertEqual(int(va_s), ref["v"], f"{tag} step {idx_s} verb mismatch")
                    ml = np.array([float(x) for x in m_csv.split(",")])
                    vl = np.array([float(x) for x in v_csv.split(",")])
                    self.assertLess(float(np.max(np.abs(ml - ref["ml"]))), 1e-5)
                    self.assertLess(float(np.max(np.abs(vl - ref["vl"]))), 1e-5)
                    seen += 1
            self.assertEqual(seen, len(steps) * len(configs))

    def test_distill_and_ppo_cpu_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            tea = AGLuaStudent(enc_dim=64, hidden_dim=64)
            tea_ckpt = td_p / "teacher.pt"
            save_ag_lua_student_checkpoint(tea_ckpt, tea)
            dcfg = AGDistillConfig(
                enc_dim=64, hidden_dim=64, rounds=1, qat_start_round=1,
                num_envs=4, num_threads=2, rollout_len=8, train_epochs=1,
                num_minibatches=2, eval_every=0, seed=7,
            )
            d_ckpt = distill_ag_lua_student(tea_ckpt, dcfg, td_p / "distill", device_str="cpu")
            self.assertTrue(d_ckpt.is_file())

            p_ckpt = train_ag_lua_ppo(
                "smoke_ag_lua",
                init_ckpt=d_ckpt,
                out_dir=td_p / "ppo",
                total_steps=32,
                num_envs=4,
                num_threads=2,
                rollout_len=8,
                ppo_epochs=1,
                num_minibatches=2,
                critic_warmup_updates=0,
                eval_every=99,
                stop_after_update=1,
                device_str="cpu",
                seed=7,
            )
            self.assertTrue(p_ckpt.is_file())
            reloaded, _ = load_ag_lua_student_checkpoint(p_ckpt)
            self.assertTrue(reloaded.is_fake_int8())


if __name__ == "__main__":
    unittest.main()
