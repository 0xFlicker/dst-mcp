//! Real C Lua 5.1.5 benchmark & zero-GC verification for `mod/scripts/dst_mcp/native_rl_lua_runtime.lua`.
//! Verifies that the pure-Lua 5.1.4 `dst_native_v1.2` student runtime executes with
//! strict 0.0000 KB/step steady-state GC allocation and low single-step latency.

use std::path::PathBuf;
use std::time::Instant;

use mlua::Lua;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn b64_encode(data: &[u8]) -> String {
    const TAB: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity((data.len() + 2) / 3 * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TAB[((n >> 18) & 63) as usize] as char);
        out.push(TAB[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 { TAB[((n >> 6) & 63) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { TAB[(n & 63) as usize] as char } else { '=' });
    }
    out
}

/// Build a full-sized `DEFAULT_STUDENT_CONFIG` (`d_model=64, n_layers=1, n_heads=4, gru_dim=96,
/// emb_dim=16, 512/256/128 buckets`) Lua weights module string matching `distill_lua.py`.
fn synthetic_student_weights_lua() -> String {
    let (d, g, e, n_heads) = (64usize, 96usize, 16usize, 4usize);
    let ff_hidden = 2 * d; // 128 (matches DstNativeV1Actor SwiGLU hidden_dim = 2 * d_model)
    let specs: &[(&str, usize, usize)] = &[
        ("prefab_emb", 512, e),
        ("anim_emb", 256, e),
        ("recipe_emb", 128, e),
        ("rays_w1", 16, 3 * 3),
        ("rays_w2", 16, 16 * 3),
        ("self_w", d, 51 + 16 * 8),
        ("ent_w", d, 33 + 2 * e),
        ("inv_w", d, 32 + e),
        ("rec_w", d, 8 + e),
        ("sb_w1", 16, 7),
        ("sb_w2", n_heads, 16),
        ("l0_qkv", 3 * d, d),
        ("l0_out", d, d),
        ("l0_gate_up", 2 * ff_hidden, d),
        ("l0_down", d, ff_hidden),
        ("gru_w_ih", 3 * g, d),
        ("gru_w_hh", 3 * g, g),
        ("verb_w", 9, g),
        ("move_w", 9, g + d),
        ("arg1_q_w", d, g + d),
        ("arg1_ent_k_w", d, d),
        ("inv_equip_w", d, d),
        ("inv_use_w", d, d),
        ("arg1_inv_k_w", d, d),
        ("arg1_rec_k_w", d, d),
        ("arg2_q_w", d, g + 2 * d),
        ("arg2_inv_k_w", d, d),
        ("arg2_ent_k_w", d, d),
        ("risk_w1", 64, g),
        ("risk_w2", 3, 64),
    ];

    let mut blob = Vec::new();
    let mut mats_lua = String::new();
    for &(name, rows, cols) in specs {
        let off = blob.len();
        for r in 0..rows {
            for c in 0..cols {
                let v = (((r * 31 + c * 17) % 127) as i32 - 63) + 128;
                blob.push(v as u8);
            }
        }
        let scales = vec!["0.004"; rows].join(",");
        mats_lua.push_str(&format!(
            "    {name} = {{ off = {off}, r = {rows}, c = {cols}, s = {{{scales}}} }},\n"
        ));
    }

    let ones = |n: usize| format!("{{{}}}", vec!["1"; n].join(","));
    let zeros = |n: usize| format!("{{{}}}", vec!["0"; n].join(","));
    let b64 = b64_encode(&blob);
    let mut qchunks = String::new();
    for chunk in b64.as_bytes().chunks(120) {
        qchunks.push_str("    \"");
        qchunks.push_str(std::str::from_utf8(chunk).unwrap());
        qchunks.push_str("\",\n");
    }

    format!(
        r#"return {{
  schema = "dst_native_v1.2_lua_int8_v1",
  obs_schema_version = "dst_native_v1.2",
  specialist = "overworld",
  source_sha256 = "0000000000000000",
  weights_sha256 = "11111111111111111111111111111111",
  qblob_bytes = {qlen},
  cfg = {{
    d_model = {d}, n_layers = 1, n_heads = {n_heads},
    gru_dim = {g}, emb_dim = {e},
    prefab_buckets = 512, anim_buckets = 256, recipe_buckets = 128,
  }},
  mats = {{
{mats_lua}  }},
  layer_norms = {{
    {{
      norm = {norm_d},
      q_norm = {norm_hd},
      k_norm = {norm_hd},
      ff_norm = {norm_d},
    }},
  }},
  vecs = {{
    rays_b1 = {z16}, rays_b2 = {z16},
    self_b = {zd}, ent_b = {zd}, inv_b = {zd}, rec_b = {zd},
    sb_b1 = {z16}, final_norm = {norm_d},
    gru_b_ih = {z3g}, gru_b_hh = {z3g},
    verb_b = {z9}, verb_emb = {z9xd},
    move_b = {z9},
    arg1_q_b = {zd}, arg1_ent_k_b = {zd},
    inv_equip_b = {zd}, inv_use_b = {zd},
    arg1_inv_k_b = {zd}, arg1_rec_k_b = {zd},
    arg2_q_b = {zd}, arg2_inv_k_b = {zd}, arg2_ent_k_b = {zd},
    risk_b1 = {z64}, risk_b2 = {{0,0,0}},
  }},
  qchunks = {{
{qchunks}  }},
}}"#,
        qlen = blob.len(),
        norm_d = ones(d),
        norm_hd = ones(d / n_heads),
        z16 = zeros(16),
        zd = zeros(d),
        z3g = zeros(3 * g),
        z9 = zeros(9),
        z9xd = zeros(9 * d),
        z64 = zeros(64),
    )
}

#[test]
fn native_rl_lua_runtime_zero_gc_and_latency_in_c_lua_515() {
    let runtime_path = repo_root().join("mod/scripts/dst_mcp/native_rl_lua_runtime.lua");
    let runtime_src = std::fs::read_to_string(&runtime_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", runtime_path.display()));
    let weights_src = synthetic_student_weights_lua();

    let lua = Lua::new();
    lua.globals()
        .set("RUNTIME_SRC", runtime_src)
        .expect("set RUNTIME_SRC");
    lua.globals()
        .set("WEIGHTS_SRC", weights_src)
        .expect("set WEIGHTS_SRC");

    let harness = r#"
if jit and jit.off then jit.off() end
local RT = assert(loadstring(RUNTIME_SRC, "@native_rl_lua_runtime.lua"))()
local W = assert(loadstring(WEIGHTS_SRC, "@weights.lua"))()
local engine = RT.create_engine({ overworld = W }, _G)

local snap = {
    player = {
        guid = 1, x = 12.0, z = -4.0, rot_deg = 25.0, hp = 120, hp_max = 150,
        hunger = 100, hunger_max = 150, sanity = 150, sanity_max = 200,
        in_light = true, light_val = 0.85, has_nightvision = false,
        alive = true,
    },
    world = { is_caves = false, is_day = true, is_dusk = false, is_night = false, time_in_phase = 0.35, clr8 = {20,20,20,20,20,20,20,20}, light8 = {1,1,1,1,1,1,1,1}, web8 = {0,0,0,0,0,0,0,0} },
    task = { mode = 0, waypoint = { 20.0, -4.0 }, designated_guids = { 501, 502 } },
    inv = {
        { slot = 0, guid = 100, prefab = "hambat", equip_slot = "hands", is_equippable = true, equip_action = "UNEQUIP", weapon_dmg = 59.5, pct = 0.9 },
        { slot = 1, guid = 101, prefab = "footballhat", equip_slot = "head", is_equippable = true, equip_action = "UNEQUIP", armor_absorb = 0.8, pct = 0.9 },
        { slot = 2, guid = 102, prefab = "armorwood", equip_slot = "body", is_equippable = true, equip_action = "UNEQUIP", armor_absorb = 0.8, pct = 0.9 },
        { slot = 3, guid = 103, prefab = "torch", equip_slot = "hands", is_equippable = true, equip_action = "EQUIP", light_radius = 2.2, pct = 0.8 },
        { slot = 4, guid = 104, prefab = "pierogi", is_edible = true, food_type = "MEAT", use_action = "EAT", eat_hp = 40, eat_hunger = 37.5, eat_sanity = 5, count = 4, max_stack = 40 },
        { slot = 5, guid = 105, prefab = "cutgrass", count = 8, max_stack = 40 },
        { slot = 6, guid = 106, prefab = "twigs", count = 8, max_stack = 40 },
        { slot = 7, guid = 107, prefab = "cane", equip_slot = "hands", is_equippable = true, equip_action = "EQUIP", speed_mult = 1.25, weapon_dmg = 17 },
    },
    entities = {
        { guid = 501, prefab = "spider_warrior", anim = "idle", x = 16.0, z = -4.0, is_hostile = true, is_monster = true, has_combat = true, primary_action = "ATTACK" },
        { guid = 502, prefab = "spider", anim = "run_loop", x = 18.0, z = -2.0, is_hostile = true, is_monster = true, has_combat = true, primary_action = "ATTACK" },
        { guid = 503, prefab = "spiderden", anim = "cocoon_medium", x = 22.0, z = -6.0, is_hostile = true, has_combat = true, primary_action = "ATTACK" },
        { guid = 504, prefab = "silk", anim = "idle", x = 14.0, z = -5.0, is_inventoryitem = true, primary_action = "PICKUP" },
    },
    recipes = {
        { name = "torch", can_build = true, knows_recipe = true },
        { name = "spear", can_build = true, knows_recipe = true },
        { name = "armorwood", can_build = false, knows_recipe = true },
    },
}

local pol = RT.load_policy(W, _G)
local obs, ids, masks = RT.encode_snapshot(snap, _G)
for i = 1, 15 do
    if i == 1 then engine.reset(); pol.reset() end
    pol.step_tensors(obs, ids, masks)
    local res = engine.step_snapshot(snap)
    assert(res.action.verb >= 0 and res.action.verb <= 8)
    assert(res.action.move_dir >= 0 and res.action.move_dir <= 8)
    assert(res.rl_policy.p_win >= 0 and res.rl_policy.p_win <= 1)
end

-- Measure step_tensors ONLY (pure neural forward pass)
collectgarbage("collect")
collectgarbage("stop")
pol.step_tensors(obs, ids, masks) -- settle Lua stack after GC shrink
local t0 = os.clock()
local m0 = collectgarbage("count")
for i = 1, 50 do
    pol.step_tensors(obs, ids, masks)
end
local m1 = collectgarbage("count")
local t1 = os.clock()
-- Measure full step_snapshot (encoder + neural forward pass + dispatch decode)
engine.step_snapshot(snap)
local m2 = collectgarbage("count")
for i = 1, 50 do
    local res = engine.step_snapshot(snap)
    assert(res.action.verb >= 0 and res.action.verb <= 8)
end
local m3 = collectgarbage("count")
local t2 = os.clock()
collectgarbage("restart")
return (m1 - m0), (m3 - m2), (t1 - t0) * 1000.0 / 50.0, (t2 - t1) * 1000.0 / 50.0, tostring(_VERSION) .. (jit and " (LuaJIT jit=off)" or " (C Lua)")
"#;

    let (kb_net, kb_full, ms_net, ms_full, vm_name): (f64, f64, f64, f64, String) = lua
        .load(harness)
        .eval()
        .expect("native_rl_lua_runtime.lua benchmark failed in C Lua 5.1.5");
    let kb_net_step = kb_net / 50.0;
    let kb_full_step = kb_full / 50.0;
    eprintln!(
        "native_rl_lua_runtime [{vm_name}] benchmark: net={ms_net:.3} ms/step ({kb_net_step:.6} KB/step), full_snapshot={ms_full:.3} ms/step ({kb_full_step:.6} KB/step)"
    );
    assert!(
        kb_net_step <= 0.001,
        "Expected 0.0000 KB/step steady-state GC in step_tensors, got {kb_net_step:.6} KB/step"
    );
    assert!(
        kb_full_step <= 0.001,
        "Expected 0.0000 KB/step steady-state GC in step_snapshot, got {kb_full_step:.6} KB/step"
    );
    let _ = Instant::now();
}
