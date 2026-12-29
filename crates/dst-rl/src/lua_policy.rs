//! Physically isolated client-sandboxed Lua VM hosting **unmodified** `dst-mcp` neural policies:
//! - `combat_lua_runtime.lua` (+ `combat_surface_weights.lua` / `combat_caves_weights.lua`)
//! - `ag_lua_runtime.lua` (+ `ag_lua_weights.lua`)
//!
//! **Isolation Guarantee:** Each policy runner owns a dedicated `mlua::Lua` state loaded with ONLY
//! safe standard libraries (`ALL_SAFE`: `base`, `table`, `string`, `math`, `coroutine`, `utf8` —
//! zero `io`, zero `os`, zero server `TheWorld`/`Ents`). Policies receive strictly [`ZeroCheatView`]
//! frame tables and return `(move, verb, target_id, loot_target_id)`.

use std::fs;
use std::path::Path;
use std::time::Instant;

use mlua::{ChunkMode, Function, Lua, RegistryKey, StdLib, Table, Value as LuaValue};
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;

use crate::error::RlError;
use crate::zero_cheat::ZeroCheatView;

/// Structured decision returned by a 15 Hz `combat_lua_runtime` or `ag_lua_runtime` step.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PolicyDecision {
    pub active: bool,
    pub step: u64,
    pub move_dir: u8,
    pub move_dx: f32,
    pub move_dz: f32,
    pub verb: u8,
    pub verb_name: String,
    pub target_id: Option<String>,
    pub loot_target_id: Option<String>,
    pub latency_ms: f64,
}

/// Static metadata reported by a loaded Lua neural policy (`engine.info`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PolicyInfo {
    pub schema_version: String,
    pub schema_hash: String,
    pub engine_fingerprint: String,
    pub arch_variant: String,
    pub weights_sha256: String,
    pub policy_hz: u32,
    pub load_ms: f64,
}

/// Creates a physically isolated client-sandboxed Lua VM (no `io`, no `os`, no `package`,
/// no `debug`, no `loadfile`, no `dofile`, no bytecode `loadstring`, no `TheWorld`).
pub fn create_isolated_client_lua() -> Result<Lua, RlError> {
    let libs = StdLib::TABLE | StdLib::STRING | StdLib::MATH;
    let lua = Lua::new_with(libs, mlua::LuaOptions::default())?;
    let start = Instant::now();
    let globals = lua.globals();

    // Strip filesystem loaders & escape hatches from base library (`F-043`).
    for forbidden in [
        "loadfile",
        "dofile",
        "io",
        "os",
        "package",
        "debug",
        "require",
        "module",
        "setfenv",
        "getfenv",
    ] {
        globals.raw_set(forbidden, LuaValue::Nil)?;
    }

    // Replace `loadstring` and `load` with strict text-only wrappers (rejects Lua 5.1/LuaJIT
    // bytecode `\x1b...`) so `combat_lua_runtime.lua` / `ag_lua_runtime.lua` int8 RK compiler
    // works safely inside the sandbox with zero bytecode or filesystem escape paths.
    let safe_loadstring = lua.create_function(|lua_ctx, (src, name): (mlua::String, Option<String>)| {
        let bytes = src.as_bytes();
        if bytes.first() == Some(&0x1b) {
            return Ok((
                LuaValue::Nil,
                Some("bytecode chunks are forbidden in client policy sandbox".to_string()),
            ));
        }
        let chunk_name = name.unwrap_or_else(|| "=(policy_jit)".to_string());
        match lua_ctx
            .load(&*bytes)
            .set_name(chunk_name)
            .set_mode(ChunkMode::Text)
            .into_function()
        {
            Ok(f) => Ok((LuaValue::Function(f), None)),
            Err(e) => Ok((LuaValue::Nil, Some(e.to_string()))),
        }
    })?;
    globals.raw_set("loadstring", safe_loadstring.clone())?;
    globals.raw_set("load", LuaValue::Nil)?;

    // DST client mod sandbox expects `GLOBAL` table + `walltime()`.
    globals.raw_set(
        "walltime",
        lua.create_function(move |_, ()| Ok(start.elapsed().as_secs_f64()))?,
    )?;
    globals.raw_set("GLOBAL", globals.clone())?;
    Ok(lua)
}

/// Converts a `serde_json::Value` into a Lua value inside `lua` (1-indexed arrays, string-keyed maps).
pub fn json_to_lua(lua: &Lua, val: &JsonValue) -> mlua::Result<LuaValue> {
    match val {
        JsonValue::Null => Ok(LuaValue::Nil),
        JsonValue::Bool(b) => Ok(LuaValue::Boolean(*b)),
        JsonValue::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(LuaValue::Number(i as f64))
            } else if let Some(u) = n.as_u64() {
                Ok(LuaValue::Number(u as f64))
            } else {
                Ok(LuaValue::Number(n.as_f64().unwrap_or(0.0)))
            }
        }
        JsonValue::String(s) => Ok(LuaValue::String(lua.create_string(s)?)),
        JsonValue::Array(arr) => {
            let tbl = lua.create_table_with_capacity(arr.len(), 0)?;
            for (i, item) in arr.iter().enumerate() {
                tbl.raw_set(i + 1, json_to_lua(lua, item)?)?;
            }
            Ok(LuaValue::Table(tbl))
        }
        JsonValue::Object(map) => {
            let tbl = lua.create_table_with_capacity(0, map.len())?;
            for (k, v) in map {
                if !v.is_null() {
                    tbl.raw_set(k.as_str(), json_to_lua(lua, v)?)?;
                }
            }
            Ok(LuaValue::Table(tbl))
        }
    }
}

/// Converts a Lua value back to `serde_json::Value` (detecting 1-indexed sequential arrays).
pub(crate) fn lua_to_json(val: LuaValue) -> Result<JsonValue, RlError> {
    match val {
        LuaValue::Nil => Ok(JsonValue::Null),
        LuaValue::Boolean(b) => Ok(JsonValue::Bool(b)),
        LuaValue::Integer(i) => Ok(JsonValue::from(i)),
        LuaValue::Number(n) => Ok(serde_json::Number::from_f64(n)
            .map(JsonValue::Number)
            .unwrap_or(JsonValue::Null)),
        LuaValue::String(s) => Ok(JsonValue::String(s.to_str()?.to_string())),
        LuaValue::Table(tbl) => {
            let len = tbl.raw_len();
            let mut is_array = len > 0;
            let mut count = 0usize;
            for pair in tbl.clone().pairs::<LuaValue, LuaValue>() {
                let (k, _) = pair?;
                count += 1;
                match k {
                    LuaValue::Integer(i) if i >= 1 && (i as usize) <= len => {}
                    LuaValue::Number(n)
                        if n.fract() == 0.0 && n >= 1.0 && (n as usize) <= len => {}
                    _ => {
                        is_array = false;
                        break;
                    }
                }
            }
            if is_array && count == len {
                let mut arr = Vec::with_capacity(len);
                for i in 1..=len {
                    arr.push(lua_to_json(tbl.raw_get(i)?)?);
                }
                Ok(JsonValue::Array(arr))
            } else {
                let mut map = serde_json::Map::new();
                for pair in tbl.pairs::<LuaValue, LuaValue>() {
                    let (k, v) = pair?;
                    let key_str = match k {
                        LuaValue::String(s) => s.to_str()?.to_string(),
                        LuaValue::Integer(i) => i.to_string(),
                        LuaValue::Number(n) => n.to_string(),
                        _ => continue,
                    };
                    map.insert(key_str, lua_to_json(v)?);
                }
                Ok(JsonValue::Object(map))
            }
        }
        _ => Ok(JsonValue::Null),
    }
}

/// Isolated Lua runner for unmodified `dst-mcp` `combat_lua_runtime.lua` + weights (`combat_v2`).
pub struct CombatLuaPolicy {
    lua: Lua,
    reset_fn: RegistryKey,
    step_fn: RegistryKey,
    info: PolicyInfo,
}

impl CombatLuaPolicy {
    /// Loads `combat_lua_runtime.lua` and a weights file (`combat_surface_weights.lua` or
    /// `combat_caves_weights.lua`) into a fresh isolated client Lua VM.
    pub fn load(runtime_path: &Path, weights_path: &Path) -> Result<Self, RlError> {
        let rt_bytes = fs::read(runtime_path).map_err(|e| RlError::io(runtime_path, e))?;
        let wt_bytes = fs::read(weights_path).map_err(|e| RlError::io(weights_path, e))?;

        let lua = create_isolated_client_lua()?;
        let runtime_mod: Table = lua
            .load(&rt_bytes)
            .set_name("combat_lua_runtime.lua")
            .set_mode(ChunkMode::Text)
            .eval()?;
        let spec_tbl: Table = lua
            .load(&wt_bytes)
            .set_name("combat_weights.lua")
            .set_mode(ChunkMode::Text)
            .eval()?;

        let create_engine: Function = runtime_mod.get("create_engine")?;
        let opts = lua.create_table()?;
        let engine: Table = create_engine.call((spec_tbl, lua.globals(), opts))?;

        let reset_f: Function = engine.get("reset")?;
        let step_f: Function = engine.get("step_frame")?;
        let info_tbl: Option<Table> = engine.get("info").ok();
        let info = parse_policy_info(info_tbl, "combat_v2");

        let reset_fn = lua.create_registry_value(reset_f)?;
        let step_fn = lua.create_registry_value(step_f)?;
        Ok(Self {
            lua,
            reset_fn,
            step_fn,
            info,
        })
    }

    pub fn info(&self) -> &PolicyInfo {
        &self.info
    }

    pub fn reset(&self) -> Result<(), RlError> {
        let f: Function = self.lua.registry_value(&self.reset_fn)?;
        f.call::<()>(())?;
        Ok(())
    }

    /// Executes one 15 Hz forward pass strictly from [`ZeroCheatView`].
    pub fn step_frame(
        &self,
        view: &ZeroCheatView,
        rpcs: &[JsonValue],
    ) -> Result<PolicyDecision, RlError> {
        let frame_json = view.to_combat_frame_json(rpcs);
        let frame_lua = json_to_lua(&self.lua, &frame_json)?;
        let f: Function = self.lua.registry_value(&self.step_fn)?;
        let resp: Table = f.call(frame_lua)?;
        parse_decision(&resp)
    }
}

/// Isolated Lua runner for unmodified `dst-mcp` `ag_lua_runtime.lua` + `ag_lua_weights.lua` (`ag_v2`).
pub struct AgLuaPolicy {
    lua: Lua,
    reset_fn: RegistryKey,
    step_fn: RegistryKey,
    info: PolicyInfo,
    session_id: String,
}

impl AgLuaPolicy {
    /// Loads `ag_lua_runtime.lua` and `ag_lua_weights.lua` into a fresh isolated client Lua VM.
    pub fn load(runtime_path: &Path, weights_path: &Path) -> Result<Self, RlError> {
        let rt_bytes = fs::read(runtime_path).map_err(|e| RlError::io(runtime_path, e))?;
        let wt_bytes = fs::read(weights_path).map_err(|e| RlError::io(weights_path, e))?;

        let lua = create_isolated_client_lua()?;
        let runtime_mod: Table = lua
            .load(&rt_bytes)
            .set_name("ag_lua_runtime.lua")
            .set_mode(ChunkMode::Text)
            .eval()?;
        let spec_tbl: Table = lua
            .load(&wt_bytes)
            .set_name("ag_lua_weights.lua")
            .set_mode(ChunkMode::Text)
            .eval()?;

        let create_engine: Function = runtime_mod.get("create_engine")?;
        let opts = lua.create_table()?;
        let engine: Table = create_engine.call((spec_tbl, lua.globals(), opts))?;

        // F-110: Enforce the 3D chest opening mask gate on the unmodified sibling encoder while
        // preserving visible elevated `minotaurchest` coordinates in `obs[190..193]` and `loot`.
        let encoder: Table = engine.get("encoder")?;
        install_ag_3d_chest_mask_gate(&lua, &encoder)?;

        let reset_f: Function = engine.get("reset")?;
        let step_f: Function = engine.get("step_frame")?;
        let info_tbl: Option<Table> = engine.get("info").ok();
        let info = parse_policy_info(info_tbl, "ag_v2");

        let reset_fn = lua.create_registry_value(reset_f)?;
        let step_fn = lua.create_registry_value(step_f)?;
        Ok(Self {
            lua,
            reset_fn,
            step_fn,
            info,
            session_id: "dst_rust_sim_ag".to_string(),
        })
    }

    pub fn info(&self) -> &PolicyInfo {
        &self.info
    }

    pub fn reset(&self) -> Result<(), RlError> {
        let f: Function = self.lua.registry_value(&self.reset_fn)?;
        f.call::<()>(())?;
        Ok(())
    }

    /// Executes one 15 Hz forward pass strictly from [`ZeroCheatView`].
    pub fn step_frame(
        &self,
        view: &ZeroCheatView,
        rpcs: &[JsonValue],
    ) -> Result<PolicyDecision, RlError> {
        let (dec, _) = self.step_frame_with_legal_verbs(view, rpcs)?;
        Ok(dec)
    }

    /// Executes one 15 Hz forward pass strictly from [`ZeroCheatView`] and also returns the
    /// 0-based `legal_verbs` array produced by the gated unmodified `ag_lua_runtime.lua` engine.
    pub fn step_frame_with_legal_verbs(
        &self,
        view: &ZeroCheatView,
        rpcs: &[JsonValue],
    ) -> Result<(PolicyDecision, Vec<u8>), RlError> {
        let frame_json = view.to_ag_frame_json(&self.session_id, rpcs);
        let frame_lua = json_to_lua(&self.lua, &frame_json)?;
        let f: Function = self.lua.registry_value(&self.step_fn)?;
        let resp: Table = f.call(frame_lua)?;
        let dec = parse_decision(&resp)?;
        let mut legal = Vec::new();
        if let Ok(lv_tbl) = resp.get::<Table>("legal_verbs") {
            for i in 1..=lv_tbl.raw_len() {
                if let Ok(v) = lv_tbl.raw_get::<u8>(i) {
                    legal.push(v);
                }
            }
        }
        Ok((dec, legal))
    }

    /// Native `ag_host.lua` overlap threat detector (`rook`/`knight`/`monkey` <= 14u, `bishop` <= 18u)
    /// used to trigger `atomic_handoff` to `CombatLuaPolicy` (`evade_and_escape`).
    pub fn check_overlap_threat(view: &ZeroCheatView) -> bool {
        let px = view.player.x;
        let pz = view.player.z;
        for m in &view.mobs {
            if m.is_dead || !m.can_see {
                continue;
            }
            let range = match m.prefab.as_str() {
                "rook_nightmare" | "rook" | "knight_nightmare" | "knight" | "monkey_nightmare" => {
                    14.0f32
                }
                "bishop_nightmare" | "bishop" => 18.0f32,
                _ => continue,
            };
            let d2 = (m.x - px).powi(2) + (m.z - pz).powi(2);
            if d2 <= range * range {
                return true;
            }
        }
        false
    }
}

/// Installs the 3D-chest opening mask gate on an unmodified `ag_lua_runtime.lua` encoder table
/// (`F-110`): preserves visible elevated `minotaurchest` coordinates in `obs[190..193]` and
/// `frame.loot` while clearing `verb_mask[18]` (`OPEN_CHEST`, 0-based verb `17`) whenever
/// `to_ag_frame_json` marks the canonical chest `can_open = false` (outside the `3.5u` 3D
/// `FindEntities` query sphere).
pub fn install_ag_3d_chest_mask_gate(lua: &Lua, encoder: &Table) -> Result<(), RlError> {
    let orig_extract: Function = encoder.get("extract_frame")?;
    let wrapped = lua.create_function(move |_, frame: Table| -> mlua::Result<Table> {
        let res: Table = orig_extract.call(frame.clone())?;
        if let Ok(loot) = frame.get::<Table>("loot") {
            for i in 1..=loot.raw_len() {
                if let Ok(entry) = loot.raw_get::<Table>(i) {
                    if entry
                        .get::<String>("prefab")
                        .is_ok_and(|p| p == "minotaurchest")
                    {
                        if entry.get::<bool>("can_open").is_ok_and(|ok| !ok) {
                            let vm: Table = res.get("verb_mask")?;
                            vm.raw_set(18, 0u8)?;
                        }
                        break;
                    }
                }
            }
        }
        Ok(res)
    })?;
    encoder.set("extract_frame", wrapped)?;
    Ok(())
}

fn parse_policy_info(info_tbl: Option<Table>, default_schema: &str) -> PolicyInfo {
    let Some(t) = info_tbl else {
        return PolicyInfo {
            schema_version: default_schema.to_string(),
            policy_hz: 15,
            ..Default::default()
        };
    };
    PolicyInfo {
        schema_version: t
            .get::<String>("obs_schema_version")
            .unwrap_or_else(|_| default_schema.to_string()),
        schema_hash: t.get::<String>("obs_schema_hash").unwrap_or_default(),
        engine_fingerprint: t.get::<String>("engine_fingerprint").unwrap_or_default(),
        arch_variant: t.get::<String>("arch_variant").unwrap_or_default(),
        weights_sha256: t.get::<String>("weights_sha256").unwrap_or_default(),
        policy_hz: t.get::<u32>("policy_hz").unwrap_or(15),
        load_ms: t.get::<f64>("load_ms").unwrap_or(0.0),
    }
}

fn parse_decision(resp: &Table) -> Result<PolicyDecision, RlError> {
    Ok(PolicyDecision {
        active: resp.get::<bool>("active").unwrap_or(true),
        step: resp.get::<u64>("step").unwrap_or(0),
        move_dir: resp.get::<u8>("move").unwrap_or(0),
        move_dx: resp.get::<f32>("move_dx").unwrap_or(0.0),
        move_dz: resp.get::<f32>("move_dz").unwrap_or(0.0),
        verb: resp.get::<u8>("verb").unwrap_or(0),
        verb_name: resp
            .get::<String>("verb_name")
            .unwrap_or_else(|_| "NONE".to_string()),
        target_id: resp.get::<Option<String>>("target_id").unwrap_or(None),
        loot_target_id: resp.get::<Option<String>>("loot_target_id").unwrap_or(None),
        latency_ms: resp.get::<f64>("latency_ms").unwrap_or(0.0),
    })
}
