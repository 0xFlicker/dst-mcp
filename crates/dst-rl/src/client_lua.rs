//! Physically isolated client-sandboxed Lua VM for client-side scripts such as
//! `map_unet_client.lua` (`LuaMobileUNetOracle`).
//!
//! **Isolation Guarantee:** Each sandbox owns a dedicated `mlua::Lua` state loaded with ONLY
//! safe standard libraries (`table`, `string`, `math` — zero `io`, zero `os`, zero `package`,
//! zero `debug`, zero filesystem loaders, zero bytecode `loadstring`, zero server `TheWorld`/`Ents`).

use std::collections::HashSet;
use std::time::Instant;

use mlua::{ChunkMode, Lua, StdLib, Value as LuaValue};
use serde_json::Value as JsonValue;

use crate::error::RlError;

/// Maximum nested Lua table depth allowed during [`lua_to_json`] conversion (`F-036`).
pub const MAX_LUA_JSON_DEPTH: usize = 64;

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

    // Replace `loadstring` with a strict text-only wrapper (rejects Lua 5.1/LuaJIT bytecode
    // `\x1b...`) and remove `load` so no bytecode or filesystem escape paths exist.
    let safe_loadstring =
        lua.create_function(|lua_ctx, (src, name): (mlua::String, Option<String>)| {
            let bytes = src.as_bytes();
            if bytes.first() == Some(&0x1b) {
                return Ok((
                    LuaValue::Nil,
                    Some("bytecode chunks are forbidden in client sandbox".to_string()),
                ));
            }
            let chunk_name = name.unwrap_or_else(|| "=(client_sandbox)".to_string());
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
    globals.raw_set("loadstring", safe_loadstring)?;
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

/// Converts a Lua value back to `serde_json::Value` (detecting 1-indexed sequential arrays),
/// rejecting cyclic tables and excessive nesting depth (`F-036`) without exhausting the Rust stack.
pub(crate) fn lua_to_json(val: LuaValue) -> Result<JsonValue, RlError> {
    let mut active_tables = HashSet::new();
    lua_to_json_inner(val, 0, &mut active_tables)
}

fn lua_to_json_inner(
    val: LuaValue,
    depth: usize,
    active_tables: &mut HashSet<usize>,
) -> Result<JsonValue, RlError> {
    match val {
        LuaValue::Nil => Ok(JsonValue::Null),
        LuaValue::Boolean(b) => Ok(JsonValue::Bool(b)),
        LuaValue::Integer(i) => Ok(JsonValue::from(i)),
        LuaValue::Number(n) => Ok(serde_json::Number::from_f64(n)
            .map(JsonValue::Number)
            .unwrap_or(JsonValue::Null)),
        LuaValue::String(s) => Ok(JsonValue::String(s.to_str()?.to_string())),
        LuaValue::Table(tbl) => {
            if depth >= MAX_LUA_JSON_DEPTH {
                return Err(RlError::Lua(format!(
                    "Lua table nesting exceeded max depth {MAX_LUA_JSON_DEPTH}"
                )));
            }
            let ptr = tbl.to_pointer() as usize;
            if !active_tables.insert(ptr) {
                return Err(RlError::Lua(
                    "cyclic Lua table cannot be converted to JSON".to_owned(),
                ));
            }

            let res = (|| -> Result<JsonValue, RlError> {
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
                        arr.push(lua_to_json_inner(tbl.raw_get(i)?, depth + 1, active_tables)?);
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
                        map.insert(key_str, lua_to_json_inner(v, depth + 1, active_tables)?);
                    }
                    Ok(JsonValue::Object(map))
                }
            })();

            active_tables.remove(&ptr);
            res
        }
        _ => Ok(JsonValue::Null),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f036_lua_to_json_rejects_direct_and_indirect_cycles_and_excess_depth() {
        let lua = create_isolated_client_lua().unwrap();

        let self_cycle: LuaValue = lua
            .load("local t = { ok = 1 }; t.self = t; return t")
            .eval()
            .unwrap();
        let err = lua_to_json(self_cycle).unwrap_err();
        assert!(
            matches!(err, RlError::Lua(ref m) if m.contains("cyclic")),
            "expected cyclic table error, got {err:?}"
        );

        let indirect_cycle: LuaValue = lua
            .load("local a, b = {}, {}; a.b = b; b.a = a; return { root = a }")
            .eval()
            .unwrap();
        let err = lua_to_json(indirect_cycle).unwrap_err();
        assert!(
            matches!(err, RlError::Lua(ref m) if m.contains("cyclic")),
            "expected indirect cyclic table error, got {err:?}"
        );

        let deep: LuaValue = lua
            .load(
                r#"
                local t = { leaf = 1 }
                for i = 1, 70 do
                    t = { child = t }
                end
                return t
                "#,
            )
            .eval()
            .unwrap();
        let err = lua_to_json(deep).unwrap_err();
        assert!(
            matches!(err, RlError::Lua(ref m) if m.contains("max depth")),
            "expected max depth error, got {err:?}"
        );

        // Shared non-cyclic DAG subtables remain valid.
        let dag: LuaValue = lua
            .load("local shared = { x = 7 }; return { a = shared, b = shared }")
            .eval()
            .unwrap();
        let j = lua_to_json(dag).unwrap();
        assert_eq!(j["a"]["x"], 7);
        assert_eq!(j["b"]["x"], 7);
    }
}
