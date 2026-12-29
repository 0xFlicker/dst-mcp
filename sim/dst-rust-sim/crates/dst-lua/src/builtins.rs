use crate::error::LuaHostError;
use crate::host::HostState;
use crate::scripts_archive::{is_lua_bytecode, ScriptsArchive};
use dst_core::{anglediff_f32, klei_hash_bytes, klei_perlin, DeterministicRng};
use mlua::{ChunkMode, Function, Lua, MultiValue, Table, Value};
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

/// Converts a Lua floating-point number to DST's unsigned 32-bit bitwise operand.
#[inline]
fn lua_num_to_u32(v: f64) -> u32 {
    if !v.is_finite() {
        return 0;
    }
    (v.trunc() as i64) as u32
}

/// Installs all live-verified (`LIVE_DST_MEASUREMENTS.md` #17, `NATIVE_DEPS_AND_LUA.md` #18)
/// Klei Lua 5.1.4 builtins, shims, unsigned-32b `bit`, deterministic `math.random`,
/// `package.loaders` integration, and boot constants from Rust/C (passing `strict.lua`).
pub fn install_builtins(
    lua: &Lua,
    state: &Rc<RefCell<HostState>>,
    scripts: &Arc<ScriptsArchive>,
) -> Result<(), LuaHostError> {
    let globals = lua.globals();
    let start_instant = Instant::now();

    // 1. Lua 5.1 stdlib compatibility shims
    if let Ok(string_tbl) = globals.get::<Table>("string") {
        if let Ok(gmatch) = string_tbl.get::<Function>("gmatch") {
            string_tbl.set("gfind", gmatch)?;
        }
    }
    if let Ok(math_tbl) = globals.get::<Table>("math") {
        if let Ok(fmod) = math_tbl.get::<Function>("fmod") {
            math_tbl.set("mod", fmod)?;
        }
    }
    if let Ok(assert_fn) = globals.get::<Function>("assert") {
        globals.set("tracked_assert", assert_fn)?;
    }

    // 2. Restrict `os` to Klei's 4 sandboxed functions `{ clock, date, difftime, time }`
    install_sandboxed_os(lua, start_instant)?;

    // 3. Override `math.random` / `math.randomseed` with `dst_core::DeterministicRng`
    install_deterministic_random(lua, state)?;

    // 4. Unsigned 32-bit `_G.bit` (`band`, `bor`, `bxor`, `bnot`, `lshift`, `rshift`)
    // Live-verified #17: `bit.bnot(0) == 4294967295`, `bit.lshift(1, 31) == 2147483648`,
    // `bit.rshift(-1, 1) == 2147483647`, `bit.band(-1, 0xff) == 255`.
    // NEVER alias LuaJIT's signed `require("bit")` directly!
    install_unsigned_bit_lib(lua)?;

    // 5. `hash(s)` & `smallhash(s)` (identical 32-bit case-insensitive SDBM, live #17)
    let hash_fn = lua.create_function(|_, val: Value| -> mlua::Result<f64> {
        let h = match val {
            Value::Nil => 0u32,
            Value::String(s) => klei_hash_bytes(&s.as_bytes()),
            Value::Integer(i) => klei_hash_bytes(i.to_string().as_bytes()),
            Value::Number(n) => {
                if n.fract() == 0.0 && n.abs() < 9.0e15 {
                    klei_hash_bytes((n as i64).to_string().as_bytes())
                } else {
                    klei_hash_bytes(n.to_string().as_bytes())
                }
            }
            _ => {
                return Err(mlua::Error::runtime(
                    "hash/smallhash expects a string or number",
                ))
            }
        };
        Ok(h as f64)
    })?;
    globals.set("hash", hash_fn.clone())?;
    globals.set("smallhash", hash_fn)?;

    // 6. `toarray(...)` & `toarrayornil(...)` (live #17: no `.n` field, preallocated array capacity
    // so `#toarray(1, nil, 3) == 3` and `#toarrayornil(nil, 20) == 2`; `toarrayornil` returns
    // `nil` iff 0 args or ALL args are `nil`).
    globals.set(
        "toarray",
        lua.create_function(|lua, args: MultiValue| -> mlua::Result<Table> {
            let n = args.len();
            let tbl = lua.create_table_with_capacity(n, 0)?;
            for (idx, v) in args.into_iter().enumerate() {
                if !matches!(v, Value::Nil) {
                    tbl.raw_set(idx + 1, v)?;
                }
            }
            Ok(tbl)
        })?,
    )?;

    globals.set(
        "toarrayornil",
        lua.create_function(|lua, args: MultiValue| -> mlua::Result<Value> {
            let n = args.len();
            if n == 0 {
                return Ok(Value::Nil);
            }
            let mut any_non_nil = false;
            for v in args.iter() {
                if !matches!(v, Value::Nil) {
                    any_non_nil = true;
                    break;
                }
            }
            if !any_non_nil {
                return Ok(Value::Nil);
            }
            let tbl = lua.create_table_with_capacity(n, 0)?;
            for (idx, v) in args.into_iter().enumerate() {
                if !matches!(v, Value::Nil) {
                    tbl.raw_set(idx + 1, v)?;
                }
            }
            Ok(Value::Table(tbl))
        })?,
    )?;

    // 7. `anglediff(a, b)` & `perlin(x, y, z)` (live #17)
    globals.set(
        "anglediff",
        lua.create_function(|_, (a, b): (f64, f64)| Ok(anglediff_f32(a as f32, b as f32) as f64))?,
    )?;
    globals.set(
        "perlin",
        lua.create_function(|_, (x, y, z): (f64, f64, f64)| Ok(klei_perlin(x, y, z)))?,
    )?;

    // 8. `stringidsorter(a, b)` (deterministic byte-order comparator)
    globals.set(
        "stringidsorter",
        lua.create_function(|_, (a, b): (mlua::String, mlua::String)| {
            Ok(a.as_bytes().as_ref() < b.as_bytes().as_ref())
        })?,
    )?;

    // 9. `walltime()`
    globals.set(
        "walltime",
        lua.create_function(move |_, ()| Ok(start_instant.elapsed().as_secs_f64()))?,
    )?;

    // 10. `createTable(narr, nrec)`
    globals.set(
        "createTable",
        lua.create_function(|lua, (narr, nrec): (Option<usize>, Option<usize>)| {
            lua.create_table_with_capacity(narr.unwrap_or(0), nrec.unwrap_or(0))
        })?,
    )?;

    // 11. UTF-8 helpers (`utf8char`, `utf8strlen`, `utf8substr`, `utf8strtoupper`, `utf8strtolower`)
    install_utf8_builtins(lua)?;

    // 12. `string_search_subwords(haystack, needle)`
    globals.set(
        "string_search_subwords",
        lua.create_function(|_, (haystack, needle): (String, String)| {
            let hay = haystack.to_lowercase();
            let ok = needle
                .to_lowercase()
                .split_whitespace()
                .all(|w| hay.contains(w));
            Ok(ok)
        })?,
    )?;

    // 13. `kleiloadlua`, `kleifileexists`, `loadfile`, `kleiregistermods`, `requireeventfile`, `VisitURL`
    install_script_loaders(lua, scripts)?;

    // 14. `RunInSandboxSafe(untrusted_code, ...)` (runs Lua string in isolated empty env)
    globals.set(
        "RunInSandboxSafe",
        lua.create_function(|lua, code: mlua::String| -> mlua::Result<MultiValue> {
            let bytes = code.as_bytes();
            if is_lua_bytecode(&bytes) {
                return Err(mlua::Error::runtime(
                    "RunInSandboxSafe refuses precompiled bytecode",
                ));
            }
            let env = lua.create_table()?;
            let chunk = lua
                .load(bytes.as_ref())
                .set_name("=sandbox")
                .set_mode(ChunkMode::Text)
                .set_environment(env);
            chunk.eval::<MultiValue>()
        })?,
    )?;

    // 15. Boot globals & constants (registered from Rust/C so `strict.lua` accepts them)
    globals.set("PLATFORM", "LINUX_STEAM")?;
    globals.set("DIST_PLATFORM", "STEAM")?;
    globals.set("CONFIGURATION", "PRODUCTION")?;
    globals.set("BRANCH", "release")?;
    globals.set("APP_VERSION", "768999")?;
    globals.set("APP_ARCHITECTURE", "x64")?;
    globals.set("APP_OS_ARCHITECTURE", std::env::consts::ARCH)?;
    globals.set("APP_BUILD_DATE", "731")?;
    globals.set("APP_BUILD_TIME", "18:02:47")?;
    globals.set("MODS_ENABLED", false)?;
    globals.set("MODS_ROOT", "")?;
    globals.set("CONSOLE_ENABLED", true)?;
    globals.set("APP_REGION", "")?;
    globals.set("IS_STEAM_DECK", false)?;
    globals.set("PRINT_TEXTURE_INFO", false)?;
    globals.set("RUN_GLOBAL_INIT", false)?;
    globals.set("CWD", "")?;
    globals.set("json_settings", "{}")?;
    globals.set("Ents", lua.create_table()?)?;
    globals.set("NumEnts", 0i64)?;
    globals.set("UpdatingEnts", lua.create_table()?)?;
    globals.set("NewUpdatingEnts", lua.create_table()?)?;
    globals.set("StaticUpdatingEnts", lua.create_table()?)?;
    globals.set("NewStaticUpdatingEnts", lua.create_table()?)?;
    globals.set("WallUpdatingEnts", lua.create_table()?)?;
    globals.set("NewWallUpdatingEnts", lua.create_table()?)?;
    globals.set("StopUpdatingComponents", lua.create_table()?)?;
    globals.set("AwakeEnts", lua.create_table()?)?;
    globals.set("PhysicsCollisionCallbacks", lua.create_table()?)?;

    if let Ok(debug_tbl) = globals.get::<Table>("debug") {
        if let Ok(tb) = debug_tbl.get::<Function>("traceback") {
            globals.set("_TRACEBACK", tb)?;
        }
    }

    Ok(())
}

fn install_sandboxed_os(lua: &Lua, start_instant: Instant) -> mlua::Result<()> {
    let globals = lua.globals();
    let old_os = globals.get::<Table>("os").ok();
    let new_os = lua.create_table()?;

    new_os.set(
        "clock",
        lua.create_function(move |_, ()| Ok(start_instant.elapsed().as_secs_f64()))?,
    )?;
    if let Some(os) = old_os {
        for key in ["date", "difftime", "time"] {
            if let Ok(val) = os.get::<Value>(key) {
                new_os.set(key, val)?;
            }
        }
    }
    globals.set("os", new_os)?;
    Ok(())
}

fn install_deterministic_random(lua: &Lua, state: &Rc<RefCell<HostState>>) -> mlua::Result<()> {
    let math_tbl: Table = lua.globals().get("math")?;

    let state_rand = Rc::clone(state);
    math_tbl.set(
        "random",
        lua.create_function(move |_, args: MultiValue| -> mlua::Result<Value> {
            let mut st = state_rand.borrow_mut();
            match args.len() {
                0 => Ok(Value::Number(st.rng.next_f64())),
                1 => {
                    let u = match &args[0] {
                        Value::Integer(i) => *i,
                        Value::Number(n) => *n as i64,
                        _ => {
                            return Err(mlua::Error::runtime(
                                "bad argument #1 to 'random' (number expected)",
                            ))
                        }
                    };
                    if u < 1 {
                        return Err(mlua::Error::runtime(
                            "bad argument #1 to 'random' (interval is empty)",
                        ));
                    }
                    Ok(Value::Number(st.rng.range_i64(1, u) as f64))
                }
                2 => {
                    let l = match &args[0] {
                        Value::Integer(i) => *i,
                        Value::Number(n) => *n as i64,
                        _ => {
                            return Err(mlua::Error::runtime(
                                "bad argument #1 to 'random' (number expected)",
                            ))
                        }
                    };
                    let u = match &args[1] {
                        Value::Integer(i) => *i,
                        Value::Number(n) => *n as i64,
                        _ => {
                            return Err(mlua::Error::runtime(
                                "bad argument #2 to 'random' (number expected)",
                            ))
                        }
                    };
                    if l > u {
                        return Err(mlua::Error::runtime(
                            "bad argument #2 to 'random' (interval is empty)",
                        ));
                    }
                    Ok(Value::Number(st.rng.range_i64(l, u) as f64))
                }
                _ => Err(mlua::Error::runtime("wrong number of arguments to 'random'")),
            }
        })?,
    )?;

    let state_seed = Rc::clone(state);
    math_tbl.set(
        "randomseed",
        lua.create_function(move |_, seed: f64| -> mlua::Result<()> {
            let s = if seed.is_finite() {
                (seed as i64) as u64
            } else {
                0
            };
            state_seed.borrow_mut().rng = DeterministicRng::seed_from_u64(s);
            Ok(())
        })?,
    )?;

    Ok(())
}

fn install_unsigned_bit_lib(lua: &Lua) -> mlua::Result<()> {
    let bit_tbl = lua.create_table()?;

    // Under LuaJIT we can wrap the built-in `bit` library in pure Lua with unsigned 32-bit
    // normalization so hot bitwise calls JIT-compile to ~2 machine instructions with zero FFI!
    #[cfg(feature = "luajit")]
    {
        let installed: bool = lua
            .load(
                r#"
                local ok, ljbit = pcall(require, "bit")
                if not ok or type(ljbit) ~= "table" then return false end
                local function u32(x)
                    if x < 0 then return x + 4294967296 end
                    return x
                end
                local b = {
                    band   = function(...) return u32(ljbit.band(...)) end,
                    bor    = function(...) return u32(ljbit.bor(...)) end,
                    bxor   = function(...) return u32(ljbit.bxor(...)) end,
                    bnot   = function(a) return u32(ljbit.bnot(a)) end,
                    lshift = function(a, n) return u32(ljbit.lshift(a, n)) end,
                    rshift = function(a, n) return u32(ljbit.rshift(a, n)) end,
                }
                _G.bit = b
                return true
                "#,
            )
            .eval()?;
        if installed {
            return Ok(());
        }
    }

    // Fallback & `--features lua51`: direct Rust unsigned-32-bit closures matching `#17` bit-for-bit.
    bit_tbl.set(
        "band",
        lua.create_function(|_, args: MultiValue| -> mlua::Result<f64> {
            let mut acc = u32::MAX;
            for v in args {
                acc &= lua_num_to_u32(val_to_f64(&v)?);
            }
            Ok(acc as f64)
        })?,
    )?;
    bit_tbl.set(
        "bor",
        lua.create_function(|_, args: MultiValue| -> mlua::Result<f64> {
            let mut acc = 0u32;
            for v in args {
                acc |= lua_num_to_u32(val_to_f64(&v)?);
            }
            Ok(acc as f64)
        })?,
    )?;
    bit_tbl.set(
        "bxor",
        lua.create_function(|_, args: MultiValue| -> mlua::Result<f64> {
            let mut acc = 0u32;
            for v in args {
                acc ^= lua_num_to_u32(val_to_f64(&v)?);
            }
            Ok(acc as f64)
        })?,
    )?;
    bit_tbl.set(
        "bnot",
        lua.create_function(|_, a: f64| Ok((!lua_num_to_u32(a)) as f64))?,
    )?;
    bit_tbl.set(
        "lshift",
        lua.create_function(|_, (a, n): (f64, f64)| {
            Ok((lua_num_to_u32(a).wrapping_shl(lua_num_to_u32(n) & 31)) as f64)
        })?,
    )?;
    bit_tbl.set(
        "rshift",
        lua.create_function(|_, (a, n): (f64, f64)| {
            Ok((lua_num_to_u32(a).wrapping_shr(lua_num_to_u32(n) & 31)) as f64)
        })?,
    )?;

    lua.globals().set("bit", bit_tbl)?;
    Ok(())
}

fn val_to_f64(v: &Value) -> mlua::Result<f64> {
    match v {
        Value::Integer(i) => Ok(*i as f64),
        Value::Number(n) => Ok(*n),
        _ => Err(mlua::Error::runtime("bit operation expects numeric arguments")),
    }
}

fn install_utf8_builtins(lua: &Lua) -> mlua::Result<()> {
    let globals = lua.globals();

    globals.set(
        "utf8char",
        lua.create_function(|_, args: MultiValue| -> mlua::Result<String> {
            let mut out = String::new();
            for v in args {
                let code = val_to_f64(&v)? as u32;
                if let Some(ch) = char::from_u32(code) {
                    out.push(ch);
                }
            }
            Ok(out)
        })?,
    )?;

    globals.set(
        "utf8strlen",
        lua.create_function(|_, s: String| Ok(s.chars().count() as i64))?,
    )?;

    globals.set(
        "utf8substr",
        lua.create_function(|_, (s, start, len): (String, i64, Option<i64>)| {
            let chars: Vec<char> = s.chars().collect();
            let total = chars.len() as i64;
            if total == 0 {
                return Ok(String::new());
            }
            let s_idx = if start < 0 {
                (total + start).max(0) as usize
            } else {
                (start - 1).max(0) as usize
            };
            if s_idx >= chars.len() {
                return Ok(String::new());
            }
            let out: String = match len {
                Some(l) if l <= 0 => String::new(),
                Some(l) => chars[s_idx..].iter().take(l as usize).collect(),
                None => chars[s_idx..].iter().collect(),
            };
            Ok(out)
        })?,
    )?;

    globals.set(
        "utf8strtoupper",
        lua.create_function(|_, s: String| Ok(s.to_uppercase()))?,
    )?;
    globals.set(
        "utf8strtolower",
        lua.create_function(|_, s: String| Ok(s.to_lowercase()))?,
    )?;

    Ok(())
}

fn install_script_loaders(lua: &Lua, scripts: &Arc<ScriptsArchive>) -> mlua::Result<()> {
    let globals = lua.globals();

    // `kleifileexists(path, manifest?, modpath?)`
    // Strictly validates `.lua` files against `ScriptsArchive`, while accepting headless-omitted
    // visual/audio asset probes (`.tex`/`.xml`/`.ksh`/`.fnt`/`.fsb`/`.fev`) so `tiledefs.lua`
    // and prefab asset checks boot cleanly without mounting texture bundles.
    let arc_exists = Arc::clone(scripts);
    globals.set(
        "kleifileexists",
        lua.create_function(
            move |_, (path, _manifest, alt_path): (String, Option<Value>, Option<String>)| {
                let is_visual_asset = |p: &str| {
                    let low = p.to_ascii_lowercase();
                    low.ends_with(".tex")
                        || low.ends_with(".xml")
                        || low.ends_with(".ksh")
                        || low.ends_with(".fnt")
                        || low.ends_with(".fev")
                        || low.ends_with(".fsb")
                };
                let found = arc_exists.exists(&path)
                    || alt_path.as_deref().is_some_and(|p| arc_exists.exists(p))
                    || is_visual_asset(&path)
                    || alt_path.as_deref().is_some_and(is_visual_asset);
                Ok(found)
            },
        )?,
    )?;

    // `kleiloadlua(path, manifest?, modpath?)` -> returns compiled chunk fn OR error string (DST convention)
    let arc_load = Arc::clone(scripts);
    globals.set(
        "kleiloadlua",
        lua.create_function(
            move |lua, (path, _manifest, alt_path): (String, Option<Value>, Option<String>)| -> mlua::Result<Value> {
                let resolved = arc_load
                    .load_lua_bytes(&path)
                    .or_else(|e| match &alt_path {
                        Some(p) if matches!(e, LuaHostError::ScriptNotFound { .. }) => {
                            arc_load.load_lua_bytes(p)
                        }
                        _ => Err(e),
                    });

                match resolved {
                    Ok((canon, bytes)) => {
                        let chunk_name = format!("@{canon}");
                        let func = lua
                            .load(bytes)
                            .set_name(&chunk_name)
                            .set_mode(ChunkMode::Text)
                            .into_function()?;
                        Ok(Value::Function(func))
                    }
                    Err(LuaHostError::UnsupportedBytecode { path }) => {
                        Err(mlua::Error::runtime(format!(
                            "unsupported precompiled bytecode: {path}"
                        )))
                    }
                    Err(LuaHostError::ScriptNotFound { path }) => {
                        Ok(Value::String(lua.create_string(format!(
                            "Could not load {path}: not found in scripts archive"
                        ))?))
                    }
                    Err(e) => Err(mlua::Error::runtime(e.to_string())),
                }
            },
        )?,
    )?;

    // Override global `loadfile(filename)` so `LoadPrefabFile` and `dlcsupport.lua` read from ScriptsArchive
    let arc_loadfile = Arc::clone(scripts);
    globals.set(
        "loadfile",
        lua.create_function(move |lua, path: String| -> mlua::Result<(Value, Value)> {
            match arc_loadfile.load_lua_bytes(&path) {
                Ok((canon, bytes)) => {
                    let chunk_name = format!("@{canon}");
                    let func = lua
                        .load(bytes)
                        .set_name(&chunk_name)
                        .set_mode(ChunkMode::Text)
                        .into_function()?;
                    Ok((Value::Function(func), Value::Nil))
                }
                Err(e) => Ok((Value::Nil, Value::String(lua.create_string(e.to_string())?))),
            }
        })?,
    )?;

    // Install custom in-memory `ScriptsArchive` searcher into `package.loaders` (Lua 5.1)
    let arc_req = Arc::clone(scripts);
    let archive_loader = lua.create_function(move |lua, modname: String| -> mlua::Result<Value> {
        match arc_req.resolve_module(&modname) {
            Ok(Some((canon, bytes))) => {
                let chunk_name = format!("@{canon}");
                let func = lua
                    .load(bytes)
                    .set_name(&chunk_name)
                    .set_mode(ChunkMode::Text)
                    .into_function()?;
                Ok(Value::Function(func))
            }
            Ok(None) => Ok(Value::String(lua.create_string(format!(
                "\n\tno module '{modname}' in in-memory scripts.zip"
            ))?)),
            Err(e) => Err(mlua::Error::runtime(e.to_string())),
        }
    })?;

    let package: Table = globals.get("package")?;
    // Mirror `scripts/main.lua:3-4`: `util.lua:609` (`softresolvefilepath_internal`) expects `package.assetpath`.
    let assetpath = lua.create_table_with_capacity(1, 0)?;
    let root_entry = lua.create_table()?;
    root_entry.raw_set("path", "")?;
    assetpath.raw_set(1, root_entry)?;
    package.set("assetpath", assetpath)?;

    let loaders: Table = package.get("loaders")?;
    // Shift existing loaders at 2.. up by 1 and place our in-memory loader at slot 2 (right after preload)
    let existing_len = loaders.raw_len();
    for i in (2..=existing_len).rev() {
        let v: Value = loaders.raw_get(i)?;
        loaders.raw_set(i + 1, v)?;
    }
    loaders.raw_set(2, archive_loader)?;

    // Minor host stubs
    globals.set("VisitURL", lua.create_function(|_, _: MultiValue| Ok(()))?)?;
    globals.set(
        "kleiregistermods",
        lua.create_function(|_, _: MultiValue| Ok(()))?,
    )?;
    globals.set(
        "requireeventfile",
        lua.create_function(|lua, path: String| -> mlua::Result<Table> {
            let _ = path;
            lua.create_table()
        })?,
    )?;

    Ok(())
}
