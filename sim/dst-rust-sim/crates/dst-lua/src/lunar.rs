use mlua::{AnyUserData, Function, Lua, Table, UserData, Value};

/// Zero-unsafe Klei `Lunar<T>` binding helper (`ARCHITECTURE_SPEC.md` §3.3).
///
/// `T` MUST implement `UserData::add_methods` ONLY (no `add_fields`), which causes `mlua` to
/// construct a mutable Lua table as `metatable.__index`. Exporting that exact table to
/// `_G[class_name]` replicates Klei's C++ `Lunar<T>::Register` layout:
///
/// 1. `scripts/entityscript.lua:172` can capture `Entity.AddNetwork` and overwrite `Entity:AddNetwork`.
/// 2. `scripts/components/map.lua:3` can capture `Map.SetTile` and inject all 110 Lua `Map:*` methods.
/// 3. High-frequency non-gameplay methods (`lua_noops`) are installed directly as pure-Lua empty
///    functions on `_G[class_name]` so LuaJIT inlines and eliminates them to 0 instructions!
pub fn export_lunar_class<T: UserData + 'static>(
    lua: &Lua,
    class_name: &str,
    sample: T,
    lua_noops: &[&str],
) -> mlua::Result<Table> {
    let ud = lua.create_userdata(sample)?;
    let mt = ud
        .metatable()
        .map_err(|e| mlua::Error::runtime(format!("Lunar class `{class_name}` missing metatable: {e}")))?;
    let index_tbl: Table = mt.get("__index").map_err(|e| {
        mlua::Error::runtime(format!(
            "Lunar class `{class_name}` metatable.__index must be a mutable Table (do not implement add_fields on T): {e}"
        ))
    })?;

    install_lua_noops(lua, &index_tbl, lua_noops)?;
    // Expose `{ __index = index_tbl }` as `__metatable` so DST scripts calling
    // `getmetatable(TileGroupManager).__index` (`scripts/tilegroups.lua:1`) receive the exact
    // mutable class method table instead of `mlua`'s default `false` sentinel (while keeping
    // `mlua`'s internal `__gc` metatable protected).
    lua.load(
        "local ud, idx = ...; local mt = debug.getmetatable(ud); if mt then mt.__metatable = { __index = idx } end",
    )
    .call::<()>((ud, index_tbl.clone()))?;
    lua.globals().set(class_name, index_tbl.clone())?;
    Ok(index_tbl)
}

/// Registers a `Lunar<T>` singleton class, exporting both `_G[class_name]` (method table) and
/// `_G[global_name]` (the live singleton userdata instance).
pub fn export_lunar_singleton<T: UserData + 'static>(
    lua: &Lua,
    class_name: &str,
    global_name: &str,
    singleton: T,
    lua_noops: &[&str],
) -> mlua::Result<(Table, AnyUserData)> {
    let ud = lua.create_userdata(singleton)?;
    let mt = ud.metatable()?;
    let index_tbl: Table = mt.get("__index")?;
    install_lua_noops(lua, &index_tbl, lua_noops)?;
    lua.load(
        "local ud, idx = ...; local mt = debug.getmetatable(ud); if mt then mt.__metatable = { __index = idx } end",
    )
    .call::<()>((ud.clone(), index_tbl.clone()))?;
    lua.globals().set(class_name, index_tbl.clone())?;
    lua.globals().set(global_name, ud.clone())?;
    Ok((index_tbl, ud))
}

/// Installs pure-Lua `function() end` no-op methods onto `class_table` for zero-FFI JIT inlining.
pub fn install_lua_noops(lua: &Lua, class_table: &Table, names: &[&str]) -> mlua::Result<()> {
    if names.is_empty() {
        return Ok(());
    }
    let noop: Function = lua.load("return function() end").eval()?;
    for &name in names {
        class_table.raw_set(name, noop.clone())?;
    }
    Ok(())
}

/// Installs pure-Lua constant-return stubs onto `class_table` (zero-FFI JIT-inlineable).
pub fn install_lua_const_stubs(
    lua: &Lua,
    class_table: &Table,
    names: &[&str],
    lua_expr: &str,
) -> mlua::Result<()> {
    if names.is_empty() {
        return Ok(());
    }
    let stub: Function = lua.load(format!("return function() return {lua_expr} end")).eval()?;
    for &name in names {
        class_table.raw_set(name, stub.clone())?;
    }
    Ok(())
}

/// Assigns `Ents[guid][field] = value` when `Ents` and `Ents[guid]` exist as Lua tables.
///
/// Mirrors DST's native `Entity:Add<Component>()` behavior where calling `inst.entity:AddTransform()`
/// both attaches `inst.Transform` on the `EntityScript` in `Ents[guid]` and returns the userdata.
pub fn bind_component_on_ents(
    lua: &Lua,
    guid: u32,
    field: &str,
    value: Value,
) -> mlua::Result<()> {
    let globals = lua.globals();
    if let Ok(ents) = globals.raw_get::<Table>("Ents") {
        if let Ok(inst) = ents.raw_get::<Table>(guid) {
            inst.raw_set(field, value)?;
        }
    }
    Ok(())
}
