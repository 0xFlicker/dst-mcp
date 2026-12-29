//! Stage 2 crate stub — owned by `builder-lua`.
//! See `docs/research/ARCHITECTURE_SPEC.md` §3 & §5.5 and `docs/research/NATIVE_DEPS_AND_LUA.md`.

#[cfg(test)]
mod vm_smoke_tests {
    /// Stage 0 smoke test proving our patched LuaJIT 2.1 (`LJ_MAX_UPVAL=120`) or
    /// patched Lua 5.1.5 (`LUAI_MAXUPVALUES=160`) builds and executes >60-upvalue closures cleanly.
    #[test]
    fn patched_vm_accepts_over_60_upvalues() {
        let lua = mlua::Lua::new();
        let mut src = String::new();
        for i in 1..=100 {
            src.push_str(&format!("local u{i} = {i}\n"));
        }
        src.push_str("local function f() return 0");
        for i in 1..=100 {
            src.push_str(&format!(" + u{i}"));
        }
        src.push_str(" end\nreturn f()");
        let sum: i64 = lua.load(&src).eval().expect("100-upvalue closure must compile");
        assert_eq!(sum, 5050);
    }
}
