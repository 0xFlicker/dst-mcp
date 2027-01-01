//! Embedded DST Lua host (`mlua 0.10.5` with patched LuaJIT 2.1 `LJ_MAX_UPVAL=120` default or
//! optional `--features lua51` PUC Lua 5.1.5 `LUAI_MAXUPVALUES=160`), in-memory raw-byte
//! `scripts.zip` loader, live-verified Klei builtins (`LIVE_DST_MEASUREMENTS.md` #17), all 15
//! `net_*` network variable types, and zero-unsafe `Lunar<T>` native class bindings wired to
//! `dst-anim`, `dst-physics`, and `dst-world`.

pub mod builtins;
pub mod entity_store;
pub mod error;
pub mod host;
pub mod lunar;
pub mod netvars;
pub mod proxies;
pub mod scripts_archive;

pub use dst_world::ShardKind;
pub use entity_store::{EntityRecord, EntityStore, TransformFacingModel};
pub use error::LuaHostError;
pub use host::{BootProfile, ClientUserRecord, DstLuaHost, HostState, NetConfig};
pub use lunar::{export_lunar_class, export_lunar_singleton, install_lua_noops};
pub use netvars::{NetVarHandle, NetVarId, NetVarKind, NetVarStore, NetVarValue};
pub use scripts_archive::{is_lua_bytecode, normalize_path, ScriptsArchive};

#[cfg(test)]
mod tests {
    use super::*;
    use dst_core::{LUA_FRAMES_F64, TICK_DT_F32, TICK_DT_F64};
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::time::Instant;

    fn local_scripts_zip() -> Option<PathBuf> {
        if let Ok(p) = std::env::var("DST_SCRIPTS_ZIP") {
            let pb = PathBuf::from(p);
            if pb.exists() {
                return Some(pb);
            }
        }
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        for rel in [
            "../../.local/scripts.zip",
            "../../../../.local/scripts.zip",
            "../../../dst-mcp/.local/scripts.zip",
        ] {
            let candidate = manifest_dir.join(rel);
            if candidate.exists() {
                return Some(candidate);
            }
        }
        None
    }

    fn bare_host() -> DstLuaHost {
        DstLuaHost::new(
            Arc::new(ScriptsArchive::empty()),
            HostState::new(12345, ShardKind::Surface),
        )
        .expect("bare DstLuaHost init")
    }

    #[test]
    fn patched_vm_accepts_over_60_upvalues() {
        let host = bare_host();
        let mut src = String::new();
        for i in 1..=100 {
            src.push_str(&format!("local u{i} = {i}\n"));
        }
        src.push_str("local function f() return 0");
        for i in 1..=100 {
            src.push_str(&format!(" + u{i}"));
        }
        src.push_str(" end\nreturn f()");
        let sum: i64 = host
            .lua()
            .load(&src)
            .eval()
            .expect("100-upvalue closure must compile");
        assert_eq!(sum, 5050);
    }

    /// Verifies EVERY live `#17` builtin vector (`GetTickTime`, unsigned 32-bit `bit`, `hash`/`smallhash`,
    /// `toarray`/`toarrayornil`, `anglediff`, `perlin`, `string.gfind`, `math.mod`, `os` sandbox, `math.random`).
    #[test]
    fn live_build_768999_builtin_vectors_exact() {
        let host = bare_host();
        let lua = host.lua();

        // 1. Clock precision: GetTickTime() == f32(1/30) > FRAMES
        let tt: f64 = lua.load("return TheSim:GetTickTime()").eval().unwrap();
        assert_eq!(tt.to_bits(), TICK_DT_F64.to_bits());
        assert!(LUA_FRAMES_F64 < tt);
        let sleep_k14: i64 = lua
            .load("local FRAMES = 1/30; return math.floor(0 + (14 * FRAMES) / TheSim:GetTickTime()) + 1")
            .eval()
            .unwrap();
        assert_eq!(sleep_k14, 14);

        // 2. Unsigned 32-bit `bit` (live #17: NOT signed LuaJIT!)
        let (bnot0, lsh31, rsh_m1, band_m1, bor_v, bxor_v): (f64, f64, f64, f64, f64, f64) = lua
            .load(
                "return bit.bnot(0), bit.lshift(1, 31), bit.rshift(-1, 1), bit.band(-1, 0xff), bit.bor(1, 2, 4), bit.bxor(0xff, 0x0f)",
            )
            .eval()
            .unwrap();
        assert_eq!(bnot0, 4294967295.0);
        assert_eq!(lsh31, 2147483648.0);
        assert_eq!(rsh_m1, 2147483647.0);
        assert_eq!(band_m1, 255.0);
        assert_eq!(bor_v, 7.0);
        assert_eq!(bxor_v, 240.0);

        // 3. `hash` == `smallhash` (case-insensitive SDBM, live #17)
        let hashes: Vec<u32> = lua
            .load(
                r#"
                return {
                    hash(""), hash("a"), hash("axe"), smallhash("axe"),
                    hash("abc"), hash("ABC"), hash("wilson"), smallhash("WILSON"),
                    hash("minotaur"), hash("rook"), hash("attack"), hash("jump_atk_loop")
                }
                "#,
            )
            .eval()
            .unwrap();
        assert_eq!(
            hashes,
            vec![
                0, 97, 809237966, 809237966, 807794786, 807794786, 75779832, 75779832, 2248347495,
                4011903417, 1932096648, 1877756252
            ]
        );

        // 4. `toarray` & `toarrayornil` (exact `#t`, `t.n == nil`, sparse holes, nil-collapse)
        let ok_arr: bool = lua
            .load(
                r#"
                local a0 = toarray()
                assert(type(a0) == "table" and #a0 == 0 and a0.n == nil)
                local a3 = toarray(1, nil, 3)
                assert(a3[1] == 1 and a3[2] == nil and a3[3] == 3 and #a3 == 3 and a3.n == nil)

                assert(toarrayornil() == nil)
                assert(toarrayornil(nil) == nil)
                assert(toarrayornil(nil, nil) == nil)

                local af = toarrayornil(false)
                assert(type(af) == "table" and af[1] == false and #af == 1 and af.n == nil)

                local an3 = toarrayornil(1, nil, 3)
                assert(an3[1] == 1 and an3[2] == nil and an3[3] == 3 and #an3 == 3 and an3.n == nil)

                local an2 = toarrayornil(nil, 20)
                assert(an2[1] == nil and an2[2] == 20 and #an2 == 2 and an2.n == nil)
                return true
                "#,
            )
            .eval()
            .unwrap();
        assert!(ok_arr);

        // 5. `anglediff` (live #17 f32 signed `a - b` in (-180, 180])
        let (ad1, ad2, ad3, ad4, ad5): (f64, f64, f64, f64, f64) = lua
            .load(
                "return anglediff(0, 90), anglediff(90, 0), anglediff(350, 10), anglediff(10, 350), anglediff(0, 180)",
            )
            .eval()
            .unwrap();
        assert!((ad1 - (-90.0)).abs() < 1e-4);
        assert!((ad2 - 90.0).abs() < 1e-4);
        assert!((ad3 - (-20.0)).abs() < 1e-4);
        assert!((ad4 - 20.0).abs() < 1e-4);
        assert!((ad5 - 180.0).abs() < 1e-4);

        // 6. `perlin` (live #17)
        let (p0, p1, p2): (f64, f64, f64) = lua
            .load("return perlin(0,0,0), perlin(0.1,0.2,0.3), perlin(1.5,2.5,3.5)")
            .eval()
            .unwrap();
        assert!((p0 - 0.5).abs() < 1e-9);
        assert!((p1 - 0.6756146244).abs() < 1e-7);
        assert!((p2 - 0.5625).abs() < 1e-9);

        // 7. `string.gfind`, `math.mod`, `os` sandbox (only 4 keys), deterministic `math.random`
        let ok_std: bool = lua
            .load(
                r#"
                local words = {}
                for w in string.gfind("foo_bar baz", "[%w_]+") do words[#words+1] = w end
                assert(#words == 2 and words[1] == "foo_bar" and words[2] == "baz")
                assert(math.mod(7, 4) == 3)
                assert(os.execute == nil and os.remove == nil and os.exit == nil)
                assert(type(os.clock) == "function" and type(os.time) == "function")
                assert(tracked_assert(true) == true)
                math.randomseed(42)
                local r1, r2 = math.random(), math.random(1, 100)
                math.randomseed(42)
                assert(math.random() == r1 and math.random(1, 100) == r2)
                return true
                "#,
            )
            .eval()
            .unwrap();
        assert!(ok_std);
    }

    #[test]
    fn lunar_mutable_class_table_and_entity_add_binding() {
        let host = bare_host();
        let lua = host.lua();

        let ok: bool = lua
            .load(
                r#"
                -- Verify Entity.AddNetwork can be captured & wrapped exactly like entityscript.lua:172
                local orig_add_net = Entity.AddNetwork
                assert(type(orig_add_net) == "function")
                local wrapped_called = 0
                function Entity:AddNetwork()
                    wrapped_called = wrapped_called + 1
                    return orig_add_net(self)
                end

                local e = TheSim:CreateEntity()
                local guid = e:GetGUID()
                local inst = { entity = e, GUID = guid }
                Ents[guid] = inst

                e:AddTransform()
                assert(inst.Transform ~= nil)
                inst.Transform:SetPosition(3.5, 1.0, -4.25)
                local x, y, z = inst.Transform:GetWorldPosition()
                assert(math.abs(x - 3.5) < 1e-5 and math.abs(y - 1.0) < 1e-5 and math.abs(z + 4.25) < 1e-5)

                e:AddNetwork()
                assert(wrapped_called == 1 and inst.Network ~= nil)

                -- Case-insensitive tags + 3D FindEntities
                e:AddTag("Monster")
                assert(e:HasTag("monster") and e:HasTag("MONSTER"))
                local hits = TheSim:FindEntities(3.5, 1.0, -4.25, 1.0, {"monster"}, {}, {})
                assert(#hits == 1 and hits[1] == inst)
                local miss_y = TheSim:FindEntities(3.5, 20.0, -4.25, 10.0, {"monster"})
                assert(#miss_y == 0)

                -- Verify Map mutable class table allows Lua method injection (like components/map.lua)
                function Map:CustomLuaMethod() return 777 end
                local m = e:AddMap()
                assert(m:CustomLuaMethod() == 777 and inst.Map:CustomLuaMethod() == 777)

                return true
                "#,
            )
            .eval()
            .unwrap();
        assert!(ok);
    }

    #[test]
    fn all_15_netvar_types_and_dirty_event_semantics() {
        let host = bare_host();
        let lua = host.lua();

        let pushed_count: i64 = lua
            .load(
                r#"
                local pushed = 0
                function PushEntityEvent(guid, ev)
                    pushed = pushed + 1
                end
                local e = TheSim:CreateEntity()
                local g = e:GetGUID()
                Ents[g] = { entity = e, GUID = g }

                local nb = net_bool(g, "b", "bdirty")
                assert(nb:value() == false)
                nb:set(true)
                assert(nb:value() == true)

                local ntb = net_tinybyte(g, "tb", "tbdirty")
                ntb:set(99)
                assert(ntb:value() == 7) -- 3-bit clamped

                local nsb = net_smallbyte(g, "sb", "sbdirty")
                nsb:set(63)
                assert(nsb:value() == 63)

                local nby = net_byte(g, "by", "bydirty")
                nby:set(200)
                assert(nby:value() == 200)

                local nsi = net_shortint(g, "si", "sidirty")
                nsi:set(-1234)
                assert(nsi:value() == -1234)

                local nusi = net_ushortint(g, "usi", "usidirty")
                nusi:set(60000)
                assert(nusi:value() == 60000)

                local ni = net_int(g, "i", "idirty")
                ni:set(-100000)
                assert(ni:value() == -100000)

                local nui = net_uint(g, "ui", "uidirty")
                nui:set(3000000000)
                assert(nui:value() == 3000000000)

                local nf = net_float(g, "f", "fdirty")
                nf:set(0.5)
                assert(nf:value() == 0.5)

                local nh = net_hash(g, "h", "hdirty")
                nh:set("axe")
                assert(nh:value() == 809237966)

                local ns = net_string(g, "s", "sdirty")
                ns:set("wilson")
                assert(ns:value() == "wilson")

                local ne = net_entity(g, "e", "edirty")
                ne:set(Ents[g])
                assert(ne:value() == Ents[g])

                local nba = net_bytearray(g, "ba", "badirty")
                nba:set({1, 2, 255})
                local ba = nba:value()
                assert(#ba == 3 and ba[3] == 255)

                local nsba = net_smallbytearray(g, "sba", "sbadirty")
                nsba:set({5, 63})
                assert(nsba:value()[2] == 63)

                local nusa = net_ushortarray(g, "usa", "usadirty")
                nusa:set({1000, 50000})
                assert(nusa:value()[2] == 50000)

                -- Test set_local + set (same value) still triggers dirty (net_event:push pattern!)
                _G._test_ev = net_bool(g, "ev", "evdirty")
                _G._test_ev:set_local(true)
                _G._test_ev:set(true)

                _G._get_pushed = function() return pushed end
                return pushed
                "#,
            )
            .eval()
            .unwrap();
        assert_eq!(pushed_count, 0, "dirty events queue until flush");

        host.refresh_cached_callbacks();
        host.flush_dirty_netvars().unwrap();
        let after_flush: i64 = lua.load("return _G._get_pushed()").eval().unwrap();
        assert_eq!(after_flush, 16, "all 15 netvars + net_event fired dirty on flush");
    }

    #[test]
    fn eval_sandboxed_save_isolates_globals() {
        let host = bare_host();
        let tbl = host
            .eval_sandboxed_save(b"return { map = { width = 425, height = 425 }, ents = {} }")
            .unwrap();
        let map: mlua::Table = tbl.get("map").unwrap();
        assert_eq!(map.get::<i64>("width").unwrap(), 425);
        assert!(host.eval_sandboxed_save(b"\x1bLua\x51\x00").is_err());
    }

    /// Gate T1: Loads ALL 4,118/4,119 real scripts from `scripts.zip` (including 73-upvalue
    /// `components/weather.lua` and Latin-1 `0xA9` `easing.lua`, rejecting unreachable 32-bit
    /// bytecode `nis/xbnyn.lua`). Skips cleanly if local `scripts.zip` is absent.
    #[test]
    fn gate_t1_compile_all_4118_real_scripts() {
        let Some(zip_path) = local_scripts_zip() else {
            eprintln!("SKIP gate_t1_compile_all_4118_real_scripts: local scripts.zip absent");
            return;
        };
        let archive = Arc::new(ScriptsArchive::load_zip(&zip_path).expect("load scripts.zip"));
        assert_eq!(archive.len(), 4119);
        let host = DstLuaHost::new(Arc::clone(&archive), HostState::new(1, ShardKind::Surface))
            .expect("create host");

        assert!(archive.resolve_module("easing").unwrap().is_some());
        assert!(archive.resolve_module("components/weather").unwrap().is_some());
        assert!(matches!(
            archive.resolve_module("nis/xbnyn"),
            Err(LuaHostError::UnsupportedBytecode { .. })
        ));

        let (ok_count, bytecode_skipped, errors) = host.compile_all_scripts_in_archive();
        assert!(
            errors.is_empty(),
            "unexpected compile failures ({}): {:?}",
            errors.len(),
            &errors[..errors.len().min(5)]
        );
        assert_eq!(bytecode_skipped, vec!["scripts/nis/xbnyn.lua".to_owned()]);
        assert_eq!(ok_count, 4118);
    }

    /// Gate T2: Boots real unmodified `entityscript.lua` + `scheduler.lua` + `components/hunger.lua`,
    /// verifies exact `100, 99, 98, 97 -> 70, 40, 10` progression, `inst:Remove()` cancellation,
    /// and 1,000-entity 900-tick throughput.
    #[test]
    fn gate_t2_real_entityscript_scheduler_hunger_and_removal() {
        let Some(zip_path) = local_scripts_zip() else {
            eprintln!("SKIP gate_t2_real_entityscript_scheduler_hunger_and_removal: local scripts.zip absent");
            return;
        };
        let archive = Arc::new(ScriptsArchive::load_zip(&zip_path).expect("load scripts.zip"));
        let host = DstLuaHost::new(archive, HostState::new(77, ShardKind::Surface))
            .expect("create host");
        host.boot_gameplay_runtime(BootProfile::MinimalHunger)
            .expect("boot MinimalHunger");

        let init_hunger: f64 = host
            .lua()
            .load(
                r#"
                local inst = CreateEntity("wilson_test")
                inst.entity:AddTransform()
                inst.entity:AddNetwork()
                inst:AddComponent("hunger")
                inst.components.hunger:SetMax(100)
                inst.components.hunger:SetRate(1)
                _G.test_inst = inst
                return inst.components.hunger.current
                "#,
            )
            .eval()
            .unwrap();
        assert_eq!(init_hunger, 100.0);

        let mut per_sec = vec![init_hunger];
        for _sec in 1..=3 {
            for _t in 0..30 {
                host.step_minimal_tick().unwrap();
            }
            let h: f64 = host
                .lua()
                .load("return _G.test_inst.components.hunger.current")
                .eval()
                .unwrap();
            per_sec.push(h);
        }
        assert_eq!(per_sec, vec![100.0, 99.0, 98.0, 97.0]);

        host.lua()
            .load(
                r#"
                _G.stale_calls = 0
                _G.test_inst:DoPeriodicTask(0.1, function() _G.stale_calls = _G.stale_calls + 1 end)
                _G.test_inst:Remove()
                assert(not _G.test_inst:IsValid())
                assert(Ents[_G.test_inst.GUID] == nil)
                "#,
            )
            .exec()
            .unwrap();
        for _ in 0..60 {
            host.step_minimal_tick().unwrap();
        }
        let stale: i64 = host.lua().load("return _G.stale_calls").eval().unwrap();
        assert_eq!(stale, 0, "removed entity must have zero stale task callbacks");

        host.lua()
            .load(
                r#"
                _G.bench_ents = {}
                for i = 1, 1000 do
                    local e = CreateEntity("h_" .. i)
                    e:AddComponent("hunger")
                    e.components.hunger:SetMax(100)
                    e.components.hunger:SetRate(1)
                    _G.bench_ents[i] = e
                end
                "#,
            )
            .exec()
            .unwrap();

        let mut checkpoints = Vec::new();
        let t0 = Instant::now();
        for _window in 0..3 {
            for _ in 0..900 {
                host.step_minimal_tick().unwrap();
            }
            let h1: f64 = host
                .lua()
                .load("return _G.bench_ents[1].components.hunger.current")
                .eval()
                .unwrap();
            checkpoints.push(h1);
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "Gate T2 (1,000 real EntityScript+Hunger x 2,700 ticks): checkpoints={checkpoints:?}, total={elapsed_ms:.2} ms ({:.2} ms / 900 ticks)",
            elapsed_ms / 3.0
        );
        assert_eq!(checkpoints, vec![70.0, 40.0, 10.0]);
    }

    /// Verifies `BootProfile::GameplayCore` loads real `strict.lua`, `tiledefs.lua`, `tilegroups.lua`,
    /// `entityscript.lua`, `physics.lua`, and `components/map.lua` and executes real Lua
    /// `Map:IsPassableAtPoint` / `Map:IsAboveGroundAtPoint` against the real `WorldMap` + overhang!
    #[test]
    fn gate_t2b_gameplay_core_loads_strict_and_map_lua_extensions() {
        let Some(zip_path) = local_scripts_zip() else {
            eprintln!("SKIP gate_t2b_gameplay_core: local scripts.zip absent");
            return;
        };
        let archive = Arc::new(ScriptsArchive::load_zip(&zip_path).expect("load scripts.zip"));
        let host = DstLuaHost::new(archive, HostState::new(99, ShardKind::Surface))
            .expect("create host");
        host.boot_gameplay_runtime(BootProfile::GameplayCore)
            .expect("boot GameplayCore");

        let ok: bool = host
            .lua()
            .load(
                r#"
                assert(__STRICT == true)
                assert(type(Map.IsPassableAtPoint) == "function")
                assert(type(Map.IsAboveGroundAtPoint) == "function")
                assert(type(Map.CanDeployAtPoint) == "function")
                assert(type(Entity.AddNetwork) == "function")
                assert(type(OnPhysicsCollision) == "function")
                assert(type(WORLD_TILES) == "table" and WORLD_TILES.GRASS ~= nil)
                -- #61 Bug #1: popupmanager.lua declares POPUPS under strict.lua so OnPlayerDeath ->
                -- OnClosePopups -> inst:ShowPopUp(POPUPS.PLAYERINFO, false) never crashes!
                assert(type(POPUPS) == "table" and POPUPS.PLAYERINFO ~= nil)
                assert(POPUPS.PLAYERINFO.code ~= nil and POPUPS.PLAYERINFO.code >= 1)
                assert(GetPopupFromPopupCode(POPUPS.PLAYERINFO.code) == POPUPS.PLAYERINFO)

                -- Create a 16x16 map: west half GRASS, east half OCEAN_COASTAL.
                local w = TheSim:CreateEntity()
                local wg = w:GetGUID()
                local world_inst = { entity = w, GUID = wg, PushEvent = function() end }
                Ents[wg] = world_inst
                TheWorld = world_inst
                local map = w:AddMap()
                map:SetSize(16, 16)
                map:Fill(WORLD_TILES.OCEAN_COASTAL)
                for ty = 0, 15 do
                    for tx = 0, 8 do
                        map:SetTile(tx, ty, WORLD_TILES.GRASS)
                    end
                end
                -- Tile tx=8 has center at (8 - 8)*4 = 0.0, east border at x = +2.0!
                -- Tile tx=9 (OCEAN) spans [2.0, 6.0); coast overhang covers [2.0, 3.0]!
                assert(map:IsAboveGroundAtPoint(0.0, 0, 0.0) == true)
                assert(map:IsPassableAtPoint(0.0, 0, 0.0) == true)
                local pass_over, is_over = map:IsPassableAtPoint(2.75, 0, 0.0)
                assert(pass_over == true and is_over == true)
                assert(map:IsPassableAtPoint(3.5, 0, 0.0) == false)
                assert(map:IsPassableAtPoint(3.5, 0, 0.0, true) == true) -- allow_water
                return true
                "#,
            )
            .eval()
            .unwrap();
        assert!(ok);
    }

    #[test]
    fn anim_state_lunar_proxy_and_step_animations_events() {
        let mut anim_bin = Vec::new();
        anim_bin.extend_from_slice(b"ANIM");
        anim_bin.extend_from_slice(&4u32.to_le_bytes());
        anim_bin.extend_from_slice(&0u32.to_le_bytes());
        anim_bin.extend_from_slice(&15u32.to_le_bytes());
        anim_bin.extend_from_slice(&0u32.to_le_bytes());
        anim_bin.extend_from_slice(&1u32.to_le_bytes());
        let clip_name = b"jump_atk_loop";
        anim_bin.extend_from_slice(&(clip_name.len() as u32).to_le_bytes());
        anim_bin.extend_from_slice(clip_name);
        anim_bin.push(0xFF);
        let bank_hash = dst_core::klei_hash("rook");
        anim_bin.extend_from_slice(&bank_hash.to_le_bytes());
        anim_bin.extend_from_slice(&30.0f32.to_le_bytes());
        anim_bin.extend_from_slice(&15u32.to_le_bytes());
        for _ in 0..15 {
            for _ in 0..4 {
                anim_bin.extend_from_slice(&0.0f32.to_le_bytes());
            }
            anim_bin.extend_from_slice(&0u32.to_le_bytes());
            anim_bin.extend_from_slice(&0u32.to_le_bytes());
        }
        anim_bin.extend_from_slice(&1u32.to_le_bytes());
        anim_bin.extend_from_slice(&bank_hash.to_le_bytes());
        anim_bin.extend_from_slice(&4u32.to_le_bytes());
        anim_bin.extend_from_slice(b"rook");

        let mut cat = dst_anim::AnimCatalog::empty();
        cat.insert_anim_bin(&anim_bin).unwrap();
        let state = HostState::with_anim_catalog(7, ShardKind::Caves, Arc::new(cat));
        let host = DstLuaHost::new(Arc::new(ScriptsArchive::empty()), state).unwrap();

        host.lua()
            .load(
                r#"
                _G.anim_events = {}
                function PushEntityEvent(guid, ev)
                    _G.anim_events[#_G.anim_events + 1] = { tick = TheSim:GetTick(), ev = ev }
                end
                local e = TheSim:CreateEntity()
                local g = e:GetGUID()
                local inst = { entity = e, GUID = g }
                Ents[g] = inst
                e:AddTransform()
                e:AddAnimState()
                inst.Transform:SetFourFaced()
                inst.AnimState:SetBank("rook")
                inst.AnimState:PlayAnimation("jump_atk_loop", false)
                assert(math.abs(inst.AnimState:GetCurrentAnimationLength() - 0.5) < 1e-6)
                assert(inst.AnimState:GetCurrentAnimationNumFrames() == 15)
                assert(inst.AnimState:GetCurrentAnimationFrame() == 0)
                assert(not inst.AnimState:AnimDone())
                assert(getmetatable(inst.AnimState).__index == AnimState)
                _G.ag = inst
                "#,
            )
            .exec()
            .unwrap();
        host.refresh_cached_callbacks();

        for tick in 0..=15u64 {
            host.state().borrow_mut().clock.tick = tick;
            host.step_animations(TICK_DT_F32).unwrap();
        }
        let ok: bool = host
            .lua()
            .load(
                r#"
                assert(_G.ag.AnimState:AnimDone())
                assert(_G.ag.AnimState:GetCurrentAnimationFrame() == 14)
                assert(#_G.anim_events == 2)
                assert(_G.anim_events[1].tick == 14 and _G.anim_events[1].ev == "animover")
                assert(_G.anim_events[2].tick == 14 and _G.anim_events[2].ev == "animqueueover")
                return true
                "#,
            )
            .eval()
            .unwrap();
        assert!(ok);
    }

    /// Exercises all real `dst-world` Lunar proxies end-to-end from Lua:
    /// `Map` (2-arg & 3-arg `GetTileCenterPoint`, `+1.0u` coast overhang, `AddTileCollisionSet` ->
    /// `Physics` wall), `TileGroupManager`, `Pathfinder` (`IsClear`, A* `SubmitSearch`/`GetSearchResult`),
    /// `RoadManager`, `GroundCreep` + `GroundCreepEntity`, `Light` + `LightWatcher` (`enterdark`/`enterlight`),
    /// `MapExplorer` (`RevealArea`/`RecordMap`/`LearnRecordedMap`), and `TheSim:DecodeAndUnzipString`.
    #[test]
    fn world_proxies_map_pathfinder_roads_creep_light_and_explorer() {
        let host = bare_host();
        let encoded_env = String::from_utf8(
            dst_world::save_codec::encode_envelope(b"return { ok = 42 }").unwrap(),
        )
        .unwrap();
        host.lua()
            .globals()
            .set("_TEST_ENCODED_ENV", encoded_env)
            .unwrap();

        host.lua()
            .load(
                r#"
                _G.world_events = {}
                function PushEntityEvent(guid, ev)
                    _G.world_events[#_G.world_events + 1] = { guid = guid, ev = ev }
                end

                -- 1. DecodeAndUnzipString
                assert(TheSim:DecodeAndUnzipString(_TEST_ENCODED_ENV) == "return { ok = 42 }")

                -- 2. Map + TileGroupManager + GetTileCenterPoint (2-arg and 3-arg overloads)
                local w = TheSim:CreateEntity()
                local wg = w:GetGUID()
                Ents[wg] = { entity = w, GUID = wg }
                local map = w:AddMap()
                local pf = w:AddPathfinder()
                local gc = w:AddGroundCreep()
                map:SetSize(20, 20)
                map:Fill(6) -- GRASS
                for ty = 0, 19 do
                    for tx = 11, 19 do
                        map:SetTile(tx, ty, 201) -- OCEAN_COASTAL
                    end
                end
                local mw, mh = map:GetSize()
                assert(mw == 20 and mh == 20)
                assert(map:GetTile(10, 10) == 6 and map:GetTile(11, 10) == 201)
                assert(TileGroupManager:IsLandTile(6) and TileGroupManager:IsOceanTile(201))

                -- Tile (10,10) on 20x20 map has center (0, 0, 0); east border is x = +2.0.
                local c2x, c2y, c2z = map:GetTileCenterPoint(10, 10)
                local c3x, c3y, c3z = map:GetTileCenterPoint(0.4, 0, -0.3)
                assert(c2x == 0 and c2y == 0 and c2z == 0)
                assert(c3x == 0 and c3y == 0 and c3z == 0)
                assert(map:IsVisualGroundAtPoint(2.9, 0, 0) == true)  -- +1.0u coast overhang
                assert(map:IsVisualGroundAtPoint(3.1, 0, 0) == false)

                -- 3. Pathfinder wall + IsClear + A* routing around wall
                for z = -3, 3 do
                    pf:AddWall(0.5, 0, z + 0.5)
                end
                assert(pf:HasWall(0.5, 0, 0.5) == true)
                assert(pf:IsClear(-2.5, 0, 0.5, 1.5, 0, 0.5) == false)
                assert(pf:IsClear(-2.5, 0, 0.5, 1.5, 0, 0.5, { ignorewalls = true }) == true)
                local h = pf:SubmitSearch(-2.5, 0, 0.5, 1.5, 0, 0.5, {})
                assert(pf:GetSearchStatus(h) == 1) -- STATUS_FOUNDPATH
                local res = pf:GetSearchResult(h)
                assert(res ~= nil and res.steps ~= nil and #res.steps >= 3)
                pf:KillSearch(h)

                -- 4. RoadManager spline ribbon
                RoadManager:BeginRoad()
                RoadManager:AddControlPoint(-10, 0)
                RoadManager:AddControlPoint(0, 0)
                RoadManager:AddControlPoint(10, 0)
                RoadManager:GenerateVB(4, 2, 3, 0.5, 1.0, 0.5, true)
                RoadManager:GenerateQuadTree()
                assert(RoadManager:IsOnRoad(0, 0, 0) == true)
                assert(RoadManager:IsOnRoad(0, 0, 15) == false)

                -- 5. GroundCreep + GroundCreepEntity spawner callback
                local den_e = TheSim:CreateEntity()
                local den_g = den_e:GetGUID()
                local den = { entity = den_e, GUID = den_g }
                Ents[den_g] = den
                den_e:AddTransform()
                den.Transform:SetPosition(-8, 0, -8)
                den_e:AddGroundCreepEntity()
                den.GroundCreepEntity:SetRadius(4.0)
                assert(gc:OnCreep(-6, 0, -8) == true)
                assert(gc:OnCreep(0, 0, 0) == false)
                local spawners = gc:GetTriggeredCreepSpawners(-6, 0, -8)
                assert(#spawners == 1 and spawners[1] == den)

                -- 6. MapExplorer reveal & record/learn round-trip
                local me = w:AddMapExplorer()
                me:EnableUpdate(true)
                me:RevealArea(0, 0, 0, 8.0)
                assert(me:IsTileSeeable(10, 10) == true)
                assert(me:IsTileVisited(10, 10) == true)
                local count1 = me:GetSeeableTileCount()
                assert(count1 > 0)
                local blob = me:RecordMap()
                assert(#blob > 16)
                local mm = w:AddMiniMap()
                mm:ClearRevealedAreas()
                assert(me:GetSeeableTileCount() == 0)
                assert(me:LearnRecordedMap(blob) == true)
                assert(me:GetSeeableTileCount() == count1)

                -- 7. Light + LightWatcher + live GetLightAngle + enterdark/enterlight transitions
                TheSim:SetAmbientColour(0, 0, 0)
                local torch_e = TheSim:CreateEntity()
                local torch_g = torch_e:GetGUID()
                Ents[torch_g] = { entity = torch_e, GUID = torch_g }
                torch_e:AddTransform()
                torch_e:AddLight()
                -- DST C++ AddLight() defaults enabled = true (e.g. mininglantern lanternlightfn).
                assert(Ents[torch_g].Light:IsEnabled() == true)
                TheNet:Talker("I'm ready!", torch_g)
                Ents[torch_g].Transform:SetPosition(0, 0, 0)
                Ents[torch_g].Light:SetRadius(4.0)
                Ents[torch_g].Light:SetIntensity(0.75)
                Ents[torch_g].Light:SetFalloff(0.5)
                Ents[torch_g].Light:SetColour(1, 1, 1)
                assert(Ents[torch_g].Light:GetCalculatedRadius() > 4.0)
                assert(TheSim:GetLightAtPoint(0, 0, 0) > 0.99)

                local w_e = TheSim:CreateEntity()
                local w_g = w_e:GetGUID()
                Ents[w_g] = { entity = w_e, GUID = w_g }
                w_e:AddTransform()
                w_e:AddLightWatcher()
                Ents[w_g].Transform:SetPosition(2, 0, 0) -- light at (0,0) -> angle == 180 deg!
                Ents[w_g].LightWatcher:SetLightThresh(0.075)
                Ents[w_g].LightWatcher:SetDarkThresh(0.05)
                assert(math.abs(Ents[w_g].LightWatcher:GetLightAngle() - 180.0) < 1e-4)
                assert(Ents[w_g].LightWatcher:GetLightValue() > 0.5)
                _G.watcher_inst = Ents[w_g]
                _G.torch_inst = Ents[torch_g]
                "#,
            )
            .exec()
            .unwrap();

        host.refresh_cached_callbacks();
        // Extinguish torch -> step_light_watchers -> enterdark!
        host.lua()
            .load("_G.torch_inst.Light:Enable(false)")
            .exec()
            .unwrap();
        host.step_light_watchers(TICK_DT_F32).unwrap();
        // Relight torch -> step_light_watchers -> enterlight!
        host.lua()
            .load("_G.torch_inst.Light:Enable(true)")
            .exec()
            .unwrap();
        host.step_light_watchers(TICK_DT_F32).unwrap();

        let ok: bool = host
            .lua()
            .load(
                r#"
                assert(#_G.world_events == 2)
                assert(_G.world_events[1].ev == "enterdark")
                assert(_G.world_events[2].ev == "enterlight")
                assert(_G.watcher_inst.LightWatcher:IsInLight() == true)
                return true
                "#,
            )
            .eval()
            .unwrap();
        assert!(ok);
    }

    /// Exercises real `dst-physics::PhysicsBackend` + `dst-physics::SpatialIndex` + `Map:AddTileCollisionSet`
    /// end-to-end through Lua `Physics`, `Transform`, `Entity`, and `TheSim` proxies!
    #[test]
    fn physics_and_spatial_index_proxies_live_semantics() {
        let host = bare_host();
        host.lua()
            .load(
                r#"
                _G.col_log = {}
                function OnPhysicsCollision(g1, g2, ax, ay, az, bx, by, bz, nbx, nby, nbz, life)
                    local cb1 = PhysicsCollisionCallbacks[g1]
                    if cb1 then cb1(Ents[g1], Ents[g2], life) end
                    local cb2 = PhysicsCollisionCallbacks[g2]
                    if cb2 then cb2(Ents[g2], Ents[g1], life) end
                end

                -- 1. Build a 20x20 map with coastline at x = +2.0 (wall at x = +3.0 via +0.25 tile offset)
                local w = TheSim:CreateEntity()
                local wg = w:GetGUID()
                local world_inst = { entity = w, GUID = wg }
                Ents[wg] = world_inst
                local map = w:AddMap()
                map:SetSize(20, 20)
                map:Fill(6) -- GRASS
                for ty = 0, 19 do
                    for tx = 11, 19 do
                        map:SetTile(tx, ty, 201) -- OCEAN_COASTAL
                    end
                end
                -- LandTiles = group 0 in default TileGroupManager
                map:AddTileCollisionSet(64, 0, false, 0, true, 0.25, 64) -- LAND_OCEAN_LIMITS=64

                -- 2. Spawn Wilson at (0, 0, 0) with capsule(0.5, 1), walk +X toward coastline wall at x=3.0
                local pe = TheSim:CreateEntity()
                local pg = pe:GetGUID()
                local wilson = { entity = pe, GUID = pg }
                Ents[pg] = wilson
                pe:AddTransform()
                pe:AddPhysics()
                wilson.Transform:SetPosition(1.5, 0, 0)
                wilson.Physics:SetMass(75)
                wilson.Physics:SetDamping(5)
                wilson.Physics:SetCapsule(0.5, 1.0)
                wilson.Physics:SetCollisionGroup(1024) -- CHARACTERS
                wilson.Physics:SetCollisionMask(64, 512, 1024) -- LAND_OCEAN_LIMITS | OBSTACLES | CHARACTERS
                wilson.Physics:SetCollisionCallback(function(inst, other, life)
                    _G.col_log[#_G.col_log + 1] = { other_guid = other and other.GUID or 0, life = life }
                end)
                -- Check damping=5 instant stop on SetVel
                wilson.Physics:SetVel(17, 0, 0)
                _G.wilson = wilson
                _G.world_guid = wg
                "#,
            )
            .exec()
            .unwrap();
        host.refresh_cached_callbacks();

        // 1 tick with SetVel(17) under damping=5 -> dx == 0 (live #17 §5.2)!
        host.step_physics(TICK_DT_F32).unwrap();
        let x_after_vel: f64 = host
            .lua()
            .load("local x = _G.wilson.Transform:GetWorldPosition(); return x")
            .eval()
            .unwrap();
        assert!((x_after_vel - 1.5).abs() < 1e-4, "damping=5 must stop SetVel: x={x_after_vel}");

        // Now set motor velocity +6 u/s toward coastline wall at x=3.0 -> stops at x=2.5 and fires callback with other == world!
        host.lua()
            .load("_G.wilson.Physics:SetMotorVel(6, 0, 0)")
            .exec()
            .unwrap();
        for _ in 0..15 {
            host.step_physics(TICK_DT_F32).unwrap();
        }
        let ok_coast: bool = host
            .lua()
            .load(
                r#"
                local x, y, z = _G.wilson.Transform:GetWorldPosition()
                assert(math.abs(x - 2.5) < 0.03, "expected coast stop at 2.5, got " .. tostring(x))
                assert(#_G.col_log > 0)
                assert(_G.col_log[1].other_guid == _G.world_guid and _G.col_log[1].life == 1)

                -- Test Transform:SetRotation(90) -> motor +X moves along -Z!
                _G.wilson.Physics:Teleport(0, 0, 0)
                _G.wilson.Transform:SetRotation(90)
                _G.wilson.Physics:SetMotorVel(6, 0, 0)
                return true
                "#,
            )
            .eval()
            .unwrap();
        assert!(ok_coast);
        host.step_physics(TICK_DT_F32).unwrap();
        let (rx, rz): (f64, f64) = host
            .lua()
            .load("local x, y, z = _G.wilson.Transform:GetWorldPosition(); return x, z")
            .eval()
            .unwrap();
        assert!(rx.abs() < 1e-3 && (rz + 0.2).abs() < 1e-3, "rot90 pos=({rx},{rz})");

        // 3. SpatialIndex: live bucket move-recency tie-break + Registered filters + SetInLimbo same-tick
        let ok_spatial: bool = host
            .lua()
            .load(
                r#"
                local ents = {}
                for i = 1, 3 do
                    local e = TheSim:CreateEntity()
                    local g = e:GetGUID()
                    local inst = { entity = e, GUID = g, idx = i }
                    Ents[g] = inst
                    e:AddTransform()
                    e:AddTag("ProbeItem")
                    inst.Transform:SetPosition(0, 0, 0)
                    ents[i] = inst
                end
                local flt = TheSim:RegisterFindTags({"probeitem"}, {"INLIMBO"}, {})
                local r1 = TheSim:FindEntities_Registered(0, 0, 0, 5, flt)
                assert(#r1 == 3 and r1[1].idx == 1 and r1[2].idx == 2 and r1[3].idx == 3)
                assert(TheSim:CountEntities(0, 0, 0, 5, {"probeitem"}, {"INLIMBO"}) == 3)

                -- Move #1 out to another 16u cell and back -> moves to tail [2, 3, 1]!
                ents[1].Transform:SetPosition(40, 0, 0)
                ents[1].Transform:SetPosition(0, 0, 0)
                local r2 = TheSim:FindEntities_Registered(0, 0, 0, 5, flt)
                assert(#r2 == 3 and r2[1].idx == 2 and r2[2].idx == 3 and r2[3].idx == 1)

                -- SetInLimbo(true) excludes #2 immediately on the same tick!
                ents[2].entity:SetInLimbo(true)
                local r3 = TheSim:FindEntities_Registered(0, 0, 0, 5, flt)
                assert(#r3 == 2 and r3[1].idx == 3 and r3[2].idx == 1)

                -- UnregisterFindTags clears handle
                TheSim:UnregisterFindTags(flt)
                assert(#TheSim:FindEntities_Registered(0, 0, 0, 5, flt) == 0)

                -- FindFirstEntityWithTag finds first alive entity
                assert(TheSim:FindFirstEntityWithTag("probeitem") ~= nil)
                return true
                "#,
            )
            .eval()
            .unwrap();
        assert!(ok_spatial);
    }

    /// Verifies live `#17` §5.4 pre-impact velocity exposure inside `OnPhysicsCollision` when
    /// `lifetime_in_frames == 1` (`minotaur`/`rook` pillar-charge `vx^2 + vz^2 >= 42`), post-impulse
    /// velocity at `life >= 2`, and guaranteed cleanup even if the Lua callback raises an error.
    #[test]
    fn physics_collision_vel_override_pre_impact_and_error_cleanup() {
        let host = bare_host();
        host.lua()
            .load(
                r#"
                _G.charge_log = {}
                function OnPhysicsCollision(g1, g2, ax, ay, az, bx, by, bz, nbx, nby, nbz, life)
                    local cb1 = PhysicsCollisionCallbacks[g1]
                    if cb1 then cb1(Ents[g1], Ents[g2], life) end
                    local cb2 = PhysicsCollisionCallbacks[g2]
                    if cb2 then cb2(Ents[g2], Ents[g1], life) end
                end

                -- Static pillar_ruins at (0, 0, 0): r=2.35, h=2.0, OBSTACLES=512
                local pe = TheSim:CreateEntity()
                local pg = pe:GetGUID()
                Ents[pg] = { entity = pe, GUID = pg }
                pe:AddTransform()
                pe:AddPhysics()
                Ents[pg].Transform:SetPosition(0, 0, 0)
                Ents[pg].Physics:SetMass(0)
                Ents[pg].Physics:SetCapsule(2.35, 2.0)
                Ents[pg].Physics:SetCollisionGroup(512)
                Ents[pg].Physics:SetCollisionMask(1024, 2048)

                -- Ancient Guardian charging at 17 u/s from (-8, 0, 0): r=1.75, h=4.0, GIANTS=2048
                local ae = TheSim:CreateEntity()
                local ag = ae:GetGUID()
                local guardian = { entity = ae, GUID = ag }
                Ents[ag] = guardian
                ae:AddTransform()
                ae:AddPhysics()
                guardian.Transform:SetPosition(-8, 0, 0)
                guardian.Physics:SetMass(1000)
                guardian.Physics:SetDamping(5)
                guardian.Physics:SetCapsule(1.75, 4.0)
                guardian.Physics:SetCollisionGroup(2048)
                guardian.Physics:SetCollisionMask(512, 1024, 2048)
                guardian.Physics:SetCollisionCallback(function(inst, other, life)
                    local vx, vy, vz = inst.Physics:GetVelocity()
                    _G.charge_log[#_G.charge_log + 1] = {
                        other_guid = other and other.GUID or 0,
                        life = life,
                        vsq = vx * vx + vz * vz,
                    }
                end)
                guardian.Physics:SetMotorVel(17, 0, 0)
                _G.ag = guardian
                _G.pillar_guid = pg
                "#,
            )
            .exec()
            .unwrap();
        host.refresh_cached_callbacks();

        for _ in 0..20 {
            host.step_physics(TICK_DT_F32).unwrap();
        }
        assert!(
            host.state().borrow().collision_vel_override.is_none(),
            "override must be cleared after step_physics"
        );

        let (life1_vsq, saw_life2): (f64, bool) = host
            .lua()
            .load(
                r#"
                local l1, l2 = -1, false
                for _, entry in ipairs(_G.charge_log) do
                    if entry.other_guid == _G.pillar_guid then
                        if entry.life == 1 and l1 < 0 then l1 = entry.vsq end
                        if entry.life >= 2 then l2 = true end
                    end
                end
                return l1, l2
                "#,
            )
            .eval()
            .unwrap();
        assert!(
            life1_vsq >= 42.0 && (life1_vsq - 289.0).abs() < 2.0,
            "expected life==1 pre-impact v^2 ~ 289 (>=42), got {life1_vsq}"
        );
        assert!(saw_life2, "expected persistent manifold life >= 2");

        // Error-path RAII cleanup check: throwing inside OnPhysicsCollision still clears override!
        host.lua()
            .load("function OnPhysicsCollision() error('intentional test boom') end")
            .exec()
            .unwrap();
        host.refresh_cached_callbacks();
        let synthetic = dst_physics::ContactEvent {
            guid_a: dst_core::Guid(1),
            guid_b: dst_core::Guid(2),
            world_pos_on_a: dst_core::Vec3::ZERO,
            world_pos_on_b: dst_core::Vec3::ZERO,
            world_normal_on_b: dst_core::Vec3::new(1.0, 0.0, 0.0),
            lifetime_in_frames: 1,
            pre_vel_a: dst_core::Vec3::new(17.0, 0.0, 0.0),
            pre_vel_b: dst_core::Vec3::ZERO,
        };
        assert!(host.call_on_physics_collision(&synthetic).is_err());
        assert!(
            host.state().borrow().collision_vel_override.is_none(),
            "RAII guard must clear collision_vel_override even on Lua error"
        );
    }

    /// Regression test for `F-003`: BOTH Lua 5.1 (`\x1bLua`) AND LuaJIT (`\x1bLJ`) bytecode chunks
    /// (including live `string.dump` output from the active VM) are rejected by `is_lua_bytecode`,
    /// `eval_sandboxed_save`, `RunInSandboxSafe`, `kleiloadlua`, `loadfile`, and `require`.
    #[test]
    fn f003_rejects_lua51_and_luajit_bytecode_in_all_loaders_and_sandboxes() {
        let host = bare_host();
        let lua = host.lua();

        let dumped: mlua::String = lua
            .load("return string.dump(function() return { ok = 1 } end)")
            .eval()
            .unwrap();
        let dumped_bytes = dumped.as_bytes().to_vec();
        assert!(
            is_lua_bytecode(&dumped_bytes),
            "active VM string.dump output must be flagged as bytecode"
        );
        assert!(is_lua_bytecode(b"\x1bLua\x51\x00"));
        assert!(is_lua_bytecode(b"\x1bLJ\x02\x00"));
        assert!(!is_lua_bytecode(b"return { ok = 1 }"));

        // 1. eval_sandboxed_save rejects live VM dump + both signatures
        assert!(host.eval_sandboxed_save(&dumped_bytes).is_err());
        assert!(host.eval_sandboxed_save(b"\x1bLua\x51\x00").is_err());
        assert!(host.eval_sandboxed_save(b"\x1bLJ\x02\x00").is_err());

        // 2. RunInSandboxSafe rejects live VM dump + both signatures (and accepts plain text)
        let sandbox_ok: bool = lua
            .load(
                r#"
                local dumped = string.dump(function() return 123 end)
                local ok_dump = pcall(RunInSandboxSafe, dumped)
                local ok_lua51 = pcall(RunInSandboxSafe, "\27Lua\81\0")
                local ok_lj = pcall(RunInSandboxSafe, "\27LJ\2\0")
                local ok_txt, val = pcall(RunInSandboxSafe, "return 42")
                assert(not ok_dump and not ok_lua51 and not ok_lj)
                assert(ok_txt and val == 42)
                return true
                "#,
            )
            .eval()
            .unwrap();
        assert!(sandbox_ok);

        // 3. Archive loaders (`kleiloadlua`, `loadfile`, `require`) reject live VM dump + `\x1bLJ`
        let mut entries = rustc_hash::FxHashMap::default();
        entries.insert("scripts/bad_dump.lua".to_owned(), dumped_bytes);
        entries.insert("scripts/bad_lj.lua".to_owned(), b"\x1bLJ\x02\x00".to_vec());
        entries.insert("scripts/good_mod.lua".to_owned(), b"return 99".to_vec());
        let archive = Arc::new(ScriptsArchive::from_entries(entries));
        let host2 = DstLuaHost::new(archive, HostState::new(9, ShardKind::Surface)).unwrap();
        let loaders_ok: bool = host2
            .lua()
            .load(
                r#"
                assert(not pcall(kleiloadlua, "scripts/bad_dump.lua"))
                assert(not pcall(kleiloadlua, "scripts/bad_lj.lua"))
                local lf1, err1 = loadfile("scripts/bad_dump.lua")
                local lf2, err2 = loadfile("scripts/bad_lj.lua")
                assert(lf1 == nil and err1 ~= nil)
                assert(lf2 == nil and err2 ~= nil)
                assert(not pcall(require, "bad_dump"))
                assert(not pcall(require, "bad_lj"))
                assert(require("good_mod") == 99)
                return true
                "#,
            )
            .eval()
            .unwrap();
        assert!(loaders_ok);
    }

    #[test]
    fn inactive_carried_body_follows_its_owner_through_physics_steps() {
        let host = bare_host();
        let (owner, item): (u32, u32) = host
            .lua()
            .load(
                r#"
                local function make()
                    local e = TheSim:CreateEntity()
                    local inst = { entity = e, GUID = e:GetGUID() }
                    Ents[inst.GUID] = inst
                    e:AddTransform()
                    e:AddPhysics()
                    return inst
                end
                local owner, item = make(), make()
                owner.Physics:SetMass(75)
                owner.Physics:SetCapsule(0.5, 1)
                item.Physics:SetActive(false)
                item.entity:SetParent(owner.entity)
                item.Transform:SetPosition(0, 0, 1)
                owner.Physics:SetMotorVel(6, 0, 0)
                return owner.GUID, item.GUID
                "#,
            )
            .eval()
            .unwrap();
        for _ in 0..20 {
            host.step_physics(TICK_DT_F32).unwrap();
        }
        let st = host.state().borrow();
        let owner = st.entities.world_position(dst_core::Guid(owner));
        assert!(owner.x > 3.0);
        let item = dst_core::Guid(item);
        let body = st.entities.get(item).unwrap().physics_body.unwrap();
        let expected = owner + dst_core::Vec3::new(0.0, 0.0, 1.0);
        assert_eq!(st.entities.world_position(item), expected);
        assert_eq!(st.spatial.get_position(item), Some(expected));
        assert_eq!(st.physics.get_position(body), expected);
    }

    /// Regression test for `F-023`: retiring a translated parent detaches surviving children and
    /// immediately resynchronizes child & grandchild transforms in `SpatialIndex`, `Physics`, and `LightWorld`.
    #[test]
    fn f023_retiring_parent_syncs_surviving_children_and_grandchildren() {
        let host = bare_host();
        let lua = host.lua();

        let (child_guid, grand_guid): (u32, u32) = lua
            .load(
                r#"
                local function mk(tag)
                    local e = TheSim:CreateEntity()
                    local g = e:GetGUID()
                    local inst = { entity = e, GUID = g }
                    Ents[g] = inst
                    e:AddTransform()
                    e:AddTag(tag)
                    return inst
                end
                local parent = mk("p_probe")
                local child = mk("c_probe")
                local grand = mk("g_probe")

                child.entity:AddPhysics()
                child.entity:AddLight()
                child.Light:SetRadius(3)
                child.Light:SetIntensity(0.75)
                child.Light:SetFalloff(0.5)
                child.Light:SetColour(1, 1, 1)

                parent.Transform:SetPosition(30, 0, 0)
                child.Transform:SetPosition(2, 0, 0)
                grand.Transform:SetPosition(0, 0, 3)
                child.entity:SetParent(parent.entity)
                grand.entity:SetParent(child.entity)

                -- Before parent retirement: child is at (32, 0, 0), grand is at (32, 0, 3).
                local cx, _, cz = child.Transform:GetWorldPosition()
                local gx, _, gz = grand.Transform:GetWorldPosition()
                assert(math.abs(cx - 32) < 1e-4 and math.abs(cz) < 1e-4)
                assert(math.abs(gx - 32) < 1e-4 and math.abs(gz - 3) < 1e-4)
                assert(#TheSim:FindEntities(32, 0, 0, 1.0, {"c_probe"}) == 1)
                assert(#TheSim:FindEntities(32, 0, 3, 1.0, {"g_probe"}) == 1)

                -- Retire parent: child detaches to local (2, 0, 0), grand moves with child to (2, 0, 3)!
                parent.entity:Retire()

                assert(#TheSim:FindEntities(32, 0, 0, 1.0, {"c_probe"}) == 0)
                assert(#TheSim:FindEntities(2, 0, 0, 1.0, {"c_probe"}) == 1)
                assert(#TheSim:FindEntities(32, 0, 3, 1.0, {"g_probe"}) == 0)
                assert(#TheSim:FindEntities(2, 0, 3, 1.0, {"g_probe"}) == 1)

                TheSim:SetAmbientColour(0, 0, 0)
                assert(TheSim:GetLightAtPoint(2, 0, 0) > 0.99)
                assert(TheSim:GetLightAtPoint(32, 0, 0) < 0.01)

                return child.GUID, grand.GUID
                "#,
            )
            .eval()
            .unwrap();

        let st = host.state().borrow();
        let child_bh = st
            .entities
            .get(dst_core::Guid(child_guid))
            .and_then(|r| r.physics_body)
            .expect("child physics body");
        let phys_pos = st.physics.get_position(child_bh);
        assert!(
            (phys_pos.x - 2.0).abs() < 1e-4 && phys_pos.z.abs() < 1e-4,
            "child physics body must sync to detached pos (2,0,0), got {phys_pos:?}"
        );
        let grand_sp = st
            .spatial
            .get_position(dst_core::Guid(grand_guid))
            .expect("grandchild in spatial index");
        assert!(
            (grand_sp.x - 2.0).abs() < 1e-4 && (grand_sp.z - 3.0).abs() < 1e-4,
            "grandchild spatial pos must sync to (2,0,3), got {grand_sp:?}"
        );
    }

    /// Regression test for `F-024`: redeclaring a queued netvar deduplicates `dirty_queue`, emits
    /// the replacement dirty event at most once on flush, and renders the superseded handle inert.
    #[test]
    fn f024_redeclared_queued_netvar_emits_no_duplicate_dirty_events() {
        let host = bare_host();
        let lua = host.lua();

        lua.load(
            r#"
            _G.nv_events = {}
            function PushEntityEvent(guid, ev)
                _G.nv_events[#_G.nv_events + 1] = ev
            end
            local e = TheSim:CreateEntity()
            local g = e:GetGUID()
            Ents[g] = { entity = e, GUID = g }

            -- Declare, set (queues dirty), redeclare with new event + different kind, set again.
            local old_nv = net_byte(g, "shared_slot", "old_dirty")
            old_nv:set(10)
            local new_nv = net_string(g, "shared_slot", "new_dirty")
            new_nv:set("hello")

            -- Old superseded handle is inert: set() neither overwrites new_nv nor queues dirty.
            old_nv:set(99)
            assert(old_nv:value() == nil)
            assert(new_nv:value() == "hello")
            "#,
        )
        .exec()
        .unwrap();

        host.refresh_cached_callbacks();
        host.flush_dirty_netvars().unwrap();

        let events: Vec<String> = lua.load("return _G.nv_events").eval().unwrap();
        assert_eq!(
            events,
            vec!["new_dirty".to_owned()],
            "expected exactly one replacement dirty event, got {events:?}"
        );
    }

    /// Exclusively created temporary test directory (`F-071`): allocates a unique directory using
    /// `std::fs::create_dir` (never reusing an existing directory or symlink) and removes ONLY
    /// that directory when dropped.
    struct ExclusiveTempDir {
        path: PathBuf,
    }

    impl ExclusiveTempDir {
        fn new(prefix: &str) -> Self {
            use std::sync::atomic::{AtomicU64, Ordering};
            use std::time::{SystemTime, UNIX_EPOCH};

            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let base = std::env::temp_dir();
            let pid = std::process::id();
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());

            for _ in 0..1024 {
                let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
                let candidate = base.join(format!("{prefix}_{pid}_{nanos}_{seq}"));
                match std::fs::create_dir(&candidate) {
                    Ok(()) => return Self { path: candidate },
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(e) => panic!(
                        "failed to create exclusive temp dir {}: {e}",
                        candidate.display()
                    ),
                }
            }
            panic!("failed to allocate unique temp dir after 1024 attempts");
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for ExclusiveTempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    /// Regression test for `F-025`: `ScriptsArchive::load_zip` skips non-`.lua` files, rejects
    /// colliding normalized paths, and enforces entry-count, per-file, and aggregate byte budgets
    /// independent of untrusted ZIP metadata.
    #[test]
    fn f025_scripts_archive_enforces_limits_dedup_and_lua_only_filter() {
        use std::io::Write;
        use zip::write::SimpleFileOptions;

        let tmp = ExclusiveTempDir::new("dst_lua_f025");
        let tmp_dir = tmp.path();

        let make_zip = |name: &str, files: &[(&str, &[u8])]| -> PathBuf {
            let p = tmp_dir.join(name);
            let f = std::fs::File::create(&p).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            let opts = SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Deflated);
            for (fname, data) in files {
                zw.start_file(*fname, opts).unwrap();
                zw.write_all(data).unwrap();
            }
            zw.finish().unwrap();
            p
        };

        // 1. Non-.lua files skipped; valid .lua files loaded
        let p_filter = make_zip(
            "filter.zip",
            &[
                ("scripts/a.lua", b"return 1"),
                ("scripts/languages/en.po", b"msgid \"x\""),
                ("scripts/controller.vdf", b"\"controller\" {}"),
            ],
        );
        let arc = ScriptsArchive::load_zip(&p_filter).unwrap();
        assert_eq!(arc.len(), 1);
        assert!(arc.exists("scripts/a.lua"));
        assert!(!arc.exists("scripts/languages/en.po"));

        // 2. Colliding normalized paths rejected
        let p_dup = make_zip(
            "dup.zip",
            &[
                ("scripts/foo.lua", b"return 1"),
                ("./scripts//foo.lua", b"return 2"),
            ],
        );
        assert!(matches!(
            ScriptsArchive::load_zip(&p_dup),
            Err(LuaHostError::DuplicateArchiveEntry { .. })
        ));

        // 3. Entry-count cap enforced
        let p_cnt = make_zip(
            "cnt.zip",
            &[
                ("scripts/a.lua", b"return 1"),
                ("scripts/b.lua", b"return 2"),
                ("scripts/c.lua", b"return 3"),
            ],
        );
        assert!(matches!(
            ScriptsArchive::load_zip_with_limits(&p_cnt, 2, 1024, 4096),
            Err(LuaHostError::ArchiveLimitExceeded(_))
        ));

        // 4. Per-file uncompressed cap enforced via bounded `Read::take` (highly compressible zeros)
        let big_zeros = vec![b' '; 64 * 1024];
        let p_file_cap = make_zip("filecap.zip", &[("scripts/big.lua", &big_zeros)]);
        assert!(matches!(
            ScriptsArchive::load_zip_with_limits(&p_file_cap, 16, 4096, 1024 * 1024),
            Err(LuaHostError::ArchiveLimitExceeded(_))
        ));

        // 5. Aggregate uncompressed cap enforced across multiple files
        let chunk = vec![b' '; 3000];
        let p_tot_cap = make_zip(
            "totcap.zip",
            &[("scripts/a.lua", &chunk), ("scripts/b.lua", &chunk)],
        );
        assert!(matches!(
            ScriptsArchive::load_zip_with_limits(&p_tot_cap, 16, 4096, 5000),
            Err(LuaHostError::ArchiveLimitExceeded(_))
        ));

        // 6. Raw ZIP Central Directory pre-scan rejects EXACT duplicate filenames AND raw CD
        //    entry counts exceeding `max_entries` even though `zip 7.4.0`'s `ZipArchive::new`
        //    internally collapses identical names (`F-025` Round 2).
        let build_raw_stored_zip = |items: &[(&str, &[u8])]| -> Vec<u8> {
            let mut out = Vec::new();
            let mut cd = Vec::new();
            for (name, data) in items {
                let lfh_off = out.len() as u32;
                let nb = name.as_bytes();
                let len = data.len() as u32;
                // Minimal CRC32 via standard polynomial
                let mut crc = 0xFFFF_FFFFu32;
                for &b in *data {
                    crc ^= b as u32;
                    for _ in 0..8 {
                        crc = if (crc & 1) != 0 {
                            (crc >> 1) ^ 0xEDB8_8320
                        } else {
                            crc >> 1
                        };
                    }
                }
                crc ^= 0xFFFF_FFFF;

                // Local File Header (30 bytes + name + stored data)
                out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
                out.extend_from_slice(&20u16.to_le_bytes()); // version needed
                out.extend_from_slice(&0u16.to_le_bytes()); // flags
                out.extend_from_slice(&0u16.to_le_bytes()); // method = Stored
                out.extend_from_slice(&0u16.to_le_bytes()); // time
                out.extend_from_slice(&0u16.to_le_bytes()); // date
                out.extend_from_slice(&crc.to_le_bytes());
                out.extend_from_slice(&len.to_le_bytes());
                out.extend_from_slice(&len.to_le_bytes());
                out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
                out.extend_from_slice(&0u16.to_le_bytes());
                out.extend_from_slice(nb);
                out.extend_from_slice(data);

                // Central Directory File Header (46 bytes + name)
                cd.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
                cd.extend_from_slice(&20u16.to_le_bytes()); // version made by
                cd.extend_from_slice(&20u16.to_le_bytes()); // version needed
                cd.extend_from_slice(&0u16.to_le_bytes()); // flags
                cd.extend_from_slice(&0u16.to_le_bytes()); // method = Stored
                cd.extend_from_slice(&0u16.to_le_bytes()); // time
                cd.extend_from_slice(&0u16.to_le_bytes()); // date
                cd.extend_from_slice(&crc.to_le_bytes());
                cd.extend_from_slice(&len.to_le_bytes());
                cd.extend_from_slice(&len.to_le_bytes());
                cd.extend_from_slice(&(nb.len() as u16).to_le_bytes());
                cd.extend_from_slice(&0u16.to_le_bytes()); // extra len
                cd.extend_from_slice(&0u16.to_le_bytes()); // comment len
                cd.extend_from_slice(&0u16.to_le_bytes()); // disk start
                cd.extend_from_slice(&0u16.to_le_bytes()); // internal attr
                cd.extend_from_slice(&0u32.to_le_bytes()); // external attr
                cd.extend_from_slice(&lfh_off.to_le_bytes());
                cd.extend_from_slice(nb);
            }
            let cd_off = out.len() as u32;
            let cd_size = cd.len() as u32;
            let count = items.len() as u16;
            out.extend_from_slice(&cd);
            // End of Central Directory (22 bytes)
            out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&count.to_le_bytes());
            out.extend_from_slice(&count.to_le_bytes());
            out.extend_from_slice(&cd_size.to_le_bytes());
            out.extend_from_slice(&cd_off.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out
        };

        let p_exact_dup = tmp_dir.join("exact_dup.zip");
        std::fs::write(
            &p_exact_dup,
            build_raw_stored_zip(&[
                ("scripts/dup.lua", b"return 1"),
                ("scripts/dup.lua", b"return 2"),
            ]),
        )
        .unwrap();
        // Verify raw zip::ZipArchive collapses exact duplicates to len()==1, proving why raw CD scan is essential!
        {
            let raw_za = zip::ZipArchive::new(std::fs::File::open(&p_exact_dup).unwrap()).unwrap();
            assert_eq!(raw_za.len(), 1);
        }
        assert!(matches!(
            ScriptsArchive::load_zip(&p_exact_dup),
            Err(LuaHostError::DuplicateArchiveEntry { .. })
        ));

        let p_raw_cnt = tmp_dir.join("raw_cnt.zip");
        std::fs::write(
            &p_raw_cnt,
            build_raw_stored_zip(&[
                ("scripts/same.lua", b"return 1"),
                ("scripts/same.lua", b"return 2"),
                ("scripts/same.lua", b"return 3"),
            ]),
        )
        .unwrap();
        assert!(matches!(
            ScriptsArchive::load_zip_with_limits(&p_raw_cnt, 2, 1024, 4096),
            Err(LuaHostError::ArchiveLimitExceeded(_))
        ));
    }

    /// Regression test for `F-055`: repeated netvar redeclarations with large payloads immediately
    /// free superseded records and recycle generation-checked slots without unbounded growth.
    #[test]
    fn f055_netvar_redeclaration_reuses_slots_and_releases_superseded_payloads() {
        let host = bare_host();
        let lua = host.lua();

        lua.load(
            r#"
            local e = TheSim:CreateEntity()
            local g = e:GetGUID()
            Ents[g] = { entity = e, GUID = g }
            local big = string.rep("X", 4096)

            local first_handle = net_string(g, "churn", "ev_churn")
            first_handle:set(big)
            local last_handle = first_handle
            for i = 1, 2000 do
                if i % 2 == 0 then
                    last_handle = net_string(g, "churn", "ev_churn")
                    last_handle:set(big)
                else
                    last_handle = net_byte(g, "churn", "ev_churn")
                    last_handle:set(i % 200)
                end
            end

            -- Superseded handle is inert even though slot 0 was recycled with bumped generation!
            assert(first_handle:value() == nil)
            first_handle:set("corrupt")
            assert(last_handle:value() == big)

            _G._churn_ent = e
            "#,
        )
        .exec()
        .unwrap();

        {
            let st = host.state().borrow();
            assert_eq!(st.netvars.slot_count(), 1, "redeclaration must recycle slot 0");
            assert_eq!(st.netvars.live_count(), 1);
        }

        // Retiring the entity releases the slot; a new entity reuses slot 0 cleanly!
        lua.load(
            r#"
            _G._churn_ent:Retire()
            local e2 = TheSim:CreateEntity()
            local g2 = e2:GetGUID()
            Ents[g2] = { entity = e2, GUID = g2 }
            local nv2 = net_int(g2, "fresh", "ev_fresh")
            nv2:set(777)
            assert(nv2:value() == 777)
            "#,
        )
        .exec()
        .unwrap();
        let st = host.state().borrow();
        assert_eq!(st.netvars.slot_count(), 1, "retired entity slot must be recycled");
        assert_eq!(st.netvars.live_count(), 1);
    }

    /// Regression test for `F-057`: rejected `Map:SetSize` returns a Lua error and leaves `WorldMap`,
    /// `Pathfinder`, `GroundCreep`, and `MapExplorer` completely unchanged on their prior dimensions.
    #[test]
    fn f057_rejected_map_set_size_keeps_all_subsystems_synchronized() {
        let host = bare_host();
        let lua = host.lua();

        let ok: bool = lua
            .load(
                r#"
                local w = TheSim:CreateEntity()
                local wg = w:GetGUID()
                Ents[wg] = { entity = w, GUID = wg }
                local map = w:AddMap()
                local pf = w:AddPathfinder()
                map:SetSize(20, 20)
                local w0, h0 = map:GetSize()
                assert(w0 == 20 and h0 == 20)
                local px0, py0 = pf:GetPathTileIndexFromPoint(0, 0, 0)

                -- Attempt oversized and zero resizes -> both must raise Lua errors!
                local ok_big = pcall(function() map:SetSize(2048, 2048) end)
                local ok_zero = pcall(function() map:SetSize(0, 16) end)
                assert(not ok_big, "oversized Map:SetSize must fail")
                assert(not ok_zero, "zero Map:SetSize must fail")

                -- Map & Pathfinder remain on exact 20x20 dimensions!
                local w1, h1 = map:GetSize()
                local px1, py1 = pf:GetPathTileIndexFromPoint(0, 0, 0)
                assert(w1 == 20 and h1 == 20)
                assert(px1 == px0 and py1 == py0)
                return true
                "#,
            )
            .eval()
            .unwrap();
        assert!(ok);

        let st = host.state().borrow();
        assert_eq!(st.map.get_size(), (20, 20));
        assert_eq!((st.creep.width, st.creep.height), (20, 20));
        assert_eq!((st.map_explorer.width, st.map_explorer.height), (20, 20));
    }

    /// Regression test for `F-017`: `DstLuaHost::step_animations` and `AnimState:FastForward`
    /// strictly propagate `MissingAnimation` errors (never silently stalling or fabricating
    /// `animover`), while `in_limbo` entities are skipped like sleeping entities.
    #[test]
    fn f017_step_animations_and_fast_forward_surface_missing_clip_errors() {
        let host = bare_host();
        let lua = host.lua();

        lua.load(
            r#"
            _G.missing_evs = {}
            function PushEntityEvent(guid, ev)
                _G.missing_evs[#_G.missing_evs + 1] = ev
            end
            local e = TheSim:CreateEntity()
            local g = e:GetGUID()
            Ents[g] = { entity = e, GUID = g }
            e:SetPrefabName("test_mob")
            e:AddTransform()
            e:AddAnimState()
            Ents[g].AnimState:SetBank("rook")
            Ents[g].AnimState:PlayAnimation("missing_clip_xyz", false)

            -- FastForward on missing clip surfaces error to Lua
            local ok_ff = pcall(function() Ents[g].AnimState:FastForward(0.5) end)
            assert(not ok_ff, "FastForward on missing clip must return error")
            _G._missing_ent = e
            "#,
        )
        .exec()
        .unwrap();
        host.refresh_cached_callbacks();

        let err = host
            .step_animations(TICK_DT_F32)
            .expect_err("awake entity with missing clip must surface MissingAnimation error");
        assert!(
            matches!(err, LuaHostError::MissingAnimation { ref prefab, .. } if prefab == "test_mob"),
            "unexpected error: {err:?}"
        );
        let ev_count: usize = lua.load("return #_G.missing_evs").eval().unwrap();
        assert_eq!(ev_count, 0, "missing clip must never fabricate animover");

        // Moving entity into limbo skips animation stepping cleanly (inventory items in limbo).
        lua.load("_G._missing_ent:SetInLimbo(true)").exec().unwrap();
        host.step_animations(TICK_DT_F32).unwrap();
    }

    /// Regression test for `#79` & `F-065`: `TheNet:GetClientTableForUser`, `TheNet:GetClientTable`,
    /// `Network:IsServerAdmin`, `TheNet:AnnounceDeath`, and `TheShard:GetShardId` resolve ONLY
    /// explicitly registered clients, return `nil` for unknown/empty/retired users, and derive
    /// admin status from the resolved identity.
    #[test]
    fn live_79_and_f065_player_death_and_registered_client_identities() {
        let host = bare_host();
        // Before registering any client: empty client table, unknown IDs return nil!
        let (wilson_guid, guest_guid): (u32, u32) = host
            .lua()
            .load(
                r#"
                assert(TheNet:GetClientTableForUser(nil) == nil)
                assert(TheNet:GetClientTableForUser("") == nil)
                assert(TheNet:GetClientTableForUser("KU_UNKNOWN") == nil)
                assert(TheNet:GetClientTableForUser("KU_SIMHOST") == nil)
                assert(#TheNet:GetClientTable() == 0)

                local w = TheSim:CreateEntity()
                local wg = w:GetGUID()
                Ents[wg] = { entity = w, GUID = wg }
                w:SetPrefabName("wilson")
                w:AddNetwork()

                local g = TheSim:CreateEntity()
                local gg = g:GetGUID()
                Ents[gg] = { entity = g, GUID = gg }
                g:SetPrefabName("wendy")
                g:AddNetwork()

                _G._w_ent = w
                return wg, gg
                "#,
            )
            .eval()
            .unwrap();

        {
            let mut st = host.state().borrow_mut();
            st.register_client_user(ClientUserRecord::new(
                "KU_SIMHOST",
                "Wilson",
                "wilson",
                true,
                Some(dst_core::Guid(wilson_guid)),
            ));
            st.register_client_user(ClientUserRecord::new(
                "KU_GUEST",
                "Wendy",
                "wendy",
                false,
                Some(dst_core::Guid(guest_guid)),
            ));
        }

        let ok: bool = host
            .lua()
            .load(
                r#"
                -- Unknown user STILL returns nil (never fabricated!)
                assert(TheNet:GetClientTableForUser("KU_INTRUDER") == nil)

                -- Registered admin Wilson resolves with admin=true and 4-float colour
                local cw = TheNet:GetClientTableForUser("KU_SIMHOST")
                assert(type(cw) == "table" and cw.userid == "KU_SIMHOST")
                assert(cw.name == "Wilson" and cw.prefab == "wilson" and cw.admin == true)
                assert(type(cw.colour) == "table" and #cw.colour == 4)
                assert(Ents[_G._w_ent:GetGUID()].Network:IsServerAdmin() == true)

                -- Registered non-admin Wendy resolves with admin=false
                local cg = TheNet:GetClientTableForUser("KU_GUEST")
                assert(type(cg) == "table" and cg.userid == "KU_GUEST")
                assert(cg.name == "Wendy" and cg.prefab == "wendy" and cg.admin == false)
                for _, ent in pairs(Ents) do
                    if ent.entity:GetPrefabName() == "wendy" then
                        assert(ent.Network:IsServerAdmin() == false)
                    end
                end

                local all = TheNet:GetClientTable()
                assert(#all == 2)
                TheNet:AnnounceDeath("Wilson was killed by Darkness.", _G._w_ent)
                assert(TheShard:GetShardId() == "1")

                -- Retiring bound entity automatically removes the client registration!
                _G._w_ent:Retire()
                assert(TheNet:GetClientTableForUser("KU_SIMHOST") == nil)
                assert(TheNet:GetClientTableForUser("KU_GUEST") ~= nil)
                assert(#TheNet:GetClientTable() == 1)
                return true
                "#,
            )
            .eval()
            .unwrap();
        assert!(ok);

        let caves_host = DstLuaHost::new(
            Arc::new(ScriptsArchive::empty()),
            HostState::new(5, ShardKind::Caves),
        )
        .unwrap();
        let caves_sid: String = caves_host
            .lua()
            .load("return TheShard:GetShardId()")
            .eval()
            .unwrap();
        assert_eq!(caves_sid, "2");
    }

    /// Regression test for `F-025` Round 3: Info-ZIP Unicode Path (`0x7075`) extra fields that
    /// alias distinct raw filenames onto the same effective `.lua` path are rejected cleanly
    /// (even though `zip 7.4.0` internally collapses them to `len() == 1`).
    #[test]
    fn f025_unicode_path_extra_field_collision_rejected() {
        let tmp = ExclusiveTempDir::new("dst_lua_f025_upath");
        let tmp_dir = tmp.path();

        let crc32 = |data: &[u8]| -> u32 {
            let mut crc = 0xFFFF_FFFFu32;
            for &b in data {
                crc ^= b as u32;
                for _ in 0..8 {
                    crc = if (crc & 1) != 0 {
                        (crc >> 1) ^ 0xEDB8_8320
                    } else {
                        crc >> 1
                    };
                }
            }
            crc ^ 0xFFFF_FFFF
        };

        // Build Info-ZIP Unicode Path extra field (tag 0x7075): ver=1 + crc32(raw_name) + utf8_name
        let build_upath_extra = |raw_name: &[u8], unicode_name: &str| -> Vec<u8> {
            let ub = unicode_name.as_bytes();
            let data_len = (1 + 4 + ub.len()) as u16;
            let mut extra = Vec::with_capacity(4 + data_len as usize);
            extra.extend_from_slice(&0x7075u16.to_le_bytes());
            extra.extend_from_slice(&data_len.to_le_bytes());
            extra.push(1u8); // version 1
            extra.extend_from_slice(&crc32(raw_name).to_le_bytes());
            extra.extend_from_slice(ub);
            extra
        };

        let entries: &[(&[u8], &[u8], Vec<u8>)] = &[
            (b"scripts/target.lua", b"return 1", Vec::new()),
            (
                b"scripts/raw_alias.lua",
                b"return 2",
                build_upath_extra(b"scripts/raw_alias.lua", "scripts/target.lua"),
            ),
        ];

        let mut out = Vec::new();
        let mut cd = Vec::new();
        for (raw_name, data, extra) in entries {
            let lfh_off = out.len() as u32;
            let len = data.len() as u32;
            let crc = crc32(data);
            out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
            out.extend_from_slice(&20u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&crc.to_le_bytes());
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&(raw_name.len() as u16).to_le_bytes());
            out.extend_from_slice(&(extra.len() as u16).to_le_bytes());
            out.extend_from_slice(raw_name);
            out.extend_from_slice(extra);
            out.extend_from_slice(data);

            cd.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&crc.to_le_bytes());
            cd.extend_from_slice(&len.to_le_bytes());
            cd.extend_from_slice(&len.to_le_bytes());
            cd.extend_from_slice(&(raw_name.len() as u16).to_le_bytes());
            cd.extend_from_slice(&(extra.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&lfh_off.to_le_bytes());
            cd.extend_from_slice(raw_name);
            cd.extend_from_slice(extra);
        }
        let cd_off = out.len() as u32;
        let cd_size = cd.len() as u32;
        out.extend_from_slice(&cd);
        out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&cd_size.to_le_bytes());
        out.extend_from_slice(&cd_off.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());

        let zip_path = tmp_dir.join("upath_dup.zip");
        std::fs::write(&zip_path, &out).unwrap();

        // Confirm `zip 7.4.0` alone collapses these 2 distinct raw names to len()==1!
        {
            let raw_za = zip::ZipArchive::new(std::fs::File::open(&zip_path).unwrap()).unwrap();
            assert_eq!(raw_za.len(), 1);
        }
        // Our pre-validated loader MUST reject it as DuplicateArchiveEntry!
        assert!(matches!(
            ScriptsArchive::load_zip(&zip_path),
            Err(LuaHostError::DuplicateArchiveEntry { ref path }) if path == "scripts/target.lua"
        ));
    }

    /// Regression test for `F-065` (Round 4): rebinding an admin `userid` from entity A to
    /// entity B clears entity A's cached `user_id`/`client_name`, revokes A's `IsServerAdmin()`,
    /// and prevents a stale `user_id` on A from inheriting B's administrator privileges.
    #[test]
    fn f065_client_rebind_and_unregister_revoke_displaced_entity_authority() {
        let host = bare_host();
        let (guid_a, guid_b): (u32, u32) = host
            .lua()
            .load(
                r#"
                local a = TheSim:CreateEntity()
                local ga = a:GetGUID()
                Ents[ga] = { entity = a, GUID = ga }
                a:SetPrefabName("wilson")
                a:AddNetwork()

                local b = TheSim:CreateEntity()
                local gb = b:GetGUID()
                Ents[gb] = { entity = b, GUID = gb }
                b:SetPrefabName("wilson")
                b:AddNetwork()

                _G._ent_a = a
                _G._ent_b = b
                return ga, gb
                "#,
            )
            .eval()
            .unwrap();

        // Bind admin userid to entity A.
        host.state()
            .borrow_mut()
            .register_client_user(ClientUserRecord::new(
                "KU_ADMIN",
                "HostA",
                "wilson",
                true,
                Some(dst_core::Guid(guid_a)),
            ));

        let a_was_admin: bool = host
            .lua()
            .load(
                r#"
                local na = Ents[_G._ent_a:GetGUID()].Network
                local nb = Ents[_G._ent_b:GetGUID()].Network
                assert(na:GetUserID() == "KU_ADMIN")
                assert(na:IsServerAdmin() == true)
                assert(nb:GetUserID() == "")
                assert(nb:IsServerAdmin() == false)
                return true
                "#,
            )
            .eval()
            .unwrap();
        assert!(a_was_admin);

        // Rebind KU_ADMIN from entity A to entity B.
        host.state()
            .borrow_mut()
            .register_client_user(ClientUserRecord::new(
                "KU_ADMIN",
                "HostB",
                "wilson",
                true,
                Some(dst_core::Guid(guid_b)),
            ));

        let rebind_ok: bool = host
            .lua()
            .load(
                r#"
                local na = Ents[_G._ent_a:GetGUID()].Network
                local nb = Ents[_G._ent_b:GetGUID()].Network
                assert(na:GetUserID() == "", "displaced entity A must have cleared user_id")
                assert(na:GetClientName() == "", "displaced entity A must have cleared client_name")
                assert(na:IsServerAdmin() == false, "displaced entity A must lose admin")
                assert(nb:GetUserID() == "KU_ADMIN")
                assert(nb:GetClientName() == "HostB")
                assert(nb:IsServerAdmin() == true)
                assert(#TheNet:GetClientTable() == 1)
                return true
                "#,
            )
            .eval()
            .unwrap();
        assert!(rebind_ok);

        // Defense-in-depth: even if entity A's `user_id` somehow still held "KU_ADMIN", the
        // reverse `c.entity_guid == Some(this.guid)` check must still deny admin on A.
        host.state()
            .borrow_mut()
            .entities
            .get_mut(dst_core::Guid(guid_a))
            .unwrap()
            .user_id = "KU_ADMIN".to_owned();
        let forged_a_admin: bool = host
            .lua()
            .load("return Ents[_G._ent_a:GetGUID()].Network:IsServerAdmin()")
            .eval()
            .unwrap();
        assert!(
            !forged_a_admin,
            "stale user_id on displaced entity must never inherit bound entity's admin status"
        );

        // Unregistering KU_ADMIN clears entity B's binding and removes the client table entry.
        assert!(host
            .state()
            .borrow_mut()
            .unregister_client_user("KU_ADMIN"));
        let unreg_ok: bool = host
            .lua()
            .load(
                r#"
                local nb = Ents[_G._ent_b:GetGUID()].Network
                assert(nb:GetUserID() == "")
                assert(nb:IsServerAdmin() == false)
                assert(TheNet:GetClientTableForUser("KU_ADMIN") == nil)
                assert(#TheNet:GetClientTable() == 0)
                return true
                "#,
            )
            .eval()
            .unwrap();
        assert!(unreg_ok);
    }

    /// Regression test for `F-025` (Round 4) + `F-074`:
    /// - Valid non-ASCII CP437 filenames (flag bit 11 clear) decode identically to `zip 7.4.0`
    ///   and pass the 1-to-1 Central Directory cross-check; CP437 + `0x7075` alias collisions fail.
    /// - Valid ZIPs with trailing bytes after EOCD still load cleanly.
    /// - Crafted archives with an earlier valid ZIP followed by a trailing EOCD/CD whose entries
    ///   fail `zip 7.4.0` parsing CANNOT fall back to the earlier unvalidated directory.
    #[test]
    fn f025_and_f074_cp437_decoding_trailing_bytes_and_cd_fallback_pinning() {
        let tmp = ExclusiveTempDir::new("dst_lua_f025_f074");
        let tmp_dir = tmp.path();

        let crc32 = |data: &[u8]| -> u32 {
            let mut crc = 0xFFFF_FFFFu32;
            for &b in data {
                crc ^= b as u32;
                for _ in 0..8 {
                    crc = if (crc & 1) != 0 {
                        (crc >> 1) ^ 0xEDB8_8320
                    } else {
                        crc >> 1
                    };
                }
            }
            crc ^ 0xFFFF_FFFF
        };

        type RawZipEntry<'a> = (&'a [u8], u16, &'a [u8], &'a [u8]);
        let build_zip_bytes = |entries: &[RawZipEntry<'_>]| -> Vec<u8> {
            let mut out = Vec::new();
            let mut cd = Vec::new();
            for (raw_name, flags, extra, data) in entries {
                let lfh_off = out.len() as u32;
                let len = data.len() as u32;
                let crc = crc32(data);
                out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
                out.extend_from_slice(&20u16.to_le_bytes());
                out.extend_from_slice(&flags.to_le_bytes());
                out.extend_from_slice(&0u16.to_le_bytes()); // Stored
                out.extend_from_slice(&0u16.to_le_bytes());
                out.extend_from_slice(&0u16.to_le_bytes());
                out.extend_from_slice(&crc.to_le_bytes());
                out.extend_from_slice(&len.to_le_bytes());
                out.extend_from_slice(&len.to_le_bytes());
                out.extend_from_slice(&(raw_name.len() as u16).to_le_bytes());
                out.extend_from_slice(&(extra.len() as u16).to_le_bytes());
                out.extend_from_slice(raw_name);
                out.extend_from_slice(extra);
                out.extend_from_slice(data);

                cd.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
                cd.extend_from_slice(&20u16.to_le_bytes());
                cd.extend_from_slice(&20u16.to_le_bytes());
                cd.extend_from_slice(&flags.to_le_bytes());
                cd.extend_from_slice(&0u16.to_le_bytes());
                cd.extend_from_slice(&0u16.to_le_bytes());
                cd.extend_from_slice(&0u16.to_le_bytes());
                cd.extend_from_slice(&crc.to_le_bytes());
                cd.extend_from_slice(&len.to_le_bytes());
                cd.extend_from_slice(&len.to_le_bytes());
                cd.extend_from_slice(&(raw_name.len() as u16).to_le_bytes());
                cd.extend_from_slice(&(extra.len() as u16).to_le_bytes());
                cd.extend_from_slice(&0u16.to_le_bytes());
                cd.extend_from_slice(&0u16.to_le_bytes());
                cd.extend_from_slice(&0u16.to_le_bytes());
                cd.extend_from_slice(&0u32.to_le_bytes());
                cd.extend_from_slice(&lfh_off.to_le_bytes());
                cd.extend_from_slice(raw_name);
                cd.extend_from_slice(extra);
            }
            let cd_off = out.len() as u32;
            let cd_size = cd.len() as u32;
            out.extend_from_slice(&cd);
            out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
            out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
            out.extend_from_slice(&cd_size.to_le_bytes());
            out.extend_from_slice(&cd_off.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out
        };

        // 1. Valid non-ASCII CP437 filenames (`0x82` -> 'é', `0x87` -> 'ç') with flags == 0
        //    plus trailing garbage bytes after EOCD MUST load cleanly!
        let mut cp437_zip = build_zip_bytes(&[
            (b"scripts/caf\x82.lua", 0, b"", b"return 'cafe'"),
            (b"Cura\x87ao.txt", 0, b"", b"ignored non-lua"),
        ]);
        cp437_zip.extend_from_slice(b"TRAILING_BYTES_NO_EOCD");
        let p_cp437 = tmp_dir.join("cp437_trailing.zip");
        std::fs::write(&p_cp437, &cp437_zip).unwrap();

        let arc = ScriptsArchive::load_zip(&p_cp437).unwrap();
        assert_eq!(arc.len(), 1);
        assert_eq!(
            arc.get("scripts/caf\u{00e9}.lua"),
            Some(&b"return 'cafe'"[..])
        );

        // 2. CP437 filename colliding with a UTF-8-flagged entry of the same decoded name fails!
        let cp437_dup = build_zip_bytes(&[
            (b"scripts/caf\x82.lua", 0, b"", b"return 1"),
            ("scripts/caf\u{00e9}.lua".as_bytes(), 1 << 11, b"", b"return 2"),
        ]);
        let p_cp437_dup = tmp_dir.join("cp437_dup.zip");
        std::fs::write(&p_cp437_dup, &cp437_dup).unwrap();
        assert!(matches!(
            ScriptsArchive::load_zip(&p_cp437_dup),
            Err(LuaHostError::DuplicateArchiveEntry { ref path }) if path == "scripts/caf\u{00e9}.lua"
        ));

        // 3. Fallback-pinning test (`F-025`): concatenate an earlier valid 3-entry ZIP with a
        //    trailing 1-entry ZIP whose CD header carries a malformed ZIP64 extra field (so our
        //    raw pre-scan parses the trailing 1-entry CD under `max_entries=1`, while `zip 7.4.0`
        //    rejects that trailing CD and would otherwise fall back to the earlier 3-entry ZIP!).
        let earlier_zip = build_zip_bytes(&[
            (b"scripts/a.lua", 0, b"", b"return 1"),
            (b"scripts/b.lua", 0, b"", b"return 2"),
            (b"scripts/c.lua", 0, b"", b"return 3"),
        ]);
        // Craft a trailing 1-entry ZIP with an unsupported ZIP64 extra field (length=2) so
        // `zip 7.4.0`'s `read_central_header` rejects it and retries earlier directories.
        let bad_z64_extra: [u8; 6] = [0x01, 0x00, 0x02, 0x00, 0xAA, 0xBB];
        let mut combined = earlier_zip.clone();
        let trailing_base = combined.len() as u32;
        let raw_name = b"scripts/x.lua";
        let data = b"return 9";
        let crc = crc32(data);
        let lfh_off = trailing_base;
        combined.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        combined.extend_from_slice(&20u16.to_le_bytes());
        combined.extend_from_slice(&0u16.to_le_bytes());
        combined.extend_from_slice(&0u16.to_le_bytes());
        combined.extend_from_slice(&0u16.to_le_bytes());
        combined.extend_from_slice(&0u16.to_le_bytes());
        combined.extend_from_slice(&crc.to_le_bytes());
        combined.extend_from_slice(&(data.len() as u32).to_le_bytes());
        combined.extend_from_slice(&(data.len() as u32).to_le_bytes());
        combined.extend_from_slice(&(raw_name.len() as u16).to_le_bytes());
        combined.extend_from_slice(&0u16.to_le_bytes());
        combined.extend_from_slice(raw_name);
        combined.extend_from_slice(data);

        let cd_off = combined.len() as u32;
        let mut cd = Vec::new();
        cd.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&crc.to_le_bytes());
        cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
        // Sentinel 0xFFFF_FFFF triggers zip 7.4.0 ZIP64 extra parsing on the truncated 2-byte
        // 0x0001 field, forcing unpinned zip 7.4.0 to fall back to the earlier 3-entry directory!
        cd.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        cd.extend_from_slice(&(raw_name.len() as u16).to_le_bytes());
        cd.extend_from_slice(&(bad_z64_extra.len() as u16).to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&lfh_off.to_le_bytes());
        cd.extend_from_slice(raw_name);
        cd.extend_from_slice(&bad_z64_extra);
        let cd_size = cd.len() as u32;
        combined.extend_from_slice(&cd);
        combined.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        combined.extend_from_slice(&0u16.to_le_bytes());
        combined.extend_from_slice(&0u16.to_le_bytes());
        combined.extend_from_slice(&1u16.to_le_bytes());
        combined.extend_from_slice(&1u16.to_le_bytes());
        combined.extend_from_slice(&cd_size.to_le_bytes());
        combined.extend_from_slice(&cd_off.to_le_bytes());
        combined.extend_from_slice(&0u16.to_le_bytes());

        let p_fallback = tmp_dir.join("fallback_trap.zip");
        std::fs::write(&p_fallback, &combined).unwrap();

        // Confirm raw `zip::ZipArchive::new` DOES fall back to the earlier 3-entry directory!
        {
            let raw_za = zip::ZipArchive::new(std::fs::File::open(&p_fallback).unwrap()).unwrap();
            assert_eq!(
                raw_za.len(),
                3,
                "unpinned zip 7.4.0 should fall back to the earlier 3-entry directory"
            );
        }
        // Our pinned loader MUST reject it instead of falling back to the earlier 3-entry ZIP!
        assert!(
            ScriptsArchive::load_zip_with_limits(&p_fallback, 1, 4096, 16384).is_err(),
            "pinned loader must refuse fallback to an earlier unvalidated directory"
        );
    }

    /// Regression test for `F-075`: `AnimState:GetBuild()` and `AnimState:GetSkinBuild()` return
    /// exact raw Lua byte strings so `SetBuild(GetBuild())` and `SetSkin(GetSkinBuild())` round-trip
    /// non-UTF-8 strings losslessly without mutating `build_hash` / `skin_build_hash`.
    #[test]
    fn f075_anim_state_get_build_and_skin_roundtrip_raw_non_utf8_bytes() {
        let host = bare_host();
        let guid: u32 = host
            .lua()
            .load(
                r#"
                local e = TheSim:CreateEntity()
                local g = e:GetGUID()
                local inst = { entity = e, GUID = g }
                Ents[g] = inst
                e:AddAnimState()

                local raw_build = "\255\254_build"
                local other_build = "\128\129_build"
                inst.AnimState:SetBuild(raw_build)
                local got_build = inst.AnimState:GetBuild()
                assert(got_build == raw_build, "GetBuild must return exact raw bytes")
                assert(got_build ~= other_build)
                -- Round-tripping GetBuild() back into SetBuild() preserves identical raw bytes!
                inst.AnimState:SetBuild(got_build)
                assert(inst.AnimState:GetBuild() == raw_build)

                local raw_skin = "\255\254_skin"
                local other_skin = "\128\129_skin"
                inst.AnimState:SetSkin(raw_skin)
                local got_skin = inst.AnimState:GetSkinBuild()
                assert(got_skin == raw_skin, "GetSkinBuild must return exact raw bytes")
                assert(inst.AnimState:IsSkinBuild(raw_skin) == true)
                assert(inst.AnimState:IsSkinBuild(other_skin) == false)
                inst.AnimState:SetSkin(got_skin)
                assert(inst.AnimState:GetSkinBuild() == raw_skin)
                assert(inst.AnimState:IsSkinBuild(raw_skin) == true)
                return g
                "#,
            )
            .eval()
            .unwrap();

        let st = host.state().borrow();
        let rec = st.entities.get(dst_core::Guid(guid)).unwrap();
        let anim = rec.anim_state.as_ref().unwrap();
        assert_eq!(anim.build_hash, dst_core::klei_hash_bytes(b"\xff\xfe_build"));
        assert_ne!(anim.build_hash, dst_core::klei_hash_bytes(b"\x80\x81_build"));
        assert_eq!(
            anim.skin_build_hash,
            dst_core::klei_hash_bytes(b"\xff\xfe_skin")
        );
        assert_ne!(
            anim.skin_build_hash,
            dst_core::klei_hash_bytes(b"\x80\x81_skin")
        );
    }

    /// Regression test for `F-068`: non-UTF-8 Lua byte strings are hashed identically from raw
    /// Lua bytes across `SetBank`, `PlayAnimation`, `SetBankAndPlayAnimation`, `PushAnimation`,
    /// `IsCurrentAnimation`, and `GetBankHash` (no lossy UTF-8 mismatch or collision).
    #[test]
    fn f068_anim_state_hashes_raw_non_utf8_bytes_consistently() {
        let host = bare_host();
        let ok: bool = host
            .lua()
            .load(
                r#"
                local e = TheSim:CreateEntity()
                local g = e:GetGUID()
                local inst = { entity = e, GUID = g }
                Ents[g] = inst
                e:AddAnimState()

                -- Two distinct non-UTF-8 byte strings that collapse to identical lossy UTF-8!
                local clip_a = "\255\254_clip"
                local clip_b = "\128\129_clip"
                local bank_a = "\255\254_bank"
                local bank_b = "\128\129_bank"

                inst.AnimState:SetBank(bank_a)
                assert(inst.AnimState:GetBankHash() == hash(bank_a))
                assert(inst.AnimState:GetBankHash() ~= hash(bank_b))

                inst.AnimState:PlayAnimation(clip_a, false)
                assert(inst.AnimState:IsCurrentAnimation(clip_a) == true)
                assert(inst.AnimState:IsCurrentAnimation(clip_b) == false)

                inst.AnimState:SetBankAndPlayAnimation(bank_b, clip_b)
                assert(inst.AnimState:GetBankHash() == hash(bank_b))
                assert(inst.AnimState:IsCurrentAnimation(clip_b) == true)
                assert(inst.AnimState:IsCurrentAnimation(clip_a) == false)
                return true
                "#,
            )
            .eval()
            .unwrap();
        assert!(ok);
    }

    /// Regression test for `F-025` (Round 5):
    /// 1. An earlier valid 3-entry ZIP + EOCD embedded INSIDE a Central Directory entry comment
    ///    triggers `zip 7.4.0`'s retry fallback (`read.rs:683-741`) on an unpinned reader, but is
    ///    completely blocked by `CdPinnedReader` masking CD entry comments to `0x00`.
    /// 2. An embedded `EOCD_SIG` inside a non-comment CD region (e.g. unknown extra field) is
    ///    rejected before `ZipArchive::new` is called.
    /// 3. An oversized ZIP64 EOCD `record_size` (`> 64 KiB`) is rejected with
    ///    `ArchiveLimitExceeded` before `zip 7.4.0` allocates the extensible data sector.
    /// 4. A valid ZIP64 archive with a bounded extensible data sector (`record_size == 64`)
    ///    loads cleanly even if its extensible sector contains `"PK\x05\x06"`.
    #[test]
    fn f025_r5_embedded_eocd_in_cd_comment_and_zip64_extensible_bounds() {
        let tmp = ExclusiveTempDir::new("dst_lua_f025_r5");
        let tmp_dir = tmp.path();

        let crc32 = |data: &[u8]| -> u32 {
            let mut crc = 0xFFFF_FFFFu32;
            for &b in data {
                crc ^= b as u32;
                for _ in 0..8 {
                    crc = if (crc & 1) != 0 {
                        (crc >> 1) ^ 0xEDB8_8320
                    } else {
                        crc >> 1
                    };
                }
            }
            crc ^ 0xFFFF_FFFF
        };

        let append_stored_lfh = |out: &mut Vec<u8>, name: &[u8], data: &[u8]| -> (u32, u32) {
            let lfh_off = out.len() as u32;
            let crc = crc32(data);
            out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
            out.extend_from_slice(&20u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&crc.to_le_bytes());
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(name.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(name);
            out.extend_from_slice(data);
            (lfh_off, crc)
        };

        let append_cd_header = |cd: &mut Vec<u8>,
                                lfh_off: u32,
                                crc: u32,
                                comp_sz: u32,
                                uncomp_sz: u32,
                                name: &[u8],
                                extra: &[u8],
                                comment: &[u8]| {
            cd.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&crc.to_le_bytes());
            cd.extend_from_slice(&comp_sz.to_le_bytes());
            cd.extend_from_slice(&uncomp_sz.to_le_bytes());
            cd.extend_from_slice(&(name.len() as u16).to_le_bytes());
            cd.extend_from_slice(&(extra.len() as u16).to_le_bytes());
            cd.extend_from_slice(&(comment.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&lfh_off.to_le_bytes());
            cd.extend_from_slice(name);
            cd.extend_from_slice(extra);
            cd.extend_from_slice(comment);
        };

        // 1. Nested 3-entry CD + EOCD embedded INSIDE an outer CD entry's comment!
        //    Outer CD entry has a truncated ZIP64 extra field so `zip 7.4.0` fails on the outer
        //    EOCD and retries backward into the CD comment!
        let mut nested_zip = Vec::new();
        let (off_a, crc_a) = append_stored_lfh(&mut nested_zip, b"scripts/a.lua", b"return 1");
        let (off_b, crc_b) = append_stored_lfh(&mut nested_zip, b"scripts/b.lua", b"return 2");
        let (off_c, crc_c) = append_stored_lfh(&mut nested_zip, b"scripts/c.lua", b"return 3");
        let (off_outer, crc_outer) =
            append_stored_lfh(&mut nested_zip, b"scripts/outer.lua", b"return 0");

        let outer_cd_off = nested_zip.len() as u32;
        let bad_z64_extra: [u8; 6] = [0x01, 0x00, 0x02, 0x00, 0xAA, 0xBB];
        let outer_name = b"scripts/outer.lua";
        // Compute exact absolute offset where the outer CD entry's comment will start!
        let comment_abs_start =
            outer_cd_off + 46 + outer_name.len() as u32 + bad_z64_extra.len() as u32;

        // Build an inner 3-entry CD + inner EOCD INSIDE the outer CD entry's comment!
        let mut inner_cd = Vec::new();
        append_cd_header(&mut inner_cd, off_a, crc_a, 8, 8, b"scripts/a.lua", b"", b"");
        append_cd_header(&mut inner_cd, off_b, crc_b, 8, 8, b"scripts/b.lua", b"", b"");
        append_cd_header(&mut inner_cd, off_c, crc_c, 8, 8, b"scripts/c.lua", b"", b"");
        let mut comment_payload = inner_cd.clone();
        comment_payload.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        comment_payload.extend_from_slice(&0u16.to_le_bytes());
        comment_payload.extend_from_slice(&0u16.to_le_bytes());
        comment_payload.extend_from_slice(&3u16.to_le_bytes());
        comment_payload.extend_from_slice(&3u16.to_le_bytes());
        comment_payload.extend_from_slice(&(inner_cd.len() as u32).to_le_bytes());
        comment_payload.extend_from_slice(&comment_abs_start.to_le_bytes());
        comment_payload.extend_from_slice(&0u16.to_le_bytes());

        let mut outer_cd = Vec::new();
        append_cd_header(
            &mut outer_cd,
            off_outer,
            crc_outer,
            8,
            0xFFFF_FFFF, // triggers zip 7.4.0 ZIP64 extra parse failure -> retry scan!
            outer_name,
            &bad_z64_extra,
            &comment_payload,
        );
        nested_zip.extend_from_slice(&outer_cd);
        nested_zip.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        nested_zip.extend_from_slice(&0u16.to_le_bytes());
        nested_zip.extend_from_slice(&0u16.to_le_bytes());
        nested_zip.extend_from_slice(&1u16.to_le_bytes());
        nested_zip.extend_from_slice(&1u16.to_le_bytes());
        nested_zip.extend_from_slice(&(outer_cd.len() as u32).to_le_bytes());
        nested_zip.extend_from_slice(&outer_cd_off.to_le_bytes());
        nested_zip.extend_from_slice(&0u16.to_le_bytes());

        let p_nested = tmp_dir.join("nested_comment_eocd.zip");
        std::fs::write(&p_nested, &nested_zip).unwrap();

        // Prove unpinned `zip 7.4.0` falls back into the CD-comment-embedded EOCD (len == 3)!
        {
            let raw_za = zip::ZipArchive::new(std::fs::File::open(&p_nested).unwrap()).unwrap();
            assert_eq!(
                raw_za.len(),
                3,
                "unpinned zip 7.4.0 should fall back to the 3-entry EOCD inside the CD comment"
            );
        }
        // Our pinned loader masks CD entry comments to 0x00 and MUST reject without fallback!
        assert!(
            ScriptsArchive::load_zip_with_limits(&p_nested, 1, 4096, 16384).is_err(),
            "pinned loader must block fallback to EOCD embedded inside a CD entry comment"
        );

        // 2. Embedded EOCD_SIG inside a non-comment CD extra field is rejected pre-ZipArchive!
        let mut extra_trap = Vec::new();
        let (off_e, crc_e) = append_stored_lfh(&mut extra_trap, b"scripts/ok.lua", b"return 1");
        let cd_off_e = extra_trap.len() as u32;
        let fake_extra: [u8; 8] = [0xEF, 0xBE, 0x04, 0x00, 0x50, 0x4B, 0x05, 0x06];
        let mut cd_e = Vec::new();
        append_cd_header(
            &mut cd_e,
            off_e,
            crc_e,
            8,
            8,
            b"scripts/ok.lua",
            &fake_extra,
            b"",
        );
        extra_trap.extend_from_slice(&cd_e);
        extra_trap.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        extra_trap.extend_from_slice(&0u16.to_le_bytes());
        extra_trap.extend_from_slice(&0u16.to_le_bytes());
        extra_trap.extend_from_slice(&1u16.to_le_bytes());
        extra_trap.extend_from_slice(&1u16.to_le_bytes());
        extra_trap.extend_from_slice(&(cd_e.len() as u32).to_le_bytes());
        extra_trap.extend_from_slice(&cd_off_e.to_le_bytes());
        extra_trap.extend_from_slice(&0u16.to_le_bytes());
        let p_extra_trap = tmp_dir.join("extra_eocd_trap.zip");
        std::fs::write(&p_extra_trap, &extra_trap).unwrap();
        assert!(matches!(
            ScriptsArchive::load_zip(&p_extra_trap),
            Err(LuaHostError::InvalidState(_))
        ));

        // Helper to build a ZIP64 archive with a given extensible data sector payload.
        let build_zip64_with_extensible = |extensible: &[u8]| -> Vec<u8> {
            let mut z = Vec::new();
            let (off_z, crc_z) = append_stored_lfh(&mut z, b"scripts/z64.lua", b"return 64");
            let cd_off_z = z.len() as u64;
            let mut cd_z = Vec::new();
            append_cd_header(
                &mut cd_z,
                off_z,
                crc_z,
                9,
                9,
                b"scripts/z64.lua",
                b"",
                b"",
            );
            z.extend_from_slice(&cd_z);

            let z64_off = z.len() as u64;
            let z64_record_size = 44u64 + extensible.len() as u64;
            // ZIP64 EOCD record (56 bytes fixed + extensible sector)
            z.extend_from_slice(&0x0606_4b50u32.to_le_bytes());
            z.extend_from_slice(&z64_record_size.to_le_bytes());
            z.extend_from_slice(&45u16.to_le_bytes()); // version made by
            z.extend_from_slice(&45u16.to_le_bytes()); // version needed
            z.extend_from_slice(&0u32.to_le_bytes()); // disk_num
            z.extend_from_slice(&0u32.to_le_bytes()); // cd_disk
            z.extend_from_slice(&1u64.to_le_bytes()); // entries on disk
            z.extend_from_slice(&1u64.to_le_bytes()); // total entries
            z.extend_from_slice(&(cd_z.len() as u64).to_le_bytes());
            z.extend_from_slice(&cd_off_z.to_le_bytes());
            z.extend_from_slice(extensible);

            // ZIP64 EOCD locator (20 bytes)
            z.extend_from_slice(&0x0706_4b50u32.to_le_bytes());
            z.extend_from_slice(&0u32.to_le_bytes());
            z.extend_from_slice(&z64_off.to_le_bytes());
            z.extend_from_slice(&1u32.to_le_bytes());

            // Standard EOCD with ZIP64 sentinels (22 bytes)
            z.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
            z.extend_from_slice(&0u16.to_le_bytes());
            z.extend_from_slice(&0u16.to_le_bytes());
            z.extend_from_slice(&0xFFFFu16.to_le_bytes());
            z.extend_from_slice(&0xFFFFu16.to_le_bytes());
            z.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
            z.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
            z.extend_from_slice(&0u16.to_le_bytes());
            z
        };

        // 3. Oversized ZIP64 EOCD `record_size` (> 64 KiB) rejected with ArchiveLimitExceeded!
        let oversized_ext = vec![0u8; 70 * 1024];
        let p_z64_big = tmp_dir.join("z64_oversized_ext.zip");
        std::fs::write(&p_z64_big, build_zip64_with_extensible(&oversized_ext)).unwrap();
        assert!(matches!(
            ScriptsArchive::load_zip(&p_z64_big),
            Err(LuaHostError::ArchiveLimitExceeded(_))
        ));

        // 4. Valid ZIP64 archive with bounded extensible sector (even containing EOCD_SIG) loads!
        let mut small_ext = vec![0x41u8; 20];
        small_ext[4..8].copy_from_slice(&[0x50, 0x4B, 0x05, 0x06]);
        let p_z64_ok = tmp_dir.join("z64_valid_small_ext.zip");
        std::fs::write(&p_z64_ok, build_zip64_with_extensible(&small_ext)).unwrap();
        let z64_arc = ScriptsArchive::load_zip(&p_z64_ok).unwrap();
        assert_eq!(z64_arc.len(), 1);
        assert_eq!(z64_arc.get("scripts/z64.lua"), Some(&b"return 64"[..]));

        // 5. `F-025` Round 6: non-sentinel classic EOCD fields (`total_entries_16 = 65534`,
        //    `cd_offset_32 = 70000`) alongside a ZIP64 locator claiming `total = 1` MUST be
        //    rejected before `ZipArchive::new` (never allowing `zip 7.4.0` to reserve 65,534
        //    entries on the classic path while preflight checks the ZIP64 count!).
        let mut z64_conflict = vec![0u8; 70_000];
        let (off_c64, crc_c64) =
            append_stored_lfh(&mut z64_conflict, b"scripts/c64.lua", b"return 1");
        let cd_off_c64 = z64_conflict.len() as u64;
        let mut cd_c64 = Vec::new();
        append_cd_header(
            &mut cd_c64,
            off_c64,
            crc_c64,
            8,
            8,
            b"scripts/c64.lua",
            b"",
            b"",
        );
        z64_conflict.extend_from_slice(&cd_c64);
        let z64_c_off = z64_conflict.len() as u64;
        z64_conflict.extend_from_slice(&0x0606_4b50u32.to_le_bytes());
        z64_conflict.extend_from_slice(&44u64.to_le_bytes());
        z64_conflict.extend_from_slice(&45u16.to_le_bytes());
        z64_conflict.extend_from_slice(&45u16.to_le_bytes());
        z64_conflict.extend_from_slice(&0u32.to_le_bytes());
        z64_conflict.extend_from_slice(&0u32.to_le_bytes());
        z64_conflict.extend_from_slice(&1u64.to_le_bytes());
        z64_conflict.extend_from_slice(&1u64.to_le_bytes());
        z64_conflict.extend_from_slice(&(cd_c64.len() as u64).to_le_bytes());
        z64_conflict.extend_from_slice(&cd_off_c64.to_le_bytes());
        // ZIP64 locator
        z64_conflict.extend_from_slice(&0x0706_4b50u32.to_le_bytes());
        z64_conflict.extend_from_slice(&0u32.to_le_bytes());
        z64_conflict.extend_from_slice(&z64_c_off.to_le_bytes());
        z64_conflict.extend_from_slice(&1u32.to_le_bytes());
        // Classic EOCD with conflicting non-sentinel count 65,534 and offset 70,000!
        z64_conflict.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        z64_conflict.extend_from_slice(&0u16.to_le_bytes());
        z64_conflict.extend_from_slice(&0u16.to_le_bytes());
        z64_conflict.extend_from_slice(&65_534u16.to_le_bytes());
        z64_conflict.extend_from_slice(&65_534u16.to_le_bytes());
        z64_conflict.extend_from_slice(&(cd_c64.len() as u32).to_le_bytes());
        z64_conflict.extend_from_slice(&70_000u32.to_le_bytes());
        z64_conflict.extend_from_slice(&0u16.to_le_bytes());
        let p_z64_conflict = tmp_dir.join("z64_non_sentinel_conflict.zip");
        std::fs::write(&p_z64_conflict, &z64_conflict).unwrap();
        assert!(matches!(
            ScriptsArchive::load_zip_with_limits(&p_z64_conflict, 16, 4096, 16384),
            Err(LuaHostError::InvalidState(_))
        ));

        // Also test sentinel offset (`0xFFFF_FFFF`) paired with conflicting non-sentinel classic
        // count (`65534` vs ZIP64 `1`) -> MUST be rejected before `ZipArchive::new`!
        let mut z64_partial_conflict = z64_conflict.clone();
        let eocd_start = z64_partial_conflict.len() - 22;
        z64_partial_conflict[eocd_start + 16..eocd_start + 20]
            .copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        let p_z64_partial = tmp_dir.join("z64_partial_sentinel_conflict.zip");
        std::fs::write(&p_z64_partial, &z64_partial_conflict).unwrap();
        assert!(matches!(
            ScriptsArchive::load_zip_with_limits(&p_z64_partial, 16, 4096, 16384),
            Err(LuaHostError::InvalidState(_))
        ));

        // 6. `F-082` Round 6: valid entry with a non-empty CD comment AND matching Info-ZIP
        //    Unicode Comment extra field (`0x6375`) MUST preserve comment bytes verbatim so
        //    `zip 7.4.0` CRC validation succeeds!
        let raw_comment = b"benign entry comment";
        let unicode_comment = "benign Unicode comment \u{00e9}".as_bytes();
        let ucom_data_len = (1 + 4 + unicode_comment.len()) as u16;
        let mut ucom_extra = Vec::with_capacity(4 + ucom_data_len as usize);
        ucom_extra.extend_from_slice(&0x6375u16.to_le_bytes()); // Info-ZIP Unicode Comment
        ucom_extra.extend_from_slice(&ucom_data_len.to_le_bytes());
        ucom_extra.push(1u8); // version 1
        ucom_extra.extend_from_slice(&crc32(raw_comment).to_le_bytes());
        ucom_extra.extend_from_slice(unicode_comment);

        let mut ucom_zip = Vec::new();
        let (off_u, crc_u) =
            append_stored_lfh(&mut ucom_zip, b"scripts/commented.lua", b"return 82");
        let cd_off_u = ucom_zip.len() as u32;
        let mut cd_u = Vec::new();
        append_cd_header(
            &mut cd_u,
            off_u,
            crc_u,
            9,
            9,
            b"scripts/commented.lua",
            &ucom_extra,
            raw_comment,
        );
        ucom_zip.extend_from_slice(&cd_u);
        ucom_zip.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        ucom_zip.extend_from_slice(&0u16.to_le_bytes());
        ucom_zip.extend_from_slice(&0u16.to_le_bytes());
        ucom_zip.extend_from_slice(&1u16.to_le_bytes());
        ucom_zip.extend_from_slice(&1u16.to_le_bytes());
        ucom_zip.extend_from_slice(&(cd_u.len() as u32).to_le_bytes());
        ucom_zip.extend_from_slice(&cd_off_u.to_le_bytes());
        ucom_zip.extend_from_slice(&0u16.to_le_bytes());
        let p_ucom = tmp_dir.join("valid_unicode_comment.zip");
        std::fs::write(&p_ucom, &ucom_zip).unwrap();

        let ucom_arc = ScriptsArchive::load_zip(&p_ucom).unwrap();
        assert_eq!(ucom_arc.len(), 1);
        assert_eq!(
            ucom_arc.get("scripts/commented.lua"),
            Some(&b"return 82"[..])
        );
    }

    /// Regression test for `F-079`: calling `Entity:AddAnimState()` repeatedly clears cached raw
    /// build/skin bytes so `GetBuild()`, `GetSkinBuild()`, `IsSkinBuild()`, and `AnimState`
    /// hashes remain 100% consistent after component replacement (including direct Rust resets).
    #[test]
    fn f079_repeated_add_anim_state_clears_raw_build_and_skin_caches() {
        let host = bare_host();
        let guid: u32 = host
            .lua()
            .load(
                r#"
                local e = TheSim:CreateEntity()
                local g = e:GetGUID()
                local inst = { entity = e, GUID = g }
                Ents[g] = inst
                e:AddAnimState()

                local old_build = "\255\254_old_build"
                local old_skin = "\255\254_old_skin"
                inst.AnimState:SetBuild(old_build)
                inst.AnimState:SetSkin(old_skin)
                assert(inst.AnimState:GetBuild() == old_build)
                assert(inst.AnimState:GetSkinBuild() == old_skin)
                assert(inst.AnimState:IsSkinBuild(old_skin) == true)

                -- Replace AnimState via repeated AddAnimState() -> must reset build & skin!
                e:AddAnimState()
                assert(inst.AnimState:GetBuild() == "", "GetBuild must reset on AddAnimState")
                assert(inst.AnimState:GetSkinBuild() == "", "GetSkinBuild must reset on AddAnimState")
                assert(inst.AnimState:IsSkinBuild(old_skin) == false)
                assert(inst.AnimState:IsSkinBuild("") == false)
                return g
                "#,
            )
            .eval()
            .unwrap();

        {
            let st = host.state().borrow();
            let rec = st.entities.get(dst_core::Guid(guid)).unwrap();
            let anim = rec.anim_state.as_ref().unwrap();
            assert!(rec.anim_build_raw.is_empty());
            assert!(rec.anim_skin_raw.is_empty());
            assert_eq!(anim.build_hash, 0);
            assert_eq!(anim.skin_build_hash, 0);
        }

        // Verify setting a fresh non-UTF-8 build/skin works and defense-in-depth hash cross-check
        // still returns empty even if `rec.anim_state` is replaced directly from Rust.
        host.lua()
            .load(
                r#"
                local inst = Ents[1]
                inst.AnimState:SetBuild("\128\129_new_build")
                inst.AnimState:SetSkin("\128\129_new_skin")
                assert(inst.AnimState:GetBuild() == "\128\129_new_build")
                assert(inst.AnimState:GetSkinBuild() == "\128\129_new_skin")
                assert(inst.AnimState:IsSkinBuild("\128\129_new_skin") == true)
                "#,
            )
            .exec()
            .unwrap();

        host.state()
            .borrow_mut()
            .entities
            .get_mut(dst_core::Guid(guid))
            .unwrap()
            .anim_state = Some(dst_anim::AnimState::new());

        let consistent: bool = host
            .lua()
            .load(
                r#"
                local inst = Ents[1]
                assert(inst.AnimState:GetBuild() == "")
                assert(inst.AnimState:GetSkinBuild() == "")
                assert(inst.AnimState:IsSkinBuild("\128\129_new_skin") == false)
                return true
                "#,
            )
            .eval()
            .unwrap();
        assert!(consistent);
    }
}
