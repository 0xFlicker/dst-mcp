# `dst-rust-sim` Frozen Rust Runtime Architecture & Wave 2 Implementation Blueprint

**Owner:** `rust-architect`  
**Status:** Frozen Wave 2 Implementation Specification  
**Target DST Reference Build:** Build **768999** (protocol `731`, `release`, `scripts.zip` = `4,133` entries / `4,118` source Lua files + `1` unreachable 32-bit bytecode file)  
**Benchmark Host:** Apple Silicon ARM64 (Apple M5 Max, 18 cores, 36 GiB RAM), `rustc 1.100.1`, `Apple clang 21.0.0`  

**Wave 1 Evidence Synthesized:**
- `docs/research/NATIVE_DEPS_AND_LUA.md` (`dep-analyst`, board `#12`, `#16`)
- `docs/research/ANIMATION_FORMAT_AND_TIMINGS.md` (`anim-researcher`, board `#10`, `#15`)
- `docs/research/PHYSICS_AND_SPATIAL.md` (`physics-researcher`, board `#9`, `#14`)
- `docs/research/MAPS_SAVES_AND_INTEGRATION.md` (`world-save-researcher`, board `#8`, `#11`)
- `docs/research/LIVE_DST_MEASUREMENTS.md` (`live-tester`, board `#17`)
- Local Rust feasibility prototypes in `.local/probes/rust_proto/{lua_bench,bullet_bench}` (`rust-architect`, board `#13`)

**Data Boundary Compliance:** Zero Klei source code, archives, binary assets, saves, credentials, or private host paths are committed to this repository. All game data (`scripts.zip`, `data/anim/*.zip`, optional `.local/textures/`, saves, `.npz` datasets) is loaded strictly at runtime from operator-supplied local paths or gitignored `.local/`.

---

## 1. Executive Summary & Hard Feasibility Verdict

Every core architectural risk identified in `docs/RUNTIME_PLAN.md`, `docs/ARCHITECTURE.md`, and `docs/VALIDATION.md` has been empirically resolved before writing the production workspace:

| Decision Area | Frozen Choice | Hard Empirical Basis |
| --- | --- | --- |
| **Lua VM** | **Patched LuaJIT 2.1 (`LJ_MAX_UPVAL = 120`, `LUAJIT_ENABLE_LUA52COMPAT` OFF)** via `mlua 0.10.5`; optional `--features lua51` (**Patched PUC Lua 5.1.5, `LUAI_MAXUPVALUES = 160`**) for differential parity | Loads **4,118 / 4,118** source DST scripts (`100%` Overworld + Caves; only `components/weather.lua:879` exceeds 60 upvalues at **73**, well below LuaJIT's `127` IR limit). Runs 1,000 real DST Hunger+Scheduler entities through `mlua` Rust `UserData` at **6.12 ms / 900 ticks (4,905× RT)** vs 46.8 ms (641× RT) on PUC Lua 5.1.5 (**7.6× speedup**, **25% less Lua heap**). Scales to **21,480× RT** across 16 threads. |
| **Native Binding Model** | **Zero-unsafe Klei `Lunar<T>` mutable class-table pattern** in `mlua 0.10.5` | `entityscript.lua:172` wraps `Entity.AddNetwork` and `components/map.lua:3` wraps `Map.SetTile` + injects **110 Lua methods** onto `_G.Map` at load time. Exporting `mlua`'s method-only `mt.__index` table as `_G.<ClassName>` passes all DST monkey-patching with **0 lines of `unsafe`** at **32.6 ns/call** and allows pure-Lua no-ops (`ProfilerPush`/`Pop`, `SoundEmitter:PlaySound`, visual setters) to be JIT-eliminated to **0 instructions**. |
| **Tick Clock & Ordering** | `GetTickTime() = (1.0f32 / 30.0f32) as f64` (`0.033333335071802139`), `WallUpdate -> Physics (2×1/60s) -> PostPhysicsWallUpdate -> Update(dt32) -> AnimManager -> LightWatcher -> PostUpdate -> Wake/Sleep` | Live server proved `FRAMES (f64) < GetTickTime() (f32)` is what makes `SGManager:Sleep` fire `FrameEvent(k)` at exact `T+k` (not `T+k+1`), and `AnimManager` running **after `Update()`** explains the Guardian leap 15-frame vs 16-tick discrepancy conclusively (`T+14` `DIR:animover` buffers `SG:animover` to `T+15` alongside Ring 1!). |
| **Physics Engine** | **Dual-Backend `PhysicsBackend` trait**: default pure-Rust **`FastDstPhysics`** + optional `--features bullet3` **`Bullet3Backend`** (3 unity `.cpp` files via `cc`, zero CMake); **`rapier3d` rejected** | ARM64 3-way benchmark (5k ticks w/ contact extraction): `FastDstPhysics` = **0.36 / 12.9 / 33.6 µs/tick** (14/100/300 caps) with **0.1–0.4 µs clone reset**; Bullet3 C++ FFI = **4.33 / 72.4 / 274.9 µs/tick** (beats Rapier3D's 9.66 / 109.0 / 322.0 µs/tick at every scale while matching DST's actual engine!). Live probes locked exact `dt_sub = 1/60s`, `g = -40.0 u/s²`, Bullet `[0,1]` damping clamp, 3D capsule geometry, and pre-impact `life=1` callback velocity. |
| **Spatial Queries** | `SpatialGrid(cell = 16.0u)` + `u128` hot-tag bitset (`TagInterner`), **3D Euclidean `<= r`**, origin-based, case-insensitive tags, bucket move-recency tie-break | Measured **0.11 / 0.39 / 0.88 µs/query** (N = 500 / 5k / 15k) with 100% parity against exhaustive scan. Live server proved 3D Euclidean (`dx²+dy²+dz² <= r²`), `mustoneof = {}` matches all, and immediate same-tick mutation visibility. |
| **Animation** | Shared immutable `Arc<AnimCatalog>` (~0.8 MiB core + 8.8 MiB BBs + 0.6 MiB build symbols + lazy per-bank symbol transforms) + ~128 B cloneable `AnimState` | Clean-room parser verified **2,895/2,895 `anim.bin` v4** and **6,582/6,582 `build.bin` v6** across all 7,121 archives with 0 failures. Live probes verified facing-dependent clip lengths, `GetSymbolPosition`, `GetVisualBB`, looping `anim_done` latch, and `SetPercent` freeze on `nullrenderer`. |
| **World & Lighting** | Unified `WorldSource` (`DstSave` Overworld+Caves, `.npz` MapUNet, `DSTCA001` combat banks, `dst_arena_v1` JSON) + exact `Light`/`LightWatcher` formula (`max_err <= 7.55e-8`) | Live saves locked 9-byte `VRSN\0` + `ver=1` map buffers, raw `2*W*H` `GroundCreep`, 3-byte RakNet player session + `MapExplorer` tail, `+1.0u` coastline overhang, and exact `L(d) = luma * I^((d/R)^(-F/ln(I)))` attenuation. |
| **RL, Replay & Viewer** | Strict `ZeroCheatView` -> real `RPC_HANDLERS` + Lag-Comp-OFF FIFO RTT queue; `DSTRPL01` zstd chunked replay (`<1 ms` seek); zero-dep Rust HTTP + HTML5 Canvas viewer (`<2 ms` scrub) | Hosts unmodified `dst-mcp` `combat_lua_runtime.lua` (965D/44v), `ag_lua_runtime.lua` (196D/18v), and dual `MapUNet` (`127.0.0.1:8768` + in-Lua `MobileUNet-64`). |

---

## 2. Phase A Prototype Benchmark Record

All prototypes were compiled and executed in `.local/probes/rust_proto/` on Apple M5 Max (`arm64-apple-darwin`, `rustc 1.100.1`, `--release`, offline sandboxed builds).

### 2.1 Lua VM & `mlua` Crossing Benchmarks (`lua_bench`)

**Script Parse Coverage (`scripts.zip`, 49.20 MiB uncompressed, 4,119 `.lua` entries):**

| Runtime Configuration | Scripts Loaded | Parse Time | Throughput | Failures | 115-Upvalue Hot Loop |
| --- | ---: | ---: | ---: | --- | --- |
| Stock `mlua` PUC Lua 5.1.5 (`LUAI_MAXUPVALUES=60`) | 4,117 / 4,119 | 417.98 ms | 117.7 MiB/s | `weather.lua` (>60 upvals), `nis/xbnyn.lua` (32-bit bc) | Rejected |
| Stock `mlua` LuaJIT 2.1 (`LJ_MAX_UPVAL=60`) | 4,117 / 4,119 | 347.04 ms | 141.8 MiB/s | `weather.lua` (>60 upvals), `nis/xbnyn.lua` (32-bit bc) | Rejected |
| **Patched PUC Lua 5.1.5 (`LUAI_MAXUPVALUES=200`)** | **4,118 / 4,119** | 420.78 ms | 116.9 MiB/s | `nis/xbnyn.lua` only (unreachable, 0 callers) | **Exact pass** |
| **Patched LuaJIT 2.1 (`LJ_MAX_UPVAL=120`)** | **4,118 / 4,119** | **344.70 ms** | **142.7 MiB/s** | `nis/xbnyn.lua` only (unreachable, 0 callers) | **Exact pass (JIT=ON)** |

**1,000-Entity DST `Hunger` + `scheduler.lua` Benchmark (3 × 900-tick windows = 30s sim each, verifying exact hunger `100,99,98,97 -> 70,40,10`):**

| Runtime & Mode | Binding Layer | +1,000 Ents Lua Heap | Mean 900-Tick Wall | Speed vs Real Time |
| --- | --- | ---: | ---: | ---: |
| Patched PUC Lua 5.1.5 | Pure Lua Mock | 3,806.4 KiB | 46.27 ms | 648× RT |
| Patched PUC Lua 5.1.5 | **Real `mlua` `UserData`** | 3,930.9 KiB | 46.83 ms | 641× RT |
| Patched LuaJIT 2.1 (`JIT=OFF`) | Pure Lua Mock | 2,758.5 KiB | 23.33 ms | 1,286× RT |
| Patched LuaJIT 2.1 (`JIT=OFF`) | **Real `mlua` `UserData`** | 2,891.3 KiB | 22.30 ms | 1,345× RT |
| Patched LuaJIT 2.1 (`JIT=ON`) | Pure Lua Mock | 2,785.4 KiB | 6.72 ms | 4,467× RT |
| **Patched LuaJIT 2.1 (`JIT=ON`)** | **Real `mlua` `UserData`** | **2,924.1 KiB** | **6.12 ms** | **4,905× RT** |

**Isolated `mlua 0.10.5` Rust↔Lua FFI Crossing Latencies & Multi-World Scaling (Patched LuaJIT 2.1):**
- `GetTime()` scalar Rust fn: **10.8–11.4 ns/call** (PUC 5.1.5: 14.0 ns)
- `Lunar<Transform>:GetWorldPosition()` (zero-unsafe mutable `_G.Transform` class table, 3-float return): **32.6 ns/call** (PUC 5.1.5: 39.4 ns)
- `Entity:HasTag("player")` (`UserData` + string lookup): **41.6 ns/call** (PUC 5.1.5: 48.3 ns)
- `Lua -> Rust -> Lua` callback roundtrip: **39.3 ns/call** (PUC 5.1.5: 54.1 ns)
- `FindEntities(20 ents -> Lua table)` table allocation + population: **706.1 ns/call** (PUC 5.1.5: 790.9 ns)
- 24-module core bootstrap (`FINDINGS.md` set): **24/24 loaded in 4.06 ms**, Lua heap `35.5 -> 637.4 KiB (+601.9 KiB)`, Process MaxRSS `+1.5 MiB`.
- Parallel multi-world scaling (1,000 Hunger ents × 1,800 ticks = 60s sim per independent OS thread):
  - `1` worker: **3,619× RT** (`60.3 sim-hr/min`, `2.7 MiB` Lua heap)
  - `4` workers: **12,953× RT** (`215.9 sim-hr/min`, `10.8 MiB` Lua heap)
  - `8` workers: **17,098× RT** (`285.0 sim-hr/min`, `21.6 MiB` Lua heap)
  - `16` workers: **21,480× RT** (`358.0 sim-hr/min`, `43.2 MiB` Lua heap)

### 2.2 3-Way Physics Backend Scaling Benchmarks (`bullet_bench`)

5,000 fixed 30 Hz ticks with full contact manifold extraction (`body_a`, `body_b`, `pos_a`, `pos_b`, `normal_b`, `lifetime`) and 50-cycle world reset measurement:

| Workload | Bullet3 C++ FFI (3 Unity Files, Zero CMake) | Rapier3D 0.22 (Rust) | Pure-Rust DST Solver |
| --- | --- | --- | --- |
| **AG Arena / Small Combat (6 static + 8 dyn = 14 caps)** | **4.33 µs/tick** (7,707× RT) / reset 85.6 µs | 9.66 µs/tick (3,450× RT) / reset 4.7 µs | **0.36 µs/tick** (91,808× RT) / reset **0.1 µs** |
| **Busy Camp / Mob Fight (20 static + 80 dyn = 100 caps)** | **72.37 µs/tick** (461× RT) / reset 93.3 µs | 108.97 µs/tick (306× RT) / reset 15.7 µs | **12.89 µs/tick** (2,586× RT) / reset **0.2 µs** |
| **Dense Populated Region (100 static + 200 dyn = 300 caps)** | **274.94 µs/tick** (121× RT) / reset 286.0 µs | 321.98 µs/tick (104× RT) / reset 46.8 µs | **33.61 µs/tick** (992× RT) / reset **0.4 µs** |

**Build feasibility verdict:** Upstream Bullet3's core (`src/LinearMath`, `src/BulletCollision`, `src/BulletDynamics`) ships official 3-file unity builds (`btLinearMathAll.cpp`, `btBulletCollisionAll.cpp`, `btBulletDynamicsAll.cpp`) that compile cleanly on macOS ARM64 with `cc` crate in **~4–9 seconds with zero CMake dependency** and beat `rapier3d` by 1.2×–2.2× across every scale. Meanwhile `FastDstPhysics` beats Bullet3 by **5.6×–12×** with **<1 µs** clone-based resets.

---

## 3. Final Lua Runtime & DST-Lua Compatibility Strategy

### 3.1 VM Selection & Patch Distribution

1. **Primary VM (default):** **LuaJIT 2.1 (`LJ_MAX_UPVAL = 120`, `LUAJIT_ENABLE_LUA52COMPAT` OFF)** via `mlua = "0.10.5"` (`features = ["luajit", "vendored"]`).
   - Why `120` is architecturally safe: `luajit2/src/lj_record.c:1782` packs `(uv << 8) | hash` into a 16-bit `IRRef1` (`< REF_BIAS = 0x8000`), giving a hard architectural ceiling of `127`. Setting `LJ_MAX_UPVAL = 120` clears `components/weather.lua:879` (**73 upvalues**) with **47 upvalues of headroom** for future DST patches (`player_common.lua` is currently 57, `beefalo.lua` 56) while staying safely below `127` on both ARM64 (`asm_uref` scaled 12-bit offset) and x86_64.
   - Packaging: Provide workspace-local MIT-licensed `crates/dst-luajit-src/` (vendoring only `luajit-src`'s `src/`, `luajit2/src/`, `luajit2/dynasm/`, `luajit2/COPYRIGHT`, `luajit2/Makefile`, ~4.3 MiB, with the audited 1-line `lj_def.h` diff `#define LJ_MAX_UPVAL 120`) wired in the root `Cargo.toml` via `[patch.crates-io] luajit-src = { path = "crates/dst-luajit-src" }`. Result: single-command `cargo build --release` works completely offline with zero external setup and zero modification to Klei's Lua scripts.
2. **Optional Reference Parity VM (`--features lua51`):** **PUC Lua 5.1.5 (`LUAI_MAXUPVALUES = 160`)** via MIT-licensed `crates/dst-lua51-src/` (~532 KiB, 1-line `luaconf.h` diff matching Klei's exact Mach-O `0xA0` limit) wired via `[patch.crates-io] lua-src = { path = "crates/dst-lua51-src" }`. Used in CI differential tests to isolate any LuaJIT `pairs()` iteration-order or JIT trace discrepancy.

### 3.2 Mandatory DST-Lua Dialect Shims & Exact Builtins (Live-Verified `#17`)

Every item below MUST be initialized by `dst-lua` from Rust/C (so `debug.getinfo(2, "S").what == "C"` passes `strict.lua`) **before** any DST script loads:

1. **Clock Precision (CRITICAL):**
   - `TheSim:GetTickTime()` returns **`(1.0f32 / 30.0f32) as f64 = 0.033333335071802139`** (exact `f32` promotion, NOT `f64(1/30)`!).
   - `GetTime()` returns `(tick as f64) * ((1.0f32 / 30.0f32) as f64)`.
   - Preserves `FRAMES < GetTickTime()` so `SGManager:Sleep` schedules `FrameEvent(k)` at exact `T + k` instead of `T + k + 1`.
2. **Unsigned 32-bit `_G.bit` Library (CRITICAL):**
   - Live DST `bit` (`band`, `bor`, `bxor`, `bnot`, `lshift`, `rshift` — 6 ops, no `arshift`) returns **unsigned 32-bit** numbers (`bit.bnot(0) = 4294967295`, `bit.lshift(1,31) = 2147483648`, `bit.rshift(-1,1) = 2147483647`, `bit.band(-1,0xff) = 255`).
   - **Do NOT alias LuaJIT's signed `require("bit")` directly!** Wrap LuaJIT's `bit` with a 1-line unsigned normalization `if r < 0 then r = r + 4294967296 end` (JIT-compiles to 2 native instructions) or register Rust `u32 as f64` functions on `--features lua51`.
3. **Lua 5.0/5.1 Stdlib & Sandbox Parity:**
   - `string.gfind = string.gmatch` (required by `scripts/util.lua:1337`).
   - `math.mod = math.fmod` (defensive compat).
   - Restrict `os` to `{ clock, date, difftime, time }` (deterministic sim-seeded time overrides).
   - Override `math.random` and `math.randomseed` with `dst-core::DeterministicRng` (Xoshiro256** / SplitMix64) so runs are bit-identical across macOS ARM64 and Linux x86_64.
   - Note on `LUA_COMPAT_VARARG` implicit `arg`: LuaJIT 2.1 omits implicit `arg` even with `LUAJIT_ENABLE_LUA52COMPAT` OFF (verified empirically in `lunar_proto.rs`). Across all 4,118 scripts, only 3 non-gameplay functions use implicit `arg` (`mods.lua:154` [mod loader, bypassed when `MODS_ENABLED = false` and by `dst-rl`'s direct client sandbox], `consolecommands.lua:1204`, `debugcommands.lua:1929`). If `MODS_ENABLED = true` is ever used under LuaJIT, `dst-lua`'s loader may optionally patch `mods.lua:154` `local arg = {...}; arg.n = select('#', ...)` in memory, or run `--features lua51`.
4. **Raw-Byte In-Memory `scripts.zip` Loader:**
   - `kleiloadlua(path, ...)` and `package.loaders[2]` load chunks directly from an `Arc<ScriptsArchive>` (`HashMap<String, Vec<u8>>` loaded once per process) passing raw **`&[u8]`** to `lua.load(bytes)` — NEVER UTF-8 `&str` (`scripts/easing.lua` contains a Latin-1 `0xA9` comment byte).
   - `scripts/nis/xbnyn.lua` (32-bit Lua 5.1 bytecode, 0 callers) is explicitly rejected with a clear `UnsupportedBytecode` error if ever requested.
5. **Exact Klei C Builtins (Verified Against `#17` Live Vectors):**
   - `hash(s)` & `smallhash(s)`: identical 32-bit case-insensitive lowercase SDBM (`dst_core::klei_hash`, exact match on `""=0`, `"axe"=809237966`, `"wilson"=75779832`, `"minotaur"=2248347495`, `"rook"=4011903417`).
   - `toarray(...)`: 1-indexed Lua table preserving nil holes, `t.n = nil` (`toarray(1, nil, 3) -> {[1]=1, [3]=3}`).
   - `toarrayornil(...)`: returns `nil` if 0 args OR every arg is `nil`; otherwise sparse 1-indexed table (`toarrayornil(false) -> {[1]=false}`, `toarrayornil(nil, 20) -> {[2]=20}`, `t.n = nil`).
   - `anglediff(a, b)`: `f32` signed `a - b` wrapped into `(-180.0, 180.0]` (`(0,90) -> -90.0`, `(350,10) -> -20.0`, `(0,180) -> 180.0`).
   - `perlin(x, y, z)`: classic improved 3D Perlin noise mapped to `[0, 1]` via `0.5 + 0.5 * noise(x, y, z)` calibrated against `#17` vectors `(0,0,0)=0.5`, `(0.1,0.2,0.3)=0.6756146244`, `(1.5,2.5,3.5)=0.5625`.
   - `stringidsorter(a, b)`: deterministic byte-order `a < b`; `walltime()`; `kleifileexists(path)`; `utf8{char,strlen,substr,strtoupper,strtolower}`; `createTable`; `tracked_assert = assert`; `VisitURL` (no-op).
   - Boot globals: `PLATFORM = "LINUX_STEAM"`, `DIST_PLATFORM = "STEAM"`, `CONFIGURATION = "PRODUCTION"`, `BRANCH = "release"`, `APP_VERSION = "768999"`, `MODS_ENABLED = false`, `CONSOLE_ENABLED = true`, `RUN_GLOBAL_INIT = false`, `Ents = {}`, `json_settings = "{}"`, `_TRACEBACK = debug.traceback`.

### 3.3 Zero-Unsafe `Lunar<T>` Binding Pattern & JIT No-Op Elimination

Every native C++ proxy class (`Sim`, `Entity`, `Transform`, `AnimState`, `Physics`, `PhysicsWaker`, `Map`, `TileGroupManager`, `Pathfinder`, `RoadManager`, `GroundCreep`, `GroundCreepEntity`, `Light`, `LightWatcher`, `Network`, `NetworkProxy`, `ShardProxy`, `MapExplorer`, `MiniMap`, `MiniMapEntity`, `Follower`, `SoundEmitter`, plus Tier-2 stubs and 15 `net_*` classes) uses the verified zero-unsafe `Lunar<T>` helper:

```rust
/// Registers `T` (which MUST implement `UserData::add_methods` ONLY — no `add_fields`!)
/// so `mlua` constructs a mutable Lua table as `metatable.__index`, then exports that
/// exact table to `_G[class_name]`. Pure-Lua no-ops can be written directly onto the
/// returned `Table` so LuaJIT eliminates them to 0 machine instructions!
pub fn export_lunar_class<T: mlua::UserData + 'static>(
    lua: &mlua::Lua,
    class_name: &str,
    sample: T,
    lua_noops: &[&str],
) -> mlua::Result<mlua::Table> {
    let ud = lua.create_userdata(sample)?;
    let index_tbl: mlua::Table = ud.metatable()?.get("__index")?;
    if !lua_noops.is_empty() {
        let noop: mlua::Function = lua.load("return function() end").eval()?;
        for &name in lua_noops {
            index_tbl.raw_set(name, noop.clone())?;
        }
    }
    lua.globals().set(class_name, index_tbl.clone())?;
    Ok(index_tbl)
}
```

- **Guaranteed Compatibility:**
  - `entityscript.lua:172` wraps `Entity.AddNetwork` directly on `_G.Entity`.
  - `components/map.lua:3` wraps `Map.SetTile` and injects all **110 Lua `Map:*` methods** directly onto `_G.Map`.
  - `Entity:Add<Comp>()` attaches the native component to `SimWorld`, assigns `Ents[guid].<Comp> = ud` (when `Ents[guid]` exists), and returns `ud`.
- **Zero-FFI No-Op Optimization:** High-frequency non-gameplay calls (`TheSim:ProfilerPush`/`Pop`, `SoundEmitter:PlaySound`/`KillSound`/`SetParameter`/`SetVolume`, `AnimState` shader/bloom/hue/erosion/tint-only setters, `DynamicShadow:SetSize`/`Enable`, `VFXEffect:*`) are installed as pure-Lua `function() end` closures on `_G.<ClassName>` so LuaJIT inlines and eliminates them completely!

---

## 4. Frozen Multi-Crate Rust Workspace Architecture

### 4.1 Directory Layout & Strict Acyclic Dependency DAG

```text
dst-rust-sim/
├── Cargo.toml                     # Workspace root + [patch.crates-io] for dst-luajit-src / dst-lua51-src
├── crates/
│   ├── dst-luajit-src/            # Vendored MIT LuaJIT 2.1 (1-line LJ_MAX_UPVAL=120 patch)
│   ├── dst-lua51-src/             # Vendored MIT Lua 5.1.5 (1-line LUAI_MAXUPVALUES=160, --features lua51)
│   ├── dst-core/                  # L0: GUID, EntityId, TagInterner, DeterministicRng, Clock, Math/Vec3, Hash
│   ├── dst-anim/                  # L1: Zero-texture anim.bin v4 & build.bin v6 loader + virtual AnimState
│   ├── dst-physics/               # L1: PhysicsBackend trait, FastDstPhysics, optional Bullet3Backend, SpatialIndex
│   ├── dst-world/                 # L1: DST saves, .npz, DSTCA001, Map/Tiles/Roads/Topology/Creep/Pathfinder/Light/MapExplorer
│   ├── dst-lua/                   # L2: mlua host, Lunar<T> bindings, netvars, in-memory scripts.zip loader
│   ├── dst-sim/                   # L3: World runtime, exact 11-step tick pipeline, Overworld/Caves/Arena bootstrap
│   ├── dst-replay/                # L2/L3: DSTRPL01 chunked zstd recorder/reader, legacy importers, first-divergence diff
│   ├── dst-viewer/                # L4: Zero-dep Rust HTTP/1.1 server + vanilla HTML5 Canvas UI + optional local KTEX extractor
│   └── dst-rl/                    # L4: ZeroCheatView, RPC_HANDLERS + Lag-Comp-OFF queue, Combat/AG/MapUNet adapters, C-ABI/CLI
├── docs/research/                 # Wave 1 research reports + this ARCHITECTURE_SPEC.md
└── .local/                        # Gitignored local probes, saves, textures, replays, scripts.zip
```

**Strict Dependency Graph (Acyclic, Maximally Parallelizable in Wave 2):**

```mermaid
flowchart TD
    CORE[dst-core]
    ANIM[dst-anim] --> CORE
    PHYS[dst-physics] --> CORE
    WORLD[dst-world] --> CORE
    WORLD --> PHYS
    REPLAY[dst-replay] --> CORE
    REPLAY --> WORLD
    LUA[dst-lua] --> CORE
    LUA --> ANIM
    LUA --> PHYS
    LUA --> WORLD
    SIM[dst-sim] --> CORE
    SIM --> ANIM
    SIM --> PHYS
    SIM --> WORLD
    SIM --> LUA
    SIM --> REPLAY
    VIEWER[dst-viewer] --> CORE
    VIEWER --> REPLAY
    RL[dst-rl] --> CORE
    RL --> WORLD
    RL --> LUA
    RL --> SIM
    RL --> REPLAY
```

*(Note: `dst-world` depends on `dst-physics` ONLY for `TileWallSegment` / `CollisionMask` value types — or even cleaner, place `TileWallSegment` and `collision::*` bitmask constants in `dst-core` so **`dst-anim`, `dst-physics`, `dst-world`, and `dst-replay` have ZERO mutual dependencies and compile + develop 100% in parallel on top of `dst-core`!** We freeze `collision::*` and `TileWallSegment` in `dst-core` below for maximum Wave 2 parallelism!)*

**Cleaned Parallel Dependency Graph (Layer-by-Layer):**
- **Layer 0:** `dst-core`, `dst-luajit-src`, `dst-lua51-src`
- **Layer 1 (100% Parallel!):** `dst-anim` (`dst-core`), `dst-physics` (`dst-core`), `dst-world` (`dst-core`), `dst-replay` (`dst-core`)
- **Layer 2:** `dst-lua` (`dst-core`, `dst-anim`, `dst-physics`, `dst-world`), `dst-viewer` (`dst-core`, `dst-replay`)
- **Layer 3:** `dst-sim` (`dst-core`, `dst-anim`, `dst-physics`, `dst-world`, `dst-lua`, `dst-replay`)
- **Layer 4:** `dst-rl` (`dst-core`, `dst-world`, `dst-lua`, `dst-sim`, `dst-replay`)

---

## 5. Exact Frozen Crate Contracts, Data Types & Trait Signatures

All Wave 2 builders implement **exactly** these public types and traits. Changes to any signature below require coordinator approval before merging.

### 5.1 Crate 1: `dst-core`

**Purpose:** Zero-dependency foundation shared by every crate. Deterministic math, IDs, interned case-insensitive tags, tick clock, PRNG, hashes, and shared geometric/collision primitives.

```rust
pub const TICK_RATE_HZ: u32 = 30;
/// Exact live DST `TheSim:GetTickTime()` value: `f32(1.0 / 30.0)` promoted to `f64`
/// (`0.033333335071802139`). Strictly greater than Lua `FRAMES = 1.0f64 / 30.0f64`!
pub const TICK_DT_F32: f32 = 1.0f32 / 30.0f32;
pub const TICK_DT_F64: f64 = TICK_DT_F32 as f64;
pub const PHYSICS_SUBSTEP_DT: f32 = 1.0f32 / 60.0f32;
pub const PHYSICS_SUBSTEPS_PER_TICK: u32 = 2;
pub const TILE_SCALE: f32 = 4.0;
pub const HALF_TILE_SCALE: f32 = 2.0;
pub const WAKE_RADIUS_SQ: f32 = 4096.0;    // 64.0^2 (2D XZ, live verified #17)
pub const SLEEP_RADIUS_SQ: f32 = 5898.24;  // 76.8^2 (1.2 * 64.0, live verified #17)
pub const PLAYER_REVEAL_RADIUS: f32 = 30.0;

/// Monotonic DST entity GUID (1-based; never reused within a session).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Guid(pub u32);

/// Generational dense arena handle for O(1) Rust component storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EntityId {
    pub index: u32,
    pub generation: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TileWallSegment {
    pub ax: f32,
    pub az: f32,
    pub bx: f32,
    pub bz: f32,
    pub height: f32,
}

/// Exact DST `COLLISION.*` bitmasks (`scripts/constants.lua`).
pub mod collision {
    pub const GROUND: u32            = 32;
    pub const BOAT_LIMITS: u32       = 64;
    pub const LAND_OCEAN_LIMITS: u32 = 128;
    pub const LIMITS: u32            = BOAT_LIMITS | LAND_OCEAN_LIMITS; // 192
    pub const WORLD: u32             = GROUND | LIMITS;                 // 224
    pub const ITEMS: u32             = 256;
    pub const OBSTACLES: u32         = 512;
    pub const CHARACTERS: u32        = 1024;
    pub const FLYERS: u32            = 2048;
    pub const SANITY: u32            = 4096;
    pub const SMALLOBSTACLES: u32    = 8192;
    pub const GIANTS: u32            = 16384;
}

/// Case-insensitive tag interner (live verified #17: tags are ASCII case-insensitive).
/// Tags 0..127 map directly into an inline `u128` hot bitmask for O(1) spatial filtering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TagId(pub u32);

#[derive(Clone, Debug, Default)]
pub struct TagSet {
    pub hot_bits: u128,
    pub overflow: Vec<TagId>, // kept sorted, typically empty
}

pub struct TagInterner { /* lowercase String <-> TagId */ }
impl TagInterner {
    pub fn new() -> Self;
    pub fn intern(&mut self, tag: &str) -> TagId;
    pub fn lookup(&self, tag: &str) -> Option<TagId>;
}

/// Simulation clock tracking exact sim tick, static tick, and phase.
#[derive(Clone, Copy, Debug, Default)]
pub struct SimClock {
    pub tick: u64,
    pub static_tick: u64,
    pub paused: bool,
}
impl SimClock {
    #[inline] pub fn time(&self) -> f64 { (self.tick as f64) * TICK_DT_F64 }
    #[inline] pub fn static_time(&self) -> f64 { (self.static_tick as f64) * TICK_DT_F64 }
    #[inline] pub fn tick_time(&self) -> f64 { TICK_DT_F64 }
}

/// Deterministic cross-platform PRNG (Xoshiro256** seeded via SplitMix64).
#[derive(Clone, Debug)]
pub struct DeterministicRng { /* state: [u64; 4] */ }
impl DeterministicRng {
    pub fn seed_from_u64(seed: u64) -> Self;
    pub fn next_u64(&mut self) -> u64;
    pub fn next_f64(&mut self) -> f64;            // [0.0, 1.0)
    pub fn range_i64(&mut self, lo: i64, hi: i64) -> i64; // inclusive [lo, hi] for Lua math.random(m, n)
}

/// Klei 32-bit ASCII-lowercase SDBM hash (verified 0 mismatches across 9,477 anim/build files
/// and live server `hash()` / `smallhash()` test vectors in #17!).
pub fn klei_hash(s: &str) -> u32;

/// Live-verified `anglediff(a, b)` in single-precision f32, wrapped to (-180, 180].
pub fn anglediff_f32(a: f32, b: f32) -> f32;

/// Live-verified 3D Perlin noise returning [0.0, 1.0] (`perlin(0,0,0) = 0.5`).
pub fn klei_perlin(x: f64, y: f64, z: f64) -> f64;
```

### 5.2 Crate 2: `dst-anim`

**Purpose:** Zero-texture `anim.bin` v4 + `build.bin` v6 parser from installed DST `data/` and deterministic per-entity `AnimState` state machine matching every live probe in `#17` §6.

```rust
use dst_core::klei_hash;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Facing {
    Right = 0, Up = 1, Left = 2, Down = 3,
    UpRight = 4, UpLeft = 5, DownRight = 6, DownLeft = 7, None = 8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FacingModel { NoFaced, TwoFaced, FourFaced, SixFaced, EightFaced }

#[derive(Clone, Copy, Debug)]
pub struct ClipMeta {
    pub facing_mask: u8,
    pub num_frames: u32,
    pub frame_rate: f32, // MUST NOT assume 30fps! 88 clips use 12/24/25/27 fps!
    pub bb_offset: u32,
}
impl ClipMeta {
    #[inline] pub fn length_secs(&self) -> f32 { (self.num_frames as f32) / self.frame_rate }
}

#[derive(Clone, Copy, Debug)]
pub struct SymbolTransform {
    pub m_a: f32, pub m_b: f32, pub m_c: f32, pub m_d: f32,
    pub m_tx: f32, pub m_ty: f32, pub z_index: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnimEventKind { AnimOver, AnimQueueOver }

pub struct AnimCatalog { /* immutable Arc-shareable across all parallel worlds */ }
impl AnimCatalog {
    pub fn empty() -> Self;
    /// Loads `data/anim/*.zip` and `data/databundles/anim_dynamic.zip` skipping 40B elements (~0.8 MiB core).
    pub fn load_from_dst_data_dir(data_dir: &Path, load_frame_bbs: bool) -> Result<Self, AnimError>;
    pub fn insert_anim_bin(&mut self, bytes: &[u8]) -> Result<(), AnimError>;
    pub fn insert_build_bin(&mut self, bytes: &[u8]) -> Result<(), AnimError>;
    pub fn resolve_clip(&self, bank_hash: u32, anim_hash: u32, facing: Facing) -> Option<&ClipMeta>;
    pub fn frame_bb(&self, clip: &ClipMeta, frame: u32) -> Option<[f32; 4]>;
    pub fn build_has_symbol(&self, build_hash: u32, symbol_hash: u32) -> bool;
    /// Lazily parses per-bank 40B elements on first call (live-verified on `bishop` `shot_marker`!).
    /// Exact `nullrenderer` scale (#21): `1.0 / 150.0` world units per art pixel — `GetVisualBB()`
    /// equals `anim.bin` frame bbox `/ 150.0`, and `GetSymbolPosition()` projects `(m_tx/150, -m_ty/150)`
    /// via the server default `followcamera` billboard basis (`heading = 45°`, `pitch = 42.857°`,
    /// verified `<= 0.0003 u` against live `bishop` `shot_marker`).
    pub fn symbol_transform(
        &self, bank_hash: u32, anim_hash: u32, facing: Facing, frame: u32, symbol_hash: u32,
    ) -> Option<SymbolTransform>;
}

#[derive(Clone, Debug)]
pub struct AnimState { /* ~128B per entity; Clone-friendly for instant snapshots */ }
impl AnimState {
    pub fn new() -> Self;
    pub fn set_bank(&mut self, bank_hash: u32);
    pub fn set_build(&mut self, build_hash: u32, build_name: String);
    pub fn play_animation(&mut self, anim_hash: u32, looping: bool);
    pub fn push_animation(&mut self, anim_hash: u32, looping: bool);
    pub fn set_frame(&mut self, catalog: &AnimCatalog, frame: i32);
    pub fn set_time(&mut self, time_secs: f32);
    /// Live-verified (#17): freezes clip (`paused = true`, `anim_done = true`, never fires `animover`,
    /// `get_current_animation_time()` returns `pct` directly while in percent mode!).
    pub fn set_percent(&mut self, anim_hash: u32, pct: f32);
    pub fn set_delta_time_multiplier(&mut self, mult: f32);
    pub fn fast_forward(&mut self, catalog: &AnimCatalog, dt: f32, out_events: &mut Vec<AnimEventKind>);
    pub fn pause(&mut self);
    pub fn resume(&mut self);
    pub fn update_facing(&mut self, yaw_deg: f32, model: FacingModel);

    pub fn is_current_animation(&self, anim_hash: u32) -> bool;
    pub fn anim_done(&self) -> bool;
    /// Always returns unscaled `num_frames / frame_rate` (live-verified #17: unaffected by delta_time_mult!).
    pub fn get_current_animation_length(&self, catalog: &AnimCatalog) -> f32;
    pub fn get_current_animation_time(&self) -> f32;
    pub fn get_current_animation_frame(&self, catalog: &AnimCatalog) -> i32;
    pub fn get_current_animation_num_frames(&self, catalog: &AnimCatalog) -> i32;

    /// Advance by `dt = TICK_DT_F32` during Step 6 (AFTER Lua Update, BEFORE PostUpdate!).
    /// Skipped automatically if entity is asleep (`OnEntitySleep`) or paused.
    /// Live-verified semantics (#17):
    /// - Single non-looping clip emits BOTH `AnimOver` and `AnimQueueOver` when crossing length.
    /// - Queued clip switches immediately at clip-1 end (0 lost ticks; `DIR:animover` sees new clip f=0).
    /// - Looping clip wraps `t` to `0.0`, fires `AnimOver`, and LATCHES `anim_done = true` so a later
    ///   `push_animation` softstops immediately on the next tick!
    pub fn step(&mut self, catalog: &AnimCatalog, dt: f32, out_events: &mut Vec<AnimEventKind>);
}
```

### 5.3 Crate 3: `dst-physics`

**Purpose:** Dual-backend physics (`FastDstPhysics` default pure-Rust + `--features bullet3` thin C-ABI over upstream Bullet3's 3 unity files) + `SpatialIndex` exact 3D Euclidean spatial query engine.

```rust
use dst_core::{Guid, TagId, TagSet, TileWallSegment, Vec3};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BodyHandle(pub u32);

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CollisionShape {
    None,
    Capsule { radius: f32, height: f32 },
    Cylinder { radius: f32, height: f32 },
    Sphere { radius: f32 },
    TriangleMesh { mesh_id: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactEvent {
    pub guid_a: Guid,
    pub guid_b: Guid,
    pub world_pos_on_a: Vec3,
    pub world_pos_on_b: Vec3,
    pub world_normal_on_b: Vec3,
    pub lifetime_in_frames: i32,
    /// Live-verified (#17): `life == 1` callbacks observe PRE-IMPACT velocity (e.g. minotaur v^2=289 >= 42);
    /// `life >= 2` callbacks observe post-impulse velocity.
    pub pre_vel_a: Vec3,
    pub pre_vel_b: Vec3,
}

/// Live-calibrated constants locked from `LIVE_DST_MEASUREMENTS.md` (#17 §5).
#[derive(Clone, Copy, Debug)]
pub struct PhysicsCalibration {
    pub gravity_y: f32,             // -40.0 u/s^2 (exact live #17)
    pub substeps_per_tick: u32,     // 2 (fixedTimeStep = 1/60s)
    pub ground_restitution: f32,    // 0.5 (combined with body restitution: e = 0.5 * r_body)
    pub ground_friction: f32,       // 1.0 (combined with body friction: mu = 1.0 * f_body)
    pub collision_margin: f32,      // 0.04 (Bullet default)
}
impl Default for PhysicsCalibration {
    fn default() -> Self {
        Self { gravity_y: -40.0, substeps_per_tick: 2, ground_restitution: 0.5, ground_friction: 1.0, collision_margin: 0.04 }
    }
}

pub trait PhysicsBackend: Send {
    fn create_body(&mut self, guid: Guid) -> BodyHandle;
    fn remove_body(&mut self, handle: BodyHandle);

    // Shape & material (unmodified Bullet damping: v *= (1 - damping.clamp(0, 1))^(1/60)!)
    fn set_capsule(&mut self, h: BodyHandle, radius: f32, height: f32);
    fn set_cylinder(&mut self, h: BodyHandle, radius: f32, height: f32);
    fn set_sphere(&mut self, h: BodyHandle, radius: f32);
    fn set_triangle_mesh(&mut self, h: BodyHandle, flat_xyz: &[f32]);
    fn get_radius(&self, h: BodyHandle) -> f32;
    fn get_height(&self, h: BodyHandle) -> f32;
    fn set_mass(&mut self, h: BodyHandle, mass: f32);
    fn get_mass(&self, h: BodyHandle) -> f32;
    fn set_temp_mass0(&mut self, h: BodyHandle, temp_zero: bool);
    fn set_friction(&mut self, h: BodyHandle, friction: f32);
    fn set_damping(&mut self, h: BodyHandle, damping: f32);
    fn set_restitution(&mut self, h: BodyHandle, restitution: f32);

    // Filtering & lifecycle (symmetric `(gA & mB) != 0 && (gB & mA) != 0`)
    fn set_collision_group(&mut self, h: BodyHandle, group: u32);
    fn get_collision_group(&self, h: BodyHandle) -> u32;
    fn set_collision_mask(&mut self, h: BodyHandle, mask: u32);
    fn get_collision_mask(&self, h: BodyHandle) -> u32;
    fn set_local_collision_mask(&mut self, h: BodyHandle, mask: Option<u32>);
    fn set_collides(&mut self, h: BodyHandle, collides: bool);
    fn set_active(&mut self, h: BodyHandle, active: bool);
    fn is_active(&self, h: BodyHandle) -> bool;
    fn set_dont_remove_on_sleep(&mut self, h: BodyHandle, keep: bool);
    fn set_has_collision_callback(&mut self, h: BodyHandle, enabled: bool);
    fn disable_sleep_deactivation(&mut self, h: BodyHandle);

    // Transform, motor & velocity (local_to_world: vx = lx*cos + lz*sin, vz = -lx*sin + lz*cos)
    // External velocity adds on top of BOTH SetMotorVel AND SetMotorVelOverride (live #17)!
    fn set_rotation_rad(&mut self, h: BodyHandle, yaw_rad: f32);
    fn teleport(&mut self, h: BodyHandle, pos: Vec3);
    fn get_position(&self, h: BodyHandle) -> Vec3;
    fn set_motor_vel(&mut self, h: BodyHandle, local_vel: Vec3);
    fn get_motor_vel(&self, h: BodyHandle) -> Vec3;
    fn get_motor_speed(&self, h: BodyHandle) -> f32;
    fn set_motor_vel_override(&mut self, h: BodyHandle, local_vel: Vec3);
    fn clear_motor_vel_override(&mut self, h: BodyHandle);
    fn set_motor_vel_external(&mut self, h: BodyHandle, world_vel: Vec3);
    fn set_vel(&mut self, h: BodyHandle, world_vel: Vec3);
    fn get_velocity(&self, h: BodyHandle) -> Vec3;
    fn stop(&mut self, h: BodyHandle);

    // Constraints & world tile-edge walls (world_guid so `other == TheWorld` in callbacks)
    fn constrain_to(&mut self, h: BodyHandle, target: Option<BodyHandle>);
    fn p2p_constrain_to(&mut self, h: BodyHandle, target: Option<BodyHandle>);
    fn set_p2p_pivots(&mut self, h: BodyHandle, pivot_a: Vec3, pivot_b: Vec3);
    fn set_world_tile_walls(&mut self, world_guid: Guid, collision_group: u32, segments: &[TileWallSegment]);

    /// Advances 2 fixed 1/60s substeps (total 1/30s) and emits deterministic `ContactEvent`s.
    /// `FastDstPhysics` computes exact 3D vertical capsule-interval gap:
    /// `dy = max(0, max(y1+r1, y2+r2) - min(y1+r1+h1, y2+r2+h2))`,
    /// `d_horiz = sqrt((r1+r2)^2 - dy^2)` (+ ~0.03 margin), reproducing both short character
    /// (r=0.5,h=1) tucking under static obstacle (r=2.35,h=2) at ~2.75u AND tall boss
    /// (r=1.75,h=4) waist collision at exact 4.10u (live #17 §5.4, #20)!
    fn step(&mut self, dt: f32, out_contacts: &mut Vec<ContactEvent>);
}

pub struct FastDstPhysics { /* pure Rust, Clone-able in <1us, uniform-grid broadphase */ }

#[cfg(feature = "bullet3")]
pub struct Bullet3Backend { /* thin extern "C" wrapper over 3 Bullet3 unity files via cc */ }

/// Exact DST spatial query index (live-verified #17 §4, #20):
/// - 3D Euclidean distance `dx^2 + dy^2 + dz^2 <= r^2`, strictly origin-based (ignores radius).
/// - Push-to-back cell buckets + stable `sort_by` on `dist_sq` reproduces exact move-recency tie-break!
/// - `mustoneof = empty` matches ALL; exclusion (`cant`) wins over `must` and `mustoneof`.
/// - Immediate same-tick visibility on `upsert`, `remove`, and tag changes.
#[derive(Clone, Debug, Default)]
pub struct TagFilter {
    pub must_hot: u128,
    pub cant_hot: u128,
    pub oneof_hot: u128,
    pub must_overflow: Vec<TagId>,
    pub cant_overflow: Vec<TagId>,
    pub oneof_overflow: Vec<TagId>,
    pub has_oneof: bool, // false when nil or empty `{}` -> matches ALL!
}

pub struct SpatialIndex { /* cell_size = 16.0u, monotonic move_seq for recency tie-break */ }
impl SpatialIndex {
    pub fn new() -> Self;
    pub fn upsert(&mut self, guid: Guid, pos: Vec3, tags: &TagSet);
    pub fn update_tags(&mut self, guid: Guid, tags: &TagSet);
    pub fn remove(&mut self, guid: Guid);
    pub fn register_filter(&mut self, filter: TagFilter) -> u32;
    pub fn find_entities(&self, center: Vec3, radius: f32, filter: &TagFilter, out: &mut Vec<Guid>);
    pub fn find_entities_registered(&self, center: Vec3, radius: f32, handle: u32, out: &mut Vec<Guid>);
    pub fn count_entities(&self, center: Vec3, radius: f32, filter: &TagFilter) -> usize;
    pub fn find_first_with_tag(&self, tag: TagId) -> Option<Guid>;
}
```

### 5.4 Crate 4: `dst-world`

**Purpose:** Unified world state & loaders (Real DST Saves `Master`/`Caves` + `UserSession`, MapUNet `.npz`, `DSTCA001` combat banks, `dst_arena_v1` JSON), tile grid + `TileGroupManager` + `+1.0u` coast overhang, `RoadManager`, `Topology`, `GroundCreep`, 1-unit A* `Pathfinder`, exact `Light`/`LightWatcher` engine, and `MapExplorer` fog-of-war.

```rust
use dst_core::{Guid, TileWallSegment, Vec3};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShardKind { Surface, Caves, Arena }

#[derive(Clone, Debug)]
pub enum WorldSource {
    DstSave { snapshot_path: PathBuf, user_session_path: Option<PathBuf>, shard: ShardKind },
    MapDatasetNpz { npz_path: PathBuf, seed: u64 },
    CombatArenaBin { bin_path: PathBuf, arena_index: usize, scenario_id: String, seed: u64 },
    ArenaJson { json_path: PathBuf },
}

/// Decodes `KLEI%6d%c` base64+zlib envelopes, 9-byte `VRSN\0` + `ver=1` map buffers,
/// raw `2*W*H` GroundCreep strings, 16-byte Klei zlib sub-blocks, and 3-byte RakNet
/// `SerializeUserSession` player saves + appended `MapExplorer` binary tails (live #17 §8).
pub mod save_codec {
    pub fn decode_envelope(raw: &[u8]) -> Result<Vec<u8>, WorldError>;
    pub fn decode_vrsn_u16_grid(b64: &str, w: usize, h: usize) -> Result<Vec<u16>, WorldError>;
    pub fn decode_ground_creep_raw(b64: &str, w: usize, h: usize) -> Result<Vec<u16>, WorldError>;
    pub fn decode_user_session(raw: &[u8]) -> Result<(String, Option<Vec<u8>>), WorldError>;
}

/// Native `Map` state backing the ~25 C++ `MapLuaProxy` primitives (while Lua `components/map.lua`
/// supplies all 110 higher-level methods on `_G.Map`).
pub struct WorldMap {
    pub width: u32,
    pub height: u32,
    pub tiles: Vec<u16>,
    pub tiledata: Vec<u16>,
    pub nav: Vec<u16>,
    pub node_id_tilemap: Vec<u16>,
    pub tile_groups: TileGroupManager,
    /// Optional 1.0u sub-tile passability override for `DSTCA001` arenas.
    pub subtile_override: Option<SubtileArenaMask>,
    pub virtual_rooms: Vec<VirtualRoomSet>,
}
impl WorldMap {
    /// Exact live coords (#17 §5.5): `tx = floor(x / 4.0 + 0.5 + width / 2.0)`.
    pub fn point_to_tile_xy(&self, x: f32, z: f32) -> (i32, i32);
    pub fn tile_center(&self, tx: i32, ty: i32) -> Vec3;
    pub fn get_tile(&self, tx: i32, ty: i32) -> u16;
    pub fn set_tile(&mut self, tx: i32, ty: i32, tile: u16);
    pub fn do_dynamic_tile_conversion(&mut self, remap: &HashMap<u16, u16>);
    /// Marching-squares coast overhang: `AddTileCollisionSet` offset `0.25` is in tile units
    /// (`0.25 * TILE_SCALE = +1.0u` world overhang past land tile edge, live #17, #20).
    pub fn is_visual_ground_at_point(&self, x: f32, y: f32, z: f32) -> bool;
    pub fn build_tile_collision_walls(&self, group_a: u32, match_a: bool, group_b: u32, match_b: bool, offset: f32, height: f32) -> Vec<TileWallSegment>;
}

pub struct RoadManager { /* Catmull-Rom ribbon segments + 2D grid for O(1) is_on_road(x, z) */ }
pub struct TopologyGraph { /* ids, nodes (poly, cent, tags), edges; strips LOOP_BLANK_SUB + rasterizes node_id_tilemap */ }
pub struct GroundCreep { /* raw W*H tile creep + dynamic GroundCreepEntity circles -> on_creep(x, z) */ }

/// 1.0-unit navigation wall grid (4x4 cells per 4x4 tile, live #17 §5.5) + deterministic octile A*.
#[derive(Clone, Copy, Debug, Default)]
pub struct PathCaps {
    pub ignore_walls: bool,
    pub ignore_creep: bool,
    pub allow_ocean: bool,
    pub ignore_land: bool,
    pub ignore_bridges: bool,
    pub player: bool,
    pub allow_platform_hopping: bool,
}
pub struct Pathfinder { /* wall refcounts, hoppable platforms, Slab<SearchResult> */ }
impl Pathfinder {
    pub fn add_wall(&mut self, x: f32, z: f32);
    pub fn remove_wall(&mut self, x: f32, z: f32);
    pub fn has_wall(&self, x: f32, z: f32) -> bool;
    pub fn path_tile_index(&self, x: f32, z: f32) -> (i32, i32);
    pub fn is_clear(&self, map: &WorldMap, creep: &GroundCreep, a: Vec3, b: Vec3, caps: PathCaps) -> bool;
    pub fn submit_search(&mut self, map: &WorldMap, creep: &GroundCreep, a: Vec3, b: Vec3, caps: PathCaps) -> u32;
    pub fn status(&self, handle: u32) -> u8; // 0=CALCULATING, 1=FOUNDPATH, 2=NOPATH
    pub fn result(&self, handle: u32) -> Option<&[Vec3]>;
    pub fn kill_search(&mut self, handle: u32);
}

/// Exact live-calibrated lighting engine (`max_err <= 7.55e-8` across 56 live points, #17 §5.6):
///   p = -falloff / ln(intensity)
///   R_calc = radius * (ln(0.01) / ln(intensity))^(1/p)
///   L(d) = (0.2126*r + 0.7152*g + 0.0722*b) * intensity^((d/radius)^p)  for d <= R_calc else 0
///   Ambient = ||round(ambient_rgb * 255) / 255||_2; total = ambient + sum(L_i).
#[derive(Clone, Copy, Debug)]
pub struct LightEmitter {
    pub guid: Guid, pub enabled: bool, pub pos: Vec3,
    pub radius: f32, pub intensity: f32, pub falloff: f32, pub colour: [f32; 3],
    pub disable_on_scene_removal: bool,
}
impl LightEmitter {
    pub fn calculated_radius(&self) -> f32;
    pub fn luminance_at_dist(&self, d: f32) -> f32;
}
pub struct LightWorld { /* ambient RGB + compact Vec<LightEmitter> + LightWatcher hysteresis */ }
impl LightWorld {
    pub fn set_ambient_colour(&mut self, r: f32, g: f32, b: f32);
    pub fn get_light_at_point(&self, pos: Vec3) -> f32;
    /// Updates all LightWatchers, returning `(guid, entered_light: bool)` transitions for `"enterlight"`/`"enterdark"`.
    pub fn step_watchers(&mut self, dt: f32, positions: impl Fn(Guid) -> Option<Vec3>, out_events: &mut Vec<(Guid, bool)>);
}

/// Compact fog-of-war bitsets (~23 KB for 425x425) + incremental dirty ring for MapUNet & dst-replay.
pub struct MapExplorer {
    pub width: u32, pub height: u32,
    pub seeable: Vec<u64>, pub visited: Vec<u64>, pub seeable_count: u32,
    pub enabled: bool,
    pub dirty_revealed: Vec<(u16, u16)>,
}
impl MapExplorer {
    pub fn reveal_area(&mut self, map: &WorldMap, world_pos: Vec3, radius: f32);
    pub fn is_tile_seeable(&self, tx: i32, ty: i32) -> bool;
    pub fn is_tile_visited(&self, tx: i32, ty: i32) -> bool;
    pub fn drain_dirty_revealed(&mut self, out: &mut Vec<(u16, u16)>);
}
```

### 5.5 Crate 5: `dst-lua`

**Purpose:** Owns the `mlua 0.10.5` Lua VM (patched LuaJIT 2.1 default, optional `--features lua51`), shared immutable `Arc<ScriptsArchive>` in-memory `scripts.zip` loader, all Klei C builtins, zero-unsafe `Lunar<T>` bindings for all Tier-1/Tier-2 classes + 15 `net_*` types, and host-to-Lua callback dispatchers.

```rust
use dst_core::{DeterministicRng, Guid, SimClock, TagInterner, Vec3};
use dst_anim::{AnimCatalog, AnimState};
use dst_physics::{PhysicsBackend, SpatialIndex};
use dst_world::{GroundCreep, LightWorld, MapExplorer, Pathfinder, RoadManager, TopologyGraph, WorldMap};

/// Immutable in-memory `scripts.zip` archive shared across all parallel worker threads (`Arc`).
pub struct ScriptsArchive { /* HashMap<String, Vec<u8>> */ }
impl ScriptsArchive {
    pub fn load_zip(path: &Path) -> Result<Self, LuaHostError>;
    pub fn get(&self, rel_path: &str) -> Option<&[u8]>;
}

/// Authoritative Rust host state borrowed by `Lunar<T>` Lua closures via `Rc<RefCell<HostState>>`.
/// One isolated `HostState` + `mlua::Lua` per simulation world (zero cross-world locks!).
pub struct HostState {
    pub clock: SimClock,
    pub rng: DeterministicRng,
    pub tags: TagInterner,
    pub anim_catalog: Arc<AnimCatalog>,
    pub physics: Box<dyn PhysicsBackend>,
    pub spatial: SpatialIndex,
    pub map: WorldMap,
    pub roads: RoadManager,
    pub topology: TopologyGraph,
    pub creep: GroundCreep,
    pub pathfinder: Pathfinder,
    pub lights: LightWorld,
    pub map_explorer: MapExplorer,
    pub entities: EntityStore,        // Guid -> EntityRecord (Transform, AnimState, BodyHandle, Light, Tags, Parent, Limbo, Awake)
    pub netvars: NetVarStore,         // 15 net_* types + pending dirty-event queue
    pub shard_kind: dst_world::ShardKind,
    pub pending_events: Vec<(Guid, String)>,
}

pub struct DstLuaHost {
    lua: mlua::Lua,
    state: Rc<RefCell<HostState>>,
    scripts: Arc<ScriptsArchive>,
}

impl DstLuaHost {
    pub fn new(scripts: Arc<ScriptsArchive>, state: HostState) -> Result<Self, LuaHostError>;
    /// Boots minimal Stage B1..B5 Lua modules (class, util, scheduler, entityscript, mainfunctions,
    /// stategraph, brain, update, tiledefs, tilegroups, components/map, netvars, prefabs).
    pub fn boot_gameplay_runtime(&self, mode: BootProfile) -> Result<(), LuaHostError>;
    /// Executes decoded save file inside `RunInSandboxSafe` empty env -> returns Lua savedata table.
    pub fn eval_sandboxed_save(&self, lua_bytes: &[u8]) -> Result<mlua::Table, LuaHostError>;

    // Host-to-Lua engine entrypoints (cached Lua Function refs for zero global-lookup overhead)
    pub fn call_wall_update(&self, dt: f32) -> Result<(), LuaHostError>;
    pub fn call_post_physics_wall_update(&self, dt: f32) -> Result<(), LuaHostError>;
    pub fn call_update(&self, dt: f32) -> Result<(), LuaHostError>;
    pub fn call_post_update(&self, dt: f32) -> Result<(), LuaHostError>;
    pub fn call_on_physics_collision(&self, c: &dst_physics::ContactEvent) -> Result<(), LuaHostError>;
    pub fn call_push_entity_event(&self, guid: Guid, event: &str) -> Result<(), LuaHostError>;
    pub fn call_on_entity_wake(&self, guid: Guid) -> Result<(), LuaHostError>;
    pub fn call_on_entity_sleep(&self, guid: Guid) -> Result<(), LuaHostError>;
    pub fn flush_dirty_netvars(&self) -> Result<(), LuaHostError>;

    pub fn lua(&self) -> &mlua::Lua;
    pub fn state(&self) -> &Rc<RefCell<HostState>>;
}
```

### 5.6 Crate 6: `dst-sim`

**Purpose:** Orchestrates the complete authoritative simulation world, exact 11-step live-verified tick loop, Overworld & Caves bootstrap (including 7-step `PopulateWorld`/`LoadPostPass` save restoration + `.npz`/`DSTCA001`/JSON hydration), ROI vs full-shard loading, and replay capture hook.

```rust
#[derive(Clone, Debug)]
pub struct SimConfig {
    pub scripts_zip: PathBuf,
    pub anim_data_dir: Option<PathBuf>, // optional for B1 tests without Steam anims
    pub world_source: dst_world::WorldSource,
    pub seed: u64,
    pub physics_backend: PhysicsBackendKind, // FastDst | Bullet3
    pub population_mode: PopulationMode,     // FullShard | RoiCrop { center: Vec3, radius: f32 }
    pub record_replay: Option<PathBuf>,
}

pub struct Simulation {
    host: dst_lua::DstLuaHost,
    recorder: Option<dst_replay::ReplayWriter>,
    player_guid: Option<Guid>,
}

impl Simulation {
    pub fn new(
        cfg: SimConfig,
        shared_scripts: Arc<dst_lua::ScriptsArchive>,
        shared_anims: Arc<dst_anim::AnimCatalog>,
    ) -> Result<Self, SimError>;

    /// Executes exact live-verified 30 Hz authoritative tick pipeline (#17 §3):
    ///  1. Drain due client RPCs into Lua `RPC_HANDLERS` + `WallUpdate(dt32)`
    ///  2. `PhysicsBackend::step(dt32)` (2×1/60s substeps) -> `OnPhysicsCollision` BEFORE `Update`!
    ///  3. `PostPhysicsWallUpdate(dt32)`
    ///  4. `clock.tick += 1`; flush pending `net_*` dirty events
    ///  5. `Update(dt32)` (`RunScheduler` -> `StaticCmp` -> `UpdatingEnts` -> `SGManager` -> `BrainManager`)
    ///  6. Native `AnimManager::step(dt32)` AFTER `Update` -> `PushEntityEvent("animover"/"animqueueover")`
    ///  7. Native `LightWorld::step_watchers(dt32)` -> `PushEntityEvent("enterdark"/"enterlight")`
    ///  8. `PostUpdate(dt32)`
    ///  9. Native Activation Hysteresis (`R_wake=64.0u`, `R_sleep=76.8u`) -> `OnEntityWake`/`OnEntitySleep`
    /// 10. `MapExplorer::reveal_area(player_pos, 30.0)`
    /// 11. Append delta frame to `ReplayWriter` (if enabled)
    pub fn step_tick(&mut self) -> Result<(), SimError>;
    pub fn step_ticks(&mut self, n: u64) -> Result<(), SimError>;
    pub fn tick(&self) -> u64;
    pub fn host(&self) -> &dst_lua::DstLuaHost;
    pub fn finish_replay(&mut self) -> Result<(), SimError>;
}
```

### 5.7 Crate 7: `dst-replay`

**Purpose:** Deterministic `DSTRPL01` chunked zstd binary replay writer/reader (`K = 150`-tick keyframes, O(1) footer seek index -> `<1 ms` random tick reconstruction), JSONL streaming mirror, read-only importers for sibling `dst-mcp` formats (`dst_combat_sim_replay`, `dst_ag_sim`, `.jsonl` human demos, `*-trace.json`), and automated **first-divergence `diff`** comparator.

```rust
pub const REPLAY_MAGIC: [u8; 8] = *b"DSTRPL01";
pub const KEYFRAME_INTERVAL: u16 = 150; // 5.0s @ 30 Hz

pub struct ReplayMetadata { /* label, world_source, git_rev, dst_build, seed, rtt, string_tables */ }
pub struct ReplayStaticWorld { /* W, H, u16 tiles, optional 1.0u arena bitgrids, roads, topology, static obstacles */ }
pub struct ReplayFrame { /* tick, sim_t, world_env, player, entities, lights, fog_deltas, events, rl_step, map_overlay */ }

pub struct ReplayWriter { /* streaming chunk encoder with zstd compression */ }
impl ReplayWriter {
    pub fn create(path: &Path, meta: ReplayMetadata, static_world: ReplayStaticWorld) -> Result<Self, ReplayError>;
    pub fn push_frame(&mut self, frame: &ReplayFrame) -> Result<(), ReplayError>;
    pub fn finish(self) -> Result<(), ReplayError>;
}

pub struct ReplayReader { /* footer index + 64-chunk LRU cache -> <0.5 ms random seek */ }
impl ReplayReader {
    pub fn open(path: &Path) -> Result<Self, ReplayError>;
    pub fn open_legacy_jsonl_or_json(path: &Path) -> Result<Self, ReplayError>;
    pub fn meta(&self) -> &ReplayMetadata;
    pub fn static_world(&self) -> &ReplayStaticWorld;
    pub fn total_ticks(&self) -> u32;
    pub fn frame_at(&mut self, tick: u32) -> Result<Arc<ReplayFrame>, ReplayError>;
    pub fn fog_at(&mut self, tick: u32) -> Result<Vec<u64>, ReplayError>;
}

pub struct DivergenceReport {
    pub first_divergence_tick: Option<u32>,
    pub reason: String,
    pub max_player_pos_err: f32,
    pub max_mob_pos_err: f32,
    pub anim_mismatch_count: u32,
    pub hp_mismatch_count: u32,
}
pub fn diff_replays(reference: &mut ReplayReader, candidate: &mut ReplayReader, opts: DiffOpts) -> Result<DivergenceReport, ReplayError>;
```

### 5.8 Crate 8: `dst-viewer`

**Purpose:** Zero-dependency local Rust HTTP/1.1 server (`std::net::TcpListener`, strictly `127.0.0.1:<port>`, rejecting non-loopback `Host` headers) + embedded vanilla HTML5 Canvas single-page interactive replay & live-vs-sim diff viewer (`<2 ms` scrubbing, offscreen static terrain cache, minimap + MapUNet heatmap/frontiers, inspector panel, split/ghost diff modes) + optional local-only Steam KTEX BC3 + XML atlas extractor (`dst-viewer extract-assets --dst-dir <DST> --out .local/textures/`, with crisp procedural vector fallback when unextracted).

- Endpoints: `/`, `/api/meta`, `/api/terrain`, `/api/frame?tick=T[&diff_tick=T2]`, `/api/fog?tick=T`, `/api/events?from=T0&to=T1`, `/api/map_overlay?tick=T&target=X`, `/api/assets/manifest`, `/assets/<sandboxed_path>`, `/api/version`.
- Pure Rust BC3/DXT5 decoder (`~150 LOC`, zero external C libs) decoding KTEX mip headers (`magic="KTEX"`, `pixel_fmt=2` BC3, OpenGL bottom-left UV flip `y = (1 - v) * H`) strictly into gitignored `.local/textures/`.

### 5.9 Crate 9: `dst-rl`

**Purpose:** Strict zero-cheat client observation & action adapter connecting `dst-sim` to (a) unmodified `dst-mcp` Lua policy runtimes (`combat_lua_runtime.lua` 965D/44v, `ag_lua_runtime.lua` 196D/18v, `map_unet_client.lua` `MobileUNet-64`), (b) loopback `127.0.0.1:8768/predict` 1:1 PyTorch MapUNet server, and (c) external Python/PyTorch vectorized training via a flat C-ABI (`cdylib`) & CLI runner matching sibling `dst-ag-sim` / `dst-combat-sim` conventions.

```rust
/// Structural anti-cheat boundary: exposes ONLY client-replicated player state,
/// `CanEntitySeeTarget`-filtered nearby entities (anim/frame/tags/pos — ZERO mob HP/cooldowns/SG internals!),
/// `MapExplorer`-revealed tiles (`IsTileSeeable == true`), and local 16-ray clearance.
pub struct ZeroCheatView<'a> { /* holds read-only filtered projection; never reads server-only fields */ }

/// Deterministic Lag-Comp-OFF FIFO RTT command queue (`0 ms` headless or `140..290 ms` live-matched).
/// Translates policy verbs into real DST `scripts/networkclientrpc.lua` `RPC_HANDLERS`
/// (`DirectWalking`, `StopWalking`, `LeftClick`, `RightClick`, `AttackButton`,
/// `UseItemFromInvTile`, `DropItemFromInvTile`, `MakeRecipeFromMenu`, `ControllerUseItemOn*`).
#[derive(Clone, Debug)]
pub struct LatencyConfig {
    pub rtt_mean_ms: f32,
    pub rtt_jitter_ms: f32,
    pub obs_delay_ticks: u32,
}
pub struct RpcDelayQueue { /* monotonic deliver_tick = max(last_deliver_tick, tick + sample) */ }

pub trait MapOracle {
    fn predict(&mut self, req: &MapPredictRequest) -> Result<MapPredictResponse, RlError>;
}
pub struct HttpMapUNetOracle;   // loopback 127.0.0.1:8768/predict (TAXONOMY_HASH = 3ad1b680272899b5)
pub struct LuaMobileUNetOracle; // isolated client-sandboxed Lua VM running map_unet_client.lua

/// Isolated client-sandboxed Lua policy host (separate Lua state from server `TheWorld`
/// so policies are physically incapable of reading server globals!).
pub struct LuaPolicyRunner { /* hosts combat_lua_runtime.lua & ag_lua_runtime.lua unmodified at 15 Hz */ }

/// Vectorized multi-threaded pool (`cdylib` C-ABI + CLI) for parallel RL rollouts & parity benchmarks.
pub struct SimPool { /* N independent Simulation workers on disjoint persistent threads */ }
```

---

## 6. Disjoint Wave 2 Parallel Builder Ownership Boundaries

To allow a parallel Wave 2 builder swarm to implement all 9 crates simultaneously with **zero file collisions**, ownership is strictly partitioned by crate directory and staged along the acyclic dependency DAG:

| Wave 2 Builder Role | Exclusive Owned Paths | Must NOT Touch | Depends On | Deliverable & Acceptance Test |
| --- | --- | --- | --- | --- |
| **W2-Core (`builder-core`)** | Root `Cargo.toml`, `crates/dst-core/**`, `crates/dst-luajit-src/**`, `crates/dst-lua51-src/**` | All other `crates/*` | None (**Stage 0 — First**) | Workspace builds offline; unit tests verify `TICK_DT_F64 > FRAMES`, `klei_hash` live vectors (`#17`), `anglediff_f32`, `klei_perlin`, `TagInterner` case-insensitivity, `DeterministicRng`, and patched LuaJIT `LJ_MAX_UPVAL=120`. |
| **W2-Anim (`builder-anim`)** | `crates/dst-anim/**` | All other `crates/*` | `dst-core` (**Stage 1 — Parallel**) | Parses 100% of installed `anim.bin` v4 + `build.bin` v6 (0 errors); unit tests pass all `#17` §6 live `AnimState` cases (15f clip, queue 0-tick transition, loop `anim_done` latch + softstop, `25fps` + `2x` mult, `SetPercent` freeze, `beefalo` 6-faced 7f/12f, `bishop` `GetSymbolPosition`). |
| **W2-Physics (`builder-physics`)** | `crates/dst-physics/**` | All other `crates/*` | `dst-core` (**Stage 1 — Parallel**) | `FastDstPhysics` + `SpatialIndex` + optional `--features bullet3` `Bullet3Backend`; unit tests pass all `#17` §4–5 live physics/spatial assertions (`g=-40`, `0.1^(k/60)` damping, `damping>=1` instant stop, 3D capsule 2.75u vs 4.10u, pre-impact `life=1` `v^2>=42`, 3D Euclidean `FindEntities` + bucket recency tie-break). |
| **W2-World (`builder-world`)** | `crates/dst-world/**` | All other `crates/*` | `dst-core` (**Stage 1 — Parallel**) | Loads live Overworld/Caves saves (`VRSN\0` + `GroundCreep` + 3B RakNet `UserSession`), `.npz` maps (`3ad1b680272899b5`), `DSTCA001` banks, and `dst_arena_v1` JSON; unit tests verify `+1.0u` coast overhang, 1u A* `Pathfinder`, `MapExplorer` `30u` reveal, and `LightWorld` (`max_err <= 1e-6` vs `#17` §5.6 56 live points!). |
| **W2-Replay (`builder-replay`)** | `crates/dst-replay/**`, `crates/dst-viewer/**` | All other `crates/*` | `dst-core` (**Stage 1 — Parallel**) | `DSTRPL01` write/read/seek (`<1 ms`), legacy `dst-mcp` importers, `diff_replays` first-divergence test, zero-dep HTTP server + vanilla HTML5 Canvas UI (`<2 ms` scrub, vector fallback + optional `.local/textures/` BC3 KTEX extractor). |
| **W2-Lua (`builder-lua`)** | `crates/dst-lua/**` | All other `crates/*` | `dst-core`, `dst-anim`, `dst-physics`, `dst-world` (**Stage 2**) | Raw `&[u8]` `scripts.zip` loader (4,118/4,118 load), zero-unsafe `Lunar<T>` bindings for all Tier-1 classes + 15 `net_*` types + pure-Lua no-ops + live-verified unsigned-32b `bit`/`toarrayornil`/`hash`; passes unmodified `EntityScript` + `Scheduler` + `Hunger` (`100,99,98,97 -> 70,40,10` + `Remove()` cancellation) AND loads `components/map.lua` (110 Lua methods). |
| **W2-Sim (`builder-sim`)** | `crates/dst-sim/**` | All other `crates/*` | `dst-lua`, `dst-replay` (**Stage 3**) | Exact 11-step tick pipeline; **Stage G1–G5 parity suite**: (1) Wilson hunger/eat/chop, (2) Spider brain+SG combat, (3) **Ancient Guardian leap (`T+14` F14/DIR -> `T+15` Ring 1 + `SG:animover` + `jumpland()`, `T+20` Ring 2) & pillar charge (`life=1` `v^2=289` -> `+2` ticks `collision_stun`)**, (4) Full Overworld & Caves live save boot. |
| **W2-RL (`builder-rl`)** | `crates/dst-rl/**` | All other `crates/*` | `dst-sim` (**Stage 4**) | `ZeroCheatView` compile-time + runtime audit, `RPC_HANDLERS` + Lag-Comp-OFF FIFO queue, unmodified `combat_lua_runtime.lua` + `ag_lua_runtime.lua` + dual `MapUNet` (`127.0.0.1:8768` & `MobileUNet-64`) rollouts exporting `.dstreplay` inspected in `dst-viewer`, plus vectorized `SimPool` C-ABI benchmark. |

**Execution Parallelism Schedule:**
1. **Stage 0** (~10 min): `builder-core` lands root `Cargo.toml` + `dst-core` + `dst-luajit-src` + `dst-lua51-src` (establishing frozen shared types and offline patched VM build).
2. **Stage 1 (4 builders 100% parallel!)**: `builder-anim`, `builder-physics`, `builder-world`, and `builder-replay` (including `dst-viewer`) build and unit-test simultaneously with zero merge conflicts.
3. **Stage 2**: `builder-lua` wires all Stage 1 crates into `mlua` via `Lunar<T>` and proves Stages B1–B5 Lua loading & Hunger/Map parity.
4. **Stage 3**: `builder-sim` integrates the 11-step tick loop and passes the live-server parity suite (Wilson, Spider, Guardian leap + pillar charge, Overworld & Caves saves).
5. **Stage 4**: `builder-rl` wires `ZeroCheatView`, Lag-Comp-OFF RPCs, `dst-mcp` Combat/AG/MapUNet runtimes, and end-to-end `.dstreplay` -> `dst-viewer` visual verification.

---

## 7. Verification & Truth-Gate Matrix (Wave 2 Exit Criteria)

Every milestone must pass **both** automated unit tests (`cargo test --workspace`) and live-reference differential checks against `docs/research/LIVE_DST_MEASUREMENTS.md` (`#17`):

| Gate | Target Scenario | Exact Pass Criterion (Zero Drift Allowed) |
| --- | --- | --- |
| **T1 — Lua Dialect & Load** | All 4,119 entries in `scripts.zip` | **4,118 / 4,119** compile cleanly; `weather.lua` (73 upvals) + `easing.lua` (Latin-1 `0xA9`) pass; live `#17` vectors for `GetTickTime()`, `hash`, `smallhash`, `toarrayornil`, `anglediff`, `perlin`, unsigned-32b `bit` match bit-for-bit. |
| **T2 — Entity & Scheduler** | Unmodified `EntityScript` + `Scheduler` + `Hunger` | Hunger prints exact `100, 99, 98, 97 -> 70, 40, 10`; `inst:Remove()` cancels all tasks with 0 stale callbacks; 1,000-ent throughput `>= 3,000× RT` on Apple Silicon. |
| **T3 — Physics, Spatial & Light** | `#17` Probes 1–4 reproduced in `dst-sim` | `g = -40.0`, `damping = 0.9` matches `0.1^(k/60)`, `damping = 5` zeros `SetVel` in 1 substep, `FastDstPhysics` vs `Bullet3Backend` match `<= 0.02u` on capsule separation/sliding & pillar impact; `FindEntities` 100% exact vs exhaustive 3D Euclidean + recency; `LightWorld` `max_err <= 1e-6` across all 56 `#17` points. |
| **T4 — Guardian Leap & Pillar Charge** | Live `#17` Scenario A (stun) & B (hit) + pillar charge | Exact server tick alignment: `leap_attack_pre` timeout `+45t`; `FrameEvent(14)` at `T+14`; `DIR:animover` at `T+14`; Ring 1 damage + `SG:animover` + `jumpland()` at `T+15`; Ring 2 at `T+20`; pillar charge `life=1` sees `v²=289 >= 42` -> `+2` ticks `collision_stun`. |
| **T5 — Overworld & Caves Saves + `.npz` + `DSTCA001`** | Live isolated `Master` + `Caves` saves + `map_dataset` + `val.bin` | Tile grid, `RoadManager:IsOnRoad`, `GroundCreep:OnCreep`, `AreaAware` topology tags, `Pathfinder:IsClear`, `MapExplorer` `30u` reveal, and `R_wake=64u`/`R_sleep=76.8u` match live DST. |
| **T6 — Zero-Cheat `dst-mcp` Policies & Replay Viewer** | `combat_lua_runtime`, `ag_lua_runtime`, `MapUNet` (`127.0.0.1:8768` & `MobileUNet-64`) | Policies execute strictly via `ZeroCheatView` + real `RPC_HANDLERS` + Lag-Comp-OFF RTT queue (zero hidden server reads); `.dstreplay` renders in `dst-viewer` with `<2 ms` scrub and `dst-replay diff` reports exact per-tick divergence against live traces. |
