# dst-rust-sim

Can we run a Don't Starve Together Wilson expedition faster than real time while preserving the decisions, timings, and cross-system interactions that matter?

`dst-rust-sim` is a headless, authoritative 30 Hz Rust runtime that executes unmodified gameplay Lua from an operator's locally installed copy of Don't Starve Together (`data/databundles/scripts.zip`, verified against build **768999**) alongside native Rust/C++ host services for animation clocks, physics/collisions, spatial queries, world maps/saves, compact replays, an interactive HTML5 viewer, and a zero-cheat RL/policy adapter.

**Status — working Cargo workspace (`10` workspace member crates + `2` excluded `[patch.crates-io]` vendored Lua source crates).** All `10` workspace members (`dst-core`, `dst-anim`, `dst-physics`, `dst-world`, `dst-replay`, `dst-viewer`, `dst-lua`, `dst-sim`, `dst-rl`, `dst-bullet3-src`) and both excluded patched Lua VM crates (`dst-luajit-src`, `dst-lua51-src`) build and pass tests offline (`--offline`). No Klei game files, archives, textures, saves, or private paths are included in this repository. This is an independent research project with no affiliation with Klei.

## Workspace layout

| Crate | Role |
| --- | --- |
| `crates/dst-core` | Entity `Guid`, 30 Hz `SimClock` (`GetTickTime() = f64(1.0f32/30.0f32)`), `TagInterner`/`TagSet`, Klei SDBM `hash`/`smallhash`, Ken Perlin 2002 `perlin`, deterministic PRNG, collision masks |
| `crates/dst-anim` | Zero-texture `anim.bin` / `build.bin` binary parser, `AnimCatalog`, virtual `AnimState` playback/queue clock |
| `crates/dst-physics` | `PhysicsBackend` trait with calibrated `FastDstPhysics` (default) and optional upstream C++ `Bullet3Backend` (`--features bullet3`) + 3D Euclidean `SpatialIndex` |
| `crates/dst-world` | DST save parser (`0000000012` / `0000000004` + `user_session`), Overworld/Caves `.npz` loader, `DSTCA001` combat arena loader, `WorldMap`, `RoadManager`, `TopologyGraph`, `GroundCreep`, `Pathfinder` A*, `LightWorld`, `MapExplorer` |
| `crates/dst-lua` | `mlua` host embedding patched LuaJIT 2.1 (`LJ_MAX_UPVAL = 120`, default) or PUC Lua 5.1.5 (`--no-default-features --features lua51`), zero-`unsafe` `Lunar<T>` bindings, 15 `net_*` types, in-memory `scripts.zip` loader (`ChunkMode::Text`) |
| `crates/dst-sim` | Authoritative 11-step 30 Hz `Simulation` tick loop, dynamic multi-day `TheWorld.net` drivers (`worldstate`, `seasons`, `weather`, `caveweather`, `nightmareclock`), 2-pass `POPULATING` save hydration (`SpawnSaveRecord` + `SetPersistData` + `LoadPostPass` + sandboxed `restore_user_session_lua`), G1–G5 real-DST parity suite, and `sim_bench` |
| `crates/dst-replay` | Deterministic zstd-compressed `DSTRPL01` replay recorder/reader with seekable chunks and `diff_replays` first-divergence comparator |
| `crates/dst-viewer` | Loopback-only (`127.0.0.1`) HTTP/1.1 server + HTML5 Canvas 2D tactical & 2.5D WebGL2 replay/diff viewer + pure-Rust KTEX BC3/DXT5 texture and 92-sheet animated sprite extractor |
| `crates/dst-rl` | **DST Native RL v1.2** (`dst_native_v1.2`, [spec](docs/RL_NATIVE_V1_SPEC.md)): strict zero-cheat client observation adapter (`ZeroCheatView`, `obs[2347]`, 9 verbs, 32-slot component-driven `T0–T5` cluttered inventory, 2-tier priority-sorted entities + `charge_barrier` 4+4 overflow rescue, 20u `clr8`/`light8`/`web8`, `TaskMode`, `has_nightvision`, `has_torch_toss`, AG low-sanity Ruins shadow realism), Lag-Comp-OFF monotonic FIFO RPC/observation delay queues, `MapOracle` (`MobileUNet-64` & loopback HTTP), zero-copy multi-process `MpSimPool`, `libdst_rl` C-ABI (`dst_pool_*` + `dst_encode_client_snapshot_json`), and `dst-sim-cli` |
| `crates/dst-bullet3-src` | Workspace member bundling upstream zlib Bullet3 C++ core compiled offline via `cc` (no CMake required) |
| `crates/dst-{luajit,lua51}-src` | Excluded `[patch.crates-io]` vendored MIT LuaJIT 2.1 (`LJ_MAX_UPVAL = 120`) and PUC Lua 5.1.5 (`LUAI_MAXUPVALUES = 160`) source crates built offline via `cc` |

## Quick start

```bash
# 1. Run unit tests (auto-skips local-archive tests if scripts.zip is absent;
#    set DST_SCRIPTS_ZIP=/path/to/scripts.zip or DST_REQUIRE_LIVE_TESTS=1 for full live gates)
cargo test --workspace --offline

# 2. Optional Bullet3 parity backend & PUC Lua 5.1.5 fallback VM
cargo test -p dst-physics -p dst-sim --features bullet3 --offline
cargo test -p dst-lua -p dst-sim --no-default-features --features lua51 --offline

# 3. Release binaries (CLI, libdst_rl C-ABI shared library, HTML5 replay viewer, throughput benchmark)
cargo build --release -p dst-viewer -p dst-rl -p dst-sim --offline
./target/release/dst-sim-cli truth-gate
./target/release/dst-sim-cli bench --envs 16 --steps 100 --scenario spider-combat
./target/release/dst-sim-cli native-trial \
  --scenario overworld-survival \
  --scripts-zip "/path/to/DST/data/databundles/scripts.zip" \
  --data-dir "/path/to/DST/data" \
  --steps 30 \
  --replay ".local/replays/native_overworld.dstreplay"
./target/release/dst-viewer serve --replay ".local/replays/sim_g4_guardian_fastdst.dstreplay" --port 8779

# 4. Open a real DST Overworld or Caves save snapshot directly (read-only) and view its replay
#    (--replay uses strict no-clobber creation and refuses to overwrite an existing destination)
./target/release/dst-sim-cli load-save \
  --save "/path/to/Cluster_1/Master/save/session/<id>/0000000012" \
  --player "/path/to/Cluster_1/Master/save/session/<id>/<KU_id>/0000000012" \
  --shard surface \
  --scripts-zip "/path/to/DST/data/databundles/scripts.zip" \
  --data-dir "/path/to/DST/data" \
  --equip-lantern \
  --steps 60 \
  --replay ".local/replays/save_preview.dstreplay"
./target/release/dst-viewer serve --replay ".local/replays/save_preview.dstreplay" --port 8779
```

## Documentation

| Document | What it answers |
| --- | --- |
| [DST Native RL v1.2 spec](docs/RL_NATIVE_V1_SPEC.md) | Locked `dst_native_v1.2` tensor/mask/9-verb/C-ABI spec, live Steam MCP contract, and PyTorch PPO reference |
| [Unified session handoff](../../docs/HANDOFF.md) | Current verified build state, test verdicts, benchmark numbers, next-stage plans, and remaining gaps |
| [Architecture blueprint](docs/research/ARCHITECTURE_SPEC.md) | Frozen crate interfaces, data types, and ownership boundaries |
| [Live build-768999 measurements](docs/research/LIVE_DST_MEASUREMENTS.md) | Authoritative tick order, physics, animation, light, and spatial ground truth |
| [Lua runtime feasibility plan](docs/RUNTIME_PLAN.md) | Native dependency strategy and throughput/memory benchmarking criteria |
| [Research findings](docs/FINDINGS.md) | Pre-implementation Lua/animation/physics observations and live updates |
| [Runtime design](docs/ARCHITECTURE.md) | Layer boundaries between Rust host, embedded Lua, actor adapter, and evaluator |
| [Measurement plan](docs/VALIDATION.md) | Controlled comparison methodology and progression gates |
| [Agent instructions](AGENTS.md) | Evidence discipline and strict public-repo data boundaries |

## Scope & data boundaries

- Single-player Wilson under authoritative server rules, importing pregenerated DST saves, Overworld/Caves `.npz` maps, and `DSTCA001` combat arenas. World generation remains delegated to DST.
- Strict zero-cheat separation: evaluator state (full world snapshots, mob HP, SG internals, unrevealed POIs) never enters actor observations (`ZeroCheatView`).
- Keep local installations, game scripts/assets, saves, recordings, and raw captures outside Git (under gitignored `.local/`). See [data boundaries](AGENTS.md#data-boundaries).
