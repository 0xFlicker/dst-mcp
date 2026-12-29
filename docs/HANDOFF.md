# Session handoff

**Current state** — Implemented and verified **10 Cargo workspace member crates** (`dst-core`, `dst-anim`, `dst-physics`, `dst-world`, `dst-lua`, `dst-sim`, `dst-replay`, `dst-viewer`, `dst-rl`, `dst-bullet3-src`) plus **2 excluded `[patch.crates-io]` vendored Lua source crates** (`dst-luajit-src`, `dst-lua51-src`) targeting Don't Starve Together build **768999**. All tests build and run offline (`--offline`). Local Klei archives, saves, textures, and traces remain strictly outside Git under `.local/`.

## Verified capabilities & evidence levels

Distinguishing evidence levels per `AGENTS.md`:

### 1. Live dedicated-server measurements vs implemented host sequencing (macOS DST build `768999`)
Documented in [docs/research/LIVE_DST_MEASUREMENTS.md](research/LIVE_DST_MEASUREMENTS.md) and captured privately under `.local/live_harness/references/`:
- **Directly observed live server invariants:**
  - `GetTickTime() = f64(1.0f32 / 30.0f32) = 0.033333335071802139` (`> FRAMES = 1/30` in `f64`), preserving exact `SGManager:Sleep` tick scheduling (`FrameEvent(14)` -> `+14t`, `SetTimeout(1.5)` -> `+45t`).
  - Resolution of the 15-frame vs 16-tick Ancient Guardian leap discrepancy: `jump_atk_loop` is 15 frames; `AnimManager` steps *after* `Update()`, delivering direct `animover` at `T+14` and buffering `SG:animover` -> `jumpland()` to `T+15` (same tick as Ring 1 `DoTaskInTime(0)`), with Ring 2 at `T+20`.
  - Pillar collision callback sees pre-impact velocity at `life == 1` (`v² >= 42` threshold for stun), `LightWatcher` threshold/lantern attenuation, 2D XZ `64.0u`/`76.8u` entity activation hysteresis, and `MapExplorer` `30.0u` reveal radius.
- **Implemented host tick pipeline:** `dst-sim` composes those measured invariants into an 11-step 30 Hz authoritative tick (`WallUpdate` -> physics `2×1/60s` substeps + `OnPhysicsCollision` -> `PostPhysicsWallUpdate` -> `tick += 1` + `Pathfinder::step_tick` + netvar flush -> `StaticUpdate` + `Update` -> strict `AnimManager` step -> `LightWatcher` -> `PostUpdate` -> 2D XZ `64.0u`/`76.8u` activation hysteresis -> `MapExplorer` `30.0u` reveal -> replay frame).

### 2. Automated real-Lua parity suite (`crates/dst-sim/tests/parity_suite.rs`, build `768999`)
Runs unmodified `scripts.zip` prefabs (`wilson`, `minotaur`, `spider`, `evergreen_short`, `lantern`, `axe`, `armorwood`, `carrot`, `pillar_ruins`), real StateGraphs (`SGwilson`, `SGspider`, `SGminotaur`), real Brains (`spiderbrain`, `minotaurbrain`), and real Components (`groundpounder`, `combat`, `locomotor`, `workable`, `eater`, `inventory`, `worldstate`, `recipes`, `update`). Verified on both patched **LuaJIT 2.1** (`LJ_MAX_UPVAL = 120`, default) and **PUC Lua 5.1.5** (`--no-default-features --features lua51`):
- **G1 Overworld Wilson Survival (`267t` vs `wilson_survival.dstreplay`):** Exact HP (`120 -> 121`, `0` HP mismatches across 267 ticks), hunger (`131.4062` vs live `131.4062`), 5 chops + `log` drop + axe durability (`100 -> 95`), `enterdark`×2 / `enterlight`×1, `lantern` `LightWatcher` value (`0.7395` vs live `0.7395`), minor positional residual `max_player_pos_err = 0.162u`, `!coverage_mismatch`.
- **G2 Overworld Spider Combat (`228t` vs `spider_combat.dstreplay`):** Real `spiderbrain` + `SGspider` aggro/chase/attack; armor-absorbed hit (`150 -> 146`, `armorwood` `94.92%` exact); 4-hit axe kill (`27.2` dmg/hit) + `monstermeat` drop; `!coverage_mismatch` (with bounded post-taunt timing jitter vs live reference from spider brain taunt onset).
- **G3 Overworld Live Save & Surface `.npz`:** Loads `saves/master/0000000012` (`426×426`) + `wilson_session` in both `FullShard` (`13,655` hydrated runtime entities) and `RoiCrop(64u)` (`78` hydrated runtime entities discovered via `FindEntities`, `hydrated_prefab_count > 0`), `MapExplorer` `30.0u` reveal, exact 2D XZ `64.0u`/`76.8u` activation hysteresis, and Overworld `.npz` (`425×425`).
- **G4 Caves Ancient Guardian Gate T4 (`235t` vs `guardian_leap_and_charge.dstreplay`, BOTH `FastDst` & `Bullet3`):** Exact zero-tick parity on Leap Hit (`+45t` pre, `+14t` `FrameEvent(14)` & `DIR:animover`, `+15t` Ring 1 + `SG:animover` -> `leap_attack_pst`, `+20t` Ring 2), Leap Miss (`+15t` `collision_stun -> stun`, `+29t` `stun_loop`), and Pillar Charge (`17 u/s`, `life=1` pre-impact `v²=289 >= 42` -> `+2t` `collision_stun -> stun`, `+15t` `stun_loop`, `rest_dist = 4.100u`), `!coverage_mismatch`.
- **G5 Caves Live Save, Caves `.npz` & `DSTCA001` Arena:** Loads `saves/caves/0000000004` (`425×425`, `10,318` hydrated entities, `cave` tag, `has_ocean=false`, `Nightmare` topology), Caves `.npz`, and `DSTCA001` `val.bin` (`SubtileArenaMask`).
- **Player-death & strict regressions (`#79`, `F-015`..`F-040`):** Unlit Wilson Charlie-darkness death + lethal combat death + 60-tick post-death ghost lifecycle run cleanly without Lua errors; required active gameplay prefabs propagate spawn errors without silent `CreateEntity` fallback; custom saved phase segments & `0.0°` freezing temperature restore faithfully; strict missing-animation errors propagate on awake entities.

### 3. Zero-cheat RL adapter, policies & HTML5 viewer (`crates/dst-rl`, `crates/dst-viewer`)
- Unmodified sibling `dst-mcp` client policy runtimes (`combat_lua_runtime.lua` surface/caves weights, `ag_lua_runtime.lua`, `map_unet_client.lua` `MobileUNet-64`, and live loopback PyTorch HTTP `127.0.0.1:8768` MapUNet server) execute inside an isolated client-sandboxed Lua VM fed only `ZeroCheatView` under 85 ms Lag-Comp-OFF RTT and export `.dstreplay` traces.
- `dst-viewer` serves `DSTRPL01` replays + diff timelines on `127.0.0.1` with pure-Rust KTEX BC3/DXT5 terrain/minimap tile extraction.

### 4. Release throughput & scaling findings (`./target/release/sim_bench`, solo Apple Silicon 18 HW threads)
- **Verification matrices (`--offline`, zero clippy code warnings):**
  - Default workspace (LuaJIT 2.1): **`149/149` passed** (`dst-anim` 19, `dst-core` 7, `dst-lua` 20, `dst-physics` 9, `dst-replay` 22, `dst-rl` 25, `dst-sim` 11, `dst-viewer` 13, `dst-world` 23).
  - Bullet3 backend (`-p dst-physics -p dst-sim --features bullet3`): **`27/27` passed** (`dst-physics` 15, `dst-sim` 12).
  - PUC Lua 5.1.5 fallback (`-p dst-lua -p dst-sim --no-default-features --features lua51`): **`31/31` passed** (`dst-lua` 20, `dst-sim` 11).
  - Strict live-asset mode (`DST_REQUIRE_LIVE_TESTS=1 -p dst-world -p dst-rl`): **`48/48` passed**; `./target/release/dst-sim-cli truth-gate`: **`8/8` PASSED**.
- **Startup & footprint (`FastDst`, live memory via macOS Mach `TASK_VM_INFO.phys_footprint` at synchronized hold points vs lifetime peak `getrusage.ru_maxrss`):**
  - `scripts.zip` load: `190.6 ms`; cold boot total: `531.7 ms`; warm `Simulation::new` (shared `Arc<ScriptsArchive>`): `452.8 ms`; in-VM episode reset: **`27.4 µs`**; Lua heap pre/post GC: `40.07 / 30.10 MiB/worker` (with full `recipes.lua` + `TheSkillTree`); startup live footprint `93.0 MiB` (peak RSS `125.9 MiB`).
- **Real DST gameplay (`FastDst`, solo `sim_bench`, exit `0` across all scenarios):**
  - **AG Arena (`10` ents, real `minotaur`+`wilson`):** `1T`: `436.8× RT` (`76.3 µs/t`, live `96.9 MiB`, peak `125.9 MiB`); `8T`: `708.1× RT` (`21,243 ticks/s`, live `556.5 MiB`, peak `479.6 MiB`); `16T`: `42.7× RT` (live `851.5 MiB`).
  - **Spider Combat (`9` ents, real `spiderbrain`+`SGspider`+`combat`):** `1T`: `562.7× RT` (`59.2 µs/t`); `8T`: `654.9× RT` (`19,648 ticks/s`); `16T`: `42.8× RT`.
  - **1,000-Entity Hunger+Scheduler (`1,004` ents):** `1T`: `558.6× RT` (`59.7 µs/t`, `13.48 MiB/w` Lua heap); `8T`: **`2,101.8× RT`** (`63,054 ticks/s`).
  - **Live Save `RoiCrop(64u)` (`426×426`, `140` hydrated live entities + lit-lantern Wilson):** `1T`: **`882.3× RT`** (`26,468 ticks/s`, `37.8 µs/t`, live `389.2 MiB`); `8T`: **`935.9× RT`** (`28,076 ticks/s`, live `647.3 MiB`, peak `773.7 MiB`).
- **Bullet3 scaling:** Standalone 8-thread `Bullet3Backend` stress test (with `BT_NO_PROFILE=1`, `BT_THREADSAFE=1`, atomic `uniqueId`, zero-alloc contacts) scales **`8.64×`** (`~79,000× RT`).
- **macOS ARM64 multi-thread scaling finding:** Running 8–16 full LuaJIT 2.1 VMs concurrently inside a *single* macOS ARM64 process triggers `MAP_JIT` / W^X lock contention during concurrent trace compilation (visible in `16T` throughput drop to `~32–43× RT`). Scale parallel RL rollouts beyond 4–8 workers per process via **multi-process worker pools** (or run on Linux x86_64/ARM64 without macOS `MAP_JIT` serialization).

## Known limitations & next steps

- **Unavailable live checks in clean CI:** Without local `scripts.zip`, `data/anim/`, saves, or sibling `dst-mcp` weights, live-archive tests auto-skip unless `DST_REQUIRE_LIVE_TESTS=1` is set (enforced strictly across both `dst-sim` and `dst-rl` with zero fixture fallbacks or silent skips). Pure Rust unit/regression tests run unconditionally in all environments.
- **Save hydration fidelity:** Saved world entities hydrate required active gameplay prefabs (`evergreen*`, `pillar_*`, `spider`, `minotaur`, etc.) via full `SpawnPrefab` (propagating errors cleanly) and deliberately lightweight `EntityScript` + `Transform` + optional obstacle physics records for background/unregistered prefabs; full arbitrary `OnLoad`/`LoadPostPass` component persistence for all 1,600+ prefabs is not yet implemented.
- **Client-vs-server parity expansion:** Next milestones are full Caves Ruins/Rook-interference scenarios, multi-process Python/C-ABI PPO rollouts using `libdst_rl`, and head-to-head live Steam client validation with Lag Compensation OFF.
- **Reference docs:** See [docs/research/ARCHITECTURE_SPEC.md](research/ARCHITECTURE_SPEC.md), [docs/FINDINGS.md](FINDINGS.md), [docs/ARCHITECTURE.md](ARCHITECTURE.md), [docs/VALIDATION.md](VALIDATION.md), and [docs/RUNTIME_PLAN.md](RUNTIME_PLAN.md).
