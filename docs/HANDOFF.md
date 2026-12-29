# Session handoff

**Current state** — Implemented and verified 12-crate Cargo workspace (`dst-core`, `dst-anim`, `dst-physics`, `dst-world`, `dst-lua`, `dst-sim`, `dst-replay`, `dst-viewer`, `dst-rl`, plus vendored `dst-luajit-src`, `dst-lua51-src`, `dst-bullet3-src`) targeting Don't Starve Together build **768999**. All tests build and run offline (`--offline`). Local Klei archives, saves, textures, and traces remain strictly outside Git under `.local/`.

## Verified capabilities & evidence levels

Distinguishing evidence levels per `AGENTS.md`:

### 1. Live dedicated-server measurements (macOS DST build `768999`)
Documented in [docs/research/LIVE_DST_MEASUREMENTS.md](research/LIVE_DST_MEASUREMENTS.md) and captured privately under `.local/live_harness/references/`:
- Authoritative 11-step 30 Hz tick pipeline (`WallUpdate` -> Bullet `2×1/60s` + `OnPhysicsCollision` with pre-impact velocity at `life==1` -> `PostPhysicsWallUpdate` -> `tick += 1` + `Pathfinder::step_tick` + netvar flush -> `StaticUpdate` + `Update` -> native `AnimManager` step -> `LightWatcher` -> `PostUpdate` -> 2D XZ `64.0u`/`76.8u` activation hysteresis -> `MapExplorer` `30.0u` reveal -> replay frame).
- `GetTickTime() = f64(1.0f32 / 30.0f32) = 0.033333335071802139` (`> FRAMES = 1/30` in `f64`), preserving exact `SGManager:Sleep` tick scheduling (`FrameEvent(14)` -> `+14t`, `SetTimeout(1.5)` -> `+45t`).
- Resolution of the 15-frame vs 16-tick Ancient Guardian leap discrepancy: `jump_atk_loop` is 15 frames; `AnimManager` steps *after* `Update()`, delivering direct `animover` at `T+14` and buffering `SG:animover` -> `jumpland()` to `T+15` (same tick as Ring 1 `DoTaskInTime(0)`), with Ring 2 at `T+20`.

### 2. Automated real-Lua parity suite (`crates/dst-sim/tests/parity_suite.rs`, build `768999`)
Runs unmodified `scripts.zip` prefabs (`wilson`, `minotaur`, `spider`, `evergreen_short`, `lantern`, `axe`, `armorwood`, `carrot`, `pillar_ruins`), real StateGraphs (`SGwilson`, `SGspider`, `SGminotaur`), real Brains (`spiderbrain`, `minotaurbrain`), and real Components (`groundpounder`, `combat`, `locomotor`, `workable`, `eater`, `inventory`, `worldstate`, `recipes`, `update`). Verified on both patched **LuaJIT 2.1** (`LJ_MAX_UPVAL = 120`, default) and **PUC Lua 5.1.5** (`--no-default-features --features lua51`):
- **G1 Overworld Wilson Survival (`267t` vs `wilson_survival.dstreplay`):** Exact HP (`120 -> 121`, `0` HP mismatches across 267 ticks), hunger (`131.4062` vs live `131.4062`), 5 chops + `log` drop + axe durability (`100 -> 95`), `enterdark`×2 / `enterlight`×1, `lantern` `LightWatcher` value (`0.7395` vs live `0.7395`), `max_player_pos_err = 0.162u`.
- **G2 Overworld Spider Combat (`228t` vs `spider_combat.dstreplay`):** Real `spiderbrain` + `SGspider` aggro/chase/attack; armor-absorbed hit (`150 -> 146`, `armorwood` `94.92%` exact); 4-hit axe kill (`27.2` dmg/hit) + `monstermeat` drop.
- **G3 Overworld Live Save & Surface `.npz`:** Loads `saves/master/0000000012` (`426×426`) + `wilson_session` in both `FullShard` (`13,655` hydrated runtime entities) and `RoiCrop(64u)` (`78` hydrated runtime entities discovered via `FindEntities`), `MapExplorer` `30.0u` reveal, exact 2D XZ `64.0u`/`76.8u` activation hysteresis, and Overworld `.npz` (`425×425`).
- **G4 Caves Ancient Guardian Gate T4 (`235t` vs `guardian_leap_and_charge.dstreplay`, BOTH `FastDst` & `Bullet3`):** Exact zero-tick parity on Leap Hit (`+45t` pre, `+14t` `FrameEvent(14)` & `DIR:animover`, `+15t` Ring 1 + `SG:animover` -> `leap_attack_pst`, `+20t` Ring 2), Leap Miss (`+15t` `collision_stun -> stun`, `+29t` `stun_loop`), and Pillar Charge (`17 u/s`, `life=1` pre-impact `v²=289 >= 42` -> `+2t` `collision_stun -> stun`, `+15t` `stun_loop`, `rest_dist = 4.100u`).
- **G5 Caves Live Save, Caves `.npz` & `DSTCA001` Arena:** Loads `saves/caves/0000000004` (`425×425`, `10,318` hydrated entities, `cave` tag, `has_ocean=false`, `Nightmare` topology), Caves `.npz`, and `DSTCA001` `val.bin` (`SubtileArenaMask`).

### 3. Zero-cheat RL adapter, policies & HTML5 viewer (`crates/dst-rl`, `crates/dst-viewer`)
- Unmodified sibling `dst-mcp` client policy runtimes (`combat_lua_runtime.lua` surface/caves weights, `ag_lua_runtime.lua`, `map_unet_client.lua` `MobileUNet-64`, and live loopback PyTorch HTTP `127.0.0.1:8768` MapUNet server) executed end-to-end inside `dst-sim` under 85 ms Lag-Comp-OFF RTT and exported `.dstreplay` traces.
- `dst-viewer` serves `DSTRPL01` replays + diff timelines on `127.0.0.1` with pure-Rust KTEX BC3/DXT5 terrain/minimap tile extraction.

### 4. Release throughput & scaling findings (`sim_bench --release`, Apple Silicon 18 HW threads)
- Cold boot (`scripts.zip` load + first world): `~400 ms`; warm `Simulation::new` (shared `Arc<ScriptsArchive>`): `~128 ms`; in-VM episode reset: **`~10–12 µs`**; Lua heap post-GC: `~29.8 MiB/worker` (with full `recipes.lua`).
- **Single-thread real DST gameplay (`FastDst`):** AG Arena `~1,050–1,220× RT` (`~27–32 µs/t`), Spider Combat `~1,275–1,320× RT` (`~25–26 µs/t`), 1,000-entity Hunger+Scheduler `~1,530–1,630× RT`.
- **Single-thread `Bullet3Backend`:** AG Arena `~841× RT`, Spider Combat `~1,162× RT`. Standalone 8-thread `Bullet3Backend` stress test (after `BT_NO_PROFILE=1`, `BT_THREADSAFE=1`, atomic `uniqueId`, zero-alloc contacts) scales **`8.64×`** (`~79,000× RT`).
- **macOS ARM64 multi-thread scaling finding:** Running 8–16 full LuaJIT 2.1 VMs concurrently inside a *single* macOS ARM64 process triggers `MAP_JIT` / W^X lock contention during concurrent trace compilation. Scale parallel RL rollouts beyond 4–8 workers per process via **multi-process worker pools** (or test Linux x86_64/ARM64 without macOS `MAP_JIT` serialization).

## Known limitations & next steps

- **Unavailable live checks in clean CI:** Without local `scripts.zip`, `data/anim/`, saves, or sibling `dst-mcp` weights, live-archive tests auto-skip unless `DST_REQUIRE_LIVE_TESTS=1` is set. Pure Rust unit/regression tests run unconditionally in all environments.
- **Save hydration fidelity:** Saved world entities hydrate real gameplay prefabs (`evergreen*`, `pillar_*`, `spider`, `minotaur`, etc.) inside the active radius and lightweight `EntityScript` + `Transform` + optional obstacle physics records for background/unregistered prefabs; full arbitrary `OnLoad`/`LoadPostPass` component persistence for all 1,600+ prefabs is not yet implemented.
- **Client-vs-server parity expansion:** Next milestones are full Caves Ruins/Rook-interference scenarios, multi-process Python/C-ABI PPO rollouts using `libdst_rl`, and head-to-head live Steam client validation with Lag Compensation OFF.
- **Reference docs:** See [docs/research/ARCHITECTURE_SPEC.md](research/ARCHITECTURE_SPEC.md), [docs/FINDINGS.md](FINDINGS.md), [docs/ARCHITECTURE.md](ARCHITECTURE.md), [docs/VALIDATION.md](VALIDATION.md), and [docs/RUNTIME_PLAN.md](RUNTIME_PLAN.md).
