# Unified Handoff & Next-Stage Plan: DST MCP + `dst-rust-sim` (`dst_native_v1`)

> **Single authoritative handoff document** (collapsed from root `docs/HANDOFF.md` and `sim/dst-rust-sim/docs/HANDOFF.md` after merging the 10-crate full-game Rust DST simulator into `sim/dst-rust-sim/` at `9cb09cc`..`ac192d6`).
> **Last updated:** December 29, 2026 (`main` baseline `ac192d6`, DST Build `768999`).

---

## 1. Current Focus & End-to-End Goal

**Active Objective:** Train new **`dst_native_v1`** models on the real-Lua full-game Rust simulator (`sim/dst-rust-sim/`) against the locked [RL_NATIVE_V1_SPEC.md](../sim/dst-rust-sim/docs/RL_NATIVE_V1_SPEC.md) contract for **Wilson Overworld and Caves**, verified with upgraded `dst-viewer` operator acceptance replays and ready for operator review.

Live expedition trials are **closed cleanly** (`0` DST servers, `0` Steam clients, `0` stale map-model servers). Root `main` remains at a clean, fully tested baseline (Pure MapUNet v3 + Adapter `0.29.0` live `r8` combat intact).

### Active Execution Roadmap (Spec-Locked -> Trained `dst_native_v1` Models)

1. **Stage 1 — Training-Sim Readiness Profile, Combat Roster Parity Gate & Round 7 Cleanup (`F-065`..`F-069`):**
   - Clean up waived Round 7 Codex items (`F-065`..`F-069`: RMB+LMB `GetInventoryActions` for equipped lantern `TURNON`/`TURNOFF`, crafted torch `17.0` dmg/`2.0` range, Stage 2a/2b timing clarity, `IsRiding`/`IsHeavyLifting` getter error propagation).
   - Fix all 5 P0 + key P1 host hooks discovered across `.local/scripts.zip` (Build `768999`) and expand full-Lua hydration beyond the initial 26 prefabs to the full Overworld + Caves combat/survival roster.
   - Profile the real-Lua `dst_native_v1` 15 Hz step loop and replace per-tick `lua.load(...)` recompilation with a **1-call cached Lua extractor + Rust O(1) `TagSet` bitsets + cached RPC closures** (`~100–300×` fewer FFI crossings, `~3.5–5×` single-core speedup).
2. **Stage 2 — Zero-Copy Multi-Process Real-Lua `DstNativePool` + Arena/Map Seeding + Legacy Parity:**
   - Back `DstNativePool` (`libdst_rl` C-ABI) with a cross-platform (macOS ARM64 + Linux x86_64/ARM64) `MAP_SHARED` `mmap` + anonymous-pipe multi-process worker pool (`MpSimPool` + `dst-rl-worker`) + shared RO `mmap` `ScriptsArchive`, sidestepping LuaJIT 2.1 `mprotect()`/`libmalloc` single-process contention.
   - Fix `DSTCA001`/`.npz` geometry parity gaps (`road_grid`, `web_grid`, multi-role spawns/archetypes, taxonomy hash validation), implement the canonical Overworld + Caves scenario bank, and add an additive zero-cheat training-only `priv_obs[528]` Critic side-channel (`dst_pool_priv_spec`, `dst_pool_priv_ptr`).
3. **Stage 3 — `dst-viewer` Operator Acceptance Visibility Upgrade:**
   - Fix coordinate/facing parity (`+Z` = UP, DST `rot_deg`) and dead KTEX ground-tile rendering, populate missing Tier-0 `DSTRPL01` v2 fields (`rl_step`, `static_*`, `temperature`/`moisture`, `TARGETING`, 32-slot inventory, `RpcQueued`/`RpcDelivered`), support optional `<stem>.rl.jsonl` sidecar telemetry (`dst_native_v1` 9-verb compass, `arg1`/`arg2` target beams, `clr8`/`light8`/`web8` 20u rays, 34u vision ring, Charlie timer, `rec_obs[24]` recipe strip, reward/value/entropy sparkline), and add `--dir` multi-replay gallery mode.
4. **Stage 4 — `dst_native_v1` PyTorch PPO Trainer (`sim/native_train/`) & Wilson Overworld + Caves Training:**
   - Implement the locked §7.2 9-verb autoregressive pointer-head PPO architecture upgraded with SwiGLU + QK-Norm + pairwise 2D relative spatial bias + circular ray Conv1d + fused reset-span GRU BPTT + Gumbel-Max sampling + Asymmetric Privileged HL-Gauss Critic + aux physics heads + dual-level PFSP/PLR + `$0` Truth Gate + 4-Table Behavior Runner.
   - Smoke-test on `SimPool`, then train real-Lua Overworld and Caves models (Mac M5 Max 36G / Colab GPU / Windows RTX 3070), exporting held-out validation metrics, Behavior Runner reports, and `.dstreplay` + `.rl.jsonl` bundles for operator inspection in `dst-viewer`.

### Real-Lua policy replay verification

Build the release binaries for `dst-rl` and `dst-viewer` in `sim/dst-rust-sim`. From the repository root, record into a fresh private directory.

```sh
python -m sim.native_train.record_replay --checkpoint .local/best.pt \
  --scenarios spider_combat,ow_tallbird_night --out-dir .local/replays \
  --scripts-zip .local/scripts.zip --arena-bank .local/combat_arenas/val.bin
sim/dst-rust-sim/target/release/dst-viewer serve --dir .local/replays
```

The actor receives only client tensors. Add `--critic` for value estimates from the same client inputs. The recorder marks early cutoffs as truncated. Real-Lua evaluation defaults to the environment horizon and reports scenarios without tier targets as unrated.

Local verification covered all 25 scenario constructors, a 675-step spider timeout, and a 20-decision untrained checkpoint replay with 41 frames and 20 sidecar rows through the gallery, frame and telemetry APIs. Trained-policy acceptance remains pending.

---

## 2. Verified Baseline State (`main` at `ac192d6`)

### 2.1 Full-Game DST Rust Simulator (`sim/dst-rust-sim/`, Build `768999`)

10 Cargo workspace member crates (`dst-core`, `dst-anim`, `dst-physics`, `dst-world`, `dst-lua`, `dst-sim`, `dst-replay`, `dst-viewer`, `dst-rl`, `dst-bullet3-src`) plus 2 excluded `[patch.crates-io]` vendored Lua source crates (`dst-luajit-src` with `LJ_MAX_UPVAL = 120`, `dst-lua51-src`). All crates build and test `--offline`. Local Klei archives, saves, textures, and traces remain strictly outside Git under `.local/`.

#### Live Dedicated-Server Measurements vs Implemented Host Sequencing (macOS Build `768999`)
Documented in [LIVE_DST_MEASUREMENTS.md](../sim/dst-rust-sim/docs/research/LIVE_DST_MEASUREMENTS.md):
- `GetTickTime() = f64(1.0f32 / 30.0f32) = 0.033333335071802139` (`> FRAMES = 1/30` in `f64`), preserving exact `SGManager:Sleep` tick scheduling (`FrameEvent(14)` -> `+14t`, `SetTimeout(1.5)` -> `+45t`).
- Ancient Guardian 15-frame vs 16-tick leap resolution: `jump_atk_loop` is 15 frames; `AnimManager` steps *after* `Update()`, delivering direct `animover` at `T+14` and buffering `SG:animover` -> `jumpland()` to `T+15` (same tick as Ring 1 `DoTaskInTime(0)`), with Ring 2 at `T+20`.
- Pillar collision sees pre-impact velocity at `life == 1` (`v² >= 42` stun threshold), `LightWatcher` `0.05`/`0.075` hysteresis + lantern attenuation, 2D XZ `64.0u`/`76.8u` activation hysteresis, and `MapExplorer` `30.0u` reveal radius.
- **Implemented 11-step 30 Hz authoritative tick (`dst-sim`):** `WallUpdate` -> physics `2×1/60s` substeps + `OnPhysicsCollision` -> `PostPhysicsWallUpdate` -> `tick += 1` + `Pathfinder::step_tick` + netvar flush -> `StaticUpdate` + `Update` -> strict `AnimManager` step -> `LightWatcher` -> `PostUpdate` -> 2D XZ `64.0u`/`76.8u` activation hysteresis -> `MapExplorer` `30.0u` reveal -> replay frame.

#### Real-Lua Parity Gates (`crates/dst-sim/tests/parity_suite.rs`, LuaJIT 2.1 + PUC Lua 5.1.5)
- **G1 Overworld Wilson Survival (`267t` vs `wilson_survival.dstreplay` v2):** Exact final HP (`120 -> 121`, 2-tick carrot `quick_eat`), exact hunger (`131.4062`), 5 chops + `log` drop + axe durability (`100 -> 95`), `enterdark`×2 / `enterlight`×1, `lantern` `LightWatcher` (`0.7395` exact), `max_player_pos_err = 0.162u`, `!coverage_mismatch`, `player_presence_mismatch_count == 0`.
- **G2 Overworld Spider Combat (`228t` vs `spider_combat.dstreplay` v2):** Real `spiderbrain` + `SGspider`, armor-absorbed hit (`150 -> 146`, `armorwood` `94.92%` exact), 4-hit axe kill (`27.2` dmg/hit) + `monstermeat` drop, zero pre-aggro divergence (`t < 70`).
- **G3 Overworld Live Save & Surface `.npz`:** Loads `saves/master/0000000012` (`426×426`, `13,655` ents `FullShard` / `78` ents `RoiCrop(64u)`) + `wilson_session`, `MapExplorer` `30.0u` reveal, exact `64.0u`/`76.8u` hysteresis, and Surface `.npz` (`425×425`).
- **G4 Caves Ancient Guardian Gate T4 (`235t` vs `guardian_leap_and_charge.dstreplay` v2, BOTH `FastDst` & `Bullet3`):** Zero-tick parity on Leap Hit (`+45t` pre, `+14t` `FrameEvent(14)` & `DIR:animover`, `+15t` Ring 1 + `SG:animover`, `+20t` Ring 2), Leap Miss (`+15t` `collision_stun -> stun`, `+29t` `stun_loop`), Pillar Charge (`17 u/s`, `life=1`, `v²=289 >= 42` -> `+2t` stun, `rest_dist = 4.100u`), `unmatched_entity_count == 0`.
- **G5 Caves Live Save, Caves `.npz` & `DSTCA001` Arena:** Loads `saves/caves/0000000004` (`425×425`, `10,318` ents, `cave` tag, `has_ocean=false`, `Nightmare` topology), Caves `.npz`, and `DSTCA001` `val.bin` (`SubtileArenaMask`).
- **Death/ghost & strict regressions (`#79`, `F-015`..`F-070`):** Charlie darkness death & lethal spider kill assert `death` -> `ms_becameghost` -> `playerghost` -> `SGwilsonghost` + 30 ticks; allowlisted UI-only `CLIENT_RPC` tracing; arrival-time inventory/controller RPC eligibility guards; `Builder:MakeRecipeFromMenu`.

#### Locked `dst_native_v1` Contract & Test Matrices (Pre-Stage-1 Baseline)
- Contract ([RL_NATIVE_V1_SPEC.md](../sim/dst-rust-sim/docs/RL_NATIVE_V1_SPEC.md)): `obs[2313]` (`self[73]` + `inv[32,32]` + `ent[32,32]` + `rec[24,8]`), `ids[120]` (`klei_hash` `u32`), `masks[2250]` (`u8`), 9 native verbs (`0=NONE`, `1=WORLD_PRIMARY`, `2=WORLD_SECONDARY`, `3=INV_EQUIP`, `4=INV_USE`, `5=INV_DROP`, `6=INV_APPLY_INV`, `7=INV_APPLY_WORLD`, `8=CRAFT`), 52-byte `DstPoolObsSpec`, 8 `dst_pool_*` C-ABI symbols.
- Verification matrices (`--offline`, 0 clippy code warnings):
  - Default LuaJIT 2.1: **`222/222` passed**; Bullet3 (`-p dst-physics -p dst-sim --features bullet3`): **`45/45` passed**; PUC Lua 5.1.5 (`--no-default-features --features lua51`): **`42/42` passed**; Strict real Steam assets (`DST_REQUIRE_LIVE_TESTS=1 DST_DATA_DIR=...`): **`98/98` passed**; `dst-sim-cli truth-gate`: **`8/8` PASSED**.
  - Python `ctypes` + PyTorch §7.1–§7.3 verification (`python3 -W error` & `python3 -O -W error`, `numpy 2.5.5`, `torch 2.16.0`): 0 warnings, exact 9-verb brute-force chain-rule joint entropy (`max_diff = 0.00e+00`), `float64`-stabilized `-inf` masking on extreme logits.
  - Prior review lineage: 22-round core review (`118/118`), `load-save` hardening (`20/20`), and 7-round `dst_native_v1` review (`64/64` prior findings resolved, `0` P0/P1; 3 waived P2s `F-065`..`F-067` + 2 P3s `F-068`..`F-069` targeted in Stage 1).
- Single-process `sim_bench` baseline (Apple Silicon 18 HW threads, `FastDst`):
  - Cold boot `539.0 ms`, warm `Simulation::new` `363.9 ms`, in-VM reset **`27.1 µs`**, Lua heap `40.03 / 30.65 MiB/worker` (pre/post GC).
  - AG Arena (`10` ents): `1T = 420.6× RT (79.2 µs/t)` -> `8T = 138.0× RT` -> `16T = 44.5× RT`.
  - Spider Combat (`9` ents): `1T = 539.9× RT (61.7 µs/t)` -> `8T = 138.4× RT` -> `16T = 49.0× RT`.
  - Live Save `RoiCrop(64u)` (`140` ents): `1T = 907.6× RT (36.7 µs/t)` -> `8T = 177.3× RT`.
  - Standalone `Bullet3Backend`: `8.13–9.03×` scaling at `8T` (`~79,000× RT`).

### 2.2 Pure MapUNet v3 Cutover (`9a7db86`, See [MAP_UNET.md](MAP_UNET.md))
- Local v3 checkpoints (`format_version = 3`, `taxonomy_hash = f45853067b132027`, `pad_size = 512`, gitignored in `.local/map_model/v3/`):
  - `surface_unet_v3.pt` (`39,087,121` B, SHA-256 `65246a7be87653c4c664299b96c3add85577f86acdfee874aeb52f683f9d433d`, ep 29, `val_loss = 0.5133`, `22` biomes + `34` POIs = `56` targets).
  - `caves_unet_v3.pt` (`39,067,715` B, SHA-256 `bb74be580d6b1d4770d70dd59f039dcc15ec9d06032b05513bc0000af8df5c2d`, ep 30, `val_loss = 0.5701`, `21` biomes + `21` POIs = `42` targets).
- Verification: Python map suite `27/27` PASS; Node `npm test` `758/760` PASS (2 expected Windows symlink skips); standalone Workshop bundle PASS (`22` files, `1,846.6 KB`, `0` forbidden tokens); RTX 3070 CUDA loopback smoke test PASS (`Surface 328 ms`, `Caves 203 ms`, warm single-target `125 ms`).
- Note: `scripts/map-download.mjs` still points to HF v2 filenames until v3 checkpoints are published to Hugging Face.

### 2.3 Intact Live Survival & Combat Baseline (Adapter `0.29.0`)
- Live pure-Lua 5.1.4 `15 Hz` `combat_v2 rev 15 r8` (`2bc07c4`, `0.000000 KB/step` GC):
  - `combat_surface_r8`: Locked `test.bin` (`n=1,060`) `CORE53 = 83.78%`, `herds = 50.0%` (`78/104` real `6.0 u/s` Beefalo pairs), `Standoff = 32/32`; `9/11` live Steam Surface wins (`3× 0`-hit wins + live `loot_hold` lantern recovery).
  - `combat_caves_r8`: Locked `test.bin` (`n=864`) `ALL42 = 85.07%`, `93%` dropped-lantern recovery (`637/682`), `Standoff = 32/32`.
- Recent expedition fixes on `main`: `da15b96`/`78d3061` (passive vs hostile shadow differentiation, temporary `eval_shadow_retarget`), `3e70266` (`map_guidance` HUD guard + carrot pickup). *Operator rule: remove temporary Lua overrides (`eval_shadow_retarget`, `steer_around_dropperweb`) once learned natively in `dst_native_v1` RL and live-verified.*
- Private datasets preserved in ignored `.local/` (**NEVER commit or upload**): `.local/scripts.zip`, `.local/human-demos/` (`167,326` frames across 3 full manual AG kills + Attempt-26b telemetry), `.local/combat_arenas/{train,val,test}.bin` (`test.bin` LOCKED ONE-SHOT locally), `.local/map_dataset/{surface,caves}/*.npz` (`4,990` surface / `4,966` caves).

---

## 3. Next-Stage Engineering Plans (4 Preparation Pillars)

### Pillar 1: Hydrating Entities Beyond the Initial 26 Prefabs & FFI Extraction Batching

#### A. Current 26-Prefab Gate & Host-Hook Gap Matrix
Full-Lua `SpawnPrefab` hydration is currently gated by `is_full_hydration_prefab` (`sim/dst-rust-sim/crates/dst-sim/src/simulation.rs:158-188`) and `RoiCrop` / `<= 256` / `76.8u` active radius (`simulation.rs:1245-1363`). Non-whitelisted prefabs become inert stubs (no `AddNetwork`, no `AnimState`, invisible to `ZeroCheatView`).

In-memory inspection of Build `768999` `.local/scripts.zip` across the 58-prefab target Overworld + Caves combat/survival roster surfaced these exact blockers:

| Priority | Gap / Blocker | Exact Location | Affected Target Prefabs | Fix |
|---|---|---|---|---|
| **P0** | Incomplete `PREFAB_FILE_ALIASES` & wrong `berries = "berries"` | `dst-sim/src/bootstrap.rs:732-812` | 23+ multi-prefab factories & child FX (`shadowcreature`, `nightmarecreature`, `rook`/`bishop`/`knight`, `spider`, `bee`, `hats`, `amulet`, `armor_marble`, `preparedfoods` [`perogies`, `trailmix`], `mushrooms` [`blue_cap`], `veggies` [`berries`], `treasurechest` [`minotaurchest`], `slurper`, `bishop_charge`, shadow/combat FX) | Fix `berries = "veggies"` and populate complete deterministic prefab->file aliases for all roster & child FX prefabs. |
| **P0** | `TheWorld.state.precipitationrate` is `nil` | `dst-sim/src/bootstrap.rs:1085-1115` | `torch`, `campfire`, `firepit`, `burnable`, `perishable` (unguarded `1.8 * precipitationrate` arithmetic crash) | Initialize `precipitationrate = 0`, `iswet = false`, `iscave = is_caves`, `startrain = false`, `stopday = false`. |
| **P0** | `TheWorld.components.uniqueprefabids` missing | `dst-sim/src/bootstrap.rs:1079-1122` | `beefalo` (`components/uniqueid.lua:5` unguarded deref) | Attach `world:AddComponent("uniqueprefabids")` at bootstrap. |
| **P0** | 4 unpreloaded global Brain behaviours (`strict.lua`) | `dst-sim/src/bootstrap.rs:952-966` | `pigman`, `bunnyman`, `beefalo`, `bat`, `killerbee` (`ChattyNode`, `AvoidElectricFence`, `MinPeriod`, `FindFlower`) | Preload `behaviours/{chattynode,avoidelectricfence,minperiod,findflower}` at bootstrap. |
| **P0** | Missing `AnimState` hat methods | `dst-lua/src/proxies/anim.rs:640-697` | Full-helm & skinned hats (`UseHeadHatExchange`, `OverrideSkinSymbol`) | Add zero-FFI no-op entries in `register_anim_state`. |
| **P0** | Synthetic offline `AnimCatalog` (~45 banks) | `dst-rl/src/sim_bridge.rs:2415-2694` | New roster prefabs when `DST_DATA_DIR` is unset (`step_animations` hard-errors on `MissingAnimation`) | Require real `DST_DATA_DIR` for full-roster runs and expand offline synthetic bank fixtures for unit tests. |
| **P1** | `GroundCreep::set_circle_radius` clamp bug | `dst-world/src/ground_creep.rs:88` | `spiderden`, `dropperweb` creep radius clamping (`radius.min(self.max_radius.max(radius))` never clamps) | Fix to `radius.clamp(0.0, self.max_radius)`. |
| **P1** | `LightWatcher::new` defaults `in_light = true` | `dst-world/src/light.rs:124-137` | Spurious tick-1 `enterdark` on Caves spawns | Initialize `in_light` from `get_light_at_point(pos) >= light_thresh`. |
| **P1** | Dynamic `world.net` drivers (`clock`, `seasons`, `nightmareclock`, `weather`, `caveweather`) | `dst-sim/src/bootstrap.rs:1054-1056` | Nightmare phase transitions (`crawlingnightmare`/`monkey`), diurnal sleep (`tallbird`/`beefalo`/`bunnyman`), full-moon `werebeast`, acid rain (`acidinfusible`) | Attach shard-appropriate `world.net` components for full-survival / dynamic-clock scenarios (LuaJIT `LJ_MAX_UPVAL=120` already supports `weather.lua`). |
| **P1** | Full save persistence (`SpawnSaveRecord` / `SetPersistData` / `LoadPostPass`) | `dst-world/src/dst_save.rs:130-137`, `dst-sim/src/simulation.rs:367-391` | Saved entity component state, `herdmember`<->`herd`, `homeseeker`<->`childspawner`, `entitytracker`, container contents, player `UserSession` inventory/vitals | Retain per-entity `data_lua`/`scenario` in `HydratedEntity` and wire DST's 2-pass `POPULATING = true` -> `SetPersistData` -> `LoadPostPass` sequence (with ROI dependency closure). |

#### B. Real-Lua 15 Hz Step Loop FFI Batching
Current `extract_native_zero_cheat_view` (`sim_bridge.rs:483-1517`) + `dispatch_rpc_now` (`simulation.rs:644-995`) performs **5–6 full Lua `lua.load(...)` chunk recompilations** and **~4,000–14,000 Lua<->Rust FFI crossings per 15 Hz step**, rebuilds `CRAFTING_FILTERS` across all `969` `AllRecipes` every tick, invokes extraction on both sub-ticks of `ticks_per_step = 2` even when `obs_delay_ticks == 0`, and scans all `W×H` map tiles (`181,476` on 426²) in `collect_fog_gated_map_state` (`sim_bridge.rs:1895-1907`).

**Batched 1-Call Architecture (bit-exact `dst_native_v1` parity):**
1. Pre-compile and cache 1 unified `_DST_RL_EXTRACT` Lua function + 9 cached RPC dispatch closures once at `Simulation` boot (`0` `lua.load` compiles/step).
2. Precompute `RECIPE_CAT_BITS[name]` and dense `MENU_RECIPES[]` once after `recipes.lua` loads (zero `CRAFTING_FILTERS` rebuilds, zero `pcall(function()...end)` closure allocations).
3. Shift all fuel/repair/drop/nightvision/machine tag queries out of Lua into Rust O(1) pre-interned `TagId` checks on `EntityRecord.tags` (`0` FFI calls, `0` `format!()` allocations).
4. Merge Chunk 1 (player/inv/recipes) + Chunk 2 (`aggro_set` for pre-filtered 34u `_combat` GUIDs) into ONE Lua call writing directly into a reusable Rust scratch sink.
5. Extract once per 15 Hz step when `obs_delay_ticks == 0` (keeping pure-Rust `LightWatcher` darkness ticking every 30 Hz tick) and gate `collect_fog_gated_map_state` behind `include_fog_tiles: bool` (`false` in RL training, `true` in `mapunet-trial`).

---

### Pillar 2: Sim & Training Parity with Legacy Rust Sims (Deprecation Plan)

Before deprecating `sim/dst-combat-sim` (`combat_v2`, 86 active scenarios, 43 species), `sim/dst-ag-sim` (`ag_v2`), `sim/combat_train`, and `sim/train`, `sim/dst-rust-sim` + `sim/native_train/` must reach full functional parity on all operator combat goals:

1. **Operator Combat & Survival Objectives (No Tactical Lua Software Gates):**
   - **Nightmare/shadow mastery (`crawlinghorror`, `terrorbeak`, `crawlingnightmare`, `nightmarebeak`, `ruinsnightmare`):** `>= 2.0` hits/teleport (pre-windup hit -> F9 walk-cancel dodge -> post-whiff hit + `appear` free hit), zero multi-frame `atk_pre` face-running.
   - **Chasms & Pan Flute economy:** Never void-swing or waste Pan Flute on unreachable chasm mobs, immune mobs (`frankenpig`, shadows), or lone safe mobs; enforce `> 5.2u` cast spacing (avoid hitstun cancel).
   - **Equipment/slot & carried-only refuel:** Mid-fight `molehat <-> footballhat`, `minerhat`, `yellowamulet <-> armorwood/armormarble/backpack`, stale `< 50%` Ham Bat swap, carried/worn-only `InvApplyInv` refueling (no ground-fuel leaks), Slurper head-latch strip & knocked-off helmet recovery.
   - **Hazards, darkness & multi-mob tactics:** `dropperweb` (`r = 5.0u`), `tentacle`/`bigshadowtentacle` (`r = 4.0u`), localized dark pockets & `< 15%` torch stub discipline (never self-cancel `CRAFT`), `> 5.2u` quick-heal spacing, `beefalo_pair[axe]` real `6.0 u/s` herd split, `rook`/`rook_nightmare` spacing (`AGENTS.md`), `depthworm_wave` focus-fire, `tallbird_night` carried-lantern recovery.
2. **25 Canonical Parameterized Scenarios** (collapsing 86 redundant legacy scenarios + AG without losing coverage):
   - **6 Surface (`ow_*`):** `ow_spider_skirmish`, `ow_tallbird_night`, `ow_beefalo_pair_day_night`, `ow_pig_hound_pack`, `ow_clockwork_rook_interference`, `ow_swamp_goat_coast_misc`.
   - **8 Caves (`cv_*`):** `cv_shadow_nightmare_mastery`, `cv_ruins_clockwork_chasm`, `cv_cave_spiders_webs_dark`, `cv_depthworm_wave`, `cv_monkey_panflute_econ`, `cv_slurper_frog_gear_recovery`, `cv_bunnyman_bat_slurtle`, `cv_dark_ruins_escape`.
   - **4 Cross-Shard Lifecycle (`lc_*`):** `lc_midfight_equip_refuel`, `lc_midfight_heal_craft`, `lc_tentacle_hazard_kite`, `lc_wanted_loot_scavenge`.
   - **2 Survival (`surv_*`) + 1 Deferred Boss:** `surv_overworld_opening`, `surv_caves_ruins`, `boss_ancient_guardian` (deferred until Overworld/Caves mob RL lands).
   - *`EngageTarget` mapping without changing `obs[2313]`:* place the designated target's `(x, z)` in `TaskConditioning.waypoint` (`self_obs[45..49]`) under `TaskMode::FightClear`.
3. **4 `DSTCA001` / `.npz` Geometry Hydration Gaps to Close:**
   - Wire `SubtileArenaMask.road_grid` into `RoadManager::is_on_road` (`arena_bin.rs:299` currently drops roads, losing 1.3× road speed).
   - Wire `SubtileArenaMask.web_grid` into `GroundCreep::on_creep` & `compute_web8` (beyond `CreepCircle`s).
   - Preserve all `SpawnRec` (`role=0..3`) and `archetype` on `LoadedWorld` (`arena_bin.rs:359-366`).
   - Validate `.npz` taxonomy hash (`3ad1b680272899b5` v2 vs `f45853067b132027` v3) explicitly on load (`npz.rs:21`).
4. **Lag-Comp-OFF RTT & Horizon Parity:**
   - Replace hardcoded `max_episode_steps = 900` (`60s`) & zero-RTT default in `c_abi.rs:144-152` with configurable per-scenario horizons (`45–260s`, `900s` for AG) and randomized Lag-Comp-OFF RTT covering both local loopback (`55 ± 30 ms` `[25..85 ms]`) and WAN (`180 ± 45 ms` `[120..260 ms]`).
5. **Zero-Cheat Asymmetric Privileged Critic Side-Channel (`priv_obs[528]`):**
   - Strictly additive (never modifies locked `obs[2313]`/`ids[120]`/`masks[2250]` or 52-byte `DstPoolObsSpec`): `priv_global[16]` (Charlie timer/target, unquantized vitals, episode RTT, pending RPCs, time rem, wave counters, archetype) + `priv_ent[32, 16]` (hidden HP %, max HP, attack CD, windup/recovery, chase timer, leash, burn/sleep, armor DR, true ground fuel, Pan Flute immunity, brain state, goal/loot bit).
   - Exposed via `dst_pool_priv_spec` + `dst_pool_priv_ptr` (returns `NULL` whenever disabled on eval/live pools). Actor module never accepts `priv_obs`; checkpoints split `actor_state_dict`, `critic_state_dict`, and `aux_state_dict`.
6. **PyTorch Trainer (`sim/native_train/`):**
   - Actor: `d=256`, 4–6 layers Pre-RMSNorm + SwiGLU + QK-Norm + circular Conv1d (`clr8`/`light8`/`web8`) + pairwise 2D relative spatial bias + fused `nn.GRU` with `_run_gru_with_resets` (`rollout_len=128`, `bptt_len=64`) + §7.2 exact `float64` chain-rule joint `log_prob`/`entropy` + Gumbel-Max zero-CPU-sync sampling + survival verb bias floor (`-6.0`).
   - Critic: Separate asymmetric privileged Critic + Two-Hot Symlog `HL-Gauss` (`K=51` bins) + optional training-only aux physics heads (`hp_frac`, `incoming_hit`, `windup_next`).
   - Curriculum/Eval: Dual-level PFSP + arena-seed PLR over `train.bin` (`3,206` arenas) + `.npz` `RoiCrop(64u)`, continuous validation on `val.bin` (`673` arenas), 4-Table Behavior Runner gates (`action_ok >= 99%`, `0%` takeover, `0` buried verbs, Standoff 32/32), **LOCKED ONE-SHOT `test.bin` (`673` arenas)** strictly for final local grading.
   - Deprecation gate: retire `dst-combat-sim`/`combat_train` only after `sim/native_train/` passes Table 1–4 gates on `val.bin` + live Steam verification (Lag Comp OFF); retire `dst-ag-sim`/`train` after `boss_ancient_guardian` matches World 7 Day 9.74 parity.

---

### Pillar 3: Threaded vs Multi-Process Operation on Mac + Linux Hosts (LuaJIT Contention)

Binary inspection (`nm -u`, `otool`, `sim_bench` disassembly) and `dst-luajit-src` source audit established the exact root causes behind single-process Apple Silicon multi-thread collapse (`420.6× RT @ 1T` -> `44.5× RT @ 16T`):

1. **Raw `mprotect()` W^X serialization & cross-core TLB shootdowns:** `dst-luajit-src` compiles with `LJ_GC64=1`, `LUAJIT_SECURITY_MCODE=1`, `LJ_UNWIND_EXT=1`, and **ZERO `MAP_JIT` / `pthread_jit_write_protect_np`**. Every trace compilation and side-trace exit patch issues 2× `mprotect()` + `__clear_cache()`, acquiring XNU's process-wide `vm_map_lock` and broadcasting `TLBI` shootdowns across all cores.
2. **Narrow ARM64 `±62 MiB` mcode window & global `__register_frame` lock:** `LJ_TARGET_JUMPRANGE=27` on ARM64 (vs `31` / `±1,022 MiB` on x86_64) causes `mmap`/`munmap` probe collisions across concurrent VMs, and every `mcode_allocarea()` serializes on `libunwind`/`dyld` (macOS) or `libgcc_s` (Linux) EH-frame locks.
3. **`mlua 0.10.5` routes 100% of Lua heap allocations through system `malloc`:** Under `LJ_GC64=1`, `RawLua::new` passes `mlua::memory::ALLOCATOR` -> `std::alloc::System`, funneling all `~31–40 MiB/VM` Lua allocations & GC churn into global `libmalloc` magazine locks (macOS) / `ptmalloc2` arenas (Linux).
4. **Thread-safety rule:** `Simulation` is `!Send`/`!Sync` (`Rc<RefCell<HostState>>`, no `mlua/send`). Never migrate Lua VMs across Rayon work-stealing queues; any multi-thread worker must pin 1 VM per OS thread.

#### Cross-Platform Multi-Process Zero-Copy `MpSimPool` Architecture (Zero New External Crates)
Uses only `std` + `libc 0.2.192` (already locked in `Cargo.lock` for 100% `--offline` builds):

- **Topology:** **`W = 12–16` processes × `T = 1` thread** on macOS ARM64 (M5 Max 18c/36G) and **`W = P` processes × `T = 1` thread** on Linux x86_64/ARM64 (Colab/Modal/CUDA) and Windows x86_64 (RTX 3070). Each worker process gets an independent `vm_map_lock`, `pmap` (zero cross-process TLB shootdowns), `±62 MiB` mcode space, `libunwind` lock, and `libmalloc` arenas.
- **Zero-Copy `MAP_SHARED` `mmap` Layout (`ShmRegion`, 64 B array / 128 B cache-line aligned):**
  - Backing `0600` file in `/dev/shm` (Linux, fallback `$TMPDIR`) or `$TMPDIR` (macOS), unlinked immediately after all `W` workers attach & ack `READY` (automatic kernel reclamation on `SIGKILL`, zero leaked files).
  - Contiguous `[N, 2313]` `obs`, `[N, 120]` `ids`, `[N, 2250]` `masks`, `[N, 4]` `actions`, `[N]` `rewards`/`dones`, plus optional `[N, 528]` `priv_obs` (`12.0 KiB/env` base + `2.1 KiB/env` critic -> only `~3.5 MiB` SHM at `N = 256`).
  - Coordinator shares a single read-only `MAP_SHARED` flat `ScriptsArchive` (`~51 MiB` total physical RAM shared across all `W` workers instead of `~55 MiB × W` duplicated heap).
- **Synchronization & Crash Safety:** Per-worker anonymous OS pipes (`cmd_pipe` -> stdin, `ack_pipe` <- stdout) exchanging 8-byte atomic `CmdMsg`/`AckMsg` (`~20–40 µs` RTT across `W=16` vs `~0.8–1.6 ms` batched step = `< 2.5%` IPC overhead, zero idle CPU spin during GPU updates, immediate EOF crash detection + Linux `PR_SET_PDEATHSIG`).
- **Memory & Throughput Projections (15 Hz Real-Lua Steps/s = 2×30 Hz ticks, after 1-call cached Lua extraction):**

| Host Target | Pool Config (`W × E = N`) | Estimated Sim RSS (Shared RO Archive) | Projected 15 Hz Real-Lua Steps/s | Wall Time / 1M Steps |
|---|---:|---:|---:|---:|
| **Mac M5 Max (18c, 36 GiB)** | `16 × 4 = 64` / `16 × 8 = 128` | `~3.5 / 6.7 GiB` (`~4.4 / 8.6 GiB` RoiCrop) | **~58k–94k steps/s** (`3,870–6,270× RT`) | **~11–17 s** |
| **Linux / Colab (8 vCPU, 16 GiB)** | `8 × 4 = 32` / `8 × 8 = 64` | `~1.8 / 3.4 GiB` | **~19k–27k steps/s** | ~37–53 s |
| **Linux Cloud (32–64 vCPU, 64 GiB)** | `32 × 4 = 128` / `64 × 4 = 256` | `~6.9 / 13.6 GiB` | **~75k–203k steps/s** (`5,000–13,500× RT`) | **~5–13 s** |

---

### Pillar 4: Viewer Visibility (`dst-viewer`) for Operator Acceptance

Audit of `dst-viewer` + `dst-replay` vs `sim/combat_viewer` and `sim/viewer` found a strong hardened loopback backend (`<1 ms` O(1)-chunk seeking, automated `diff_replays`, pure-Rust KTEX BC3 extraction) held back by concrete visibility gaps and active bugs:

1. **Active Bugs to Fix Immediately (T1):**
   - **Coordinate & facing inversion:** `dst-viewer` maps `+Z` downward and draws `(cos, +sin)` while DST `Transform:SetRotation(90)` moves along `-Z`. Unify `+Z` = UP (matching `combat_viewer`/`viewer` & `DSTCA001` compass) and fix forward vector sign.
   - **Dead KTEX ground tiles & wrong `TILE_COLORS`:** `extract-assets` extracts `tiles/*.png` into `manifest.tiles`, but `buildStaticTerrainCache()` never draws them and mislabels `CARPET=11`/`CHECKER=12`/walls/ocean. Wire `CanvasPattern` tile rendering, chasm-edge rim highlights, 4u checker turf, web cross-hatch, and `optTopology` polygons.
2. **Tier-0 Zero-Schema-Breakage `DSTRPL01` v2 Population (T2):**
   - Keep `REPLAY_VERSION == 2` untouched (0 breakage to existing parity tests). Populate already-defined v2 fields currently left empty in `replay_bridge.rs`: `static_{obstacles,lights,webs}`, `PlayerSnap.{temperature,moisture,vis_radius,flags,inventory[3+15+14] with real pct,tags}`, `EntitySnap.{flags(TARGETING/BURNING/CAN_SEE/HAZARD/LOOT),slot,tags}`, `ReplayFrame.{rl_step,map_overlay}`, all 12 `EventKind` variants (`Kill`/`Craft`/`Pickup`/`RpcQueued`/`RpcDelivered`), and backward-compatible optional JSON metadata (`pass`, `checkpoint_step`, `arena_archetype`, `eval_metrics`, `telemetry_sidecar`).
3. **Rich Entity & Player HUD Parity (T3–T4):**
   - Port family silhouettes, obstacle shapes, hazard glyphs, and Legend drawer; add dashed crimson `TARGETING` (`is_aggroed`) aggro tethers, unified anim/SG state badges + progress arcs, AG/Rook/Bishop/Shadow/Tentacle telegraphs, `effect_radius` AoE rings (`dropperweb` 5u, `spiderden` 9u, `tentacle` 4u), `#slot` pills, and unmistakable `SIM GROUND TRUTH HP — HIDDEN FROM ACTOR` banner on Eval HP.
   - Upgrade HUD with Temp/Wetness bars, sanity 15% tick, `player_flags` pills + Wilson armor durability arcs, compact numbered 3+15+14 inventory grid (KTEX icons + durability bars), active `rec_obs[24]` craftable recipe strip, Charlie `darkness_ticks` countdown bar + vignette, and both actor `NV` badge + operator `N` fullbright viewer toggle.
4. **Tier-1 Optional `<stem>.rl.jsonl` Sidecar + Multi-Replay Operator Gallery (T5–T6):**
   - Auto-discover `<stem>.rl.jsonl` beside `.dstreplay` (or `--telemetry`), serving `/api/telemetry_summary` and merging `rl_telemetry` into `/api/frame`: renders 8-way move compass (dimmed on buffered verbs), 9-verb mask chips + legal counts, `arg1`/`arg2` world/inventory target beams, 3-channel 20u `clr8`/`light8`/`web8` rays, `34.0u` vision circle (+ `5.0u` storm cap), Lag-Comp-OFF `pending_rpcs` ETA queue, and synchronized `reward`/`value`/`entropy` timeline sparkline.
   - Add `dst-viewer serve --dir <replays_dir>` (sandboxed scan, `/api/replays`, hot-swap primary/diff via `/api/select`, PASS/FAIL/scenario/policy filters), `◀/▶` Event Jump buttons (`Hit`, `Kill/Death`, `Craft/Drop`, `RPC`, `Div`), `[`/`]` shortcuts, `16x` speed, trajectory trails, and Split Diff hover + delta strip.

---

## 4. Operator Preferences, Invariants & Acceptance Rules

- **Lag Compensation OFF** always for manual and autonomous play; never enable automatically.
- **No tactical combat software gates:** Learn tactical combat behavior in RL training rather than stacking Lua overrides.
- **Compute policy:** Training runs on **Colab GPU**, **Windows RTX 3070 CUDA**, or **Mac M5 Max 36G** (MPS BF16 / multi-process CPU) as requested for `dst_native_v1` bring-up and operator review; reserve Windows RTX 3070 / Colab for large multi-million-step sweeps when available.
- **Public repository hygiene:** Never commit or push `.local/`, server tokens, raw logs, personal saves, private human demos/OBS recordings, hardcoded host paths, or Klei game source. Push to `origin/main` only when explicitly requested.
- **Strict zero-cheat & honest evidence:** Keep evaluator/critic privileged state strictly separated from actor observations (`ZeroCheatView`); distinguish offline synthetic unit tests, real-Lua sim tests (`DST_REQUIRE_LIVE_TESTS=1`), and live Steam client runs; never fabricate uninterrupted success claims.
- **Client-only DST/Lua invariants:** `api_version=10`, `client_only_mod=true`, `strict.lua` active, 200 top-level local cap per Lua chunk, `json.encode_compliant` for Node payloads, no client `AnimState:GetCurrentAnimationName()` (use bank-scoped `GetBankHash()` + `IsCurrentAnimation`), standalone `Constant Mind` Workshop builds must pass zero-HTTP audit (`0 QueryServer`, `0 127.0.0.1`).

### PC Live Acceptance Sequence (When Resuming Live Steam Client)
1. Run `npm test` (with DST installed so Lua tests run) and `node scripts/install-mod.mjs`.
2. Start `npm start` (pure MapUNet v3 `:8768`) and `npm run start:game-server`, then open DST with **Lag Compensation OFF**.
3. Verify `dst_observe`, `dst_predict_map` (`format_version = 3`), native `dst_join`, `dst_select_character`, normal harvest/craft/movement receipts, and clean `c_shutdown(true)` before leaving the survivor unattended. *(Controlled same-route manual vs MCP movement comparison with Lag Compensation OFF remains open.)*

---

## 5. Compact Milestone Ledger & Reference Docs

| Date | Milestone | Verified Evidence |
| --- | --- | --- |
| 2026-11-14 | Core MCP bridge, native join, Wilson select, harvest, move/stop (Mac & Windows) | `validation.json`, `validation.windows.json` (Lag Comp OFF) |
| 2026-11-15–23 | Continuous survival, day-8 backpack/armor/spider kill, paired cave travel, wormholes, beard storage | `validation.early-survival.windows.json`, `validation.continuous-play.mac.json` |
| 2026-12-20–27 | Clean-room Rust simulators (`dst-ag-sim`, `dst-combat-sim`), `GRU-256` AG RL (`rev 14`), `Constant Mind` Workshop bundle | `91c6b52`, `167396b`, `28c56ee` |
| 2026-12-28 | Adapter `0.27.0` (`r8` dual-shard pure-Lua `15 Hz`), expedition recorder `0.28.0–0.28.1`, 3 human AG runs (`167k` frames) | `2bc07c4`, `886625f`, `9/11` live Surface wins |
| 2026-12-29 | Pure MapUNet v3 cutover (`56` Surface / `42` Caves targets), merged 10-crate `sim/dst-rust-sim/` (`dst_native_v1` v1.0 Final, `222/222` tests, G1–G5 parity) | `9a7db86`, `9cb09cc`, `ac192d6` |

**Key Reference Documents:**
- [sim/dst-rust-sim/docs/RL_NATIVE_V1_SPEC.md](../sim/dst-rust-sim/docs/RL_NATIVE_V1_SPEC.md) — Locked `dst_native_v1` v1.0 Final contract, C-ABI, migration tables, live client spec, PyTorch reference.
- [sim/dst-rust-sim/docs/research/ARCHITECTURE_SPEC.md](../sim/dst-rust-sim/docs/research/ARCHITECTURE_SPEC.md) & [LIVE_DST_MEASUREMENTS.md](../sim/dst-rust-sim/docs/research/LIVE_DST_MEASUREMENTS.md) — Crate boundaries & authoritative Build `768999` server measurements.
- [sim/dst-rust-sim/docs/FINDINGS.md](../sim/dst-rust-sim/docs/FINDINGS.md), [ARCHITECTURE.md](../sim/dst-rust-sim/docs/ARCHITECTURE.md), [VALIDATION.md](../sim/dst-rust-sim/docs/VALIDATION.md), [RUNTIME_PLAN.md](../sim/dst-rust-sim/docs/RUNTIME_PLAN.md).
- [docs/MAP_UNET.md](MAP_UNET.md) — MapUNet v3 architecture, taxonomy, and inference service.
