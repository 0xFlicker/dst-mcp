# Unified Handoff & Roadmap: DST MCP + `dst-rust-sim` (`dst_native_v1.2`)

> **Authoritative engineering handoff & next-phase plan.**
> **Last updated:** January 1, 2027 (`main` through `bd27f3c`, DST Build `768999` sim / live client `770015`).

---

## 1. Current State Snapshot

**Active Stack:** Real Steam DST client (`mod/`, Adapter `0.30.0`, Lag Compensation OFF) + Loopback MCP Bridge (`src/`, `:8766`) + Pure MapUNet v3 fog-of-war oracle (`map_model/`, `:8768`) + Headless 30 Hz Rust Build `768999` simulator (`sim/dst-rust-sim/`, `dst_native_v1.2`, `schema_version = 3`, `obs[2347]`) + PyTorch PPO trainer & loopback policy server (`sim/native_train/`) + MLflow/FastAPI training hub (`sim/train_monitor/`, `:8780`) + 2D/2.5D WebGL2 replay viewer (`dst-viewer`).

- **In-flight work:** `dst-viewer` replay visual fixes (`anim_sheets.rs`, `cinematic.html`, `index.html`).
- **Training & live processes:** Idle and cleanly torn down (`0` DST servers/clients/bridge/`serve.py` processes, WSL `pueue` idle). Live AG re-trials are intentionally paused until Phase 1 full-inventory + relentless-combat training lands.

### Current Baseline `dst_native_v1.2` Champions (Early Baselines — Need Phase 1–2 Upgrade)
These locked checkpoints prove end-to-end zero-cheat `dst_native_v1.2` training and live Steam execution, **but are not release quality yet**:
- **Overworld (`ow_distill_ny1_best.pt`, `sha256: c56938093df9...`):** Mac 116-ep `val.bin`: **`91/116` (`78.45%`)** safe wins, `0` Charlie, `15` clean, `mean_dmg = 39.41`. Remaining weak spots: `ow_s2_clockwork_pair` (`0/4`), `ow_s2_spider_pack_den` (`0/4`), `ow_s2_clockwork_trio_hambat` (`1/4`), `ow_s2_beefalo_herd_split` (`1/4`), `ow_s2_killerbee_frog_group` (`1/4`), `ow_s2_spider_den_t3` (`1/4`), `ow_s2_stand_ground` (`2/4`).
- **Caves (`cv_distill_ny5_best.pt`, `sha256: dfc9928950f2...`):** WSL 88-ep **`82/88` (`93.18%`)** / Mac **`81/88` (`92.05%`)** safe wins, `0` Charlie, `mean_dmg = 24.62`, `cv_s2_depthworm_wave` `4/4`, `cv_s2_stand_ground_caves` `2/4`.
- **Ancient Guardian V2 (`ag_v2_champion.pt`, `sha256: e52db4659c27...`):** Held-out `sealed/val.json` (`250` unseen quake+spawner rooms): **`10/250` (`4.00%`)** zero-Charlie wins, `62.66%` mean / `65.13%` median boss HP depletion (`max 99.98%`, `248/250` Charlie-free). Live Windows Steam trial (`ag_live_03`, `a503047`, Lag Comp OFF) survived 120s at `58 HP` (`88` dmg, `6` hits, `107` stun frames, `serve.py` p50 `23.5 ms`).
- **Key flaws identified from replays & live trials:**
  1. **Timid fleeing in Fight stances:** Timeout in `FightClear`/`TargetMobs` currently costs `-1.0` vs `~-6` to `-7` for death, so Wilson runs out the clock instead of fighting relentlessly.
  2. **Suboptimal DPS / kiting cadence:** No kill-speed / DPS incentive on victory or engagement pressure, so timid single-taps score the same as optimal walk-cancelled kiting.
  3. **Sparse, fixed-order training inventories:** Only ~4–8 clean items in fixed slot order caused OOD slot-index collapse (`slot 16` shovel) during live Steam trials.
  4. **Missing AG Ruins realism:** AG training lacks low-sanity (`< 50%`) Terrorbeak / Crawling Horror co-spawns and anti-corner-pinning geometry.

---

## 2. Active Next-Stage Roadmap (Phases 1–5)

### Phase 1 — Combat Reward Redesign, Full-Inventory Realism & AG Shadows
*Goal: Fix the simulator & training setup so Wilson learns optimal, relentless, zero/low-damage DST combat across realistic cluttered inventories.*

1. **Relentless Fight-Stance Reward Redesign (`dst-rl/src/real_lua_env.rs`):**
   - **Maximize DPS and minimize damage taken** as the primary combat scoring signals in `FightClear` and `TargetMobs`.
   - **Close the Timeout loophole:** Make Timeout in `FightClear`/`TargetMobs` penalize at least as severely as Death (scaled by remaining enemy HP), so running away is never a reward-maximizing refuge. Only `EvadeEscape` rewards disengagement — the external planner owns flipping to `EvadeEscape` via the Actor-Side Risk Advisor (`p_win`, `p_death_5s`, `expected_dmg_5s`).
   - **Kill-tempo / DPS & clean-kiting rewards:** Scale victory reward by fight speed / DPS efficiency alongside strong zero-hit / low-hit multipliers so animation-cancelled kiting and crisp dodging strictly dominate timid slow kills.
   - **Active engagement pressure:** Bounded no-damage stall pressure when a live target is visible and Wilson isn't dodging, healing, or recovering light.
   - **Low-HP grit:** Include low-HP starts (`30–60 HP`) in Fight stances so Wilson plays tighter (cleaner dodges, armor swaps, heals) rather than abandoning the fight.
2. **Editable Tier 0–5 Survival Inventories & Full Slot Shuffling:**
   - Review and lock the operator-editable tier spec in [TRAINING_INVENTORIES.md](TRAINING_INVENTORIES.md), then load it from a validated `config/training-inventories.json` in `roster.rs`.
   - Hydrate any additional survival-clutter prefabs approved in the review (e.g., `shovel`, `hammer`, `razor`, `charcoal`, `nitre`, `rope`, `boards`, `cutstone`, `nightmarefuel`, `thulecite`, `gears`, gems, cooked foods).
   - Fill `50%–100%` of main (`1..15`) + backpack overflow (`1..14`) slots with realistic survival clutter and **randomly shuffle slot order every reset** so the policy attends to `weapon_dmg`, `armor_absorb`, `eat_hp`, and `light_radius` instead of memorized slot indices.
3. **Ancient Guardian V2 Realism & Escape Geometry:**
   - Add realistic **low-sanity arrival mix** (most Ruins arrivals are `< 50%` sanity; mix low-sanity Terrorbeak / Crawling Horror co-spawns with clean rooms).
   - Expand multi-room escape geometry and add anti-corner-pinning shaping to eliminate chasm/void-wall corner locks.
4. **Stability & Overworld Weak-Spot Fixes:**
   - Address remaining Overworld `Stage B` weak spots (`clockwork_pair`, `spider_pack_den`, `clockwork_trio_hambat`, `beefalo_herd_split`, `killerbee_frog_group`, `spider_den_t3`, `stand_ground`).
   - If the intermittent Lua `invalid key to 'next'` error recurs during training, capture a full `debug.traceback` to pinpoint table mutation during `pairs()`.

### Phase 2 — Next-Gen GPU Training Wave & Live Steam Verification
*Goal: Train strong `dst_native_v1.2` champions on the Phase 1 curriculum and verify them live.*

1. Train upgraded **Overworld**, **Caves**, and **Ancient Guardian** `dst_native_v1.2` specialists on the WSL2 CUDA host (`pueue` single-GPU queue; Colab burst when available; Mac M5 Max for dev/eval).
2. Verify all three champions live on Steam with **Lag Compensation OFF** via `scripts/native-rl-trial.mjs` (exercising `4ef792a` `noforce = action.canforce`, full cluttered inventories, and full AG kill attempts).
3. Run the **locked one-shot local `test.bin`** (Overworld/Caves) and **locked 250 AG test saves** only after `val.bin` and live Steam acceptance pass.

### Phase 3 — Full Live Integration & Pure-Lua Workshop Distillation
*Goal: Cut over the entire live autonomous stack and standalone Workshop bundle to `dst_native_v1.2`.*

1. **Autonomous planner cutover:** Wire [survival.mjs](../src/survival.mjs), [expedition.mjs](../src/expedition.mjs), and [labyrinth.mjs](../src/labyrinth.mjs) directly to `dst_native_rl_mode` (emitting `FightClear`, `TargetMobs` + `designated_guids`, `StandGround`, `EvadeEscape`, `ForageSurvive`) and close the **Actor-Side Risk Advisor** loop so the planner flips to `EvadeEscape` automatically on crises.
2. **Remove temporary tactical Lua overrides** (`eval_shadow_retarget`, `steer_around_dropperweb`) once native RL handles them live.
3. **Standalone Workshop distillation (`Constant Mind`):** Distill `dst_native_v1.2` champions into compact zero-HTTP pure-Lua 5.1.4 inference (`0 KB/step` GC) and update [build-workshop.mjs](../scripts/build-workshop.mjs) so the standalone Workshop bundle no longer depends on legacy runtimes or weights.

### Phase 4 — Full Multi-Day Survival Simulation in `dst-rust-sim`
*Goal: Upgrade `dst-rust-sim` from combat/boss arenas to full multi-day DST survival and arbitrary live-save resumption.*

1. **Dynamic `world.net` drivers (`dst-sim/src/bootstrap.rs`):** Attach shard-appropriate `clock`, `seasons`, `nightmareclock`, `weather`, and `caveweather` components onto `world.net` (LuaJIT `LJ_MAX_UPVAL = 120` already supports `weather.lua`; `dst_save.rs` already parses saved `world_network.persistdata`) to drive real day/dusk/night progression, winter/summer thermal exposure, rain/acid rain, diurnal mob sleep, full-moon werepigs, and nightmare cycles.
2. **Full save persistence (`dst-world/src/dst_save.rs`, `dst-sim/src/simulation.rs`):** Retain per-entity `data_lua`/`scenario` in `HydratedEntity` and implement DST's 2-pass `POPULATING = true` → `SpawnSaveRecord` → `SetPersistData` → `LoadPostPass` sequence (with ROI dependency closure for `herdmember`/`homeseeker`/`entitytracker`, container contents, and player `UserSession` vitals/inventory).

### Phase 5 — Legacy Retirement, Privacy Scrub & Public GitHub / Hugging Face Release
*Goal: Remove all obsolete stacks, audit the repo clean, and publish a polished release.*

1. **Retire legacy simulators, trainers, viewers, hosts & docs:**
   - Remove `sim/dst-combat-sim/`, `sim/dst-ag-sim/`, `sim/combat_train/`, `sim/train/`, `sim/combat_viewer/`, `sim/viewer/`.
   - Remove legacy mod hosts & weights (`mod/scripts/dst_mcp/combat_host.lua`, `ag_host.lua`, `combat_lua_runtime.lua`, `ag_lua_runtime.lua`, `combat_surface_weights.lua`, `combat_caves_weights.lua`, `ag_lua_weights.lua`), `scripts/combat-trial.mjs`, legacy tests, and superseded legacy parity docs (`docs/SIM_PARITY_AUDIT.md`, `docs/CODEX_PARITY_REVIEW.md`, `docs/RUST_SIM_PLAN.md`, legacy `docs/COMBAT_ONTOLOGY*.md` references).
2. **Privacy & minutia audit:** Scan full git diff and tracked tree for private hostnames, hardcoded local paths, `.local/` leaks, tokens, raw logs, and stale notes.
3. **Polish & publish:**
   - De-slop [README.md](../README.md) around the unified `dst_native_v1.2` + MapUNet v3 + `dst-rust-sim` stack.
   - Render fresh 2.5D/2D `dst-viewer` GIFs and screenshots (Overworld, Caves, Ancient Guardian, Live Steam DST) for `docs/media/`.
   - Publish **MapUNet v3** checkpoints (`surface_unet_v3.pt`, `caves_unet_v3.pt`) and upgraded **`dst_native_v1.2`** checkpoints to Hugging Face, update [map-download.mjs](../scripts/map-download.mjs), and push the vetted release to `origin/main`.

---

## 3. Verified Platform & Architecture Summary

### Headless Rust Simulator (`sim/dst-rust-sim/`, Build `768999`)
- **Workspace:** `10` workspace crates (`dst-core`, `dst-anim`, `dst-physics`, `dst-world`, `dst-lua`, `dst-sim`, `dst-replay`, `dst-viewer`, `dst-rl`, `dst-bullet3-src`) + `2` excluded patched Lua VM crates (`dst-luajit-src` `LJ_MAX_UPVAL = 120`, `dst-lua51-src`), all building and testing `--offline`.
- **Live Server Parity (`G1–G5`):** Tick-exact parity against Build `768999` dedicated-server recordings across Overworld survival, Spider combat, live saves (`13.6k` / `10.3k` ents), Ancient Guardian leap/pillar stun (`FastDst` & `Bullet3`), and Caves arenas. `122` hydrated prefabs + `12` child FX; hot-spawned mobs (`make_hot`), carried-item body sync, wormlight/debuff/pin clean warm-reset respawn, `spore_moon`/`sporecloud` hazard cues, and `dst_guardian_rooms_v2` native spawner + quaker rooms.
- **Locked `dst_native_v1.2` Contract ([RL_NATIVE_V1_SPEC.md](../sim/dst-rust-sim/docs/RL_NATIVE_V1_SPEC.md)):** `schema_version = 3`, `obs[2347]` (`self[75]` + `inv[32,32]` + `ent[32,33]` + `rec[24,8]`), `ids[120]` (`klei_hash` `u32`), `masks[2250]`, `9` GUID-addressed native verbs, `5` external directives (`FightClear`, `TargetMobs` + `is_designated_target`, `StandGround`, `EvadeEscape`, `ForageSurvive`), `wilson_torch_7` Torch Toss, `charge_barrier` 4+4 deterministic overflow rescue (`0.57% → 99.05%` late-fight pillar visibility), authoritative Charlie ABI/gate, additive privileged critic `priv_obs[528]` (verified `actor_max_delta == 0.0` by `$0` Adversarial Truth Gate), and Actor-Side Risk Advisor.
- **Measured Throughput:**
  - Zero-copy multi-process `MpSimPool` (`W=12`, `48` envs, `train.bin` + critic + RTT): **`24,757 sps`** on Apple M5 Max.
  - End-to-end CUDA-Graph PPO (`--compile --grad-accum-steps 2`, `48` envs / `12` workers, `DST_RL_LUAJIT_MODE=off` on WSL2): **`1,059–1,444 sps`** training, **`19.4s`** parallel active-only `val.bin` eval.
  - *Note:* Tier 3 async 1-update / ping-pong PPO overlap remains optional if CPU rollout becomes faster than GPU PPO on newer GPUs.

### Replay Viewer & Multi-Host Training Monitor
- **`dst-viewer`:** 2D Tactical + 2.5D WebGL2 Cinematic viewer reading compact `DSTRPL01` v2 + `.rl.jsonl.zst` (`38×–315×` compaction), headless MP4 exporter (`scripts/export-cinematic.mjs`), DST dark/bright lighting toggle, Klei ground pivots, 67-gear atlas + Wilson bones, `448×448` multi-page boss sheets, scrolling `#policyGraph` + Risk Advisor cards, and Split Diff mode. Extract local textures into gitignored `.local/textures/` via `npm run viewer:extract-assets`.
- **`sim/train_monitor/`:** MLflow 3.x (SQLite WAL) + FastAPI hub (`:8780` private UI, `:8781` token-authenticated ingest for Tailscale Funnel / Colab, `:8770` embedded `dst-viewer`), stdlib-only resilient trainer reporter, collapsible sidebar, `uPlot` charts, 55-scenario scorecard, and on-demand replay/diff jobs.

### Live Steam `dst_native_v1.2` Bridge & MapUNet v3
- **Live Native RL (`816b2c8`, `a503047`, `4ef792a`):** Bit-exact C-ABI client snapshot encoder (`dst_encode_client_snapshot_json`), persistent-worker loopback policy server with CUDA warmup ([serve.py](../sim/native_train/serve.py)), zero-cheat Lua client host ([native_rl_host.lua](../mod/scripts/dst_mcp/native_rl_host.lua), public DST item stats + `GetOverflowContainer()` + `noforce = action.canforce`), and manifest-driven trial suite ([native-rl-trial.mjs](../scripts/native-rl-trial.mjs)).
- **Pure MapUNet v3 ([MAP_UNET.md](MAP_UNET.md)):** Local v3 checkpoints in `.local/map_model/v3/`:
  - `surface_unet_v3.pt` (`sha256: 65246a7be87653c4...`, `56` targets: `22` biomes + `34` POIs, `val_loss = 0.5133`).
  - `caves_unet_v3.pt` (`sha256: bb74be580d6b1d47...`, `42` targets: `21` biomes + `21` POIs, `val_loss = 0.5701`).
  - `scripts/map-download.mjs` still references HF v2 filenames until Phase 5 publishing.

---

## 4. Operator Invariants, Compute Policy & Acceptance

- **Lag Compensation OFF** always for manual and autonomous play; never enable automatically.
- **No tactical combat software gates:** Learn combat behavior natively in RL rather than stacking Lua overrides.
- **Zero-cheat separation:** Actor policies observe strictly client-replicated state (`ZeroCheatView`); training-only privileged critics and evaluator metrics remain structurally isolated (`actor_max_delta == 0.0`).
- **Compute roles:** Real-Lua `MpSimPool` requires Unix (`c_abi.rs` rejects native Windows). Primary GPU training runs on the **WSL2 CUDA host** via `pueue` (`parallel 1`); **Mac M5 Max** handles dev/tests/eval/replays; **Colab** serves as burst compute when available.
- **Public repository hygiene:** Never commit or push `.local/`, Klei server tokens, game source/assets, personal saves, private human demos, raw logs, or personal hostnames/paths. Push to `origin/main` only when requested.
- **Client-only Lua invariants:** `api_version = 10`, `client_only_mod = true`, `strict.lua`, `200` top-level local limit per chunk, `json.encode_compliant`, bank-scoped `GetBankHash()` + `IsCurrentAnimation` (no `GetCurrentAnimationName`), standalone Workshop builds must pass zero-HTTP audit (`0 QueryServer`, `0 127.0.0.1`).

### Live Steam Acceptance Checklist
1. Run `npm test` (with DST installed or `DST_GAME_DIR` set so Lua tests run) and `npm run install:mod`.
2. Start `npm start` (MCP `:8766` + MapUNet v3 `:8768`), `serve.py` (`:8771` when running `native_rl`), and `npm run start:game-server`, then open DST with **Lag Compensation OFF**.
3. Verify `dst_observe`, `dst_predict_map` (`format_version = 3`), native join/character selection, action receipts, and clean `c_shutdown(true)` after unattended runs.

---

## 5. Key Reference Documents

- [docs/TRAINING_INVENTORIES.md](TRAINING_INVENTORIES.md) — **Operator-editable Tier 0–5 realistic survival inventory & clutter spec (pending review before Phase 1 coding).**
- [docs/TRAINING_CURRICULUM_AND_POLICY_SPEC.md](TRAINING_CURRICULUM_AND_POLICY_SPEC.md) — 55-scenario Overworld & Caves curriculum, directives, Risk Advisor, and DPS/damage-taken reward spec.
- [sim/dst-rust-sim/docs/RL_NATIVE_V1_SPEC.md](../sim/dst-rust-sim/docs/RL_NATIVE_V1_SPEC.md) — Locked `dst_native_v1.2` tensor, hash, mask, 9-verb RPC, and C-ABI contract.
- [docs/MAP_UNET.md](MAP_UNET.md) — MapUNet v3 architecture, taxonomy, benchmarks, and inference server.
- [sim/dst-rust-sim/docs/research/ARCHITECTURE_SPEC.md](../sim/dst-rust-sim/docs/research/ARCHITECTURE_SPEC.md) & [LIVE_DST_MEASUREMENTS.md](../sim/dst-rust-sim/docs/research/LIVE_DST_MEASUREMENTS.md) — Crate interfaces and Build `768999` server measurements.
