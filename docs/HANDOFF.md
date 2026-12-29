# Fresh-context handoff: DST MCP

## Current Focus: Training Pivot & Full-Game DST Rust Sim Integration (December 29, 2026)

Live expedition trials are **closed down** and the repository is at a clean, fully tested baseline (`main` with pure MapUNet v3 + Adapter `0.29.0` live `r8` combat intact). Immediate work is now focused on **RL training** and integrating the upcoming **comprehensive full-game DST Rust simulator** using the simplified native verb/observation contract.

### Immediate Training & Integration Goals

1. **New Full-Game DST Rust Simulator & `dst_native_v1` Integration (Available Soon):**
   - Finalize the native action/observation spec (`docs/RL_NATIVE_V1_SPEC.md`, operator WIP — retiring legacy `combat_v2` 44-verb and `ag_v2` 18-verb schemas in favor of 8/9 engine-native pointer verbs, `playeractionpicker` masks, `klei_hash` IDs, and static numeric prefab properties).
   - Incorporate the 6 accepted DST Build `768999` live-parity fixes into the spec before freezing v1.0:
     1. Verified client `AnimState` extraction (DST client Lua lacks `GetCurrentAnimationName()` — use `IsCurrentAnimation` / verified parser so `ent_anim_hashes` never breaks or emits `0`).
     2. Engine-native 2-tier entity priority sort (Tier 0: `has_combat`/`hostile`/`monster`/`epic`/`light_radius > 0`/`is_hazard_or_web`/`is_inventoryitem`; Tier 1: pickable/workable/structures) so Ruins clutter never evicts bosses, lights, or webs from `ent_obs[32]`.
     3. Directional `light8` + `web8` rays (widened `clr8` to `16–20u` for chasms) and/or `effect_radius` in `ent_obs` so cave dark spots and `5.0u` `dropperweb` boundaries are directly observable.
     4. Compact task/mode conditioning + explicit `is_aggroed`/`targeting_me` flag so one model cleanly separates **clear**, **`defend_only` (Standoff)**, and **`evade_and_escape`**.
     5. Native `has_nightvision` (`HasTag("nightvision")`) in `self_obs`/`inv_obs`, accurate torch-toss handling (`DropItemFromInvTile` extinguishes torches in DST), and honest world `fuel_pct` (zero when unreplicated; rely on `light_radius`).
     6. Causally clean `move_active` gating for instant `EQUIP`/`UNEQUIP` vs buffered `EAT`/`HEAL`/`PLAY` (split `InvEquip` vs `InvUse` or gate `move_active` on `inv_is_instant_use[arg1]`).
   - Integrate the incoming full-game DST Rust sim (`libdst_rl`) and scale training out to thousands of parallel sims.

2. **Mob Combat RL Objectives (Surface + Caves; Defer AG Specialist RL for Now):**
   *Operator rule: fix tactical combat decisions in RL training rather than stacking Lua heuristic software gates; remove temporary Lua overrides (`eval_shadow_retarget`, `steer_around_dropperweb`) once learned natively and live-verified.*
   - **Nightmare / shadow combat (`crawlinghorror`, `terrorbeak`, `crawlingnightmare`, `nightmarebeak`, `ruinsnightmare`):** Land **at least 1 hit before/during nightmare windup (`atk_pre`) → F9 animation-cancel step-back dodge → post-whiff hit to trigger teleport** (`>= 2.0` hits/teleport; 3 hits/teleport possible with perfect cancel), take the immediate free hit on nearby `appear`, and eliminate multi-frame `atk_pre` face-running (`12/44` hits in Attempt-26b).
   - **Hostile mobs across cave chasms:** Evade cleanly without void-swinging or wasting Pan Flute (verified Attempt-26b `f=13904`; live `rays16` already detects impassable chasms via `IsPassableAtPoint`).
   - **Pan Flute charge economy & cast physics:** Finite-charge opportunity cost + last-charge reserve (never spend on lone safe mobs, unreachable chasm mobs, or immune-only + neutral states like Attempt-26b `f=16842`); model startup RTT & close-range hitstun interruption (`> 5.2u` spacing before casting; Run 3 confirmed 3 cancelled casts at `1.3–4.7u`).
   - **Equipment & slot management (`molehat`, `minerhat`, `yellowamulet`, head + chest slots):** Mid-fight `molehat <-> footballhat` swaps (`720s`, 100% Charlie immunity, `0` physical light — keep ground light observations honest), `minerhat` (`468s`, `2.5u` light), and chest-slot `yellowamulet` (`480s`, `1.20x` speed, `2.0u` light) vs `armorwood`/`armormarble`/`backpack` swaps; carried/worn-only mid-combat refueling via `InvApplyInv` (retire ground-lantern floor-refuel hacks & ground fuel obs leaks).
   - **Cave arena hazards & dark spots:** Native `dropperweb` (`r = 5.0u` per `dropperweb.lua:92`, not `2.5u` — never step on or drop lanterns on webs), `tentacle`/`bigshadowtentacle` (`r = 4.0u`), and localized cave dark spots / lit pockets (fight around darkness without drifting into Charlie).
   - **Live cave & surface survival habits:** Slurper head-latch strip + spare/knocked-off helmet recovery, dark-escape light discipline (`< 15%` torch stubs, never self-cancel `CRAFT_TORCH`), mid-fight quick-heal spacing (`> 5.2u`), `s3_depthworm_wave_2` focus-fire & spare weapon durability, stale `< 50%` Ham Bat replacement, Surface `beefalo_pair[axe]` real `6.0 u/s` herd split, and `s2_tallbird_night` carried-lantern recovery.

3. **Big-Model Scaling, CUDA Serving & Pure-Lua Distillation Plan:**
   - **Compute preference:** Train on **Google Colab GPU** (`2,468.89` CU idle) and/or **local Windows CUDA (`RTX 3070 8GB`)**. Do **NOT** use Mac M5 Max (`user@flick`) for Combat RL training.
   - **Scaling levers for 1,000s of sims:** Wider gated trunk (`d=256`, `4–6` layers, SwiGLU + QK-Norm/GTrXL), **asymmetric privileged Critic** (zero inference cheat), **Two-Hot Symlog `HL-Gauss` distributional value head**, **pairwise 2D relative spatial attention bias**, long-horizon `GRU/LSTM/Mamba` memory, auxiliary physics prediction heads (hidden HP %, incoming hit, windup onset), Goal/Objective token, and **Prioritized Level Replay (`PLR`)**.
   - **Deployment & distillation:** Run the full CUDA teacher locally via **30 Hz sparse loopback HTTP (`127.0.0.1`, `~1.5–2.5 ms` wire+GPU, matching 15 Hz sync Lua reaction latency at `~0.5 ms` main-thread load)**, and distill into a **15 Hz pure Lua 5.1.4 `int8 RK` student (`0 KB/step` GC)** via online 15 Hz student-rollout DAgger (stepping teacher GRU on both sub-ticks) + short 15 Hz QAT PPO polish for standalone Steam Workshop (`Constant Mind`).

---

## Verified Baseline State (`main`, Ahead of `origin/main` — Not Pushed)

### 1. Pure MapUNet v3 Cutover (`9a7db86`, See [docs/MAP_UNET.md](MAP_UNET.md))
- **Local v3 checkpoints (`format_version = 3`, `taxonomy_hash = f45853067b132027`, `pad_size = 512`, gitignored in `.local/map_model/v3/`):**
  - `surface_unet_v3.pt` (`39,087,121` B, SHA-256 `65246a7be87653c4c664299b96c3add85577f86acdfee874aeb52f683f9d433d`, ep 29, `val_loss = 0.5133`, `22` biomes + `34` POIs = `56` targets).
  - `caves_unet_v3.pt` (`39,067,715` B, SHA-256 `bb74be580d6b1d4770d70dd59f039dcc15ec9d06032b05513bc0000af8df5c2d`, ep 30, `val_loss = 0.5701`, `21` biomes + `21` POIs = `42` targets).
- **Cutover scope (zero v2/v3 hybrid fallbacks):** `map_model/serve.py`, `map_model/v3/{taxonomy,train}.py`, `src/{oracle,map-predictor,tools}.mjs`, and `mod/scripts/dst_mcp/ui_map_oracle.lua` (`0` new `modmain.lua` locals) now serve pure MapUNet v3 exclusively, retire the `livingtree -> biome_forest` proxy, strictly zero `DERIVED_ONLY_POIS` (`poi_labyrinth_gateway`) on input, and preserve `3e70266`'s `if (!oracleOverlay)` `map_guidance` guard.
- **Verification:** Python map suite `27/27` PASS (`test_map_model.py`, `test_mobile_unet.py`, `verify_v3.py`); Node `npm test` `758/760` PASS (2 expected Windows symlink skips, installed DST Build `768999` Lua tests ran); standalone Workshop bundle PASS (`22` files, `1,846.6 KB` zipped, `0` forbidden tokens/jargon); Steam mod reinstalled (`node scripts/install-mod.mjs`); RTX 3070 CUDA loopback smoke test (`127.0.0.1:8769`, stopped cleanly) verified `loaded_shards = ["caves", "surface"]`, `format_version = 3`, Surface 16-target `/predict` `328 ms`, Caves 12-target `/predict` `203 ms`, warm single-target `poi_livingtree` / `poi_labyrinth_gateway` `125 ms`.
- **Note:** `scripts/map-download.mjs` still points to HF v2 filenames until v3 checkpoints are published to Hugging Face. Restart `src/server.mjs` before the next live MCP session so it launches the pure-v3 `:8768` service.

### 2. Intact Live Survival & Combat Baseline (Adapter `0.29.0`)
- **Combat weights on `main` (untouched by paused legacy `rev 16`):** Pure-Lua 5.1.4 `15 Hz` `combat_v2 rev 15 r8` (`2bc07c4`, `OBS_SCHEMA_HASH = 0xa80246017155474f`, `ENGINE_FINGERPRINT = 0xefc7d59bdea84cfa`, `100/100` DST Build `768999` Lua 5.1.4 VM argmax parity, `0.000000 KB/step` GC):
  - `combat_surface_r8`: Locked `test.bin` (`n=1,060`) `CORE53 = 83.78%`, `herds = 50.0%` (`78/104` real `6.0 u/s` Beefalo pairs), `Standoff = 32/32`; `9/11` live Steam Surface wins (`3× 0`-hit wins + live `loot_hold` lantern recovery).
  - `combat_caves_r8`: Locked `test.bin` (`n=864`) `ALL42 = 85.07%`, `93%` dropped-lantern recovery (`637/682`), `Standoff = 32/32`.
- **Recent expedition fixes on `main`:**
  - `da15b96` / `78d3061`: Passive vs hostile shadow differentiation (`HostileToPlayerTest`), `defend_only` teleport grace, and temporary `eval_shadow_retarget()` (live-verified `11` shadow kills / `0` post-teleport stalls on Attempt-26b).
  - `3e70266`: `map_guidance` HUD clobber guard + `carrot: 40` / widened safe on-screen carrot pickup (`<= 16u`, removed `livinglog: 3` block). Note for next fresh run: verify Wilson's `beard_sack_2 -> beard_sack_3` growth doesn't leave `smallmeat` exposed in main inventory near Bunnymen.

### 3. Live Trials & Private Datasets Status
- **Live trials closed cleanly:** `0` DST dedicated servers (Attempt-26b saved cleanly at snapshot `17`, 0 deaths), `0` Steam DST clients (`dontstarve_steam_x64.exe` closed), `0` stale v2 `map_model.serve` processes — RTX 3070 GPU VRAM released for training.
- **Private datasets preserved in ignored `.local/` (NEVER commit or upload):**
  - Human expedition demonstrations (December 28, 2026; `167,326` frames across 3 full manual AG kills: Run 1 Day `7.96` w/ 1 rollback, Run 2 clean Day `6.34` Moggles `0` rollbacks, Run 3 Day `9.53` Moggles + Magiluminescence w/ 2 rollbacks) in `.local/human-demos/`.
  - Attempt-26b live 15 Hz telemetry (`.local/human-demos/pilot-05-attempt26b-2026-12-29.jsonl`) + arena banks (`.local/combat_arenas/{train,val,test}.bin`, `test.bin` LOCKED ONE-SHOT locally — never upload to Colab).

---

## Compact Milestone Ledger (Full History in Git Log)

| Date | Milestone | Verified Evidence |
| --- | --- | --- |
| 2026-11-14 | Core MCP bridge, native join, Wilson select, harvest, move/stop (Mac & Windows) | `validation.json`, `validation.windows.json` (Lag Comp OFF) |
| 2026-11-15–23 | Continuous survival, day-8 backpack/armor/spider kill, paired cave travel, wormholes, beard storage | `validation.early-survival.windows.json`, `validation.continuous-play.mac.json` |
| 2026-12-20–27 | Clean-room Rust simulators (`dst-ag-sim`, `dst-combat-sim`), `GRU-256` AG RL (`rev 14` Phase 2 live), legacy `combat.lua` retired, `Constant Mind` standalone Workshop bundle | `91c6b52`, `167396b`, `28c56ee` |
| 2026-12-28 | Adapter `0.27.0` (`r8` dual-shard pure-Lua `15 Hz`), expedition recorder `0.28.0–0.28.1`, 3 human AG runs (`167k` frames) | `2bc07c4`, `886625f`, `9/11` live Surface wins |
| 2026-12-29 | Pure MapUNet v3 cutover (`56` Surface / `42` Caves targets), carrot/map-guidance/shadow fixes, live trials closed for `dst_native_v1` + new Rust sim pivot | `9a7db86`, `3e70266`, `758/760` Node + `27/27` Python PASS |

---

## Operator Preferences & Permanent Constraints

- **Lag Compensation OFF** always for manual and autonomous play; never enable it automatically.
- **No tactical combat software gates:** Fix combat behavior (Pan Flute economy, chasm evasion, shadow animation-cancel kiting, `dropperweb`/dark-spot discipline) in RL training, not Lua overrides.
- **Compute policy:** Prefer Google Colab GPU or local Windows RTX 3070 CUDA for RL training; leave `user@flick` Mac M5 Max free.
- **Public repository hygiene:** Never commit or push `.local/`, server tokens, raw logs, personal saves, private human demos/OBS recordings, hardcoded host paths, or Klei game source. Push to `origin/main` only when explicitly requested.
- **Controlled trials vs ordinary progression:** Keep trial setup and evaluator data strictly separate from client policies; never expose hidden server state to live actors; preserve failed saves and never fabricate uninterrupted success claims.

---

## Architecture & Key DST/Lua Invariants to Retain

```text
Agent / MCP client
  -> Streamable HTTP /mcp (Node, loopback:8766)
  -> one queued typed command (+ optional loopback MapUNet v3 on :8768)
  <- Lua mod POST /exchange (same Node process, separate protocol)
  -> native client controller/lobby/actionpicker API
  -> normal DST networking (Lag Compensation OFF)
  -> unmodified authoritative dedicated server
```

1. **Client-only Lua sandbox:** `api_version=10`, `client_only_mod=true`, `all_clients_require_mod=false`. Standard globals require explicit `GLOBAL` aliases (`strict.lua` active); Lua 5.1 enforces a hard **200 top-level local** cap per chunk (`mod/modmain.lua` stays modularized under `mod/scripts/dst_mcp/`).
2. **JSON compliance:** Klei's `json.encode` has game-specific escapes; always use `json.encode_compliant` for Node-facing payloads.
3. **Client API limits:** Remote entities do not replicate server-only `components.*` or dropped-item `classified.percentused`, and client `AnimState` does not expose `GetCurrentAnimationName()` (use `IsCurrentAnimation` or verified parsers).
4. **Polling vs tick cadence:** `/exchange` (~250 ms) delivers high-level MCP commands, not movement ticks; `TheSim:QueryServer` callbacks always execute asynchronously on the next engine frame/tick (`~16.7–33.3 ms`).
5. **Lifecycle & save hygiene:** Join completes only after frontend -> lobby/gameplay transition; fresh character selection never replaces an existing survivor; always `c_save()` before reset and wait for `player.busy == false` after harvest animations.
6. **Workshop transparency:** Standalone `Constant Mind` builds via `node scripts/build-workshop.mjs` must pass the zero-HTTP audit (`0 QueryServer`, `0 127.0.0.1`, `0` MCP ports).

## PC Acceptance Sequence (For Next Live Resume)

1. Verify `npm test` (with DST installed so Lua tests run) and `node scripts/install-mod.mjs`.
2. Start `npm start` (auto-launches pure MapUNet v3 `:8768`) and `npm run start:game-server`, then open DST with **Lag Compensation OFF**.
3. Verify fresh `dst_observe`, `dst_predict_map` (pure v3 `format_version = 3`), native `dst_join`, `dst_select_character`, normal harvest/craft/movement receipts, and clean `c_shutdown(true)` save before leaving the survivor unattended. *(Controlled same-route manual vs MCP movement comparison with Lag Compensation OFF remains open.)*

## Owning Sources

- Installed game: `data/databundles/scripts.zip` under the resolved DST install directory (inspect in memory or ignored local scratch; never commit).
- [Klei localhost HTTP allowance](https://kleiforums.com/game-updates/dst/653007-r2465/) (`TheSim:QueryServer` permits localhost without sandbox-escape flags).
- [Klei Dedicated Server CLI Options](https://support.klei.com/hc/en-us/articles/360029556192-Dedicated-Server-Command-Line-Options-Guide) and [Network/Prediction Guide](https://support.klei.com/hc/en-us/articles/360029555272-Network-and-Performance-Troubleshooting-Guide).
- [Official MCP SDK server documentation](https://ts.sdk.modelcontextprotocol.io/server).
