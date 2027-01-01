# Unified Handoff & Next-Stage Plan: DST MCP + `dst-rust-sim` (`dst_native_v1`)

> **Single authoritative handoff document** (collapsed from root `docs/HANDOFF.md` and `sim/dst-rust-sim/docs/HANDOFF.md` after merging the 10-crate full-game Rust DST simulator into `sim/dst-rust-sim/` at `9cb09cc`..`ac192d6`).
> **Last updated:** January 1, 2027 (New Year campaign through `23e8167`, DST Build `768999` / live client `770015`).

---

## 1. Current Focus & Landed Stage 1–7 Status

**Active Objective:** Train realistic **`dst_native_v1.2`** (`schema_version = 3`, `obs[2347]`, Wilson `wilson_torch_7` Torch Toss, portable-light recovery gate, hot-spawned mobs, `spore_moon` hazard cues) Overworld (`29` scenarios: `14` Stage A + `15` Stage B, incl. T1–T3 spider dens, seasonal randomization, and night-sleeping non-charged voltgoats) and Caves (`22` scenarios) combat/survival policies (`55` total incl. `4` base; randomized `T0_BARE`–`T4_RUINS` kits with ~22% `cane` in `T2+`, `TargetMobs` + `is_designated_target`, and zero-cheat Actor-Side Risk Advisor) on the **WSL2 CUDA target (Ubuntu + NVIDIA RTX 3070 8 GiB, Intel i9-9900K 8C/16T, 15 GiB WSL2 RAM)** via a `pueue` single-GPU queue as the primary free driver, Colab A100/L4 for burst compute when available, and Mac M5 Max for dev/test. The operator has also authorized concurrent native Ancient Guardian training. Use the explicit `ancient_guardian` scenario in both pools, outside the Caves stage preset.

Live expedition trials remain **closed cleanly** (`0` DST servers, `0` Steam clients, `0` stale map-model servers). Pure MapUNet v3 + Adapter `0.29.0` live `r8` combat remain intact on `main`.

### January 1, 2027 — New Year Campaign Completion Handoff (`0238157`..`23e8167`)

The New Year `/goal` campaign is complete and cleanly torn down (`0` DST servers/clients/bridge/`serve.py`/Chrome processes, WSL `pueue` idle, `.local/guardian-fight-checkpoint` preserved untouched). All three `dst_native_v1.2` stock champions are locked and independently Mac-verified, the 2.5D/2D viewer v3 is live on WSL2 `:8780`, and real live Steam DST trials on Windows `BORG-PC` verified end-to-end zero-cheat execution with Lag Compensation OFF.

#### 1. Committed Mainline Milestones (unpushed on `main`)
- **`0238157`** — Core Sim & Trainer: `charge_barrier` entity-slot prioritization lifting late-fight AG pillar visibility (`0.57% → 99.05%`) and falling rocks (`0.49% → 99.04%`) with `29/29` bit-exact Overworld parity; authoritative Charlie ABI/gate; `--critic-warmup-updates`.
- **`d83441f`** — Train Monitor collapsible sidebar UI (`sim/train_monitor/`).
- **`0cea3ec`** — Compact zstd Telemetry v2 `.rl.jsonl.zst` sidecars, cross-compatible `dst-viewer convert` & `compact` CLI, and initial 2.5D WebGL2 Cinematic Replay Viewer + headless MP4 exporter (`scripts/export-cinematic.mjs`).
- **`816b2c8`** — `dst_native_v1.2` Live-Trial Champion Suite (`scripts/native-rl-trial.mjs`), bit-exact C-ABI client snapshot encoder (`dst_encode_client_snapshot_json`), loopback policy server (`sim/native_train/serve.py`), and zero-cheat Lua live host (`mod/scripts/dst_mcp/native_rl_host.lua`).
- **`3378deb`, `7c8c9d9`, `23e8167`** — 2.5D/2D Replay Viewer v2 & v3 polish: true DST pitch-black darkness by default (`L` / `Light: DST Dark` toggle in both 2.5D & 2D + `--lighting dst|bright` exporter), ground-pinned Klei `origin_y` pivots + `150 px/u` DST relative scales, 67-item packed `gear_atlas.png` + Wilson affine bone sockets (`swap_object`/`swap_hat`/`swap_body` + dual-layer backpack), `Q`/`E` `±45°` smooth camera orbit + `? Keys` cheatsheet, obsidian Cave chasm + uneven fBm turf contours, multi-page `448×448` high-res boss sheets (`minotaur` 6 pages = `2.5×` linear sharpness; `deerclops`/`dragonfly`/`bearger` `384×384`), `ruins_cavein_obstacle` shatter anims + `cave_fern` variants, exact `- ts * 0.5` DST tile-center alignment across 2.5D & 2D, and calm scrolling multi-line `#policyGraph` above the 3 Risk Advisor cards (`P(win)`, `P(death 5s)`, `E[dmg 5s]`).
- **`a503047` & `4ef792a`** — Real live Steam DST integration fixes caught during `BORG-PC` trials: zero-cheat public DST item stats (`weapon_dmg` incl. Ham Bat perish scaling, `armor_absorb`, `speed_mult`, `eat_hp`/`eat_hunger`/`eat_sanity` with DST staleness rules) + backpack `GetOverflowContainer()`, single persistent inference worker with automatic CUDA startup warmup (`warmup_ms` ~`2.4s`), `--telemetry-compression auto` zstd→gzip fallback, `dst_observe({ raw: true })` + post-disarm receipt poll, and Lag-Comp-OFF `noforce = action.canforce` on `LeftClick`/`RightClick` RPCs (eliminating attack-in-place).

#### 2. Locked `dst_native_v1.2` Stock Champions (Independently Mac-Verified, WSL `pueue` Idle)
- **Overworld (`ow_distill_ny1_best.pt`, `sha256: c56938093df9...`):**
  - Independent Mac 116-ep eval: **`91 / 116` (`78.45%`) safe wins** (`+4` vs `87/116` baseline), `0` Charlie, `15` clean, `mean_dmg = 39.41`, `ow_s1_tentacle_solo 0/4 → 4/4` (incl. `0.0 dmg` clean win on seed `1000035`). `--mock-e2e` PASS.
  - Honest remaining gaps: `ow_s2_clockwork_pair` (`0/4`), `ow_s2_spider_pack_den` (`0/4`), `ow_s2_clockwork_trio_hambat` (`1/4`), `ow_s2_beefalo_herd_split` (`1/4`), `ow_s2_killerbee_frog_group` (`1/4`), `ow_s2_spider_den_t3` (`1/4`), `ow_s2_stand_ground` (`2/4`).
- **Caves (`cv_distill_ny5_best.pt`, `sha256: dfc9928950f2...`):**
  - WSL CUDA 88-ep: **`82 / 88` (`93.18%`) safe wins**, `0` Charlie, `dmg = 24.62`.
  - Independent Mac CPU 88-ep: **`81 / 88` (`92.05%`) safe wins**, `0` Charlie (`-1` Charlie vs `margin-320.pt`'s `charlie=1`), **`cv_s2_stand_ground_caves 0/4 → 2/4`**, **`cv_s2_depthworm_wave 3/4 → 4/4`**. `--mock-e2e` PASS.
- **Ancient Guardian V2 (`ag_v2_champion.pt` / `ag_rest_r2_best.pt`, `sha256: e52db4659c27...`):**
  - Dev `fresh2/val.json` (12 quake+spawner rooms): WSL **`3 / 12` (`25%`) safe wins, `0` Charlie**; Mac **`1 / 12` safe win (seed `1000007`), `66.76%` mean / `68.13%` median depletion, `0` Charlie**.
  - **Single-Shot Held-Out `sealed/val.json` (`250` unseen quake+spawner rooms, bank `sha256: 313713a1...`):** **`10 / 250` (`4.00%`) unassisted zero-Charlie victories**, **`62.66%` mean / `65.13%` median boss HP depletion (`21.2×` up from `2.96%` / `0` wins)**, `max = 99.98%`, `248/250` (`99.2%`) Charlie-free across `834,575` steps.

#### 3. Compact Cross-Compatible Replay Format & 2.5D/2D Viewer Verification
- Lossless `.dstreplay` + `.rl.jsonl.zst` compaction: **`38.3×`–`77.3×`** on simulator pairs; **`298.5×`–`315.3×` raw-to-`.dstreplay` / `57.4×`–`60.5×` combined** on live Steam DST `20 MB` traces.
- Live WSL2 `:8780` dashboard updated and running v3 (`23e8167`) with the 43-actor / 67-gear atlas.
- Final showcase MP4 suite rendered locally into `.local/newyear/showcase_videos/` (Overworld, Caves, Ancient Guardian V2, and Live Steam DST).

#### 4. Real Live Steam DST Evidence on Windows `BORG-PC` (Client `770015`, `dst_mcp` v0.30.0, Lag Comp OFF)
- **Honest failure archive:** `newyear-live-trial-01` failed on `dst_observe` missing `{ raw: true }`; `attempt1_http_timeout` (`newyear-live-trial-02`) hit cold CUDA `2.41s > 1.5s` HTTP timeout (`0` steps executed, Wilson died as ghost).
- **`ag_live_02` (warmed `serve.py`):** Survived full 120s (`150 → 24 HP`, `389` steps, `404` RPCs, `446u` kited, `89` AG `stun_loop` frames, `298.5×` compaction).
- **`ag_live_03` (`a503047` with zero-cheat item stats + built-in `2409ms` persistent-worker CUDA warmup):** First-try `req_seq=1` success (`serve.py` p50 `23.5ms`), survived full 120s alive at **`58 HP`** (`+34 HP`, `-30%` damage `126 → 88`, `-25%` hits `8 → 6`, `+157%` attack RPCs `23 → 59`, `+20%` stun frames `89 → 107`, `315.3×` compaction).
- **Pending live re-trial (`4ef792a`):** Lag-Comp-OFF `LeftClick`/`RightClick` `noforce = action.canforce` fix landed and unit-tested; live re-trial queued for next session.

#### 5. Next-Gen Training Realism Roadmap (Operator-Validated from Live Steam DST Trials)
- **Tier 0–5 Survival Inventory Clutter & Random Slot-Order Domain Randomization:** Curate over-full Tier 0–5 survival pools (tools, partial lights, stale/fresh foods, backup armor, raw mats, Ruins loot, backpack splits) sampled & randomly shuffled across main + overflow slots during AG/Caves/OW training so the policy attends to `weapon_dmg`/`armor_absorb`/`eat_hp` instead of collapsing onto a memorized slot index (`slot 16` shovel OOD observed in `ag_live_03`).
- **Low-Sanity Shadow Creature Co-Spawns in AG Training:** Train Ancient Guardian fights with realistic low-sanity (`~35` sanity) Terrorbeak/Crawling Horror co-spawns matching real Ruins arrival state.
- **Larger Multi-Room Escape Geometry & Anti-Corner-Pinning Shaping:** Address corner-locking into chasm/void walls seen in worst fail replays.

#### 6. Verification Summary
- `cargo test -p dst-viewer`: **`66/66`** + Clippy clean; `npm test`: **`762/762`** (`6` skipped when `DST_GAME_DIR` unset); Python `LiveServeAndEncoderTests`: **`5/5`** (`15/15` suite).
- All Codex pre-delivery reviews **PASS** (`0` open P0–P2).
- Clean teardown verified: `0` DST servers/clients/bridge/`serve.py`/Chrome processes; `.local/guardian-fight-checkpoint` preserved untouched; WSL `pueue` idle.

### December 31 evening restart handoff

Training is paused at the operator's request. No new jobs are queued for this campaign. The local session log and restart details are in `.local/newyear/NOTES.md`. Keep all banks, replay pairs, models and extracted assets private. These results are controlled simulator trials. Live Steam acceptance remains open.

- **Guardian rooms.** Run `python -m map_model.guardian_arenas --dataset V3_DIR --out-dir .local/guardian` against retained cave saves, or replace `--dataset V3_DIR` with `--train 128 --val 32 --workers 3` for fresh worldgen. Each command needs a new output directory. Rooms retain native tiles, area tags, spawner-relative positions, pillars and walls. Entry and equipment remain controlled. The V3 import yielded 4,500 training and 250 validation rooms. The private evaluation bank excludes one training terrain duplicate, leaving 4,499 and 250. The 250 locked test saves remained unopened. A separate 160-room generation finished successfully.
- **Runtime.** Rebuild `dst-rl`, `dst-rl-worker` and `dst-sim-cli` together. Run `ancient_guardian` by itself with the `dst_guardian_rooms_v2` JSON bank. Use `arena_bank_path` pointing to `train.json` in training and `val.json` in evaluation. Pass the appropriate file to the recorder with `--arena-bank` and configure the monitor with `--guardian-val-bank`. The native spawner and quaker produce falling obstacles and debris. Recorder reset now matches the training pool's initial inventory state.
- **Invalidated results.** Earlier clean demonstrations omitted the home spawner and quake behavior. Both died when replayed under corrected physics in the same rooms. Never compare the old demos or their checkpoints as equivalent wins. The best verified new scripted example won after 3,438 decisions with 42 landed obstacles, 22 distinct stun windows, 30 cumulative HP lost, zero opening damage and no Charlie strike. A heal restored 40 HP. Count consecutive stun states once, since multiple collision callbacks can occur within one window. The production recorder matched every input and action. The earlier learned PPO actor lost all 12 corrected validation fights, averaging 7.17% preterminal boss depletion. No corrected learned win has been established.
- **Next Guardian experiment.** Check entity-slot crowding after repeated quakes. On one recorded decision, 31 of 32 visible slots held loose loot. Compare a client-observable prioritization change against the frozen actor under identical seeds before changing the observation contract. Collect corrected training demonstrations before fitting a student. Keep evaluator-only HP and Charlie event counters out of actor inputs.
- **Other trials.** The Overworld specialist won 87/116 normal validation encounters, 22 clean, with 20 deaths, nine timeouts and no Charlie hits. Its parent won 83 with 14 clean. The specialist needs its three private components together. Caves defense improved from 25 to 36 safe wins on 48 development cases, with slightly higher mean damage. The final GPU Caves run peaked at 80/88 at update 72 and ended at 75/88 at update 120. Independent Charlie checks remain outstanding for those checkpoints. No promotion. The synthetic-only Colab trial stopped early with best and latest checkpoints recovered.
- **Replay viewer.** Rebuild `dst-viewer` and rerun `dst-viewer extract-assets --dst-dir GAME_DATA --out ASSETS` locally, then restart the viewer using that asset directory. The icon audit covered all 125 simulator roster keys and 14 Guardian scenery keys. Names and Status start off and can be enabled independently. The Wilson status row reserves space under Charlie. Verified all four label choices in main, split and ghost modes and measured zero layout shift across 4,140 browser checks.
- **Checks.** The locked Rust workspace passed 391 tests with the installed data and private reference fixtures. The Python selection passed 105 tests. After `npm ci`, `npm test` passed 754 tests and skipped six because one file expected a different Steam location. Setting `DST_GAME_DIR` to the macOS app's Contents directory for `node --test test/lua-ag-hardening.test.mjs` passed all seven tests in that file, including the six skipped cases.

### December 31 afternoon combat checks

- **Charlie.** Brief darkness is acceptable. Count native `attackedbygrue` events separately from dark ticks, warnings and resisted attacks. Report raw wins, zero-damage wins and wins without a Charlie strike. Exclude any struck fight from safety acceptance. The campaign measured events with a private evaluator. No additional information goes to the policy.
- **Carried items.** Physics readback could leave a worn hat and its fuel at the pickup position as Wilson walked away. The simulator now moves inactive child bodies with the parent while preserving local offsets. Run `cargo test -p dst-lua inactive_carried_body` from the simulator workspace. A local real-Lua check of the same refuel request after different movements improved from 7/16 to 16/16. Require both a charge increase and a smaller fuel stack.
- **Comparability.** Rebuild the native library and worker together and repeat matched starting checkpoints before comparing results across this change. The original Overworld and Caves runs used the earlier physics. The Guardian specialist's one normal simulator win on eight validation fights did not generalize to the next 32. Live acceptance remains open.

### December 31 overnight combat campaign

- **Recovery.** At update 255 of Caves Full, 48 training lanes and 88 evaluation lanes exhausted the 15 GiB WSL allocation and 4 GiB swap. The trainer stopped logging for over 19 minutes. We retained the previous best and latest checkpoints and logs, terminated that attempt, then let Overworld Stage A resume. It finished at 4,000,032 steps with 49/56 wins, 3 deaths, mean damage 26.05 and 3.54 HP drops on the original 1,350-step evaluation. The release worker was rebuilt during the final Stage A updates. The pinned Overworld parent predates the rebuild at 3,538,944 steps.
- **New runs.** Use `--init-actor PATH` in a fresh directory to transfer only the policy. The critic, optimizers, curriculum and counters start fresh. Use `--resume` only within a compatible experiment. Overworld and Caves use 48 training lanes, 12 workers, 256 steps, 3 PPO epochs, 2 gradient accumulation steps, learning rate 0.000135, γ 0.9993 and λ 0.983. Run the four validation seeds per scenario at their native horizons every 32 updates. Bound concurrent evaluation with `--eval-max-lanes 29` for Overworld or `22` for Caves and 8 validation workers. This keeps seed order and the full census. Device, worker count and warm resets can affect trajectories.
- **Arena coverage.** Use the bank's 15 actual habitat IDs. Each habitat-specific scenario requires a matching pool. Placement uses the four-connected component containing Wilson before placing ordinary objectives, gear or mobs. This checks terrain connectivity only. Static colliders may still block narrow passages. The private campaign has 11,816 unique training records, 1,859 validation records and a separate 480-record post-selection diagnostic set. No repeated full geometry across the three banks or against the untouched test bank. The first full Overworld parent evaluation on the expanded bank gave 74/116 wins, 10 clean wins, mean damage 50.30 and first-five-second damage 9.36 on CPU. The final Caves placement and habitat adjustments are queued separately after Overworld. Compare policies on matching builds and banks.
- **Damage and progress.** Charge HP loss even if healed, penalize early damage and the first eight contacts, and pay for new progress toward an escape waypoint at most once per unit of distance. The Guardian's bounded damage fraction carries ten times the normal single-mob weight. Wins and survival still come from simulator receipts. Measure clean wins over *all* episodes, and count damage including terminal hits before automatic reset. Checkpoint selection favors wins, fewer deaths and clean wins over raw return after the first win. Milestone replays now carry the validation step cap and explicit RTT configuration. Recordings are CPU re-simulations, so confirm outcomes against the corresponding scorecard.
- **Guardian.** Use `--shard caves` with `{"scenario_mix":["ancient_guardian"]}` in both pool option objects and no stage or evaluation cap. The Mac campaign uses a flat four-pillar arena, normal damage, 48 lanes, 192 rollout steps, learning rate 0.000095, γ 0.9995 and λ 0.985. The Caves Stage A parent dealt 16.4% of the boss HP on average in four CPU replays, against 12.3% for the Caves Full parent. Both died in all four fights. Full attacked exclusively with a lantern on two seeds. A separate invincible diagnostic established phase two and victory detection only. Normal-damage pillar stuns were independently observed. Neither diagnostic proves a policy win.
- **Evidence boundaries.** These are simulator results. Live gameplay, final promotion and locked-test grading remain separate. The singleton Lua iterator regression reproduced an invalid key when callbacks changed their own table. The earlier WSL failure did not capture a traceback, so its cause is still unconfirmed. Seasonal draws change scenario behavior but do not yet reproduce winter and summer temperature exposure.

### Landed Execution Milestones (`ac192d6..8e646ec`)

1. **Stage 1 — Training-Sim Readiness Profile, Combat Roster Parity Gate & Round 7 Cleanup (`bc1550e`..`2986471`) — LANDED:**
   - Resolved all Round 7 waived items (`F-065`..`F-069`: RMB+LMB `GetInventoryActions` for equipped lantern `TURNON`/`TURNOFF`, crafted torch `17.0` dmg/`2.0` range, Stage 2a/2b timing clarity, `IsRiding`/`IsHeavyLifting` getter error propagation).
   - Fixed all P0 + key P1 host hooks (`PREFAB_FILE_ALIASES` + `berries="veggies"`, `precipitationrate=0`, `uniqueprefabids`, 4 brain behaviours, `AnimState` hat methods, stock skin registry, `GroundCreep` clamp, `LightWatcher` initial `in_light`, `DSTCA001` `road_grid`/`web_grid`/anchors, `.npz` v2/v3 taxonomy validation, `TheWorld.components.playerspawner` + `drownable` cave-chasm teleport in `13cde91`).
   - Expanded full-Lua hydration from 26 -> **113 prefabs + 12 child FX**; `crates/dst-rl/tests/roster_parity.rs` passed **17/17** on both offline synthetic and real Steam animation catalogs.
   - Added `dst-sim-cli profile-step` and 1-call cached Lua extraction + cached RPC closures (**8.1×–13.0×** offline / **4.8×–14.7×** real Steam anim single-core speedup; **3,153/3,153** bit-exact obs parity).
2. **Stage 2 — Zero-Copy Multi-Process Real-Lua `DstNativePool` + Arena Seeding + Privileged Critic (`8648e66`, `db5eec9`, `b9bca1f`) — LANDED:**
   - Implemented Unix `MAP_SHARED` `mmap` + anonymous-pipe multi-process `MpSimPool` + `dst-rl-worker` (`libc 0.2.192` only, `--offline`), shared RO `mmap` `ScriptsArchive`, `EntityStore::purge_retired()`, and command-pipe EOF worker lifecycle (thread-safe across creator thread exit).
   - Implemented all **25 real-Lua scenarios** (`4` base + `6` `ow_*` + `8` `cv_*` + `4` `lc_*` + `2` `surv_*` + `1` `boss_*`) with `DSTCA001` arena seeding, strict split-mismatch rejection (`rec.split != bank.split`, `test.bin` guard), passable player anchor selection, warm in-VM resets (`1.04–1.83 ms`), and additive zero-cheat `priv_obs[528]` C-ABI (`dst_pool_create_real_lua`, `dst_pool_create_with_config`, `dst_pool_priv_spec`, `dst_pool_priv_ptr`).
   - Measured M5 Max `W=16` (`64` envs) real-Lua throughput: **`13,258.76` steps/s** (`train.bin` + critic, **`9.38×`** in-process) / **`14,282.35` steps/s** (flat).
3. **Stage 3 — `dst-viewer` Operator Acceptance Visibility Upgrade & Policy Recorder (`da22cca`, `76ecb12`, `3230810`, `b9bca1f`, `13cde91`) — LANDED:**
   - Fixed `+Z` = UP & DST `rot_deg` facing, KTEX `CanvasPattern` ground tiles (including terraforming `tile_deltas`), chasm rims, web cross-hatch, `optTopology`, family silhouettes, aggro tethers, telegraphs, `effect_radius` rings, Temp/Wetness (`p.moisture * 100`), 3+15+14 inv durability grid, `rec_obs[24]` craft strip, Charlie/NV HUD, bounded `<stem>.rl.jsonl` sidecar telemetry (9-verb compass, beams, rays, 34u ring, sparklines), hardened `--dir` gallery (`Origin`/CSP/asset-size guards), and Split Diff upgrades.
   - Populated Tier-0 `DSTRPL01` v2 fields (`REPLAY_VERSION == 2` untouched) and added `dst-sim-cli record-policy` + `sim.native_train.record_replay` with no-clobber pre-checked pair publication.
4. **Stage 4 — `dst_native_v1` PyTorch PPO Trainer (`sim/native_train/`) & Initial Wilson Overworld + Caves Models (`85c2c20`, `cf43521`) — LANDED (Initial 524k Real-Lua Models Ready for Operator Review):**
   - Implemented `sim/native_train/` (9 files: zero-copy `python -O`-safe `DstNativePool`/`MultiScenarioPool`, SwiGLU + QK-Norm + pairwise 2D relative spatial bias + circular ray Conv1d Actor, fused reset-span GRU BPTT, FP32 post-GRU heads under BF16 autocast, §7.2 exact chain-rule 9-verb entropy — `float64` normalized log-probs on CPU/CUDA, saturated `float32` log-probs on Metal/MPS due to lack of `float64`, returning probabilities and entropy in `float32` — + Gumbel-Max sampling, structurally zero-cheat Asymmetric Privileged `HL-Gauss` Critic + aux physics heads, bounded PFSP/PLR curriculum, `$0` Adversarial Truth Gate, 4-Table Behavior Runner).
   - Trained real-Lua **Wilson Overworld** (`overworld_reallua_v1/best.pt`, `524k` steps, **`Overall [PASS]`** at 675-step / 45s validation horizon on `val.bin`) and warm-started **Wilson Caves v2** (`caves_reallua_v2/best.pt`, step `393k` of `524k`, `13/16` / `81.25%` held-out `val.bin` wins at 675-step / 45s horizon, `0` deaths, `caves_survival [PASS]`, `Overall [FAIL]` because `cv_*` tiers are `[UNRATED]`), and recorded 13 real-Steam-anim replays into `.local/native_train/operator_replays/`.
5. **Stage 5 — `dst_native_v1.1` Realistic 52-Scenario Curriculum, Risk Advisor & Review Gate (`f5c2552`..`d31b4af`) — LANDED (Ready for WSL2 RTX 3070 Stage A Training):**
   - Locked [TRAINING_CURRICULUM_AND_POLICY_SPEC.md](TRAINING_CURRICULUM_AND_POLICY_SPEC.md) and expanded full-Lua hydration by 9 prefabs (`otter`, `catcoon`, `merm`, `mushgnome`, `molebat`, `fissure`, `fissure_lower`, `nightmarelight`, `ruins_bat` -> **122 prefabs + 12 child FX**, `roster_parity` `17/17` offline & Steam).
   - Upgraded contract to **`dst_native_v1.1`** (`schema_version = 2`, `obs[2346] = self[74] + inv[32,32] + ent[32,33] + rec[24,8]`, `TaskMode::TargetMobs = 4`, `ent_obs[..., 32] = is_designated_target`, additive `dst_pool_outcomes_ptr` + `dst_pool_step_damage_ptr` C-ABI exports, zero-cheat Actor-Side Risk Advisor head `p_win`/`p_death_5s`/`expected_dmg_5s` on `ctx.detach()` with isolated gradient clipping, and `dst-viewer` Risk Advisor HUD + sparkline + target ring).
   - Built all **52 realistic scenarios** in `dst-rl/src/real_lua_env/roster.rs` (`26` Overworld `Stage A`/`B`, `22` Caves `Stage A`/`B`, `4` Base) with randomized `T0_BARE`–`T4_RUINS` kits (~22% walking `cane` in `T2+`, no free ground lanterns), mob stances/modifiers (`werepig`, `charged_goat`, `shadow_monkey`), Pan Flute / bystander / abandoned-gear / `< 50%` refuel economies, `StandGround` anchor+light victory, mid-episode `EvadeEscape` crisis switches, and exact analytic creep-free dropperweb detour layout validation across real `train.bin`/`val.bin` cave arenas.
   - Upgraded `sim/native_train/` with `--stage stage_a|stage_b|full`, all 52 `TIER_TARGETS` & `SCENARIO_DURATIONS`, exact 150-tick (`5.0s`) Risk Advisor horizon scaling, `grad_accum_steps`, CUDA pinned H2D, and authoritative `pool.step_damage` grading across PPO and evaluation.
   - Passed **5-round multi-agent Codex CLI (`gpt-6.3-astra`, medium) pre-delivery review** (`verdict: "pass"`, `20/20` findings `F-001`..`F-020` resolved, `0` open/reopened P0–P2): `dst-rl` `130/130`, `dst-viewer` `39/39`, Clippy (`-D warnings`) PASS, Python `-W error` & `-O -W error` `61/61`, `$0` Adversarial Truth Gate `6/6` (`actor_max_delta = 0.0`).
   - Verified the **WSL2 CUDA target** via SSH: WSL2 Linux (`6.18.58.1-microsoft-standard-WSL2 x86_64`), **NVIDIA GeForce RTX 3070 (8192 MiB, driver `621.01`)**, Intel Core i9-9900K (8C/16T), `15 GiB` WSL2 RAM, `420 GB` free disk, `rustc 1.92.0`, `Python 3.12.3`.
6. **Stage 6 — Live WSL2 RTX 3070 Stage A Training, Sim/PPO Bugfixes, GPU `torch.compile` Speedups & Competitive CPU/Eval Speedup Audit (`0a460f7`..`8e646ec`) — LANDED & RUNNING:**
   - **WSL2 CUDA bring-up & curriculum additions (`0a460f7`..`7aeacbc`):** Added PyTorch 2.6 `allow_tf32` compatibility, `Profile`/`TheNet`/`TheWorld.meta` & cooked-loot/hound offline clips, night-sleeping non-charged Volt Goats (`befef14`), live Tier 1–3 spider den clears (`ow_s1_spider_den_t1`, `ow_s2_spider_den_t2`, `ow_s2_spider_den_t3`) + seasonal input & spring spider-aggro randomization (`8d57c90`), and den child wake/pack-den summon/GoHome unwind fixes (`7aeacbc`).
   - **PPO entropy & real-Lua simulator fixes (`784f4ab`, `ee6bc0e`..`d15630b`, Codex R1–R3 `PASS`):**
     - Detached parent probabilities in conditional move/arg entropy regularization (`ent_move_reg`, `ent_arg_reg`), eliminating the Update 32 `INV_EQUIP` 79.9% spam collapse (`val.bin` win rate recovered `0.0%` → `71.4%` → `75.0%`).
     - Gated `WORLD_PRIMARY` `PICKUP` on replicated `ent.replica.inventoryitem:CanBePickedUp(p)` + Build `768999` left-click/attack exclusions (`sim_bridge.rs`), immediately raising `ow_s1_catcoon_frog_bee` on `val.bin` from `50.0% [FAIL]` → `100.0% (0.00 hits) [PASS]`.
     - Allowlisted the 8 verified cosmetic/UI `CLIENT_RPC`s (`AddSkillXP`, etc., keeping `TryToTeachScrapbookData` and all unknown/shard RPCs fail-loud), fixing the Update 50 ~10-min warm-VM `experiencecollector` crash.
   - **GPU throughput optimizations (`7a1591d`..`8e646ec`, Codex R1–R4 `PASS`, 0 open P0–P2):**
     - Branchless `t == 1` `torch._VF.gru_cell` via `_gru_cell_params` (synced on `__init__`, `_apply`, `__setattr__`, and `register_load_state_dict_post_hook` for `assign=True`), enabling `fullgraph=True` `mode="reduce-overhead"` CUDA Graph rollout (`27.49 → 3.31 ms/step`, **`8.31×`** faster GPU rollout).
     - Leaf-input `_encode_trunk` compiled via `torch.compile(..., mode="default", fullgraph=True)` for PPO + split disjoint Actor/Critic backward + reusable pinned host staging (`np.copyto`/`np.not_equal`, synchronous bootstrap drain) + CUDA-only `--compile` flag (`model` stays unwrapped so checkpoints have zero `_orig_mod.` keys). Measured PPO epoch time dropped `7.28s` (`ga=8`) → **`2.12s`** (`ga=2`, **`3.43×`** faster; live VRAM **`4,527 / 8,192 MiB`**).
     - Verified **`64/64` PASS** (`-W error` & `-O -W error`) + **`$0` Adversarial Truth Gate `6/6` PASS** (`actor_max_delta = 0.0`) on **both** macOS ARM64 CPU and real WSL2 RTX 3070 CUDA (including `CUDAGraphNode` replay, post-capture stochastic RNG diversity, live in-place weight update, and TF32 + BF16 split-backward gradient parity against an independent joint-backward reference).
   - **Live `ow_v1_1_stage_a` run on the WSL2 CUDA target (`d=192, L=3, n_heads=6, gru=256`, `N=48`, `W=12`, `--compile --grad-accum-steps 2`, target `4,000,000` steps / `326` updates):**
     - Steady-state training-only throughput jumped from `267–455 sps` → **`499–784 sps` (`652 sps` median; `~2.15×` on full 24-MB updates)**, with 16-update cycles (incl. `~5.5 min` `val.bin` eval) averaging **`~12 min` (`~273` effective sustained `sps`)**.
     - **Update 112 `best.pt` (`1,376,256` steps):** **`82.1%` overall `val.bin` win rate** (`+3.39` avg return, `31.6` avg dmg, `4.68` avg hits, **5/14** tier gates passing: `ow_s1_catcoon_frog_bee`, `ow_s1_hound_types`, `ow_s1_marotter`, `ow_s1_spider_warrior`, `ow_s1_spider_zero_hit`; `10/14` scenarios at `100%` win rate; `ow_s1_shadow_surface` & `ow_s1_voltgoat` at `75%`).
     - **Only two `0%` scenarios left:** `ow_s1_tallbird` (kiting still converging) and **`ow_s1_tentacle_solo`** (`0.00` dmg, `1,350`-step timeout across all 4 seeds — subterranean tentacles start in `SGtentacle` `"idle"` with `invisible` state tag and `4.0u` aggro radius at `7.5u`, while `sim_bridge.rs:1874` masks `WORLD_PRIMARY` on `invisible` entities; also consumes ~25% of training samples and pins every `val.bin` eval to `1,350` steps).
     - **Colab status:** Recurring 20-min GPU probe (`A100` → `L4`) returned HTTP `503` across iterations 1–6 (`0` active sessions, `2,000.00` compute units untouched).

---

## 1.5 CPU Lua Worker, Parallel Active-Only Eval & PPO Speedup Implementation (`1518937`..`c51117c` — Tier 1 + Tier 2 LANDED & Codex R1–R3 PASS)

All **Tier 1 + Tier 2** items (`T1-1` through `T2-8`) from the 3-model competitive audit landed on `main` in **`1518937`** with **Codex CLI (`gpt-6.3-astra`, medium) R1–R3 `PASS`** (`12/12` findings `F-001`..`F-012` resolved in `3658b80` and `c51117c`, `0` open/reopened P0–P2). **Tier 3 (`T3-9`, async 1-update overlap / ping-pong)** remains deferred until WSL2 RTX 3070 + i9-9900K live benchmarks show whether CPU rollout is now faster than GPU PPO.

### Landed Changes & Local M5 Max Verification (`1518937`, `3658b80`, `c51117c`)
- **T1-1 (`sim_bridge.rs`)**: Dirty-checked 907-recipe eligibility cache + first-ingredient inverted index (recursive open-container/inventory traversal with cycle guard & custom `Has` fallback) stopping early at 24 buildable recipes; positional 23-slot item array with 15-bit boolean mask (`T2-7`). Verified bit-exact across recipe/tech/inventory/freebuild/open-inventory mutations.
- **T1-2 (`c_abi.rs`, `mp_pool.rs`, `pool.rs`, `real_lua_env.rs`, `env.py`, `eval.py`)**: `PoolOptions.lane_scenarios`, additive `dst_pool_step_masked` (`STEP_MASKED`) skipping finished lanes, global worker-budget allocation (`_allocate_worker_budget`) + 64 KiB constructor JSON splitting (`_pack_real_lua_configs`), actor-only evaluation when `--no-eval-telemetry` (`PPOConfig.eval_telemetry=False`) with per-lane finiteness validation, CUDA pinned staging buffers, and compiled `eval_actor_fn` (`reduce-overhead`, `fullgraph=True`).
- **T1-3 (`latency.rs`, `real_lua_env.rs`)**: Zero-clone `ObsDelayRing::take_at` move semantics and exact delayed-snapshot cadence `(t + delay) % step_ticks == 0` with final-subtick deferral until `!done`.
- **T1-4 (`real_lua_env.rs`, `ppo.py`)**: Linux LuaJIT mode control (`DST_RL_LUAJIT_MODE=tuned|off|default`, default `tuned`: `maxtrace=16000, maxmcode=32768, hotloop=200` on non-macOS-arm64) + per-update split timers (`t_fwd`, `t_step`, `t_reset`, `t_critic`, `t_rollout`, `t_update`, `t_eval`) in `metrics.jsonl`.
- **T1-5 (`c_abi.rs`, `mp_pool.rs`, `pool.rs`, `real_lua_env.rs`, `catalog.rs`, `env.py`, `ppo.py`)**: Additive `dst_pool_step_with_next_seeds` (`STEP_SEEDED`) for single-reset PLR training directly into `next_seeds`; bounded chunked streaming of `anim_dynamic.zip`; `libc::malloc_trim(0)` after worker boot on Linux glibc.
- **T2-6 (`model.py`, `ppo.py`, `env.py`)**: Query-0-only final attention layer (`AttentionBlock.forward_first`, 100% checkpoint-compatible) in `PrivilegedCriticNet`; deferred 1-pass chunked post-rollout critic; early KL check before actor backward & critic forward/backward (with exact full-minibatch `last_kl` via no-grad remainder); zero-copy single-pool `MultiScenarioPool` fast paths.
- **T2-7 (`netvars.rs`, `proxies/entity.rs`, `host.rs`, `real_lua_env.rs`, `eval.py`)**: O(1) `NetVarStore::by_entity` obstacle retirement, `mlua::BorrowedStr` tag lookup, lazy `prefab.clone()` on animation error, cached `ORDER_UPDATES` sort keys, and curriculum topology fully decoupled from `num_workers`.
- **T2-8 (`roster.rs`, `real_lua_env.rs`)**: `OwS1TentacleSolo` spawns hostile at `4.8u` (outside `4.0u` attack range, inside `6.0u` keep-target range) and enters `SGtentacle` `"taunt"` on spawn so it starts emerged and attackable on step 0 without unfair tick-0 hits.
- **Local M5 Max Verification (Release, real Build `768999` Lua):**
  - `cargo test --offline -p dst-lua -p dst-anim -p dst-rl`: **193/193 passed**, `clippy --all-targets -- -D warnings`: clean.
  - Python `test_native_train.py`: **69/69 PASS** (`-W error` & `-O -W error`), `$0 Adversarial Truth Gate`: **6/6 PASS** (`actor_max_delta == 0.0`).
  - `profile-step spider-combat`: `446.77 µs` → **`282.07 µs`** (`extract_view = 62.5 µs`, **`3,545 sps`**).
  - Stage A `48` envs / `12` workers (`train.bin` + `priv` + RTT + `next_seeds`): **`24,756.6 sps`** (`0.25s` per 128-step rollout).
  - 56-lane parallel active-only `val.bin` eval (`120` max_steps, `12` workers, CPU `d=192, L=3`): **`4.82s`** total incl. worker boot & standoff probe (`action_ok = 1.0000`).
- **Completed live verification on the WSL2 CUDA target (RTX 3070 + i9-9900K, `055684c`, `DST_RL_LUAJIT_MODE=off`):** `ow_v1_1_stage_a` completed cleanly at **`4,000,032` steps** (`Update 326/326`) with **`1,058.6 sps`** train-only throughput, **`19.36s`** warm parallel active-only `val.bin` evaluation (down from `~330s`), and **`82.1%`** final `val.bin` win rate.

---

## 1.6 Hybrid Training Monitor & Model Registry (`sim/train_monitor/`, `2643826..6dd0d5c` — LANDED)

Implemented a cross-host (Mac / WSL2 / Google Colab) **Hybrid Training Monitor & Model Registry** pairing **MLflow 3.x** (SQLite WAL + local artifact store) as authoritative System of Record with a DST-native **FastAPI** two-listener hub, zero-build single-bundle SPA (vendored `uPlot 1.6.31`), and embedded Rust `dst-viewer`:

- **Two-Listener Hub (`sim/train_monitor/server.py`):**
  - **Private Dashboard (`--ui-host`, default port `8780`):** Serves the interactive SPA (`/`), JSON & SSE endpoints (`/monitor/api/*`), and loopback `dst-viewer` reverse proxy (`/viewer`, `/api/*`, `/assets/*` → `127.0.0.1:8770`), guarded by a strict Host allowlist and same-origin / `Sec-Fetch-Site` mutation protection. Optional `--start-mlflow` launches MLflow UI on port `5000`.
  - **Token-Only Ingest (`127.0.0.1:8781`, `/ingest/v1/*`):** Designed for **Tailscale Funnel** (`tailscale funnel --bg 8781`) HTTPS exposure to Google Colab and remote hosts; protected by pure-ASGI pre-auth token-bucket rate limiting, constant-time Bearer auth (`DST_TRACKER_TOKEN` / `.local/train_monitor/token`), and bounded streaming payload caps (`4 MiB` JSON, `256 MiB` artifacts).
- **Stdlib-Only Resilient Trainer Reporter (`sim/train_monitor/reporter.py`, wired in `sim/native_train/ppo.py`):**
  - Zero extra pip dependencies on trainers or Colab; local `metrics.jsonl` remains primary.
  - Campaign-bound durable spool (`tracker_spool.jsonl`) with dead-letter quarantine, immutable step-addressed `best.pt` snapshots, 15s GPU/RAM/worker heartbeats, and durable milestone replay queue (`tracker_replay_pending.jsonl`).
  - Enable from any host (WSL2, Mac, Colab) with `DST_TRACKER_URL=https://<tailscale-funnel-host>` and `DST_TRACKER_TOKEN=<token>` (or `http://127.0.0.1:8781` locally on the WSL2 CUDA target).
- **Lineage, Model Registry, Replays & Backfill (`lineage.py`, `store.py`, `replay_jobs.py`, `import_run.py`):**
  - Continuous MLflow run per `(experiment, run_key)` with immutable **Revision Segments** (`git_sha`, dirty diff, resume parent, command, host hardware), auto-registered write-once MLflow Model Versions (`checkpoints/registered/`) on `new_best`, one-click alias promotion (`champion`, `live-candidate`, `archived`), on-demand **Record Replay** and **Checkpoint-vs-Checkpoint Diff** jobs in `dst-viewer`, and 5 dashboard views (Fleet Bar, multi-run `uPlot` charts with commit markers, 55-scenario Behavior Runner matrix + PFSP heatmap, Replay Theater & Diff, and Anomaly badges).
  - Historical runs import idempotently via:
    ```sh
    .local/venv/bin/python -m sim.train_monitor.import_run .local/native_train/ow_v1_1_stage_a \
      --host-type wsl2 --hostname wsl-cuda-host --git-sha 055684c
    ```
- **Verification & Review Lineage:** `sim/train_monitor/test_train_monitor.py` `8/8` PASS (including Node.js SPA concurrency/XSS tests), `sim/native_train/test_native_train.py` `69/69` PASS (`-W error` & `-O -W error`). Audited through 7 rounds of multi-agent Codex CLI (`gpt-6.3-astra`, medium) review (`40/42` findings resolved; final 2 synthetic edge-case items `F-040` and `F-022` patched & tested in `6dd0d5c`, Round 8 explicitly waived by operator).

---

## 1.7 Stage 7 — `dst_native_v1.2`, Sim Stability, Hot Mobs, `pueue` Queue & README Overhaul (`14b0e45`..`39ebb6a` — LANDED & RUNNING)

1. **`train_monitor` & `dst-viewer` UX / Playback Fixes (`14b0e45`..`0411e78`, Codex R1–R3 `PASS`):**
   - Added dynamic checkpoint & grouped 55-scenario dropdowns (`14b0e45`..`f7f6600`), batch frame prefetch + buffer-aware playback + pooled gzip reverse-proxy fixing stalled remote replay playback (`eb139a1`..`0411e78`), and browser-hostname-aware MLflow UI linking (`window.location.hostname` + `mlflow_port`).
2. **`dst_native_v1.2` Contract Upgrade (`f185753`..`7392aac`, Codex R1–R2 `PASS`):**
   - Upgraded schema to **`dst_native_v1.2`** (`schema_version = 3`, `obs[2347] = self[75] + inv[32,32] + ent[32,33] + rec[24,8]`): added `has_torch_toss` (`self_obs[50]`, reflects `skilltreeupdater:IsActivated("wilson_torch_7")`) and native point-targeted `ACTIONS.TOSS` via `INV_USE` on slot `0` (equipped lit torch).
   - Replaced mid-fight portable-light drop penalties with an **end-of-fight portable-light recovery gate** mirroring lantern pickup discipline (so Wilson can drop a lantern or toss a torch for combat light and recover it after clearing the encounter instead of dropping lightbulbs).
3. **Real-Lua Crash Fixes, Hot-Spawned Mobs & `spore_moon` / `sporecloud` Hazards (`30691d6`..`d8f1b2e`, Codex R1–R2 `PASS` each):**
   - **`explode_small*` prefab aliases (`30691d6`, `c45df0f`):** Fixed the `cv_v1_2_stage_a` Update 224 `slurtle.lua:78` nil-spawn crash by registering `explode_small_slurtle`, `explode_small_slurtlehole`, `explode_reskin`, `explode_firecrackers`, and `slingshotammo_gunpowder_explode` + offline anim clips + cold-load regression tests.
   - **Wormlight / debuff / pin warm-reset clean respawn (`cfc0fe0`, `a080483`):** Fixed the `cv_v1_2_full` `wormlight.lua:346` nil-arithmetic crash caused by warm-reusing `ThePlayer` while sweeping `wormlight_light` / `wormlight_light_fx`; `clear()` now forces a clean player respawn whenever `wormlight`, `debuffable.debuffs`, or `pinnable:IsStuck()` is active, and registers `wormlight*` prefab aliases.
   - **Hot-spawned mobs & `spore_moon` / `sporecloud` visibility (`0419b96`, `d8f1b2e`):** Replaced spawn-time `laststartattacktime = GetTime()` (which locked Mushgnomes out of their 12-spore spin for 8.0s on cold/warm resets) with shared `make_hot()` (`c.combat:ResetCooldown()`) across direct, delayed, and den-spawned mobs; exposed `spore_moon` `is_hazard_or_web`, `3.0u` `effect_radius`, and `rumble`/`explode` attack cues in `sim_bridge.rs`, `replay_bridge.rs`, and `dst-viewer`; exempted primary `sporecloud` from the replay `FX` filter.
   - Verified with `DST_SCRIPTS_ZIP=.local/scripts.zip`: `dst-sim --lib` `6/6`, `dst-rl --lib` `96/96`, `rl_tests` `27/27`, `roster_parity` `17/17`, `clippy --all-targets -- -D warnings` clean.
4. **WSL2 CUDA Target `pueue` Single-GPU Queue & Live v1.2 Progress (Built at `d8f1b2e`):**
   - Adopted `pueue` (`parallel 1`) on the WSL2 CUDA target to saturate the RTX 3070 back-to-back across multi-stage runs without manual babysitting (`train_monitor` on `:8780`, MLflow on `:5000`).
   - **`cv_v1_2_stage_a` (Caves Stage A):** Reached **`100.0%`** held-out `val.bin` win rate at Update 208 (`2.56M` steps, `+5.08` avg return, `11.9` avg dmg, `1.73` avg hits, `7/11` tier gates) before hitting the now-fixed Slurtle `explode_small` crash at Update 224.
   - **`ow_v1_2_stage_a` (Overworld Stage A):** Reached **`83.9%`** best `val.bin` win rate (`5/14` tier gates) at `3.16M / 4.00M` steps on `7392aac` before hitting an **open/uninvestigated Lua runtime error**: `simulation error: environment 38, batch 65814: Lua error: runtime error: invalid key to 'next'`. Queued to resume from `latest.pt` on the rebuilt `d8f1b2e` binary; if `invalid key to 'next'` recurs, capture a full Lua `debug.traceback` to locate the table mutated during `pairs()` iteration (`Ents` / `UpdatingEnts` / `scheduler` / `pendingtasks`).
   - **Active `pueue` queue (`d8f1b2e` release binaries):**
     - `ID 0` (`Running`): `cv_v1_2_full` (Caves Full, 22 scenarios, resumed from `cv_v1_2_stage_a/best.pt`, `~1,444 sps`; last observed at `2.94M / 8.00M`, `79.5%` best `val.bin` win rate, `8/22` tiers, `3.48` hits).
     - `ID 1` (`Queued`): `ow_v1_2_stage_a` (resume from `latest.pt` to `4.00M`).
     - `ID 2` (`Queued`, depends on `ID 1`): `ow_v1_2_full` (Overworld Full, 29 scenarios, from `ow_v1_2_stage_a/best.pt` to `8.00M`).
5. **`README.md` Overhaul & Live Screenshots (`8721b82`, `29faf1e`, `39ebb6a`):**
   - Merged PR #2 and folded in the full-game Rust simulator, `dst_native_v1.2`, `train_monitor`, and `dst-viewer` documentation plus three live screenshots under `docs/media/` (`dst-viewer-replay.png` captured with extracted local textures/icons loaded, `train-monitor-dashboard.png`, and `train-monitor-scorecard.png`).

### Original 3-Model Audit Context (Reference)

Because `--compile` reduced GPU rollout to **`0.85s`** (`3.31 ms/step`) and split-backward PPO to **`2.1–8.5s`**, **~13–14s per update (~70% of training time)** is now spent in the 12 CPU Lua workers + rollout loop, AND **~5.5 min every 16 updates (~20s amortized/update)** is spent in `val.bin` evaluation (halving effective sustained throughput from `~652 sps` to `~273 sps`).

On 2026-12-30, three independent research subagents (**Gemini Neon High**, **Astra 6.3 High**, **Grok 4.7 Extra High**) audited `8e646ec` and were cross-checked against direct i9-9900K microbenchmarks on the WSL2 CUDA target:

### Verified i9-9900K Ground Truth (WSL2 CUDA target, 8C/16T, 16 MiB L3, 15 GiB WSL2 RAM)
- **Single-core `profile-step` (`spider_combat`):** `step_tick_x2 = 972–1,356 µs`, **`extract_view = 952–1,420 µs`**, `dispatch_rpc = 34–70 µs`, `encode_v1 = 17–23 µs`, `validate_masks = 3.4–4.3 µs` (`2.0–2.9 ms` total; no real `--data-dir` delta once load variance is controlled).
- **Stage A (`4 envs / 1 worker`, `train.bin` + critic):** `step` median `11.75 ms` (`p95 = 22.81 ms`, `max = 31.26 ms`); **`reset1` median `26.21 ms` (`max = 43.96 ms`)**; `reset4` median `88.51 ms`.
- **Empirical ablations (Grok on M5 Max):**
  - **907-recipe rescan (`sim_bridge.rs:1150-1191`):** Loops all `907` non-placer recipes (`pcall(KnowsRecipe)`) and `~215` eligible (`pcall(HasIngredients)`) every extraction only to keep `24`. Stubbing it cut a 1-tick step from **`650 → 175 µs`** (`1.18 → 0.40 ms` over mixed episodes; ~65–80% of worker CPU!).
  - **Default Linux LuaJIT trace-cache thrashing (`lj_jit.h:117,136`):** Default `maxtrace=1000` / `maxmcode=512 KiB` triggers full trace flushes (`lj_trace.c:445`) — measured **38 flushes on beefalo and 197 flushes on T3 spider den per 4,000 ticks**. Raising limits removed flushes and beat interpreter ~2× on 1 core (macOS disables JIT at `real_lua_env.rs:2131`, Linux leaves default JIT ON).
  - **Duplicate delayed snapshots (`real_lua_env.rs:2447-2515`):** Default latency samples `obs_delay_ticks ∈ {0, 1, 2}` (2/3 of episodes delayed), extracting on **both** 30 Hz ticks per 15 Hz step and throwing away half unread + deep-`.clone()`ing `ZeroCheatView`. Disabling delay jumped 12-worker M5 Max speed `4,891 → 7,357 sps` (+50%).
  - **Ruled out as minor (<2% each):** `encode_v1` (`20 µs`), `validate_masks` (`4 µs`), `priv_obs` (~2%), and pipe IPC (`< 0.1s/update`).

### Three Mandatory Correctness Traps to Respect During Implementation
1. **Curriculum topology cliff (`sim/native_train/eval.py:206-223`):** Increasing `num_workers` from `12` to `>= 14` silently splits the 14-scenario aggregate `overworld_mix` pool into 14 separate fixed-scenario pools stepped serially. **Decouple worker count from curriculum topology** before sweeping `W` (note: prior i9-9900K bring-up measured `W=12` beating `W=8` at `4.7×` vs `3.7×`).
2. **Terminal aux-label trap (`sim/native_train/ppo.py:461-462`):** When eliminating double-reset, `_aux_step_labels` currently reads the first auto-reset observation on terminal steps. Explicitly mask/preserve terminal aux semantics (`av = valid & ~dones.bool()` already masks loss, verify exact parity).
3. **Stationary obstacle netvar double-scan (`sim/dst-rust-sim/crates/dst-lua/src/netvars.rs:288-297`):** Retiring purely native arena obstacles scans the entire netvar map twice per obstacle during reset — guard with a `has_netvars` flag.

### Ranked Implementation Roadmap (Zero-Risk First)

| Tier | Item | Exact Target | Mechanism & Expected Impact | Risk |
|---|---|---|---|---|
| **T1-1** | **Cache & index 907-recipe scan** | `sim_bridge.rs:1147-1191` | Dirty-cache eligibility on inv/tech/tag/freebuild/skill changes, index by first ingredient, cap/stop at 24. **~1.8×–2.5× sim speedup (`4–7s/upd`)**. Verify bit-exact across all 55 scenarios. | None |
| **T1-2** | **Parallel active-only `val.bin` eval** | `eval.py:196-437`, `env.py:691-697`, `mp_pool.rs` | Replace 14 serially-stepped pools with one 56-lane `lane_scenarios` pool (or threaded concurrent stepping first), skip finished lanes (`active_mask`), use compiled actor-only eval + pinned buffers, gate `.rl.jsonl` export. **Eval `~330s → ~20–40s` (~2× sustained SPS alone!)**. | None |
| **T1-3** | **Exact delayed-snapshot cadence** | `real_lua_env.rs:2447-2515` | Extract only when `(tick + delay) % ticks_per_step == 0` and move (don't `.clone()`) from `ObsDelayRing`. **Bit-exact, cuts extraction ~40% (`2–3.5s/upd`)**. | None |
| **T1-4** | **Update split timers + Linux LuaJIT A/B** | `ppo.py:728`, `real_lua_env.rs:2131` | Log `{step, reset, fwd, update}` timers, then A/B `jit.off()` vs `jit.opt.start("maxtrace=16000", "maxmcode=32768", "hotloop=200")` on i9-9900K. **Up to `1.2×–1.8×` sim speedup**. | Parity check |
| **T1-5** | **Single-reset `next_seeds` + `malloc_trim(0)`** | `ppo.py:461-480`, `real_lua_env.rs:2427`, `catalog.rs:384-410` | Pre-populate `next_seeds` in SHM so `step()` resets once directly into the PLR seed (**saves `1.0–2.0s/upd`** on i9-9900K's `26.2 ms` reset); stream `anim_dynamic.zip` + `malloc_trim(0)` after boot (**-2–3 GiB RAM**, stops WSL2 swap during eval). | Aux-label check |
| **T2-6** | **PPO & Critic trims** | `ppo.py:653`, `model.py:569`, `env.py:665-697` | Check `kl_value > target_kl` *before* Actor+Critic backward (avoids wasted backward on ~80% of updates), query-0-only final layer in `PrivilegedCriticNet`, defer rollout critic to 1 post-rollout batch, zero-copy single-pool `MultiScenarioPool`. | None |
| **T2-7** | **Hot tick, extractor & reset cleanup** | `real_lua_env.rs:1488,1533`, `entity.rs:94`, `host.rs:926`, `netvars.rs:288` | Dirty-cache sorted keys in `ORDER_UPDATES`, `mlua::BorrowedStr` in `HasTag`, lazy `prefab.clone()`, skip netvar scan on native obstacles, flatten 38-key item tables, expand `retain_kit` for Stage A backpacks/hambats/lanterns + in-place `WorldMap` reuse; decouple `num_workers` from curriculum split. | None |
| **T2-8** | **Fix `ow_s1_tentacle_solo` stall** | `roster.rs:1095` | Resolve subterranean `invisible` spawn distance (`7.5u` vs `4.0u` aggro) so Wilson engages instead of burning 1,350-step timeouts (~25% of training steps & eval tail). | Curriculum change |
| **T3-9** | **1-Update Async PPO / Ping-Pong** | `ppo.py:720`, `mp_pool.rs` | Once CPU rollout < RTX 3070 PPO (`~3–8.5s`, sync ceiling `~1,450 sps` full / `~2,350` early-stop), overlap rollout `k+1` behind PPO update `k` (**`~1,450` full / `~2,500–3,500+` early-stop**, explicit 1-update lag trade-off; or zero-staleness 2×24 Ping-Pong). | 1-upd lag (A/B 3 seeds) |

**Projected i9-9900K + RTX 3070 End-to-End Sustained `sps` (incl. `val.bin` eval every 16 updates):** Now `~280–330` → Tier 1 **`~850–1,400`** (~3.5×–4×) → Tier 2 **`~1,050–1,950`** (~5×–6×) → Tier 3 **`~1,350–2,900`** (~7×–9×).

### Operator Replay Viewer & Trained Model Scorecards (Gitignored `.local/native_train/`)

Launch the upgraded local viewer against the 13 recorded held-out `val.bin` replays. Zero Klei image assets are committed to the repository; generate local textures/icons (`52` colored turf tiles, `767` mob/avatar entity icons, `562` minimap icons, `3,508` inventory icons) strictly from your local Steam DST installation into gitignored `.local/textures/` first (or omit `--assets-dir` for high-contrast vector fallback):

```sh
npm run viewer:extract-assets
sim/dst-rust-sim/target/release/dst-viewer serve \
  --dir .local/native_train/operator_replays \
  --assets-dir .local/textures \
  --port 8770
```

To record additional replays at the same `675`-step (`45s`) evaluation cap from any checkpoint into a fresh private directory:

```sh
.local/venv/bin/python3 -m sim.native_train.record_replay \
  --checkpoint .local/native_train/overworld_reallua_v1/best.pt \
  --scenarios spider_combat,ow_spider_skirmish,ow_beefalo_pair_day_night \
  --max-steps 675 --out-dir .local/replays --scripts-zip .local/scripts.zip \
  --data-dir "/path/to/DST/data" --arena-bank .local/combat_arenas/val.bin --critic
```

The actor receives only client tensors (`obs[2313]`/`ids[120]`/`masks[2250]`). `--critic` adds value estimates from the same client inputs (privileged critic inputs are never fed at eval/record time). Held-out `val.bin` (`50 ± 20 ms` Lag Comp OFF RTT, deterministic seeds, real Build `768999` Lua, **`max_episode_steps = 675` = `45s` @ `ticks_per_step = 2`**, vs `260s` native survival default) results:

| Trained Real-Lua Model (`.local/native_train/`, M5 Max MPS BF16, 16 workers, `train.bin`, `priv_obs[528]`, `55 ± 25 ms` RTT) | Held-Out `val.bin` Behavior Runner Scorecard (`675`-step / `45s` horizon) | Recorded Real-Steam-Anim `val.bin` Replays (`operator_replays/`, `675`-step cap) |
|---|---|---|
| **Wilson Overworld v1** (`overworld_reallua_v1/best.pt`, `524,288` steps, `11m13s`, `d=128`, `L=2`, `gru=256`, `hl_gauss`, `aux`) | **`Overall [PASS]`**: `Action OK 100.00%`, `0` illegal/nonfinite, `0` buried/spammed verbs; `overworld_survival` **`100.0%`** (`0.25` HP drops, 45s horizon) `[PASS]`; `spider_combat` **`100.0%`** (`0.00` HP lost, 38–56 step kills) `[PASS]`; Synthetic Standoff (`SpiderCombat` approach/attack-intent probe under `FightClear` conditioning) **`32/32`** `[PASS]` | 6 replays: `spider_combat` (`victory`, `+5.45`), `overworld_survival` (`truncated` at 675-step / 45s cap, `+1.99` — not full 260s survival), zero-shot `ow_spider_skirmish` (`victory`, `+6.60`), zero-shot `ow_beefalo_pair_day_night` (`victory`, `+4.43`), `ow_tallbird_night` (`death`), `ow_clockwork_rook_interference` (`death`) |
| **Wilson Caves v2** (`caves_reallua_v2/best.pt`, step `393,216` of `524,288`, `11m59s`, warm-started from Overworld `best.pt`, 4 Caves scenarios) | **`Overall [FAIL]`** (`gates_passed: false` because the 3 `cv_*` tiers are `[UNRATED]`). `Action OK 100.00%`, `0` illegal/nonfinite, **`0.0%` death rate** (`0/16` deaths), `0` buried/spammed verbs; `caves_survival` **`100.0%`** (`0.25` HP drops, 45s horizon) `[PASS]`; `cv_cave_spiders_webs_dark` **`100.0%`** (`4/4`, `[UNRATED]`); `cv_shadow_nightmare_mastery` **`75.0%`** (`3/4`, `[UNRATED]`); `cv_slurper_frog_gear_recovery` **`50.0%`** (`2/4`, up to `+6.59`, `[UNRATED]`); **`13/16` (`81.25%`)** aggregate held-out wins; Synthetic Standoff (`SpiderCombat` / `FightClear` probe) **`32/32`** `[PASS]` | 7 replays: `cv_cave_spiders_webs_dark` (`victory`, `+4.47`), `cv_shadow_nightmare_mastery` (`victory`, `+3.63`), `caves_survival` (`truncated` at 675-step / 45s cap — not full 260s survival), `cv_slurper_frog_gear_recovery` (`truncated`, `+1.75`), zero-shot `cv_ruins_clockwork_chasm` (`truncated`), zero-shot `cv_monkey_panflute_econ` (`truncated`), zero-shot `cv_depthworm_wave` (`death`) |

*Honest scope & next training step:* These initial 524k-step Mac M5 Max models prove end-to-end real-Lua `dst_native_v1` learning, zero-cheat privileged critic stability, and replay-viewer observability on both shards at a 45s (`675`-step) validation horizon (distinct from full 260s survival acceptance). Full 25-scenario roster mastery — including multi-million-step `d=256`, `L=4` sweeps covering full-duration 260s survival, tallbird/clockwork/depthworm/monkey/panflute/AG, live Steam client `dst_native_v1` migration, and locked one-shot `test.bin` grading — remains next work on Unix hosts (**macOS M5 Max** measured, **Linux / Colab GPU** unverified; native Windows real-Lua `MpSimPool` workers are unsupported in `c_abi.rs`, and any WSL2 Linux-on-Windows RTX 3070 workflow is unverified until exercised).

---

## 2. Verified Baseline State (`main` at `205a634`)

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

#### Locked `dst_native_v1` Contract, Test Matrices & Measured Performance (`205a634`)
- Contract ([RL_NATIVE_V1_SPEC.md](../sim/dst-rust-sim/docs/RL_NATIVE_V1_SPEC.md)): `obs[2313]` (`self[73]` + `inv[32,32]` + `ent[32,32]` + `rec[24,8]`), `ids[120]` (`klei_hash` `u32`), `masks[2250]` (`u8`), 9 native verbs (`0=NONE`, `1=WORLD_PRIMARY`, `2=WORLD_SECONDARY`, `3=INV_EQUIP`, `4=INV_USE`, `5=INV_DROP`, `6=INV_APPLY_INV`, `7=INV_APPLY_WORLD`, `8=CRAFT`), 52-byte `DstPoolObsSpec`, 8 core `dst_pool_*` C-ABI symbols + 4 additive exports (`dst_pool_create_real_lua`, `dst_pool_create_with_config`, `dst_pool_priv_spec`, `dst_pool_priv_ptr`).
- Verification matrices (`--offline`, 0 clippy code warnings; Cargo retains 2 pre-existing unused-dependency manifest warnings in `dst-physics`):
  - Default LuaJIT 2.1 workspace: **`287+` tests passing** (`dst-rl 102+`, `dst-world 36`, `dst-lua 29`, `dst-sim 18`, `dst-replay 39`, `dst-viewer 19`, plus `roster_parity` `17/17` offline & real Steam); Bullet3 (`-p dst-physics -p dst-sim --features bullet3`): **`45/45` passed**; PUC Lua 5.1.5 (`--no-default-features --features lua51`): **`42/42` passed**; `dst-sim-cli truth-gate`: **`8/8` PASSED**.
  - Python `sim/native_train/` (`python3 -W error` & `python3 -O -W error`, `numpy 2.5.5`, `torch 2.16.0`): **`40/40` tests passing**, `$0` Adversarial Truth Gate **`6/6` PASSED**, brute-force 9-verb entropy (`max_diff <= 1.62e-7`), actor privileged-isolation delta `0.0`, all 15 post-GRU linear heads verified FP32 under BF16 autocast.
  - Review lineage: 22-round core review (`118/118`), `load-save` hardening (`20/20`), 7-round `dst_native_v1` review (`69/69` incl. `F-065`..`F-069`), plus Stage 1–4 mixed multi-model reviews (Codex Astra 6.3 Med R1–R4 `PASS`, Grok 4.7 High R1–R2 `PASS`, Gemini Neon XHigh R1–R2 `PASS`).
- **Measured Stage 1 `profile-step` Single-Core Speedup (Release, real Build `768999` Lua, offline anim fixtures, seed 42, median of 15 paired runs, µs / 15 Hz decision):**
  - Overworld: `3322.18 -> 255.49 µs` (`301.0 -> 3,914.1` steps/s, **`13.0×`**)
  - Spider: `3605.44 -> 446.77 µs` (`277.4 -> 2,238.3` steps/s, **`8.1×`**)
  - Caves: `3364.97 -> 283.91 µs` (`297.2 -> 3,522.2` steps/s, **`11.9×`**)
  - Guardian: `3672.46 -> 423.60 µs` (`272.3 -> 2,360.7` steps/s, **`8.7×`**)
  - Real Steam-animation paired runs showed **`4.79×–14.71×`** speedups; **3,153/3,153** same-state observations matched bit-for-bit across original and optimized extractors.
- **Measured Stage 2 Multi-Process `MpSimPool` Scaling on M5 Max (4 envs/worker, Spider Combat, 2×30 Hz ticks, 128 warmup + 700 measured batches, 15 Hz decisions/s):**
  - In-process (`4` envs): `1,487.88` flat / `1,491.83` +critic / `1,413.24` `train.bin`+critic
  - `W=1` (`4` envs): `1,519.44` / `1,484.86` / `1,439.96`
  - `W=4` (`16` envs): `5,268.20` / `5,387.36` / `5,136.78`
  - `W=8` (`32` envs): `8,577.90` / `8,524.79` / `8,087.89`
  - `W=12` (`48` envs): `11,581.34` / `11,405.71` / `10,576.69`
  - `W=16` (`64` envs): **`14,282.35`** flat / **`13,872.18`** +critic / **`13,258.76`** `train.bin`+critic (**`9.38×`** in-process; warm arena swap mean `1.035–1.832 ms`, p95 `<= 2.70 ms`).
  - *Platform caveat:* Apple Silicon workers switch LuaJIT to interpreter mode after startup to avoid measured trace-allocation stalls (yielding steady `9.38×` scaling, below earlier optimistic JIT-on projections). Linux worker lifecycle compiles cleanly but has not yet been executed on a Linux host.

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

## 3. Architecture & Implementation Reference (4 Pillars — Landed vs Remaining)

### Pillar 1: Hydrating Entities Beyond the Initial 26 Prefabs & FFI Extraction Batching

#### A. Hydration Roster (113 Prefabs + 12 Child FX Landed; Deferred World-Driver & Save-Persistence Items)
Full-Lua `SpawnPrefab` hydration was expanded from 26 -> **113 prefabs + 12 child FX** (`bc1550e`..`5e189ae`), verified across 17/17 `roster_parity` tests on both synthetic and real Steam animation catalogs. All 6 P0 items + `GroundCreep` clamp + `LightWatcher` initial `in_light` + `playerspawner`/`drownable` cave-chasm teleport are **LANDED**; two P1 items remain deferred for full multi-day survival / live-save resumption:

| Priority | Status | Gap / Blocker | Exact Location | Affected Prefabs / Scope | Resolution / Next Action |
|---|---|---|---|---|---|
| **P0** | **LANDED** | `PREFAB_FILE_ALIASES`, `berries = "veggies"`, `precipitationrate = 0`, `uniqueprefabids`, 4 brain behaviours, `AnimState` hat methods, stock skin registry, offline anim fixtures | `dst-sim/src/bootstrap.rs`, `dst-lua/src/proxies/anim.rs`, `dst-rl/src/sim_bridge.rs` | All 113 target Overworld + Caves prefabs & 12 child FX | Verified `17/17` in `crates/dst-rl/tests/roster_parity.rs` (synthetic + real Steam anims). |
| **P1** | **LANDED** | `GroundCreep::set_circle_radius` clamp, `LightWatcher::new` initial `in_light`, `playerspawner` + `drownable` cave-chasm teleport | `dst-world/src/ground_creep.rs`, `dst-world/src/light.rs`, `dst-sim/src/bootstrap.rs`, `dst-rl/src/real_lua_env.rs` | `spiderden`, `dropperweb`, Caves darkness, chasm void falls | Verified in unit + real-Lua `WORLD_TILES.INVALID` void-fall regression (`13cde91`, `205a634`). |
| **P1** | **OPEN** | Dynamic `world.net` drivers (`clock`, `seasons`, `nightmareclock`, `weather`, `caveweather`) | `dst-sim/src/bootstrap.rs` | Multi-day nightmare cycles (`crawlingnightmare`/`monkey`), diurnal sleep (`tallbird`/`beefalo`/`bunnyman`), full-moon `werebeast`, acid rain | Attach shard-appropriate `world.net` components for full-survival / dynamic-clock scenarios (LuaJIT `LJ_MAX_UPVAL=120` already supports `weather.lua`). |
| **P1** | **OPEN** | Full save persistence (`SpawnSaveRecord` / `SetPersistData` / `LoadPostPass`) | `dst-world/src/dst_save.rs`, `dst-sim/src/simulation.rs` | Saved entity component state, `herdmember`<->`herd`, `homeseeker`<->`childspawner`, `entitytracker`, container contents, player `UserSession` inventory/vitals | Retain per-entity `data_lua`/`scenario` in `HydratedEntity` and wire DST's 2-pass `POPULATING = true` -> `SetPersistData` -> `LoadPostPass` sequence (with ROI dependency closure). |

#### B. Real-Lua 15 Hz Step Loop FFI Batching (**LANDED** in `2986471`)
Pre-compiled cached Lua extraction (`_DST_RL_EXTRACT`) + 9 cached RPC dispatch closures + once-at-boot recipe/category tables + Rust O(1) pre-interned `TagId` queries + single-extraction-per-step (`obs_delay_ticks == 0`) + gated `include_fog_tiles` eliminated per-tick `lua.load` churn, delivering **8.1×–13.0×** offline (**4.79×–14.71×** real Steam) single-core speedups with **3,153/3,153** bit-exact observation parity.

---

### Pillar 2: Sim & Training Parity with Legacy Rust Sims (Deprecation Plan)

Before deprecating `sim/dst-combat-sim` (`combat_v2`, 86 active scenarios, 43 species), `sim/dst-ag-sim` (`ag_v2`), `sim/combat_train`, and `sim/train`, `sim/dst-rust-sim` + `sim/native_train/` must reach full functional parity on all operator combat goals:

1. **Operator Combat & Survival Objectives (No Tactical Lua Software Gates):**
   - **Nightmare/shadow mastery (`crawlinghorror`, `terrorbeak`, `crawlingnightmare`, `nightmarebeak`, `ruinsnightmare`):** `>= 2.0` hits/teleport (pre-windup hit -> F9 walk-cancel dodge -> post-whiff hit + `appear` free hit), zero multi-frame `atk_pre` face-running.
   - **Chasms & Pan Flute economy:** Never void-swing or waste Pan Flute on unreachable chasm mobs, immune mobs (`frankenpig`, shadows), or lone safe mobs; enforce `> 5.2u` cast spacing (avoid hitstun cancel).
   - **Equipment/slot & carried-only refuel:** Mid-fight `molehat <-> footballhat`, `minerhat`, `yellowamulet <-> armorwood/armormarble/backpack`, stale `< 50%` Ham Bat swap, carried/worn-only `InvApplyInv` refueling (no ground-fuel leaks), Slurper head-latch strip & knocked-off helmet recovery.
   - **Hazards, darkness & multi-mob tactics:** `dropperweb` (`r = 5.0u`), `tentacle`/`bigshadowtentacle` (`r = 4.0u`), localized dark pockets & `< 15%` torch stub discipline (never self-cancel `CRAFT`), `> 5.2u` quick-heal spacing, `beefalo_pair[axe]` real `6.0 u/s` herd split, `rook`/`rook_nightmare` spacing (`AGENTS.md`), `depthworm_wave` focus-fire, `tallbird_night` carried-lantern recovery.
2. **25 Canonical Parameterized Scenarios (LANDED in `dst-rl/src/real_lua_env.rs`):**
   - **4 Base (`overworld_survival`, `spider_combat`, `caves_survival`, `ancient_guardian`)** + **6 Surface (`ow_*`):** `ow_spider_skirmish`, `ow_tallbird_night`, `ow_beefalo_pair_day_night`, `ow_pig_hound_pack`, `ow_clockwork_rook_interference`, `ow_swamp_goat_coast_misc`.
   - **8 Caves (`cv_*`):** `cv_shadow_nightmare_mastery`, `cv_ruins_clockwork_chasm`, `cv_cave_spiders_webs_dark`, `cv_depthworm_wave`, `cv_monkey_panflute_econ`, `cv_slurper_frog_gear_recovery`, `cv_bunnyman_bat_slurtle`, `cv_dark_ruins_escape`.
   - **4 Cross-Shard Lifecycle (`lc_*`):** `lc_midfight_equip_refuel`, `lc_midfight_heal_craft`, `lc_tentacle_hazard_kite`, `lc_wanted_loot_scavenge`.
   - **2 Survival + 1 Boss:** the native base scenarios are `overworld_survival`, `caves_survival`, and `ancient_guardian`.
   - *`EngageTarget` mapping without changing `obs[2313]`:* place the designated target's `(x, z)` in `TaskConditioning.waypoint` (`self_obs[45..49]`) under `TaskMode::FightClear`.
3. **4 `DSTCA001` / `.npz` Geometry Hydration Gaps — CLOSED (`bc1550e`, `b9bca1f`):**
   - `SubtileArenaMask.road_grid` wired into `RoadManager::is_on_road` (verified 1.3× road speed).
   - `SubtileArenaMask.web_grid` wired into `GroundCreep::on_creep` & `compute_web8`.
   - `SpawnRec` (`role=0..3`) and `archetype` preserved on `LoadedWorld`, with strict passable/obstacle-cleared player anchor selection and per-record `rec.split == bank.split` validation.
   - `.npz` taxonomy hash (`3ad1b680272899b5` v2 vs `f45853067b132027` v3) validated explicitly on load.
4. **Lag-Comp-OFF RTT & Horizon Parity — LANDED (`8648e66`, `3230810`, `cf43521`):**
   - Configurable per-scenario horizons (`45–260s`, `900s` for AG) and randomized Lag-Comp-OFF RTT (`rtt_mean_ms`, `rtt_jitter_ms`) wired through `dst_pool_create_with_config`.
5. **Zero-Cheat Asymmetric Privileged Critic Side-Channel (`priv_obs[528]`) — LANDED (`8648e66`, `85c2c20`):**
   - Strictly additive (never modifies locked `obs[2313]`/`ids[120]`/`masks[2250]` or 52-byte `DstPoolObsSpec`): `priv_global[16]` + `priv_ent[32, 16]`, exposed via `dst_pool_priv_spec` + `dst_pool_priv_ptr` (`NULL` when disabled on eval/live pools). Actor never accepts `priv_obs`; checkpoints split `actor_state_dict`, `critic_state_dict`, and `aux_state_dict`.
6. **PyTorch Trainer (`sim/native_train/`) — LANDED (`85c2c20`, `cf43521`), Multi-Million-Step Sweep Pending:**
   - Implemented Actor (SwiGLU + QK-Norm + circular Conv1d + pairwise 2D relative spatial bias + fused reset-span `nn.GRU` + FP32 post-GRU heads + §7.2 exact chain-rule 9-verb entropy [`float64` normalized log-probs on CPU/CUDA; saturated `float32` log-probs on MPS, probabilities/entropy returned in `float32`] + Gumbel-Max sampling), Asymmetric Privileged `HL-Gauss` Critic + aux physics heads, bounded PFSP/PLR (`<= 4096` seeds/scenario) over `train.bin` (`3,206` arenas), continuous validation on `val.bin` (`673` arenas), `$0` Truth Gate, and 4-Table Behavior Runner. **LOCKED ONE-SHOT `test.bin` (`673` arenas)** remains untouched strictly for final local grading.
   - Deprecation gate (still OPEN): retire `dst-combat-sim`/`combat_train` only after `sim/native_train/` passes full Table 1–4 gates across the entire Overworld/Caves combat roster on `val.bin` + live Steam verification (Lag Comp OFF); retire `dst-ag-sim`/`train` after `boss_ancient_guardian` matches World 7 Day 9.74 parity.

---

### Pillar 3: Threaded vs Multi-Process Operation on Mac + Linux Hosts (LuaJIT Contention)

Binary inspection (`nm -u`, `otool`, `sim_bench` disassembly) and `dst-luajit-src` source audit established the exact root causes behind single-process Apple Silicon multi-thread collapse (`420.6× RT @ 1T` -> `44.5× RT @ 16T`):

1. **Raw `mprotect()` W^X serialization & cross-core TLB shootdowns:** `dst-luajit-src` compiles with `LJ_GC64=1`, `LUAJIT_SECURITY_MCODE=1`, `LJ_UNWIND_EXT=1`, and **ZERO `MAP_JIT` / `pthread_jit_write_protect_np`**. Every trace compilation and side-trace exit patch issues 2× `mprotect()` + `__clear_cache()`, acquiring XNU's process-wide `vm_map_lock` and broadcasting `TLBI` shootdowns across all cores.
2. **Narrow ARM64 `±62 MiB` mcode window & global `__register_frame` lock:** `LJ_TARGET_JUMPRANGE=27` on ARM64 (vs `31` / `±1,022 MiB` on x86_64) causes `mmap`/`munmap` probe collisions across concurrent VMs, and every `mcode_allocarea()` serializes on `libunwind`/`dyld` (macOS) or `libgcc_s` (Linux) EH-frame locks.
3. **`mlua 0.10.5` routes 100% of Lua heap allocations through system `malloc`:** Under `LJ_GC64=1`, `RawLua::new` passes `mlua::memory::ALLOCATOR` -> `std::alloc::System`, funneling all `~31–40 MiB/VM` Lua allocations & GC churn into global `libmalloc` magazine locks (macOS) / `ptmalloc2` arenas (Linux).
4. **Thread-safety rule:** `Simulation` is `!Send`/`!Sync` (`Rc<RefCell<HostState>>`, no `mlua/send`). Never migrate Lua VMs across Rayon work-stealing queues; any multi-thread worker must pin 1 VM per OS thread.

#### Cross-Platform Multi-Process Zero-Copy `MpSimPool` Architecture (**LANDED** in `8648e66`, `b9bca1f`)
Uses only `std` + `libc 0.2.192` (already locked in `Cargo.lock` for 100% `--offline` builds):

- **Topology:** **`W = 12–16` processes × `T = 1` thread** on macOS ARM64 (M5 Max 18c/36G) and **`W = P` processes × `T = 1` thread** on Linux x86_64/ARM64 (Colab/Modal/CUDA). Each worker process gets an independent `vm_map_lock`, `pmap`, `±62 MiB` mcode space, `libunwind` lock, and `libmalloc` arenas. Apple Silicon workers disable LuaJIT JIT compilation after startup to prevent measured trace-allocation stalls.
- **Zero-Copy `MAP_SHARED` `mmap` Layout (`ShmRegion`, 64 B array / 128 B cache-line aligned):**
  - Backing `0600` file in `/dev/shm` (Linux, fallback `$TMPDIR`) or `$TMPDIR` (macOS), unlinked immediately after all `W` workers attach & ack `READY` (automatic kernel reclamation on `SIGKILL`, zero leaked files).
  - Contiguous `[N, 2313]` `obs`, `[N, 120]` `ids`, `[N, 2250]` `masks`, `[N, 4]` `actions`, `[N]` `rewards`/`dones`, plus optional `[N, 528]` `priv_obs` (`12.0 KiB/env` base + `2.1 KiB/env` critic -> `~3.5 MiB` SHM at `N = 256`).
  - Coordinator shares a single read-only `MAP_SHARED` flat `ScriptsArchive` (`~51 MiB` total physical RAM shared across all `W` workers).
- **Synchronization & Crash Safety:** Per-worker anonymous OS pipes (`cmd_pipe` -> stdin, `ack_pipe` <- stdout) exchanging 8-byte atomic `CmdMsg`/`AckMsg` (zero idle CPU spin during GPU updates, immediate EOF crash/parent-exit termination without thread-bound `PR_SET_PDEATHSIG` hazards; cross-thread pool creation/drop verified on macOS ARM64).
- **Measured M5 Max vs Unverified Linux Projections (15 Hz Real-Lua Steps/s = 2×30 Hz ticks):**

| Host Target | Pool Config (`W × E = N`) | Measurement Status | 15 Hz Real-Lua Steps/s (Spider / `train.bin`+critic) |
|---|---:|---|---:|
| **Mac M5 Max (18c, 36 GiB)** | `16 × 4 = 64` | **Measured (`db5eec9`)** | **`14,282.35`** flat / **`13,258.76`** `train.bin`+critic (**`9.38×`** in-process) |
| **Linux / Colab (8 vCPU, 16 GiB)** | `8 × 4 = 32` / `8 × 8 = 64` | Unexecuted projection (Unix supported) | ~10k–25k steps/s (depends on x86_64 JIT-on stability) |
| **Linux Cloud (32–64 vCPU, 64 GiB)** | `32 × 4 = 128` / `64 × 4 = 256` | Unexecuted projection (Unix supported) | ~40k–120k steps/s |
| **Native Windows (`RTX 3070`)** | N/A | **Unsupported (`c_abi.rs` Unix-only)** | Real-Lua `MpSimPool` rejects non-Unix hosts; any WSL2 Linux-on-Windows workflow is unverified until exercised |

---

### Pillar 4: Viewer Visibility (`dst-viewer`) for Operator Acceptance (**LANDED** in `da22cca`, `76ecb12`, `3230810`, `b9bca1f`, `13cde91`)

All 4 tiers of visibility upgrades landed without breaking `REPLAY_VERSION == 2`:
1. **Coordinate/Facing & KTEX Ground Tiles (T1 — LANDED):** Unified `+Z` = UP, fixed native DST `rot_deg` `(cos θ, -sin θ)` forward vector, wired `CanvasPattern` KTEX ground textures (both static terrain and cumulative `tile_deltas` terraforming), fixed `TILE_COLORS`, added chasm rims, web cross-hatch, and `optTopology` polygons.
2. **Tier-0 `DSTRPL01` v2 Population (T2 — LANDED):** Populated `static_{obstacles,lights,webs}`, `PlayerSnap.{temperature,moisture,vis_radius,flags,inventory[3+15+14] with real pct,tags}`, `EntitySnap.{flags(TARGETING/BURNING/CAN_SEE/HAZARD/LOOT),slot,tags}`, `ReplayFrame.{rl_step}`, `RpcDelivered`, and backward-compatible optional JSON metadata (`pass`, `checkpoint_step`, `arena_archetype`, `eval_metrics`, `telemetry_sidecar`).
3. **Rich Entity & Player HUD Parity (T3–T4 — LANDED):** Added family silhouettes, obstacle shapes, hazard glyphs, Legend drawer, dashed crimson `TARGETING` aggro tethers, anim/SG progress arcs, telegraphs, `effect_radius` rings, `#slot` pills, `SIM GROUND TRUTH HP — HIDDEN FROM ACTOR` banner, Temp/Wetness (`p.moisture * 100`) bars, compact 3+15+14 inventory grid, `rec_obs[24]` recipe strip, Charlie countdown bar + vignette, and actor `NV` badge + operator `N` fullbright toggle.
4. **Tier-1 `<stem>.rl.jsonl` Sidecar + Hardened `--dir` Gallery (T5–T6 — LANDED):** Auto-discovers bounded `<stem>.rl.jsonl` (64 MiB / 256 KiB line / 100k step caps) serving `/api/telemetry_summary` and merging `rl_telemetry` into `/api/frame` (8-way move compass, 9-verb mask chips, `arg1`/`arg2` target beams, `clr8`/`light8`/`web8` rays, `34.0u` vision ring, Lag-Comp-OFF `pending_rpcs`, sparkline). Hardened `--dir` gallery enforces loopback `Host`, same-origin `Origin` on `POST /api/select`, 16 MiB asset caps, CSP header, symlink/traversal rejection, `[`/`]` Event Jumps, `16x` speed, trails, and Split Diff hover + delta strip.

---

## 4. Operator Preferences, Invariants & Acceptance Rules

- **Lag Compensation OFF** always for manual and autonomous play; never enable automatically.
- **No tactical combat software gates:** Learn tactical combat behavior in RL training rather than stacking Lua overrides.
- **Compute policy:** Real-Lua `MpSimPool` workers require a **Unix host** (`crates/dst-rl/src/c_abi.rs` rejects non-Unix hosts): the **WSL2 CUDA target** (i9-9900K 8C/16T + RTX 3070 8 GiB, CUDA BF16 + `--compile`, `pueue` single-GPU queue, `64/64` tests + Truth Gate `6/6` verified) is the active primary training driver; **Mac M5 Max 36G** (MPS BF16 + 16 workers) is used for dev/test/replay review; **Colab A100/L4** is burst compute when available; **native Windows** does not support real-Lua `MpSimPool` workers.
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
| 2026-12-29 | Stage 1–4 `dst-rust-sim` + `sim/native_train/`: 113-prefab hydration, 1-call Lua FFI (`8–13×`), multi-process `MpSimPool` (`13.3k–14.3k` steps/s, `9.38×`), `dst-viewer` visibility/gallery upgrade, real-Lua Wilson Overworld (`Overall [PASS]` at 45s horizon) & Caves v2 (`13/16` held-out wins, `0` deaths, `Overall [FAIL]` due to `[UNRATED]` `cv_*` tiers) models + 13 Steam-anim `val.bin` replays | `47515a1`..`205a634`, `.local/native_train/{overworld_reallua_v1,caves_reallua_v2,operator_replays}` |
| 2026-12-30 | Stage 5 `dst_native_v1.1` realistic curriculum (`52` scenarios, `122` prefabs, `obs[2346]`, `TargetMobs`, zero-cheat Risk Advisor + `dst-viewer` HUD/sparkline, `dst_pool_step_damage_ptr`, `grad_accum_steps`, CUDA pinned H2D, 5-round Codex CLI review `PASS` `20/20`, WSL2 CUDA target verified) | `f5c2552`..`d31b4af`, `dst-rl 130/130`, `dst-viewer 39/39`, Python `61/61`, Truth Gate `6/6` |
| 2026-12-30 | Stage 6 WSL2 CUDA target live Stage A training (`ow_v1_1_stage_a`, `d=192, L=3, gru=256`, completed `4.00M` at `1,058.6 sps`, `82.1%` `val.bin`), T1–T3 spider dens + season randomization + night voltgoats, detached conditional entropy (`784f4ab`), `CanBePickedUp` + cosmetic `CLIENT_RPC` fixes, CUDA-Graph rollout + compiled PPO trunks + Section 1.5 T1–T2 CPU/eval speedups (`19.36s` `val.bin`), and `train_monitor` MLflow 3.x hybrid hub | `0a460f7`..`6dd0d5c`, `1518937`..`c51117c`, `2643826`..`6dd0d5c` |
| 2026-12-30 | Stage 7 `dst_native_v1.2` (`schema_version = 3`, `obs[2347]`, `wilson_torch_7` Torch Toss + portable-light recovery gate), `train_monitor` dropdowns/playback/MLflow link fixes, `explode_small*` Slurtle aliases, wormlight/debuff/pin warm-reset respawn, hot-spawned mobs (`make_hot`) + `spore_moon`/`sporecloud` hazard & viewer cues, WSL2 CUDA target `pueue` queue (`cv_v1_2_stage_a` `100.0%` val win, `cv_v1_2_full` active), and `README.md` overhaul + screenshots | `14b0e45`..`39ebb6a`, `dst-rl 96/96 + 27/27 + 17/17`, `dst-sim 6/6`, Codex R1–R2 `PASS` |

**Key Reference Documents:**
- [docs/TRAINING_CURRICULUM_AND_POLICY_SPEC.md](TRAINING_CURRICULUM_AND_POLICY_SPEC.md) — Approved `dst_native_v1.1+` realistic combat curriculum, `T0–T4` kit tiers, Risk Advisor spec, and compute plan.
- [sim/dst-rust-sim/docs/RL_NATIVE_V1_SPEC.md](../sim/dst-rust-sim/docs/RL_NATIVE_V1_SPEC.md) — Locked `dst_native_v1.2` contract (`schema_version = 3`, `obs[2347]`), `wilson_torch_7` Torch Toss, C-ABI (`dst_pool_outcomes_ptr`, `dst_pool_step_damage_ptr`), migration tables, live client spec, PyTorch reference.
- [sim/dst-rust-sim/docs/research/ARCHITECTURE_SPEC.md](../sim/dst-rust-sim/docs/research/ARCHITECTURE_SPEC.md) & [LIVE_DST_MEASUREMENTS.md](../sim/dst-rust-sim/docs/research/LIVE_DST_MEASUREMENTS.md) — Crate boundaries & authoritative Build `768999` server measurements.
- [sim/dst-rust-sim/docs/FINDINGS.md](../sim/dst-rust-sim/docs/FINDINGS.md), [ARCHITECTURE.md](../sim/dst-rust-sim/docs/ARCHITECTURE.md), [VALIDATION.md](../sim/dst-rust-sim/docs/VALIDATION.md), [RUNTIME_PLAN.md](../sim/dst-rust-sim/docs/RUNTIME_PLAN.md).
- [docs/MAP_UNET.md](MAP_UNET.md) — MapUNet v3 architecture, taxonomy, and inference service.
