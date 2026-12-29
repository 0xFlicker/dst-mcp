# Fresh-context handoff: DST MCP

## Pure MapUNet v3 Cutover, Pilot #1 Fixes & Transition to `dst_native_v1` (December 29, 2026)

### Pure MapUNet v3 Cutover Landed (`9a7db86`)
- **Both MapUNet v3 checkpoints pulled locally (`format_version = 3`, `taxonomy_hash = f45853067b132027`, `pad_size = 512`, ignored under `.local/map_model/v3/`):**
  - `surface_unet_v3.pt` (`39,087,121` B, SHA-256 `65246a7be87653c4c664299b96c3add85577f86acdfee874aeb52f683f9d433d`, ep 29, `val_loss = 0.5133`, `22B + 34P`): held-out 50-map travel benchmark improved discovery across all new Surface targets (`poi_pigking` `36/50` vs `12/50`, `poi_gold_rock` `50/50` `+19.7%` saved, `poi_pighouse` `49/50` `+22.9%` saved, `poi_livingtree` `38/44` vs `17/44`, `poi_junkyard` `41/50` vs `14/50`, `poi_terrarium` `37/50` vs `12/50`, `poi_mandrake` `39/50` vs `15/50`).
  - `caves_unet_v3.pt` (`39,067,715` B, SHA-256 `bb74be580d6b1d4770d70dd59f039dcc15ec9d06032b05513bc0000af8df5c2d`, ep 30, `val_loss = 0.5701`, `21B + 21P`, `10.5×` `poi_labyrinth_gateway`, `10×` `poi_ancient_guardian`, `+51.5%` saved on `poi_ancient_altar`).
- **Pure v3 cutover (`9a7db86`, zero v2/v3 hybrid fallbacks):** Upgraded `map_model/serve.py`, `map_model/v3/{taxonomy,train}.py`, `src/{oracle,map-predictor,tools}.mjs`, and `mod/scripts/dst_mcp/ui_map_oracle.lua` (`0` new `modmain.lua` locals) to serve pure MapUNet v3 exclusively, removed the obsolete `livingtree -> biome_forest` proxy, strictly zeroed `DERIVED_ONLY_POIS` (`poi_labyrinth_gateway`) on input, preserved `3e70266`'s `if (!oracleOverlay)` `map_guidance` guard, and exposed the full v3 Surface (`56`) and Caves (`42`) channel/alias sets.
- **Verification & deployment:** Python map tests (`27/27` PASS), Node `npm test` (`758/760` PASS, 2 expected macOS symlink skips on Windows), standalone Workshop bundle (`node scripts/build-workshop.mjs`, `22` files, `1,846.6 KB` zipped, audit PASS), Steam mod reinstalled (`node scripts/install-mod.mjs`), and isolated RTX 3070 CUDA loopback smoke test (`127.0.0.1:8769`, stopped cleanly) verified `loaded_shards = ["caves", "surface"]`, `format_version = 3`, Surface 16-target `/predict` (`328 ms`), Caves 12-target `/predict` (`203 ms`), and warm single-target `poi_livingtree` / `poi_labyrinth_gateway` (`125 ms`). Note: `scripts/map-download.mjs` still targets HF v2 filenames until v3 checkpoints are published to HF; restart `src/server.mjs` before the next live session so it spawns the pure-v3 `:8768` server.
- **Live trials cleanly closed:** Dedicated `Master` + `Caves` servers were saved and stopped cleanly (`Attempt-26b`, snapshot `17`, 0 deaths, private telemetry preserved in `.local/human-demos/`), `dontstarve_steam_x64.exe` and the stale v2 `map_model.serve` (`:8768`) were shut down to release RTX 3070 VRAM for upcoming training.
- **Combat RL status:** Paused legacy `combat_v2` `rev 16` training (left unmerged so `main` stays 100% runnable with live `r8` combat weights + pure MapUNet v3) while the operator finalizes the native verb-set redesign (`docs/RL_NATIVE_V1_SPEC.md`, untracked WIP) and full-game DST Rust simulator.

### Operational & Infrastructure Fixes Landed (Adapter `0.29.0`)
- **Nightmare creature differentiation (`da15b96`, `78d3061`):** Separated passive sanity hallucinations (`HostileToPlayerTest(player) == false`, ignored) from hostile sanity & Ruins shadows in `check_ambush()` (`12.5u`), extended `defend_only` across shadow teleports (`22u` + `1.5s` teleport grace), and added temporary `eval_shadow_retarget()` (to be removed once learned natively by `combat_caves`). Live-verified on Attempt-26b (`11` shadow kills, `0` post-teleport stalls).
- **`map_guidance` fix (`3e70266`):** Fixed `src/map-predictor.mjs` so HUD `oracleOverlay: true` refreshes never overwrite `dst_observe`'s `map_guidance` (`poi_archive_poi` bug).
- **Carrot & food prep (`3e70266`, `config/guardian-opening.json`, `src/orders.mjs`, `src/survival.mjs`):** Raised `carrot` standing order to `40` (and removed `livinglog: 3` from Wilson's opening config), widened safe on-screen carrot pickup (`<= 16u`, detour `<= 12u`, `<= 12u` on passing legs while `< 35` held) so fresh Wilson runs descend into Caves with `25+` carrots. Note: watch Wilson's `beard_sack_2 -> beard_sack_3` growth transition so stowed `smallmeat` doesn't remain exposed in main inventory near Bunnymen; keep using `transmute_smallmeat` (`3 meat -> 6 fresh smallmeat`) and `transmute_meat` (`6 smallmeat -> 2 fresh meat`) to refresh Ham Bat meat.

### Combat RL & AG RL Training Backlog (Fix in Model Training — Avoid Stacking Software Gates)

Operator preference: **avoid adding heuristic software gates for tactical combat decisions** (such as gating `PLAY_PANFLUTE` or overriding movement vectors on top of the policy); fix these properly in the next RL training cycle and remove temporary Lua combat overrides once learned natively.

1. **General / Caves Combat RL (`combat_v2`, `SIM_SEMANTICS_REV = 16+`):**
   - **Post-teleport shadow combat (`crawlinghorror`, `terrorbeak`, `crawlingnightmare`, `nightmarebeak`, `ruinsnightmare`):** Eliminate post-teleport retargeting hesitation (4–6s wandering away), fix running straight through `atk_pre` for 4–9 frames after teleport (`12/44` hits in Attempt-26b), and learn to take the immediate free hit when a hostile shadow teleports nearby before windup (allowing removal of `eval_shadow_retarget()`).
   - **Pan Flute charge economy & cast mechanics (Run 3 + Attempt-26b `f=13904`):** Add finite-charge opportunity cost & last-charge reserve discipline so the model never burns a flute charge on 1 lone non-threatening mob at healthy HP; model true `15 Hz` startup RTT (preventing `DirectWalking` self-cancellation) and close-range hitstun interruption (Run 3 `0:57:53`: 3 cancelled attempts at `1.3–4.7u`), rewarding *spacing -> confirmed 0.1 decrement + slept -> safe disengage* rather than raw `PLAY` requests.
   - **Cave chasms / void terrain:** Add impassable cave chasm geometry to `sim/dst-combat-sim` (`rays16` / mob reachability) so policies learn not to swing melee or panic-flute at unreachable mobs stranded across a void.
   - **Live cave-survival skills currently assisted by Lua guards (Attempts 18–23):** Native `dropperweb` avoidance (no chasing across or dropping lanterns onto webs), Slurper head-latch strip + spare helmet re-equip + knocked-off helmet recovery, dark-escape light discipline (never flee unlit, don't treat `< 15%` torch stubs as spares for `TOSS_TORCH`, don't self-cancel `CRAFT_TORCH` `build_pre`), mid-fight quick-heal spacing (`> 5.2u` out of melee stunlock), and tentacle avoidance (`tentacle` / `bigshadowtentacle`).
   - **Moggles (`molehat`) & Magiluminescence (`yellowamulet`) (Milestone 2 / Runs 2–3):** Mid-fight `molehat <-> footballhat` swaps, Moggles fuel awareness, and protecting `yellowamulet` alongside head armor.
   - **Carryover `r8` / Surface gaps:** `beefalo_pair` with Axe (real `6.0` vs `7.0 u/s` herd split / swing-sync), `s2_tallbird_night` carried-lantern recovery (`33%` in `r8`), `s3_depthworm_wave_2` (`43.8%` Caves waves), `s1_ruinsnightmare`, and stale-weapon (`< 50%` Ham Bat) `CRAFT_WEAPON`.
2. **Ancient Guardian Specialist RL (`ag_rl`, `rev 15+`):**
   - **Multi-threat overlap & Pan Flute (Run 1):** Encode interrupting Ruins mobs (`rook_nightmare`, `bishop_nightmare`, `knight_nightmare`, `monkey_nightmare`) + `PLAY_PANFLUTE` / disengage behavior (or keep cleanly decoupled via the native overlap handoff).
   - **Moggles & Magiluminescence (Runs 2–3):** Model mid-fight `molehat <-> footballhat` swaps (Run 2 did 10 during AG) and `yellowamulet` speed/light (Run 3).
   - **Phase 2 `stun_pst` exit spacing (`ag-rev14-live-0250-try1`):** Tighten Phase 2 stun-exit disengagement margin (all 5 fatal hits in the first live `rev 14` run were P2 `stun_pst` exit `gore`/`bite` swings at `3.5–4.2u` after 0 hits across all of Phase 1).
   - **Stale weapon margin:** Improve mid/low-freshness Ham Bat play (`StaleHambat` `12%` vs `FreshHambat` `56%` / `ThuleciteFull` `96%`).

---

## Next session · plan the first autonomous Wilson expedition series

Planning handoff only, based on `aea4da7` and adapter 0.28.1. No expedition implementation, new training or automated survival trial in this update. Read the repository instructions and [MapUNet notes](MAP_UNET.md) first. Three human demonstrations are enough to start. The immediate milestone is a fresh Wilson reaching the Ruins equipped and without intervention. Keep going toward Ancient Guardian (AG) when viable. The operator wants repeatable sub-day-10 kills eventually. Day 6 is a human benchmark.

### Evidence to preserve

The three December 28 OBS runs correspond in chronological order to the three timestamped human expedition pairs in ignored `.local/human-demos/`. Keep recordings, traces, transcripts, accounts and saves private. Align each video with its own spoken sync and marker. Join by run, session and sequence. Keep failed branches and label restored attempts separately. The following are human results, including the operator's account of manual control in run 1.

| Run | Result | Examples worth reviewing |
| --- | --- | --- |
| 1 | Day 7.96, one rollback | Two bishops with an unused pan flute, then a rook interrupting AG. Brief cancelled automation activations predate the human guard. Inspect those windows before imitation. Evergreen discovery through a wormhole motivated multiple forest leads. |
| 2 | Day 6.34, no rollback, 39,775 human frames | Two moleworms on day 2 about 24 seconds apart, cave entry day 3, underground Alchemy Engine and Moggles day 4, AG seen day 5. Backtracked from red mushrooms and combined station predictions with terrain. Swapped helmet and Moggles. No living logs. |
| 3 | Day 9.53, two day-7 rollbacks, 68,964 human frames | Gold delays, two brief cave visits before committing, Moggles and Magiluminescence, three apparent Ruins regions. Unarmored bishop hit at OBS 54:57 (134 to 74 HP), then monkey death during the next rollback countdown. AG sighted 1:12:39, killed 1:18:36. Star Caller's Staff in inventory at 1:19:19. No living logs. |

Runs 2 and 3 had no detected internal sequence gaps. The later captures supersede the initial surface-only check below for human cave travel and multi-enemy observations. They do not establish autonomous acceptance. The first two runs took about 6:58 and 6:48 respectively from first visible AG to death. Most elapsed-time variation came before contact, with rollback time a confounder. Avoid attributing the entire difference to Moggles.

Run 3 had six confirmed flute charge decreases across attempts, including clockworks and monkeys. Three further PLAY requests near the monkey death lacked a confirmed decrease. Separate request, successful use and safe escape. Around 1:18:08 HP fell from 109 to 41 near many shadow tentacles. Walking requests and hit animations continued. Window focus loss was suspected and remains unverified. Keep this interval separate from clean combat examples.

### Map audit and experiments to design before retraining

1. **Find the Ruins, then find the way through.** Start with the operator's Ancient Pseudoscience Station proxy (`poi_ancient_altar`, including broken stations). Compare it with broad Ruins and Labyrinth guidance. In [the HUD](../mod/scripts/dst_mcp/ui_map_oracle.lua), “Miniboss Arena” is specifically `poi_ancient_guardian`. [The taxonomy](../map_model/taxonomy.py) uses minotaur, spawner and chest for that channel. `biome_labyrinth` already labels TheLabyrinth. Fuelweaver's `biome_atrium` labels AtriumMaze separately. Check the HUD's BRICK terrain shortcut for premature discovery.
2. **Test entrances as a navigation aid.** Run 3's AG approach lacked the usual four-column gateway according to the operator's map review. Three apparent regions need not mean three independent entrances. Verify connectivity and frequency in generated worlds. Treat columns as positive evidence only. Compare existing targets against reachable approaches into the labyrinth derived from passable connections, including indirect routes. Train an additional target only if it improves discovery on unseen worlds. Track explored branches, reduce confidence after fruitless coverage and retain untested side paths. At 1:08:01 the top AG peak was still about 361 world units away and at 1:10:29 about 949 away. These are straight-line errors, not travel costs.
3. **Decide where to explore next.** Audit [the existing planner](../map_model/frontier_planner.py), `ranked_frontiers` and their consumers before adding another model. It already scores reachable fog edges using predicted mass and geodesic travel cost. Compare a high-probability pin, current ranking and a policy estimating which reachable edge will reveal a useful connection or target soonest. Include return travel, hazard exposure, lighting and the benefit of ruling out a branch. Record alternative edges and why one won. Replay the three observed routes for diagnostics. Evaluate alternative paths separately on held-out seeds with equal exploration budgets, measuring discovery rate, travel time, backtracking and damage in live trials.
4. **Check target coverage.** `poi_toadstool` already labels `toadstool_cap`. Verify whether generated labels cover all three spawn sites and whether finding one leaves predictions for the other two. Measure per-site recall. Existing surface targets include Moonstone (`poi_moonbase`), Pig Village, broad forest and Lunar Island. Living Tree currently uses forest habitat plus observed tree pins. Audit distinct labels for living trees/log sources, Moonstone forest, Mandrake forest, spider forest and the Pig Village woods with mini swamp (distinct from Pig King). Check Scrappy Werepig arena and Terrarium against each forest type. Verify co-occurrence in worldgen before making rules.
5. **Ocean research is exploratory.** Evaluate Lunar Island's coastline cues, Crab King, Pearl's island, Moon Quay, ice island and mangroves. Check spawn availability and test against spatial priors on unseen seeds. Random placement is an open question. Prefer honest uncertainty when revealed terrain has no predictive value.

### Expedition decisions to preserve

- Budget gold against remaining crafts, including the Alchemy Engine. Track food, armor durability, remaining light and emergency torch materials. Reassess before descent and after detours. Favor two convenient moleworms and a Glow Berry for Moggles. Keep helmet swaps and independent light available. Magiluminescence is opportunistic.
- Avoid delaying Wilson's descent for living logs. Reassess after the AG chest for Star Caller's Staff if missing, optional Thulecite Clubs and character-specific needs. The operator's route allows Wilson to skip the Moonstone event. Other characters may need a Deconstruction Staff for that route. Preserve access to Ruins crafting for Ancient Fuelweaver and Celestial Champion progression. The post-AG miniboss order still needs a separate discussion.
- Near AG favor committing to a viable attempt over abandoning it for marginal supplies. Disengage early from overlapping threats, verify the flute effect and resume the route. Test rook interference, multiple bishops, shadow monkeys, tentacle overlap and gear changes separately. Do not assume seasonal pig events are active. Account for Deerclops if the run reaches winter.

### Prepare the automated series

1. Inventory the existing MCP commands, native survival and combat ownership, map selection, failure recording and recovery paths. Break gaps into independently testable milestones. Extract cohesive Lua responsibilities from `modmain.lua` where work overlaps. Keep the standalone Workshop build working.
2. Use an LLM through MCP for high-level choices and existing client controllers for time-sensitive actions. Plan bot-labelled decision records with observed state, goal, feasible alternatives, chosen action, brief rationale, expected outcome and actual receipt. Include failures, interruptions, retries and control changes. Keep hidden world data strictly in offline evaluation. Consider a smaller decision model only after many varied trials, with whole worlds held out.
3. Start with one instrumented fresh-world pilot, review the first blocker, then expand to a fixed baseline cohort and separate unseen worlds. Record revision, installed adapter, model versions, local changes and trial identity. Use normal progression, owned isolated worlds, Lag Compensation OFF, actual Steam and MCP, manual takeover and safe shutdown per repository instructions. Keep controlled setups separate. Archive failures before authorized rollback and report uninterrupted and assisted outcomes separately.
4. Score surface readiness, committed cave entry, first Ruins evidence, labyrinth access, AG contact, kill and chest inspection separately. Track game day and elapsed time, gold delays, food/light crises, damage, detours, stalls and interventions. Confirm outcomes from client evidence. Review failures before scaling the batch.

## Adapter 0.28.1 · connected Map Oracle and expedition capture (December 28, 2026)

Implementation 886625fab4d2c0285ae359fdcfccd64fb1b81dc1 on main. Both full v2 checkpoints are installed locally. Use [the recording instructions](../README.md#record-a-human-expedition-with-obs). The bridge manages the local model server. N shows a hidden overlay. HD indicates a full-model result. Living Tree uses Evergreen habitat and labels confirmed sightings separately.

Windows live check used base 5cbbfd1 with the implementation changes above, before the final bridge stop-gap accounting and duplicate frame guard. Bridge build SHA-256 9cda2aeea79cdc0acc8f950ac2e75cb4c147adc980492f545cebd6dada5e569b. All 20 installed adapter files matched. In an isolated arena the Steam client joined via MCP, displayed HD Evergreen pins and heat and recorded 1,300 bot-labelled verification frames at 15 Hz with zero detected gaps. Both models loaded on CUDA. The overlay setting was restored, server stopped cleanly, terminal saves archived and prepared baseline hash verified. The test bridge is stopped.

Offline replay of the first human expedition flagged one possible rollback from day 7 to day 6 and produced five separated Evergreen leads at 18m54s. The operator reports a human Guardian kill after the rollback. Live cave travel, tree sightings, actual inventory transfers, multi-enemy combat and stop-time gap reconciliation remain to verify on the next run. Full Node suite passed 722 with two skips. Subsequent focused tests passed 14 plus one Python overlay test.

## Adapter 0.28.0 · expedition recorder and post-combat lantern recovery (December 28, 2026)

Implementation `3b7d05f` on main. [Human run and OBS instructions](../README.md#record-a-human-expedition-with-obs). The operator reports two manual day-10 Guardian kills following day-8 arrivals. These are human benchmarks. The recorder leaves OBS and gameplay under operator control.

- Live Windows Steam, Lag Compensation OFF, owned controlled `rl-ab-02` arena. Both trials used base `7eaa99b851843f5d56c6fad002f14b78f7377385` with uncommitted 0.28.0 edits. The first install had the new control-module hold, recorder and 24-unit radius only. Night tallbird hambat try 4 killed the target but left a visible lantern 13.66 units away and finished at 90 HP. The second install added targeted native pickup of Wilson’s dropped lantern during the bounded hold. Try 5 killed the target at 150/150 HP with zero hits. The lantern was 13.11 units away on the first mob-free frame. The client subsequently reported a carried lantern and inventory count one. Both terminal saves were archived and the prepared baseline was restored and hash-verified. Installed client files matched the committed mod. No weight changes.
- Passive expedition test during the first arena join used source bot. The real MCP client captured frontend, loading and in-game surface transitions, 212 frames, 27 samples, 103 terrain records and a marker. The bridge subsequently gained generic RPC argument removal and a simplified recording guard. The CLI and updated bridge passed an isolated loopback fixture spanning surface and caves. A live cave transfer, full-length human run and OBS alignment remain pending. Keep all traces and recordings private.
- Full suite 722 passed, zero failed, two Windows symlink skips. Installed DST Lua tests ran. After the bridge cleanup and added partial-batch assertions, focused recorder, bridge identity and MCP checks passed. Standalone Workshop rebuild passed its audit. Recording is development-only.
- Recording task scheduling, buffering and upload now live in `mod/scripts/dst_mcp/recorder.lua`. Post-clear loot and lantern eligibility live in `control.lua`. The shared frame builders and native dispatch remain in `modmain.lua`. Future expedition planning should keep living logs optional for Wilson and commit near the Guardian.

## Adapter `0.27.0` (`2bc07c4`, `rev 15` `r8` Dual-Shard Promotion): Real `6.0 u/s` Beefalo-Pair & Dropped-Lantern Recovery Parity (`CORE53 = 83.78%`, `herds = 50.0%` [`78/104` Pairs], Caves `ALL42 = 85.07%` w/ `93%` Lantern Recovery) + `9/11` Live Surface Re-Test Wins (December 28, 2026)

**Promoted `SIM_SEMANTICS_REV = 15` (`194cca4`, `5ea60df`, `OBS_DIM = 965`, `NUM_SPECIES = 43`, `OBS_SCHEMA_HASH = 0xa80246017155474f`, `ENGINE_FINGERPRINT = 0xefc7d59bdea84cfa`) `r8` dual-shard weights and client parity into Adapter `0.27.0` (`2bc07c4`), closing both `0.26.0` sim-to-real gaps (`43/44` real `6.0 u/s` base-speed Beefalo pairs w/ `SGBeefalo` `graze`/`bellow` idle-locks, canonical carried-lantern `s2_tallbird_night`, `rev 15` `ground_lantern` win-gating + `V_PICKUP_LANTERN` `inv_free_slots > 0` gate, and `modmain.lua` post-clear `dropped_lantern_id` `loot_hold`). Both `r8` shards cleared `@behavior-checker`, `100/100` DST Build `768999` Lua 5.1.4 VM exact argmax parity (`0.000000 KB/step` GC), and One-Shot Locked `test.bin` (`combat_surface_r8` `n=1,060`: `CORE53 = 83.78% [+0.21 pp, 4.25h -0.23h]`, `herds = 50.00% [+5.77 pp]` with **`78/104 = 75.0%`** real `6.0 u/s` Beefalo pairs, `escape = 50.00% [+5.13 pp]`, `Standoff = 32/32`; `combat_caves_r8` `n=864`: `ALL42 = 85.07% [4.38h -0.13h, D=8.9% -0.7 pp]` under strict dropped-lantern recovery gating with **`637/682 = 93%` pickup-to-drop recovery** vs `r7`'s `17%` and `herds = 86.54% [+13.5 pp]`), rebuilt the standalone `Constant Mind` Workshop bundle (`18` files, `1,829.8 KB` zipped, audit PASS), and verified `721 PASS / 0 FAIL / 2 SKIP` in `npm test` + `17/17` Steam `mods/dst_mcp` SHA-256 parity. Live Windows Steam Build `768999` re-testing of Adapter `0.27.0` (`2bc07c4`, Lag Compensation OFF, zero external Python servers, `0` `client_log.txt` errors, `0` in-game `>100 ms` hitches) scored `9 / 11` Surface wins (`9 / 9 = 100%` on all non-`beefalo_pair[axe]` trials including THREE `0`-hit wins: `tallbird[hambat]`, `killerbee_swarm[hambat]`, and `lightninggoat_charged_night[hambat]` with live `0.27.0` post-clear `loot_hold` + `PICKUP_LANTERN` -> `dropped_light=[]`; massive `beefalo_pair[hambat]` jump to `2/2` `123 HP / 4h / 80.8s`; and the first-ever live `beefalo_pair[axe]` clean split & solo kill [`1,007` solo frames, `140/150 HP`, `1h`] on try #1 before the harness's 25s/`150u` walk-back window fell short of Beefalo #2 `186.1u` away; try #2 `0/2` death; `tallbird_night[hambat]` won `130 HP / 2h` with its lantern at `13.37u` — just `1.37u` past `modmain.lua`'s `12.0u` `loot_hold` cap). Live multi-mob Caves shard combat trials (`combat_caves_weights.lua` `7781c8a5...`) and AG `rev 14` Phase 2 kill follow-up remain pending.**

### Exact Verified State (`main`, local-only ahead of `origin/main` — NOT Pushed)

- **Key Commits (`bcecf0e..HEAD`):**
  - `194cca4` / `5ea60df`: **`SIM_SEMANTICS_REV = 15` (`OBS_SCHEMA_HASH = 0xa80246017155474f`, `ENGINE_FINGERPRINT = 0xefc7d59bdea84cfa`)** — real `6.0 u/s` base-speed `43/44` Beefalo pairs w/ `SGBeefalo` `graze`/`bellow` idle-locks, strict `rev 15` `ground_lantern` win-gating (`<= 24u`, `!in_fire_danger`, `inv_free_slots > 0`) + `V_PICKUP_LANTERN` `inv_free_slots > 0` mask gate, canonical carried-lantern `80 s2_tallbird_night`, and upgraded `baseline.rs` + Python training/eval parity.
  - `2bc07c4`: **Adapter `0.27.0` Promotion:**
    - Promoted `combat_surface_r8` (`champion_r8_soup.pt` = `0.45*r8_v5_it055 + 0.35*r7 + 0.20*r8_it070`, `weights_sha256 = f783c7be6b8a...`) and `combat_caves_r8` (`champion.pt` = `m_30v5_35v720_35v724`, `weights_sha256 = 7781c8a59083...`) into `mod/scripts/dst_mcp/combat_{surface,caves}_weights.lua`.
    - Updated `mod/scripts/dst_mcp/combat_lua_runtime.lua` (`EXPECTED_ENGINE_FINGERPRINT = "0xefc7d59bdea84cfa"`, `V_PICKUP_LANTERN` `inv_free_slots > 0` gate).
    - Updated `mod/modmain.lua` & `mod/modinfo.lua` to `0.27.0` (`0` new top-level locals: `154`), adding `dropped_lantern_id` post-clear `loot_hold` (holds up to `6.0s` / `15.0s` cap when Wilson's recoverable dropped lantern is visible within `12.0u`, `!in_fire_danger`, `free_slots > 0`, releasing immediately on pickup without falsely holding for unrelated spare camp lanterns).
    - Pinned `r8` SHA-256 locks in `test/combat-trial.test.mjs`, added `Adapter 0.27.0` sandbox regression tests in `test/combat-rl.test.mjs`, rebuilt Workshop bundle, and installed into Steam `mods/dst_mcp`.
- **Installed Adapter `0.27.0` SHA-256 Locks (Repo == Installed Steam `mods/dst_mcp`, `17/17` MATCH, Lag Compensation OFF):**
  - `mod/modmain.lua`: `2be004fd26b3070513e53fc116a6ed3fb5b6d64518b247b1f9488039305c5607`
  - `mod/modinfo.lua`: `508548217df86edc57dacd4e90d7c17bfcc195c0ed7cbf48572f301dce2d7da7`
  - `mod/scripts/dst_mcp/control.lua`: `42ad3d105842ab0ea2b425ca7d03435558ee0475a359f4dbb889581134cef425`
  - `mod/scripts/dst_mcp/combat_lua_runtime.lua`: `c542b05ec5311aee3e315df32df0762d6b7576c2a611a18028e439625726ed3b`
  - `mod/scripts/dst_mcp/combat_surface_weights.lua`: `77e82e78ba5a3e34de9a41ebeaf00084f226a291d3527befce337d1d2e9ae8a4` (`weights_sha256 = f783c7be6b8a688b372df346fccf9e8b3df5ebb14ae6d3fcd976f02eb6c28c77`, `271,311` params)
  - `mod/scripts/dst_mcp/combat_caves_weights.lua`: `b49f719ecdcd7f0db4fc989a9dd4a91561e79737a02ed9527df838347859ca3a` (`weights_sha256 = 7781c8a59083b8499e4444515e9c76359409e65c4ccd830658acdf9ba18045b0`, `271,311` params)
  - `mod/scripts/dst_mcp/ag_lua_runtime.lua`: `a2a4732b5292d8b2728682aa999ef5c8edacb6ee84f6d5820386d01beb99356c`
  - `mod/scripts/dst_mcp/ag_lua_weights.lua`: `315b91f9dec6188074b22341caa8b4006f8c9bc2c09b5fe7d41ea79fd07100c6` (`weights_sha256 = 825e6be2f665e06b0ff24ef50fa12c2265ff0427cc5735e3915da88132cf646a`)
  - `mod/scripts/dst_mcp/map_unet_client.lua`: `ec60256117d336c8de60ef5e58361332af570507cbf2f30f010e7e26c8b1328b`
- **Standalone Steam Workshop Bundle (`node scripts/build-workshop.mjs`, `.local/workshop/constant_mind/`):**
  - **PASS:** `18` files, `3,258.2 KB` raw / **`1,829.8 KB` zipped**, `21` MCP blocks stripped, `hasCompiledIcon = true` (KTEX `modicon.tex`), `0 QueryServer / 0 127.0.0.1 / 0 MCP ports / 0 Hz/AG jargon`.
- **Automated Verification:**
  - Node + installed-game Lua (`npm test`): **721 PASS / 0 FAIL / 2 SKIP** (expected Darwin symlink skips).
  - Python `sim/combat_train/test_lua_student.py` (`rev 15`): **11/11 PASS / 0 SKIP**.
  - Live DST Build `768999` Lua 5.1.4 VM (`modimport` + real Klei `strict.lua`): **`100/100` move + `100/100` verb exact argmax parity** + **`0.000000 KB/step` GC** + `V_PICKUP_LANTERN` `inv_free_slots > 0` gate PASS on BOTH `r8` shards (`surface`: `max_m=6.39e-6, max_v=5.95e-6, load=615.9 ms, N=3/5/12/19 med 4.42/5.24/8.67/12.87 ms`; `caves`: `max_m=2.21e-6, max_v=4.28e-6, load=533.3 ms, N=3/5/12/19 med 4.45/5.38/8.72/12.58 ms`).

### `r8` (`rev 15`) Dual-Shard One-Shot Locked `test.bin` Proof (`15 Hz @ 100±25 ms`, `fake_int8=True`, `det=True`, `obs=0xa80246017155474f`, `fp=0xefc7d59bdea84cfa`)

- **`combat_surface_r8` (`champion_r8_soup.pt`, `n=1,060`, `sr=16`, `locked_test_surface_r8.json`):**
  - **Overall:** **`CORE53 (n=974) = 83.78% (+0.21 pp vs r7 rev 14) | 4.25h (-0.23h cleaner)`** (`val_gap = -1.98 pp`), **`ALL56 (n=1,060) = 78.40% (4.55h, -0.19h)`**, `D = 10.1% (-1.1 pp)`, `TO = 11.5%`, `action_ok = 100.0%`, `Standoff = 32/32`, `buried_bias = []`, `DROP_L = 22 / PICK_L = 5 / eqT = 135 / eqW = 756`.
  - **Key Gains:** **`herds (156) = 50.00% (+5.77 pp, 8.06h -1.43h)`** — **`s2_beefalo_pair_day (52) = 73.08% (38/52, +15.39 pp, 7.62h -3.19h, 89.8 HP +35.9 HP)`** + **`s2_beefalo_pair_dusk_night (52) = 76.92% (40/52, 8.60h, 81.3 HP)`** = **`78/104 (75.0%)`** unseen real `6.0 u/s` Beefalo-pair runs; **`escape (156) = 50.00% (+5.13 pp, 1.9% D)`** (`uninsulated_goat = 70.5%`, `evade_ruins = 29.5%`).
  - **Watchlist & Caveats:** `s1_firehound = 16/16 (0.12h, 149.2 HP)`, `s1_werepig = 16/16 (4.44h -0.68h)`, `s1_tallbird = 16/16 (1.44h)`, `s1_marotter = 16/16 (1.0h)`, `s1_bishop = 16/16 (0.69h)`, `s2_killerbee_swarm = 9/9 (0.22h, 149.6 HP)`, `s2_clockwork_pair = 9/9 (4.11h)`, `s3_hound_wave_4 = 32/32 (5.91h)`, `s2_marotter_coast_pair = 7/9 (77.8%, +11.1 pp)`; `s2_tallbird_night (9)` under strict `rev 15` carried-lantern kit was `3/9 (33.3%, 7.78h)` (vs `r7` `0/16` canonical), `s2_lightninggoat_charged_night_insulated = 8/9 (88.9%, 2.0h)`, `s3_long_gauntlet_gear_mgmt = 20/32 (62.5%)`.
- **`combat_caves_r8` (`champion.pt`, `n=864`, `sr=16`, `locked_test_caves_r8.json`):**
  - **Overall (under strict `rev 15` dropped-lantern recovery gate where `caves_r7` fell to `71.97%` Val):** **`ALL42 (n=864) = 85.07% (4.38h [-0.13h vs r7 rev 14], D = 8.9% [-0.7 pp], TO = 6.0%, val_gap = -2.05 pp)`**, `action_ok = 100.0%`, `Standoff = 32/32`, `buried_bias = []`.
  - **Out-of-Distribution Lantern Recovery (`864` Test eps):** **`DROP_L = 682 (-25% vs r7)`** with **`PICK_L = 637 (93% pickup-to-drop recovery vs r7's 155/908 = 17%!)`**, `EQ_L = 305`, `DETACH_HEAD = 8`.
  - **Tiers:** `herds (52, bunnyman_pack_meat) = 86.54% (+13.5 pp vs r7)`, `groups (126) = 98.41% (3.31h, 0% D; s2_dark_lantern_fight = 9/9, monkey_pack = 22/22 @ 0.64h)`, `singles (336) = 94.94% (2.22h, 0.6% D; worm/rook_nightmare/bishop_nightmare/slurtles = 16/16)`, `ruins (176) = 82.39% (6.73h)`, `escape (78) = 76.92% (+2.6 pp, 1.76h, 0% D)`, `waves (96) = 43.75% (6.76h)`.

### Controlled Real Windows Steam Live Verification (`2bc07c4` Adapter `0.27.0`, Build `768999`, Lag Compensation OFF, Zero External Python Servers)

- **Adapter `0.27.0` (`2bc07c4`) 11-Trial Surface Re-Test (`rl-ab-02`, `combat_surface_weights.lua` `f783c7be...`, `fp = 0xefc7d59bdea84cfa`, `load_ms = 485.66`, `0` `client_log.txt` errors, `server exit=0, baseline_restored=true`, `0` in-game `>100 ms` hitches [all `4 / 18,846` occurred during initial join before Trial 1]):**
  - **`9 / 11` Wins (`9 / 9 = 100%` on all non-`beefalo_pair[axe]` trials; THREE `0`-hit wins!):**
    - **`tallbird[hambat]`:** **WIN `0`-hit!** (`HP=150/150`, `armor=100%`, `1/1`, `0h/0d`, `41.5s`, `loot=[2x meat]`, `p50=3.85 ms`; improved from `2h` in `0.26.0`)
    - **`killerbee_swarm[hambat]`:** **WIN `0`-hit!** (`HP=150/150`, `armor=100%`, `3/3`, `0h/0d`, `8.1s`, `p50=4.33 ms`)
    - **`lightninggoat_charged_night[hambat]`:** **WIN `0`-hit + LIVE `0.27.0` POST-CLEAR `loot_hold` LANTERN RECOVERY VERIFIED!** (`HP=150/150`, `armor=100%`, `eyebrellahat`, `0` electrocutions, `1/1`, `0h/0d`, `19.4s`, `loot=[2x meat]`, `loot_hold` held `4` post-clear polls after `loot=0`, Wilson walked `2.41u -> 1.27u`, dispatched `LeftClick PICKUP lantern`, exited with **`final_has_lantern=true, dropped_light=[]`**, `p50=4.97 ms`; improved from `1h` in `0.26.0`)
    - **`marotter[axe]`:** **WIN** (`HP=143/150`, `armor=91%`, `1/1`, `1h/7d`, `14.1s`, `loot=[meat]`, `p50=3.85 ms`)
    - **`tallbird_night[hambat]`:** **WIN** (`HP=130/150`, `armor=75%`, `1/1`, `2h/20d`, `27.2s`, `loot=[2x meat]`, `p50=4.29 ms`) — **Forensic Finding:** after picking up `2/2` meat, dropped lantern (`103716`) sat at **`13.37u`**, just **`1.37u` beyond `modmain.lua`'s `12.0u` (`ld2 <= 144.0`) `loot_hold` radius** (vs `rev 15` Rust's `24.0u`), so `loot_hold` released (`dropped_light=1`); easy parity widening to `24.0u` in `0.27.1`.
    - **`werepig[axe]`:** **WIN** (`HP=126/150`, `armor=70%`, `1/1`, `3h/24d`, `37.6s`, `loot=[2x meat, pigskin]`, `p50=4.72 ms`; improved `-2h / +16 HP / -5.7s` vs `0.26.0`)
    - **`beefalo_pair[hambat]`:** **WIN** (`HP=123/150`, `armor=65%`, `2/2`, `4h/27.2d`, `80.8s`, `194` solo frames / `953` pair frames, `loot=[4x meat]`, `p50=6.20 ms`; massive `-7h / +47 HP / -43.6s` vs `0.26.0`!)
    - **`clockwork_pair[hambat]`:** **WIN** (`HP=122/150`, `armor=64%`, `2/2`, `3h/28d`, `68.6s`, `p50=3.88 ms`)
    - **`hound_wave[hambat]`:** **WIN** (`HP=110/150`, `armor=70%`, `4/4`, `5h/24d` server [`9h/40d` client incl. cold/fire ticks], `34.7s`, `p50=5.31 ms`)
    - **`beefalo_pair[axe]` #1:** **INCOMPLETE (`1/2` split kill!)** (`HP=140/150`, `armor=87%`, `1/2`, `1h/10d`, `84.9s` [`111.7s` w/ search], `186.1u` pull, **`1,007` solo frames / `223` pair frames**, `loot=[4x meat]`, `p50=4.76 ms`) — **first-ever live `beefalo_pair[axe]` clean split & low-damage solo kill!** Exited `targets_lost` with Beefalo #2 dropped back at spawn `186.1u` away (exceeding the test harness's 25s/`150u` walk-back budget).
    - **`beefalo_pair[axe]` #2:** **DEATH (`0/2`)** (`HP=0/150`, `armor=0%`, `0/2`, `13h/153.2d`, `152.1s`, `266.2u` pull, `0` solo frames / `2,264` pair frames, `p50=9.24 ms`).

### Next Steps

1. **Tiny `0.27.1` Client Parity Follow-Up:** Widen `modmain.lua` `dropped_lantern_id` `loot_hold` radius from `12.0u` to `24.0u` (matching `rev 15` `lib.rs:2315`) so `tallbird_night` recovers lanterns `13–24u` away post-clear, and give the `beefalo_pair` live harness enough walk-back time (`45s`) to reacquire a split second Beefalo `185u` back at spawn.
2. **Remaining Live Verification:** Live multi-mob Caves shard combat trials (`combat_caves_weights.lua` `7781c8a5...`) and live Ruins/AG `rev 14` Phase 2 kill follow-up runs.
3. **Post-v1 Roadmap:** Character-Agnostic + Skill-Tree-aware Universal Base (generalizing beyond Wilson's baseline stats/skills across DST survivors).

---

## Adapter `0.26.0` (`a3afdc6`, `r7` Dual-Shard Convergence Promotion): Surface `CORE53 = 83.57% (+6.26 pp)` & Caves `ALL42 = 86.81% (+1.27 pp)` on Locked `test.bin`, `11/13` Live Surface Re-Test Wins & First Live AG `rev 14` Deep-P2 Run (December 28, 2026)

**Promoted `r7` dual-shard `SIM_SEMANTICS_REV = 14` (`OBS_DIM = 965`, `NUM_SPECIES = 43`, `02449df` shaping) weights into Adapter `0.26.0` (`a3afdc6`), beating `r6` on BOTH One-Shot Locked `test.bin` shards (`combat_surface_r7_v2` `n=1,060`: `ALL56 = 78.40% (+6.32 pp)` / `CORE53 = 83.57% (+6.26 pp)` / `herds = 44.23% (+30.77 pp)`; `combat_caves_r7` `n=864`: `ALL42 = 86.81% (+1.27 pp)` / `Hits = 4.51h (-0.28h)` / `PICK_L = 2,429 -> 155 (-15.7×)`) with `100/100` DST Build `768999` Lua 5.1.4 VM exact argmax parity (`0.000000 KB/step` GC), rebuilt the standalone `Constant Mind` Workshop bundle (`18` files, `1,829.5 KB` zipped, audit PASS), and verified `720 PASS / 0 FAIL / 2 SKIP` in `npm test`. Live Windows Steam Build `768999` re-testing of Adapter `0.26.0` (`a3afdc6`, Lag Compensation OFF, zero external Python servers, `0` `client_log.txt` errors) scored `11 / 13` Surface wins (`11 / 11` on all non-`beefalo_pair[axe]` trials including `0`-hit `marotter[axe]`, `0`-hit `marotter[hambat]`, `0`-hit `3/3` `killerbee_swarm`, and `1`-hit `lightninggoat_charged_night`) while surfacing a critical sim-to-real `beefalo_pair` `KeepTarget` chase-drop gap (`0/2` `beefalo_pair[axe]` deaths after `252–260u` pulls with `0` solo frames). Earlier on Adapter `0.25.0`, live Caves dual-shard auto-load (`combat_caves_weights.lua`, `0` errors) and the first live Ruins AG `rev 14` Dense `HardGRU-256` run (`489.6s`, `0` AG hits for `5m55s`, deep Phase 2 at `319.0s`, `137` `stun_hit`s, `10/10` flowers, outcome `wilson_died`) were also verified. Live multi-mob Caves shard combat trials and AG `rev 14` Phase 2 follow-up remain pending.**

### Exact Verified State (`main`, local-only ahead of `origin/main` — NOT Pushed)

- **Key Commits (`56178d0..HEAD`):**
  - `47b5fe5`: Recorded Adapter `0.25.0` initial `4/4` Surface live wins (`0`-hit `marotter`, `killerbee_swarm`, `lightninggoat_charged_night`, `werepig`).
  - `02449df`: **`r7` Policy-Level Shaping + Human-Only Demo Filter** (`sim/combat_train/`) — added `--lantern-loop-pen` (curing `caves_v1`'s lantern loop at the policy level), `--focus-fire-bonus`, and `modes=("human",)` default in `discover_human_demos()` (`54/54` Python/Lua parity PASS, zero ABI change).
  - `a3afdc6`: **Adapter `0.26.0` Promotion** — promoted `combat_surface_r7_v2` (`champion_r7_v2.pt` = `stage_a2_it065`, `weights_sha256 = d06005cedf31...`) and `combat_caves_r7` (`champion.pt` = `ckpt_20m`, `weights_sha256 = 0dde694c496f...`) into `mod/scripts/dst_mcp/combat_{surface,caves}_weights.lua`, bumped `modmain.lua` & `modinfo.lua` to `0.26.0`, pinned both SHA-256 locks in `test/combat-trial.test.mjs`, rebuilt Workshop bundle, and installed into Steam `mods/dst_mcp`.
- **Installed Adapter `0.26.0` SHA-256 Locks (Repo == Installed Steam `mods/dst_mcp`, `combat_lua_weights.lua` Absent, Lag Compensation OFF):**
  - `mod/modmain.lua`: `423c2e5799b07eee761970fb5b1e1c23696c94b20a5ccf7e124044c3fc3b8fb2`
  - `mod/modinfo.lua`: `bb2b56a78b0a26e9f26997b42821c292c5716462966df645c29910e4a1620330`
  - `mod/scripts/dst_mcp/control.lua`: `42ad3d105842ab0ea2b425ca7d03435558ee0475a359f4dbb889581134cef425`
  - `mod/scripts/dst_mcp/combat_lua_runtime.lua`: `167477789cad6c5e6c667c1f1cfd0652be49c73d41c26d5952c084f4a372074c`
  - `mod/scripts/dst_mcp/combat_surface_weights.lua`: `757f8a1858d650c137ad26fe33e19de08948869704450a1b1a4313ef1033dd56` (`weights_sha256 = d06005cedf313c045ded10f719d5bdb6687b6a3ff0e2fae7aa41fedcd53ca4b2`, `271,311` params)
  - `mod/scripts/dst_mcp/combat_caves_weights.lua`: `cd47ba618db99c38bbd71013368de9ba3ce10a5521079047fbe11cda44db708e` (`weights_sha256 = 0dde694c496fce58103d12ef5e65bba96ee76bd00f36a058de017094e80725d8`, `271,311` params)
  - `mod/scripts/dst_mcp/ag_lua_runtime.lua`: `a2a4732b5292d8b2728682aa999ef5c8edacb6ee84f6d5820386d01beb99356c`
  - `mod/scripts/dst_mcp/ag_lua_weights.lua`: `315b91f9dec6188074b22341caa8b4006f8c9bc2c09b5fe7d41ea79fd07100c6` (`weights_sha256 = 825e6be2f665e06b0ff24ef50fa12c2265ff0427cc5735e3915da88132cf646a`)
  - `mod/scripts/dst_mcp/map_unet_client.lua`: `ec60256117d336c8de60ef5e58361332af570507cbf2f30f010e7e26c8b1328b`
- **Standalone Steam Workshop Bundle (`node scripts/build-workshop.mjs`, `.local/workshop/constant_mind/`):**
  - **PASS:** `18` files, `3,256.3 KB` raw / **`1,829.5 KB` zipped**, `21` MCP blocks stripped, `hasCompiledIcon = true` (KTEX `modicon.tex`), `0 QueryServer / 0 127.0.0.1 / 0 MCP ports / 0 Hz/AG jargon`.
- **Automated Verification:**
  - Node + installed-game Lua (`npm test`): **720 PASS / 0 FAIL / 2 SKIP** (expected Darwin symlink skips).
  - Python `sim/combat_train` (`02449df`): **54/54 PASS / 0 SKIP**.
  - Live DST Build `768999` Lua 5.1.4 VM (`modimport` + real Klei `strict.lua`): **`100/100` move + `100/100` verb exact argmax parity** + **`0.000000 KB/step` GC** on BOTH `r7` shards (`caves`: `max_m=1.77e-6, max_v=5.43e-6, load=486.4 ms, N=3/5/12/19 med 4.05/5.12/8.41/11.47 ms`; `surface`: `max_m=4.09e-6, max_v=6.03e-6`, `raw=421.2 KB / zip=293.4 KB`).

### `r7` Dual-Shard One-Shot Locked `test.bin` Proof (`15 Hz @ 100±25 ms`, `fake_int8=True`, `det=True`, `obs=0xa80246017155474f`, `fp=0x9ae4917ec3eddedf`)

- **`combat_surface_r7_v2` (`champion_r7_v2.pt` = `stage_a2_it065`, `n=1,060`, `sr=16`, `locked_test_surface_r7_v2.json`):**
  - **Overall:** **`ALL56 = 78.40% (4.74h)` (`+6.32 pp / -0.58h` vs `r6`) / `CORE53 (n=974) = 83.57% (4.48h)` (`+6.26 pp / -0.51h` vs `r6`)**, `D = 11.2%`, `TO = 10.4%`, `action_ok = 100.0%`, `Standoff = 32/32`, `buried_bias = []`, `DROP_L = 4` (`-2.8×` vs `r6`, `PICK_L = 0`), `EQUIP_TORCH = 138` (`-9.3×`).
  - **Tiers & Watchlist:** `singles (400) = 96.50% (2.00h)` (`s1_firehound = 16/16 100% 0.12h HP=149.2`, `s1_tallbird = 16/16 100% 1.25h`, `s1_marotter = 16/16 100% 0.94h`, `werepig/frankenpig/bishop/lightninggoat` all `16/16`), `groups (198) = 84.34% (4.81h)` (`s2_clockwork_pair = 9/9 100%`, `s2_killerbee_swarm = 9/9 100% 0.56h`, `s2_lightninggoat_charged_night_insulated = 9/9 100%`, `s2_marotter_coast_pair = 6/9`, `s2_tallbird_night = 5/9`), **`herds (156) = 44.23% (+30.77 pp vs r6!)`** (`s2_beefalo_pair_day = 57.69%`, `s2_beefalo_pair_dusk_night = 75.00%`), `waves (128) = 91.41%` (`s3_hound_wave_4 = 32/32 100%`, `s3_long_gauntlet = 24/32 75%`), `ruins (22) = 100.0% (0% D)`, `escape (156) = 44.87%`.
- **`combat_caves_r7` (`champion.pt` = `ckpt_20m`, `n=864`, `sr=16`, `locked_test_caves_r7.json`):**
  - **Overall:** **`ALL42 = 86.81% (750/864, 4.51h)` (`+1.27 pp / -0.28h` vs `r6`, `val_gap = -0.32 pp`)**, `D = 9.6%`, `TO = 3.6%`, `action_ok = 100.0%`, `Standoff = 32/32`, `buried_bias = []`.
  - **Policy-Level Lantern Fix (`864` Test eps):** **`DROP_L = 3,218 -> 908 (-3.5×)`**, **`PICK_L = 2,429 -> 155 (-15.7×)`**, **`EQ_L = 750 -> 101 (-7.4×)`**.
  - **Tiers:** `singles (336) = 97.92% (+2.09 pp, 2.28h)` (`s1_slurtle=100%`, `s1_worm=100% 0.44h`, `s1_rook_nightmare=93.8%`), `groups (126) = 99.21% (3.50h, 0% D)`, `ruins (176) = 88.07% (+3.98 pp, 6.78h)`, `escape (78) = 74.36% (+3.85 pp, 0% D)`, `waves (96) = 46.88% (6.68h)`, `herds (52, bunnyman_pack_meat) = 73.08%`.

### Controlled Real Windows Steam Live Verification (`a3afdc6` Adapter `0.26.0` + Caves/AG `rev 14` Live Proof, Build `768999`, Lag Compensation OFF, Zero External Python Servers)

- **Adapter `0.26.0` (`a3afdc6`) 13-Trial Surface Re-Test (`rl-ab-02`, `combat_surface_weights.lua` `d06005ce...`, `load_ms = 573.02`, `0` `client_log.txt` errors, `server exit=0, baseline_restored=true`, `1 / 24,000` `>100 ms` frame hitches):**
  - **`11 / 13` Wins (`11 / 11 = 100%` on all non-`beefalo_pair[axe]` trials!):**
    - **`marotter[axe]`:** **WIN `0`-hit!** (`HP=150/150`, `armor=100%`, `1/1`, `0h/0d`, `13.7s`, `loot=[meat]`, `p50=3.91 ms`; vs `0.25.0`: `2h/15.5s`)
    - **`marotter[hambat]`:** **WIN `0`-hit!** (`HP=150/150`, `armor=100%`, `1/1`, `0h/0d`, `19.8s`, `loot=[meat]`, `p50=5.49 ms`)
    - **`killerbee_swarm[hambat]`:** **WIN `0`-hit!** (`HP=150/150`, `armor=100%`, `3/3`, `0h/0d`, `9.5s`, `p50=4.52 ms`; vs `0.25.0`: `2h/7.5s`)
    - **`lightninggoat_charged_night[hambat]`:** **WIN `1`-hit!** (`HP=145/150`, `armor=94%`, `1/1`, `1h/5d`, `15.8s`, `is_insulated=219/219f`, `0` electrocutions, `loot=[2x meat]`, `p50=4.55 ms`; vs `0.25.0`: `2h/140 HP`)
    - **`tallbird[hambat]`:** **WIN** (`HP=130/150`, `armor=75%`, `1/1`, `2h/20d`, `41.9s` [`-19.8s` faster vs `0.25.0`'s `61.7s`], `loot=[2x meat]`, `p50=5.49 ms`)
    - **`tallbird_night[hambat]`:** **WIN** (`HP=130/150`, `armor=75%`, `1/1`, `2h/20d` [`-1h/+10 HP` vs `0.25.0`], `23.8s`, `loot=[2x meat]`, `dropped_light=1` reported in receipt, `p50=4.33 ms`)
    - **`tallbird[axe]`:** **WIN** (`HP=110/150`, `armor=49%`, `1/1`, `4h/40d`, `77.0s` [`-6.6s` faster vs `0.25.0`], `loot=[2x meat]`, `p50=5.31 ms`)
    - **`werepig[axe]`:** **WIN** (`HP=110/150`, `armor=49%`, `1/1`, `5h/40d`, `43.3s`, `loot=[2x meat, pigskin]`, `p50=4.64 ms`)
    - **`clockwork_pair[hambat]`:** **WIN** (`HP=118/150`, `armor=59%`, `2/2`, `3h/32d`, `46.9s` [`-11.0s` faster vs `0.25.0`], `p50=4.21 ms`)
    - **`hound_wave[hambat]`:** **WIN** (`HP=111/150`, `armor=77%`, `4/4`, `4h/18d` server [`39` client incl. fire tick], `24.7s`, `p50=7.78 ms`)
    - **`beefalo_pair[hambat]`:** **WIN** (`HP=76/150`, `armor=5%`, `2/2`, `11h/74.8d`, `124.4s`, `202u` pull, `loot=[4x meat]`, `p50=6.92 ms`)
    - **`beefalo_pair[axe]` (#1 & #2):** **DEATH (`0/2` kills both tries)** (`HP=0/150`, `armor=0%`, `15h/183.6d`, `165.7s` & `152.3s`) — **Key Sim-to-Real Finding:** `r7` faithfully executed long `251.9u` and `260.4u` pulls as trained, but real DST `rl-ab-02` Beefalo (`7.0 u/s > Wilson's 6.0 u/s`, shared spawn pos) NEVER dropped pursuit asynchronously (`soloFrames = 0` over `260u`), exposing a sim-vs-live `KeepTarget` chase-drop parity gap!
- **Live Caves Dual-Shard Auto-Load & First Live AG `rev 14` Dense `HardGRU-256` Proof (`.local/guardian-fight-checkpoint`, Day 9.74 World 7, Adapter `0.25.0`, Lag Comp OFF, zero Python servers, `Master=true, Caves=true` clean save, `0` `client_log.txt` errors):**
  - Joining `world_shard="caves"` automatically loaded `combat_caves_weights.lua` (`ready=true, load_ms=511.55`, `0` errors).
  - **`ag-rev14-live-0250-try1` (`ag_lua_weights.lua` `825e6be2...`, `load_ms=775.49`, `p50=4.59 ms / max=12.02 ms`):** Lasted **`489.6s` (`8m10s`, `7,346` frames, `7,301` steps)**, outcome `wilson_died` — **first live pure-Lua RL run to crush Phase 1 (`0` AG hits for `355.2s` / `5m55s` straight!) and enter deep Phase 2 (`319.0s` at `110/150 HP`)**, landing **`36` pillar/leap stuns** and **`137` completed `stun_hit`s (`79` P1 + `58` P2, `~7.1k–8.0k / 10k` est. dmg with stale ~48 dmg Ham Bat)**, `10/10` `flower_cave` lights preserved, `5/5` balanced `DROP_LANTERN`/`PICKUP_LANTERN`, `0` Charlie hits, `2×` `footballhat` crafted, `2×` `wormlight` + `3×` `blue_cap` eaten, sanity rebounded `0 -> 38` via shadow kills; all 5 fatal `-20 HP` AG hits (`t=355..488s`) were Phase 2 `stun_pst` exit `gore`/`bite` swings at `3.5–4.2u`.

### Next Steps

1. **Sim-to-Real `beefalo_pair` Parity (`r8` / `rev 15` candidate):** Calibrate `sim/dst-combat-sim`'s `beefalo_pair` `KeepTarget` / chase-drop mechanics against real Klei `prefabs/beefalo.lua` (so `beefalo_pair` relies on true swing-clock synchronization or real DST separation rather than sim-only asymmetric auto-drop), and preserve post-fight `PICKUP_LANTERN` on `tallbird_night`.
2. **Remaining Live Verification:** Live multi-mob Caves shard combat trials (using `combat_caves_weights.lua` `0dde694c...` in a Cave-enabled arena or Cave world) and live Ruins/AG `rev 14` follow-up runs.
3. **Post-v1 Roadmap:** Character-Agnostic + Skill-Tree-aware Universal Base (generalizing beyond Wilson's baseline stats/skills across DST survivors).

---

## Adapter `0.25.0` (`56178d0`, `rev 14` Dual-Shard Combat Cutover): Dedicated Pure-Lua 5.1.4 Surface (`56`-Scen) & Caves (`43`-Scen) Brains + Marotter (`otter=42`) + `orangestaff`/`yellowamulet` + `#558` Lantern Guard + `4/4` Live Windows Steam Surface Wins (December 28, 2026)

**Promoted `SIM_SEMANTICS_REV = 14` (`OBS_DIM = 965`, `NUM_SPECIES = 43`) dual-shard general combat into Adapter `0.25.0` (`56178d0`), replacing the single `combat_lua_weights.lua` with dedicated `combat_surface_weights.lua` (`combat_surface_r6`, One-Shot Locked `test.bin` `ALL56 = 72.08%` / `CORE53 = 77.31%` across `n=1,060`) and `combat_caves_weights.lua` (`combat_caves_r6`, One-Shot Locked `test.bin` `ALL42 = 85.53%` across `n=864`) pure-Lua 5.1.4 `int8 RK` brains (`100/100` exact argmax parity + `0.000000 KB/step` GC inside live DST Build `768999` Lua 5.1.4 VM with real Klei `strict.lua`). Added Marotter (`otter = 42`), `secs_since_last_attack` (`mob_tokens[k][32]`), `is_insulated` (`self_state[68]` for `eyebrellahat`/`raincoat`), Lazy Explorer (`orangestaff` passive speed equip only, never telepoof), Magiluminescence (`yellowamulet`), `#558` lantern anti-flicker/no-mobs drop guard, interactive `marotter` & `killerbee_swarm` trial fixtures, and rebuilt the standalone zero-HTTP `Constant Mind` Workshop bundle (`18` files, `1,829.4 KB` zipped). Live-verified Adapter `0.25.0` (`56178d0`, Surface shard, Lag Compensation OFF, zero external Python servers) on real Windows Steam Build `768999`: `4 / 4` victories (`6/6` kills, `0` deaths, `0` `client_log.txt` errors, `0` `>100 ms` in-game hitches), including a `0`-hit `marotter` clear (`8.6s`, `150/150 HP`), `3/3` `killerbee_swarm` (`7.5s`), `lightninggoat_charged_night` with Eyebrella `is_insulated=true` (`0` electrocutions, clean `1×` lantern drop & pickup), and `werepig` (`16.9s`, all 3 drops collected). Live Caves shard (`combat_caves_weights.lua`) and live Ruins/AG `rev 14` Dense `HardGRU-256` verification remain pending.**

### Exact Verified State (`main`, local-only ahead of `origin/main` — NOT Pushed)

- **Key Commits (`167396b..HEAD`):**
  - `58f2651` / `88d664f` / `71c0f6f` / `ccd3b2e`: **`rev 14` Dual-Shard Simulator, Trainer & Lua Parity Suite** — Rust `sim/dst-combat-sim` (`OBS_DIM = 965`, `NUM_SPECIES = 43` adding Marotter `otter = 42`, `SHARD_SURFACE` 56 / `SHARD_CAVES` 43, `is_insulated` at `self_state[68]`, `secs_since_last_attack` at `mob_tokens[k][32]`, `orangestaff`, `yellowamulet`, `OBS_SCHEMA_HASH = 0xa80246017155474f`, `ENGINE_FINGERPRINT = 0x9ae4917ec3eddedf`), Python `sim/combat_train` dual-shard + human demo anchor pipeline + `houndfire` shaping fix, and `test_lua_student.py` (`11/11 PASS / 0 SKIP`).
  - `56178d0`: **Adapter `0.25.0` Promotion:**
    - Upgraded `mod/scripts/dst_mcp/combat_lua_runtime.lua` to `rev 14` (`OBS_DIM = 965`, `NUM_SPECIES = 43`, exact `0xa80246017155474f` / `0x9ae4917ec3eddedf` locks, rising-edge `secs_since_last_attack` tracker, `is_insulated` + `eyebrellahat`/`raincoat` slot protection, `orangestaff`/`yellowamulet`, Marotter animations).
    - Upgraded `mod/modmain.lua` & `mod/modinfo.lua` to `0.25.0` (`0` new top-level locals: `154` dev / `149` Workshop, `21` stripped MCP blocks): shard-aware weight loader (`combat_caves_weights.lua` on `TheWorld:HasTag("cave")` else `combat_surface_weights.lua`) with clean global & `package.loaded` clearing + eager unload on shard switch and `OnNetworkDisconnect`, Marotter species/anims/neutral-force, `orangestaff` passive speed-equip only (never casts telepoof), `yellowamulet`/`eyebrellahat`/`raincoat` armor-slot protection, and `#558` Lantern Guard (`>= 1.0s` `DROP_LANTERN`/`PICKUP_LANTERN` cooldown + block `DROP_LANTERN` when `0` mobs are visible while preserving post-fight `PICKUP_LANTERN`).
    - Installed `mod/scripts/dst_mcp/combat_surface_weights.lua` and `mod/scripts/dst_mcp/combat_caves_weights.lua`, and permanently deleted obsolete single-brain `mod/scripts/dst_mcp/combat_lua_weights.lua` (both repo and Steam `mods/dst_mcp`).
    - Updated `scripts/{build-workshop,install-mod,combat-trial,interactive-trial,server-operations}.mjs` for dual-shard packaging, SHA-256 verification, and added `marotter` (`+2× meat`) + `killerbee_swarm` (`3×` pre-aggroed) interactive trial fixtures.
- **Installed Adapter `0.25.0` SHA-256 Locks (Repo == Installed Steam `mods/dst_mcp`, `combat_lua_weights.lua` Absent, Lag Compensation OFF):**
  - `mod/modmain.lua`: `57a593848da884ba88db619d93583705e6af36c0fdb05dc4782b8ae6660befba`
  - `mod/modinfo.lua`: `276bcde052db1ea65ec0c2da75cf385eda6f9a298f96c1cb172bf243d1bbc2e1`
  - `mod/scripts/dst_mcp/control.lua`: `42ad3d105842ab0ea2b425ca7d03435558ee0475a359f4dbb889581134cef425`
  - `mod/scripts/dst_mcp/combat_lua_runtime.lua`: `167477789cad6c5e6c667c1f1cfd0652be49c73d41c26d5952c084f4a372074c`
  - `mod/scripts/dst_mcp/combat_surface_weights.lua`: `1da5b5b4839045b554d23aa89d990c6973ae13d44f573f479d8a03766b71deef` (`weights_sha256 = 4507a1c1fcc39625c9545ddba0cf9505217b15f47de059dabef8c58f33247e04`, `271,311` params)
  - `mod/scripts/dst_mcp/combat_caves_weights.lua`: `aa4177347595e9f4c886f373b0281d310a1dd04abeac2a23d90cbbc239e8e726` (`weights_sha256 = 222373e7129a8a422a137ad8f4137887e2236230ceba22615aec0d73d1ee4d3d`, `271,311` params)
  - `mod/scripts/dst_mcp/ag_lua_runtime.lua`: `a2a4732b5292d8b2728682aa999ef5c8edacb6ee84f6d5820386d01beb99356c`
  - `mod/scripts/dst_mcp/ag_lua_weights.lua`: `315b91f9dec6188074b22341caa8b4006f8c9bc2c09b5fe7d41ea79fd07100c6` (`weights_sha256 = 825e6be2f665e06b0ff24ef50fa12c2265ff0427cc5735e3915da88132cf646a`)
  - `mod/scripts/dst_mcp/map_unet_client.lua`: `ec60256117d336c8de60ef5e58361332af570507cbf2f30f010e7e26c8b1328b`
- **Standalone Steam Workshop Bundle (`node scripts/build-workshop.mjs`, `.local/workshop/constant_mind/`):**
  - **PASS:** `18` files, `3,256.4 KB` raw / **`1,829.4 KB` zipped**, `21` MCP blocks stripped, `hasCompiledIcon = true` (KTEX `modicon.tex`), `0 QueryServer / 0 127.0.0.1 / 0 MCP ports / 0 Hz/AG jargon`.
- **Automated Verification:**
  - Node + installed-game Lua (`npm test`): **719 PASS / 0 FAIL / 2 SKIP** (expected Darwin symlink skips).
  - Python `sim/combat_train/test_lua_student.py` (`ccd3b2e`): **11/11 PASS / 0 SKIP**.
  - Live DST Build `768999` Lua 5.1.4 VM (`modimport` + real Klei `strict.lua`): **`100/100` move + `100/100` verb exact argmax parity** on BOTH shards (`surface`: `max_m=2.65e-6`, `max_v=3.58e-6`, `load=494.2 ms`, `GC=0.000000 KB/step`, `N=3/5/12/19` med `3.96/4.77/8.29/12.07 ms`; `caves`: `max_m=2.03e-6`, `max_v=4.58e-6`, `load=513.7 ms`, `GC=0.000000 KB/step`, `N=3/5/12/19` med `3.92/4.74/8.06/11.84 ms`; combined dual-shard + runtime zip `617.0 KB`; `nups: policy.step=7, encoder.extract_frame=16, step_frame=12`).

### `rev 14` Dual-Shard Combat (`combat_surface_r6` + `combat_caves_r6`, Adapter `0.25.0`) — One-Shot Locked `test.bin` & Live Surface Proof

*Simulator numbers below are `rev 14` One-Shot Locked `test.bin` evaluations (`15 Hz @ 100±25 ms`, `fake_int8=True`, `det=True`, `takeover=0.00%`, `obs=0xa80246017155474f`, `fp=0x9ae4917ec3eddedf`); live Surface results below are controlled real Windows Steam DST Build `768999` trials (`56178d0`, Adapter `0.25.0`, Lag Compensation OFF, zero external Python servers). **Live Caves shard (`combat_caves_weights.lua`) and live Ruins/AG `rev 14` verification remain pending.***

- **Controlled Real Windows Steam Live Surface Trials (`56178d0`, Adapter `0.25.0`, `combat_surface_weights.lua` `weights_sha256=4507a1c1...`, `load_ms=601.64`, `Lag Compensation OFF`, `0` external Python servers, `0` `client_log.txt` errors, `server exit=0, baseline_restored=true`):**
  - **`4 / 4` Victories (`6 / 6` kills, `0` deaths, `0` `>100 ms` frame hitches across `2,407` in-game frames):**
    1. **`marotter` (`hambat` + `armorwood` + `2× meat`, `d=12u`):** **WIN — `0`-hit zero-damage clear** (`HP=150/150`, `armor=100%`, `kills=1/1`, `hits=0`, `dmg=0`, `t=8.6s`, `steps=95`, `receipt=targets_eliminated`, `loot_collected=[meat]`, `p50=4.14 ms`, `max=9.65 ms`).
    2. **`killerbee_swarm` (`hambat` + `armorwood`, `3×` pre-aggroed, `d=12u`):** **WIN** (`HP=146/150`, `armor=95%`, `kills=3/3`, `hits=2`, `dmg=4`, `t=7.5s`, `steps=77`, `receipt=targets_eliminated`, `p50=4.82 ms`, `max=10.40 ms`).
    3. **`lightninggoat_charged_night` (`hambat` + `armorwood` + `eyebrellahat` + `lantern` + `torch`, `night`, `d=12u`):** **WIN** (`HP=140/150`, `armor=87%`, `eyebrellahat=100%`, `is_insulated=true` on `210/211` frames, **`0` electrocutions**, `kills=1/1`, `hits=2`, `dmg=10`, `t=15.3s`, `steps=196`, `receipt=targets_eliminated`, `loot_collected=[meat, meat]`, **`1× DROP_LANTERN` + `1× PICKUP_LANTERN`**, `dropped_light=[]`, `p50=5.29 ms`, `max=13.26 ms`).
    4. **`werepig` (`hambat` + `armorwood`, `d=12u`):** **WIN** (`HP=134/150`, `armor=80%`, `kills=1/1`, `hits=2`, `dmg=16`, `t=16.9s`, `steps=221`, `receipt=targets_eliminated`, `loot_collected=[meat, meat, pigskin]`, `p50=4.83 ms`, `max=10.65 ms`).
- **`combat_surface_r6` (`champion_v2.pt` = `v3_it35`, `n=1,060`, `sr=16`):**
  - **Overall:** **`ALL56 = 72.08% (5.32h, D=17.1%, TO=10.8%)` / `CORE53 (n=974) = 77.31% (4.99h)`** (`+0.87 pp` ALL56 / `+0.92 pp` CORE53 vs Val — positive generalization), `Standoff = 32/32`, `buried_bias = []`, `DROP_LANTERN = 11 / PICKUP_LANTERN = 8` across `1,060` eps.
  - **Tiers:** `singles (400) = 94.25% (2.31h)`, `groups (198) = 79.80% (5.42h)`, `waves (128) = 89.84% (7.02h)`, `ruins (22) = 90.91%`, `escape (156) = 46.79%`, `herds (156) = 13.46%`.
  - **Watchlist:** `s1_firehound = 100.0% (0.12h, 0 burns)`, `s1_marotter = 100.0% (1.12h)`, `s2_marotter_coast_pair = 77.8% (5.11h)`, `s2_killerbee_swarm = 100.0% (4.67h)`, `s2_lightninggoat_charged_night_insulated = 100.0% (3.00h)`, `s2_lightninggoat_charged_uninsulated_evade = 71.8%`, `s1_werepig = 100.0%`, `s1_frankenpig = 100.0%`, `s1_lightninggoat = 100.0%`, `s3_hound_wave_4 = 100.0%`, `s3_long_gauntlet = 62.5%`, `s2_low_armor_craft = 100.0%`, `s2_cane_kite = 100.0%`, `s1_tallbird = 93.8%`, `s2_tallbird_night = 77.8%`, `s2_clockwork_pair = 88.9%`.
- **`combat_caves_r6` (`caves_v1/best.pt`, `n=864`, `sr=16`):**
  - **Overall:** **`ALL42 = 85.53% (739/864, 4.78h, D=9.6%, TO=4.9%, val_gap=-0.83 pp)`**, `Standoff = 32/32`, `buried_bias = []`.
  - **Tiers:** `singles (336) = 95.83% (2.24h, 0.6% D)`, `groups (126) = 99.21% (4.03h, 0.0% D)`, `herds (52) = 84.62%`, `waves (96) = 46.88% (+5.2 pp vs Val)`, `ruins (176) = 84.09%`, `escape (78) = 70.51% (0.0% D)`.
  - **Watchlist:** `s1_worm = 100.0% (0.31h)`, `s1_bunnyman_beardlord = 93.8%`, `s1_snurtle = 93.8% (0.00h)`, `s1_rook_nightmare = 81.3%`, `s2_cave_spider_trio = 100.0%`, `s2_gear_recovery_frog_slurper = 100.0%`, `s2_cane_kite = 100.0%`, `s3_depthworm_wave_2 = 37.5%`.

### Next Steps

1. **Remaining Live Windows Steam Verification of Adapter `0.25.0` (Lag Compensation OFF):** Run live Caves shard (`combat_caves_weights.lua`) dual-shard transition & combat trials plus live Ruins/AG `rev 14` Dense `HardGRU-256` encounters.
2. **Post-v1 Roadmap:** Character-Agnostic + Skill-Tree-aware Universal Base (generalizing beyond Wilson's baseline stats/skills across DST survivors).

---

## Adapter `0.24.2` (`167396b`): AG `rev 14` Dense `HardGRU-256` + Adapter `0.24.1` (`r5_v4b` 42-Species Combat & `Constant Mind` Workshop Bundle) + `20/20` Human Demo Dataset (December 27, 2026)

**Promoted two pure-Lua 5.1.4 `int8 RK` neural upgrades — General Combat `r5_v4b` (`rev 12`, 42 species incl. Volt Goats + `live_craft_guard` + `live_glowberry_guard`, Adapter `0.24.1`) and Ancient Guardian Specialist `rev 14` Dense `HardGRU-256` (`70.0%` Win / `75.0%` Kill / `71.0%` Lag Comp OFF on One-Shot Locked Test `n=200`, `+30 pp` over legacy `r48`, Adapter `0.24.2`) — compiled the standalone zero-HTTP `Constant Mind` Steam Workshop bundle (`1,529.0 KB` zipped with native KTEX `modicon.tex`), and completed the `20/20` kept Human Combat Demo Dataset (`19,988` native `15 Hz` frames [`13,099` Axe + `6,889` Ham Bat] across 10 Axe + 10 Ham Bat scenarios, `6/10` zero-hit on Ham Bat) to guide `r6` (`SIM_SEMANTICS_REV = 13`). Live in-game Ruins/AG verification of Adapter `0.24.2` is pending.**

### Exact Verified State (`main`, local-only ahead of `origin/main` — NOT Pushed)

- **Key Commits (`91c6b52..HEAD`):**
  - `2c0a306` / `741b2ac` / `c5f3aa9` / `0a18515`: **`Constant Mind` Workshop UI, Native KTEX Icon & Live Guards** — `ui_map_oracle.lua` (direct unrevealed-peak guidance, unique-vs-multi-spawn POI auto-clear, `0.45` heatmap cap, Gift-icon compass clearance), `scripts/build-modicon.mjs` pure-Node KTEX v1 (`0xFFFD2240`, 9 mips, bottom-up RGBA `mod/modicon.tex` + `mod/modicon.xml`), and `live_glowberry_guard` (`detect_player_glow_rem`, 2.0s cooldown + daylight/`>22s`/hands-free-in-light hard guard on both `combat_rl` & `rl_policy`).
  - `74efc6c`: **Adapter `0.24.1`** — promoted `r5_v4b` (`SIM_SEMANTICS_REV = 12`, `NUM_SPECIES = 42` adding normal/charged `lightninggoat`, `obs = 0x7630ce8f70c097ca`, `fp = 0x6763d811e259bbfe`, `weights_sha256 = 9af9e2099a813625aabf0647ba21d8cd136d79f0ca5b44cb4362a0ff1d61c26b`, `271,167` params; **Locked Test `ALL81 = 76.33%` / `CORE78 = 79.68%`**), added `live_craft_guard` + expanded mid/endgame weapons & armors (`#471`), and synced fresh-world AG parity + Greater Glowberries (`wormlight`).
  - `536683f` / `840e8a6`: **AG `rev 14` (`WalledGarden` + Diverse Ruins-Rush Loadouts + Greater `wormlight` `240s` + `perogies` parity + Dense `HardGRU-256` `e160_h256_r0` 2-pass Lua compiler)** (`obs = 0x14506574103c945d`, `fp = 0xc3d98e4764b013f8`, `28/28` Rust PASS, `51/51` Python/VM PASS).
  - `cdd35fb` / `933e51f`: **Interactive Mob Trial Harness (`scripts/interactive-trial.mjs`) + `rev 12` Fixtures + `combat_v2` Passive Demo Recorder (`dst_demo_record` `schema="combat"`)** — added `werepig` (`SetWere(300)`), `tallbird_night`, `lightninggoat`, `lightninggoat_night`, `lightninggoat_charged_night` (`eyebrellahat` + `armorwood` + `lantern` + `torch` vs `mob:setcharged(true)`), `worm_wave` light kit, instant in-place `trial_interactive_reset`, and `frankenpig_house` explicit `--weapon` cleanup.
  - `167396b`: **Adapter `0.24.2`** — promoted AG `rev 14` Dense `HardGRU-256` (`ag_lua_runtime.lua` + `ag_lua_weights.lua`, `387,939` params, `weights_sha256 = 825e6be2f665e06b0ff24ef50fa12c2265ff0427cc5735e3915da88132cf646a`) + `perogies` parity in `mod/modmain.lua`. Installed into Steam `mods/dst_mcp`; **live in-game Ruins/AG verification of `0.24.2` is pending.**
- **Installed Adapter `0.24.2` SHA-256 Locks (Repo == Installed Steam `mods/dst_mcp`, Lag Compensation OFF):**
  - `mod/modmain.lua`: `8279e5aa44b49456d82e49b9a9050ea1a8a5ece8121d5a8f748602d433783b57`
  - `mod/modinfo.lua`: `3d535e1d2b411f7ea28eb1a600d5212895294d41b98fc42ff8f4a8f3b3a4a4d5`
  - `mod/scripts/dst_mcp/control.lua`: `42ad3d105842ab0ea2b425ca7d03435558ee0475a359f4dbb889581134cef425`
  - `mod/scripts/dst_mcp/combat_lua_runtime.lua`: `7b7e36296b8882862b8b09ecfaa45960d339e117f23d418ffdf145e2ba556b65`
  - `mod/scripts/dst_mcp/combat_lua_weights.lua`: `1f1f37b69c647340ff0c998cceeae368610691f7422d4f268c90b4c30394877a` (`weights_sha256 = 9af9e2099a813625aabf0647ba21d8cd136d79f0ca5b44cb4362a0ff1d61c26b`)
  - `mod/scripts/dst_mcp/ag_lua_runtime.lua`: `a2a4732b5292d8b2728682aa999ef5c8edacb6ee84f6d5820386d01beb99356c`
  - `mod/scripts/dst_mcp/ag_lua_weights.lua`: `315b91f9dec6188074b22341caa8b4006f8c9bc2c09b5fe7d41ea79fd07100c6` (`weights_sha256 = 825e6be2f665e06b0ff24ef50fa12c2265ff0427cc5735e3915da88132cf646a`)
  - `mod/scripts/dst_mcp/map_unet_client.lua`: `ec60256117d336c8de60ef5e58361332af570507cbf2f30f010e7e26c8b1328b`
- **Standalone Steam Workshop Bundle (`node scripts/build-workshop.mjs`, `.local/workshop/constant_mind/`):**
  - **PASS:** `17` files, `2,825.3 KB` raw / **`1,529.0 KB` zipped**, `21` MCP blocks stripped, `hasCompiledIcon = true` (KTEX `modicon.tex`), `0 QueryServer / 0 127.0.0.1 / 0 MCP ports / 0 Hz/AG jargon`.
- **Automated Verification:**
  - Node + installed-game Lua (`npm test`): **718 PASS / 0 FAIL / 2 SKIP** (expected Darwin symlink skips).
  - Colab Compute Units remaining: **`2,468.89` CUs** (`0` active assignments, `6.47` CUs spent on AG `rev 14` campaign).

### AG `rev 14` Dense `HardGRU-256` (`e160_h256_r0`, `fake_int8=True`, Adapter `0.24.2`) — Simulator & Lua 5.1.4 VM Proof

*All win rates below are `rev 14` simulator evaluations (`RuinsRush 15 Hz @ 75±25 ms`, `diverse_loadouts=True`, `det=True`, `takeover=0.00%`); **live in-game Ruins/AG verification of Adapter `0.24.2` is pending**.*

- **One-Shot Locked `test` (`n=200`, `.local/train/ag_rev14/out/locked_test_n200.json`, `obs=0x14506574103c945d`, `fp=0xc3d98e4764b013f8`):**
  - **Overall:** **`70.0%` Win (`69.0%` Sp=ON / `71.0%` Sp=OFF Lag Comp OFF)**, **`75.0%` AG Kill (`76%` ON / `74%` OFF)**, **`99.5%` P2**, **`9,364/10,000` Mean Dmg**, `col_stuns = 23.2/43.9 (52.9%)`, `ag_hits = 2.83`, `spider = 0.35`, **`charlie = 0.01`**, `0.0%` TO, `375.3s`, `17/18` active verbs (`+30.0 pp` over legacy `r48` `40.0%`!).
  - **Stratified Val Presets (`n=50` each):** `ThuleciteFull` **`96.0%` Win / `98.0%` Kill (`1.74` AGh)**, `DarkSword` **`82.0%` Win / `88.0%` Kill**, `GlassCutter` **`78.0%` Win / `90.0%` Kill**, `FreshHambat` `56.0%` Win / `62.0%` Kill, `StaleHambat` `12.0%` Win (`7,773` Dmg).
  - **Behavior-Checker Forensics (`GO`):** **`91.5%–97.1%`** of all boss damage occurs inside real pillar/leap stun punish windows (zero stun-farming).
  - **Live DST Build `768999` Lua 5.1.4 VM (`modimport` + real Klei `strict.lua`):** **`100/100` exact argmax parity (`0` mismatches)**, **`GC = 0.000000 KB/step`**, `nups: policy_step=4 / eng_step=7`, `load = 745 ms`, `med = 4.27–4.94 ms`, `raw = 561.4 KB` / **`zip = 401.6 KB`**.

### Human Combat Demo Dataset (`.local/human-demos/`, Strictly Ignored in `.local/`)

- **Captured live on Windows Steam Build `768999` (Lag Comp OFF, clean `86u` `.local/combat-trials/rl-ab-02` arena) via `scripts/interactive-trial.mjs` + `dst_demo_record` (`schema="combat"`):**
  - **`20/20` kept demos** across Pass 1 (`10` Axe, `13,099` frames) + Pass 2 (`10` Ham Bat, `6,889` frames) = **`19,988` native `15 Hz` frames** (`19,811` clean combat frames after trimming `177` pre-spawn hammer frames; `36` total runs logged in `.local/human-demos/trial_log.jsonl`, `0` seq gaps, `0` NaNs, `100.0%` exact 16-compass `DirectWalking` projection).
  - Scenarios: `werepig`, `frankenpig_house`, `tallbird`, `tallbird_night`, `lightninggoat_charged_night` (`eyebrellahat` + `lantern` + `torch`), `beefalo_pair`, `worm_wave` (`3×`), `hound_wave` (`4×`), `spider_warrior`, `clockwork_pair`.
  - **Pass 2 (Ham Bat) highlights:** **`6/10` zero-hit wins**, including **`0`-hit `worm_wave` (`91.1s`)** and **`0`-hit `hound_wave` (`37.7s`)**, alongside Pass 1 Axe fingerprints (`72–89°` Werepig/Frankenpig shoulder-sidestep, active `beefalo_pair` & `worm_wave` attack-cycle synchronization to `|dt| <= 0.14–0.27s` with `5–6` focus-fire hits/window, `tallbird_night` tossed-torch edge-dipping `<1s` inside Charlie's 5s grace, and Bishop-first focus-fire).

### `r6` (`SIM_SEMANTICS_REV = 13`) Backlog & Post-v1 Roadmap

1. **Live Ruins/AG Verification of Adapter `0.24.2` (`167396b`):** Verify AG `rev 14` Dense `HardGRU-256` live on Windows Steam DST (`Lag Compensation OFF`) across real Ruins-rush loadouts.
2. **General Combat `r6` (`SIM_SEMANTICS_REV = 13`):**
   - Add `secs_since_last_attack` & `is_insulated` (`eyebrellahat`/`raincoat`) to `combat_v2` obs + Worm post-chomp recovery tail / hitbox calibration from the 20 human demos.
   - Add full-armor negative-craft shaping/masking in sim (complementing `0.24.1`'s `live_craft_guard`).
   - Train **Glass-Cannon 0-Hit Duelist Teacher** + **10–15% human demo auxiliary KL/CE anchor** (targeting Werepig/Frankenpig `72–89°` shoulder-sidestep, Beefalo/Worm attack synchronization, tossed-torch edge-dipping, and strict focus-fire).
3. **Post-v1 Roadmap:** Character-Agnostic + Skill-Tree-aware Universal Base (generalizing beyond Wilson's baseline stats/skills across DST survivors).

---

## Adapter `0.23.0` (`91c6b52`): Legacy `combat.lua` Permanently Retired + Pure-Lua 5.1.4 `15 Hz` Combat, `MobileUNet-64` MapUNet (`3db75cb`) & Proper-Kit Ancient Guardian (`28c56ee`) Complete (December 27, 2026)

**Completed all three native-Lua 5.1.4 `int8 RK` neural tracks and permanently retired legacy `mod/scripts/dst_mcp/combat.lua` (`6,074` lines deleted; `-13,652` total legacy lines removed in `91c6b52`) with `combat_backend = "lua"` (`15 Hz`, `0 ms` HTTP IPC, `0.000000 KB/step` GC, Lag Compensation OFF) verified end-to-end across `63 / 63` real Windows Steam DST Build `768999` live fights (`0` deaths, `0` mod/Lua errors, including `3 / 3` post-cutover live wins with `combat.lua` deleted from both repo and Steam `mods/dst_mcp`).**

### Exact Verified State (`main`, local-only ahead of `origin/main` — NOT Pushed)

- **Key Commits (`1947024..HEAD`):**
  - `8096cb5` / `416df49`: Native `CombatLuaStudent` `fake_int8` QAT inside FastStack `train_ppo` + fused `HardGRUCellQ.forward_sequence`.
  - `a89479c`: **Adapter `0.22.3`** — real-DST `strict.lua` safe `G.rawget` + `pcall` global lookup in `crl_ensure_lua_engine` + `modimport`-first loading.
  - `843e732`: Promoted **`self_attn_gru`** (`d64`, `1L` 4-head Full Active-Entity Self-Attention `FFN=128`, dense `GRU-192`, `271,135` actor params, `293.0 KB` zipped weights, `0.000000 KB/step` GC, `100/100` DST 5.1.4 argmax parity).
  - `c2a4bc6`: **Adapter `0.22.4`** — fixed live OOD ambient `LOOT_SUPPLY` clutter leak (`mod/modmain.lua`) + mapped `SGtallbird` `"idle_blink"`/`"hungry"` -> `ANIM_IDLE (0)` in 3-way parity.
  - `3c7d602` -> `efebf3b` -> `b2ceaf8`: **Adapters `0.22.5` -> `0.22.6`** — extracted `mod/scripts/dst_mcp/control.lua` (266 lines: session/autonomy ownership, manual takeover, UI pause/disconnect disarm, `observation.local_control`, `floor_escape` cave-in sidestep), fixed `clear_hostiles` `36u / 1.5s` scan with sanity-shadow/structure/stance exclusions, fixed UI pause/cancel/owner-hijack guards, and added multi-mob pair/gauntlet fixtures to `explicitTargetScenarios`.
  - `3db75cb`: **Track 2 — MapUNet Pure-Lua 5.1.4 Distillation (`MobileUNet-64`)** — `map_model/{mobile_unet.py,export_lua.py,eval_travel.py,tests/test_mobile_unet.py}` (`103.7k` surface / `103.4k` caves params = `94×` smaller than 9.76M teacher, `248.67 KB` combined zipped both shards, `22.0 MB` RAM, `1.69–1.73 ms/frame` coroutine-sliced in DST 5.1.4).
  - `28c56ee`: **Track 3 — Ancient Guardian `dst-ag-sim` `rev 13` (Proper Kit + `15 Hz` + `idle -> taunt` wake-up) + Pure-Lua `int8 RK` `AGLuaStudent`** (`e128_h192_r48`, `120,803` params, `136.9 KB` zipped, `1.32–1.44 ms/step`, `0.000000 KB/step` GC, `100/100` DST 5.1.4 parity).
  - `91c6b52`: **Track 1 — Adapter `0.23.0` Permanent `combat.lua` Cutover** — promoted `lua_attn_15hz_r4/u382` weights to `mod/scripts/dst_mcp/combat_lua_weights.lua`, `git rm mod/scripts/dst_mcp/combat.lua` (`6,074` lines) + obsolete legacy tests (`-13,652` lines total), made `combat_backend="lua"` (`15 Hz`) the default across mod/bridge/survival/tasks/trials, preserved `control.lua`, `:8767` AG specialist, and `"rl"` CUDA override, and verified Steam `mods/dst_mcp` with `combat.lua` deleted.
- **Installed Adapter `0.23.0` SHA-256 Locks (Repo == Installed Steam `mods/dst_mcp`, `combat.lua` Absent, Lag Compensation OFF):**
  - `mod/modmain.lua`: `81dbcd05872e0b4e1d9e65eff5501a8586aae3964dcedfa80bbdc2c3d13561c8`
  - `mod/scripts/dst_mcp/control.lua`: `42ad3d105842ab0ea2b425ca7d03435558ee0475a359f4dbb889581134cef425`
  - `mod/scripts/dst_mcp/combat_lua_runtime.lua`: `d2f0d37d898ff4efc495c0d026442d26480b19fab7512d5ab8503c9e953fc6bb`
  - `mod/scripts/dst_mcp/combat_lua_weights.lua`: `83660cf3dea2ababbe71be281fa9ddba79f8690e330d2db1646655b1653dcdc0` (`weights_sha256 = b89b0857f3a5390b18c7298c54ca591eaf31decb7fd626111cdd39e597bc0c8e`)
- **Automated Verification (`91c6b52`):**
  - Node + installed-game Lua (`node --test`): **705 PASS / 0 FAIL / 2 SKIP** (expected Darwin symlink skips).
  - Rust `sim/dst-combat-sim` (`rev 11`, `obs=0xe083e85c872fc41c`, `fp=0x6cb3fee76282b657`): **24/24 PASS**.
  - Python `sim/combat_train` + `test_lua_student`: **37/37 PASS**.
  - Python `map_model` + `test_mobile_unet`: **17/17 PASS**.
  - Rust `sim/dst-ag-sim` (`rev 13`, `obs=0x14506574103c945d`, `fp=0x46a13b7a2321dd7d`): **27/27 PASS**; Python `sim/train`: **48/48 PASS**.
  - Clean shutdown: `0` active Colab assignments (`2,475.36` CUs remaining, `~24.5` CUs spent across entire 3-track campaign), `0` Python / DST / OBS processes running, isolated server restored & stopped cleanly.

### Track 1 — Promoted `combat_v2` Pure-Lua `15 Hz` Champion (`lua_attn_15hz_r4/u382`, `self_attn_gru`, `271k` params)

- **One-Shot Locked `test.bin` Generalization (`n=1,511`, `sr=16`, `15 Hz / 100±25 ms` live-calibrated RTT, `fake_int8=True`, `det=True`, `action_ok=100.00%`, `takeover=0.00%`, `test.bin` SHA-256 `971a96df39c5...`):**
  - **Overall:** **`75.98%` (`3.97h`) vs Val `76.51%` (`3.87h`) = `-0.53 pp` gap** (`0` illegal, `10.52%` death, `13.50%` TO).
  - **Locked Test Tiers:** **`singles 94.4% (1.96h, +0.64pp)`**, **`groups 87.9% (4.38h, +0.97pp)`** (`s2_clockwork_pair_bishop_knight 88.9%`), **`ruins 82.4% (7.70h)`**, `waves 65.6% (6.47h)`, `escape 43.6% (0.0% death, +0.64pp)`, `herds 24.4% (+0.00pp)`.
  - **Locked Test `combat_v2` Craft/Loot Scenarios:** `s2_low_dur_weapon_swap_craft 100% (9/9 @ 2.00h)`, `s2_cane_kite_duel 100% (9/9 @ 2.00h)`, `s2_low_armor_craft_duel 100% (9/9)`, `s2_beefalo_meat_hunt_loot 100%`, `s2_wanted_loot_clear 100%`, `s2_gear_recovery_frog_slurper 100% (22/22 @ 1.77h, DETACH_HEAD 8/8 = 100%)`.
- **Real Windows Steam DST Controlled Live Verification (`63 / 63` Cumulative `15 Hz` Pure-Lua Fights = `0` Deaths, `0` Mod/Lua Errors, Lag Comp OFF, Zero `:8769` HTTP Server):**
  - **Live Hardware Telemetry (`25`-fight Gate 2 audit, `26,519` steps / `53,043` ticks, simultaneous OBS recording):** Exact **`14.9986 Hz`** cadence (`2.0002` ticks/step), **`p50 = 5.49 ms`**, **`p95 = 9.52 ms`**, **`max = 20.26 ms`** (`0` spikes `>25 ms`), **`>100 ms` frame hitches `0 / 53,043 (0.0000%)`**, **`0`** OOD supply clutter leaks, large-sample (`n=453`) localhost Lag-Comp-OFF closed-loop RPC RTT `p50=86.0 ms` (`mean=80.9±19.5 ms`, `p95=104.6 ms`).
  - **Gate 2 Full 17-Scenario (`25`-fight) OBS Matrix (`r4/u382`, Adapter `0.22.6`, 17 local OBS clips):** **`25/25` survival**, **`21/25` cleared**, **`7` `low_damage_win` including genuine `0`-hit live clears on `tallbird` (`30` swings), `worm_wave` (`3/3` worms, `100` swings, `100%` armor!), `low_armor_craft` (crafted `armorwood`, `rope`, `footballhat` + `30` swings), `long_wave_gauntlet #2` (`5/5` + crafted `spear` & `footballhat`), `spider`, `evade_ruins #2` (`5.8s`)**, plus **`2/2` `clockwork_pair`**, **`2/2` `knight` (`0°` & `270° -z`)**, **`2/2` `beefalo`**, **`2/2` `evade_ruins`**, **`1/1` `shadow_pair`**, **`1/1` `hound_wave` (`4/4`)**, **`1/1` `spider_warrior` (`3/3`)**, **`1/1` `frankenpig_house`**, **`1/1` `low_dur_weapon`**, and **`1/1` `beefalo_meat_hunt` (`4/4` meat)**.
  - **Post-Cutover Live Steam Proof (Adapter `0.23.0` `91c6b52`, `combat.lua` DELETED, default backend with NO `--backend` flag):** **`3 / 3` victories (`4/4` kills, `4/4` meat, `0` deaths, `0` `client_log.txt` errors)** — `tallbird` (`4h`, `110 HP`, `p50=5.51 ms`), **`clockwork_pair` `low_damage_win` (`2/2` kills, `2` hits [`0` bishop hits], `134 HP`, `p50=5.23 ms`)**, `beefalo_meat_hunt` (`1/1` kill + `4/4` meat, `110 HP`, `p50=3.66 ms`).
- **Honest Remaining `combat_v2` Gaps (Queued for Post-Cutover `r5` Expansion Pass):**
  - `s2_beefalo_pair` (`r4/u382` `0/2` live, passive post-split / `targets_lost`; `r3/u191` proved `2/2` live split possible; operator also noted synced dual-beefalo baiting avoids losing #2 off-screen).
  - `bishop` `±z` `d=12..16u` `4/32` 4-dir standoff edge case (`bishop 90°` live `targets_lost`), `hound_wave` `houndfire` step-out polish, and sim-only `s1_ruinsnightmare` / `s2_clockwork_trio_2axe` / `s3_ruins_cms` / `REFUEL_LANTERN`.
  - **Operator-requested post-cutover parity & kiting expansion bundle:** (1) underground Depth Worm `MakeCharacterPhysics(1000, 0.5)` body-blocking in `sim/dst-combat-sim/src/lib.rs`, (2) 2-hit Tallbird kiting in `baseline.rs` (`15 Hz`), (3) Frankenpig/Werepig tangential shoulder-sidestep around the `3 -> 8 u/s` `180°` lunge cone in `baseline.rs`, (4) Volt Goats (`lightninggoat` + charged) + nighttime kiting (`species_emb` warm-start `40 -> 42`).

### Track 2 — MapUNet Pure-Lua 5.1.4 Distillation (`MobileUNet-64`, `3db75cb`)

- **Distilled on Mac 36G M5 Max from 9.76M Overworld/Caves teachers (`.local/map_model/{surface,caves}_mobile_unet.{pt,lua}`):**
  - `surface` (`43` targets): `103,699` folded params (`94×` smaller), `124.4 KB` zip, `21.97 MB` RAM, `1.73 ms` med / `2.14 ms` p95 per coroutine-sliced frame, `26/26` POI argmax parity (`2.86e-6` max err).
  - `caves` (`38` targets): `103,430` folded params, `124.2 KB` zip, `21.96 MB` RAM, `1.69 ms` med / `2.14 ms` p95 per frame, **`0.145` fog mIoU (beats 9.76M teacher's `0.142`!)**, `20/20` POI argmax parity (`3.34e-6` max err). Combined 2-shard zip = **`248.67 KB`**, `0.0` sliced-vs-sync error.
- **50-Map Held-Out Test Travel Benchmark (`map_model/eval_travel.py`, strict revealed-only):** `poi_pighouse` **`50/50` (beats teacher `49/50`)**, `poi_gold_rock` **`49/50`**, `poi_oasis` **`28/50` (`3.5×` base, `+61.6%` travel saved)**, `poi_pigking` **`28/50` (`4.0×` base, `+28.7%` saved)**, `poi_ancient_altar` **`27/50` (`93%` of teacher vs `0/50` base)**, `poi_glowberry` **`36/50` (`+72.9%`, exact teacher match)**, `poi_lightbulb` **`50/50` (`+92.3%`, exact match)**. Ready for client-mod Workshop integration next.

### Track 3 — Ancient Guardian `rev 13` Proper Kit + Pure-Lua 5.1.4 `15 Hz` Student (`28c56ee`)

- **`sim/dst-ag-sim` `rev 13` (`0x46a13b7a2321dd7d`, `OBS_SCHEMA_HASH` unchanged `0x14506574103c945d`, `27/27` Rust + `48/48` Python PASS):** Added backward-compatible Proper Kit (`fresh hambat` `100%` / `59.5` dmg + `10` Blue Caps, rand `6..14`), `15 Hz` (`ticks_per_step = 2`), and `rev 13` `idle -> taunt` spawn wake-up parity fix.
- **Exported Pure-Lua `int8 RK` AG Policy (`.local/train/ag_lua_15hz/ag_lua_weights.lua`, `e128_h192_r48`, `120,803` params, `136.9 KB` zip, `sha256=18e1540e1c1e`):**
  - Live DST Build `768999` Lua 5.1.4 VM: **`1.32–1.44 ms/step`**, **`0.000000 KB/step` GC**, `nups = 4`, **`100/100` exact argmax parity (`3.26e-6`)**.
  - **Proper-Kit `15 Hz / 100±25 ms` Benchmarks (`det=True`, `takeover=0.00%`):** Val (`n=100`): **`60.0%` Win (`70%` ON / `50%` OFF), `64.0%` Kill (`76%` ON), `100.0%` P2, `9,115` Dmg, `0.00` Charlie**; **One-Shot Locked Test (`n=200`):** **`50.0%` Win (`46%` ON / `54%` OFF), `53.0%` Kill, `99.0%` P2, `8,900` Dmg, `0.01` Charlie (`12.5×` baseline, `6.25×` old `10 Hz` `r13` zero-shot)**. Ready to wire into `mod/modmain.lua` (`ag_backend="lua"`) for live proper-kit Ancient Guardian runs!

---

## General DST RL Combat Module (`combat_v2`, `SIM_SEMANTICS_REV = 11`, Adapter `0.22.2`) — Native-Lua `15 Hz` Pivot, FastStack 3.2× PPO & `v2_rl_15hz` Milestone Handoff (December 26, 2026)

**Upgraded the general combat module to `combat_v2` (`OBS_DIM = 948`, `MOVE_ACTIONS = 17`, `VERB_ACTIONS = 44`, `SCENARIO_COUNT = 76` / `75` active excluding `sid 24 = s1_monkey_normal`), built and verified the `~2.05 ms` pure-Lua 5.1.4 `int8 RK` in-game inference runtime (`combat_backend = "lua"`, `15 Hz` = `1.85*FRAMES`, `0 ms` HTTP IPC, `0.0000 KB`/step GC), accelerated RTX 3070 PPO `3.0–3.2×` (`10.5–11.4k SPS`, `88.4%` of tensor-core floor), added `15 Hz` (`ticks_per_step = 2`) native-Lua latency simulation (`55±30 ms` train / `50±20 ms` eval RTT), and completed the first full `25M`-step `15 Hz` `combat_v2` teacher run (`v2_rl_15hz/best.pt`: `80.48%` Balanced Val across `n=1,511`, `96.8%` Singles @ `1.23` avg hits, `90.1%` Waves, `32/32` Standoff PASS, `18/19` active utility verbs). `test.bin` remains locked for `combat_v2`, `mod/scripts/dst_mcp/combat.lua` remains 100% untouched (`SHA-256 = 53f0e02f5675beea7ac773aaa0f0bcbed9520fa81f3dd93dc06783b3ed5f8d55`), and live Steam `combat_v2` / pure-Lua trials are queued next after restart.**

### Exact Verified State (`main`, local-only ahead of `origin/main` — NOT Pushed)

- **Key `combat_v2` Commits (`0cb252d..HEAD`):**
  - `e0e0f69` -> `f7769b4` -> `1477af1` -> `4ed30fc`: **`combat_v2` (`SIM_SEMANTICS_REV = 8 -> 11`, Adapters `0.21.0 -> 0.21.3`)** — abstract continuous weapon/armor encoding (zero hardcoded axe/spear/hambat slots; covers all 14 early-to-Ruins weapons incl. `pickaxe` & 7 armors), goal-conditioned `loot[8×12]` tokens + 2nd pointer head `PICKUP_LOOT(0..7)`, real DST mob drops + loot thieves (`werepig` `10u` meat preemption, unaggroed `spider`/`hound`/`pigman`/`monkey`), density-aware convex anti-face-tanking hit rewards, `50%` `5.5..17.5u` `pre_aggro=false` anti-standoff spawns, 8 new scenarios (`68..75`: `low_armor_craft`, `low_dur_weapon`, `cane_kite`, `beefalo_meat_hunt`, `wanted_loot_clear`, `gear_recovery_frog_slurper`, `long_wave_gauntlet`), and multi-round Codex parity audit (`GO` at `4ed30fc`).
  - `037de63` -> `f2ea51a` -> `8775b14`: **Adapter `0.22.0 -> 0.22.2`** — native pure-Lua 5.1.4 `int8 RK` inference backend (`sim/combat_train/{lua_student,export_lua,test_lua_student}.py`, `mod/scripts/dst_mcp/combat_lua_runtime.lua`, `mod/modmain.lua` `combat_backend="lua"` at `15 Hz` `1.85*FRAMES` / `10 Hz` `2.85*FRAMES`, `src/{tools,bridge,survival,tasks,play}.mjs`, `scripts/{combat-trial,beefalo-pair}.mjs` with 4 new live fixtures). Verified inside installed DST Build `768999` PUC-Rio Lua 5.1.4 VM: **`DeepSets d64/h128 + GRU` (`146,455` params, `166.3 KB` zipped)** runs end-to-end `step_frame(frame)` in **`2.05 ms` med (`N=5`) / `3.21 ms` med (`N=19`)**, **`0.0000 KB`/step GC**, **`5.71e-8` logit diff / `100/100` argmax parity** vs PyTorch QAT.
  - `bf62072`: **FastStack PPO (`sim/combat_train/{ppo,test_combat_train}.py`)** — zero-sync GPU update loop (`enforce_survival_verb_bias_floor_fast`, GPU scalar accumulators, epoch-level `target_kl`), single-pass cached frozen `ref_model` (`5× -> 1×` work preserving exact `ref_hidden`), and vectorized `[T, N]` batch shaping + pinned zero-copy rollout buffers (`rollout_s` `9.7×` faster `4.060s -> 0.418s`; RTX 3070 `d128/h384` `3,526 -> 10,542–11,436 SPS` = `3.0–3.2×`, `72–78%` avg / `100%` peak GPU util, `~38 min` for `25M` steps; `28/28` math-equivalence tests PASS to `2.16e-7`).
  - `8b4cf49`: **Native-Lua `15 Hz` (`ticks_per_step = 2`) support** across Rust (`sim/dst-combat-sim/src/{config,lib,ffi,replay,baseline}.rs`, `tests/truth_gate.rs`) and Python (`sim/combat_train/{env,dataset,bc,ppo,eval,behavior_runner,test_combat_train}.py`), scaling 30-tick craft completion (`10 -> 15` steps), `gamma = 0.9993`, `ScriptedBaseline` timers/lead, and folding 3 minor encoder edge fixes (`trailmix` edible loot, hazard `kind_id=13` clear on gear conversion, `invisible` Pan Flute guard).
- **Frozen Schema & Engine Locks (`combat_v2`, `SIM_SEMANTICS_REV = 11`, `8b4cf49`):**
  - `OBS_SCHEMA_HASH = 0xe083e85c872fc41c` (unchanged across `ticks_per_step = 2` / `3`)
  - `ENGINE_FINGERPRINT = 0x6cb3fee76282b657` (`SIM_SEMANTICS_REV = 11`, default `ticks_per_step = 3` bit-identical; `ticks_per_step != 3` mixed into `state_hash()`)
  - Installed Adapter: **`0.22.2`** (`mod/modmain.lua` SHA-256 `0916a76813f58bdbd69ca123a4a31618205d29a4e5fd930f8da9673d39e7c7db`; `mod/scripts/dst_mcp/combat_lua_runtime.lua` SHA-256 `0dd609b151876a4529afdbbfc54904ab0788e78afbb806a6ff5035ad3a4a8a63`; `mod/scripts/dst_mcp/combat.lua` **untouched** at `53f0e02f5675beea7ac773aaa0f0bcbed9520fa81f3dd93dc06783b3ed5f8d55`; **Lag Compensation OFF**; `combat_lua_weights.lua` not yet exported until `15 Hz` student distillation completes).
- **Automated Verification (`8b4cf49`):**
  - Rust release (`sim/dst-combat-sim`): **24/24 Truth Gate PASS** (`0` warnings, `69.7k` 1t / `395.7k` 16t env-steps/s = `1.19M` 30 Hz sim-ticks/s, incl. `truth_gate_ticks_per_step_15hz`).
  - Python + Lua student (`sim/combat_train/test_combat_train.py` + `test_lua_student.py`): **35/35 PASS** (`28/28` combat_train incl. FastStack math-equivalence + `7/7` pure-Lua student & DST 5.1.4 VM parity).
  - Node + installed-game Lua (`node --test`, `8775b14`): **757/759 PASS** (`0` failed, `2` expected macOS skips).
  - Hardware & runtime teardown: All training runs strictly on **local Windows RTX 3070 (8 GB VRAM)** (Mac hardware is off the table). Zero Python, DST client, dedicated server, OBS, bridge, or policy processes running; working tree clean on `main`.

### `combat_v2` `15 Hz` Native-Lua Simulator Results (`val.bin` ONLY, `50±20 ms` RTT, `det=True`, `0` Illegal, `0%` Takeover)

*All results below are simulator `val.bin` evaluations (`test.bin` remains strictly locked for `combat_v2`; live Steam `combat_v2` / `combat_backend="lua"` trials are pending).*

| Checkpoint (`d128/h384`, `1.29M`) | Cadence / RTT | `n` (`sr`) | Overall (Hits) | Death / TO | Singles (Hits) | Groups (Hits) | Herds | Waves | Ruins | Escape (Death) | Standoff | Util / Loot |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v2_bc/bc.pt` (prior `10 Hz` baseline) | `10 Hz / 200±40ms` | 1,043 (4) | `70.28%` | — | `~95% (3.05h)` | — | — | `68.2%` | `71.0%` | — | `32/32` | `18/19` / `1,687` |
| `v2_bc_15hz/bc.pt` (`1,768` train eps) | `15 Hz / 50±20ms` | 1,043 (4) | `68.17% (5.15h)` | `16.9% / 15.0%` | `94.9% (1.37h)` | `82.1% (5.01h)` | `21.2%` | `76.6%` | `76.1%` | `50.6% (0%)` | `32/32` | `16/19` / `1,175` |
| **`v2_rl_15hz/best.pt` (`u=90`)** | **`15 Hz / 50±20ms`** | **1,511 (16)** | **`80.48% (3.21h)`** *(73.15% eq-sr4)* | **`7.08% / 12.4%`** | **`96.8% (1.23h, 0.3%D)`** | **`85.5% (3.57h)`** | **`26.9%`** | **`90.1% (4.69h)`** | **`83.5% (5.36h)`** | **`46.8% (0%)`** | **`32/32`** | **`18/19` / `957`** |
| `v2_rl_15hz/snap_u0150.pt` | `15 Hz / 50±20ms` | 1,043 (4) | `71.43% (4.02h)` | `9.2% / 19.4%` | `93.6% (1.26h)` | `87.4% (3.27h)` | **`28.8%`** | `75.5%` | `83.5%` | **`51.9% (0%)`** | `32/32` | `17/19` / `1,123` |
| `v2_rl_15hz/snap_u0270.pt` | `15 Hz / 50±20ms` | 1,043 (4) | `69.32% (4.23h)` | `8.8% / 21.9%` | `94.2% (1.36h)` | `88.9% (3.28h)` | `12.2%` | `77.1%` | **`85.2%`** | `48.1% (0%)` | `32/32` | `18/19` / `792` |
| `v2_rl_15hz/latest.pt` (`u=382, kl=0`) | `15 Hz / 50±20ms` | 1,043 (4) | `67.21% (5.18h)` | `13.6% / 19.2%` | `92.3% (1.83h)` | **`90.3% (4.18h)`** | `16.7%` | `62.0%` | `84.7%` | `48.7% (0%)` | `31/32` | `18/19` / `851` |

- **Key `v2_rl_15hz/best.pt` (`u=90`, `n=1,511`) Takeaways & Saved Local Artifacts (`.local/combat_train/v2_rl_15hz/`):**
  - Removing HTTP latency + moving to `15 Hz` cut single-mob hits more than in half (`3.05h -> 1.37h` in pure BC, **`1.23h` @ `96.8%` Win / `0.3%` death** in `v2_rl_15hz/best.pt`; **36/39 species `>= 90%`**).
  - **`v2_new 68..75`:** `68 low_armor_craft` **`100% (0.11h)`**, `69 low_dur_weapon` **`100% (0.11h)`**, `70 cane_kite` **`100% (0.22h)`**, `71` `56% (6.44h)`, `72 beefalo_meat_hunt` **`100% (0.78h)`**, `73 wanted_loot_clear` **`100% (2.56h)`**, `74 gear_recovery_frog_slurper` **`95% (1.32h, 21/22)`**, `75 long_wave_gauntlet` **`72% (7.94h, 23/32)`**.
  - **25 `15 Hz` Val JSON replays (`18/25` won/escaped)** saved at `.local/combat_train/v2_rl_15hz/val_replays/` (with `manifest.json` and `final_val_eval_summary.json`).
  - **Key Training Finding (Reward Scale & Late-Run Drift):** Earlier `v2_rl_r1`/`v2_rl_r3` proved that `rust_reward_weight=0.60` + `timeout_pen=-60` created a `173`-pt return span (`vf_loss 8–12`) and reverse-suicide inversion; dropping to `rust_reward_weight=0.12`, `win=22`, `escape=20`, `low_hit=14`, `death=-14`, `timeout=-24`, `vf_coef=0.15` fixed it cleanly (`vf_loss 1.1–2.3`, zero BC->RL dip). In `v2_rl_15hz`, `u=90` peaked before late `kl -> 0` + `pfsp_max_weight=3.0` drifted `waves`/`herds` downward — a quick teacher polish (or targeted multi-teacher/herds+escape+ruinsnightmare push with lower `pfsp_max_weight <= 2.0`, `lr=1.5e-5`, and/or `escape_progress_coef` tuning) can push `herds (26.9%)`, `escape (46.8%, 0% death / 53% TO)`, and `ruinsnightmare (31%)` much higher before distillation.

### Next Steps Immediately After Restart

1. **Optional Quick Teacher Polish (`v2_rl_15hz_r2`, ~20–25 min on RTX 3070 @ `~11k SPS`) — OR Distill Directly from `v2_rl_15hz/best.pt`:**
   - Warm-start from `.local/combat_train/v2_rl_15hz/best.pt` (`u=90`) with tighter KL/PFSP (`pfsp_max_weight=2.0`, `lr=1.5e-5 -> 3e-6`) + tuned `escape` / `herds` (`beefalo_pair`) / `ruinsnightmare` focus to lift `herds` (`26.9% -> 60%+`), `escape` (`46.8% -> 80%+`), and `ruinsnightmare` (`31% -> 80%+`) without losing `96.8%` Singles (`1.23h`) or `90.1%` Waves.
2. **Distill & RL-Polish Native-Lua `int8 RK` Student (`~15–20 min` on RTX 3070):**
   - Forward-KL + fake-`int8` QAT distillation of the winning `15 Hz` teacher into `DeepSets d64/h128 + GRU` (`146.5k` params, `sim/combat_train/lua_student.py`) at `15 Hz / 55±30 ms` RTT, followed by fast `15 Hz / 55±30 ms` Outcome RL + QAT polish (`~25–30k SPS` on FastStack!).
   - Verify full `1,511`-ep `15 Hz` Balanced Val + 32-case Standoff Probe + Verb Census + fresh Behavior Checker Red-Team Audit + One-Shot Locked `test.bin` evaluation.
   - Export `python -m sim.combat_train.export_lua` -> `mod/scripts/dst_mcp/combat_lua_weights.lua` (`< 170 KB` zipped), verify `100/100` argmax parity & `< 2.5 ms` `step_frame` inside installed DST Lua 5.1.4 VM (`test_lua_student.py`), and install Adapter `0.22.2` + weights via `npm run install:mod`.
3. **Live Windows Steam DST + OBS A/B Parity Trials (`--backend lua` `15 Hz` vs `--backend legacy`, Lag Compensation OFF):**
   - Run controlled trials on isolated clean `86u` arena `.local/combat-trials/rl-ab-02` with local OBS recordings across core matchups (`tallbird`, `beefalo`, `knight`, `bishop`, `clockwork_pair`, `beefalo_pair`, `spider_warrior`, `frankenpig_house`, `shadow_pair`, `hound_wave`, `worm_wave`, `evade_ruins`) plus the 4 new `combat_v2` fixtures (`low_armor_craft`, `low_dur_weapon`, `beefalo_meat_hunt`, `long_wave_gauntlet`).
   - Measure live Lua in-frame inference time (`~2 ms`) and true client->server RPC latency in live traces to confirm sim-to-real parity.
4. **Retire `mod/scripts/dst_mcp/combat.lua` (ONLY After Live Trials Pass Across the Matrix):**
   - Extract ~200 lines of non-combat infrastructure (session/autonomy ownership, manual takeover, `observation.local_control`, `floor_escape` cave-in sidestep) from `combat.lua` into `mod/scripts/dst_mcp/control.lua`, route transit ambush/passage through `combat_rl` (`lua`), flip default backend to native Lua, verify survival/transit integration, cleanly `git rm mod/scripts/dst_mcp/combat.lua`, re-run full test suites + live smoke check, and commit on `main`.

---

## General DST RL Combat Module (`combat_v1`, `SIM_SEMANTICS_REV = 7`, Adapter `0.20.5`) — Overnight Dual-Machine Campaign & Round 1–3 Live Steam A/B Handoff (December 26, 2026)

**Built, truth-gated, dual-machine converged, one-shot held-out tested, and live-verified across three rounds of real Windows Steam DST Build `768999` controlled A/B trials (`Lag Compensation OFF`) a unified Entity-Attention + GRU-384 + Pointer-Target RL combat policy (`combat_v1`, `OBS_DIM = 840`, `MOVE_ACTIONS = 17`, `VERB_ACTIONS = 40`, `<1 ms` CUDA inference) covering 40 DST species and 67 active combat scenarios (`singles`, `groups`, `herds`, `waves`, `ruins`, `escape`; `sid 24 = s1_monkey_normal` excluded). `mod/scripts/dst_mcp/combat.lua` remains 100% untouched (`SHA-256 = 53f0e02f5675beea7ac773aaa0f0bcbed9520fa81f3dd93dc06783b3ed5f8d55`) and is honestly retained pending `SIM_SEMANTICS_REV = 8` until live `clockwork_pair` wins and `low_damage_win` hit margins match or beat legacy across the full matrix.**

### Exact Verified State (`main`, local-only ahead of `origin/main` — NOT Pushed)

- **Key Campaign Commits:**
  - `7f93afc`: Initial `combat_v1` ontology, Rust sim (`sim/dst-combat-sim`), Python RL stack (`sim/combat_train`), HTML5 replay viewer (`sim/combat_viewer`), and MCP/Lua integration.
  - `2d91749`: `SIM_SEMANTICS_REV = 4` unified DST Build `768999` parity across Rust, Python, and Lua.
  - `66ffb3a`: `SIM_SEMANTICS_REV = 5` scenario-trial alignment, Codex §6 fixes, and `gamma = 0.999`.
  - `7864bb3` / `4dff9ad`: Stage 3 kickstart BC, upgraded `ScriptedBaseline`, wall-push/unengaged-stall shaping, and `--backend rl` wiring for `frankenpig_house`.
  - `f08d029`: `SIM_SEMANTICS_REV = 6` parity + hazard/escape vetoes + Adapter `0.20.1`.
  - `4f516e6` -> `7243492`: Adapter `0.20.2` Codex-verified live harness handoff, scoped disarm, escape scoring, and unconditional restore disarm.
  - `c133f73`: 100% client-visible once-per-episode `HwmMilestoneTracker` (Beefalo herd-split `M1/M2/M3` + multi-mob clean first-kill), 2-phase KL schedule (`compute_scheduled_kl`), and `cosine_lr` in `sim/combat_train/ppo.py`.
  - `92519fd`: Adapter `0.20.3` ambient-mob filtering, completed activation re-arm guard, and restore disarm.
  - `61d3db4`: **`SIM_SEMANTICS_REV = 7` + Adapter `0.20.4`** bundling Round-1 live Steam parity fixes (Knight `2.0s` retroactive hit-recovery super-armor + walking `RunAway`, Tallbird `32u` & Clockwork `40u` home-leash, uniform 16-dir `flee_bearing` + live-exact `22u`/`14u`/`6u` `EvadeAndEscape`, live-trial Axe kits on `s3_hound_wave_4` / `s3_depthworm_wave_2` / `s2_shadow_pair`, `175 ± 65ms` train RTT, `houndfire` child `"fire"` FX dedup, `combat_backend="rl"` legacy suppression, and `86u` clean-arena exclusion).
  - `e9a8cc9`: `P0-2` live `EvadeAndEscape` alignment (`active_s >= 1.0` before `clear_since` accumulation + `escaped_proj >= 6.0` in both `mod/modmain.lua` and `sim/combat_train/serve.py`).
  - `218380c`: **Adapter `0.20.5`** (`inflight_count` cap `2 -> 4` + `resp.stale` guard in `mod/modmain.lua`, `HTTP/1.1` `Connection: keep-alive` + `TCP_NODELAY` in `sim/combat_train/serve.py`, and `ObservedBeefaloPair` post-split `GUID` rebinding in `scripts/beefalo-pair.mjs`).
- **Frozen Schema & Engine Locks (`SIM_SEMANTICS_REV = 7`):**
  - `OBS_SCHEMA_HASH = 0x979c26400f3bd3f6` (unchanged across `rev 6 -> rev 7`; direct cross-rev warm-start verified)
  - `ENGINE_FINGERPRINT = 0x9b3ec38f75bd4c85` (`SIM_SEMANTICS_REV = 7`)
  - Installed Adapter: **`0.20.5`** (`mod/modmain.lua` SHA-256 `c04fcc5d36f62358a5692864086bd8dfbecbf32573e8d16bf771834436b3524f`, installed locally; `mod/scripts/dst_mcp/combat.lua` untouched at `53f0e02f5675beea7ac773aaa0f0bcbed9520fa81f3dd93dc06783b3ed5f8d55`; **Lag Compensation OFF**).
- **Automated Verification (`218380c`):**
  - Rust release (`sim/dst-combat-sim`): **20/20 Truth Gate PASS** (`0` warnings, `obs=0x979c26400f3bd3f6`, `fp=0x9b3ec38f75bd4c85`).
  - Python (`sim/combat_train/test_combat_train.py`): **23/23 PASS** against live `rev 7` `dst_combat_sim.dll` + `TestServeHTTP` `HTTP/1.1 keep-alive` verified.
  - Node + installed-game Lua (`node --test`): **753/755 PASS** (`0` failed, `2` expected macOS skips).
  - Runtime teardown: Dedicated server saved & stopped cleanly; Steam DST, OBS, MCP bridge, and policy server stopped with zero orphaned processes.

### Simulator Convergence & One-Shot Locked Held-Out Test (`1,394`-ep Balanced 6-Tier, `185ms` RTT, `det=True`, `max_steps=None`)

*All `val.bin` and `test.bin` results below are simulator evaluations (`action_ok = 100.00%`, `takeover = 0.00%`), strictly separated from live Steam DST gameplay results in the next table. Locked `test.bin` (673 unseen worlds/arenas, SHA-256 `971a96df39c5...`) was evaluated once on the final two `rev 7` champions.*

| Checkpoint / Milestone | Rev | Split (`n=1,394`) | Overall Win% | Avg Hits | Singles | Groups | Herds | Waves | Ruins | Escape | Notes / Standoff Probe |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `stage3_rev6_rl_r4/best.pt` (`h256`) | `rev 6` | Val | `83.86%` | `4.96` | `94.7%` | `84.7%` | `35.9%` | `88.1%` | `86.4%` | `94.9%` | Baseline `h256` before `d128/h384` + HWM upgrade. |
| `stage3_rev6_d384_r6_split/best.pt` | `rev 6` | Val | `87.88%` | `4.00` | `95.7%` | `81.2%` | `55.1%` | `85.6%` | `85.7%` | `100.0%` | RTX 3070 `h384` + HWM; `17/18` active verbs; used in Live Round-1. |
| `mac_rev6_r2_converge/best.pt` | `rev 6` | Val | **`90.75%`** | **`3.39`** | `98.7%` | `89.6%` | `46.2%` | `95.0%` | `91.6%` | `99.4%` | Peak `rev 6` Val (`1,265/1,394`) before strict `rev 7` live-parity tightening. |
| `win_rev7_d384_r1/snap_u0480.pt` (`kl=0`) | `rev 7` | Val | `84.36%` | `3.95` | `99.2%` | `92.4%` | `41.7%` | `94.4%` | `81.8%` | `52.6%` | Pure RL warm-start (RTX 3070, zero Delta-BC); `8/8` core (`27/32` 4-dir) standoff PASS; `55.6%` `clockwork_trio_2axe`, `90.6%` Axe `3x worm_wave`. |
| `mac_rev7_d384_r1/snap_u0040.pt` | `rev 7` | Val | `87.23%` | **`3.41`** | `97.9%` | `91.7%` | **`66.7%`** | `85.6%` | `91.6%` | `62.2%` | Lowest `rev 7` hits (`1.71h` singles) + all-time `rev 7` herds (`86.5%` day); `4/8` (`15/32`) standoff. |
| **`mac_rev7_d384_r1/best.pt`** (`u=320`) | **`rev 7`** | **Val** | **`87.52%`** | `4.04` | **`99.2%`** | **`94.4%`** | `50.6%` | `91.2%` | **`93.5%`** | `61.5%` | Peak `rev 7` Val (`1,220/1,394`); `66.7%` `clockwork_trio_2axe`, `77.3%` `ruins_cms`; used in Live Round-2 (`2/8` standoff FAIL). |
| **`mac_rev7_d384_r1/best.pt`** (`u=320`) | **`rev 7`** | **LOCKED TEST** | **`87.23%`** | `4.10` | **`98.1%`** | `94.4%` | **`54.5%`** | `90.6%` | **`92.9%`** | **`60.9%`** | **`1,216/1,394` (`-0.29 pp` Val->Test gap — zero overfitting!)**; `100%` `hound_wave_4`. |
| `mac_rev7_d384_r2_converge/best.pt` (`u=40`) | `rev 7` | Val | `87.02%` | `3.59` | `97.1%` | `91.7%` | `61.5%` | `85.6%` | `92.9%` | `63.5%` | 4-teacher `rev 7` BC + RL (`7.8%` TO, `PICKUP_GROUND_GEAR` unburied); `1/8` (`8/32`) standoff FAIL. |
| **`mac_rev7_d384_r2_converge/snap_u0360.pt`** (`kl=0`) | **`rev 7`** | **Val** | `85.15%` | `3.65` | `97.6%` | `93.8%` | `33.3%` | **`95.6%`** | **`93.5%`** | `60.3%` | Pure untethered `kl=0`; **`4/4` `engage_target` (`6/8` core, `28/32` 4-dir) standoff PASS**; used in Live Round-3. |
| **`mac_rev7_d384_r2_converge/snap_u0360.pt`** (`kl=0`) | **`rev 7`** | **LOCKED TEST** | **`84.22%`** | **`3.70`** | `97.4%` | **`95.1%`** | `35.3%` | `90.6%` | **`92.9%`** | `55.1%` | **`1,174/1,394` (`-0.93 pp` Val->Test gap!)**; `groups 3.78h`, `s2_clockwork_trio_2axe 66.7%`, `s3_depthworm_wave_2 93.8%@1.53h`. |

### Live Steam DST Controlled Trial Progression (Round 1 -> Round 2 -> Round 3, Build `768999`, Lag Comp OFF)

*All live trials ran on real Windows Steam DST + dedicated server via `scripts/combat-trial.mjs` (controlled trials, NOT ordinary survival acceptance). Round-2 and Round-3 ran on clean `86u` beehive/pond/den-free `.local/combat-trials/rl-ab-02` (`0/59` arena isolation errors). **47 local OBS clips** were recorded across Rounds 1–3 (`20` `r1-*.mp4` + `21` `r2-*.mp4` + `6` `r3-*.mp4`) for direct visual A/B inspection.*

- **`0.20.5` Live Hardware Telemetry (`rl-ab-02/client.jsonl`):** Raising `combat_rl.inflight_count` from `2 -> 4` + upgrading `sim/combat_train/serve.py` to `HTTP/1.1` `Connection: keep-alive` + `TCP_NODELAY` locked live cadence at **`9.997 Hz`** (`0%` dropped ticks across `2,908` active obs vs `8.914 Hz` / `10.9%` dropped ticks in `0.20.4`) and cut localhost `QueryServer` latency across the entire distribution (**`p50: 137.2 -> 121.8 ms`, `p90: 221.9 -> 205.5 ms`, `p95: 237.4 -> 219.7 ms`, `max: 272.2 -> 239.9 ms`**).

| Scenario (Live Steam `rl` unless noted) | Round-1 (`rev 6`, `0.20.3`, `r6_split`) | Round-2 (`rev 7` `mac_r1/best`, `0.20.4`) | Round-3 (`rev 7` `mac_r2/u0360`, `0.20.5`) | Legacy A/B Reference (`rl-ab-02`, `0.20.4`) |
|---|---|---|---|---|
| `spider` | `1/1` `low_damage_win` (`0h`, `13.4s`) | **`1/1` `low_damage_win` (`0h`, `5.0s`)** | — | — |
| `worm` | `2/2` `low_damage_win` (`0h`/`0h`, `84/123s`) | **`2/2` `low_damage_win` (`0h`/`1h`, `50/47s`, ~2× faster)** | — | — |
| `bishop` | `2/2` `low_damage_win` (`0h`/`0h`, `31/34s`) | `0/2` `180s` freeze (`d>=12u tgt=False` OOD) | **`2/2` `low_damage_win` (`0h`/`0h`, `31.1s`/`28.4s`)** | — |
| `knight` | R1 `1/1` (`14h`, `143.5s`); R2 unscored | R1 `win` (`10h`, `58.7s`); R2 TO (`175s` freeze) | R1 **`win` (`8h`, `38.6s` fastest)**; R2 TO (`0h`, `d=16 +z`) | — |
| `tallbird` | `1/2` kill (`5h` / `3h` TO) | `1/2` kill (`10h` death / `9h` kill) | **`2/2` kills (`9h`/`7h`, `115s`/`75s`)** | `2/2` kill (`5h`/`8h`, `36/40s`) |
| `beefalo` | unscored (arena contamination) | `2/2` kills (`4h`/`3h`, `32/57s`) | **`2/2` kills (`5h`/`5h`, `27.1s`/`28.8s`, faster than legacy)** | `2/2` `low_damage_win` (`0h`/`0h`, `31/32s`) |
| `frankenpig_house` | `0/2` timeout (legacy conflict) | **`2/2` kills (`7h`/`7h`, `20.6s`/`21.4s` — beats legacy!)** | — | `0/2` (`failed`/`timeout`, `0/1` kills) |
| `monkey_nightmare` | `2/2` kill | `2/2` kill (`2h`/`2h`, `6.6s`/`6.8s`) | — | — |
| `spiders` (`3x`) | `1/2` (`0h`, `24.9s` / premature exit) | **`2/2` `low_damage_win` (`1h`/`0h`, `11.4s`/`13.2s`)** | — | — |
| `spider_warrior` (`3x`) | unscored | `2/2` `3/3` kills (`7h`/`8h`, `20s`) | — | `2/2` `low_damage_win` (`2h`/`1h`, `20/21s`) |
| `shadow_pair` (`Axe`) | `0/2` death (`1/2`, `18h`) | **`2/2` full `win` (`8h`/`6h`, `41.7s`/`40.9s`)** | — | — |
| `hound_wave` (`4x`, `Axe`) | `0/2` death (`2/4`, fire roast) | **`2/2` full `4/4` clear (`8h`/`12h`, `19.5s`/`22.8s`, `0` fire dmg!)** | — | — |
| `worm_wave` (`3x`, `Axe`) | `0/2` death (`0/3`) | **`2/2` full `3/3` clear (`5h`/`4h`, `237s`/`133s`, fist finish!)** | — | — |
| `clockwork_pair` | `0/2` death (`0/2`, `1/2`) | R1 `180s` freeze; R2 death (`1/2`, `75s`) | `0` freezes; killed Bishop `2/2`, death vs Knight (`11h`/`11h`) | `2/2` `low_damage_win` (`2h`/`0h`, `113/109s`) |
| `beefalo_pair` | unscored | `2/2` clean `60–71u` splits + kill #1; GUID re-rep blocked #2 | **`2/2` full `2/2` kills (`11h`/`12h`, `92s`/`126s`) via `0.20.5` GUID rebind** | `2/2` kills (`3h` / `1h` `low_damage_win`, `79/89s`) |
| `bunnyman_pair` | — | R1 death (`0/2`); R2 `1/2` (fleeing #2 left client replication) | — | — |
| `evade_ruins` | R1 `low_damage_win`; R2 `-48u` TO | R1 `0h` TO (`248u` perp); **R2 `+30.3u` `low_damage_win` (`2h`, 2 Rook-FF)** | — | — |

### Concrete `SIM_SEMANTICS_REV = 8` Roadmap (Prerequisites to Retire `mod/scripts/dst_mcp/combat.lua`)

1. **Cure Remaining `d >= 12u tgt=False` Standoff & Clockwork Parity (`sim/dst-combat-sim/src/{scenarios,mobs}.rs`):** Widen Stage-1 spawn range from `5.5..11.0u` to **`5.5..17.0u`** with `50%` `pre_aggro=false` and randomized `EngageTarget`/`ClearHostiles` (eliminating `knight d=16 +z` standoff & `ruins_cms` `21–26u` sleeping-clockwork freeze), fix `#219` `P0-1` Clockwork `KeepTarget` to test target-to-home `>= 40u` (and passive retarget home check at `10u`/`12u`), and fix `P1-1` running Rook `RookPawLoop` exemption.
2. **Match Measured Live End-to-End RTT (`sim/dst-combat-sim` + `sim/combat_train/ppo.py`):** Widen training RTT to **`[150, 290]ms`** (`mean ~220ms`) to span the directly measured live `122–240 ms` `QueryServer` callback + `~50 ms` server RPC delay (`~170–290 ms` total reaction delay), tightening melee dodge timing on `tallbird`, `beefalo`, `knight`, `spider_warrior`, and `clockwork_pair`.
3. **Close Live `clockwork_pair`, `bunnyman_pair`, & `low_damage_win` Hit Margins:** Add live-exact `2x bunnyman + Axe + armorwood` scenario and `#219` `P1-2` distinct `targets_out_of_range` / `lost_target` receipt when a non-dead explicit target leaves client replication; push single-mob hits toward `<= 1.0h` and `clockwork_pair` to repeatable `2/2` low-damage wins while preserving `herds >= 70%` (`beefalo_pair_day` + `beefalo_pair_dusk_night`) during untethered RL.
4. **Unbury Remaining Rare Survival Verbs & Clean Up PPO Edge Cases:** Restore and retain the 6 buried rare verbs (`UNEQUIP_HANDS`, `PICKUP_GROUND_GEAR`, `PICKUP_TORCH` recovery after `TOSS_TORCH`, `REFUEL_LANTERN`, `EAT_HEAL_MEAT`, `CRAFT_FOOTBALLHAT`) through untethered RL, refine `HwmMilestoneTracker` attribution (`P0-3`), and restore the frozen KL reference model on `--resume` (`P1-3`).

---

## Merged Main (`0.19.69`): MapUNet PC Toys Ready + `SIM_SEMANTICS_REV = 12` Ancient Guardian RL Pause State (December 25, 2026)

**Merged `origin/main` (`5d4f3fe`, 1:1 tile `MapUNet` + `poi_watch`) with our local Windows PC `SIM_SEMANTICS_REV = 12` Ancient Guardian RL branch (`39a923b..454e8a5`), combining both `0.19.68` mod features (`poi_watch` + native `CanEntitySeeTarget` `can_see` on AG/shadows) cleanly into adapter `0.19.69` (`mod/modmain.lua` SHA-256 `88F133C11F96250575B9B5B4E934C62ACAB45BA212265F576E0CB75B3258C36A`, installed locally; `mod/scripts/dst_mcp/combat.lua` completely untouched at `53F0E02F5675BEEA7AC773AAA0F0BCBED9520FA81F3DD93DC06783B3ED5F8D55`). Operator requested pausing the AG RL campaign here to switch focus to the new `MapUNet` / `poi_watch` exploration tools on Windows PC.**

### `SIM_SEMANTICS_REV = 12` Ancient Guardian RL Summary & Pause State

- **Sim & Obs Parity Fixes Landed (zero change to 196-float `obs_schema_hash = 0x1450_6574_103c_945d`, `engine_fingerprint = 0x1d52_1470_6eb6_f0bc`):**
  1. **Native client `can_see` (`04bffea`, `3dc044a`):** Adapter emits `CanEntitySeeTarget(player, ent)` on AG and shadows; [sim/train/dataset.py](../sim/train/dataset.py) mirrors `obs.rs` for both `verb_mask` and shadow `obs[95+9k+7]` (`can_see`) and forces `barrier = 0.0` on falling `ruins_cavein_obstacle`s.
  2. **Off-arena corridor `flower_cave` dark-thrashing fix (`816bc3d`):** Bounded `fl_entries` (`obs[150..156]`) to `FLOWER_OBS_RANGE = 18.0u` (preserving full `ambient_lights` for visibility fallback), eliminating OOD north-corridor flowers (`19–32u`) that triggered `178` dark-window `EQUIP_HAMBAT` swaps in Trial #46 -> cut live hand swaps **`5–7×`** (`178 → 14–54`) and unlocked `10–20×` clean `DROP_LANTERN` / `PICKUP_LANTERN` cycles per live fight.
  3. **Monotonic AG `obs[56]` stun/windup timer (`16af764`):** Real DST flips `ag.anim` between `stun_loop ↔ stun_hit` on every melee hit (`253` bogus resets in Trial #53) and splits `atk_pre → paw_loop`. Keeping `ag_anim_start_t` continuous within unified sim states cut counterfactual late-stun (`>= 4.0s`) `ATTACK_AG` overstay `-17.6%` (`97.3% → 79.7%`) and lowered live AG hits (`1` in Trial #59, `3` in `11m 33s` Trial #61).
  4. **PPO shaping (`39a923b`, `8650f84`, `454e8a5`):** Added `--stun-close-bonus`, `--tentacle-unemerged-mult`, `--dark-unequip-pen`, tightened over-refuel threshold to `78%`, and added strictly client-visible non-farmable `--shadow-atk-prox-pen` (pre-impact windup `< 0.533s` only) and `--cavein-prox-pen` in [sim/train/ppo.py](../sim/train/ppo.py).
- **Top Local `rev 12` Checkpoints (`.local/train/ppo/`, gitignored; all evaluated deterministically on Day 9.74 World 7):**
  - **`gru256_v12_ppo_r11/best.pt` (`upd 150`) — All-time Locked Test record (`n=200`, 200ms RTT):** **`42.5%` Overall Win / `46.0%` Kill (`47.0%` Spiders=ON Win / `50.0%` ON Kill, `38%` OFF Win / `42%` OFF Kill)**, `97.0%` P2, `8,679` mean dmg, **`Ret = +0.58` (`+1.51` ON — first positive Locked Test return)**, `ag = 3.23`, `tentacle = 1.78`, `charlie = 0.01`, `spider = 0.01`. Local `80ms` RTT World 7 (`N=64`): **`46.9%` Kill**, `100%` P2, `8,762` dmg, `ag = 3.00`.
  - **`gru256_v12_ppo_r13/best.pt` (`upd 50`) — All-time Val record (`n=100`, 200ms RTT):** **`45.0%` Win / `51.0%` Kill (`48%` ON Win / `56%` ON Kill)**, `8,974` dmg, `Ret = +1.02`, `0.00` Charlie. Locked Test (`n=200`): `39.5%` Win / `43.0%` Kill, **new low `ag = 2.90`**, `0.00` Charlie. Local `80ms` RTT (`N=64`): **`46.9%` Kill**, **all-time high `8,906` dmg**, **all-time low `tentacle = 1.58`**.
  - **`gru256_v12_ppo_r10/best.pt` (`upd 175`) — Fastest live DPS:** Locked Test `36%` ON Win / `38%` ON Kill (`437s` mean); local `80ms` RTT `34.4%` Kill (`8,597` dmg, `447s`).
  - **`gru256_v12_ppo_r14/best.pt` (`upd 125`) — Lowest `80ms` AG hits + zero over-refuel:** Val `40.0%` Win / `41.0%` Kill (`44%` ON Win, `100%` chest conversion, `bulbs_left = 16.0`); Locked Test `35.5%` Win / `39.5%` Kill; `80ms` RTT `39.1%` Kill, **`ag = 2.73`**, `0.00` Charlie.
  - **`GRU-512` DAgger (`gru512_v12_dagger_r11_360/dagger_gru_512.pt`, `360` rounds / `2.95M` steps):** Reached `41.0%` Val / `34.0%` Test Win before RL; PPO fine-tuning (`r1`/`r2`) stayed passive live (`Trial #50`).
  - **`ScriptedBaseline` (`baseline.rs`) Locked Test (`n=200` on `rev 12`):** `0.0%` Win / `0.0%` Kill, `39.0%` P2, `3,555` dmg.
- **Live Steam DST Milestones Through Trial #62 (Real Windows Steam Build 768736, Lag Comp OFF, `combat.lua` DISARMED — 0 live RL kills yet, all outcomes `wilson_died`):**
  - **Best live damage:** Trial #51 (`rl-gru256-v12-trial-31.jsonl`, `r10` + `816bc3d`): **`239` Ham Bat swings (`~9,373 / 10,000` dmg — ~6% AG HP left)**, `578s`, `11× DROP_LANTERN / 13× PICKUP_LANTERN`, `0` tentacle hits in final 5 min.
  - **Fastest live Phase 2:** Trial #53 (`trial-33`, `r10` + `816bc3d`): **`p2 = 130.6s` (`2m 10s`, `150 HP` untouched through `01:35`)**, `~8,594` dmg, `20× DROP_LANTERN / 18× PICKUP_LANTERN`.
  - **Longest live survival:** Trial #61 (`trial-41`, `r10` + `16af764`): **`693.8s` (`11m 33s`)**, `ag = 3`, `tent = 2`, `20× DROP_LANTERN / 23× PICKUP_LANTERN`, `1× REFUEL_LANTERN`, `~7,216` dmg.
  - **Final trial before pause:** Trial #62 (`trial-42`, `r11` + `16af764`): `594.3s`, `p2 = 279.6s`, `198` AG swings (`~7,863` dmg), `1` tentacle hit, `1` cave-in hit, `68 HP` at `08:46`.
  - **Exact remaining sim-to-real finding for any future AG RL resumption:** In live World 7, AG spawns in `idle → taunt` for `~3.0s` before aggroing (once Wilson walks within `~14u`), whereas `guardian.rs` spawns AG already aggroed in `Walk` (`paw_loop` at `t = 0.03s`). Walking straight north during `idle/taunt` puts Wilson `~8.6u` from AG when `atk_pre → paw_loop` starts, causing a recurring `-20 HP` opening `gore` at `t = 5.1–6.8s` (~75% of live trials). Modeling AG's `idle → taunt` spawn wake-up in `guardian.rs` (`rev 13`) would eliminate that opening tax immediately.
- **Clean Runtime & Automated Verification State (Merged `main`, adapter `0.19.69` installed):**
  - Steam DST, dedicated server, MCP bridge, policy server, and all GPU training processes cleanly stopped; `.local/` untouched and gitignored.
  - Fixed two real Windows-only test issues from `origin/main`'s `MapUNet` watchdog suite: `WinError 10054` (`ConnectionResetError`) on Job Object socket teardown in [map_model/tests/test_map_model.py](../map_model/tests/test_map_model.py) and libuv Job Object pre-emption / `ECONNRESET` handling in [test/map-predictor.test.mjs](../test/map-predictor.test.mjs) (split into launcher-kill orphan check + independent sibling `arm_parent_exit_watchdog` `WATCHDOG_INTERRUPTED` proof).
  - **Tests verified on native Windows PC (RTX 3070 CUDA):** **741/741 Node + installed-game Lua passed** (`0` failed, `2` expected Windows symlink skips; full `npm test` `740/741` + `9/9` `test/map-predictor.test.mjs` after fix), **`11/11` `map_model` Python tests passed**, **`44/44` `sim/train` Python + CUDA tests passed**.
  - **Ready to play with the new `MapUNet` + `poi_watch` toys on Windows PC** (see checklist directly below; note installed adapter is now `0.19.69`, superseding `0.19.68` with both `poi_watch` and native `can_see`).

---

## 1:1 Tile MapUNet Biome & POI Prediction, Dynamic `poi_watch` (`0.19.68` → merged `0.19.69`) & PC Live-Verification Handoff (December 25, 2026)

**Implemented and trained the full offline dataset generator, 1:1 native-tile Residual UNets for both Overworld (`surface`, 43 targets) and Caves (`caves`, 38 targets), expected-travel-time frontier ranker, loopback PyTorch inference server (`127.0.0.1:8768`), dynamic client mod `poi_watch` (`0.19.68`), and `dst-mcp` engine integration (`dst_predict_map`, `dst_watch_pois`, `find_poi`, and automatic need-scoped frontier scoring in `src/survival.mjs`). Live Steam client + dedicated server gameplay verification is moving to the Windows PC where DST runs faster.**

### What Was Delivered & Verified

1. **10,000-Map Offline Dataset & Polished `map-unet-v2` MPS Checkpoints (`map_model/`):**
   - Generated `5,000` Overworld + `5,000` Caves default survival worlds offline via `dontstarve_dedicated_server_nullrenderer` (`0` failures), filtered `44` rare `>512` worldgen outliers (`10` surface, `34` caves) into deterministic shard-independent 90/5/5 splits (`surface`: `4,490 / 250 / 250`; `caves`: `4,470 / 248 / 248`), padded cleanly to `PAD_SIZE = 512` (`FORMAT_VERSION = 2`, `TAXONOMY_HASH = 3ad1b680272899b5`) using exact DST `GetTileCoordsAtPoint` alignment (`0` impassable POIs). Published publicly as SHA-256-verified POSIX tarballs (`surface.tar`, `caves.tar`, `splits.json`, `manifest.json`) at [`0xflicker/dst-mcp-map-dataset`](https://huggingface.co/datasets/0xflicker/dst-mcp-map-dataset) (tag `map-dataset-v1`; see [`docs/MAP_UNET.md`](MAP_UNET.md#provisioning-the-10000-map-dataset-localmap_dataset) for Windows PowerShell and `hf` sync commands).
   - Trained & polished two 9.76M-param `MapUNet` checkpoints on Apple MPS (`bf16`, GPU-side `PoiTargetSmoother`, initial 30-epoch runs selecting Overworld `ep 29` and Caves `ep 30` followed by 40 warm-cosine-restart polishing epochs each with `batch_size=2 × grad_accum=4`, `lr=6e-4 → 3e-5`, zero overfitting — published as **`map-unet-v2`**):
     - **Overworld (`.local/map_model/surface_unet.pt`, ep 69):** `val_loss = 0.5237` (250-map test `0.5159` vs `v1` `0.5299`), test `fog_mIoU = 0.2425` (vs `v1` `0.2319`); 100-map test peak localization (`top-1` / `top-3` tiles): `pighouse 23.1t/10.0t`, `gold_rock 18.4t/8.4t`, `oasis 103.0t/76.3t`, `pigking 114.6t/88.5t`.
     - **Caves (`.local/map_model/caves_unet.pt`, ep 70):** `val_loss = 0.5682` (248-map test `0.5717` vs `v1` `0.5808`), test `fog_mIoU = 0.1389` (vs `v1` `0.1348`); 100-map test peak localization: `lightbulb 5.1t/1.7t`, `glowberry 18.5t/7.5t`, `ancient_altar 51.0t/32.1t`, `ancient_guardian 126.6t/102.2t`.
2. **Expected-Travel-Time Frontier Ranker & 50-Map Held-Out Test Benchmarks (`map_model/frontier_planner.py`, `eval_travel.py`):**
   - Exact 1:1 8-connected geodesic Dijkstra (no corner-cutting, `1.3×` road speed bonus) paired with median fog-floor subtraction (keeping sparse boundary fog blocks eligible), mean+max 4×4 pooling, peak sharpening (`γ=3.0`, `top_q=0.30`), and inverse squared total travel cost (`walk + 1.8·d_fog + 12`).
   - Strict revealed-only 50-map held-out test benchmarks (`map-unet-v2`, 120-step budget; travel reductions report mean road-adjusted travel distance on paired episodes where both policies succeeded):
     - **Overworld (`ep 69`):** `poi_pigking` **`38/50` (76%) vs `7/50` (14%, 5.4×)** (`+12 pp` vs `v1`); `poi_oasis` **`30/50` vs `8/50` (3.8×, `-61.9%` paired travel)**; `poi_pighouse` **`49/50` vs `40/50` (`-38.8%` paired travel)**; `poi_gold_rock` **`50/50` vs `48/50` (`-35.5%` paired travel)**.
     - **Caves (`ep 70`):** `poi_ancient_altar` **`29/50` (58%) vs `0/50`** (`+12 pp` vs `v1`); `poi_ancient_guardian` **`4/50` vs `0/50`** (`2×` vs `v1`); `poi_glowberry` **`36/50` vs `29/50` (`-73.7%` paired travel)**; `poi_lightbulb` **`50/50` (`-92.3%` paired travel)**.
3. **Dynamic `poi_watch` (`0.19.68`), Cross-Platform `map:*` Launcher & MCP Integration:**
   - Adapter **`0.19.68`** (`mod/modmain.lua` SHA-256 `f856db9042742165ced2180c39ae3c93b1f68b481ba8f772c7e999ffe4237a62`; `mod/scripts/dst_mcp/combat.lua` completely untouched at `53f0e02f5675beea7ac773aaa0f0bcbed9520fa81f3dd93dc06783b3ed5f8d55`): adds `"poi_watch"` capability, runtime-synced `poi_watch` list (cap 64), isolated `observation.watched_pois`, and echoed `observation.poi_watch`.
   - `map_model/serve.py`: loopback-only `127.0.0.1:8768`, Host/Origin checks, pre-body `BoundedSemaphore(2)` admission, device-scoped `supports_bf16` + `torch.cuda.device`, and synchronized MPS/CUDA startup warmup.
   - `scripts/map-python.mjs`, `scripts/map-download.mjs` + `package.json`: cross-platform Python venv launcher (`npm run map:serve|generate|train|eval`) supporting Windows `.local/venv/Scripts/python.exe`, macOS/Linux `.local/venv/bin/python`, and `DST_MAP_PYTHON`, plus `npm run map:download` pulling SHA-256-verified pretrained checkpoints from Hugging Face ([`0xflicker/dst-mcp-models`](https://huggingface.co/0xflicker/dst-mcp-models), tag `map-unet-v2`) using Node >= 22 built-ins.
   - `src/map-predictor.mjs`, `src/bridge.mjs`, `src/survival.mjs`, `src/tasks.mjs`, `src/tools.mjs`: added `dst_predict_map`, `dst_watch_pois`, `find_poi` goal (`poi_*` over `biome_*` precedence, custom watched prefabs, delayed Lua ack wait), need-scoped frontier bonus in `explore()`, `2500 ms` loopback client timeout, and graceful offline fallback.
   - Documentation & compact README examples: added [`docs/MAP_UNET.md`](MAP_UNET.md), updated [`README.md`](../README.md) with compact Pig King (`494 KB`) & Ancient Pseudoscience Station (`807 KB`) animated GIFs under `docs/media/`.

### Automated & Loopback Verification State (Live Steam Gameplay Pending on PC)

- **Python `map_model` tests (`map_model/tests/test_map_model.py`):** **11/11 passed** (taxonomy aliases, odd/even tile roundtrip, nested/quoted entity parsing, zero-leakage fog + unrevealed spawn, checkpoint shard/vocab validation, sealed-wall & sparse-fog frontier ranking, NaN rejection, heterogeneous CUDA BF16 & warmup sync, Win32 Job Object failure/forced-exit grandchild teardown, interrupted host-lock retention, and HTTP `/predict` bounds & `@torch.no_grad()`).
- **Node + installed-game Lua tests (`npm test`):** **748 passed, 0 failed** (including `test/map-predictor.test.mjs`, `test/map-download.test.mjs`, `test/tools.test.mjs`, `test/mod.test.mjs` with `poi_watch` Lua sandbox checks, `resolveMapPython` Windows/macOS fixtures, `map-python.mjs` SIGTERM forwarding / exit-code propagation, and `map-download.mjs` pinned/redirect/auth/symlink/conflict/timeout checks).
- **Loopback `map:serve` + MCP E2E (Apple MPS):** Loaded both trained checkpoints (`surface` ep 29, `caves` ep 30), verified `/health`, `dst_watch_pois`, `dst_predict_map` (with ranked frontiers + `render_png: true`), and `dst_plan` (`find_poi`) at **83 ms** Overworld (6,348 tiles, 4 targets) / **72 ms** Caves (6,354 tiles, 6 targets).
- **Pre-Delivery Codex Code Reviews (`gpt-6.3-astra`, medium reasoning):** 5 completed review cycles across `767bfdb..5d4f3fe` (core ML pipeline & MCP integration, dynamic `poi_watch`, expected-travel-time frontier ranker, `map:serve` warmup/timeout, and Windows launcher/lifecycle/docs/hygiene), all reaching **`verdict: "pass"`** with **0 open P0–P2 findings**; followed by review of the Hugging Face `map:download` helper.
- **Live Steam Client + Dedicated Server Verification:** **Pending on Windows PC** (see checklist below).

### Next Steps on Windows PC (Live Verification & Gameplay Run)

1. **Pull & reinstall adapter `0.19.68`** (with DST closed, keep **Lag Compensation OFF**):
   ```powershell
   git pull origin main
   npm ci
   npm run install:mod
   npm test
   ```
2. **Verify Python dependencies & download `.local/map_model/` checkpoints** (hosted publicly at [`0xflicker/dst-mcp-models`](https://huggingface.co/0xflicker/dst-mcp-models), tag `map-unet-v2`; see [`docs/MAP_UNET.md`](MAP_UNET.md#1-python-environment--dependencies-required-for-both-inference-and-training)):
   - Ensure `.local/venv` (or `DST_MAP_PYTHON`) has `torch` and `numpy` installed (required for both `npm run map:serve` inference and local training).
   - Pull the verified Overworld (`surface_unet.pt`) and Caves (`caves_unet.pt`) checkpoints (`~37 MB` each) directly into `.local/map_model/` with SHA-256 verification (no Hugging Face CLI required):
     ```powershell
     npm run map:download
     ```
   - **Upgrading an existing `map-unet-v1` checkout (optional):** Back up any locally trained checkpoints first, then either replace `.local/map_model/` in place with `npm run map:download -- --force` or download non-destructively into a separate folder with `npm run map:download -- --out-dir .local/map_model_v2` and start Terminal A with `npm run map:serve -- --model-dir .local/map_model_v2` (plain `npm run map:serve` loads `.local/map_model`).
   - Or sync the published 10,000-map dataset ([`0xflicker/dst-mcp-map-dataset`](https://huggingface.co/datasets/0xflicker/dst-mcp-map-dataset), tag `map-dataset-v1`; see [`docs/MAP_UNET.md`](MAP_UNET.md#provisioning-the-10000-map-dataset-localmap_dataset)) into `.local/map_dataset/` (or regenerate locally) to train/evaluate on PC CUDA:
     ```powershell
     # Skip map:generate if .local/map_dataset/ was downloaded from Hugging Face
     npm run map:generate -- --shard both --count 5000 --workers 12
     npm run map:train -- --shard surface --epochs 30 --batch-size 8 --workers 4
     npm run map:train -- --shard caves --epochs 30 --batch-size 8 --workers 4
     ```
3. **Provision or select an owned paired Caves cluster & start services:**
   - Testing both Overworld and Caves requires either an existing owned caves-enabled cluster or a fresh ignored `DST_STORAGE_ROOT` initialized with `--caves` (see [`README.md#a-fresh-world-with-caves`](../README.md#a-fresh-world-with-caves); copy the cluster token into that cluster without overwriting existing saves):
     ```powershell
     # Fresh paired world example (use the same DST_STORAGE_ROOT for setup and launch)
     $env:DST_STORAGE_ROOT = "$PWD\.local\map-unet-live"
     npm run setup:game-server -- --caves
     ```
   - Launch the inference server, bridge, and dedicated server in three terminals:
     ```powershell
     # Terminal A (auto-selects CUDA on PC; warms up & syncs on startup)
     npm run map:serve
     # Terminal B
     npm start
     # Terminal C (with the same DST_STORAGE_ROOT if using a dedicated paired cluster)
     npm run start:game-server
     ```
   Confirm `http://127.0.0.1:8768/health` reports `loaded_shards: ["caves", "surface"]` on `cuda` (if you downloaded `map-unet-v2` into `.local/map_model_v2`, start Terminal A with `npm run map:serve -- --model-dir .local/map_model_v2` instead of plain `npm run map:serve`).
4. **Live acceptance checks on real Steam DST (`docs/MAP_UNET.md`):**
   - Confirm `dst_observe` reports `observation.adapter.version === "0.19.68"`, `observation.adapter.capabilities` includes `"poi_watch"`, and `observation.poi_watch` echoes the active shard watch list.
   - Verify a non-default prefab such as `stagehand` is absent from `observation.poi_watch`, call `dst_watch_pois` with `{"mode": "add", "prefabs": ["stagehand"]}`, confirm `observation.poi_watch` echoes `"stagehand"`, and verify `observation.watched_pois` reports witnessed watched landmarks without polluting `observation.targets` or `observation.threats`.
   - Call `dst_predict_map` on both Overworld (`["pig king biome", "pig houses", "gold rocks"]`) and Caves (after opening a sinkhole and descending via `dst_cave_travel`: `["light bulbs", "mud biome", "glowberries", "the ruins", "ancient pseudo science station", "the ancient guardian"]`), verifying non-empty `ranked_frontiers` and `peaks`.
   - Run a live `dst_task_start` with `{"goal": {"type": "find_poi", "target": "gold_rocks"}}` (and `"pig_king"` / `"ancient_altar"`), confirming UNet frontier steering completes on a real witnessed sighting, then save and stop the isolated server cleanly.

---

## `SIM_SEMANTICS_REV = 11` Live 8-Ray Ground Clearance, Procedural Ruins Generalization & Live Trials #16–#17 (`0.19.67` Verified · December 24, 2026)

**After `gru256_v10_ppo_r5` set a new `rev 10` Locked Test damage record (`14.0%` Win / `18.0%` Spiders=ON / `7,801` dmg / `100%` P2 / `0.0%` timeout), we fixed the real sim-to-real arena-edge bug that caused Trial #15's 18s south-cliff stall and generalized arena geometry across arbitrary Ruins worlds via `SIM_SEMANTICS_REV = 11` (`engine_fingerprint = 0xdb51_2b78_7812_6e14`, zero change to the 196-float `obs_schema_hash = 0x1450_6574_103c_945d`) + adapter `0.19.67` (Lag Comp OFF, `mod/scripts/dst_mcp/combat.lua` completely untouched at `SHA-256 = 53f0e02f5675beea...`):**
1. **Live 8-ray ground + obstacle clearance (`mod/modmain.lua` `0.19.67` + `sim/train/dataset.py`):** Emits client-visible `p.clr8` from `TheWorld.Map:IsPassableAtPoint(x, 0, z, false, true)` (0.5u march + 2-step binary refinement to 0.125u) intersected with nearby solid obstacles (`pillar_ruins`, settled `ruins_cavein_obstacle`, `wall_ruins*`, `gravestone`, `ruins_statue_*`, `ruins_rubble_*`, `ancient_altar*`, boulders/walls) using the `proj > 0` escape-hemisphere invariant so brushing a pillar never zeroes escape rays. Populates `obs[28:36]` directly from live `p.clr8` with tapered World 7 fallback only for legacy demos lacking `clr8`.
2. **Live Trial #16 (`rl-gru256-v10-trial-04.jsonl`, `gru256_v10_ppo_r5/best.pt`, adapter `0.19.67`, Lag Comp OFF):** Ran `490.6s` (`8m 11s`, `7,362/7,362` frames with live `p.clr8`, `2,136` RPCs, `4,274` steps, `wilson_died` — **0 live RL kills yet** across Trials #1–#16). Entered Phase 2 at `281.7s` (`33` stuns, `209s` in P2), landed `96/97` (`99.0%`) Ham Bat swings near AG, `0` Torch swings, `8× DROP_LANTERN / 8× PICKUP_LANTERN` (`100%` recovery), and cut max wall-stall from Trial #15's `18.0s` down to **`0.33s`**. Live audit caught a subtle pillar-hug `clr8` bug (`771` all-zero frames at `2.73u < 2.85u` from `pillar_ruins` when `proj + r > 0` clipped backward rays) -> immediately fixed to `proj > 0` across Lua, Python, and Rust, regression-tested, and reinstalled (`0.19.67`, `mod/modmain.lua` SHA-256 `7133d9d082a92c6d2ee590c2accc4afaebd7731e35860f4a4452c911a810ed7f`).
3. **Procedural arena domain randomization (`sim/dst-ag-sim/src/arena.rs`) + opt-in `--wall-push-pen` (`sim/train/ppo.py`):** Deterministic Day 9.74 World 7 eval (`randomize = false`) now uses the exact empirical 284,932-frame tapered World 7 passable footprint (capturing the real `z ∈ [538.5, 541.5)` south-notch cliff where Trial #15 stalled) with smooth cliff sliding. Under `randomize = true`, procedural `64×64` 1.0u bitgrid arenas vary tapered/notched void edges (including a 45% chance of tight cliffs directly behind 1–2 permanent pillars), randomized S/N/W/E connector entry side, `3..=10` variable/sparse `flower_cave` placements, and `0..=6` solid perimeter blockers reflected in both collision and `clearance_8dir`. Added opt-in strictly non-negative `--wall-push-pen` in `ppo.py` to break GRU wall-pinning fixed points.

### Current Verified State (`main`, local-only ahead of `origin/main`)

- **Code & Locks:** `SIM_SEMANTICS_REV = 11`, `engine_fingerprint = 0xdb51_2b78_7812_6e14`, `obs_schema_hash = 0x1450_6574_103c_945d` (unchanged). Adapter **`0.19.67`** installed locally (`mod/modmain.lua` SHA-256 `7133d9d082a92c6d2ee590c2accc4afaebd7731e35860f4a4452c911a810ed7f`; `mod/scripts/dst_mcp/combat.lua` untouched at `53f0e02f5675beea7ac773aaa0f0bcbed9520fa81f3dd93dc06783b3ed5f8d55`). All DST client, dedicated server, bridge, policy server, and training processes cleanly stopped.
- **Automated Verification (`rev 11` + `0.19.67`, commit `2baaaae`):** **25/25 Rust release tests passed** (`truth_gate_1`..`truth_gate_25` + FFI/parity/lib), **40/40 Python + CUDA tests passed** (`25.7s`, `torch 2.14.1+cu126`, RTX 3070), **732 Node + installed-game Lua tests passed** (`0` failed, `2` expected Windows symlink skips; `demo-record.test.mjs` `6/6` including pillar-hug `proj > 0` regression). **Live Trial #17 verified adapter `0.19.67`'s `proj > 0` pillar-hug fix live (`0/4,259` all-zero `p.clr8` frames, `574/586` pillar-hug frames `<2.85u` preserved open escape rays, `max_wall_stall = 0.20s`).**
- **Local Untracked Artifacts (`.local/`, gitignored):**
  - Best `rev 11` checkpoint: `.local/train/ppo/gru256_v11_ppo_r1/best.pt` (`upd 270`: Tapered World 7 `10.0%` Val / `10.0%` Test Win / `12.0%` Test Kill / `99%` P2 / `0.00` Charlie / `0%` timeout; Procedural arbitrary Ruins islands `Proc-OFF 63% P2` [`3.15×`] / `4,390` dmg [`2.50×`] / `2%` Win, `Proc-ON 35% P2` [`5.8×`])
  - Best `rev 10` checkpoint (warm-start source for `rev 11`): `.local/train/ppo/gru256_v10_ppo_r5/best.pt` (`13.0%` Val / `14.0%` Locked Test / `18.0%` ON Test / `7,801` Test dmg / `100%` P2 / `0%` timeout / `0.01` Charlie / `entM=0.76`)
  - Best `rev 9` checkpoint: `.local/train/ppo/gru256_v9_ppo_r7/best.pt` (`34.0%` Val / `26.0%` Locked Test Win)
  - Live Trial #16 trace: `.local/human-demos/rl-gru256-v10-trial-04.jsonl` (`7,362` frames, `490.6s`, `v10_r5/best.pt`, `0.19.67` pre-`proj>0` fix)
  - Live Trial #17 trace: `.local/human-demos/rl-gru256-v11-trial-01.jsonl` (`4,259` frames, `283.9s`, `gru256_v11_ppo_r1/best.pt`, commit `2baaaae`, `0.19.67` `proj > 0` live-verified)
  - Immutable arena checkpoint: `.local/guardian-fight-checkpoint/dst-dev` (Day 9.74 World 7)

---

## `SIM_SEMANTICS_REV = 10` Klei Parity (`ms_miniquake` + `stun_pst` Preemption) & Live Trials #13–#16 (December 24, 2026)

**After pushing `rev 9` (`gru256_v9_ppo_r7/best.pt`) to `34.0%` Val / `26.0%` Locked Test Win and running Live Trial #12, we fixed the two biggest remaining Klei Phase 2 sim-to-real gaps in `SIM_SEMANTICS_REV = 10` (`engine_fingerprint = 0x3fed_4b00_9aab_fcd7`), fixed over-refueling (`>= 0.90` `over_refuel`), added non-farmable low-HP emergency `--bluecap-heal-bonus`, and ran Live Trials #13–#16 on real Windows Steam DST build 768736 (Lag Comp OFF, `mod/scripts/dst_mcp/combat.lua` untouched):**
1. **Live Trial #13 (`gru256_v10_ppo_r2/latest.pt`)** survived `311.0s` inside live Phase 2, dodged `4/4` live `jump_atk`s for `0` damage, landed `156` completed swings near AG (`155/156 = 99.4%` Ham Bat, `~6,240` est. direct damage), used only `3` `ADDFUEL` RPCs across `9m 15s`, and took `0` tentacle/Charlie/Torch hits.
2. **Live Trial #14 (`gru256_v10_ppo_r3/best.pt`)** set the all-time live Phase 2 speed record (**`t = 168.88s` / `2m 49s`**), landed `91/91` (`100%`) Ham Bat swings, and live-verified emergency `EAT_BLUECAP` (`HP = 33 -> 47`).
3. **Live Trial #15 (`gru256_v10_ppo_r4/best.pt`)** surfaced the south-notch cliff-pinning bug (`18.0s` stall at `(-638.5, 539.2)` while flat-rectangle `clr8[4] = 0.90` claimed `18u` open West).
4. **Live Trial #16 (`gru256_v10_ppo_r5/best.pt`, adapter `0.19.67`)** cut `max_wall_stall` from `18.0s` -> **`0.33s`** using live `p.clr8`, survived `490.6s` (`209s` in P2), `96/97` (`99.0%`) Ham Bat swings, `8/8` lantern drops/recoveries, and surfaced the `proj > 0` pillar-hug fix.
- **`SIM_SEMANTICS_REV = 10` Parity & Training Changes:**
  - [sim/dst-ag-sim/src/config.rs](../sim/dst-ag-sim/src/config.rs), [sim/dst-ag-sim/src/arena.rs](../sim/dst-ag-sim/src/arena.rs), [sim/dst-ag-sim/src/guardian.rs](../sim/dst-ag-sim/src/guardian.rs), [sim/dst-ag-sim/src/lib.rs](../sim/dst-ag-sim/src/lib.rs):
    - Exact Klei `ms_miniquake` debris on permanent pillar slams (`minotaur.lua:209`, `quaker.lua:230-240,386,632-641`): `20` falling debris over `2.5s`, linear `U(0,1) * 20u` radius with 12-ray fan validation, `1.40s` fall, `2.0u` impact radius, `20` raw damage (`-4 HP` armored + flinch, tracked in `cavein_hits_taken` and `state_hash()`).
    - Exact Klei `stun_pst` `ChaseAndRam` preemption (`minotaur.lua:481-484`, `minotaurbrain.lua:70-102`): `AgState::StunPst` transitions directly into `AgState::PawLoop` when ram-eligible instead of leaping immediately out of `stun_pst` (`0/204` leaps straight out of `stun_pst` in `run-01..10.jsonl`).
  - [sim/dst-ag-sim/src/baseline.rs](../sim/dst-ag-sim/src/baseline.rs): Widened `ScriptedBaseline`'s client-visible low-HP `EatBluecap` threshold (`hp <= 42` or `hp <= 95 && san <= 8`) to cover `ms_miniquake` debris tax.
  - [sim/dst-ag-sim/tests/truth_gate.rs](../sim/dst-ag-sim/tests/truth_gate.rs) & [sim/train/__init__.py](../sim/train/__init__.py): Pinned `0x3fed_4b00_9aab_fcd7` and added `truth_gate_24_rev10_stun_pst_ram_and_miniquake_debris`.
  - [sim/train/ppo.py](../sim/train/ppo.py) & [sim/train/test_distill_gru.py](../sim/train/test_distill_gru.py): Added `over_refuel` check (`REFUEL_LANTERN` when `lantern_pct >= 0.90`) inside `overcraft_pen` (live-verified in Trial #13: `18 -> 3` `ADDFUEL` RPCs, `15` bulbs left).
- **Automated Verification:** **24/24 Rust release tests passed** (`cargo build --release && cargo test --release`), **37/37 Python + CUDA tests passed** (`25.5s`, `torch 2.14.1+cu126`, RTX 3070), Node + installed-game Lua unchanged since `0de65e1` (**732 passed, 0 failed, 2 expected Windows symlink skips**).
- **Local Untracked Artifacts (`.local/`, gitignored):**
  - Best `rev 9` checkpoint: `.local/train/ppo/gru256_v9_ppo_r7/best.pt` (`34.0%` Val / `26.0%` Locked Test Win)
  - Best `rev 10` checkpoints: `.local/train/ppo/gru256_v10_ppo_r2/best.pt` (`11.0%` Val / `14.0%` Test Win) & `latest.pt` (`10.0%` Val / `14.0%` Test Win, `20.0%` ON Test Win, `ag=3.21`, `0.00` Charlie — used for Live Trial #13)
  - Live Trial #12 trace: `.local/human-demos/rl-gru256-v9-trial-04.jsonl` (`6,320` frames, `421.3s`, `r7/best.pt`)
  - Live Trial #13 trace: `.local/human-demos/rl-gru256-v10-trial-01.jsonl` (`8,319` frames, `554.5s`, `v10_r2/latest.pt`)
  - Immutable arena checkpoint: `.local/guardian-fight-checkpoint/dst-dev` (Day 9.74 World 7)

### `rev 9` Final Peak & `rev 10` Training Ledger (`n=100` Day 9.74 @ 200ms RTT, `0.00%` takeover)

| Run | Rev | Split | Steps | Upd | Win / Kill | Spiders ON / OFF Win | P2 | Mean AG Dmg | Hits (`ag / sh / tn / cv / ch`) | Supplies Left (`hats / bulbs / bl`) | Notes |
|---|---|---|---:|---:|---:|---|---:|---:|---|---|---|
| `gru256_v9_ppo_r7` (`best.pt`) | `rev 9` | Val (`n=100`) | `160.4M` | `306` | `34.0% / 39.0%` | `26% / 42%` | `99.0%` | `8,298` | `3.15 / 5.42 / 2.53 / 0.00 / 0.00` | `1.70 / 2.0 / 3.00` | Peak `rev 9`; `+0.47` return on Spiders=OFF. |
| `gru256_v9_ppo_r7` (`best.pt`) | `rev 9` | Test (`n=100`) | `160.4M` | `306` | `26.0% / 28.0%` | `20% / 32%` | `99.0%` | `8,256` | `3.30 / 6.08 / 2.66 / 0.00 / 0.01` | `1.41 / 2.0 / 3.00` | Used for Live Trial #12. |
| `gru256_v10_ppo_r2` (`best.pt`) | `rev 10` | Val (`n=100`) | `160.4M` | `180` | `11.0% / 12.0%` | `12% / 10%` | `99.0%` | `7,421` | `3.46 / 6.26 / 2.13 / 5.45 / 0.00` | `2.45 / 16.5 / 3.00` | Full actor+critic warm-start from `r7/best.pt`; `over_refuel >= 0.90`. |
| `gru256_v10_ppo_r2` (`best.pt`) | `rev 10` | Test (`n=100`) | `160.4M` | `180` | `14.0% / 15.0%` | `16% / 12%` | `98.0%` | `7,547` | `3.41 / 6.18 / 1.77 / 5.62 / 0.01` | `2.54 / 16.4 / 3.00` | Strong unseen-seed transfer under `rev 10` `ms_miniquake` tax. |
| `gru256_v10_ppo_r2` (`latest.pt`) | `rev 10` | Test (`n=100`) | `160.4M` | `306` | `14.0% / 15.0%` | `20% / 10%` | `99.0%` | `7,610` | `3.21 / 6.15 / 1.98 / 5.51 / 0.00` | `2.27 / 16.5 / 3.00` | Used for Live Trial #13; `0.00` Charlie, `16.5` bulbs left, `3.00` unused `blue_cap`s. |
| `gru256_v10_ppo_r3` (`best.pt`) | `rev 10` | Val (`n=100`) | `160.4M` | `306` | `17.0% / 17.0%` | `22% / 12%` | `100.0%` | `7,631` | `3.32 / 6.99 / 2.24 / 5.43 / 0.07` | `1.44 / 17.4 / 2.33` | New `rev 10` Val peak (`--bluecap-heal-bonus 0.50`, `tent=0.025@4.4u`); `EAT_BLUECAP` active. |
| `gru256_v10_ppo_r3` (`best.pt`) | `rev 10` | Test (`n=100`) | `160.4M` | `306` | `9.0% / 10.0%` | `8% / 10%` | `99.0%` | `7,728` | `3.35 / 7.31 / 2.53 / 5.52 / 0.05` | `1.28 / 17.4 / 2.44` | `8,022` Spiders=OFF mean dmg; used for Live Trial #14; `entM=1.14` too loose. |
| **`gru256_v10_ppo_r4` (`best.pt`)** | **`rev 10`** | **Val (`n=100`)** | **`160.4M`** | **`60`** | **`17.0% / 20.0%`** | **`16% / 18%`** | **`100.0%`** | **`7,783`** | **`3.17 / 7.89 / 3.17 / 5.84 / 0.06`** | **`1.73 / 17.3 / 1.13`** | **New `rev 10` Kill peak (`20%` ON & OFF, `blues=1.13`), but inherited `r3`'s loose `entM=1.06` + `hp=0.04` wall-stall.** |
| **`gru256_v10_ppo_r4` (`best.pt`)** | **`rev 10`** | **Test (`n=100`)** | **`160.4M`** | **`60`** | **`11.0% / 12.0%`** | **`8% / 14%`** | **`99.0%`** | **`7,494`** | **`3.27 / 8.00 / 3.63 / 5.53 / 0.04`** | **`1.65 / 17.1 / 1.08`** | **Used for Live Trial #15 (`latest.pt`: `11% / 12%`, `ag=3.10`).** |
| **`gru256_v10_ppo_r5` (`best.pt`)** | **`rev 10`** | **Val (`n=100`)** | **`160.4M`** | **`306`** | **`13.0% / 15.0%`** | **`8% / 18%`** | **`100.0%`** | **`7,788`** | **`3.23 / 6.29 / 1.83 / 4.74 / 0.01`** | **`1.28 / 17.6 / 2.60`** | **Branched from tight-`entM` `v10_r2/latest.pt`; `0.0%` timeout, `entM=0.76`.** |
| **`gru256_v10_ppo_r5` (`best.pt`)** | **`rev 10`** | **Test (`n=100`)** | **`160.4M`** | **`306`** | **`14.0% / 15.0%`** | **`18% / 10%`** | **`100.0%`** | **`7,801`** | **`3.24 / 6.22 / 2.08 / 4.54 / 0.01`** | **`1.27 / 17.5 / 2.64`** | **New `rev 10` Locked Test dmg record (`7,944` OFF); used for Live Trial #16 (`0.19.67`).** |
| `v10_r5/best` (zero-shot) | `rev 11` | Val (`n=100`) | `0` | `0` | `12.0% / 12.0%` | `16% / 8%` | `100.0%` | `7,416` | `3.85 / 6.31 / 1.73 / 5.26 / 0.01` | `1.19 / 17.8 / 2.76` | Zero-shot tapered World 7; Proc-OFF zero-shot was `0%` Win / `20%` P2 / `1,759` dmg. |
| **`gru256_v11_ppo_r1` (`best.pt`)** | **`rev 11`** | **Val (`n=100`)** | **`160.4M`** | **`270`** | **`10.0% / 11.0%`** | **`12% / 8%`** | **`99.0%`** | **`7,592`** | **`3.59 / 8.00 / 2.40 / 5.63 / 0.03`** | **`1.70 / 17.0 / 1.85`** | **50% procedural arbitrary Ruins + 50% tapered W7 (`--wall-push-pen 0.008`); `sh_kills=3.8`.** |
| **`gru256_v11_ppo_r1` (`best.pt`)** | **`rev 11`** | **Test (`n=100`)** | **`160.4M`** | **`270`** | **`10.0% / 12.0%`** | **`8% / 12%`** | **`99.0%`** | **`7,301`** | **`3.32 / 7.03 / 3.43 / 5.02 / 0.00`** | **`1.43 / 17.3 / 1.97`** | **`0.0%` timeout, `0.00` Charlie; Proc-OFF jumped `20% -> 63%` P2 (`4,390` dmg, `2%` Win); Proc-ON `6% -> 35%` P2.** |

### Live Trials #12–#17 Autopsy (Real Windows Steam Build 768736, Lag Comp OFF, `combat.lua` DISARMED)

- **Live Trial #12 (`.local/human-demos/rl-gru256-v9-trial-04.jsonl`, `gru256_v9_ppo_r7/best.pt`, commit `88f91fa`, adapter `0.19.66`):**
  - `421.3s`, `6,320` frames, `1,725` RPCs, `3,652` policy steps, outcome `wilson_died`, dedicated server saved & exited cleanly.
  - `6× DROP_LANTERN` / `6× PICKUP_LANTERN` (`100%` recovery), `0` AG hits for `366.5s` straight (`2` total), `3` live shadow kills (`San 0 -> 15 -> 33 -> 66`), `104` completed swings near AG (`103/104` Ham Bat, `~4,160` est. direct dmg), `0/186` Torch swings, `0` Charlie hits, flowers preserved. Lost `-44 HP` (`11 × -4 HP`) largely to `ms_miniquake` debris, motivating `SIM_SEMANTICS_REV = 10`.
- **Live Trial #13 (`.local/human-demos/rl-gru256-v10-trial-01.jsonl`, `gru256_v10_ppo_r2/latest.pt`, `rev 10` `0x3fed_4b00_9aab_fcd7`, adapter `0.19.66`):**
  - `554.5s` (`9m 15s`), `8,319` frames, `2,324` RPCs, `4,808` policy steps, outcome `wilson_died` at `t = 552.67s`, dedicated server saved & exited cleanly.
  - **All-time live RL records:** Entered live Phase 2 at `t = 243.53s` (`4m 04s`), survived `311.0s` inside Phase 2, dodged all `4/4` live `jump_atk`s for `0` damage, landed `156` completed swings near AG (`155/156 = 99.4%` Ham Bat, `~6,240` est. direct dmg) across `36` column stuns + `4` jump stuns (`83` AG `stun_hit`s + `19` `hit`s), used only `3` `ADDFUEL` RPCs (`15` bulbs left, `94%` lantern), `3× DROP_LANTERN` / `3× PICKUP_LANTERN`, `0` Torch swings, `0` overflow torches, `0` tentacle hits, `0` Charlie hits, `3` live shadow kills, and `6` clean `footballhat` crafts (`0` bare-head deaths).
- **Live Trial #14 (`.local/human-demos/rl-gru256-v10-trial-02.jsonl`, `gru256_v10_ppo_r3/best.pt`, `rev 10` `0x3fed_4b00_9aab_fcd7`, adapter `0.19.66`):**
  - `307.9s`, `4,619` frames, `1,404` RPCs, `2,679` policy steps, outcome `wilson_died` at `t = 306.02s` (`0` live RL kills yet), dedicated server saved & exited cleanly.
  - **New all-time live Phase 2 speed record & live verification of `r3` fixes:** Entered live Phase 2 at **`t = 168.88s` (`2m 49s`, `75s` faster than Trial #13!)**, landed `91/91` (`100.0%`) Ham Bat near-AG swings (`0` Torch swings), **live-verified emergency `EAT_BLUECAP`** (held all `3` through Phase 1, then ate `2` at `HP = 33` -> `47 HP` at `t = 253.9–254.7s` and killed the crawler), eliminated helmet hoarding (`1` replacement craft at `hats = 1`, `0` excess hats), `0` tentacle hits, `0` Charlie hits, `8× DROP_LANTERN / 11× PICKUP_LANTERN`, `18/18` bulbs saved (`57%` lantern). Died to sloppy high-entropy dodge footwork (`entM = 1.14`: `5` AG gore hits `-100 HP` + `3` Terrorbeak hits in dark `lit=0` at `299.6–304.9s`).
- **Live Trial #15 (`.local/human-demos/rl-gru256-v10-trial-03.jsonl`, `gru256_v10_ppo_r4/best.pt`, `rev 10` `0x3fed_4b00_9aab_fcd7`, adapter `0.19.66`):**
  - `197.8s`, `2,968` frames, `831` RPCs, `1,702` policy steps, outcome `wilson_died` at `t = 195.92s` (**0 live RL kills yet** across Trials #1–#15), dedicated server saved & exited cleanly.
  - Clean early Phase 1 (`2` AG hits, `96 HP` at `t = 175s`, `0` Charlie hits), then GRU hit a deterministic cliff-edge retreat fixed point at `(-638.5, 539.2)` (`clr8[5..7] = 0.02`, holding `move=9` into the south arena edge for `18s` while `2` crawlers + AG killed him — matching `r4`'s `1–3%` sim timeout/wall-stall regression from `--hp-loss-coef 0.040 --death-pen -10.0` + inherited `r3` `entM = 1.06`).
- **Live Trial #16 (`.local/human-demos/rl-gru256-v10-trial-04.jsonl`, `gru256_v10_ppo_r5/best.pt`, `rev 10` `0x3fed_4b00_9aab_fcd7`, adapter `0.19.67` pre-`proj>0` fix):**
  - `490.6s` (`8m 11s`), `7,362` frames (`7,362/7,362` with live `p.clr8`), `2,136` RPCs, `4,274` policy steps, outcome `wilson_died` (**0 live RL kills yet** across Trials #1–#16), dedicated server saved & exited cleanly.
  - Entered live Phase 2 at `t = 281.7s` (`33` stuns, `209s` in P2), `96/97` (`99.0%`) Ham Bat swings near AG, `0` Torch swings, `8× DROP_LANTERN / 8× PICKUP_LANTERN` (`100%` recovery), `0` Charlie hits, **`max_wall_stall = 0.33s`** (eliminating Trial #15's `18.0s` cliff stall). Live audit caught `771` all-zero `p.clr8` frames when brushing `pillar_ruins` at `2.73u < 2.85u` -> immediately fixed via `proj > 0` escape-hemisphere ray-circle intersection across Lua/Python/Rust and reinstalled (`0.19.67`).
- **Live Trial #17 (`.local/human-demos/rl-gru256-v11-trial-01.jsonl`, `gru256_v11_ppo_r1/best.pt`, `rev 11` `0xdb51_2b78_7812_6e14`, commit `2baaaae`, adapter `0.19.67` `proj > 0`):**
  - `283.9s`, `4,259` frames (`4,259/4,259` live `p.clr8`), `1,090` RPCs, `2,443` policy steps (`3–15ms` CUDA), outcome `wilson_died` at `t = 281.9s` (**0 live RL kills yet** across Trials #1–#17), dedicated server saved & exited cleanly, Steam DST closed.
  - **Live-verified `0.19.67` `proj > 0` pillar-hug fix & zero cliff-stalling:** **`0/4,259` all-zero `p.clr8` frames** (down from `771` in Trial #16), `574/586` (`98.0%`) pillar-hug frames (`<2.85u`) preserved open escape rays `> 0.2`, **`max_wall_stall = 0.20s`**. Clean `9× DROP_LANTERN / 9× PICKUP_LANTERN` (`100%` recovery), `0` Torch swings (`57/59 = 96.6%` Ham Bat near AG, `17` stuns, `64` AG hit anims), `1` Terrorbeak kill (`San 0 -> 33`), `2/3` emergency `blue_cap`s + `2/2` `glowberry`s eaten, `18/18` lightbulbs preserved (`62%` lantern), `0` Charlie hits.
  - **Surfaced `r2` fix:** `CRAFT_FOOTBALLHAT` stayed cool (`L = -2.6`, `0` crafts in Trial #17) so after `4` early Gore hits + `6` Terrorbeak hits broke both starting helmets, Wilson died bare-headed at `24 HP`.

### Key Next Steps
1. **Train `gru256_v11_ppo_r2` on `SIM_SEMANTICS_REV = 11` (`160M` steps from `gru256_v11_ppo_r1/best.pt`):**
   - Keep the 50% procedural arbitrary Ruins + 50% tapered World 7 mix and `--wall-push-pen 0.008`, restore crisp on-demand helmet crafting (`--hat-craft-bonus 0.65 --hat-craft-cap 3`, unbury `CRAFT_FOOTBALLHAT` if needed), and push `rev 11` Tapered World 7 Win Rate from `10% -> 20%+` and Procedural P2 from `63% -> 85%+`.
2. **Live Trial #18:** Benchmark `gru256_v11_ppo_r2/best.pt` on real Steam DST toward the **first live RL Ancient Guardian kill**.

---

## `rev 9` `GRU-256` Breakthrough (`1% -> 20.0%` Val / `16.0%` Test Win Rate) & Live Trials #10–#11 (First Live RL Phase 2 Entries · December 24, 2026)

**Both goals achieved end-to-end on native Windows Steam DST build 768736 (adapter `0.19.66`, Lag Comp OFF, `mod/scripts/dst_mcp/combat.lua` completely untouched at `SHA-256 = 53f0e02f5675beea...`):**
1. **Live Trial #10 (`rl-gru256-v9-trial-02.jsonl`, clean commit `9245a94`, `r3/best.pt`) live-verified the mid-craft mask fix (`7` clean `footballhat` inventory gains, `0` bare-head deaths) and reached live Phase 2 for the first time (`580.3s` total, tentacles at `468.1s`, `jump_atk_pre` at `524.1s`, `112/112 = 100%` Ham Bat completed swings near AG).**
2. **After fixing a `light_in_light_pen` thrashing bug ([sim/train/ppo.py](../sim/train/ppo.py)), adding clean `rev 9` DAgger teacher filtering ([sim/train/distill_gru.py](../sim/train/distill_gru.py)), restoring `--hp-heal-coef 0.0`, and unburying `CRAFT_FOOTBALLHAT`, `gru256_v9_ppo_r6/best.pt` jumped `20×` to `20.0%` Val Win / `20.0%` Kill (`99.0%` P2, `7,831` mean dmg, `0.00` Charlie, `0.0%` timeout, `0.0%` Torch-AG) and `16.0%` Locked Test Win (`100.0%` P2, `7,747` mean dmg).**
3. **Live Trial #11 (`rl-gru256-v9-trial-03.jsonl`, `r6/best.pt`) entered live Phase 2 in just `263.4s` (`3m 25s` faster than Trial #10), survived `163.1s` inside live Phase 2, landed `120` completed swings near AG (`119/120 = 99.2%` Ham Bat, `~4,800` est. direct dmg), and crafted replacement helmets cleanly on demand (`hats: 1 -> 2` twice without hoarding) with `0` Torch swings, all flowers preserved, and `0` Charlie hits.**

### Current Verified State (`main`, clean working tree, local-only ahead of `origin/main`)

- **Code & Locks:** `SIM_SEMANTICS_REV = 9`, `engine_fingerprint = 0xc093_da0b_6745_e156`, `obs_schema_hash = 0x1450_6574_103c_945d` (unchanged). Adapter **`0.19.66`** installed locally (`mod/modmain.lua` SHA-256 `9b0b083feb832bc3951c7811eb7bcac98d6bf0d1b2945dcbbfdd0c5842537044`; `mod/scripts/dst_mcp/combat.lua` untouched at `53f0e02f5675beea...`). All DST client, dedicated server, bridge, policy server, and training processes cleanly stopped.
- **Training Fixes Landed:**
  - [sim/train/ppo.py](../sim/train/ppo.py): Fixed `_compute_discipline_penalties` (`light_in_light_pen`) to exempt light-release/deployment verbs (`EQUIP_HAMBAT=4`, `DROP_LANTERN=7`, `TOSS_TORCH=14`) and approaching a dark stunned AG (`StunPre=50/StunLoop=51/StunPst=52`) from inside a lit flower, eliminating `EQUIP_HAMBAT <-> EQUIP_LANTERN` dark-stun thrashing.
  - [sim/train/distill_gru.py](../sim/train/distill_gru.py): Added `--clean-rev9-teacher` (`_clean_rev9_teacher_verb_probs`) to strip Torch-AG (`ATTACK_AG` -> `EQUIP_HAMBAT`) and Torch-overcraft (`CRAFT_TORCH` when already holding/having a ground torch) during on-policy DAgger from prior-rev teachers like `b768v6_r5_mps/best.pt`.
- **Automated Verification:** **37/37 Python + CUDA tests passed** (`25.9s`, `torch 2.14.1+cu126`, RTX 3070), **23/23 Rust release tests passed** (`df0442f`, Rust unchanged), Node + installed-game Lua unchanged since `0de65e1` (**732 passed, 0 failed, 2 expected Windows symlink skips**).
- **Local Untracked Artifacts (`.local/`, gitignored):**
  - Best `rev 9` checkpoint: `.local/train/ppo/gru256_v9_ppo_r6/best.pt` (`upd 306`, `20.0%` Val / `16.0%` Locked Test Win)
  - Clean `rev 9` DAgger init: `.local/train/distill/gru256_v9_from_r5_clean/dagger_gru_256_unburied.pt`
  - Live Trial #10 trace: `.local/human-demos/rl-gru256-v9-trial-02.jsonl` (`8,707` frames, `580.3s`, `r3/best.pt`, commit `9245a94`)
  - Live Trial #11 trace: `.local/human-demos/rl-gru256-v9-trial-03.jsonl` (`6,398` frames, `426.5s`, `r6/best.pt`, `9245a94` + training-only edits)
  - Immutable arena checkpoint: `.local/guardian-fight-checkpoint/dst-dev` (Day 9.74 World 7)

### `rev 9` RTX 3070 CUDA Training Push (`n=100` Day 9.74 @ 200ms RTT, `0.00%` takeover)

| Run (`rev 9` `0xc093_da0b_6745_e156`) | Split | Steps | Upd | Win / Kill | Spiders ON / OFF Win | P2 | Mean AG Dmg | Hits (`ag / sh / tn / ch`) | Supplies Left (`hats / tor / gl / bl`) | Notes |
|---|---|---:|---:|---:|---|---:|---:|---|---|---|
| `gru256_v9_from_r5_clean` (DAgger) | Val (`n=50`) | `3.9M` | `60` | `0.0% / 0.0%` | `0% / 0%` | `50.0%` | `4,048` | `5.68 / 6.12 / 0.82 / 0.06` | `5.30 / 0.92 / 1.20 / 2.80` | Clean DAgger from `b768v6_r5_mps`; `DROP_LANTERN=1.1%` (`L=-2.8`), `0` buried verbs. |
| `gru256_v9_ppo_r4` (`best.pt`) | Val (`n=100`) | `160.4M` | `306` | `2.0% / 3.0%` | `0% / 4%` | `96.0%` | `6,286` | `4.78 / 5.03 / 2.25 / 0.04` | `0.95 / 1.00 / 0.76 / 3.00` | `--hp-heal-coef 0.0` + fixed `light_in_light_pen`; `5/5` dark-stun lantern drops on `seed10000` (`34%` bare-head deaths). |
| `gru256_v9_ppo_r5` (`best.pt`) | Val (`n=100`) | `160.4M` | `300` | `11.0% / 11.0%` | `16% / 6%` | `98.0%` | `7,348` | `3.96 / 5.10 / 3.38 / 0.03` | `0.50 / 1.00 / 1.14 / 3.00` | `11×` Win jump despite `69.3%` bare-head deaths (`CRAFT_FOOTBALLHAT` `p99=-3.27`). |
| **`gru256_v9_ppo_r6` (`best.pt`)** | **Val (`n=100`)** | **`160.4M`** | **`306`** | **`20.0% / 20.0%`** | **`18% / 22%`** | **`99.0%`** | **`7,831`** | **`3.40 / 6.09 / 3.61 / 0.00`** | **`1.18 / 1.00 / 1.08 / 3.00`** | **Unburied `CRAFT_FOOTBALLHAT` (`+2.70`) + `hat_bonus=0.65×3` + `tent_pen=0.04@5.2u`; `0.00` Charlie, `0%` timeout, `0%` Torch-AG, `DROP_LANTERN=0.8%`.** |
| **`gru256_v9_ppo_r6` (`best.pt`)** | **Locked Test (`n=100`)** | **`160.4M`** | **`306`** | **`16.0% / 16.0%`** | **`12% / 20%`** | **`100.0%`** | **`7,747`** | **`3.52 / 6.71 / 2.95 / 0.02`** | **`1.31 / 1.00 / 0.81 / 3.00`** | **Clean generalization to 100 completely unseen seeds (`100%` Phase 2, `100%` chest-open conversion after kill).** |

### Live Trials #10–#11 Autopsy (Real Windows Steam Build 768736, Adapter `0.19.66`, Lag Comp OFF, `combat.lua` DISARMED)

- **Live Trial #10 (`.local/human-demos/rl-gru256-v9-trial-02.jsonl`, clean commit `9245a94`, `gru256_v9_ppo_r3/best.pt`):**
  - `580.3s` (`9m 40s`), `8,707` frames, `1,765` RPCs, `5,043` policy steps (`~4–9ms` CUDA latency), outcome `wilson_died` (**0 live RL kills yet** across Trials #1–#11). Dedicated server saved & exited cleanly.
  - **Live-verified `9245a94` mid-craft mask fix:** Crafted `7` Football Helmets cleanly into inventory (`hats: 1 -> 8`, auto-equipped fresh `100%` helmet on break at `t = 572.3s`, `0` bare-head deaths).
  - **First live RL Phase 2 entry:** First `bigshadowtentacle` at `t = 468.13s`, `jump_atk_pre` at `t = 524.12s` (`112s` in Phase 2); `0/166` Torch swings (`ag_burn_frames = 0`), `155/166` (`93.4%`) Ham Bat swings, `112/112` (`100%`) completed swings near AG (`<= 5.2u`), `0` overflow torches, `0` Charlie hits, `2` live Terrorbeak kills (`San 0 -> 33 -> 64`), arena flowers preserved (`r = 11.58` at `t = 559s`).
- **Live Trial #11 (`.local/human-demos/rl-gru256-v9-trial-03.jsonl`, `gru256_v9_ppo_r6/best.pt`, `9245a94` + training-only `ppo.py`/`distill_gru.py` edits; live runtime code identical to `9245a94`):**
  - `426.5s` (`7m 07s`), `6,398` frames, `1,597` RPCs, `3,670` policy steps, outcome `wilson_died` (`0` live RL kills yet). Dedicated server saved & exited cleanly.
  - **Fastest live Phase 2 entry & highest live RL damage:** Reached live Phase 2 at **`t = 263.39s`** (`3m 25s` faster than Trial #10) and survived **`163.1s` (`1,865` frames)** inside Phase 2. Landed **`120` completed swings near AG (`119/120 = 99.2%` Ham Bat, `~4,800` est. direct dmg)** across `29` column stuns (`78` AG `stun_hit`s), `0/153` Torch swings (`ag_burn_frames = 0`), `0` overflow torches (`max_torches = 1`), all visible arena flowers preserved (`r = 11.58` at `t = 426.5s`), `0` Charlie hits, `2× DROP_LANTERN` / `2× PICKUP_LANTERN`, `13.7%` aborted swings (`<0.27s`), and clean on-demand helmet crafting (`hats: 1 -> 2` at `t = 125.06s` and `393.07s` at `5 HP`, dying armored with `2` helmets after surviving `200+` seconds at `<= 22 HP`).

### Key Next Steps
1. **Push `rev 9` Win Rate from `20%` -> `40%+` (`gru256_v9_ppo_r7`):**
   - `r6/best.pt` hits `100%` Phase 2 and `7,747–7,831` mean dmg with `ag=3.40`, `charlie=0.00`, `0%` Torch-AG, and `DROP_LANTERN=0.8%`. Its remaining HP drains are `shadow=6.1–6.7/ep`, `tentacle=3.0–3.6/ep`, and `~1.0–1.3` hats left (still occasional bare-head deaths in 10k-dmg marathons), plus `TOSS_TORCH` cooled back to `0.0%` and `bulbs_left=1.8–2.3`.
   - Next push: resume/warm-start from `gru256_v9_ppo_r6/best.pt` with `--lr 6e-5 -> 1e-5`, `--tentacle-prox-pen 0.055`, `--shadow-kill-bonus 0.18 --shadow-kill-cap 5`, `--hat-craft-bonus 0.70 --hat-craft-cap 3`, `--hp-loss-coef 0.030 --hp-heal-coef 0.0`, and gentle `TOSS_TORCH` unburying to cut `shadow` (`6.1 -> 3.5`) and `tentacle` (`3.6 -> 1.8`) while preserving `r6`'s `DROP_LANTERN` + fast Phase 2 tempo.
2. **Continue Live Trials Toward First Live RL Ancient Guardian Kill:**
   - Run Live Trial #12 on `r7/best.pt` via `node scripts/run-rl-arena.mjs --ckpt .local/train/ppo/gru256_v9_ppo_r7/best.pt --label rl-gru256-v9-trial-04 --device cuda --no-obs` and compare `rl-gru256-v9-trial-03.jsonl` side-by-side in `sim/viewer/index.html` to check why live AG damage per stun (`~4.1` swings/stun in Trial #11) still trails sim (`~6–8` swings/stun) during Phase 2.

---

## `rev 9` `GRU-256` Training Push, Live Trial #9 (`100%` AG Ham Bat, All `10` Flowers Saved) & Mid-Craft Mask Fix (December 24, 2026)

**Live Trial #9 (`rl-gru256-v9-trial-01.jsonl`) verified `rev 9` discipline live on real Steam DST build 768736 (clean commit `df0442f`, adapter `0.19.66`, Lag Comp OFF, `mod/scripts/dst_mcp/combat.lua` completely untouched at `SHA-256 = 53f0e02f5675beea...`): Wilson switched from Trial #8's `63.5%` Torch swings to `0/144` Torch swings (`ag_burn_frames = 0`), `137/144` (`95.1%`) Ham Bat swings (`85/85 = 100%` of completed swings near AG), preserved all `10` arena `flower_cave` lights (`fl_lit = 10` at `t=285s`), crafted `0` overflow torches (`max_torches = 1`), killed `4` live Shadows, and dropped/recovered his lantern cleanly (`6×`/`5×`) with `0` Charlie hits and `12.5%` aborted swings (`<0.27s`).**

### Current Verified State (`9245a94` on `main`, clean working tree, local-only ahead of `origin/main`)

- **Code & Locks:** `SIM_SEMANTICS_REV = 9`, `engine_fingerprint = 0xc093_da0b_6745_e156`, `obs_schema_hash = 0x1450_6574_103c_945d` (unchanged). Adapter **`0.19.66`** installed locally (`mod/modmain.lua` SHA-256 `9b0b083feb832bc3951c7811eb7bcac98d6bf0d1b2945dcbbfdd0c5842537044`; `mod/scripts/dst_mcp/combat.lua` untouched at `53f0e02f5675beea...`). All DST client, dedicated server, bridge, policy server, and training processes cleanly stopped.
- **Automated Verification:** **36/36 Python + CUDA tests passed** (`9245a94`), **23/23 Rust release tests passed** (`df0442f`, Rust unchanged in `9245a94`), Node + installed-game Lua unchanged since `0de65e1` (**732 passed, 0 failed, 2 expected Windows symlink skips**), and Codex uncommitted review passed with **0 actionable findings**. Live verification of `9245a94`'s mid-craft mask fix is pending Live Trial #10.
- **Local Untracked Artifacts (`.local/`, gitignored):**
  - Best `rev 9` Win checkpoint: `.local/train/ppo/gru256_v9_ppo_r3/best.pt` (`upd 90`, used for Trial #9)
  - Highest `rev 9` P2/defense checkpoint: `.local/train/ppo/gru256_v9_ppo_r3/latest.pt` (`upd 306`, `91%` P2 / `ag=3.68`)
  - Live Trial #9 trace: `.local/human-demos/rl-gru256-v9-trial-01.jsonl` (`4,362` frames, `290.7s`)
  - Immutable arena checkpoint: `.local/guardian-fight-checkpoint/dst-dev` (Day 9.74 World 7)

### `rev 9` RTX 3070 CUDA Training Ledger (`n=100` Day 9.74 Val @ 200ms RTT, `0.00%` takeover)

| Run (`rev 9` `0xc093_da0b_6745_e156`) | Steps | Eval Upd | Win / Kill | P2 | Mean AG Dmg (`max`) | AG Hits | Charlie | Supplies Left (`hats / tor / gl / bl`) | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `gru256_v9_from_h4` (`rev 8` `h4` on `rev 9`) | `0.4M` DAgger | `12` | `1.0% / 1.0%` | `87.0%` | `5,732` (`10,001`) | `3.12` | `0.15` | `3.24 / 6.11 / 0.32 / 1.61` | Reproduces Trial #8 flower burnout + `6.11` torch hoarding in `rev 9`. |
| `gru256_v9_ppo_r1` (stopped early) | `31.5M` | `60` | `0.0% / 0.0%` | `44.0%` | `3,669` (`6,851`) | `4.32` | `0.10` | `0.07 / 0.33 / 0.01 / 0.07` | Cured torch-AG (`0/111`, `93.7%` Ham Bat), but `--overcraft-pen 0.18` + `--hat-craft-bonus 0.0` buried `CRAFT_FOOTBALLHAT` (`skins = 7.0`). |
| `gru256_v9_ppo_r2` (`best.pt`) | `160.4M` | `300` | `0.0% / 0.0%` | `84.0%` (`94%` ON) | `5,251` (`9,704`) | `5.04` | `0.05` | `1.89 / 0.20 / 0.02 / 0.18` | `173/173` (`100%`) Ham Bat on `seed10000`, all `10` flowers preserved `8.5m`, `TOSS_TORCH` active (`21.6s`), `0%` timeout. |
| **`gru256_v9_ppo_r3` (`best.pt`)** | **`160.4M`** | **`90`** | **`1.0% / 1.0%`** (`2%` ON) | **`78.0%`** | **`5,113` (`10,000`)** | **`4.12`** | **`0.11`** | **`2.07 / 0.40 / 0.02 / 0.02`** | **First clean `rev 9` `ChestOpened` Win; active `DROP_LANTERN` (`17.8s`) + `TOSS_TORCH` (`30.8s`), `0` torch-AG hits; used for Live Trial #9.** |
| `gru256_v9_ppo_r3` (`latest.pt`) | `160.4M` | `306` | `0.0% / 0.0%` | `91.0%` (`96%` OFF) | `5,381` (`8,438`) | `3.68` | `0.13` | `2.10 / 0.70 / 0.01 / 0.03` | Peak `upd 270`: `94%` P2 / `5,597` dmg; `upd 300`: `0.00` Charlie / `max 9,389`; `CRAFT_TORCH = 0.0%`. |

### Live Trial #9 Autopsy & Mid-Craft Mask Parity Fix (`9245a94`)

- **Live Trial #9 (`.local/human-demos/rl-gru256-v9-trial-01.jsonl`, clean commit `df0442f`, zero local changes, `gru256_v9_ppo_r3/best.pt`, adapter `0.19.66`, Lag Comp OFF, `combat.lua` disarmed):**
  - `290.7s`, `4,362` frames, `1,248` RPCs, `2,536` policy steps (`~4–9ms` CUDA latency), `0` Charlie hits, outcome `wilson_died` (**0 live RL kills yet** across Trials #1–#9). Dedicated Master + Caves server saved & exited cleanly.
  - **Verified `rev 9` discipline live:** `0/144` Torch swings (`ag_burn_frames = 0`), `137/144` (`95.1%`) Ham Bat swings (`85/85 = 100%` of completed swings `<= 5.2u` from AG, `~3,870` est. direct dmg — ~3 swings shy of Phase 2), all `10` `flower_cave` lights preserved (`fl_lit = 10` at `t = 220s, 260s, 285s`), `0` `CRAFT_TORCH` (`max_torches = 1`, `twigs = 19` untouched), `4` live Shadow kills (`San 0->33`, `32->47`, `7->22`, `12->27`), `6×` `DROP_LANTERN` (`max_r = 5.00`) + `5×` `PICKUP_LANTERN`, and aborted swings `<0.27s` down to `12.5%` (`18/144`).
  - **Surfaced live bug -> fixed in [sim/train/dataset.py](../sim/train/dataset.py) & [sim/train/live_policy.py](../sim/train/live_policy.py) (`9245a94`):** Wilson crafted `rope` cleanly at `238.86s`, then started `MakeRecipeFromMenu(footballhat)` `3×` (`241.13s`, `242.07s`, `278.93s`) and cancelled all 3 mid-`build_loop` (one `0.07s` before completion; last helmet broke at `249.7s` at `24 HP`, final craft cancelled at `279.4s`, bare-head death at `289.1s`) because Klei's `SGwilson.lua` clears the `"busy"` tag after Frame 6 of `dolongaction`, causing `dataset.py`'s `p_busy` to flip `False` and unmask `REFUEL_LANTERN` / `ATTACK` mid-craft. Fixed `FrameObsTracker` to keep `p_busy = True` (`obs[6] = 1.0`, `obs[27] = 0.5`, non-NONE verbs masked) across live-emitted `build_pre`/`build_loop` while leaving post-consumption `quick_eat` tail frames unmasked and `move_mask` all-1 for deliberate dodge-cancels matching `obs.rs`/`lib.rs:753-757`, shared `is_valid_torch_toss_confirm()`, and bumped `_demos_fingerprint` to `v10` (offline replay of Trial #9 confirmed `r3/best.pt` outputs `move=0, verb=0` across all frames of crafts #1 & #2; covered by non-vacuous tests in [sim/train/test_live_policy.py](../sim/train/test_live_policy.py); live verification confirming crafted hat inventory gain pending Trial #10).

### Key Next Steps
1. **Live Trial #10 (`9245a94` mid-craft fix verified):** Re-run live via `node scripts/run-rl-arena.mjs --ckpt .local/train/ppo/gru256_v9_ppo_r3/best.pt --label rl-gru256-v9-trial-02 --device cuda --no-obs` to confirm `footballhat` crafts complete cleanly into inventory (`hats` increase) without bare-head deaths and push cleanly into live Phase 2.
2. **Unlock Higher `rev 9` Win Rate (`1% -> 20%+`):** Both `r2` and `r3` preserved all 10 flowers and hit `100%` Ham Bat, but `DROP_LANTERN` (`L=-5.1`) and `TOSS_TORCH` (`L=-4.6`) still cool down during long PPO runs, causing `~110s` flower-recharge windows to stretch fights to `450–500s` (`shadow` hits `~10.5/ep`). Next training iteration should keep `DROP_LANTERN`/`TOSS_TORCH` unburied or add a light-aware dark-window curriculum so Wilson maintains high Ham Bat DPS even while flowers recharge.

---

## Live Trial #8 (`0.19.66` Verified), `rev 9` Klei Fire Parity & RTX 3070 PPO Speedup (December 24, 2026)

**Adapter `0.19.66` live-verified in Steam DST Trial #8 (`aborted swings <0.27s` cut in half: `26.9% -> 13.5%`, `r=4.87` child `lanternlight`, clean `DROP_LANTERN -> EQUIP_HAMBAT -> PICKUP_LANTERN`, `0` Charlie hits). Trial #8 also surfaced a live fire-spread gap: torch-ignited AG burned down all 10 arena `flower_cave` lights (`10 -> 3 @ 60s -> 0 @ 200s`), and Wilson over-crafted overflow torches. Fixed in `SIM_SEMANTICS_REV = 9` + non-farmable PPO discipline shaping with `mod/scripts/dst_mcp/combat.lua` completely untouched (`SHA-256 = 53f0e02f5675beea...`).**

### Verified Code & Environment State

- **Revision:** `main` above `8c7a2d0` (RTX 3070 pure-FP32 PCIe/sync PPO speedup: `167k–212k SPS` at `N=2048, T=256, ppo_epochs=2, mb=8`, `3.39 GB` VRAM), adapter **`0.19.66`** installed and live-verified (`mod/modmain.lua` SHA-256 `9b0b083feb832bc3951c7811eb7bcac98d6bf0d1b2945dcbbfdd0c5842537044`; `mod/scripts/dst_mcp/combat.lua` untouched). Note: live verification of `rev 9`-trained checkpoints is pending Live Trial #9.
- **Verified `rev 9` Simulator Physics Parity ([sim/dst-ag-sim](../sim/dst-ag-sim)):**
  - `SIM_SEMANTICS_REV = 9`, `engine_fingerprint = 0xc093_da0b_6745_e156`, `obs_schema_hash = 0x1450_6574_103c_945d` (unchanged).
  - Exact Klei `flower_cave` flammability & fire lifecycle (`flower_cave.lua:336-337`, `standardcomponents.lua:178-245`, `propagator.lua:3,35,92-102,155-233`, `burnable.lua:212-288`, `fire.lua:22`, `health.lua:81,189,245`): burning AG (`range 7.0u`, `7.75/s`) and burning flowers (`range 4.0u`, `4.0/s`) emit `PROPAGATOR_DT = 0.5s` pulses that heat nearby unburnt flowers (decay `0.5/s`, rerolled `outCubic` heat cap) past `flashpoint 7.5` into a `7.5s` smolder (`StartWildfire`, accelerated up to `2.2×` by retained nearby heat within `12u`), then ignite for `20.0s` (`MakeMediumBurnable`) **preserving the flower's own `On`/`Recharging`/`Charged` light cycle alongside a separate `4.0u` FXLevel-3 flame** (verified against Live Trial #8 flower `101508` holding `r=11.58` until abrupt burnout at `34.07s`) before turning permanently into `Burnt` ashes (`radius = 0`).
  - Burning AG (`<3.0u`) and burning `flower_cave` (`<2.0u`) proximity fire damage fires on `0.5s` propagator pulses (`1.9375 HP` / `2.0 HP` unarmored per pulse) after `1.0s` `fire_timestart`, with exact Klei `FIRE_TIMEOUT = 0.5s` (`PLAYER_FIRE_DECAY_SECS = 0.5`) out-of-fire warmup reset.
  - Vanilla empty-hand `CraftTorch` auto-equips into `HANDS`. Verified by `truth_gate_21` and `truth_gate_23_flower_cave_fire_burnout_and_empty_hand_craft`.
- **Clean Non-Farmable PPO Discipline Shaping ([sim/train/ppo.py](../sim/train/ppo.py)):**
  - Opt-in strictly non-negative penalties (subtracted from reward, default `0.0`, computed strictly from client-visible `pre_obs` before in-place `env.step`, persisted in `REQUIRED_RESUME_KEYS`): `--torch-ag-pen` (`ATTACK_AG` while holding torch), `--light-in-light-pen` (holding lantern/torch inside confirmed hands-free/stationary light: fresh combat-vision glowberry `obs[10] >= 0.65`, or lit `flower_cave`/landed ground torch when not mid-swing or attacking a dark target outside stationary light; excludes unconfirmed ground lanterns), and `--overcraft-pen` (`CRAFT_FOOTBALLHAT` at `>= 3` hats or `CRAFT_TORCH` with `>= 1` carried or ground torch, matching AGENTS.md's single-torch policy).
- **Full Automated Test Suites (ALL PASSING on native Windows PC + RTX 3070):**
  - **Rust release (`cargo build --release && cargo test --release`):** **23/23 passed** (3 lib + 2 parity + 18 truth_gate).
  - **Python + CUDA (`unittest discover -s sim/train`):** **36/36 passed** (`torch 2.14.1+cu126`, CUDA True on RTX 3070).
  - **Node + Installed-Game Lua (`npm test`):** unchanged since `0de65e1` (zero JS/Lua edits): **732 passed, 0 failed, 2 expected Windows symlink skips**.

### Live Trial #8 & `rev 8` `GRU-256` Training Ledger

- **Best `rev 8` `GRU-256` (`gru256_v8_horizon_r4/best.pt`, `upd 60`, `n=100` Day 9.74 Val @ 200ms RTT, `0.00%` takeover):**
  - **`4.0%` Win / `4.0%` Kill** (`4%` Spiders=ON + `4%` Spiders=OFF) / **`97.0%` Phase 2** / **`6,522` mean AG dmg** / `3.37` AG hits / `0.08` Charlie / `4.0` sh_kills / `82.8%` action_ok / **18/18 active verbs** (`blues_left 2.99 -> 0.24`, `glows_left 1.48 -> 0.18`). Prior `r3/best.pt`: `4.0% Win / 5.0% Kill` (`6%/8%` Spiders=OFF) / `96% P2` / `6,449` dmg.
- **Live Trial #8 (`.local/human-demos/rl-gru256-v8-trial-01.jsonl`, `gru256_v8_horizon_r4/best.pt`, adapter `0.19.66`, Lag Comp OFF, `combat.lua` disarmed):**
  - `338.4s`, `5,077` frames, `1,517` RPCs, `2,957` policy steps (`~4.4ms` CUDA latency), `24` P1 stuns, `0` Charlie hits, `0` bridge/adapter errors, outcome `wilson_died` (**0 live RL kills yet** across Trials #1–#8).
  - **Verified `0.19.66` & `rev 8` parity live:** aborted swings `<0.27s` dropped `26.9% -> 13.5%` (`21/156`); dropped ground lantern reported exact child `lanternlight` radius (`r=4.87`); clean `DROP_LANTERN -> EQUIP_HAMBAT -> PICKUP_LANTERN`, `EAT_BLUECAP`, `EAT_GLOWBERRY`, `CRAFT_FOOTBALLHAT`, and Crawler kill (`San 11 -> 26`).
  - **Surfaced `rev 9` gaps:** Wilson swung Torch `99/156` (`63.5%`) vs Ham Bat `57/156` (`36.5%`), igniting AG -> burning AG wiped out arena `flower_cave` lights (`10 -> 3 @ 60s -> 0 @ 200s`, blocking Phase 2 across `24` stuns) and crafted `4` overflow torches onto the ground (`grass 36 -> 18`, `twigs 19 -> 1`).

---

## `rev 8` Swing-Cancel / `doshortaction` Parity, Adapter `0.19.66` & Honest `rev 8` `GRU-256` Baseline (December 24, 2026)

**Live Trial #7 surfaced a major sim-to-real gap (`26.9%` of swings aborted pre-Frame-8 by `rev 7`'s mid-swing hand-swap exploit). Fixed in `SIM_SEMANTICS_REV = 8` + adapter `0.19.66` with `mod/scripts/dst_mcp/combat.lua` completely untouched (`SHA-256 = 53f0e02f5675beea...`).**

### Verified Code & Environment State

- **Revision:** `main` above base `ac3f48f`, adapter **`0.19.66`** installed locally (`mod/modmain.lua` SHA-256 `9b0b083feb832bc3951c7811eb7bcac98d6bf0d1b2945dcbbfdd0c5842537044`; `mod/scripts/dst_mcp/combat.lua` untouched). Note: live Steam DST Trial #7 ran on `0.19.65`; live verification of `0.19.66` + honest `rev 8` `GRU-256` checkpoints is pending the next live trial.
- **Verified `rev 8` Simulator Physics & Mask Parity ([sim/dst-ag-sim](../sim/dst-ag-sim)):**
  - `SIM_SEMANTICS_REV = 8`, `engine_fingerprint = 0xbc80_eef1_c133_a49e`, `obs_schema_hash = 0x1450_6574_103c_945d` (unchanged).
  - Klei `SGwilson` + `PlayerController` parity: mid-swing `Equip*` / `DirectWalking` / `DropLantern` / `PickupLantern` cancel active swings (`exit_swing()`); `DropLantern` / `PickupLantern` execute 6-tick `doshortaction` and cancel cleanly into `ShortActionKind::Cancelled` on `DirectWalking`; busy rejected targeted attacks preserve queued flinch dodge `move_dir`; `GroundLantern.lit: bool` modeled separately from fuel (`mininglantern.lua:ontakefuel`), requiring a lit ground lantern with `>= 1.5%` (`7.02s`) burn margin for ground refuels (below `1.5%`, pick up and refuel in inventory). Verified by `truth_gate_22_rev8_swing_cancel_and_doshortaction`.
- **Adapter `0.19.66`, Dataset & Viewer Hardening:**
  - [mod/modmain.lua](../mod/modmain.lua): Reads child `lanternlight` `Light:GetRadius()` for ground lanterns (`mininglantern.lua`), decoupled `pending_refuel` receipt verified strictly from replicated `percentused` / `lanternlight` radius (`ADDWETFUEL` for wet bulbs), monotonic `move_hold_req_id` freshness guard (drops stale pipelined HTTP replies while letting fresh post-dispatch dodges execute immediately), same-item post-toss `restore_hands` attack gating, and clean movement/refuel retirement on activation replacement.
  - [sim/train/dataset.py](../sim/train/dataset.py): Matches `0.19.66` lantern radius/visibility/fuel masking and decodes `ControllerUseItemOnItemFromInvTile` / `ControllerUseItemOnSceneFromInvTile` + `ADDWETFUEL` refuel labels.
  - [sim/train/ppo.py](../sim/train/ppo.py) / [sim/train/distill_gru.py](../sim/train/distill_gru.py): Persists `target_kl` & `spider_frac` on resume, preserves clipped critic loss on KL early-stop, and warm-starts full `student.actor` on matching arch/hidden_dim.
  - [sim/viewer/index.html](../sim/viewer/index.html): Renders unlit (`r === 0`) ground lanterns dimmed with zero light halo.
- **Full Automated Test Suites (ALL PASSING on native Windows PC + RTX 3070):**
  - **Rust release (`cargo build --release && cargo test --release`):** **22/22 passed** (3 lib + 2 parity + 17 truth_gate).
  - **Python + CUDA (`unittest discover -s sim/train`):** **34/34 passed** (`torch 2.14.1+cu126`, CUDA True on RTX 3070).
  - **Node + Installed-Game Lua (`npm test`):** **732 passed, 0 failed, 2 expected Windows symlink skips** (all 31 test files including `demo-record.test.mjs` 6/6 and `mod-gameplay.lua`).

### Live Trial #7 Autopsy & Honest `rev 8` `GRU-256` Training Ledger

- **Live Trial #7 (`.local/human-demos/rl-gru256-h2-trial-01.jsonl`, `gru256_v7_horizon_r2/best.pt`, adapter `0.19.65`, Lag Comp OFF, `combat.lua` disarmed):**
  - `375.6s`, `5,635` frames, `1,793` RPCs, `24` P1 stuns, `156` swings (`117` hambat, `38` torch, `1` bare-handed), outcome `wilson_died` (**0 live RL kills yet** across Trials #1–#7).
  - Root-cause finding: **`42/156` (`26.9%`) swings aborted `<0.27s` (pre-Frame-8)** because `rev 7` allowed mid-swing `EquipHambat`/`EquipLantern` swaps without cancelling the swing -> fixed in `rev 8`.
- **`gru256_v8_dagger_ppo_r2` (`160.2M` steps on RTX 3070, `upd 611/611`, evaluated on final `rev 8` DLL, `n=100` Day 9.74 Val @ 200ms RTT, `0.00%` takeover):**
  - **Overall:** `0.0%` Win / **`2.0%` AG Kill** (`4.0%` Spiders=OFF, `0.0%` Spiders=ON) / **`94.0%` Phase 2** (`98.0%` Spiders=ON, `90.0%` Spiders=OFF) / **`6,092` mean AG dmg (`max = 10,001`)** / `319.8s` mean_t / `86.2%` action_ok.
  - **Diagnostics for `r3` push:** Strong AG defense (`2.03` AG hits/ep, `16.0` col_stuns, `7.3` leap_stuns, `0.12` Charlie hits, `3.54` spare hats, `71%` lantern), bottlenecked by Phase-2 chip damage (`11.58` shadow hits, `5.30` tentacle hits, `0.0` shadow kills, `DROP_LANTERN`/`TOSS_TORCH` unused).

---

## Live Sim-to-Real RL Policy Bridge, `rev 7` Fire-Damage Fix & RTX 3070 `GRU-256` Push (December 23, 2026)

**Both Windows PC goals completed through live Steam DST verification and multi-pass Codex code review, with `mod/scripts/dst_mcp/combat.lua` completely untouched (`SHA-256 = 53f0e02f5675beea...`).**

### Verified Code & Environment State

- **Revision:** `main` above base `9d22a8b`, adapter **`0.19.65`** installed locally (`mod/modmain.lua` SHA-256 `040ea525c4c819c1...`; `mod/scripts/dst_mcp/combat.lua` untouched). Note: live Steam DST trials #1–#6 ran on `0.19.64`; live verification of the `0.19.65` safety hardening (manual takeover revocation, generation-guarded callbacks, inference-outage movement release, container `opened` flag) is pending the next live run.
- **Loopback Live RL Policy Bridge & Native Executor (zero edits to `combat.lua`):**
  - [sim/train/dataset.py](../sim/train/dataset.py): Shared `FrameObsTracker` / `FrameObsResult` (single source of truth for offline BC and live inference; supports `rope_cnt`, `ag.burning`, burning ground torches with `landed`, and carried vs missing lantern legality masking).
  - [sim/train/live_policy.py](../sim/train/live_policy.py): Loopback-only (`127.0.0.1:8767`, `403` browser `Origin` rejection) `GET /health` (exposing `ckpt_resolved`, `ckpt_sha256`, `obs_schema_hash`, `engine_fingerprint`, `device`, `deterministic`), `POST /reset`, `POST /act`. Supports both `mlp` and `gru` checkpoints, enforces strict schema/fingerprint locks, registers RPCs before inventory-delta extraction, and preserves batched RPCs from minor `<1s` out-of-order pipelined frames.
  - [src/bridge.mjs](../src/bridge.mjs) / [src/tools.mjs](../src/tools.mjs): Registered MCP tool `dst_rl_policy` (`49` total tools). Strictly session-bound (`expected_session`, `activation_id`), requires Lag Compensation OFF (`movement_prediction !== true`), mutually exclusive with commands/tasks/play/defense, and auto-disarms on session change, disconnect, death/ghost, `dst_stop`, or local manual operator takeover.
  - [mod/modmain.lua](../mod/modmain.lua) (`0.19.65`): Separate 10 Hz `rl_policy` executor using native `SendRPCToServer` calls (`DirectWalking`, targeted `LeftClick(ACTIONS.ATTACK, noforce=true)` + melee `AttackButton` chaining + `StopControl(CONTROL_ATTACK)` without targeting neutral thulecite walls, 2-step `rope -> footballhat`, 2-step `EQUIP torch -> RightClick(TOSS)`, spare-helmet auto-equip, full-inventory cursor overflow clearing via `RPC.EquipActiveItem` / `RPC.ReturnActiveItem`, ground-lantern refuel radius refresh, manual input revocation, generation-guarded callbacks, and bounded `1.0s` inference-outage movement release).
  - [scripts/run-rl-arena.mjs](../scripts/run-rl-arena.mjs): Automated live trial runner (validates checkpoint digest & sim locks before touching saves, archives previous saves under `claimServerStorage` lease before restoring Day 9.74 checkpoint, verifies owned native Caves `world_id` & `players === 1` + `expected_session` before arming, monitors inference step progress, detects `minotaurchest.opened` separately from kill, and verifies graceful save-and-shutdown of both shards).
- **Verified `rev 7` Simulator Physics Fix ([sim/dst-ag-sim](../sim/dst-ag-sim)):**
  - `SIM_SEMANTICS_REV = 7`, `engine_fingerprint = 0x740b_494f_2ede_c74d`, `obs_schema_hash = 0x1450_6574_103c_945d` (unchanged).
  - Modeled real DST burning-AG fire proximity damage surfaced in Live Trial #4 (`standardcomponents.lua` `MakeLargePropagator`, `propagator.lua`, `health.lua:DoFireDamage`): `3.0u` damage range, `3.875` unarmored HP/s (`7.75 * 0.5` PvP mod) after `1.0s` `fire_timestart` (elapsed clock kept running during `<1.5s` short retreats), `1.5s` decay reset. Verified by `truth_gate_21_burning_ag_fire_proximity_damage`.
- **Full Automated Test Suites (ALL PASSING on native Windows PC + RTX 3070):**
  - **Rust (`cargo test --release`):** **21/21 passed** (3 lib + 2 parity + 16 truth_gate).
  - **Python + CUDA (`unittest discover -s sim/train`):** **32/32 passed** (`torch 2.14.1+cu126`, CUDA True on RTX 3070).
  - **Node + Installed-Game Lua (`npm test`):** **732 passed, 0 failed, 2 expected Windows symlink skips** (`372.3s`, all 31 test files including `mod-gameplay.lua`, `demo-record.test.mjs`, and `tools.test.mjs`).

### Live Steam DST RL Trials Ledger (Real Windows Steam Build 768736, Lag Comp OFF, `combat.lua` DISARMED)

All 6 live trials restored from immutable Day 9.74 World 7 checkpoint (`.local/guardian-fight-checkpoint/dst-dev`) with passive 20 Hz `source="bot"` traces in `.local/human-demos/` (gitignored):

| Trial | Trace | Model (`arch`) | Mod | Duration | Highlights & Findings |
|---|---|---|---|---:|---|
| #1 | `rl-r5mps-trial-01.jsonl` | `b768v6_r5_mps` (`MLP-256`) | `0.19.63` | 118s (aborted) | Surfaced `AttackButton` non-closing/wall-targeting & 1-slot `4.3 Hz` throttle -> fixed with targeted `LeftClick(ATTACK)` + 2-slot pipelining (`9.1 Hz`). |
| #2 | `rl-r5mps-trial-02.jsonl` | `b768v6_r5_mps` (`MLP-256`) | `0.19.63` | 179.3s | `~3,038` est. dmg, `3` Crawler kills, `13` P1 stuns; surfaced ground-lantern `obs[15]` nil drop & craft RTT cancel -> fixed. |
| #3 | `rl-r5mps-trial-03.jsonl` | `b768v6_r5_mps` (`MLP-256`) | `0.19.63` | 281.5s | `0` dark frames, `15` P1 stuns, `2` live 2-step `rope -> footballhat` crafts; surfaced full-inventory `active_item` cursor overflow deadlock -> fixed in `0.19.64`. |
| #4 | `rl-r5mps-trial-04.jsonl` | `b768v6_r5_mps` (`MLP-256`) | `0.19.64` | 349.5s | `135` swings (`18` P1 stuns, `~3.5–3.8k` est. dmg), `3` Crawler kills, `2` Glow Berries eaten, `0` Charlie hits, `ReturnActiveItem` `8×` clean. **Surfaced `rev 7` sim gap:** lost `27` unarmored HP standing `<3.0u` from burning AG. |
| #5 | `rl-gru256-trial-01.jsonl` | `gru256_v7_dagger_r2` (`GRU-256`) | `0.19.64` | 215.3s | **`0` AG hits for first `181.9s`**, `14` P1 stuns, `2` shadow kills (`crawlinghorror` + `terrorbeak`), `2` Glow Berries, `2` hats crafted + auto-equipped, **`1` live `TOSS_TORCH`**, only `1 HP` fire dmg (down from `27 HP`). |
| #6 | `rl-gru256-trial-02.jsonl` | `gru256_v7_polish` (`GRU-256`) | `0.19.64` | **420.6s** | Longest live neural-net run (`7m01s`, `6,310` frames, `1,700` RPCs): `22` P1 stuns, **`~3,938` direct dmg (1 swing shy of Phase 2)**, **`192.2s` straight with `0` AG hits**, `3` Crawler kills, `0` Charlie hits, survived `72.3s` at `1 HP`. |

**Honest live ledger:** **0 live RL Ancient Guardian kills yet** (real gameplay outcome = `wilson_died` on trials #2–#6; trial #1 operator-aborted). Both `MLP-256` and `GRU-256` demonstrate coherent pillar-baited stuns, shadow kills, 2-step helmet crafting, glowberry timing, and zero Charlie deaths under real 200ms Lag-Comp-OFF DST.

### RTX 3070 `GRU-256` Throughput Benchmark & `rev 7` Training Ledger (`n=100` Day 9.74 Val @ 200ms RTT)

- **RTX 3070 `GRU-256` CUDA throughput (`rev 7`, 12 Rust threads):**
  - `N=512, rollout=auto (cpu)`: `24,259 SPS` (`407 MB` VRAM)
  - `N=512, rollout=train (cuda)`: `30,315 SPS` (`+25%`)
  - `N=1024, rollout=train (cuda), ppo_epochs=4, mb=16`: `41,542 SPS` (`473 MB` VRAM)
  - `N=1024, rollout=train (cuda), ppo_epochs=2, mb=8`: **`65k–91k SPS`** (`~111k SPS` during critic warmup, `<500 MB` VRAM).
- **On-policy DAgger vs Offline BC (`sim/train/distill_gru.py`):**
  - Offline BC from `140` harvested clean `rev 6` wins (`512,909` steps) dropped stochastic Win `21.9% -> 6.2%` (`entM=0.743`) due to covariate shift and `init_h=None` boundary mismatch.
  - On-policy DAgger KL distillation (`dagger_distill_to_gru`, `80` rounds = `5.2M` steps in `96.5s` on RTX 3070) hit **`kl=0.0158, mv_acc=96.7%, vb_acc=98.6%`**, matching the teacher on stochastic rollouts (`21.9%` Win / `31.2%` Kill / `8,472` Dmg).

| Run (`rev 7` eval, `n=100` val) | Arch | Steps | Best Upd | Overall Win / Kill | Spiders=ON Win / Kill | Spiders=OFF Win / Kill | Phase 2 | Mean AG Dmg | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `b768v6_r5_mps` (teacher on `rev 7`) | `MLP-256` | 150M (`rev 6`) | `2289` | `24.0% / 27.0%` | `22.0% / 24.0%` | `26.0% / 30.0%` | `99%` | `8,262` | Prior `rev 6` teacher evaluated on `rev 7`. |
| `gru256_v7_dagger` (DAgger init) | `GRU-256` | `5.2M` KL | `80` | `16.0% / 21.0%` | `14.0% / 18.0%` | `18.0% / 24.0%` | `99%` | `7,962` | `96.7%` move / `98.6%` verb teacher agreement. |
| `gru256_v7_dagger_r1` | `GRU-256` | `63M` PPO | `160` | `19.0% / 21.0%` | `16.0% / 18.0%` | `22.0% / 24.0%` | `98%` | `7,814` | Collapsed after `upd 160` when `CRAFT_FOOTBALLHAT` decayed to `0%` (`86%` bare-head deaths). |
| **`gru256_v7_dagger_r2`** | **`GRU-256`** | **`105M` PPO** | **`320`** | **`23.0% / 26.0%`** | **`16.0% / 16.0%`** | **`30.0% / 36.0%`** | **`99%`** | **`7,631`** | **Best `GRU-256` overall & Spiders=OFF (`30%/36%` beats teacher `26%/30%`);** tentacle hits cut `3.16 -> 1.9/ep`. Later dipped from `hp_heal=0.022` raw Blue Cap sanity crash. |
| `gru256_v7_polish` | `GRU-256` | `80M` PPO | `420` | `19.0% / 22.0%` | `8.0% / 10.0%` | `30.0% / 34.0%` | `99%` | `7,759` | Clean utility profile (`hp_heal=0.0`, `hat_craft_bonus=0.12x2`, `hats=1.5`, `torches=2.7`, `tn=1.4–2.2`). |

### Key Next Steps
1. **Verify `0.19.65` live & push `GRU-256` past 50%+ Win Rate on RTX 3070:**
   - Focus next CUDA PPO push on `Spiders=ON` survivability (currently the main gap: `16%` vs `30%` Spiders=OFF on `gru256_v7_dagger_r2/best.pt`), keeping `hp_heal_coef = 0.0`, `hat_craft_bonus = 0.12–0.25 × 2`, and low `ent_move / ent_verb`.
   - Investigate real-vs-sim P1 DPS gap (live trials hit `~3.5–3.9k` dmg in `350–420s` vs sim P2 entry in `~110–140s`): compare live `.local/human-demos/rl-gru256-trial-02.jsonl` side-by-side in `sim/viewer/index.html` to check whether live AG melee window / pillar-stun positioning / 10 Hz vs 30 Hz cadence is costing 1–2 swings per stun.

---

## Rust Ancient Guardian Simulator, Hybrid GPU PPO & Live Sim-to-Real Transition (December 23, 2026)

**Work is transitioning from macOS Apple Silicon training back to the native
Windows PC workstation (CUDA GPU + Steam/DST host) for both recurrent (`GRU`)
policy scaling and live sim-to-real DST testing.**

### Verified Code & Environment State

- **Revision:** `main` at `808d4ea` (plus this handoff update), working tree
  clean. All simulator, viewer, and hybrid GPU PPO changes passed multi-round
  Codex code review and live verification.
- **Clean-room 30 Hz Rust Ancient Guardian simulator ([sim/dst-ag-sim](../sim/dst-ag-sim)):**
  - `SIM_SEMANTICS_REV = 6`, `engine_fingerprint = 0xb468_db85_b76a_55fc`,
    `obs_schema_hash = 0x1450_6574_103c_945d`.
  - Exact Day 9.74 World 7 layout/kit + domain randomization, build-768736
    Ancient Guardian P1/P2 stategraph (`paw_loop`, solid cooldown-pillar
    sliding, `4.10u` `atk_cd`-gated running `Gore`, `105t` run cap, falling
    cave-ins, `jump_atk_pre` 1.00s lock + 2-ring GroundPound, `stun_pst`
    recovery, `bigshadowtentacle`), sanity shadows (`SGshadowcreature`
    `animqueueover` teleport timing), spiders, light/lantern/glowberry/Charlie,
    Wilson torch-toss skill, post-kill chest clear/open, and a 150–250ms
    Lag-Comp-OFF RTT queue.
  - Strictly client-visible 196-float ego-centric actor observation
    ([sim/dst-ag-sim/src/obs.rs](../sim/dst-ag-sim/src/obs.rs)) with factored
    legality-masked outputs (`move_17`, `verb_18`) and optional 16-float
    training-only CTDE Omni-Critic ([sim/dst-ag-sim/src/ffi.rs](../sim/dst-ag-sim/src/ffi.rs)).
  - **Rust tests:** `cargo build --release && cargo test --release` passes
    **20/20** on both macOS and native Windows (`dst_ag_sim.dll`, 3 lib + 2
    parity + 15 Truth Gate & regression tests; 681 human-demo snippet parity
    at `mean_drift = 2.46u`).
- **HTML5 visual replay verifier ([sim/viewer/index.html](../sim/viewer/index.html)):**
  - Side-by-side playback for `.local/human-demos/*.jsonl`, live traces, and
    Rust sim rollouts; HUD height lock (no AG-charge canvas jump), AG `stun_pst`
    `REC` arc, spiders, responsive narrow panes, adaptive zoom (`0.5` min), and
    automated Node DOM + DPR (`1 / 1.25 / 2`) regression tests.
- **Hybrid CPU-rollout / GPU-update PPO ([sim/train/ppo.py](../sim/train/ppo.py), [sim/train/model.py](../sim/train/model.py)):**
  - Supports `--device {cpu,mps,cuda,auto}` and `--rollout-device {auto,cpu,train}`.
  - Portable CPU-serialized checkpoints (`load_checkpoint` /
    `load_checkpoint_with_training_state` preserve strict `engine_fingerprint`
    and `obs_schema_hash` locks across CPU, MPS, and CUDA).
  - **Python + GPU tests:** `python -m unittest discover -s sim/train -p "test_*.py" -v`
    passes **17/17** live on both macOS MPS and Windows CUDA (`RTX 3070`,
    `torch 2.14.1+cu126`), verifying CPU-vs-GPU numerical parity, shadow sync,
    KL controls, and bidirectional cross-device resume (`accel -> CPU` MLP and
    `CPU -> accel` GRU).

### Verified `rev 6` Training Ledger (Honest Validation, `n=100` @ 200ms RTT)

All runs below are stateless `MLP-256` policies evaluated deterministically on the
stratified Day 9.74 validation split (`50` Spiders ON + `50` Spiders OFF, 200ms
Lag-Comp-OFF RTT, `takeover_rate = 0.00%`):

| Run | Hardware | Steps | Best Update | Win (Chest) | AG Kill | Phase 2 | Mean AG Dmg | Hits/ep (`ag / sh / tn`) | Timeout |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| `r9_tent_50plus` (zero-shot `rev 5 -> 6`) | CPU | 0 | — | 1.0% | 2.0% | 82% | 5,775 | `6.15 / 4.07 / 0.84` | 0% |
| `b768v6_r2_sharp` | macOS CPU (`69k SPS`) | 100M | `1320` | 10.0% | 11.0% | 96% | 6,865 | `4.94 / 4.02 / 2.53` | 0% |
| `b768v6_r4_clean` | macOS CPU (`69k SPS`) | 100M | `1140` | 19.0% | 23.0% | 98% | 8,016 | `4.34 / 5.20 / 3.10` | 0% |
| **`b768v6_r5_mps`** | **macOS MPS (`185k SPS`)** | **150M** | **`2289`** | **26.0%** | **28.0%** | **99%** | **8,257** | **`4.26 / 3.71 / 3.12`** | **0%** |

- **`b768v6_r5_mps` per-queue breakdown (`upd 2289`):**
  - `Day9.74 Spiders=ON  @200ms`: `Win = 24.0% | Kill = 26.0% | P2 = 100.0% | Dmg = 8,113`
  - `Day9.74 Spiders=OFF @200ms`: `Win = 28.0% | Kill = 30.0% | P2 = 98.0% | Dmg = 8,401`
  - Remaining supplies at episode end: `1.94` hats, `5.5` pigskins, `20.7` grass,
    `93%` lantern, `5.04` torches, `2.99` bluecaps, `1.82` glowberries — Wilson
    still dies from avoidable chip damage, not resource exhaustion.
- **Reward shaping lessons to keep:**
  - Keep `hp_heal_coef = 0.0` and `shadow_kill_bonus <= 0.15 × 4` (higher values
    cause bluecap-eating shadow farming).
  - Keep `ent_move / ent_verb` low (`0.0003–0.0008`) when fine-tuning strong
    actors.
  - Keep `tentacle_prox_pen` gentle (`0.04–0.06`, never `>= 0.14` while
    `dmg_scale` is low, or Wilson retreats out of Phase-2 melee).

### Measured Windows PC RTX 3070 CUDA Benchmark (`N=512, T=128`)

- Raw Rust simulator (`dst_ag_sim.dll`, 12 threads): **`1.62M SPS`** (`0.040s` / 65,536 steps).
- `MLP-256` (`--device cuda --rollout-device auto`): `~108k SPS`, **`198 MB` peak VRAM**.
- `MLP-512` (`--device cuda --rollout-device auto`): `~69k SPS`, **`309 MB` peak VRAM**.
- `GRU-256` (`--device cuda --rollout-device auto`): `~35k SPS`, **`387 MB` peak VRAM** (`cuda_upd = 0.825s`, 2× faster than MPS).
- `GRU-512` (`--device cuda --rollout-device auto`): `~21k SPS`, **`703 MB` peak VRAM**.
- Tip: benchmark `--rollout-device train` (full CUDA rollout + update) for
  `GRU-256` / `GRU-512` on RTX 3070 — CUDA launch overhead is tiny, so running
  GRU rollout inference on GPU may substantially beat CPU rollout inference.

### Next Priority Workstreams on Windows PC

1. **Live DST Sim-to-Real Policy Bridge & Early Reality Check (Do NOT touch `combat.lua`!):**
   - `combat.lua` is explicitly **outside scope** — never tweak heuristics in it.
   - Instead, build a **tiny, clean RL inference/action bridge**:
     - Reuse the tested frame-to-`(obs_196, move_mask_17, verb_mask_18)` logic
       from [sim/train/dataset.py](../sim/train/dataset.py) in a loopback Python
       inference server (loads `ActorNet` + optional GRU hidden state, `< 1 ms`
       inference per tick).
     - Add a thin Lua RL execution hook in [mod/modmain.lua](../mod/modmain.lua)
       that posts the existing 20 Hz arena snapshot (`demo_rec` frame) and
       executes the returned `(move_17, verb_18)` purely through native client
       `SendRPCToServer` calls while keeping Lag Compensation OFF and passive
       demo recording ON so every live RL trial can be inspected side-by-side in
       [sim/viewer/index.html](../sim/viewer/index.html).
   - Run early live trials from the immutable Day 9.74 checkpoint
     (`.local/guardian-fight-checkpoint/dst-dev`) to surface any sim-vs-real
     micro-gaps immediately before pushing to 90%+ in sim.
2. **Recurrent Lookback (`GRU-256`) Distillation + CUDA PPO Push (Breaking the MLP Ceiling):**
   - `ActorNet` / `OmniCriticNet` already support `--arch gru` with exact
     episode-reset sequence handling and CUDA backprop ([sim/train/model.py](../sim/train/model.py)).
   - Harvest high-quality winning rollouts from `b768v6_r5_mps/best.pt` (e.g.,
     filtered for `ChestOpened`, high ending HP, low AG/tentacle hits), distill
     via Behavioral Cloning into a fresh **`--arch gru --hidden-dim 256`**
     policy so it inherits `r5_mps`'s skills while gaining temporal memory for
     200ms in-flight RPCs, pillar cooldowns, AG `atk_cd`, and shadow teleports,
     then push CUDA PPO toward 60–90%+ win rate.

---

## Ancient Guardian Combat Campaign (Paused after Attempt 200 · December 22, 2026)

**Paused at operator request after Attempt 200.** All local runtime processes are
stopped cleanly: isolated dedicated server exited `code=0, saved=true` on both
shards (snapshot 15 in `.local/guardian-fight-01/dst-dev`), Steam DST client
closed, OBS stopped (`DST-2026-12-22-16-28-06.mp4` finalized locally), and
MCP bridge (`port 8766`) stopped. No attempt or timer is armed.

- **Revision & build:** Dirty working tree on `main` above base commit
  `3866d14e626fb1129d143fa99cf9f10fe54523e5`, adapter **`0.19.62`** installed
  locally (`mod/modinfo.lua`, `mod/modmain.lua`, `mod/scripts/dst_mcp/combat.lua`,
  `src/bridge.mjs`, `src/server.mjs`, `src/tools.mjs`, `test/tools.test.mjs`,
  plus untracked `scripts/play-arena.mjs`, `test/demo-record.test.mjs`,
  `test/guardian-combat.test.mjs`). Windows Steam build 768736, **Lag
  Compensation OFF**, unmodified client, zero server cheats or hidden state.
  Live verification of `0.19.62` is pending the next live session.
- **Checkpoint save:** Immutable Day 9.74 World 7 arrival checkpoint preserved
  untouched at `.local/guardian-fight-checkpoint/dst-dev` (copied from
  `.local/rush-07-retry-3`: Wilson 150 HP, 148 hunger, 36 sanity, 38.7% Ham Bat,
  2 Football Helmets + 7 spare pigskins, 79% Lantern + 18 bulbs, 23% Torch +
  grass/twigs, 2 Lesser Glow Berries, 3 raw Blue Caps, 1 stale Meat).
- **Campaign result (honest ledger):** **0 live kills in 200 attempts**
  (`166` traced runs in `.local/guardian-fight-01/*-trace.json`, local OBS
  recordings). Wilson now routinely clears Phase 1 with `145–150/150 HP`,
  survives 7–10+ minutes into Phase 2, chains 10/14 leap stuns and 29+ column
  stuns, kills nightmare creatures live for sanity recovery, and reaches
  ~75–85% of the Guardian's 10,000 HP pool before dying in late Phase 2.
- **Test status (ALL PASSING on `0.19.62`):**
  - **31 / 31 test files pass (`npm test`):** **727 passed, 0 failed, 2 skipped**
    (expected Windows symlink skips in `test/install-mod.test.mjs`; `323.1s`),
    including:
    - **4 / 4** installed-game Lua harnesses in `test/mod.test.mjs` (`mod-cooking.lua`,
      `mod-ruins-combat.lua`, `mod-sandbox.lua`, `mod-gameplay.lua` — root-caused
      earlier timeout: `mod-gameplay.lua` executes ~1,230 JSON exchanges inside
      pure-JS Fengari at ~190ms/exchange on both `HEAD` and this branch, taking
      ~5m17s total rather than stalling).
    - **53 / 53** in `test/guardian-combat.test.mjs` (full 10,000 HP closed-loop
      Phase 1 + Phase 2 + Shadows + 150ms latency sim + updated Attempt 199/200
      grazing-pillar regression test).
    - **2 / 2** in `test/demo-record.test.mjs` (Node `GameBridge` + installed-game
      Lua Fengari harness verifying 20 Hz passive `SendRPCToServer` hook, shard-load
      reattach, arena entity capture, and `/demo` batch flush).
  - Live HTTP + MCP smoke test of `POST /demo`, `GET /demo/status`, and
    `dst_demo_record` passed against `src/server.mjs` (`0o600` NDJSON write to
    `.local/human-demos/` + path-traversal rejection).
- **Passive Human-Play Demo Recorder (`0.19.62`):**
  - Launch a manual arena session from the immutable Day 9.74 checkpoint with:
    `node scripts/play-arena.mjs` (optional flags: `--label <name>`, `--hz 20`,
    `--no-obs`, `--manual-join`, `--no-restore`).
  - Restores `.local/guardian-fight-01/dst-dev` from `.local/guardian-fight-checkpoint/dst-dev`,
    starts bridge/server/Steam DST, leaves combat 100% disarmed/manual, and arms
    passive 20 Hz recording (`dst_demo_record` -> `POST /demo` ->
    `.local/human-demos/<run_id>.jsonl`), capturing arena state (`p`, `ag`,
    `pillars`, `shadows`, `tentacles`, `lights`, `loot`) + passthrough native
    `SendRPCToServer` human actions (`DirectWalking`, `StopWalking`, `LeftClick`,
    `RightClick`, `AttackButton`, `MakeRecipeFromMenu`, `UseItemFromInvTile`,
    `DropItemFromInvTile`, etc.). Press `Ctrl+C` when done to flush and save/stop
    both shards cleanly.

### Most Interesting & Milestone Matches

| Attempt | Version | Duration | Swings | Verified Highlights & What It Proved | Recording (local) |
|---|---|---:|---:|---|---|
| **#122** | early P2 | `628.7s` (`10m29s`) | `426` | First 10-minute Phase 2 marathon (`146 HP` at 3m); proved sustained Phase 2 leap/column pacing was viable. | `.local/guardian-fight-01/122-trace.json` |
| **#180** | `0.19.44` | `469.3s` (`7m49s`) | `396` | **0 darkness ticks (`0/583`)**, only 2 big hits (`>=18`), sanity rebounded `0 -> 44` via live shadow kills. | `.local/guardian-fight-01/180-trace.json` |
| **#192** | `0.19.53` | **`645.8s` (`10m46s`)** | **`453`** | **Longest & highest-swing run of the campaign**, only 2 big hits in 10m46s, sanity rebounded `0 -> 44`. Exposed late-fight `evade_shadow` tentacle pathing (`11 -> 0`). | `DST-2026-12-22-14-37-16.mp4` |
| **#194** | `0.19.55` | `371.6s` (`6m12s`) | `299` | **100% HITLESS Phase 1 (`88` P1 `stun_hit`s, `150/150 HP` at 2m36s) & 0 charge gores.** Exposed 250ms live RTT false-triggering a `0.30s` leap-stuck reroute and corner-pillar `90°` `esc_open` cliff rejections. | `DST-2026-12-22-15-12-59.mp4` |
| **#195** | `0.19.56` | `443.6s` (`7m24s`) | `378` | **Peak Phase 2 `stun_hit` count: `166` total (`80` P1 + `86` P2, ~8,000+ / 10,000 HP!)**, exact `61.6s` glowberry pacing (`176.8s -> 238.4s`), `71 HP` at `7m07s`, zero leap hits for 7m25s. Died in a 5s Terrorbeak flinch -> gore -> leap chain. | `DST-2026-12-22-15-25-21.mp4` |
| **#197** | `0.19.58` | `367.5s` (`6m08s`) | `276` | **ZERO Ancient Guardian hits for the first 6m10s** (`0` gores, `0` leaps, `0` bites; only 1 big hit all run). Exposed abandoning a dropped lantern during a dark AG stun and `evade_melee` hit-flinch stun-lock inside tentacles. | `DST-2026-12-22-15-44-55.mp4` |
| **#198** | `0.19.59` | `449.6s` (`7m30s`) | `313` | Entered Phase 2 at **`149/150 HP`**, `130` `stun_hit`s (`89` P1 + `41` P2). Exposed a 27s 2-Terrorbeak stun no-swing dodge loop (`fast_shadow_count <= 1`) and dropping lantern pickup too late. | `DST-2026-12-22-15-55-01.mp4` |
| **#199** | `0.19.60` | `286.2s` (`4m46s`) | `179` | **`0/357` dark samples**, **`150/150 HP` through 3m08s** (zero lantern abandons after lantern-tether/early-pickup rewrite). Exposed 15s SE-corner trap (`stays_behind_col` pulling back into 2 Terrorbeaks during `walk_loop` + stale `hold_behind_pillar`). | `DST-2026-12-22-16-17-27.mp4` |
| **#200** | `0.19.61` | `503.9s` (`8m24s`) | `365` | **`144` `stun_hit`s (`81` P1 + `63` P2)**, `29` column stuns, **`10/14` leap stuns**, **`68` `clear_shadow` engagements**, sanity rebounded `0 -> 28` in Phase 2, only `2/621` dark samples, 3rd helmet crafted cleanly (`x3`). Exposed `0.19.61` `hold_behind_pillar` charge-ray false-release (`perp > 2.35`) and a final `4.0u` leap graze (`21 -> 1 HP`). | `DST-2026-12-22-16-28-06.mp4` |

### Key Things Learned (Verified Against Installed DST `scripts.zip` & Live Traces)

1. **Real Lag-Comp-OFF latency is 150–250ms, not 50ms:** Live Steam `response_ms`
   regularly hits `175–215ms`. Any stuck-detection threshold below `0.45s`
   false-triggers on normal command RTT (Attempt 194's `0.30s` leap-stuck check
   steered Wilson 90° into 3 leaps). Movement and attack chaining must use DST's
   native server-side `RPC.AttackButton` chaining (`chainattack_cb`, exact Frame
   13 = 0.433s) and committed move timers (`guardian_commit_move`).
2. **Column hiding geometry & corner pillars:**
   - Permanent `pillar_ruins` hide offset must be `{3.35, 3.6, 3.15}` (never
     `3.0u` -> clips at `d=4.0u`), with `±15°` shoulder fallback.
   - Checking `esc_open` strictly at `90°` tangents steps straight off the two
     adjacent arena cliffs at every corner pillar whenever a fallen boulder lands
     nearby; adding `55°` inward-rim candidates and relaxing loose-boulder pinch
     restored all 4 corner pillars (Attempt 195).
   - Never hard-exclude nearby fallen columns (`ruins_cavein_obstacle`, `tag =
     "charge_barrier"`, `OnChangeToObstacle` 0.5s after `_endfall`, zero ceiling
     rocks); DO hard-avoid falling columns (`y > 0.3` / `fall1..4`, 3.0u radius,
     -40 HP through helmet) while ignoring minor pebble cave-ins.
   - `guardian_pillar_blocks` charge-block width must stay tight (`2.20u`
     permanent / `1.65u` fallen) so Wilson doesn't freeze on a grazing edge, and
     `ag_urgent` must keep `evade_shadow` from stepping Wilson out into active
     `atk` (`dist < 20`) or late `paw_loop >= 1.22s`.
   - `in_front_col` wraps around a pillar require a time-budget slope `< 6.0 u/s`
     (`5.8 u/s`) AND sticky `prev_dive_p` commitment (dropping the `p.d_guardian
     > dist + 1.5` check once committed, since `dist` naturally grows past
     `d_guardian` halfway around the column shoulder!).
3. **Dropped lantern discipline ("stand ground on it, pick it up earlier, or accept the hit"):**
   - Never skip lantern pickup because a shadow is near it (`shadow_on_lantern`
     causes Wilson to bolt into darkness, which is far deadlier than `-4/-10 HP`).
   - Anchor `evade_shadow` tightly around the dropped lantern (`<= 4.2u`), fight
     on the lantern instead of peeling to distant `flower_cave`s, budget early
     stun-end recovery (`early_grab_budget`) to dismiss nearby shadows and grab
     the lantern before `stun_pst`, wait out `"busy"` swing recovery, and re-click
     immediately after a hit-flinch (`>= 0.16s` & `not moving`).
   - `wormlight_lesser` shrinks linearly over `60s` (`IsInLight()` stays `true`
     at a `0.4u` pinhole during `t=21..60s` while `CanEntitySeeTarget` blinds
     Wilson to shadows!). Equip lantern at `glow_until` (`21s`) while pacing the
     2nd glowberry until `glow_fading_until - 10` (`~52s`).
4. **Nightmare creature & Phase 2 combat rules:**
   - **1 Crawling Horror alone:** ignore unless directly in the way (pre-hit
     from `<= 4.3u` exploits Wilson's `+0.5u` reach advantage over Crawler's
     `3.0u` trigger -> finish Frame 8 -> cancel-dodge -> post-hit dismissal at
     `0.84s`).
   - **Any Terrorbeak or 2+ nightmare creatures:** prioritize clearing them from
     safety (behind cover with dropped lantern/glowberry, or during AG stuns),
     and ignore far/dark Phase 2 AG stuns to finish live Terrorbeaks. Never
     pre-hit an unbaited `7 u/s` Terrorbeak (`0` range advantage + RTT = trade).
   - **SGshadowcreature teleport timing:** `State "attack"` holds `StateTag("attack")`
     until `animqueueover` (~`1.10s`), suppressing hit-teleport; swing at
     `atk_el >= 0.84s` so Frame 8 lands post-`animqueueover` and before
     Terrorbeak's `1.50s` cooldown reset (`beak_time_ok <= atk_start + 1.48s`).
   - **SGruinsnightmare:** never provoke in `clear_shadow` (75% double 50-dmg
     `horn_attack` counter-pincer); detect `atk_walk_pre` (Frame 20, `0.86s`)
     and sidestep horn projectiles strictly perpendicular.
   - **Phase 2 leaps & tentacles:** `jump_atk_pre` locks target at exact `1.00s`,
     GroundPound Ring 1 hits `4.0u + 2.0u` overshoot, and Ring 2 (`5.35u`,
     `-20 HP`) persists `0.20–0.40s` across `stun_jump_pre -> stun_loop`. Hard-
     avoid `bigshadowtentacle` everywhere (`evade_shadow`, `dodge_leap`,
     `paw_loop`, `return_to_light`) and never let `return_to_light` target
     dim/underfoot flowers (`radius < 2.2` or `dl <= 2.2`).
   - **"Do or do not" crafting:** stop moving first, then hold full craft window
     (`1.25s` torch / `1.1s` helmet) only when safe (`craft_shadow_clear`,
     `hp > 55` unless bare-headed).

### Priority Open Issues for Next Session

1. **Resolved in `0.19.62` (unit-tested, live verification pending):**
   - `hold_behind_pillar` charge-ray false-release (`mod/scripts/dst_mcp/combat.lua:4431-4435`)
     tightened from `clen >= 1.5, along < -0.5 or perp > 2.35` to `clen >= 3.0,
     along < -1.0 or perp > (blocker.permanent and 3.85 or 3.25)`, verified in
     `test/guardian-combat.test.mjs`.
   - `test/mod.test.mjs` verified passing (`4/4`, `319s` solo / `727/729` full
     `npm test`).
   - Passive 20 Hz human-play demo recorder (`dst_demo_record`, `/demo`,
     `scripts/play-arena.mjs`) implemented, installed (`0.19.62`), and verified.
2. **Collect live human Ancient Guardian demos & begin `game-autoresearch` Phase 1:**
   - Run `node scripts/play-arena.mjs` to record 3–10 human arena games
     (`.local/human-demos/*.jsonl`) as ground-truth parity/comparison snippets
     (alongside heuristic traces in `.local/guardian-fight-01/*-trace.json`) for
     the upcoming clean-room Rust `dst-ag-sim` simulator.
3. **Remaining heuristic polish (if continuing heuristic baseline):**
   - Attempt 200's lethal `-20 HP` leap hit (`+496.5s`, `21 -> 1 HP`) came from
     `dodge_leap` choosing a diagonal-under-arc vector (`-ux * 3.2`) that grazed
     AG's landing at exact `d=4.0u` under `~210ms` RTT; prefer pure perpendicular
     (`7.5u`) whenever clear of cliffs/tentacles, reserving `-ux` strictly for
     near-cliff escapes.
   - Attempt 200's two `-20 HP` Phase 2 gores (`+265.7s` from `17.59u`, `+403.0s`
     from `11.76u`) happened on unblocked `bait_pillar_charge -> sidestep_charge`
     transitions.

---

## Objective and current state (Historical · World 7 Arrival)

**December 20, 2026 · World 7 closed at the operator's request.** Wilson
reached the living Ancient Guardian on **day 9.74** with 150 health, 148
hunger and 36 sanity. He stopped before combat. Both shards saved snapshot
12. The game, paired servers, bridge and recording session are stopped.
No attempt is armed. Leave the saves intact and wait for a new play request.

The goal is to reach the connected Guardian approach before day 11 in a
fresh autumn world, equipped and provisioned, then stop and save both
shards. The latest result passed independent review for a **supervised
checkpoint arrival**. A fresh uninterrupted run and the full kit remain
open. The first collection and movement milestone passed through a real
Steam client on both macOS and Windows. The same-route manual versus MCP
movement comparison is still open. Keep Lag Compensation **OFF**.

### Four attempts on World 7

| Attempt | Start | Outcome | Saved pair |
|---|---|---|---|
| Original | Fresh world | Operator stopped on day 2.03 after a coastal Science Machine and a 276-unit rope detour. | 5 |
| Retry 1 | Pre-selection pair 2, day 1 | One inland science visit on day 3. Alive under pursuit in the maze on day 10.15. | 13 |
| Retry 2 | Retry 1, pair 10, day 9 | Blocked shadow approach triggered repeated dodges onto webbing. Saved alive at 74 HP. | 12 |
| Retry 3 | Retry 1, pair 10, day 9 | Connected sighting on day 9.73941. No targeting, windup or attack observed from either side. | 12 |

Each row has separate storage under `.local/`. The original is `rush-07`,
followed by `rush-07-retry-1`, `rush-07-retry-2` and `rush-07-retry-3`.
The successful archive is `.local/rush-07-retry-3/evidence-pair-12/`.
Do not identify a world by snapshot number alone. Both restored shard
hashes matched the source, and 47 files were verified after shutdown.
Six sightings at 20.65 to 18.16 units do not guarantee a safe resume.

### What worked

- Use [the verified opening](../config/guardian-opening.json) as the
  complete `dst_play_start` input on a future fresh run. It matches
  retry 1's 17 ordered goals. Keep four logs for Science, skip the log
  suit and use Winter's Feast pig houses for boards and cut stone.
  Hallowed Nights combat trials are historical. Collect and verify every
  pigskin first. Wilson recovered all 12 drops from two houses.
- Buffer Science and wait for a productive inland site and enough materials
  for the backpack, shovel, spear, Alchemy Engine, helmet and both ropes.
  Retain two grass and two twigs for a torch. Wilson walked 2.77 units
  in the 16.413 seconds between the placement command and the confirmed
  helmet. Equip it before hunting. Recheck the kit before descending.
- In the maze, give `dst_task_start` the goal `{"type":"labyrinth"}`
  to search revealed lanes. Adding `x` and `z` directs the search to a
  specific lane. Verify the actual landing on each edge. Wilson held dry
  ground when the route to a shadow was blocked.
  He killed two crawlers without damage and landed off-web on all 31 edge
  passes. One sample reported darkness during light recovery.
- Two searches stopped after revisiting the same footing. Two directed
  lanes got Wilson past the junction. The final search followed a one-tile
  brick path between gaps. Wilson saw the Guardian 25.446 seconds after
  that search began. The arrival watch cancelled the last walk and
  closed the maze task as failed.
  Confirm the sighting, stop receipt and both shard saves independently.

### Evidence and remaining work

The last live build was clean `a53481695df52272d49a479a0c477eb61112ef1f`
on Windows Steam 768736, adapter `0.19.32`. The [closeout](../NOTES.md#world-7-closeout-2026-12-20)
records the final inventory and interventions. The [research state](../RESEARCH_STATE.json)
pins each trial's hashes. The full suite passed 654 tests with two Windows
symlink skips and all four installed-game Lua harnesses running.

On the recording PC, open `.local/rush-07-retry-1/review.html` at 17:32
for science or `.local/rush-07-retry-3/review.html` at 05:45 for the
Guardian. [Replay instructions](../README.md#guardian-rush-and-local-replay)
cover the local video, clock and trace. Git carries none of these files.
The fastest checkpoint sighting was day 6.51 in World 6, with the Guardian
already winding up. Keep that result separate from World 7.

If the operator requests more work, prioritize the repeated maze landings,
idle mole bait waits and provisioning. The last save has two helmets,
18 bulbs and a full health bar, but only 16.675 usable packed hunger, a
38.7% fresh ham bat and no raw meat or living logs. `rush-08` was reserved
for fresh validation and never created. SkyDive stayed off. Cloud spend
was $0. The [training checks](../GAME_ONTOLOGY.md) remain incomplete.

## Historical Windows Ancient Guardian expedition, December 2, 2026

Retry 19 reached the Labyrinth on day 20.
This particular run ended without seeing or attacking the Guardian. It used commit
`285c283b872fcde75f67ded530e2fd920d5a70e5`, adapter `0.19.11`, and native
actions with Lag Compensation OFF. The route below belongs to owned Caves
world `10D2508B0A6BA3A0`. Use the landmarks on other seeds and reacquire the
footing through the client before acting.

### Follow the stone path to the Labyrinth

1. From the Rocky shelf near `(108, 134)`, travel north across Mud during
   nightmare calm. The witnessed route passed near `(114, 204)`,
   `(118, 247)`, `(129, 320)`, and `(167, 335)`, then reached Underrock
   near `(183, 350)` and brick near `(200, 371)`. This avoided the eastern
   monkey barrels. Ruins statues confirm the platform. The western and
   southern webs explored from this platform led toward Monkey Villages.
2. Cross the northern Ruins platform east along the revealed tile and
   Underrock lanes, roughly via `(215, 387)`, `(237, 396)`, `(259, 396)`,
   and `(283, 396)`, to the eastern bank near `(394, 377)`. Use
   `dst_move_to` with `native_route: true` for the revealed Mud landing
   at `(414.38, 385.52)`. The straight line crosses a gap. The native
   route went around its northern end and arrived in 18.4 seconds with
   Wilson at full health. Let the walk continue while he is progressing.
3. Look for **Mud, a stone path, and light bulbs**, the entrance cues the
   operator identified. Follow the stone path through the eastern Mud near
   `(436, 407)` and `(468, 439)`. The first confirmed Labyrinth brick
   footing was at `(462.35, 445.24)`. From there the path led onto brick
   near `(476.42, 459.50)` and toward a dropper web at `(493.92, 490.61)`.
   Use current revealed connections at each fork.

The Retry 19 OBS recording `DST-2026-12-02-07-33-04.mp4` has first brick footing
at `00:03:35.515` and the edge walk at `00:06:21.490`. It has verified video
and game audio. The file and matching evidence are under the ignored
`.local/windows-guardian-18-retry-19` run directory.

### Practice the edge walk past spiders

- Keep a working light in hand and a spare ready. Use short
  `dst_move_to` legs with `avoid_webs: true` only when a clear strip runs
  beside the web. The adapter checks the straight line before sending the
  ground click and rejects the step if it crosses visible webbing.
- When the web reaches the rim, switch to `dst_follow_cave_edge`. Stage
  within 1.5 units of the visible cave edge, then give it a short forward
  waypoint and a revealed point in the adjacent void on the outward side.
  The native input holds toward the void while moving sideways along the
  collision edge, including where the web overlaps the footing. Recheck the
  foothold, the outward side, and spider pursuit at each corner. Use the
  verified landing as the starting point for the next turn.
- Retry 19's initial edge input was refused because Wilson was too far from
  the boundary. A short staging step fixed adjacency. The next input moved
  from `(490.42, 455.93)` to `(488.50, 458.15)`, about three units, with
  no spider acquisition or damage during the pass. It ended with
  `boundary_ended` on a passable overhang, before clearing the web.
  Practice reacquiring the new boundary and making the next short turn
  onto solid brick. Record each command's actual landing and end reason.
  A full pass was still open on December 2. The December 20 results above
  include confirmed edge crossings on a different map.

### Other findings to carry forward

- **Food, sanity, and light each need their own reserve.** Wilson picked up
  all 12 big meat from three damage-free beefalo kills and entered the caves
  with 150 packed hunger on day 13. One later retry had spare bulbs and still
  lost the route to persistent shadow pursuit at low sanity. Staging with
  cooked blue caps, a full backup torch, spare bulbs, and food gave Wilson a
  clean calm approach to the Ruins. Gather reachable carrots and pick up
  meat after kills when clear. The Daywalker flank had reachable carrots
  confirmed by the native picker, plus a verified bulb patch. At hammered
  pig houses, pick up pigskin first. A pig ate one skin during a prior
  opening while Wilson collected other drops.
- **Have the first stair-exit move ready.** Wilson lost 100 health while
  stationary at one dusk exit. At a different daylight exit, the prepared
  move was dispatched 19 ms after the transfer receipt and he left
  unharmed. Timing and location both changed. For an early protective
  shutdown during pursuit, leave native defense running through the
  launcher save and stop. One attempt died after an explicit stop removed
  its defense. On a qualifying Guardian sighting, use the armed arrival
  watch for the required immediate stop and paired save.
- **Apply combat findings by matchup.** Confirmed-hit recovery steps made
  single-beefalo and tested spider-group fights faster. Wider beefalo spacing
  allowed a guarded seventh axe hit. Spear wear provided a partial impact
  cue. Ham bat relied on target reactions and showed no gain in the tested
  three-spider layout. Tallbird first-hit cancelling gave the same two-hit
  cycles and no whole-fight speed gain. Several variants still missed the
  dodge after hit two. Wait for herdmates to split before countering.
- **Keep the waypoint and verify pickups.** The frog replay resumed on the
  same waypoint after hit stun, and the controlled close hound lunge missed.
  The tested nightmare groups reached the retained waypoint damage-free.
  A single confirmed lantern hit let travel resume under both `safe` and
  `ignore`. A mole kill took three confirmed hits. Verify bait placement,
  emergence, kill, morsel pickup, and bait outcome separately. Later commit
  `85294cf` extended the provisional bait wait and prioritized pigskin
  recovery. The pinned expedition used the earlier build. Meat and cap
  cooking were verified. Carrot and pumpkin lacked typed fire-cooking
  actions. See the [controlled trial results](ANCIENT-GUARDIAN-TODO.md).
- **Batch predictable inputs with the Light agent.** Opening batches
  dispatched follow-ups in 0.24–0.44 seconds after receipt. Independent
  calls typically took 3–5 seconds including tools and reasoning.
  Ultrafast and relative performance against Medium remain unverified.
  Retracing came from repeated scout choices, native pursuit reroutes, and
  some legitimate pathfinding detours. The evidence does not implicate Lag
  Compensation OFF. Retry 19 displayed frame intervals were 16.72 ms at
  p95 and 16.76 ms at p99 over 14,333 samples.

Retry 19 preserved both shards at snapshot `0000000023`, with Wilson last
observed at 136 health, 6 hunger, and 47 sanity, about 75 seconds before
winter on day 21. That save preserves the Labyrinth evidence. Retry 20
restored the earlier day-17 Wilson at 150 health, 36 hunger, and 71 sanity
with a working lantern, then saved both shards at `0000000020` before any
gameplay resumed. Both run directories were preserved separately and their
servers exited cleanly. The initial fresh-attempt recording was black and
silent. Later recordings were verified, and the watch list remains in the
[expedition plan](ANCIENT-GUARDIAN-EXPEDITION.md).

## Windows Ancient Guardian expedition, November 23, 2026

For a new run, follow the [Ancient Guardian expedition plan](ANCIENT-GUARDIAN-EXPEDITION.md). It includes the operator’s updated raw-meat, pigskin and nighttime blue-cap instructions. The notes below describe earlier runs.

The operator's goal is to find the **living Ancient Guardian**, stop before the
fight, and preserve a paired Master/Caves save. Arrive with a fresh ham bat, a
helmet, light, healing, and enough food for one to two days. Carry two extra
regular meats, four to six pig skins, plenty of grass and twigs, gold tools
and living logs for ruins crafting.

On the eighth Windows expedition Wilson could see resources across a surface
inlet. The planner discarded 23 of those sightings when a straight line
crossed water. It also cancelled 12 attempts at the same berry bush because
walking toward it briefly brought a distant idle frog into view.

Click a revealed, passable destination within the native 64-unit range. Let
DST choose the turns, even if Wilson initially moves away from the target.
This applies to ordinary forage, work, stations, surface exploration and cave
chasms. Monitor his actual position and nearby threats during the walk.
After arrival, acquire the target again and check the inventory gain. If
Wilson stalls, try a different landing. For a labyrinth bridge, keep using
the web-free edge steps.

With lag compensation off, Wilson walked from `(-116.13, -328.68)` to a
sapling at `(-134.05, -313.52)` after one ground click. The direct line
crossed water. Observations recorded 26.4 units of walking for a 23.5-unit
separation and a final distance of 0.03 units. Harvest raised twigs from six
to seven. A managed travel task returned him to the original bank at 150
health. On rejoin a managed task repeated the crossing in one walk, then
Wilson returned to the lookout for the original berry bush. One harvest
raised berries from two to three. Both shards saved snapshot 9 on day two
with Wilson at 150 health.

During managed detours Wilson can pick needed supplies within 2.5 units of
his current position. He checks the direct approach, the ground, nearby
creatures, inventory space and stock levels again after stopping. A requested
gather comes first, then edible forage if carried food is below the 75-hunger
reserve or the active provision target. After a pickup he resumes the
original click. Wilson keeps walking past slow bees and merms. When a merm
or spider commits to a lunge, he judges it against his observed direction
around the bend.

In the PC follow-up Wilson set his single flint down on the same shoreline.
The managed walk recovered it, raising flint from zero to one, then resumed
the original sapling waypoint and finished within 0.15 units at 150 health.
On the approach the viewer map stayed visible for four seconds while he
walked 24.4 units. Both shards saved snapshot 11 on day two. The lunge
cases were verified in the planner tests.

Wilson aims for at least 135 of his 150 hunger when a whole serving fits.
Use the current hunger value of one item, including any spoilage penalty.
At a safe stop he eats the food closest to spoiling first, saving fresh
healing food when ordinary rations are available. Within roughly one day
of spoilage he can eat above the usual target. He leaves room for a larger
perishing meal and keeps raw big meat for the ham bat. The time estimate
uses the visible freshness bar and the food's shelf life at the normal rate.
During a walk he can stop for a perishing serving or critical hunger. After
rejoining, wait for arrival protection to clear before eating.

In the first feeding trial a berry left Wilson's inventory during arrival
protection and gave him no hunger. With the guard installed, two carrots
raised hunger from 127 to 139 and from 135 to 148. Later he ate two berries
with about 5.5 days left, then a carrot with about 9.5 days left, and kept
the long-lived seeds. On the walk to the shoreline sapling the map stayed
open for 2.9 seconds. All 11 observations had controls enabled and reported
up to 19 nearby targets. The map closed 5.54 units from the sapling, and the
same walk finished 0.86 seconds later. Wilson returned to the bank at 150
health. Both shards saved snapshot 15 on day three and stopped.

On November 24 the PC agent enabled the travel camera during the shoreline
walk. The camera turned from 45° through 0° to 315° on the same ground click.
Wilson arrived within 0.14 units of the sapling. In daylight the agent switched
the camera off while the viewer map was visible, then switched the map off
with 13.4 units left to walk. Wilson continued to the original destination.
A separate harvest click sent him 27.5 units to loose flint. Two camera
turns framed the approach and his stack increased from two to three. Both
shards saved snapshot 20 on day four with Wilson at 150 health and 129 hunger.

Wilson can prototype a spear on the surface. Once he has a ham bat, leave the
spear on the ground to free the inventory slot. After chopping a Totally Normal
Tree, use the shovel on the stump and pick up its living log. On the seventh
Windows expedition, the native dig and pickup took his stack from two to three.
Beside the wormhole, two short walks along the clear side of the web brought
him within reach of the mouth. The return jump landed at the original entrance.
On rejoin, adapter 0.13.4 confirmed the same spear as a ground pickup at
`(-292.7, 422.0)`. Wilson's inventory retained the ham bat and lost the spear.

Collect twigs in the starting grassland before leaving. Make a torch and
carry at least four spare twigs for tools. In a twiggy-tree world, one
loose twig and one flint can fund an axe beside a reachable tree during
daylight. Chop it and pick up the actual drops. The fourth expedition
crossed 20 map regions with grass but no twigs or light and was retired.

On the fifth Windows expedition Wilson made the torch, stocked spare
twigs, and took a wormhole on day one. The client verified entry at
`(300, -152)` and exit at `(-848, -264)`. Wilson continued exploring
the desert on the far side. Keep both ends as a travel link and use the
exit as the starting point for fresh exploration.

The live Windows builder returned 727 recipes available to inspect and
eight eligible Wilson transmutations. A recipe may still require a station
or ingredients. Query `dst_recipes` by ID or product and craft through
`dst_craft` with the HUD open. On day two of the fifth expedition, the
native receipts and inventory showed four flint becoming two flint and one
rock, then seven logs becoming six logs with twigs increasing from two to
four. The latter used `transmute_twigs`, outside the previous recipe list.

By day four Wilson had built an Alchemy Engine and a log suit on the far
side of the wormhole. Two marsh pig heads yielded four pig skins and four
twigs. On the same survivor, `dst_beard_transfer` moved six seeds into his
one-slot beard and brought all six back. Each receipt confirmed both the
carried count and the beard count. Use the same action for a meat stack
before approaching Bunnymen. The cave planner also removes an attached
Slurper and re-equips a carried football helmet once Wilson has light.
The Slurper sequence has been exercised in the gameplay harness.

The fifth expedition ended on day four at dusk on the return to the Alchemy
Engine. The client saw 28 spiders and six dens, and Wilson took the first
hit wearing his backpack. At 30 health four spiders were within four units.
The game's death announcement credited a spider. Both shards saved snapshot
9. Reroute ordinary surface trips around remembered dens at dusk and night.
If a spider starts pursuit among four nearby spiders, equip available armor
and keep running until clear.

The sixth Wilson took the wormhole with a torch and gathered 18 twigs and
over two days of food. He reached the nearby cave stairs on day three and
returned with four bulbs. He had no armor or ham bat. On a second outing
beside the stairs he switched from his torch to a 10% axe and died to an
ordinary spider. Both shards saved snapshot 6. Finish surface preparation
before descending. Wilson walks faster than an ordinary spider. Keep the
original waypoint and the held light while it follows. When it blocks the
route, draw the lunge, pass its flank during recovery, and resume the route.

The first Windows expedition ended by operator choice on day four. Wilson
hammered four touchstone pig heads and picked up **eight pig skins and eight
twigs**. Later, while travelling for gold, native defense attacked a surface
bishop with a spear. A knight joined. Wilson wore his backpack throughout,
with a full log suit in main inventory. Two 60-damage hits took him from 150
to 30 health. The client witnessed the bishop die. The last sighting before
shutdown placed the knight two units away. Both shards saved snapshot 9.
The operator retired that world and requested a fresh one.

During progression, give surface bishops, knights and rooks room. Detour
around visible clockworks, even while idle. When one pursues, break contact
and replan the interrupted work. A close pursuit warrants native armor
equipping while escaping. The operator also backs off when a rook joins
another engagement. The armored, deliberate clockwork trials below measured
combat timing under different starting conditions.

Hammer accessible pig heads for both drops. Use the most worn compatible
axe, pickaxe, shovel or hammer until it breaks. A partially mined rock or
chopped tree remains a valid target for the next tool. Wilson's first PC run
verified that a 9% pickaxe could finish its remaining swings and DST could
equip his existing second pickaxe.

On the third expedition Wilson used his unlocked transmutation in the native
crafting menu. Two flint raised his rock stack from eleven to twelve and
funded the last cut stone for the Alchemy Engine.

When grass is scarce, walk near a Grass Gekko and collect the cut grass it
sheds. Give an animal that has already been approached time to regrow its
tail. A rolling tumbleweed can yield grass and twigs. Open it with the
native pick action, inspect the loose drops, and count each inventory gain.
For a pig house across water, click the revealed ground beside the house and
let DST find the land route. Five pig skins in the pack cover the ham bat and four spares once
the helmet is already equipped.
Killer bees attack slowly. Keep walking toward the destination and finish
the crossing before stopping to harvest, craft, or change equipment. When
a merm blocks the route, approach to draw its swing. Once it commits, pass
its flank and resume the original waypoint during its recovery.

The second expedition reached rooted lichen in sight across a cave chasm on
day 12. Wilson finished his travel food in the red mushtree biome. Both shards
saved snapshot 15 and the operator retired the run. Mud underfoot, the monkey
village, the labyrinth and the Guardian still required live verification.
Click revealed, passable land on the other bank and give the native pathfinder
time to route around the gap. Confirm arrival from Wilson's position. If the
click stalls, try another bridge or a different entrance. Avoid visible ground
webbing on both shards during routine travel. Stock the outward journey
separately from the one-to-two-day fight reserve and turn toward known food or
the marked stairs while Wilson still has a return ration. The shopping goal
`{"type":"provision","hunger":300}` counts carried servings across food types.
Once Wilson carries one day of rations, collect from nearby food patches
and continue into fresh ground. On the third run, sending him back across
the surface for individual remembered pickups repeatedly reversed his course.

On the second PC run, a single tossed torch lit a tree, then the travel
planner repeatedly recovered the torch before Wilson used his axe. The
recorded night frames now produce an axe equip under the same ground light.
A separate incident at dawn involved a tallbird lost from view. Wilson
crossed the 35-unit clearance boundary repeatedly and kept the torch
equipped until the encounter ended. When a pursuer is lost, escape away
from its last known position and hold still once clear.

**Cave route from the operator.** Use the cluster of entrances and the blue
mushtree biome as bearings. Look across the cave map for the ruins. Stone
land bridges lead from mushtree biomes into mud. On the Nightmare Werepig
landmass, follow the boundary between the light-flower field and the
stalagmites toward lichen, then look for the Splumonkey village. Beyond the
village, look for mud with a cobblestone road leading to the labyrinth. The
full Ancient Pseudoscience Station can be on the other branch. Walk the
unwebbed edges of spider bridges. Confirm each landmark in the current world.

Mine ancient statues for thulecite and gems. If Wilson reaches a station with
two thulecite and two nightmare fuel, check the native Thulecite Medallion
recipe there. Carrying the medallion enables the Guardian's map icon. A
broken station can provide the required tech.

Hide meat in Wilson's unlocked beard storage around Bunnymen or give them
room. If a Slurper takes the head slot, remove it and re-equip the helmet.
The operator identifies a wet Mysterious Plant as a depth-worm lure. Wilson
has Torch Toss on this account. Gather light bulbs for lantern fuel when
using a lantern. The operator uses glow berries for hands-free light on
other survivors, with night vision available to a suitably equipped WX-78.
Fresh butterfly wings and raw blue caps provide early healing. Prepare
cooked healing food when the kitchen is available. At full health, eat
ordinary rations first and hold fresh healing food for injuries.

## Windows clockwork trials, November 23, 2026

Adapter **0.11.10** cleared the bishop and knight on three consecutive layouts.
Each fight started from snapshot 3 with Wilson at 150 health, an ordinary axe,
a log suit and Lag Compensation OFF. The server credited Wilson with both kills
in every fight. The client confirmed all six deaths. Wilson never healed.

| Distance and bearing | Bishop killed | Knight killed | Hit on Wilson | Final health |
| --- | ---: | ---: | --- | ---: |
| 12 units, 0° | 59.67 s | 102.13 s | 1 bishop blast | 138 |
| 16 units, 90° | 56.50 s | 111.23 s | 1 knight strike | 142 |
| 20 units, 180° | 80.37 s | 124.87 s | 1 bishop blast | 138 |

In the original 12-unit pair, a knight windup redirected Wilson into the
bishop's ground marker. The client now evaluates one walk against both the
visible marker at release and the knight at impact. It keeps an ongoing walk
that clears both. A fixed blast constrains the whole part of the path where it
can still deal damage. On the comparable 12-unit layout, this cut incoming
hits from three to one and increased time to the final kill from 82.73 to
102.13 seconds.

The first 0.11.10 trio used a fresh client on the original 12-unit layout.
Wilson killed the bishop with 34 axe hits at 132.83 s and died at 161.90 s.
The rook hit him six times, the bishop three times and the knight twice.
Neither remaining clockwork took axe damage. The rook dealt zero collateral.
The first rook windup was visible 1.40 s before the hit. Wilson continued to
swing, then requested his first sidestep only 0.40 s before impact.
On the 16-unit, 90° layout, 0.11.10 killed the bishop at 92.53 s and Wilson
died at 99.93 s. The rook landed five hits on him, the bishop three and the
knight two. The knight and rook survived both layouts with zero axe hits
and zero rook collateral. The [clockwork trial results](../validation.clockwork.windows.json)
record all 12 attempts from this session, including the failed candidates.

Four subsequent candidates missed the pair requirement. In layout order the
incoming hits were **1, 3** on 0.11.11, **4** on 0.11.12, **0, 2, 4** on
0.11.13, and **7** on 0.11.14. The last fight timed out after Wilson landed
26 axe hits on the bishop. The 16-unit failure exposed a visible twiggy tree
blocking a requested dodge. The 20-unit failure on 0.11.13 included two
reversals in which both the knight and bishop hit Wilson. The implementation
and regression fixtures from these experiments are on the local branch
`codex/clockwork-dodge-experiments` at `36e4cd8`. Main and the installed
Steam client use the qualifying 0.11.10 code from `52ec14f`.

In the installed game build, the surface rook and the damaged Ruins rook
share the same charge attack. It filters out allied wild clockworks unless
one is targeting the other. Both live rematches used surface rooks.

After the second trio the dedicated server exited cleanly, all 13 restored
save files matched snapshot 3, and the client and MCP bridge were closed.
On the selected build, `npm ci` succeeded and `npm test` passed 467 tests
with zero failures. Two installer symlink cases were skipped on Windows.
All four installed-game Lua harnesses ran.

## Windows ruins combat trials, November 22, 2026

The PC resumed the interrupted Mac series on adapter **0.11.9**, from main
`1f7d6a8`. Each encounter used a newly launched Windows Steam client, Lag
Compensation OFF and the same published spawn distances, bearings and loadouts.
The separate PC arena in `.local/combat-trials/windows-ruins-01` starts from
snapshot 3 with a living day-one Wilson at 150 health, a full axe and a full log
suit. The three-clockwork fixture also supplies its usual spare axe.

| Encounter | Server-observed outcome | Hits on Wilson | Final health |
| --- | --- | ---: | ---: |
| Solo knight, 12 units at 0° | Kill at 47.80 s | 0 | 150 |
| Crawler and terrorbeak, 12 units at 0° | Both killed by 56.27 s | 2 | 142 |
| Crawler and terrorbeak, 16 units at 90° | Both killed by 54.33 s | 0 | 150 |
| Two crawlers and a terrorbeak | All three killed by 87.13 s | 4 | 122 |
| Solo bishop | Kill at 46.60 s | 0 | 150 |
| Bishop and knight | Bishop killed at 38.00 s, knight at 82.73 s | 3 | 114 |
| Bishop, knight and rook | Wilson died at 100.00 s with all three alive | 10 | 0 |
| Solo knight repeat, 12 units at 0° | Kill at 45.30 s | 0 | 150 |

Both knight kills required 34 server-confirmed axe hits. On the repeat,
FrameView captured 44.00 seconds of display intervals during the fight.
The median was 16.67 ms, the 99th percentile was 16.74 ms and the longest
interval was 33.40 ms. Across six encounters, all 18,422 measured intervals
were under 50 ms. These measurements describe display cadence. The earlier
45.73 s Mac knight clear used 0.11.6. All three 0.11.9 Mac knight attempts
were interrupted, and the cause of the visible Mac stutter remains open.

Wilson exceeded the two-hit limit in the shadow trio and clockwork pair. All
three hits in the clockwork pair came from the bishop, at 15.97, 24.10 and
32.50 s. The nearest client observations to the server receipts were within
102 ms and showed `evade`, `evade` and `punish`, respectively. In the clockwork trio
he landed 31 of the 34 axe hits needed to kill the bishop. The rook hit Wilson
six times and dealt zero recorded damage to its allies. The next clockwork
comparison should track where Wilson moves during bishop casts when a knight
or charging rook shares his escape route.

On the second shadow-pair layout, the last completed Mac run on this adapter
took 43.73 s and cost 52 health. The Windows clear took 54.33 s and cost zero
health. Each is a single result in a different world. The original Mac
progression survivor was last saved on day eight at 112 health, snapshot 15.
The rooted-lichen expedition on that survivor remains open.

The Windows server archived each run and exited cleanly. After the last
shutdown all 13 save files matched the prepared snapshot 3. The client, server
and bridge are stopped. The eight scored attempts, including the fatal trio,
are in the [Windows trial results](../validation.ruins-combat.windows.json).

`npm ci` succeeded. The native Windows suite passed 467 checks, with zero
failures and two platform-specific installer skips. All four installed-game
Lua harnesses ran. The test fixtures now exercise linked save directories
using Windows junctions and check POSIX file-mode bits on platforms that
report them.

## Ruins preparation and Mac combat trials, November 20–21, 2026

Adapter 0.11.9 is committed at `54f88ae`. On November 21 the operator
stopped the fresh solo-knight baseline after seeing stutter with Lag
Compensation OFF. The harness recorded a client disconnect before the
knight died. Exclude this round from timing and repeatability comparisons.
The cause of the stutter is unknown. The arena server exited cleanly,
archived the interrupted round, and hash-verified the restored snapshot 4.
The bridge is stopped. Resume when the operator returns. The two shadow-pair
layouts, trio, and revised clockwork encounters still await testing.

The fresh-client solo-knight retry with lag compensation off also stuttered.
The operator stopped for a Mac reboot. The round ended after four confirmed
axe hits, with Wilson at 150 health and the knight alive. Exclude this
interrupted round from combat comparisons. The server archived the attempt,
restored and hash-verified snapshot 4, and exited cleanly. The bridge stopped.
The shadow trials are pending a smooth post-reboot knight run.

The post-reboot retry also visibly stuttered on a fresh 0.11.9 Mac client
with Lag Compensation OFF. The operator aborted. The server recorded two
axe hits, zero incoming damage and no kill before the disconnect at 18.30 s.
Treat it as an interrupted performance observation. The server archived the
attempt and verified the restored snapshot 4. The bridge was stopped.
The proposed group-shadow change passed its isolated Lua fixture and is
available at `.local/group-shadow-0120.patch`. It has not been applied or
run live. Both shadow-pair layouts and the trio remain pending.

The current adapter is **0.11.9**. The approach swing more than halved both solo
shadow kill times with zero incoming damage. The next combat targets are
overlapping shadow windups and bishop blasts during a mixed engagement.
The arena is back at snapshot 4. The day-eight progression survivor is
still on snapshot 15.

All 469 checks passed on 0.11.9, including the installed-game Lua harness.
The final arena server exited cleanly and verified the restored checkpoint.
The Steam client and bridge are closed.

The prior expedition and combat layer is committed at `8e04152`. During the
first 0.11.1 group batch the operator saw severe stutter. The mixed clockwork
pair lost its bishop at 51.9 seconds before the knight killed Wilson, the
shadow pair killed Wilson, and the clockwork trio was interrupted. After
restarting the game, the operator watched a smooth solo crawling-horror
control. Use a fresh, focused client per encounter with Lag Compensation OFF.
Report visible motion independently of the Lua scheduler. The host trial
recorder now saves a full observation once per native update.

On 0.11.2 the opening swing hit a crawling horror before its first windup.
After the blink, Wilson landed another axe hit during the windup, dodged
in the same local update, and countered after the miss. The server recorded
12 axe hits, zero incoming hits and a kill at 17.87 seconds after spawn.
For the same start, the smooth 0.11.1 control took 55.80 seconds to kill it
and also cost zero health. Both numbers use the server's death timestamp.

The 0.11.2 mixed shadow pair died in 53.4 seconds. Wilson landed 12 axe hits
on the crawling horror and 15 on the terrorbeak. He took six hits for 54
damage. Each incoming hit followed a target switch during a dodge. Against
the bishop and knight he landed 34 axe hits on each and killed both. The
bishop died at 35.0 seconds, the knight at 137.7 seconds. All four incoming
hits were electrical shots. Three arrived while Wilson redirected a dodge
for the knight. Timing comparisons use the same arena start and distinguish
these mixed fights from the earlier solo control.

Adapter 0.11.3 inadvertently omitted the shadow handoff correction during
integration. Its mixed shadow pair took 32.6 seconds and cost Wilson 74
health. Adapter 0.11.4 contains both the clockwork dodge changes and the
shadow fix. On the same mixed pair it killed both shadows in 38.53 seconds,
landed 27 axe hits for 19.06 resolved damage per second, and finished with
150 health and full armor. Wilson delays reselecting a shadow while he is
dodging an active strike. He can resume opening attacks after a late axe
durability change when the game makes the hit attribution unambiguous.
Against two crawlers and a terrorbeak on the same build, Wilson landed
39 axe hits, killed all three in 84.8 seconds, and took one 4-damage hit.

The 0.11.4 clockwork trio killed Wilson at 60.8 seconds. He landed 15 hits
on the bishop for 408 damage. The server measured the rook passing within
2.0 units of both the bishop and the knight, inside its forward damage cone.
It registered zero collateral hits. Wilson requested 55 steps to put another
clockwork between himself and the rook. In 29 of those steps the client
predicted no crossing charge. Keep a route that happens to offer cover,
but spend a clear attack opening on the bishop.

On 0.11.5, a solo terrorbeak died at 20.30 seconds after 15 axe hits.
Wilson took zero damage. The earlier solo trial on 0.11.0 took 43.27
seconds and cost 10 health. The 0.11.5 clockwork trio still killed Wilson.
He landed 22 hits on the bishop and took no hits from the rook. The final
bishop blast took 60 health and the knight finished the fight. The trace
shows Wilson crossing the eventual blast center during the targeting animation.

On 0.11.6 the lone knight died in 45.73 seconds. Wilson landed 34 axe hits
and finished with 150 health and full armor. He follows the knight after its
strike registers and can chain two close-range hits when there is time to
dodge again. This timing was tested against a lone knight.

On 0.11.7, replaying one recorded bishop cast produced a path that would
have cleared the blast. The live mixed encounters exposed a timing error.
In the pair, the first visible windup frame appeared about 0.5–0.6 seconds
before the server's damaging blast. The actor budgeted a full second.
Wilson repeatedly changed his dodge destination, landed 28 hits on the
bishop and died with both clockworks alive. The trio killed him after six
axe hits on the bishop. All failures and checkpoint restores are recorded.

On the second shadow-pair layout (16 units, 90°), 0.11.7 hit the terrorbeak
at 2.53 seconds and switched to the crawler when the beak blinked. Both died
in 43.80 seconds. Wilson took seven hits for 46 damage. In five of them
the axe had landed 0.23–0.30 seconds before the shadow hit back, but the
durability update arrived too late for Wilson to finish dodging.

Adapter 0.11.8 budgets for that delay when multiple shadows are visible.
An urgent dodge can begin with the debit pending, and the actor confirms it
while moving. For bishops it restores the earlier sustained orbit and knight
dodge priority, with a check for fixed blasts along the knight dodge path.

Replaying the second shadow layout on 0.11.8, both opening hits again
registered before Wilson took damage. The first hit on the crawler was at
2.83 seconds, and the first on the terrorbeak at 3.63. Wilson killed both
in 61.03 seconds, took two hits for 14 damage and finished at 136 health.
The replay had zero return hits within 0.36 seconds of Wilson hitting the
same shadow, down from five. Both remaining hits came during overlapping
windups. This safer run also took 17.23 seconds longer.

The 0.11.8 bishop-and-knight rematch lasted 64.33 seconds. Wilson landed
28 axe hits on the bishop. Seven bishop blasts and three knight attacks
killed him before either clockwork fell. The trio also killed him, at
36.0 seconds. He landed seven bishop hits. The 0.11.2 pair win has yet to
repeat. For the next clockwork iteration, isolate the delayed bishop windup
against a solo caster before adding the knight and rook back.

On 0.11.9 an ambiguous prior swing no longer suppresses future opening
attempts. Wilson can swing normally and dodge the visible windup without
crediting the uncertain axe use. On the second shadow-pair layout the first
two axe hits landed at 2.70 and 3.37 seconds. Wilson requested eleven
openings, seven after attribution became uncertain, and killed both in
43.73 seconds. He took seven hits for 52 damage, finishing at 98 health.
Four return hits followed damage to that same shadow by 0.27–0.37 seconds.
The quick solo fights and the low-damage first-layout group wins have live
evidence. Consistently low damage on the second layout remains open.
For the next comparison, preserve the initial swing and nearest-target
handoff. Check the second shadow's approach before committing to another
opener, and compare both time to kill and damage on the same two layouts.

Cooking is committed at `a53f5e1`. The surface progression survivor is saved
in `.local/mac-lantern-kitchen-01` on day eight, snapshot 15, with 112 health.
All arena trials use a separate owned world, an axe, a log suit, normal damage
and Lag Compensation OFF. Three full-health clockworks require 102 ordinary
axe hits if Wilson deals all damage. For that fixture only he also carries
a second ordinary axe when the first one's 100 uses run out. The arena
restores snapshot 4 between fights.

On adapter 0.11.0, solo fights cost zero hits against the crawling horror, one
against the terrorbeak, zero against the knight and one against the bishop.
Wilson killed a lone rook while tanking eight hits. The mixed shadow pair
died to Wilson but cost him 88 health. The mixed shadow trio and both mixed
clockwork groups killed Wilson. Another clockwork crossed a charging rook's
path, but the server recorded zero collateral damage in the trio. Record a
charge crossing and positive damage separately. The surface and damaged rook
both filter wild clockwork allies unless they are targeting each other.
[Mac arena results](../validation.ruins-combat.mac.json)

The cave objective is `dst_task_start {"goal":{"type":"scout","prefab":"lichen"}}`.
Bring food and a lantern. The scout picks bulbs, refuels and looks for mud,
chained pillars and the boundary between flowers and stalagmites. A current
sighting of rooted lichen completes the task. The short forage-and-return
outing remains available for collecting bulbs near stairs. Expedition
acceptance on the original survivor is outstanding.

## Lantern, night spiders and crock pot, November 20, 2026

The saved progression world is `.local/mac-lantern-kitchen-01`. Master and
Caves both saved snapshot 15 and exited cleanly. The surface save contains a
living day-eight Wilson with 112 health and 86.05 hunger. Lag Compensation was OFF.

Wilson resurfaced on day two with two light bulbs from near the marked cave
stairs. By day three he had an alchemy engine, a lantern and an unlit torch
parked at base. On day four a frog killed him after a movement command finished
and local control released. The ghost save was archived. Both shards rolled
back to snapshot 7, restoring day-four Wilson at 131 health.

On the retry Wilson set down his lantern, killed a spider with four observed
axe swings at night, and picked the lantern back up. His health held at 132.
He retrieved the base torch to ignite four isolated trees and collected six
charcoal by day six. He built a crock pot and filled it with one raw monster
meat and three juicy berries through the game HUD. Eating the meatballs on day
eight raised hunger from 25 to 88 and health from 109 to 112. The installer had
returned macOS `EPERM` during that run.

The named `dst_cook_meatballs` action subsequently cooked and harvested a
meal on two independent copies of the day-eight dawn save. Both copies used
the original ingredients from snapshot 13. In the first trial an immediate
`dst_eat` request arrived while the client still held control. Retrying the
eat request consumed the harvested meal. In the second trial the driver waited
364 ms for control to return to idle, then ate the meal on its first request.
For a live cooking check, confirm one meal entered inventory, wait for idle
control, then verify `dst_eat` reduced the count and increased hunger.
[Mac progression and cooking trial receipts](../validation.lantern-kitchen.mac.json)

## First cave round trip, November 19, 2026

Wilson mined a natural sinkhole with a pickaxe on day-one dusk. He collected
two rocks and three flint. All five pickups increased inventory, and the site
was clear before he went down. The cave stairs at (470.31, 309.50) appeared on
his revealed map. The surface mouth was at (39.68, 147.50). The Mac client
had Lag Compensation OFF. [Live run and pickup receipts](../validation.cave-round-trip.mac.json)

Two issues surfaced during the run. Four loose drops landed behind the mouth's
collision radius. After a save and resume Wilson rejoined about 132 units from
the mouth. He retraced observed ground, then took short steps around the rim
to reach the drops. The first descent landed successfully, but the bridge lost
track of it when the connecting popup and destination simulation each started
a fresh Lua instance. The bridge now follows that sequence once it sees the
destination's loopback port. It verifies Wilson and the revealed endpoint
before reporting arrival.

On the corrected bridge, Wilson climbed back, then completed another descent
and ascent through the same opening. He finished 1.5 units from the original
mouth on day two at 150 health, carrying both rocks, all three flint and a
stowed torch. Both shard maps retain the same paired endpoints after shutdown.
The owned world is `.local/mac-caves-roundtrip-01`. Both shards saved snapshot
7 and exited cleanly. The client and bridge are stopped. All 441 tests passed,
including the installed-game Lua tests, with zero skips.

## Generalized crafting trips, November 19, 2026

Wilson prototyped the opulent pickaxe and luxury axe on the **same alchemy
visit at dawn on day five**. In the last observation outside the engine's
four-unit radius, he had seven gold, 23 twigs, 18 grass and one torch.
Twelve consecutive client observations covered entry through both inventory
gains. He saved at 131 health with three gold, 15 twigs, 18 grass and one
torch. All 420 checks passed, including
the native Lua suite, with zero skips. [Mac trial evidence](../validation.crafting-trips.mac.json)

The day-eight trial uses the default autumn shopping list on a new random Mac
world, with Lag Compensation OFF. Wilson made the science machine and backpack
on day one. On day two he buffered an alchemy engine at the field station.
While searching for an eligible placement he mined enough gold for both tools.
Near the end of day two, local moves away from scorched ground repeatedly
reversed a longer exploration route. The server saved and exited cleanly with
Wilson at 109 health, carrying four gold and one twig. Both tools were still
unlearned. The owned trial is under `.local/mac-crafting-trips-01`.

After the routing fix the verified survivor resumed as dawn broke. The
planner kept a reachable frontier as its destination across short steps.
Wilson left the overlapping exclusions and placed the buffered engine near
(46.5, −79.5) on day three, 58 seconds after the first restored observation.

By day-three dusk Wilson had the materials and pack space for both tools,
but he continued searching for pigskin. The day-four correction allows a
funded multi-recipe visit along a known station route when gathering or
hunting would otherwise send Wilson into unexplored ground. Visible
sources, remembered productive targets, combat, food and light still take
priority. The bridge regression verifies a return to the same pigskin task
after both crafts. The real return crossed dusk, night and dawn.

The same world was saved and resumed for both code changes. One later
connection attempt started from an offline client. On another, the
supervisor saw the world clock had advanced while the server was empty.
The subsequent resume matched the final native inventory, health, position
and equipment. The run used ordinary collection, zero grants and zero
rollbacks. The client, bridge and owned server are stopped. Pigskin, the
helmet, ham bat and living logs were still outstanding at the gold-tool stop.

## Viewer map and early base sites, November 19, 2026

Adapter 0.8.0 and the bridge changes were committed in `d1054d7`. All 403 tests
passed, including both Lua integration tests, with zero skips.

**Mac viewer trial.** A fresh, isolated day-one world under
`.local/viewer-map-01` ran with Lag Compensation OFF. Wilson covered
23.96 world units during a four-second map view, then reached his waypoint.
On a second walk, disabling the feature closed the map at 3.4 seconds and
the same native move succeeded. A third walk after cooldown showed the
rendered full-screen map with Wilson centered, the spawn portal, terrain
and tree icons. He covered 24.03 units during that four-second view. On
day one the revealed patch occupies a small part of the screen at native
zoom. Private trial receipts are in `acceptance.json` and `toggle.json`
under the trial directory. The first setup attempt encountered a brief
handover between crafting and travel. The retry waited for native ownership
to clear. The trial server saved and exited 0. The bridge and client are
stopped. The day-nine progression save was not opened.

The audience view uses DST's built-in map widget on Wilson's gameplay HUD.
It is enabled by default. Use `dst_viewer_map` with `{"enabled":false}` to
turn it off. It opens on a sufficiently long, progressing, peaceful walk
in day or dusk, or with safe cave lighting. It closes when Wilson comes
within six units of his destination, or after four seconds. He needs at
least twelve units remaining to open it. A full view has a 90-second
cooldown. A view interrupted within two seconds can
retry after 12 seconds. Threats, darkness, stalls and manual input take
priority. The planner keeps reading fresh observations while the map is up.

The operator wants both the travel camera and the viewer map on during
playthroughs. Each starts enabled on a fresh bridge. Use `dst_viewer_camera`
and `dst_viewer_map` independently with `{"enabled":true}` or `{"enabled":false}`.
Wilson frames the direction he actually walks, including detours around water.
After about 0.7 seconds of travel he can take a native 45-degree camera turn.
The view stays steady while fighting or reading either map. A manual Q/E
turn takes priority for the rest of the current walk and for at least five
seconds. The settings survive shard transitions within the same bridge.

**Base selection.** Field science can unlock early equipment. If the
first alchemy site is unsuitable, Wilson can buffer the engine at science
and carry it to surveyed ground. The planner uses observed spawn portals,
moon boulders, scorched dirt around multiple boulders, Mosaic-like turf and
cave entrances. Roads, wormholes and access to several resource areas
help rank alternative sites. These are estimates from visible evidence.
The exact meteor fields are hidden. Unit and Lua tests cover this policy.
The subsequent ordinary crafting run above verified buffering at an
unsuitable science site, relocating, and placing the engine. Automatic teardown covers
only a temporary science machine that Wilson owns.

The next crafting layer extends the alchemy engine's ingredient accounting
to pending prototypes that share a station. Both golden tools together need
four gold and eight spendable twigs. The trip also protects replacement
torch materials. Light, armor and a missing work tool can justify an earlier
craft. The bridge regression covers finding a second pair of nuggets in
the field, returning to the engine and gaining both tools on that visit.

## Mac two-beefalo arena, November 18, 2026

The autumn shopping and batch-crafting layer is committed at `3c6f26c`.
The herd trials use the separate prepared combat world, Wilson with an axe
and log suit, and Lag Compensation OFF. The ordinary day-nine survivor
remains saved. [Arena procedure](COMBAT_TRIALS.md) · [Mac attempt receipts](../validation.herd.mac.json)

The first daylight pair died with Wilson at full health. The first night pull
exposed a mistaken retreat while a tossed torch was landing. After fixing
that, Wilson killed both but took four hits backing into the edge of the
torchlight. Choosing a lit path before the windup produced a zero-hit dusk
win. At a different approach bearing the second animal broke pursuit about
a second before the first. Wilson kept retreating and both went home.
The native chase timer makes that first opportunity to turn important.

On `0.7.4` Wilson turned back at a 7.03-unit gap and baited a swing, but
the animals rejoined before he landed a safe counterhit. The `0.7.5` client
paces the front animal as its attack comes ready while the two are still
chasing. If the rear animal disappears, Wilson checks its last visible
position. A stationary former pursuer requires sustained movement evidence
and extra separation before Wilson can strike. The independent evaluation
still requires both kills and zero hits against a pursuing pair.

All 397 checks passed on `0.7.5`, including the native Lua integration.
On November 19 the 16-unit, 90-degree dusk retry passed on a fresh Mac client
with Lag Compensation OFF. At night Wilson turned toward the lone pursuer
when it was 5.67 units away and the two animals were still about one unit
apart. The server measured 34.72 units between them when Wilson landed his
first isolated hit. He killed both in 109 seconds and finished at 137 health.
Both hits he took came while drawing the first animal away.

From a 20-unit, 180-degree start the same client killed both animals but
took nine hits. Version `0.7.6` moved the planned torch site farther from the
herd. In its retry Wilson backed onto a narrow coastal overhang with water
ahead and the pursuer blocking the inland route. He died before either kill.
Version `0.7.7` checks for room to dodge around a destination and can take a
short inland route around the pursuer’s shoulder. Torch equipment retries
also allow an immediate dodge inside verified light. On the same coastal
approach Wilson killed both, took one hit, and landed his first isolated
hit at night with 45.19 units between the animals.

The following 90-degree round ended after the first kill at full health.
Wilson had picked up his tossed torch, but the inventory was still busy
when the client tried to equip it. In `0.7.8` the same pickup command waits
for that transfer and verifies the fueled torch in Wilson’s hand before
allowing him to travel. Wilson subsequently killed both with one hit
received, but the round failed the one-bait requirement. The pursuer’s
first swing ended during the torch toss. Wilson had his axe back in reach
with about 2.7 seconds left to attack and waited for a second windup.

**Verified on `0.7.9`.** Once Wilson has stationary light and his axe,
he uses the remaining time after a strike he saw during the toss. Both
the 90-degree and 180-degree dusk trials passed consecutively. Both animals
were pursuing at dusk. Wilson turned toward the lone pursuer at night
when it was 6.01 and 3.65 units away, respectively. He landed the first
isolated hit with 40.73 and 42.95 units between the animals. Each round
ended with two kills credited to Wilson, one hit received, 144 health and
zero healing. The same build then passed two daylight trials, at 0 and
90 degrees. In both he used an already open recovery window and finished
at 150 health. The server credited all eight kills across the four rounds
and recorded zero hits against a pursuing pair. The baseline was restored
and hash-verified after both batches. The Mac client, trial server and
bridge are stopped. [All 16 attempts, including the shoreline death](../validation.herd.mac.json)

## Mac autumn shopping-list run, November 18, 2026

The previous passing survival layer is committed at `d9bf36c`. [Day-eight plan and MCP orders](DAY8-SURVIVAL-PLAN.md) · [Fresh-world evidence](../validation.cave-prep.mac.json)

The fresh random world uses its own storage at `.local/mac-cave-prep-01`. Wilson built science, a backpack, shovel and log suit on day one. He made the hammer before alchemy, gathered the raw engine kit, and completed all 11 crafts at the original science machine in 14.46 seconds on day-two dusk. He then obtained two pigskins from an authorized house and returned for the football helmet before night. During the meat hunt on day-three dusk he chopped `livingtree_halloween`, dug the stump and picked up all three living logs. The first regular meat came from beside a dead otter.

On day five the planner was returning several hundred units for small preventive food pickups while already carrying food. The server saved cleanly. The same Wilson resumed with matched inventory, equipment and position on a bridge that limits preventive returns to 32 units and remembers mushroom picking phases. An isolated beefalo kill supplied four more meat. During the first approach another beefalo joined, and the native controller disengaged. On re-engagement with the original it recorded 29 swings, six dodges, one hit taken and a confirmed kill. Wilson returned to the original alchemy engine and held the helmet and ham bat together on day-six dusk. The previous world first held both on day-seven night after rollback. This fresh world used ordinary play and native save/rejoins, without rollback or item grants.

The golden pickaxe was prototyped on day-seven dusk. Station routing had retained the engine and its approaches. A replay traced a costly detour to two remembered frogs. Their sightings expired and refreshed as Wilson moved, repeatedly reversing his choice of flank. The two golden-tool goals also triggered separate returns to alchemy. Batching those prototypes would require four nuggets and eight twigs across the pair. A future dedicated combat trial can check lighting during a prolonged herd retreat. [Run evidence](../validation.cave-prep.mac.json)

Early on day eight Wilson had 150 health and 46.9 hunger points of carried food. A failed search for an optional food reserve masked a blocked gold search and ended play. The server saved Wilson again. After replaying the failure, the planner preserved the underlying craft or safe maintenance objective, retained opportunistic eating, and compared remembered gold sources with nitre conversion. The second same-survivor rejoin verified gear, vitals and position. Wilson subsequently explored new ground and collected two more meat, but never obtained the remaining two gold nuggets for the luxury axe by day-nine dawn.

**Current save.** New world `5EB1D927BF4BD595`, surface, day 9 daylight, 150 health, 40 hunger, 97 sanity. Helmet and backpack equipped. Inventory includes a ham bat, golden pickaxe, three living logs, five regular meat and one stowed torch. Golden axe outstanding. All three server legs saved and exited 0. The Mac client and bridge were closed. Native adapter `0.7.0`, final bridge `41a3a261`, 390 tests passed with zero skips. Renewable and destructive mushroom orders were exercised in the Lua/planner tests. This world did not issue a mushroom collection order. Keep `.local/mac-hambat-day8-01` as the separate earlier survivor.

For the next speed attempt, acquire the four nuggets for both gold tools before leaving a productive source for alchemy. Record the current side of a frog detour through temporary loss of sight. The day-eight replay also found that an individual local search could end even while the broader map retained walked routes into rocky terrain. The fresh-world trial measured a faster combat kit and an incomplete five-item inventory objective. [Run timeline and final inventory](../validation.cave-prep.mac.json)

## Mapping and survival handoff (November 17, 2026)

### Saved Mac run

The original mapping world `.local/mac-map-run-01` is saved at **day 9 daylight, 147 health, 37 hunger and 89 sanity**. Wilson ended near `(475.91, -45.38)` with a backpack equipped, a log suit, shovel, axes, pickaxes, five torches, 12 logs and six rocks. A torch was still equipped on the final dawn frame. The server confirmed the save and exited with code 0. These were same-survivor continuations across disclosed save/restarts, without rollback or grants. [Mapping evidence](../validation.mapping.mac.json)

- **0.6.3** verified Wilson's three-nitre conversion to gold, science machine placement near `(387.70, 189.22)`, backpack, shovel and log suit.
- **0.6.4** reached day eight at 150 health, 38 hunger and 112 sanity. All 3,749 in-game observations reported 150 health. Wilson stayed at least 33.6 units from the remembered pig guard site and increased his distance from a passive frog from 6.6 to 34.8 units. The known route back to the science machine crossed the guarded area. Active frog and guard escape remain outstanding. This build passed all 306 offline checks.
- **0.6.5** resumed the same Wilson on a fresh Mac client with Lag Compensation OFF. The station decision was **scout toward the old science machine**. Wilson had the spear ingredients but lacked gold or an available local source for a replacement machine. His first 12-unit scouting leg succeeded. He came within 157.5 units of the old machine before the day-nine cutoff. He never reached prototyping range or built another machine. The spear, alchemy engine, hammer, pigskin, helmet, big meat and hambat remain pending in this save. This build passed all 331 offline checks.

### Missed opportunities in the 0.6.5 probe

The native trace contains 45 movement cancellations for an obstructing creature. The operator saw a werepig. The client reported a hostile `pigman` with no target on Wilson during repeated approaches, without a form field to identify it. Several species were in the area, so those 45 cancellations cannot all be attributed to that pig. Wilson kept gathering and feeding himself, but the pending spear task repeatedly sent him scouting.

During a nighttime `move_to` at `03:31:06.676 UTC` on November 18, the native picker reported reachable loose meat **0.852 units** from Wilson. The full trace showed two loose-meat target IDs, zero harvest requests for them and zero meat carried. The close pass fell between the five-second operator samples. A visible pickup action alone gave Wilson no inventory gain. The station runner stopped at day-nine dawn as designed. Raw observations and receipts for attempt `fb067ea7-f8cf-46ee-90f7-8497d5c25997` are in the ignored run storage.

### Station routing and early science

For a missing prototype, the planner compares access to a suitable station with the cost of preparing a field science machine. A nearby accessible station gets first use. Longer routes use walked segments and corridors the client checked on revealed land. A disconnected route can lead Wilson to scout toward the station. Water, guarded areas, food, light and active encounters constrain travel. Trace events named `station_decision` record the choice and estimated costs.

A field machine can be marked temporary during automatic play or explicitly at placement. Before leaving, Wilson can prototype ready items, hammer that machine, collect the observed drops and pre-craft a replacement when he has enough materials. Only the native client that verified a temporary placement may dismantle it. A buffered station can travel with Wilson until placement. The day-eight offline replay chose scouting on the recorded inventory and a local field machine after adding one hypothetical gold. The fresh-world run below subsequently verified a temporary science machine placement and actual returns for prototyping. Dismantling it, collecting the salvage and placing a buffered replacement still need live receipts.

### Fresh challenge on 0.6.6 through day six

**The original fresh-world challenge ended in death on day six.** Wilson placed an alchemy engine, returned to a pig house using its day-four sighting, and hammered it. Two pigskin dropped. He died with zero pigskin acquired, before crafting the helmet or hambat. All four gameplay legs used the same surface world and Wilson with Lag Compensation OFF, no rollback and no grants. This world is separate from the day-nine mapping probe. [Per-leg identities, receipts and checkpoints](../validation.mapping.mac.json)

1. **Day 1 opening.** Wilson gathered flint, grass, twigs and food and made his first torch. With five twigs, one flint and twiggy trees in view, the planner still sought loose twigs to make an axe. It repeatedly walked to a point 0.02 units away for the last 30 seconds of sampled play. The deliberate save at dusk preserved 150 health, 99 hunger and 192 sanity. The bridge correction lets Wilson use available twigs for an axe, chop a twiggy tree and advance past a reached return waypoint. A later disconnected-client preflight stopped before joining or arming play and saved the idle server cleanly.
2. **Day 1 resume through day 5.** The revised bridge passed 345 offline checks before the gameplay run. Wilson crafted an axe on resume. Native receipts confirmed a temporary science machine at `(51, 131)`, backpack, shovel and log suit on day 2. On day 3 he returned to the machine to prototype a spear and placed an alchemy engine at `(55, 132)`. On day 4 he crafted a hammer. All health-bearing native observations in this leg reported 150. The owned server saved and exited with code 0 after each gameplay leg.
3. **Pigskin route.** At day-four dusk Wilson observed an ordinary pig house at `(117.94, 18.36)`. Its native action was HAMMER. All 34 sightings reported an unrevealed direct approach, with the house at least 26.56 units away. A nearby pigman had the hostile tag but never targeted Wilson in those sightings and had no werepig marker. No pigguard or hammer strike on the house was recorded. The map retained the house while the planner continued searching fog for pigskin. Later that dusk it recorded a tallbird nest at `(225.74, -245.17)` with a non-targeting tallbird nearby. No big meat was acquired.

4. **Day 5 return to the house.** Wilson resumed at 150 health, 45 hunger and 171 sanity, with his hammer, log suit and two stowed torches. From an estimated 865-unit route he interrupted travel for food and torch supplies, then reacquired the house at day-five dusk. At 18.31 units its fresh HAMMER target reported a clear approach. A resident pig had the hostile tag, no werepig marker, and neither targeted nor attacked Wilson. The planner left the house and resumed exploring. The leg saved on day six at 150 health, 41 hunger and 151 sanity.
5. **Day 6 house and death.** After the idle-resident correction Wilson returned from that checkpoint with 150 health. At 05:02:29.897 UTC on November 18 the native HAMMER receipt confirmed the house was depleted. It listed two pigskin, two cut stone and two boards on the ground. Wilson still wore his backpack when the client observed a pigman targeting him one unit away. Health fell through 110, 70 and 30 to zero within seven seconds of the first observed hit. Automatic play recorded the ghost and stopped. The server saved and exited with code 0. Wilson acquired zero pigskin.

The terminal save was archived under the challenge's ignored `rollback-evidence/terminal-8d2a6590` directory before rollback. Snapshot 15 is the day-six daylight checkpoint loaded at 150 health before the fatal leg. Record any run from that checkpoint as a separate rollback retry, with its own health, harvest and crafting receipts.

The prepared 0.6.7 retry equips an available helmet or log suit before hammering a pig house. Equipping the suit can put the backpack on the ground. Wilson records the bag's identity and location, keeps the suit on for the encounter, and recovers the bag through a native pickup. The native combat controller can switch from a hammer to a carried spear and verifies the equipped hand slot before swinging. The retry runner `.local/run-station-challenge.mjs fresh restore-day-six` requires the recorded ghost, selects native snapshot 15, archives the affected save, and verifies living Wilson at 150 health with the hammer and Lag Compensation OFF before arming play. The first preflight reloaded the day-six ghost save (snapshot 17) and the runner refused to arm. The launcher now selects the requested entry from the native snapshot list, accounts for DST's recently saved rollback behavior, and confirms the loaded snapshot ID, living client/server state, and loadout before arming. The corrected launcher passed 360 checks with zero skips.

**Day-six rollback retry (0.6.7).** The corrected launcher restored snapshot 15. The native server and client confirmed Wilson alive and the runner checked 150 health, the hammer and Lag Compensation OFF. Wilson switched from a pickaxe to the spear during a tallbird encounter, killed the bird without losing health, and picked up two raw meat in separate confirmed harvests. The rollback cleared both research station hints while retaining the walked terrain. The planner passed a rediscovered pig house to search for science supplies, placed another science machine and began gathering materials for another alchemy engine. The retry was saved in daylight at 150 health, 41 hunger, 151 sanity and two meat, before any house work. For the continuation the bridge recovered just the two research station coordinates from the same-world, same-shard public map captured at 04:57:52 UTC, before snapshot 15. Reopening the map confirmed the original science machine and alchemy engine plus the newly placed science machine. The navigation store now retains bounded, timestamped sightings and close-inspection removals for permanent landmarks across rewinds. Native action IDs and defeated mobs do not travel with the imported sightings.

**Armored retry outcome.** On the same saved retry Wilson resumed with both meat, recognized the alchemy milestone, routed to the pig house and started hammering while wearing a full log suit. A resident reported as `pigman` attacked before the house was destroyed. Native defense switched from hammer to a verified spear and observed ten swings. The spear went from 81% to 74% durability. There were twelve observed pig attacks, twelve dodge requests and twelve hits. Each of the first ten cost 8 health, taking Wilson from 150 to 70 and breaking his suit. The next two took him to 30 and then zero. The runner recorded a ghost at day-six dusk and the native server saved/exited 0. The retry acquired zero pigskin, did not recover the parked backpack, and crafted neither football helmet nor hambat. Its terminal archive is `rollback-evidence/terminal-ab2caf05`. The stored ghost's later classified health reading of 50 does not describe a living Wilson.

The first visible attack cue in all twelve strikes was animation frame 4. The pig used the generic combat profile. Wilson requested movement on the same simulation tick from 1.13–2.86 units away. For the eleven nonfatal hits the first health loss followed the cue by 0.37–0.43 seconds (median 0.40). At ten of those health updates he remained within 1.90 units of the pig. These observations cannot establish the exact server hit-check instant or the pig's form. That failure motivated the occupied-house trial below. Preserve the passing spider, tallbird and single-beefalo timing. The final build passed all 362 checks, including both installed-game Lua harnesses, with zero skips. Both terminal saves are archived. The dedicated server, client and bridge were stopped.

The prepared day-five bridge passed 353 checks, including both installed-game Lua harnesses. On 133 recorded night frames it pursued the missing spare-torch materials before approaching an unlit worksite. The subsequent live return confirmed that Wilson could reacquire a house first seen across unrevealed ground.

This native version recognizes transformed pigmen via the replicated `werepig` tag. The bridge briefly remembers mobile hazards at the edge of sight and can interrupt travel for reachable loose meat. The first bridge build passed 339 offline checks. Loose-meat pickup and transformed-pig avoidance still need corresponding field receipts.

## Hallowed Nights pig house (November 18, 2026)

The native Hallowed Nights house can release a Frankenswine (Frankenpig). The client identifies the resident by its `pigman` prefab and replicated `monster` tag. An ordinary transformed pig uses a different tag. The previous day-six fight predated this form observation. The trial uses an actual occupied pig house, its native event form, ordinary hammer/spear/log suit, normal damage and normal drops. Four real hammer hits release the resident. The house drops two pigskin, two boards and two cut stone. The event resident drops one pigskin, two monster meat and seasonal loot. The two raw meat for the survival hambat came from a tallbird.

Wilson uses the visible attack windup to lock the pig's heading. After up to two spear swings he stays close and moves along one shoulder, continuing across that same side when the lunge starts. Reversing sides late accounted for all four mid-fight hits in the preceding four-round series. A pig that commits as the house falls can still hit him before he gets behind it. Finishing a suspended house command now checks for new structural debris at the depleted site after defense.

**Mac acceptance.** On frozen 0.6.11 with Lag Compensation OFF, five consecutive occupied-house trials ended in five kills with **1, 1, 0, 1 and 0 hits**. All three hits came on release. Wilson avoided all 45 subsequent attacks, and was behind the captured heading on 49 of 50 strike-clear samples. Different starting bearings and distances were used. Client and server confirmed every kill, without healing. The arena server exited 0 and restored all 17 prepared baseline files. The frozen build passed all 366 checks. The baseline before these edits was committed locally as `a29673c`. [All trial attempts](../validation.combat.mac.json)

### Day-six rollback after the five wins

The challenge rolled back to native snapshot 17, the living post-tallbird save. The client and native server verified Wilson at 150 health with hammer, suit and two raw meat. The bridge recovered the pig house and two research stations from his authenticated day-five map observations. On day six he demolished the pig house, recovered the same backpack and received two separate pigskin inventory gains. The released Frankenswine targeted him after he had put the backpack on. He switched to his spear and killed it without taking damage. The client recorded 20 swings and ten incoming attacks. He retained both raw meat and both pigskin.

The night planner encountered a circular dependency while seeking twigs to light a fight with a spider obstructing its route to those same twigs. Wilson was saved alive at 150 health with four grass. A same-survivor continuation with the repaired planner crafted rope and chopped a twiggy tree on day seven. While approaching the engine, Wilson passed reachable spare twigs and pigskin. In 226 seconds the native trace covered about 1,095 units, with sixteen loose twig targets within eight units, the closest 0.24 units away. At dusk he used both twigs to craft a fourth physical torch. The engine's witnessed coordinates remained in memory, but regular terrain eviction had removed the last part of the previously walked route. The deliberate day-seven dusk save preserves two meat, two pigskin, one rope, 150 health and 36 hunger.

**Goal reached.** The next bridge retained certified terrain near research stations. Thirty surveyed locations from Wilson’s day-five public map restored a complete 81.66-unit route from his day-seven save. The current policy also gathers spare twigs, cut grass, pigskin and raw meat on nearby reachable paths, subject to inventory space and urgent safety needs. One torch plus replacement materials supersedes the two-torch policy. Existing fueled torches are used before crafting a replacement. The final leg began with four inherited torches, crafted zero, and saved with three in inventory.

Wilson collected cut grass on the return, reached the engine and crafted the football helmet at **12:43:38.834 UTC on day-seven dusk**. He then collected loose twigs twice, returned to the engine, tossed a torch for the craft and made the hambat at **12:44:28.691 UTC that night**. The client confirmed pickup of the work torch about a second later. At day-eight daylight Wilson had the helmet equipped and the hambat in inventory, with **150 health, 45 hunger and 132 sanity**, at approximately `(56,132)`. The native server saved and exited 0. Client and bridge were closed afterwards. The final adapter is 0.6.12 and all 371 checks passed with zero skips. Resume the current living day-eight save for further progression. The earlier uninterrupted challenge and first rollback attempt remain recorded as day-six deaths. [Survival evidence](../validation.mapping.mac.json)

## Combat trial layer in progress (November 15–16, 2026)

### Resumed iteration

**Previous accepted state: adapter 0.5.11, all runtime stopped.** The previous passing
layer was committed as e378d33 before the spider changes. The spider layer is
now committed as c63dbcc; no changes were pushed.
On one frozen build, ordinary spider groups passed three zero-hit trials and
mixed spider/warrior groups passed three trials with one hit each. All kills
were independently confirmed by the client and server. Warrior windows of
eight and six registered axe uses were measured in the final mixed traces.
The operator explicitly approved the pressure despite the nominal hits; do
not make the controller more cautious solely from those outcomes.

All 256 tests pass, including both installed-game Lua harnesses, with zero
skips. The final CLI and dedicated server exited 0. Terminal saves were archived,
all 17 prepared-baseline hashes were verified after restoration, DST was
confirmed closed, and the bridge exited 0 with port 8766 no longer listening.
Historical worlds remain untouched. Tallbird/beefalo policy retains the verified
0.5.9 path; new live testing was scoped to spiders. Evidence includes all 56
attempts and the earlier setup incident, including unsuccessful iterations.

Adapter 0.5.11 restores ordinary-spider initiative after the operator spotted
a regression in 0.5.10. The initial approach now sends a native buffered attack
from up to four units, retains a credible pending first strike through the
primary spider's early windup, and prevents ongoing dodges from re-entering
before the old strike clears. Three ordinary-group trials were zero-hit wins
in 11.17/11.23/14.80 seconds. In every trace the first spider died before any
enemy attack committed; one preserved its next pending strike through a primary
windup, then dodged a different attacker after an owned impact receipt. Target
handoffs took 0.17–0.20 seconds. Final mixed-group wins took 19.50/21.90/23.47
seconds. In the third mixed trace an unsettled receipt disabled receipt-based
queueing/cancellation; pressure continued with seven/eight observed swings,
which must not be reported as individually registered hits. A matched
animation-speed gain is unverified; useful cancellation of a pending follow-up
before a safe dodge, without a late queued hit, was observed.

The passing 0.5.9 layer is committed as **e378d33**. The operator confirmed the
tallbird behavior looked perfect and reported that mixed-group hits were
unexpected warrior lunges and acceptable. The next spider-only layer addresses
slow target handoffs and four-hit pauses: stale pending swing cleanup can
clear the new opponent's opening state, and a conservative forecast cuts off
warrior attacks despite a six-hit cap. Preserve the verified tallbird/beefalo
path. Use native sustained attacks and useful movement after registered impact,
then measure actual registered uses and handoff latency in fresh focused trials.

Adapter 0.5.10 adds target-bound swing cleanup, explicit native queued attack
requests for axe-equipped spiders, and sustained warrior pressure until an
observed incoming strike. Owned axe durability receipts authorize useful
post-impact movement; ambiguous updates are traced and disable receipt-based
cancellation for that encounter while ordinary pressure continues. The first
mixed probe passed in 21.80 seconds with zero received hits, full health and
intact armor. It recorded warrior windows of **eight and six registered axe
uses**, and spider death to next attack took **0.200 seconds** (the 0.5.9 trace
had a 3.9-second stale-state delay). A pending follow-up was released before a
safe dodge, with no late durability consumption before proper re-engagement.
This verifies useful queue cancellation, not a measured animation-speed gain.
All 256 tests pass, including both installed-game Lua harnesses. Later repeat
trials exposed the initiative issue corrected in 0.5.11, as recorded above;
tallbird and beefalo policies retain the verified path.

**Final state: adapter 0.5.9, trials stopped cleanly.** On one frozen build,
five neutral tallbirds passed with hits 0/0/1/0/1, plus an already-engaged
tallbird with zero hits. The mixed two-spider/one-warrior series passed three
consecutive fights with hits 0/1/1. Single beefalo passed five consecutive
fights with hits 0/1/0/0/0. All required client-observed deaths were independently
attributed to Wilson by the server, with no healing or broken armor. Tallbirds
used repeated two-hit cycles; analyzed warrior windows used four hits and
beefalo windows five, below their six-hit caps when timing required.

All 256 tests pass with zero skips, including both installed-game Lua harnesses.
Trial saves and failures are retained; the final server exited 0, terminal saves
were archived, and all 17 prepared-baseline file hashes were verified after
restoration. DST and the bridge are closed. Historical worlds were untouched.
The previous layer is committed as e5d8f59; this session's fixes and evidence
remain local and uncommitted. No changes were pushed.

Remaining limits: bounded turns and mainly radial escapes support these kills,
but a stable orbit around the nest is not proven and outward drift remains.
Long warrior leap avoidance was not established by the analyzed melee traces.
These controlled trials do not establish resumed survival or new crafting
milestones. Do not repeat routine single-spider trials absent a major refactor.

The previous uncommitted combat layer was committed as **e5d8f59** at the
operator's request before resuming. Adapter 0.5.6 added the attack-arrival fix,
one-hit large-mob opener followed by a dodge, persistent tallbird bait arcs,
and warrior combo windows. Its full suite passed 256 tests, zero skips.
A fresh-client beefalo trial killed the mob in 35.50 seconds with zero hits,
150 health and intact log suit. The first attack dispatched at 2.617 units;
the opener and subsequent five-hit recovery cycles were observed.

The 0.5.6 tallbird trial died after 36.80 seconds and ten hits, with no kill.
The operator explicitly reported smooth gameplay: this failure must not be
attributed to Cmd-Tab stutter. Actual circling kept the fight near the nest,
but excessive sideways movement let the bird commit from roughly 1.3–1.6
units. All sixteen observed swings were single-hit cycles; the timing cutoff
never permitted the requested second swing. Separate client position samples
showed Wilson stopping near weapon range, then the bird walking into his
stationary swing; do not misdiagnose this as native ATTACK overshooting.
Both trials retained failure/success evidence, exited the server cleanly,
and restored the immutable trial baseline with hash verification.

The operator requested mainly outward retreat with **50% or less rotation**.
The next correction limits bait/dodge angles, retreats directly when close,
and explicitly calibrates a second tallbird swing. After the failed trial the
operator clicked away from the next client launch and stopped DST; no warrior
trial had started. Relaunch after the next native revision is frozen, keep the
client focused, and retain Lag Compensation OFF.

Adapter 0.5.7 limited ordinary retreat angles to 45 degrees, prioritizing
direct outward movement when close, and enabled a shorter in-range follow-up
allowance. Its fresh-client tallbird trial killed the bird in 57.83 seconds
with **actual repeated two-hit cycles**, but four hits (110 final health) still
failed acceptance. The trace showed damage after taunt openers whose initial
retreat ended before the next enemy commitment; renewed bait movement then
let pursuit close the gap. The next narrow correction retains opener retreat
until that actual response, preserving the now-tested two-hit behavior.

Adapter 0.5.8 retained that retreat correctly but still killed the bird with
five received hits. The operator identified the remaining semantic bug:
ground scratching shares the hostility animation, so treating every scratch
as a fresh opening interrupted ordinary combat and caused unsafe re-entry.
Adapter **0.5.9** permits that cue only during the initial opener, preserving
the regular two-hit cycle afterward. Its first fresh-client trial passed:
**zero-hit tallbird kill in 35.17 seconds**, full health and intact log suit,
with at least fourteen observed double-swing cycles. All 256 tests pass,
including both installed-game Lua harnesses. Subsequent acceptance is recorded
in the final-state summary above.
Normal dodges are mainly radial; outward nest drift remains a measured
limitation, so do not claim sustained circling is fully solved.

The operator now explicitly authorizes controlled trial worlds with server-side
equipment/mob setup and native checkpoint reset, plus agent-directed progression
rollback after preserving failure evidence. These permissions supersede the
earlier natural-encounter-only restrictions below. Trial actor decisions still
use client-visible state and normal native actions; setup/evaluator data must
not become a combat oracle. Ordinary worlds retain normal save-on-shutdown.

The revised initial matrix is single spiders, spider/warrior groups, tallbirds
including the natural hostility opener, and **single beefalo only**. Beefalo
herd combat is deferred. Feeding one beefalo grass or a twig and leading it
away is a separate future isolation capability. Use axe plus log suit, normal
damage/wear, and Lag Compensation OFF. Target five consecutive solo wins with
at most one received hit, and three consecutive spider-group wins with at most
two received hits, across varied starting geometry. Preserve failures and do
not equate controller/unit tests or controlled trials with survival acceptance.

Client-owned combat must retain control through ordinary native action failures,
including during gathering/travel defense. Active opponents must not be added
to generic failed-resource target exclusions. Temporary MCP loss must not abandon
an encounter; explicit stop, manual takeover and actual game/world changes still
disarm it. Implementation and live calibration are underway.

The first controlled live series on adapter **0.5.1** passed five consecutive
single-spider trials with zero received hits, 150 final health, intact log suit,
and four axe uses each. Distances were 12, 16, 20, 14 and 18 units with varied
bearings; elapsed times were approximately 6.2–9.0 seconds. Both the client and
independent server evaluator recorded the deaths. This is single-spider proof;
tallbirds, beefalo and spider groups still need live calibration/acceptance.
Raw evidence is in ignored `.local/combat-trials/mac-combat-01/`.

The first controlled tallbird trial on that build ended in death after 36.1
seconds and ten received hits, with zero creature kills. The client retained
encounter ownership throughout. The trace showed overly close approach/bait
distances and a second swing overlapping the bird's next windup; native timing
calibration is continuing. The failed attempt was recorded before the baseline
was restored. Do not describe this as tallbird acceptance.

Adapter **0.5.2** fixed the attack-window timing but over-retreated: its tallbird
attempt timed out at 180.1 seconds with zero hits received and only twelve axe
uses. Adapter **0.5.3** bounded the retreat and killed two tallbirds in 99.2 and
89.8 seconds. The first was a zero-hit win; the second received two hits and
failed the one-hit acceptance limit. Both deaths were observed by the client
and attributed to Wilson by the independent evaluator. Tiny bait waypoints let
the pursuing bird close too far before commitment in the failed repeat.

The same build killed a single beefalo in 55.9 seconds but received six hits
(110 final health, 48% log-suit durability). Its sixth swing repeatedly overlapped
the next attack. The first two-spider/one-warrior trial ended in death after
51.0 seconds and 24 received hits, with no creature kills. An obsolete dodge
endpoint left Wilson stationary during later attackers' commitments; radial
retreat also failed to handle the warrior's leap. These failures are retained
in [combat evidence](../validation.combat.mac.json). Further native corrections
and repeatable acceptance remain underway; none of these scenarios is accepted
yet. Each trial restored the separate prepared baseline after evidence capture.

Adapter **0.5.4** preserves spacing while baiting,
anchors beefalo attack windows to observed commitment, refreshes evasion on a
different attacker's commitment, uses the warrior's visible leap direction,
and consumes damage recovery before choosing a new attack window. The full
preflight suite passed **248 tests with zero failures or skips**, including
both installed-game Lua harnesses. Repeatable live acceptance remains separate.

Its five single-spider trials again passed with zero hits and intact armor.
The later tallbird and beefalo attempts were cancelled by manual mouse input;
the operator confirmed the clicks may have been theirs. The tallbird received
two hits before cancellation, while the beefalo had not yet fought. A following
three-spider attempt was stopped with the batch. Its server evaluator was
unavailable, so default zero values in the original raw interruption result
must not be treated as a score. The native trace showed one swing and 97 dodges,
exposing an attack-window stalemate. All attempts and terminal saves are retained.
The harness now stops the entire batch on manual takeover,
even with continue-after-failure, and records missing evaluation as unknown.

The operator now requests skipping routine single-spider repeats except after
major combat refactors. Restart the client between scenario batches: early
matches looked smooth, with stutter beginning during tallbird combat after
tabbing away. This does not establish the cause of the Mac performance issue.
Adapter **0.5.5** implements a one-swing buffered opening during visible tallbird
hostility warmup, including re-engagement. Buffered approach retains terrain
and light checks; ordinary punish allows 1.0 seconds for the observed native
swing/movement delay. Safe dodge candidates favor the witnessed nest or initial
engagement area and require at least 3.8 units of endpoint clearance. Spider
groups select the nearest approaching ordinary spider, sustain stunlock, and
evade another participant's actual nearby strike instead of letting stale
cooldown estimates suppress every attack.

Committed tallbird dodges also project separation at the visible strike time,
using normal 6-unit/second travel and a 0.15-second input allowance, before
applying the nest preference. Endpoint clearance alone allowed a sideways
route that reached safety too late. If no candidate meets the projection, the
existing fallback is explicitly traced with its predicted strike separation.

The source is frozen after **256 passing tests, zero failures and zero skips**,
including both installed-game Lua harnesses. After the operator unlocked the
Mac, **0.5.5 passed three consecutive three-spider trials** at varied bearings
and distances: 21.30, 13.03 and 15.33 seconds, all with zero hits, three
client-observed/server-attributed kills, 150 health and intact log suit. The
nearest-spider stunlock and secondary-strike preemption appeared in the trace.
The batch exited 0 and its archived terminal saves and restored baseline were
hash-verified.
Routine single-spider repeats are no longer required. Raw logs are large;
stream client.jsonl rather than loading it into one JavaScript string.

The remaining 0.5.5 probes found concrete next changes. A tallbird died after
103.53 seconds, but two received hits failed the one-hit limit. Five taunt
openings landed; the initial farther opening was preempted when the bird
committed before Wilson swung. Bait movement still retreats radially, pulling
the fight about 50 units from the nest despite the new dodge preference.
A single-beefalo probe never attacked: native movement stopped at 2.60565 units,
outside the 2.5-unit attack range but inside the 0.15-unit arrival tolerance.
The controller repeatedly stopped instead of issuing ATTACK. The agent stopped
that diagnostic after 115.53 seconds; full health/equipment and zero hits/kills
were scored and retained.

The first mixed two-spider/one-warrior fight killed all three with zero hits in
89.03 seconds. A second was interrupted for the operator's requested pack-up:
two server-attributed kills, one received hit, 146 health, 95% armor. The
operator reported stutter begins immediately after Cmd-Tab away from DST and
persists until client restart, including during this mixed series. Treat this
as a useful reproducible operator observation, not proven root cause. Retain
the scores but rerun fresh/focused for repeated mixed-group acceptance.

Operator follow-up for the next session: retry **two axe swings per tallbird
recovery window** in a freshly restarted client kept continuously focused.
The operator suspects the earlier failures may depend on stutter; this is an
untested hypothesis, not grounds to discard recorded failures or conclude that
two swings are always safe. Compare actual swing/dodge timing and received hits
under those conditions before settling on a one-swing policy.

The operator also explicitly observed **no circling at all** in the last
tallbird trial. The anchor-biased dodge did not deliver the intended movement;
the fight again became unreliable at maximum pursuit distance from the nest.
Fix and verify the actual bait-and-dodge path around the witnessed nest, record
nest distance, and distinguish pursuit-limit resets from attack-timing failures.

**Session stopped at the operator's request; no 0.5.6 edits were started.**
The owned server exited 0, terminal saves were archived, and the immutable
baseline was restored and hash-verified. DST and the local MCP bridge were
closed. Historical worlds remain untouched. Next implementation should add
persistent safe tallbird bait arcs, dispatch native ATTACK inside the arrival
tolerance, and replace the warrior's one-hit cap with repeated attacks (up to
six when the observed recovery window permits). Shorten close-melee retreat
while retaining the projected diagonal route for an observed leap. Preserve
actual-commit preemption, source/build binding, and fresh-client verification.
The combat implementation, tests, docs and evidence remain uncommitted on
codex/productive-survival-mac. The earlier movement-probe baseline was committed
as 08f704c at the operator's request. No combat changes were pushed.

The first resumed server launch lacked network access and failed Klei login DNS
before readiness. It changed only save/profile; world and player snapshots were
unchanged. Finalization now archives/restores owned trial storage on confirmed
child exit even if readiness never occurred. Evidence was preserved and all 17
baseline hashes restored. Network-enabled launch then authenticated normally.
Run real server/MCP lifecycle commands with the needed host network access.

Live setup first exposed DST's strict-global check in the server console; the
harness now uses explicit state storage and retains failure evidence. It also
showed that this Mac engine writes player/world saves after `c_shutdown(false)`.
The runner therefore captures a hash-verified immutable prepared baseline,
archives terminal saves after confirmed server exit, and restores only the
manifested trial save subtrees. Five native between-round resets and the final
post-exit baseline restoration were verified in the spider series. Normal
progression shutdown retains ordinary saves.

## Mac movement timing comparison (November 15, 2026)

After a computer restart the operator reported smooth DST play until MCP was
engaged. A client static-scheduler probe now records cumulative callback gaps
and moving-player position steps in `dst_observe` under `adapter.frame_timing`
and `adapter.position_timing`. These are scheduler and replicated-position
measurements, not display presentation timestamps or proof of server corrections.
The static scheduler ran at about 30 Hz here, so the 33 ms bucket is not a
rendered-frame-drop counter. Maxima are cumulative for the client session;
other counters can be differenced between snapshots.

In the saved day-2 Mac world with prediction off, matched approximately
24-unit walks produced these moving position-step counts: MCP 120 samples,
1 stationary and 28 above 0.25 units; manual with bridge connected 120,
2 stationary and 22 above 0.25; manual with bridge disconnected 121,
1 stationary and 23 above 0.25. None had a step above 0.5. The connected
10-second windows recorded zero scheduler gaps over 50 ms for MCP and one for
manual; the disconnected comparison window included idle and reconnect time
and recorded zero. The disconnect stops the bridge, but the installed mod still
builds observations and attempts requests; this is not a mod-disabled control.
Observation and encode maxima during the connected motion windows were about
2.1 and 2.2 ms; response latency includes asynchronous scheduling and is not
blocking time. These short trials do not explain or disprove the reported
visual stutter. A mod-disabled control and actual rendered frame-time or video
evidence, with matched focus and route, are still needed. The living survivor
was at full health when the server was saved and shut down before night.

## Mac productive-survival iteration (November 15, 2026)

### Continuous play and purposeful combat layer

The operator explicitly authorizes automatic startup, continuous food/light
management, milestone progression, and purposeful combat with ordinary mobs.
Spiders and similar encounters should be detoured or fought through, then work
resumed. Positive low health and damage alone must not abort the trial. Natural
ghost outcomes are accepted evidence and must be preserved. Butterfly hunting
is opportunistic; tallbird/beefalo hunts serve the big-meat goal. A repeatable
natural practice area is within scope; spawning an arena, granting gear, or
rolling back saves is not inferred authorization. Mac stutter investigation is
deprioritized; keep Lag Compensation OFF.

`dst_play_start` and `dst_play_status` now own join/selection and the sequence:
science/backpack, shovel, log suit, spear, alchemy, hammer, pigskin, helmet, big
meat, hambat. A saved living Wilson resumes without character replacement.
Blocked milestones record their failure and run survival maintenance until a
retry; unrelated food changes do not erase that history. Stop, ghosts, unexpected
sessions, disconnects, and stale gameplay telemetry disarm play. Optional
`until_day` finishes only after both the equipment sequence and that daylight;
without it, survival continues. Session-local map memory still clears on resets.

The native adapter executes all seventeen catalog recipes and ordinary
HAMMER work. Local kiting supports spiders/warriors, hound variants, frogs, pigs,
tallbirds, and beefalo. Neutral unrelated mobs remain alone. Normal swings are
used; animation cancelling is not implemented. Combat diagnostics count attempts,
observed swings, and dodges, not confirmed hits. Kill completion still requires
replicated death and loot requires its own inventory increase.

The final full suite passed 205 tests with no failures or skips, including both
installed-game Lua harnesses. A first live startup
exposed normal loading gaps exceeding the five-second gameplay heartbeat limit.
A narrow exemption now applies only to the exact active owned join/selection,
still bounded by action and startup deadlines; the runtime limit remains five
seconds. Corrected startup dispatched the first action 215 ms after controls
became ready. The separate fresh world `.local/mac-iteration-02` is saved at
day 2, with 150 health, food in reserve, and its first night survived.

Resumed tests of `.local/mac-iteration-01` maintained 150 health from day 5
through day 6. They verified seed eating, dawn torch stowing, a new science
machine, and opportunistic flint pickups during food search. The backpack,
shovel and log suit were already owned. A brief MapScreen interruption blocked
one milestone; automatic play retained its failure and continued survival
maintenance. Session-local map loss caused unnecessary science rebuilding,
and food search spent too long in rocky terrain. These are not fresh-world
day-1-to-6 acceptance runs.

The operator's boulder stall was reproduced in adapter 0.4.0: a move timed out
after 30.579 seconds, then a different route succeeded 2.621 seconds later.
Wilson reported moving while remaining 1.166 units from the destination.
Adapter 0.4.1 detects four seconds without 0.25 units of displacement during
movement/approach and returns failure for replanning. It is harness-verified
and was loaded live; a new exact stall-guard trigger has not been observed.

The final natural tallbird trial on world day 7 failed and the survivor is now
a **saved ghost** in `.local/mac-iteration-01`. The existing log suit and axe
were equipped manually, the bird was reacquired in the previously observed
area, and a delegated meat hunt began. The native controller reported six
swings and three dodges, then failed an interrupted dodge at 100 health.
The planner blacklisted the still-engaged bird, blocked its food route, and
ended the task; the bird killed the idle survivor. No meat was collected.
The supervisor saved the ghost and the server exited 0 before world reset;
the client and bridge were closed. Preserve this outcome, do not roll it back
or restart this cluster casually into the pending automatic world reset.

The post-trial corrections are regression-tested, not live-retested. Adapter
0.4.2 resumes a dodge whose WALKTO was erased by a hit, after the busy state
clears and within the original deadline. The planner retains failure history,
permits one retry against the same currently observed pressing opponent, then
uses an observed escape and resumes the original goal after clearance from all
current threats. Recovery also handles a target disappearing/reappearing and
another attacker replacing it. Night recovery still needs verified combat light
or remaining torch fuel plus an observed escape; unavailable prerequisites fail
explicitly rather than claiming safety.

See `validation.continuous-play.mac.json` for sanitized run evidence. The
partial-torch-to-campfire fallback and ready local work selection have regression
coverage, but the final campfire fallback was not reached before death. No
day-8 Mac acceptance, advanced crafting completion, or successful large-prey
combat is claimed. Next priorities are combat interruption recovery, persistent
witnessed map knowledge, resource-aware exploration, and automatic armor/backpack
management. Keep progress in layers and use the separate living day-2 world or
a new isolated world for further trials.

### Operator observations to carry into the next layers

The operator saw Wilson pass a natural boon/random item set containing a miner's
hat. Treat this as an operator-reported sighting; current telemetry contains no
`minerhat` pickup record or verified location. The adapter's supported ground
item filter excludes it, so this is a perception/action capability gap as well
as a future valuation decision. Eventually recognize and remember useful found
equipment even before its crafting milestone. Lantern/miner's-hat/torch policy
needs equipment-slot tradeoffs, remaining fuel, replenishment, and light for
travel versus work/combat. The operator raised this for the backlog; those
lighting tiers have not yet been designed or implemented.

The operator also observed more than a day of back-and-forth travel in rocky
terrain after the biome was fully revealed, consuming the remaining food.
Before the 0.6.0 layer, exploration stored walked routes and sampled tile/road
values, but its so-called frontiers were unwalked points on already revealed
ground. Novelty scoring did not use terrain, food likelihood, or completed
local searches, and session resets erased this memory. The requested layer
should distinguish revealed/visited/searched
space, preserve witnessed knowledge for the same world, retain useful item
sightings, and choose a committed destination using current needs and the cost
of reaching or leaving it. World-generation relationships should be uncertain
navigation hints, never authoritative hidden topology. The 0.6.0 implementation
and its live acceptance state are recorded at the top of this handoff. Useful
found equipment remains a separate backlog item.

### Previous layer: saved day-5 survivor

The operator authorizes layered implementation of opportunistic gathering, food
reserves, sustained native work, and productive nights, followed by real Mac
testing with Lag Compensation OFF. Further observation work should improve the
bridge/local engine's understanding of mobs, resources, crafting dependencies,
skills, and the revealed map. Autonomous iteration, routine client/server/mod
lifecycle work, and full computer use are explicitly authorized. Normal gameplay,
save preservation, and credential boundaries remain in force.

The checkout began clean. Work is on `codex/productive-survival-mac`.
`npm ci` and the baseline Mac suite passed: 109 tests, zero skips, including both
installed-game Lua harnesses. The operator ran the narrow installer after macOS
blocked Codex with EPERM; installed mod links now resolve to this checkout.
A separate `.local/mac-iteration-01` storage root contains the experiment
configuration and a local-only token copied from the prior Mac workspace. No
historical save was copied, replaced, or deleted. This is a separate experiment,
not the living Windows day-8 survivor described below.

The first productive-survival layer is implemented and tested. The final saved
Mac checkpoint is day 5 daytime: 150 health, 34 hunger, and 166 sanity. The science
machine, backpack, shovel, and log suit are crafted. An axe and pickaxe were
replaced normally after wear; the current pickaxe is almost spent. Inventory
includes two torches, twelve logs, three rope, six gold, twenty-four rocks, twelve
grass, eight seeds, and one carrot; twigs need replenishing. The server saved and
exited 0; the game client and bridge were then closed. This is not day-8 Mac
acceptance yet.

The Mac run has verified ordinary food/material pickups, food kept in reserve
before the eating threshold, eating with observed hunger increases, sustained
mining/chopping with depletion and separately verified drop pickups, actual
night chopping under Wilson's tossed torch, and dawn unequipping. Night 3 also
verified a complete toss, three rope crafts, pickup of the exact thrown torch
(inventory count returned to two), and stow at dawn. The pickup occurred around
the dawn transition; recovery while night remains and a spare is equipped still
needs live verification. The pickaxe
stayed equipped while a new reserve torch entered inventory at 100% fuel during
dusk. Health stayed at 150 through night 2. The first native stow attempt exposed
an inventory-busy timing issue; bounded native retries are harness-tested, while
the tool-equipped craft path passed live. Backpack completion used the existing
machine after rejoining; the new three-second machine-startup observation window
has regression coverage, not a fresh live startup demonstration.

A later adversarial multi-step test exposed a second possible torch loop: food
replenishment could supersede work after light placement, then worksite setup
could supersede the food trip after torch recovery. Food outings now precede
optional stationary-light setup while urgent darkness handling remains first.
The full suite passes 157 tests with zero skips, including a sequence through
food collection, mining, loot and torch recovery. The corrected build continued
live through gold and stone gathering and night travel with carried light, with
no new toss loop observed. The exact conflicting-food fixture remains regression
evidence, not a separately staged live reproduction.

The final timber trip stopped before a remembered route crossed within ten
units of an observed spider. No damage occurred. At dawn the spider was no longer
visible; a retreat task stowed the torch and completed without moving. The stopped
task had left the night torch equipped until that follow-up, so its fuel fell in
daylight. Torch management belongs to active tasks, not an always-on override of
manual control. The supervisor subsequently saved the idle world. Improve route
alternatives and supervision around terminal tasks before claiming unattended
day-8 acceptance. Isolated-tree ignition, nighttime recovery with a held spare,
and the science-machine startup grace still have specific live coverage gaps.
At this checkpoint alchemy/hammer/hambat/helmet were observed knowledge only;
their later execution and combat expansion are described above.

Operator corrections: torches belong in inventory during both day and dusk;
craft the pickaxe first when materials and daylight allow. Torch Toss is for a
ready workspace that needs free hands, not for placing lights along a journey.
Resolve materials/tools/prototype access first, and recover a nearby owned
torch when leaving completed work. Earlier premature tosses and abandoned
torches are failures, not productive-night evidence.

The operator again observed poor movement performance. A controlled Mac test
delayed four localhost HTTP responses by two seconds: `QueryServer` returned in
0.010–0.021 ms while 21–23 independent Lua watchdog ticks ran before each reply.
This establishes asynchronous waiting in the tested path. Across 371 gameplay
samples, observation building peaked at 3.204 ms, JSON encoding at 2.518 ms, and
HTTP submission at 0.061 ms. Native Backspace overlay snapshots showed roughly
57 FPS both moving and stationary, 0–1 ms game-server ping, and no displayed
packet loss. These are not frame-gap measurements and do not resolve the
rubberbanding cause. The mod observes every loaded world even with no task.
`adapter.performance` uses native `walltime`; `GetTimeRealSeconds` proved
unsuitable for these intra-frame measurements. Raw diagnostics remain ignored;
sanitized evidence is in `validation.productive-survival.mac.json`.

The Windows gameplay flow also passed on November 14, 2026 (America/Denver), through the native Steam client and dedicated server. Wilson collected loose twigs, grass, and a wild carrot; explicit movement and stop completed. The operator reported smooth movement with Lag Compensation OFF. See `validation.windows.json`. A controlled same-route manual/MCP movement comparison remains outstanding; the Mac movement cause remains unproven.

Read root `AGENTS.md` before changing anything. The survival expansion below is authorized. There is no active request to redesign movement, enable lag compensation, publish a Workshop item, or expose MCP publicly.

## Historical native Windows iteration, early-survival goal complete

**Subsequent authorization:** The operator now explicitly authorizes new worlds,
client/server restarts, mod reinstalls, and unattended engineering iteration toward
axe, pickaxe, science machine, shovel, backpack, log suit, and an ordinary spider
battle. The historical ghost save remains preserved. Current experiments use a
separate ignored `.local/iteration-01` storage root; the old instruction to leave
all gameplay stopped is superseded for these new experiments. Normal gameplay,
client-visible information, and Lag Compensation OFF remain required. Save and
stop any active server when leaving live supervision.

**Final saved checkpoint:** `iteration-01` Wilson is alive on **day 8, daytime**,
with **119 health, 80 hunger, and 84 sanity**. The backpack is equipped; a 100%
log suit and the axe, pickaxe, and shovel are in inventory. The equipped torch
has 51% fuel; two older torches have 17% each. The server saved and exited 0;
no DST processes or listener on port 8766 remained after shutdown. The requested
crafting, survival, and spider-battle milestones are complete. The historical
ghost survivor remains untouched.

The final backpack task rediscovered and picked up the already crafted dropped
backpack, confirming equipment and inventory gain. It did not craft another
backpack. The new ground-output craft verifier is harness-tested only; do not
claim that branch passed live merely because the final backpack goal succeeded.

Verified through the native Steam client and actual MCP calls in this iteration:

- Natural resource gathering, axe and pickaxe crafting/equipping, chopping,
  mining, and collection of resulting logs, stone, flint, and gold.
- Science-machine placement, backpack crafting/equipment, shovel crafting and
  digging, and log-suit crafting. Craft/build success was backed by replicated
  inventory, equipment, or new-structure observations.
- The complete first night passed with unchanged health, under delegated light
  management. Food consumption and replacement-light preparation run locally.
- Returning to remembered food and consuming it produced live hunger increases.
- Explicit guarded retreat passed live. An observed tallbird initially blocked
  every ordinary direction because the clearance test included the origin;
  outward-only routing and a separate retreat goal now permit guarded escape.
- Four ordinary butterfly kills, drop pickups, and eating passed after the
  native close-approach repair. One rare butter and three wings raised health
  from 63 to 127; `recover` with `target_health: 120` completed on observed health.
  The first hit also reduced axe durability from 43% to 42%. Each kill required
  the observed dead state, each pickup an inventory gain, and each meal a
  consumption/vitals change.
- Spider scouting found a visible den and waited at the 12-unit stand-off.
  A separate explicit axe attack with log suit equipped killed an ordinary
  spider with health changing from 127 to 119. Subsequent encirclement and
  failed retreat are a separate safety failure, not a second combat success.
- Gap escape and the wider 35-unit retreat have run live. The earlier 20-unit
  stopping rule resumed gathering too early: after escaping at 83 health from
  the 95-health checkpoint, a warrior pursued Wilson, broke his armor, and left
  him saved at 7 health. The repaired retreat and night-6 light management
  preserved that health. Ten butterfly kills then supported recovery from 7
  to 119: eight eat commands succeeded, and two were cancelled after observed
  health gains. The 100-health recovery goal subsequently completed at 119;
  armor/tools and backpack equipment were restored normally.
- An initial unarmored axe battle dispatched correctly but drew three spiders.
  Native damage protection stopped it after health fell from 150 to 110.
  A subsequent tallbird hit after task termination reduced saved health to 60.
  These earlier failures remain relevant evidence despite the later recovery
  and accepted armored spider kill.

Native computer use now works for inspection, menu interaction, and client
restarts. `npm ci` completed. The latest full suite is **107 passed, 0 failed,
2 platform/symlink skips**, including both installed-game JSON Lua harnesses.
The installed/source Lua SHA-256 matched
`f16d5260690f7dceaceecf43f09e5c6326227899a07fa8481d5f7044a75d805b`
for the final run. Future edits still require mod installation/client restart
or a bridge restart as appropriate; tests alone do not establish live outcomes.

The controller now has bounded session-local resource, structure, walked-route,
and exploration-frontier memory. It reacquires current targets before work,
abandons sightings that cannot be reacquired at their observer location, and
returns to remembered food before searching new terrain when hungry. Return
routes preserve light, food, threat, and damage checks. Optional task deadlines
remain available; fixed exploration/action-count termination was removed.
Frontier returns now retain their selected destination across intermediate
steps, and scouting can return to a remembered den before reacquiring it. These
fixes were loaded during the successful scout run; separate trace evidence is
still needed to claim each specific remembered-route branch was exercised.
Gold-specific remembered returns and distant returns to the science machine
remain unit-tested only, despite live gold gathering and science construction.

New task-level emergency retreat addresses the tallbird failure: nearby threats
or damage with a visible pursuer can interrupt the current action, use a freshly
observed outward escape route, and resume the original goal after clearance.
Without a safe observed exit the task still fails explicitly. When surrounding
threats block every outward route, a fallback selects an observed gap with
bounded clearance from the already identified group; new threats remain
screened. The gap route passed live, but its first run exposed premature
completion at 20 units. Retreat now continues until no threat is observed within
the 35-unit observation range. This also passed live; it is not a guarantee that
an unseen creature has abandoned pursuit.

The new `recover` goal defaults to `target_health: 100` (maximum 150). It uses
ordinary edible inventory and can hunt visible butterflies for wings or rare
butter, collect the drops, and eat them. Butterflies are nonhazard targets; native
attacks now support only ordinary spiders and butterflies. Butterfly hunting
requires positive health, an equipped axe/pickaxe/spear, and normal server target
validation; spider combat retains its 80-health prerequisite. Native kill success
requires observed death, pickup requires inventory gain, eating requires
consumption plus a vitals increase, and recovery completion requires observed
target health. Disappearance, ground loot, or a submitted command alone is not
proof. The complete recovery flow has now passed live acceptance, including
four kills, one butter and three wing pickups/meals, and a 120-health goal.
The later low-health recovery separately reached 119 from 7 and completed its
100-health goal. Cancelled eat commands with observed health gains remain
distinguished from terminal action successes in the evidence.
Butterfly hunting first walks close using a short lead from observed motion on
revealed passable ground, then issues an exact-target native attack. This avoids
the observed maximum-range chase/miss loop without changing server attack rules
or increasing the action timeout. Native attack tags prevent walking from
interrupting a swing; `player.moving` and `player.attacking` expose this state.

Join now waits for enabled controls when resuming into gameplay; fresh character
selection likewise waits for controls before reporting success. Merely seeing
`in_game` during loading is insufficient readiness for an inventory action.
Spider scouting approaches a visible den to a 12-unit stand-off and waits for a
current attackable spider; it does not attack automatically. Dens remain spawn
hazards for ordinary route screening. Juicy bush harvesting uses native PICK then
PICKUP of a newly observed fruit, with inventory gain required for success.

Crawling horrors and terrorbeaks now use their native client
`HostileToPlayerTest` predicate instead of the generic hostile tag alone. This
preserves active threats while harmless sanity hallucinations no longer force
detours. The fix was loaded during successful restoration; the attack whitelist
still permits only ordinary spiders and butterflies.

Crafting a backpack while body armor is equipped can leave the new backpack on
the ground because it cannot enter ordinary inventory. The adapter now reports
`crafted_ground: true, collected: false` only for a new nearby visible ID,
excluding preexisting visible/owned backpacks. The planner picks up a current
visible backpack before crafting another; pickup still requires independent
inventory/equipment evidence. Pickup-first restoration passed live; new-ground
craft recognition remains harness-only.

## Historical survival expansion (November 14, 2026): preserved ghost world

The operator authorized basic survival, eating, collection, crafting, and combat
helpers toward a science machine/backpack. Read `docs/SURVIVAL.md` for the local
controller and tool interface. At that checkpoint, sixteen MCP tools exposed
native actions and bounded local gathering/crafting/survival goals; guarded
waypoint travel had been added after the run and was not yet live-verified.

**Historical game state:** Wilson died on night 3 during the root agent's manual
navigation sequence, after leaving the delegated survival task. The agent failed
to prepare light before that route. The server was saved with `c_shutdown(true)`
and exited 0; the same survivor is now a ghost. Do not describe Wilson as alive,
reset him, replace him, restore a save, or silently create a fresh world. The
operator chose to leave this specific world stopped; it remains untouched by the
new iteration. Preserve that save and use the separate experiment storage root.
This historical cluster uses
survival mode; do not let an all-ghost world run unattended and auto-regenerate.

Verified in that corrected native Windows run:

- Resumed existing Wilson; normal grass PICK, loose-twig PICKUP, berrybush PICK
  all produced inventory gains.
- Native eating consumed food and increased hunger; delegated food management
  ate berries automatically at low hunger.
- A delegated `survive` task gathered reserves, crafted/automatically equipped a
  torch, stayed lit through the complete night from day 2 to day 3, and completed
  at actual dawn. Health remained 100 across that night.
- Science/backpack work gathered grass/twig reserves but exhausted local
  exploration while looking for gold. Longer routing needed high-level help.
- During later manual routing, a shortcut timed out and a waypoint beyond the
  64-unit limit was rejected. Retried known waypoints completed, but the final
  route arrived near night without a torch or active survival task. Observations
  then showed unlit night, health 0, and ghost lifecycle. Exact damage attribution
  is unproven; evidence is consistent with nighttime darkness damage.

Historical final checks: native Windows tests **63 passed, 0 failed, 2 platform/symlink skips**.
Both installed-JSON Lua tests ran and passed. WSL `npm test` with explicit
`DST_GAME_DIR` passed all eight test files; `git diff --check` passed.

The mod installed for that historical run matched source SHA
`6e55538b9198fd48709b854a93cda9964bf7eebf346a5b25080062adb16a9d9e`.
`validation.survival.windows.json` preserves separate initial/corrected run
histories, the successful delegated night, and the later death. It is partial
validation: that artifact does not establish axe/pickaxe, resource work, science
machine/backpack, or combat acceptance. The current iteration's results above
must be recorded separately. Never treat mocked tests as gameplay outcomes.

The initial helper run lost PICK/PICKUP observations and explored without gathering;
physical mouse context was suspected but not proven. Native scene/equipped-item
queries with zero click modifiers corrected the observed symptom in the next run.
It also lost 50 health during daylight with no reported threat; cause unproven.
Current code reports visible aggressive species/replicated attackers, screens
candidate approaches near threats, and stops delegated play on sudden damage.

`src/survival.mjs` plans from client observations and native recipe ingredients;
`src/tasks.mjs` runs plans only on fresh exchanges. Stop cancels tasks and releases
native controls. Disconnected stops are retained for the same session. A task
cannot resume after telemetry loss or session replacement. Guards end when a task
ends: use guarded travel for routes, not an unattended sequence of raw moves.

The previous WSL workspace could not initialize computer use (`sandboxCwd is not
a local file URI`). Native Windows has resolved that blocker. Windows Lua
changes require reinstall/restart. JavaScript planner changes require a bridge
restart after stopping active work. Keep saves/tokens/raw traces under ignored
`.local/`. The original validation files remain historical evidence for the
original movement/collection implementation.

For any change of checkout, identify and stop the prior MCP bridge
before binding port 8766, run `npm ci`, and reinstall the mod from that checkout
with DST closed. A Git clone does not transfer `.local/` or resume this saved
world. The historical cluster remains preserved; current experiments use the
separate authorized storage root documented above.

## Operator preferences and movement evidence

### Initial native Windows checkout verification (before authorized iteration)

- Clean `main` checkout verified at `bd13273d4209b5489b9dddafbed135a4b588ee89` before edits.
- Native desktop control now works: captured the authenticated DST main menu,
  opened Options, and returned to the main menu without changing settings or
  entering a world. The WSL desktop-control limitation above is historical.
- Installed mod SHA matches the committed source. No reinstall or client restart
  was performed. The client displayed release `762172`, 64-bit.
- `npm ci` succeeded using the desktop's bundled native Node/Corepack runtime;
  Node/npm were not on the shell's default PATH. Native tests again passed:
  **63 passed, 0 failed, 2 platform/symlink skips**, including both installed-game
  JSON Lua harness tests.
- The existing loopback bridge on port 8766 returned fresh `frontend` observations
  through the real MCP SDK client, with no active action or task. An initial
  sandbox port query failed to expose that listener; absence from that query is
  not proof the port is free. A second bridge attempt exited with `EADDRINUSE`.
  The existing listener was left running.
- This checkout had no cluster token or saved world. Only an empty, Git-ignored
  `.local/dst-dev/AgentDev/cluster_token.txt` and its parent directories were
  prepared for operator token entry. No cluster configuration or replacement
  world was created; no dedicated server was started.

The resource-memory/guarded-return work identified in this initial checkout
inspection is now implemented. Next validation priorities are repeatable escape
from multiple threats, live new-ground backpack craft verification, and wider
coverage of remembered return routes and stale sightings. Preserve the distinction between last-seen
hints and current visibility; no remembered ID alone authorizes native work.

- Lag Compensation should remain **OFF** for manual play. The operator does not want it enabled unless necessary.
- During the first MCP test, Wilson walked partway and then appeared to jump a short distance: walking interspersed with “zorping,” not deliberate tile-to-tile teleportation.
- The operator subsequently tested a normal/manual Mac game and saw the same severe behavior with lag compensation off.
- Turning lag compensation on removed the visible symptom. This is an observation, not a proven explanation or approved permanent fix.
- The installed Steam client and dedicated server were both Mach-O `x86_64` on an ARM64 Mac. Rosetta was absent initially and the native server failed with error `-86`; installing Rosetta resolved launch. This proves the tested build uses translation, not that Rosetta causes the movement problem or that no native build has ever existed.

For the PC comparison, keep lag compensation off. Use the same short clear route for a manual ground click and one MCP move, with identical window focus and no simultaneous manual input. Compare rendering, walking animation, and position corrections. If both move smoothly, the Mac-specific issue remains separate. If only MCP movement jumps, inspect integration with native prediction/control state. If both jump, examine baseline client/server performance and active mods first.

## Verified Windows evidence

- Date: November 14, 2026, America/Denver; native Windows x64 client/server and Node.js, with this checkout hosted in WSL.
- Steam build `26474873`; game/server build `762172`; unchanged Lua SHA matches the Mac validation.
- Native Windows test suite: 20 passed, 0 failed, 2 platform/symlink skips. The installed-game Lua integration test ran and passed.
- Real MCP SDK discovery exposed all seven tools. Fresh observations reached the authenticated main menu, then `dst_join` completed at native `LobbyScreen`.
- Fresh Wilson selection succeeded. Naturally present loose twigs: `PICKUP`, inventory 0 → 1. Grass tuft: `PICK`, cut grass 0 → 1. Wild `carrot_planted`: `PICK`, carrot 0 → 1.
- One roughly 23-unit exploration walk and one roughly 4-unit walk completed; `dst_stop` succeeded. The operator reported “Smooth; Lag Compensation OFF.” No independent video or controlled manual comparison was captured.
- An initial five-minute test safeguard saved/stopped after the twig pickup. A grass command against the disconnect popup failed. After the operator dismissed the popup, the saved Wilson and twig resumed normally; remaining actions succeeded. Local supervision was adjusted to count inactivity rather than total server uptime.
- Final `c_shutdown(true)` completed; both player and world snapshot `0000000006` exist, and the server exited 0. Final health was 150, with one of each required resource. The server is stopped.
- Token, raw traces, test supervision helpers, and saves remain under ignored `.local/`. The token was entered locally in Notepad, never through chat. No cheats, resource spawns, inventory grants, survivor replacement, or movement changes were used.

## Verified Mac evidence

- Date: November 14, 2026, America/Denver.
- Steam build `26474873`; game/server build `762172`.
- Server: online Klei authentication, one surface shard, loopback UDP `127.0.0.1:10999`, no server mods.
- MCP: official SDK client connected to Streamable HTTP at `http://127.0.0.1:8766/mcp`.
- Join reached native `LobbyScreen`; Wilson was available and selected through its callback.
- Naturally present `carrot_planted`: `PICK`, carrot inventory 0 → 1.
- Naturally present loose `twigs`: `PICKUP`, twigs inventory 0 → 1. **Sapling picking was not exercised**, although the action path supports it.
- `grass` tuft: `PICK`, cut grass inventory 0 → 1.
- Short `move_to` and `stop` commands completed.
- No teleport, inventory grant, resource spawn, god mode, time skip, or server-side companion was used.
- `c_shutdown(true)` saved player/world snapshot `0000000005`; server exited 0 and client returned to frontend.

`validation.json` contains sanitized tool outcomes and inventory evidence. The original test verified task completion; **it did not establish smooth rendered movement**. Its mod SHA identifies the validated Lua implementation. Packaging changes did not alter movement code.

The original Mac token, logs, and save remain at this local-only historical workspace location:

```text
/Users/user/Documents/Codex/2026-11-14/inv/work/dst-dev/AgentDev
```

Original bridge traces were under sibling `work/dst-bridge/`. Neither directory is in Git. Do not recreate these absolute paths on Windows. New clones use `.local/`. Transfer a save only if explicitly requested; never put tokens or personal saves in the repository.

## Architecture

```text
Agent / MCP client
  -> Streamable HTTP /mcp (Node, loopback:8766)
  -> one queued typed command
  <- Lua mod POST /exchange (same Node process, separate protocol)
  -> native client controller/lobby API
  -> normal DST networking
  -> unmodified authoritative dedicated server
```

The Lua mod is client-only (`api_version=10`, `client_only_mod=true`, `all_clients_require_mod=false`). It loads in frontend and gameplay through `modmain.lua`; no third-party `modclientmain.lua` loader is needed.

`AddGamePostInit` starts a static task on `TheGlobalInstance`. It reports before `ThePlayer` exists and while simulation timers are paused. About every 250 ms, it posts compliant JSON observations and pending terminal results. Responses acknowledge the sequence and carry one command or none.

The polling cadence is telemetry/command delivery, **not a movement tick**. DST handles locomotion and prediction continuously. Lua deduplicates command IDs, so repeated delivery does not restart walking. A read-only comparison found no obvious native RPC force-flag mismatch. The mod contains no position-setting or teleport call.

Joining uses native `c_connect`/`TheNet:StartClient` after Steam/Klei authentication. Its `connection_started` acknowledgement precedes the Lua session reset; the bridge reports completion at character selection or gameplay with enabled controls. Selection uses the native lobby callback and normal server validation, and completes after the expected survivor has usable controls. Existing survivors resume and are not replaced.

Movement/collection uses action-picker results, `BufferedAction`, normal player-controller RPC/prediction callbacks, and normal control release. Nearby resources and inventory/vitals come from client replicas. Harvest completion requires an inventory increase. Native movement requests have a 64-unit bound; observations/harvest targets are bounded to 35 units.

## Previous failures and fixes to retain

1. **Rosetta prerequisite:** Intel server failed before Rosetta installation. Steam/OS interaction was handed to the operator.
2. **App bundle permissions:** even elevated Codex installs returned EPERM. Operator ran the narrow installer from Terminal successfully. Do not attempt broad security-disable workarounds.
3. **Lua sandbox crash:** unqualified `pcall` was nil. Standard globals now use explicit `GLOBAL` aliases. The regression test injects only `GLOBAL` and `AddGamePostInit` into the mod environment.
4. **JSON incompatibility:** Klei's `json.encode` has game-specific escapes. Use `json.encode_compliant` for Node-facing payloads. Tests include apostrophes, quotes, newlines, and Unicode. Empty results encode as an array.
5. **False join success:** already being in-game could be mistaken for completion. Joining is now accepted only from frontend and completes after the acknowledged connection transition.
6. **MCP stream probes:** stateless GET/DELETE `/mcp` return 405 instead of 404, matching SDK expectations.
7. **Save semantics:** current `c_reset()` has no save-first argument. `c_save()` and confirmed save completion precede reset if needed. `c_regenerateworld()` destroys a world; it is not code reload.
8. **Harvest animation:** inventory gain can precede the end of pickup animation. Wait for `player.busy=false` before the next action.

The original client also had ActionQueue RB2, Instantly Insights, Craft Pot, Geometric Placement, Combined Status, and Minimap HUD enabled. Their involvement in the movement symptom is unproven. Do not delete/disable the operator's mods without approval; propose a controlled comparison if needed.

## PC acceptance sequence (functional flow completed; manual comparison pending)

1. Follow Windows setup in `README.md`. Set `DST_GAME_DIR` for a nondefault Steam library. Obtain a Klei token locally and initialize the isolated cluster.
2. Run `npm test` with DST installed so the Lua test runs rather than skips. Fix real failures; do not mask them.
3. Install the mod, restart DST, reach the authenticated main menu, and confirm fresh `dst_observe` data.
4. Start the dedicated server and wait for actual world/listener readiness. Connect a real MCP client, discover tools, call `dst_join`, and wait for the result.
5. On a fresh world/player, select Wilson and confirm `player.prefab === "wilson"`. If resuming, report that difference rather than resetting the survivor.
6. Observe and collect each resource normally. Record inventory deltas and target/action types. Distinguish loose twigs from sapling picking.
7. Compare manual and MCP movement over the same clear route with lag compensation **off**. Record rendered motion as well as command completion; sparse positions alone do not prove smoothness.
8. Test a small move and stop, then save/shut down before leaving the player unattended. Preserve a sanitized new acceptance artifact with Windows/game build details.

The original Windows gameplay flow is verified. The controlled movement comparison in step 7 is still pending.

## Owning sources

- Installed game: `data/databundles/scripts.zip` under the resolved content directory. Read in memory or extract to ignored local scratch; never commit it.
- Key scripts: `mods.lua`, `modutil.lua`, `mainfunctions.lua`, `consolecommands.lua`, `components/playercontroller.lua`, `components/playeractionpicker.lua`, replica modules, `widgets/widget.lua`, `json.lua`, and the carrot/grass/sapling prefabs.
- [Klei localhost HTTP allowance](https://kleiforums.com/game-updates/dst/653007-r2465/): client/server `TheSim:QueryServer` may access localhost. No sandbox-escape flag needed.
- [Klei server CLI documentation](https://support.klei.com/hc/en-us/articles/360029556192-Dedicated-Server-Command-Line-Options-Guide).
- [Klei prediction/performance explanation](https://support.klei.com/hc/en-us/articles/360029555272-Network-and-Performance-Troubleshooting-Guide).
- [Official MCP SDK server documentation](https://ts.sdk.modelcontextprotocol.io/server).
