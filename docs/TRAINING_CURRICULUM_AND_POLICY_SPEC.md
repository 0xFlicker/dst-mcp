# DST Native RL (`dst_native_v1.2`) — Policy Contract & Realistic Combat Training Set

**Status:** Active Specification (`dst_native_v1.2`, `schema_version = 3`, `obs[2347]`)
**Target Build:** Don't Starve Together Build `768999` (30 Hz sim, 15 Hz policy, **Lag Compensation OFF**)
**Scope:** Wilson **Overworld**, **Caves / Ruins**, and **Ancient Guardian** combat & survival policies (`sim/dst-rust-sim` + `sim/native_train/`).
**Editable Inventory Spec:** See [TRAINING_INVENTORIES.md](TRAINING_INVENTORIES.md) (`T0`–`T5` realistic survival inventories & full slot shuffling).

---

## 1. Policy Input Contract (External Directives) & Model-to-Planner Feedback

### 1.1 External Directive Ownership (Actor Always Obeys)
The combat/tactical model does **not** unilaterally invent or override its mission. If an external planner tells Wilson `FightClear` or `TargetMobs` in a bad spot, Wilson fights to complete that order rather than exploiting "run away" to dodge PPO death penalties. Changing missions belongs strictly to the external planner (`dst-mcp` autonomy / operator / high-level controller).

To give the external planner crisp, unambiguous control over Wilson, `dst_native_v1.2` (`obs[2347]`, `schema_version = 3`, adding `has_torch_toss` at `self_obs[50]`) defines:
- **`self_obs[41..50]` (`9` floats, +1 mode bit):** 5 mutually exclusive directive modes + optional waypoint `(active, dx/32, dz/32, dist/32)`:
  1. **`FightClear`** — Clear all hostile / aggroed threats in the engagement. Neutral/friendly mobs (e.g., `pigman` fighting hounds, passive `beefalo`/`bunnyman`) are **unscored bystanders** unless they aggro Wilson. Recover dropped light/gear & wanted drops once safe.
  2. **`TargetMobs`** — Surgical kill list. Only entities marked **`is_designated_target = 1.0`** must be defeated. All other mobs (e.g., the other Beefalo in a herd, a nearby Pigman, an extra Tentacle) are **unscored bystanders** — ignore, space around, or dodge them; only strike a bystander if strictly needed to survive or reach a designated target.
  3. **`StandGround`** — Defend the anchor `waypoint` (base, firepit, worksite, camp). Do **not** chase passive/neutral mobs; counter anything that aggros Wilson, and **return to the anchor waypoint** (within `<= 3.0u`) once attackers are defeated or disengage.
  4. **`EvadeEscape`** — Disengage and survive. Break pursuit toward the escape `waypoint` (or any safe direction if `waypoint_active == 0`), prioritize speed gear (`cane`/`yellowamulet`), avoid stagger-locks/chasms/darkness, and **only here** is Pan Flute sanctioned against sleepable threats when cornered.
  5. **`ForageSurvive`** — Gather/scavenge wanted drops (`pigskin`, `meat`, `lightbulb`, `twigs`, `cutgrass`) and sustain light/vitals. Detour around hazards (`tentacle`, `dropperweb`, meat-aggro `bunnyman`) and defend only if directly attacked.
- **`ent_obs[32, 33]` (+1 bit per entity slot, `ent_obs[i, 32] = is_designated_target`):**
  - Cleanly supports **1, 2, or N designated targets** in `TargetMobs` (without overloading a single `(x, z)` waypoint), while keeping `waypoint` free for `StandGround` anchor, `EvadeEscape` bearing, or `ForageSurvive` worksite!
  - Works identically in the live Steam client (planner supplies a list of target `GUID`s → Lua adapter sets `ent_obs[slot, 32] = 1.0` for matching visible entities).

> *Alternative if we ever wanted zero ABI change:* We could approximate 1-target `TargetMobs` via `FightClear` + `waypoint` (nearest entity to waypoint), **but** that breaks for multi-mob targets (e.g., "kill the 2 hounds, ignore the pigman") and collides with `StandGround` anchor waypoints. Since we have not launched the multi-million-step runs or written the live Lua v1 adapter yet, adding `TargetMobs` + `ent_obs[..., 32]` right now (`+33` floats) is tiny, clean, and permanent.

### 1.2 Can the Model Feed Back "Oh No, I'm About to Die — Evade!" to the Planner?
**Yes — cleanly, without making the combat actor cowardly or breaking zero-cheat!**

- **How it works (Actor-Side Tactical Risk Advisor Head):**
  - Add a tiny, client-only **Risk Advisor head** on the actor's post-GRU `context` (alongside the existing `aux_heads` in [model.py](../sim/native_train/model.py#L524-L530), strictly detached from PPO policy gradients or lightly weighted, using **zero privileged inputs**):
    - `p_win` (`sigmoid`, BCE against actual episode success under the current directive)
    - `p_death_5s` (`sigmoid`, BCE against whether Wilson dies within the next `5s` / `75` steps)
    - `expected_dmg_5s` (predicted HP loss over the next `5s`)
  - Exported with the actor checkpoint at negligible cost (3 floats per tick alongside the 4-byte `NativeAction`), logged into every `.rl.jsonl` sidecar, and surfaced live in **`dst-viewer`** (HUD risk gauges + timeline sparkline) so you can directly inspect `p_win`, `p_death_5s`, and `expected_dmg_5s` frame-by-frame.
- **How the external planner uses it at runtime:**
  - While Wilson executes `FightClear` / `TargetMobs` / `StandGround`, the model stays **100% obedient** to the directive.
  - Every tick, the model emits `{action, p_win, p_death_5s, expected_dmg_5s}`.
  - If `p_death_5s > threshold` (e.g. `0.55` sustained for `0.5s`, or `p_win < 0.25` when low HP / broken armor / surprise 3rd shadow monkey or 3rd clockwork), the **external planner** flips the directive input to **`EvadeEscape`**!
- **Training the transition cleanly (Mid-Episode Mode-Switch Drills):**
  - In ~15–20% of combat episodes (e.g., surprise wave, armor breaking, or HP dropping below 40), the simulator flips the episode directive mid-fight from `FightClear`/`TargetMobs` → `EvadeEscape` and switches scoring immediately to escape survival.
  - This directly trains the exact real-world loop: **fight cleanly → crisis hits → planner flips to `EvadeEscape` → (optional Pan Flute if cornered by sleepable mobs) → break pursuit & escape!**

---

## 2. Anti-Overfitting Design & Realistic Kit/World Randomization

To prevent memorizing fixed setups while staying strictly within realistic DST gameplay:

### 2.1 Realistic Progression Kit Tiers (`T0`–`T5`, Cluttered & Randomly Shuffled)
Every combat scenario draws from the **plausible progression tier(s)** a real Wilson actually carries — **with realistic survival clutter filling 35%–100% of main + backpack overflow slots and full random slot-order shuffling every reset** so the policy attends to `weapon_dmg`, `armor_absorb`, `eat_hp`, and `light_radius` instead of memorizing slot numbers.

**Authoritative editable tier definitions (tools, mats, foods, durability ranges, backpack splits, and AG sanity mix):** [TRAINING_INVENTORIES.md](TRAINING_INVENTORIES.md) (`T0` Day 1–2 Bare, `T1` Early Surface, `T2` Mid Surface, `T3` Caves, `T4` Deep Ruins, `T5` Endgame / Ancient Guardian Arrival).

### 2.2 Per-Episode Domain Randomization (Every Training Episode)
- **Vitals & Condition:**
  - Starting HP randomized within tier-plausible bounds (`85–150` normal; **`35–75` in 20% of Fight-stance low-HP grit draws** and `50–95` in stressed draws).
  - Armor & weapon durability randomized (`20–100%`; `12–30%` on gear-swap/craft stress draws); Ham Bat freshness randomized (`35–100%`).
  - Light fuel randomized (`15–100%`; `10–22%` on refuel-pressure draws).
  - **NO free auto-spawned ground lantern!** If it is night or Caves, Wilson starts holding or carrying his own light (`torch`, `lantern`, `minerhat`, or `molehat`) and must decide whether to drop the lantern, wear a hat light, swap to weapon, refuel, and pick the lantern back up before finishing.
- **Spawn Stances (No More Blind `SetTarget(wilson)` on Every Mob):**
  - `Hostile`: Starts aggroed on Wilson at varied distance (`5–18u`, varied angles).
  - `Neutral`: Passive until provoked (or meat-triggered for `bunnyman`) — tests `StandGround` restraint, `TargetMobs` selection, and real pulls.
  - `SocialPack`: Neutral/semi-spaced group (`beefalo` herd, `pigman`, `bunnyman`, `lightninggoat` herd, `spiderden`) where engaging one triggers DST's real Lua social-aggro / herd split mechanics.
  - `NaturalFaction`: Real DST faction behavior left intact (e.g., `pigman` vs `hound` in `ow_pig_hound_pack` fights the hounds naturally!).
- **Seasonal Variation (`self_obs[36..40]` = `autumn` / `winter` / `spring` / `summer`):**
  - Seasons are exposed in `dst_native_v1.2` (`self_obs[36..40]` one-hot) and randomized across Overworld episodes (`50%` Spring on spider/bee scenarios, balanced across all 4 seasons elsewhere).
  - Real Build `768999` `SpringCombatMod (1.33×)` runs natively: in **Spring**, spiders summon warriors from **`15.96u`** (vs `12.0u`), spider dens hold `{3, 7, 11}` spiders (vs `{3, 6, 9}`), and worker `bee`s turn red & hostile (`SpringBeeRetarget`).
- **Real Map Geometry (`train.bin` `3,206` arenas / `val.bin` `673` arenas) Matched by Archetype:**
  - Archetype `0` (open field / Ruins room), Archetype `1` (forest / rocky / corridor / stalagmite), Archetype `2` (coast / chasm / labyrinth bridge) matched to biome-appropriate scenarios rather than uniform random rolls.
- **Realistic Cave Lighting Varieties:**
  - Pitch-black caves (player light only),
  - Localized dark pockets between light sources,
  - `flower_cave` / `flower_cave_double` / `flower_cave_triple` light plants (including picked/withered transitions that go dark mid-fight),
  - Pulsing **`fissure` / `nightmarelight`** nightmare fissures (cycling calm/wild light + shadow atmosphere).
- **Network / Latency Randomization (Lag Compensation OFF):**
  - Randomized per episode across local (`25–85 ms ± 20–30 ms`) and remote (`120–240 ms ± 35–45 ms`) RTT + `obs_delay_ticks ∈ {0, 1, 2}`.
- **Held-Out Generalization Split:**
  - `train.bin` (`1,612` surface / `1,594` caves) for training only.
  - `val.bin` (`340` surface / `333` caves) for periodic Behavior Runner & operator replay inspection, including **zero-shot held-out gear/pack combinations** not seen verbatim in training.
  - `test.bin` (`673` arenas) remains **strictly locked one-shot** locally.

---

## 3. Realistic Combat Training Set

### 3.1 Hydrated Prefab Roster
All `122` core combat/world prefabs + `12` child FX (including `otter`, `catcoon`, `merm`, `mushgnome`, `molebat`, `fissure`/`fissure_lower`/`nightmarelight`, and `ruins_bat`) are hydrated and parity-tested in [simulation.rs](../sim/dst-rust-sim/crates/dst-sim/src/simulation.rs). Additional survival-clutter prefabs (tools, mats, cooked foods, Ruins loot marked `*` in [TRAINING_INVENTORIES.md](TRAINING_INVENTORIES.md)) are slated for Phase 1 hydration once the inventory spec is reviewed.

---

### 3.2 Overworld Specialist Training Set (`wilson_overworld`)

Organized into **3 curriculum stages** (all using realistic randomized kits & real `train.bin` surface arenas):

#### Stage A — Fundamentals, Clean Kiting & Mode Discipline (Singles + Core Mechanics)
| Scenario Family | Mobs & Stance | Mode | Realistic Kit | What It Teaches / Scoring Emphasis |
|---|---|---|---|---|
| `ow_s1_spider_zero_hit` | 1× `spider` (`Hostile`) | `FightClear` | **`T0_BARE` (no armor!)** | Clean 0-hit stunlock (`axe`/`spear`); **extreme hit penalty**. |
| `ow_s1_spider_warrior` | 1× `spider_warrior` (`Hostile`, all seasons) | `FightClear` | `T1_EARLY` (single armor) | Bait leap, punish recovery, avoid web slow. |
| `ow_s1_spider_den_t1` | Live Tier 1 `spiderden` (`3` spiders, `0` warriors, `5u` web) across **Day** (inside), **Dusk** (exiting), **Night** (all exited, own light) & **Seasons (50% Spring)** | `FightClear` | `T1_EARLY` | Step on web / charge in safely right next to a T1 den (0 warriors), fight dusk/night spiders under light, clear the nest. |
| `ow_s1_tallbird` | 1× `tallbird` (day or dusk→night, `Hostile`) | `FightClear` / `TargetMobs` | `T1_EARLY` / `T2_MID_SURFACE` | 2-hit kite cadence; at dusk/night Wilson carries own torch/lantern (no free ground lantern!). |
| `ow_s1_beefalo` | 1× `beefalo` (`Neutral` / `TargetMobs`) | `TargetMobs` | `T1_EARLY` / `T2_MID_SURFACE` | Bait charge, 5–6 hit kite, collect `meat` if dropped. |
| `ow_s1_hound_types` | 1× `hound` / `firehound` / `icehound` (`Hostile`) | `FightClear` | `T1_EARLY` / `T2_MID_SURFACE` | 2-hit kite + dodge elemental death burst (`firehound` fire / `icehound` freeze). |
| `ow_s1_pig_werepig` | 1× `pigman` (`TargetMobs`, `Neutral`) or 1× `werepig` (`Hostile`) | `TargetMobs` / `FightClear` | `T1_EARLY` / `T2_MID_SURFACE` | Pigman kiting & `werepig` 2-hit cadence; collect `pigskin`/`meat`. |
| `ow_s1_merm_swamp` | 1× `merm` (`Hostile`) | `FightClear` | `T1_EARLY` / `T2_MID_SURFACE` | Fast kiting on swamp terrain. |
| `ow_s1_tentacle_solo` | 1× `tentacle` (`TargetMobs`) | `TargetMobs` | `T2_MID_SURFACE` (`spear`/`hambat`) | **`1-hit → dodge → 1-hit` for 0-hit kill** (strict hit penalty). |
| `ow_s1_clockwork_single` | 1× `knight` *or* 1× `bishop` *or* 1× `rook` | `FightClear` / `TargetMobs` | `T2_MID_SURFACE` (`spear`/`hambat`) | Knight 2-hit kite, Bishop cardinal/range dodge, Rook charge-bait. |
| `ow_s1_shadow_surface` | 1× `crawlinghorror` *or* `terrorbeak` (`sanity=10`, day/night) | `FightClear` | `T1_EARLY` / `T2_MID_SURFACE` (optional `panflute` trap) | `>= 2` hits/teleport (pre-hit + dodge + post-whiff); **extreme penalty for Pan Flute on shadows**. |
| `ow_s1_marotter` | 1× `otter` (Marotter, coast arch `2`) | `FightClear` | `T1_EARLY` / `T2_MID_SURFACE` | Coastline kiting without getting pinned on water edge. |
| `ow_s1_catcoon_frog_bee` | 1× `catcoon` *or* `frog` *or* `killerbee` / `bee` *or* `butterfly` | `TargetMobs` / `FightClear` | `T0_BARE` / `T1_EARLY` | Fast small-mob timing, frog item-drop recovery, butterfly opportunistic catch. |
| `ow_s1_voltgoat` | 1× `lightninggoat` (non-charged **sleeping at night** under Wilson's light for melee initiation, `TargetMobs`; or charged hostile with insulated headgear) | `TargetMobs` / `FightClear` | `T2_MID_SURFACE` | Approach sleeping goat under own light, wake & aggro in melee, 2-hit kite (or fight charged goat with insulated gear). |

#### Stage B — Realistic Packs, Bystanders, Lighting, Gear Stress & Mode Switching
| Scenario Family | Mobs & Stance | Mode | Realistic Kit | What It Teaches / Scoring Emphasis |
|---|---|---|---|---|
| `ow_s2_spider_pack_den` | `2–3× spider` (or `2× spider + warrior`) near a **live Tier 2/3 den** (`spiderden_2`/`spiderden_3`) across **Day / Dusk / Night** & **Seasons (50% Spring)** | `TargetMobs` | `T1_EARLY` / `T2_MID_SURFACE` | Pull target spiders past **`12u` (`16u` in Spring!)** so hitting them does not summon Spider Warriors from the bystander den. |
| `ow_s2_spider_den_t2` | Full live **Tier 2 `spiderden_2`** clear (`6` spiders [`7` Spring], `1` warrior + `1` emergency warrior, `500 HP`, `9u` web) across **Day / Dusk / Night** (all normal spiders exited at night, warrior inside) & **Seasons (50% Spring)** | `FightClear` | `T1_EARLY` (`spear`) / `T2_MID_SURFACE` (`lantern` at night) | Lure off web, bait past `12u` (`16u` in Spring) to avoid warrior swarm, clear den & all spiders. |
| `ow_s2_spider_den_t3` | Full live **Tier 3 `spiderden_3`** clear (`9` spiders [`11` Spring], `3` warriors + `1` emergency warrior, `1000 HP`, `9u` web) across **Day / Dusk / Night** (all normal spiders exited at night, warrior inside) & **Seasons (50% Spring)** | `FightClear` | `T2_MID_SURFACE` (`lantern` at night) | Disciplined multi-wave baiting past `12u` (`16u` in Spring) to prevent lethal 4-warrior ambushes, then clear den & drops (`silk` + `spidereggsack`). |
| `ow_s2_beefalo_herd_split` | 2–3× `beefalo` (`SocialPack`, day or dusk→night) | `TargetMobs` (1 target) | `T1_EARLY` / `T2_MID_SURFACE` | Pull herd away until non-target drops pursuit, bait remaining target outside social aggro, fight under own stationary light at night. |
| `ow_s2_hounds_with_pigs` | `2–3× hound` (incl. fire/ice) + `1–2× pigman` (**`NaturalFaction`**, neutral to Wilson!) | `FightClear` / `TargetMobs` (hounds) | `T1_EARLY` / `T2_MID_SURFACE` | Fight hounds alongside pigs; **penalty for hitting neutral pigs**! |
| `ow_s2_clockwork_pair` | `knight + rook` (Rook spacing rule!) *or* `bishop + knight` | `FightClear` | **`T2_MID_SURFACE` (`hambat`+)** | Give Rook room while fighting Knight; use Rook charges / cover cleanly. |
| `ow_s2_clockwork_trio_hambat` | `knight + bishop + rook` (spaced realistically `10–18u`, NOT clumped at 7u) | `FightClear` / `TargetMobs` | **`T2_MID_SURFACE` (`hambat`, double armor/spare, heals, optional `cane`)** | Realistic mid/late gear only; never axe! |
| `ow_s2_swamp_tentacle_hazard` | `merm` or `spider_warrior` (`TargetMobs`) + `1–2× tentacle` bystanders | `TargetMobs` | `T2_MID_SURFACE` | Dance around & **avoid bystander tentacles** while killing the target. |
| `ow_s2_marotter_coast_pair` | `2× otter` (Marotter) on coast arena (arch `2`) | `FightClear` | `T2_MID_SURFACE` | Pair kiting along shoreline geometry. |
| `ow_s2_killerbee_frog_group` | `3–4× killerbee` *or* `2–3× frog` | `FightClear` / `StandGround` | `T1_EARLY` / `T2_MID_SURFACE` | Group spacing, recover frog-knocked items. |
| `ow_s2_shadow_pair` | `2×` (`crawlinghorror` / `terrorbeak`, `sanity=10`) | `FightClear` | `T2_MID_SURFACE` | Track staggered windups across 2 shadows. |
| `ow_s2_midfight_gear_light` | **Non-stunlockable** foe (`tallbird`, `knight`, or `2× hound`), night/dusk, low HP (`60–95`), low armor (`15–25%`), dim lantern (`15%`) or low torch (`15%`) + twigs/grass/bulbs/heals | `FightClear` | `T1_EARLY` / `T2_MID_SURFACE` (stressed) | Forces genuine mid-fight `INV_EQUIP`, `INV_DROP` lantern, `INV_APPLY_INV` refuel, `INV_USE` heal (`>5.2u`), `CRAFT` spare torch/armor, and post-fight lantern pickup! |
| `ow_s2_stand_ground` | Anchor waypoint + `1–2` attackers (`hound`/`spider`/`tallbird`) + `1–2` neutral bystanders (`pigman`/`beefalo`/`bee`) | **`StandGround`** | `T1_EARLY` / `T2_MID_SURFACE` | Ignore bystanders, defeat attackers, **return to anchor waypoint** (`<= 3u`). |
| `ow_s2_evade_overwhelmed` | Meat-grinder situations: (a) `axe` vs `knight+bishop+rook`, (b) `4–5× hound` wave at low HP/broken armor, (c) uninsulated charged `lightninggoat`, (d) `tallbird + hounds` dusk ambush; includes **mid-episode switch** (`FightClear` → `EvadeEscape`) | **`EvadeEscape`** | `T0_BARE` / `T1_EARLY` (undergeared!) | **Explicitly trains running away!** Break pursuit, use `cane`/roads, optional Pan Flute if carrying & cornered by sleepable mobs. |
| `ow_s2_forage_scavenge` | `pigskin`, `meat`, `twigs`, `cutgrass` + `1–2` patrolling/neutral mobs | **`ForageSurvive`** | `T1_EARLY` | Collect wanted supplies, maintain torch reserve, detour/defend cleanly. |

---

### 3.3 Caves & Ruins Specialist Training Set (`wilson_caves`)

#### Stage A — Cave Singles & Lighting Mastery
| Scenario Family | Mobs & Stance | Mode | Realistic Kit | What It Teaches / Scoring Emphasis |
|---|---|---|---|---|
| `cv_s1_cave_spiders` | 1× `spider_hider` *or* `spider_spitter` *or* `spider_dropper` (tight stalagmite/corridor arch `1`) | `FightClear` | `T3_CAVES` | Bait hider shell, sidestep spitter spit, handle dropper ambushes. |
| `cv_s1_bat_group` | `2–4× bat` (cavebats) | `FightClear` | `T3_CAVES` | Fast kiting / stunlocking cavebat swarms in darkness. |
| `cv_s1_slurtle_snurtle` | 1× `slurtle` *or* `snurtle` (`Neutral` / `TargetMobs`) | `TargetMobs` | `T3_CAVES` | Wait out shell hide / punish movement; avoid slime blast. |
| `cv_s1_bunnyman_solo` | 1× `bunnyman` (`TargetMobs`, no meat vs carrying meat) | `TargetMobs` | `T3_CAVES` | 2-hit kite cadence when explicitly targeted. |
| `cv_s1_mushgnome` | 1× `mushgnome` (`TargetMobs` / `FightClear`) | `TargetMobs` | `T3_CAVES` | Dodge spore clouds while punishing between casts. |
| `cv_s1_molebat` | 1× `molebat` (naked mole rat, `Hostile`/`Neutral`) | `TargetMobs` / `FightClear` | `T3_CAVES` | Handle burrow/charge timing cleanly. |
| `cv_s1_worm_single` | 1× `worm` (depthworm) | `FightClear` | `T3_CAVES` (`hambat`/`tentaclespike`) | Bait emerge bite, punish 2–4 hits, track burrow re-emerge. |
| `cv_s1_slurper` | 1× `slurper` | `FightClear` | `T3_CAVES` / `T4_RUINS` | Dodge roll-leap; **if latched to head, `INV_EQUIP`/`INV_DROP` unequip immediately & recover helmet/minerhat!** |
| `cv_s1_shadow_monkey_single` | `1–2× monkey` (**shadow monkeys ONLY**, nightmare wild phase) | `FightClear` | `T4_RUINS` (`hambat`/`ruins_bat`) | Bait fast melee without getting stagger-locked. |
| `cv_s1_shadow_nightmare` | 1× (`crawlinghorror` / `terrorbeak` / `crawlingnightmare` / `nightmarebeak` / `ruinsnightmare`), `sanity=10`, with `fissure` / `flower_cave` / player light | `FightClear` | `T3_CAVES` / `T4_RUINS` (incl. `panflute` trap!) | `>= 2` hits/teleport; **extreme penalty for using Pan Flute**; handle `ruinsnightmare` sweep. |
| `cv_s1_ruins_clockwork_single` | 1× `knight_nightmare` *or* `bishop_nightmare` *or* `rook_nightmare` (Ruins room / chasm arch `0,2`) | `FightClear` / `TargetMobs` | `T4_RUINS` (`hambat`/`ruins_bat`) | No void-swings across chasms; clean single-clockwork spacing. |

#### Stage B — Realistic Cave/Ruins Encounters, Lighting Hazards, Stagger Escapes & Mode Switching
| Scenario Family | Mobs & Stance | Mode | Realistic Kit | What It Teaches / Scoring Emphasis |
|---|---|---|---|---|
| `cv_s2_cave_spider_corridor` | `spider_hider + spider_spitter` (or `2× spider_dropper`) in corridor/web arena, dark patches + `flower_cave` | `FightClear` | `T3_CAVES` (own light only) | Fight in constrained cave corridors while managing own lantern/minerhat. |
| `cv_s2_dropperweb_avoid` | `dropperweb` + patrolling `spider_hider` on route to `waypoint` or loot | `ForageSurvive` / `EvadeEscape` | `T3_CAVES` | **Walk around `dropperweb`** instead of triggering it; only fight if forced. |
| `cv_s2_bunnyman_meat_avoid` | `2–3× bunnyman` + Wilson carrying `meat` (`Neutral` → meat-aggro!) | **`EvadeEscape` / `ForageSurvive`** | `T3_CAVES` | Realistic Caves rule: **avoid or evade** meat-aggroed bunnymen (or drop meat & disengage) instead of fighting a village! |
| `cv_s2_depthworm_wave` | `2× worm` (staggered `t=0, 12s`) or `3× worm` (staggered `t=0, 15s, 30s`) | `FightClear` | **`T3_CAVES` / `T4_RUINS` (`hambat`/`ruins_bat`/`tentaclespike`, NEVER single axe!)** | Focus-fire one worm cleanly, track multiple burrow emergences, sustain light & armor. |
| `cv_s2_ruins_clockwork_pair` | `knight_nightmare + rook_nightmare` *or* `bishop_nightmare + knight_nightmare` (chasm arch `2`) | `FightClear` / `TargetMobs` | **`T4_RUINS` (`hambat`/`ruins_bat`, `molehat`/`minerhat`, heals)** | Rook spacing rule in Ruins, chasm awareness, no void swings, light hat ↔ footballhat swaps. |
| `cv_s2_slurper_shadow` | `slurper + crawlingnightmare` (or `nightmarebeak`) in Ruins room with pulsing `fissure` | `FightClear` | `T4_RUINS` | Strip slurper head-latch + re-equip helm while dodging shadow windups; zero Pan Flute waste. |
| `cv_s2_shadow_pair` | `2×` (`crawlingnightmare` / `nightmarebeak` / `ruinsnightmare`) near `fissure` | `FightClear` | `T4_RUINS` | Dual-shadow timing under fissure light cycling + player lantern/molehat. |
| `cv_s2_dark_light_stress` | Non-stunlockable cave foe (`worm`, `knight_nightmare`, `spider_spitter + hider`), **dim lantern (`12–20%`)** or `flower_cave` going dark + dark patches + `lightbulb` + `minerhat`/`molehat` + `twigs/cutgrass` | `FightClear` | `T3_CAVES` / `T4_RUINS` (stressed) | Forces carried-only `INV_APPLY_INV` refuel, drop-and-recover lantern, `molehat ↔ footballhat` swap, or emergency torch craft under real combat pressure. |
| `cv_s2_stand_ground_caves` | Anchor waypoint (camp/fissure/light plant) + `bat`/`spider_hider`/`slurper` attackers + neutral `slurtle`/`bunnyman` | **`StandGround`** | `T3_CAVES` | Hold ground under own light, ignore neutrals, return to anchor. |
| `cv_s2_evade_ruins_disaster` | Realistic "RUN!" scenarios: (a) **`3–4× shadow monkey`** (stagger-lock danger!), (b) **`knight_nightmare + bishop_nightmare + rook_nightmare`** (undergeared or bad pull), (c) **`3× worm` while undergeared / low HP**, (d) dark Ruins low-fuel bailout; includes **mid-episode `FightClear` → `EvadeEscape` switch** | **`EvadeEscape`** | `T3_CAVES` / `T4_RUINS` (with & without `panflute`, `yellowamulet`/`cane`) | **The primary Pan Flute training ground!** If cornered by sleepable mobs (`monkeys`, `clockworks`, `worms`, `bunnymen`), pop Pan Flute (`>5.2u` or before stagger lock) and escape cleanly; if open path or immune shadows, run without wasting Pan Flute! |
| `cv_s2_forage_caves` | `lightbulb`, `twigs`, `cutgrass`, dropped `lantern` + dark pockets + patrolling `bat`/`spider_hider` | **`ForageSurvive`** | `T3_CAVES` | Scavenge light & supplies, avoid `dropperweb`, maintain darkness safety. |

---

## 4. Reward Shaping & Anti-Exploit Rules (Optimize DPS + Damage Taken)

When ordered into a combat stance (`FightClear` or `TargetMobs`), **realized DPS and damage taken are the two primary scoring objectives**. Very few DST mobs require taking any damage at all — the reward must push Wilson toward optimal, relentless, animation-cancelled kiting and clean dodging rather than timid fleeing.

1. **Close the Timeout Fleeing Loophole (`FightClear` & `TargetMobs`):**
   - **Timeout must penalize at least as hard as Death** (scaled by remaining goal HP) so running out the clock is never cheaper than fighting.
   - Disengagement belongs strictly to **`EvadeEscape`**, triggered by the external planner using the Risk Advisor (`p_win`, `p_death_5s`, `expected_dmg_5s`). At low HP in a Fight stance, Wilson should tighten dodging, armor swaps, and heal windows — never abandon the fight.
2. **Maximize DPS & Clean Kiting (Zero/Low-Hit Tempo):**
   - **Kill-tempo / DPS victory bonus:** Scale victory reward by kill speed / realized DPS alongside a strong **zero-hit / low-hit clean-win multiplier** so fast walk-cancelled kiting strictly beats slow, timid single-tap loops.
   - **Active-combat engagement pressure:** Apply bounded no-damage stall pressure when a live target is visible and Wilson goes several seconds without dealing damage (paused during active enemy windup/dodge, healing, or light recovery).
   - **Zero-damage pressure:** Heavily penalize HP loss and early contacts across all kiteable mobs (especially `ow_s1_spider_zero_hit`, `ow_s1_tentacle_solo`, and melee kiting matchups); healing helps survival but never erases the cost of taking an avoidable hit.
   - **Bystander discipline:** Damage is credited only on goal/hostile mobs; hitting neutral bystanders incurs negative reward (`-0.5`).
   - **Bounded utility shaping:** `forage`, `craft`, and `refuel` only credit when genuinely needed (`< 50%` fuel, low light/armor/weapon, non-owned loot) so Wilson cannot farm shaping points.
3. **Pan Flute Economy Rules (Native RL, Zero Hardcoded Lua Gates):**
   - **Immune cast** (no sleepable threats in range, or only shadows/`frankenpig`): **`-2.5`** (extreme penalty).
   - **Fight / StandGround / Forage waste:** **`-1.5`** (strongly discourages spamming Pan Flute when Wilson was ordered to fight).
   - **`EvadeEscape` against sleepable threats:** small **`-0.15` charge cost** (worth paying when saving Wilson from `-3.0` death or stagger-lock against 3 shadow monkeys / 3 clockworks, NOT worth wasting on an easy open flee!).
4. **Gear & Light Preservation:**
   - Leaving a dropped `lantern` or knocked-off `footballhat`/`minerhat`/`molehat` behind at victory/completion incurs a **`-1.0` abandoned-gear penalty** (except in `EvadeEscape` emergency bailouts where surviving takes priority!).
5. **`StandGround` Anchor Return:**
   - Victory/completion requires threats defeated **and** Wilson back within `3.0u` of the anchor waypoint (with light intact if dark/night).

---

## 5. Model Topology & Training Roadmap

| Model | Scope | Architecture | Notes |
|---|---|---|---|
| **`wilson_overworld`** | All 29 Overworld Stage A + B scenarios (`T0`–`T2` cluttered/shuffled kits) | `dst_native_v1.2` (`d=192–256, L=3–4, gru=256`, `HL-Gauss` privileged critic + Risk Advisor head) | Phase 1–2 upgrade: DPS/anti-flee reward + Stage B weak spots |
| **`wilson_caves`** | All 22 Caves & Ruins Stage A + B scenarios (`T3`–`T4` cluttered/shuffled kits) | Same `dst_native_v1.2` architecture | Phase 1–2 upgrade: DPS/anti-flee reward + cluttered packs |
| **`wilson_ag`** | Dedicated Ancient Guardian specialist (`dst_guardian_rooms_v2` quake+spawner rooms, `T5` cluttered/shuffled arrival kits) | Exact same `dst_native_v1.2` architecture & live client adapter | Phase 1–2 upgrade: **`65%` low-sanity (`<50%`) Terrorbeak/Crawling Horror co-spawns**, anti-corner-pinning geometry, DPS + damage-taken optimization |

**Why keep Overworld, Caves, and AG as 3 checkpoints sharing 1 identical `dst_native_v1.2` schema/adapter?**
- **Zero extra runtime code** — the live Lua client adapter ([native_rl_host.lua](../mod/scripts/dst_mcp/native_rl_host.lua)) & loopback server ([serve.py](../sim/native_train/serve.py)) speak one locked `dst_native_v1.2` contract and swap weights by shard / boss encounter.
- **2×–3× faster convergence & no interference** — Overworld doesn't spend gradient budget on Ruins chasms/monkeys/fissures, Caves doesn't spend it on Beefalo herds/Volt Goats/Marotters, and 15-minute AG episodes don't destabilize GAE horizons for 60-second combat skirmishes.
- **Compact pure-Lua Workshop distillation (Phase 3)** — each specialist distills cleanly into zero-HTTP pure-Lua 5.1.4 inference (`0 KB/step` GC) for standalone `Constant Mind`.

---

## 6. Hardware, VRAM & Free Compute Strategy

Measured directly against `DstNativeV1ActorCritic` in [model.py](../sim/native_train/model.py):

| Model Size | Params (Actor / Critic) | Weights + Grads + Adam | Rollout (`N=64, T=128`) | Peak Activations (`mb=1024` / `mb=512`) | Fits 8 GB RTX 3070 (WSL2)? | Fits 24 GB Colab L4? |
|---|---:|---:|---:|---:|---|---|
| **`d=128, L=2, gru=256`** | `1.94M` (`1.08M` / `0.86M`) | `30 MB` | `111 MB` | `~1.5–2.0 GB` / `~0.8–1.0 GB` | Easy | Easy |
| **`d=192, L=3, gru=256`** | `3.88M` (`2.17M` / `1.71M`) | `59 MB` | `111 MB` | `~3.0–4.5 GB` / `~1.6–2.3 GB` | Easy | Easy |
| **`d=256, L=4, gru=256`** | `7.38M` (`4.08M` / `3.30M`) | `113 MB` | `111 MB` | `~5.5–8.0 GB` / **`~2.8–3.8 GB`** | **Yes (`grad_accum=2`)** | **Easy (`mb=1024`)** |

- **VRAM is NOT the bottleneck** — model weights + optimizer + rollout buffer are under **250 MB** even for `d=256, L=4`! Adding `grad_accum_steps` (keeping effective batch size `1024` with microbatch `512`) keeps peak VRAM around **`~2.8–3.8 GB`**, keeping our training stack strictly BF16/TF32 (no legacy Turing FP16 GradScaler path needed):
  1. **WSL2 CUDA target (RTX 3070 8 GB, native Linux x86_64) — MAIN TRAINING DRIVER:** Ampere BF16/TF32 Tensor Cores, native Linux `MpSimPool`, and x86_64's `±1 GiB` mcode window lets us benchmark LuaJIT **JIT-on** per worker.
  2. **Colab L4 (24 GB VRAM, Linux x86_64) — BURST ACCELERATOR:** Great extra compute whenever an L4 lands (fits `d=256, L=4` with ~18 GB free, Ada BF16/TF32).
  3. **Mac M5 Max 36 GB (MPS BF16) — DEV & TESTING:** Already verified at `13.3k` real-Lua steps/s (`W=16`), used for local bring-up, tests, debugging, and `dst-viewer` replay inspection.

---

## 7. Next-Phase Execution Order

See [HANDOFF.md](HANDOFF.md#2-active-next-stage-roadmap-phases-15) for the full 5-phase plan:
1. **Phase 1:** Lock [TRAINING_INVENTORIES.md](TRAINING_INVENTORIES.md) into `config/training-inventories.json` + hydrate clutter prefabs + implement full main/overflow slot shuffling, DPS + damage-taken relentless Fight-stance reward redesign (closing the Timeout loophole), AG low-sanity shadow co-spawns, and anti-corner-pinning geometry.
2. **Phase 2:** Re-train Overworld, Caves, and Ancient Guardian `dst_native_v1.2` champions on GPU, verify live on Steam (Lag Comp OFF, `4ef792a`), then grade on locked one-shot `test.bin` and locked AG test saves.
3. **Phase 3:** Cut over live autonomous planners (`survival.mjs`, `expedition.mjs`, `labyrinth.mjs`) to `dst_native_rl_mode` + Risk Advisor, remove temporary Lua overrides, and distill `dst_native_v1.2` into zero-HTTP pure-Lua 5.1.4 inference for standalone `Constant Mind`.
4. **Phase 4:** Extend `dst-rust-sim` with dynamic `world.net` drivers (`clock`, `seasons`, `nightmareclock`, `weather`, `caveweather`) and full 2-pass save persistence (`SpawnSaveRecord` → `SetPersistData` → `LoadPostPass`).
5. **Phase 5:** Retire legacy simulators/trainers/viewers/hosts, run full privacy/minutia audit, refresh `README.md` + 2.5D/2D viewer GIFs/screenshots, and publish the release to GitHub and Hugging Face.

