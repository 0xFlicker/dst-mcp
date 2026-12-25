# DST General RL Combat Ontology & Master Interface Contract (`combat_v1`)

> **Status:** **FROZEN MASTER CONTRACT (`combat_v1`)** — Single source of truth for:
> - Rust 30 Hz headless simulator (`sim/dst-combat-sim`)
> - Python RL training, eval & loopback inference server (`sim/combat_train`, `npm run combat:serve`, `http://127.0.0.1:8769`)
> - Local HTML5 Canvas visual replay verifier (`sim/combat_viewer`)
> - Steam DST client adapter & MCP bridge (`mod/modmain.lua`, `src/{tools,bridge,survival,tasks}.mjs`)
>
> **Provenance & Clean-Room Verification:**
> Synthesized and independently audited in memory against locally installed **Don't Starve Together Build `768999`** (`version.txt`, `data/databundles/scripts.zip`, `data/anim/*.zip`) plus the three source ontologies ([COMBAT_ONTOLOGY_OVERWORLD.md](COMBAT_ONTOLOGY_OVERWORLD.md), [COMBAT_ONTOLOGY_CAVES.md](COMBAT_ONTOLOGY_CAVES.md), [COMBAT_ONTOLOGY_WILSON_MCP.md](COMBAT_ONTOLOGY_WILSON_MCP.md)) and the arena bank builder ([extract_arenas.py](../sim/combat_train/extract_arenas.py)). **Verified clean-room:** zero Klei Lua code is copied anywhere in `docs/COMBAT_ONTOLOGY*.md` or the repository; all citations reference internal `scripts.zip` `file:line` paths only.
>
> **Locked Deployment Boundaries:**
> - **Ancient Guardian (`minotaur`) Exclusion:** Remains on its dedicated specialist server (`http://127.0.0.1:8767/act`, `dst_rl_policy`). Never routed to `combat_v1` (`8769`).
> - **Lag Compensation OFF:** Both simulator and live Steam deployment run strictly with Lag Compensation OFF (`150–220 ms` RTT in evaluation, `120–260 ms` randomized + jitter in training).
> - **Coexistence & Deletion Gate:** [combat.lua](../mod/scripts/dst_mcp/combat.lua) stays intact behind `combat_backend` (`"legacy"` vs `"rl"`) for live A/B trials and is deleted only after `combat_v1` clears all live acceptance bars.
> - **100% Client-Visible Boundary:** Every float in `obs[840]` and every bit in `move_mask[17]` / `verb_mask[40]` is strictly derivable from live Steam client replicas/transform/animstate/inventory. **ZERO hidden mob HP, ZERO server cooldowns, ZERO hidden shell/cancel counters, ZERO server RNG.**

---

## Quick-Reference Frozen Constants (`combat_v1`)

| Contract Parameter | Frozen Value | Notes |
|---|---:|---|
| `OBS_SCHEMA_VERSION` | `"combat_v1"` | Verified on C-ABI, checkpoint load, and `GET /health` |
| `SIM_TICK_HZ` / `POLICY_HZ` | `30 Hz` / `10 Hz` | `TICKS_PER_STEP = 3` (`0.100 s/step`, `FRAMES = 1/30 s`) |
| `SELF_DIM` | `60` | Offsets `0..60` (ego Wilson vitals, kit, moisture, chill, meat) |
| `GOAL_DIM` | `12` | Offsets `60..72` (4 goal modes, flee bearing, permissions, budget) |
| `MAX_MOBS` × `MOB_FEAT_DIM` | `16` × `32` = `512` | Offsets `72..584` (Entity-Attention & pointer targets, `32.0 u` range) |
| `MAX_HAZARDS` × `HAZARD_FEAT_DIM` | `12` × `16` = `192` | Offsets `584..776` (FX, projectiles, fires, lights, webs, gear, obs) |
| `NUM_RAYS` × `RAY_FEAT_DIM` | `16` × `4` = `64` | Offsets `776..840` (`proj > 0` ground/obs, web, light, road) |
| **`OBS_DIM`** | **`840` `f32`** | **`3,360` bytes/env** (32-byte AVX2 aligned; `105 × 32 B`) |
| `NUM_SPECIES` | **`40`** (`0..=39`) | Distinct IDs for surface vs nightmare, normal vs franken/beardlord, sanity vs fissure |
| `NUM_UNIFIED_ANIMS` | **`10`** (`0..=9`) | Monotonic `state_elapsed` across pre/loop/hit/stun sub-clips |
| `NUM_HAZARD_KINDS` | **`18`** (`0..=17`) | Covers all projectiles, bishop FX, rook lane, fire, lights, webs, gear, barriers |
| `NUM_GOAL_MODES` | **`4`** (`0..=3`) | `0:ENGAGE_TARGET`, `1:CLEAR_HOSTILES`, `2:DEFEND_ONLY`, `3:EVADE_AND_ESCAPE` |
| `MOVE_ACTIONS` | **`17`** (`0..=16`) | `0 = STOP`, `1..=16` = 16 compass unit vectors aligned 1:1 with `rays_16` |
| `UTILITY_VERBS` + `POINTER_ATTACK_VERBS` | `24` + `16` = **`40`** | `VERB_ACTIONS = 40`; `ATTACK(slot_k)` at indices **`24..=39`** |
| `ARENA_FORMAT` | **`DSTCA001` v1** | `4,552` split-disjoint arenas (`3,206` train / `673` val / `673` test) |
| `INFERENCE_ENDPOINT` | `http://127.0.0.1:8769` | Loopback-only (`Host` validated, `Origin` rejected `403`) |

---

## 1. Cross-Doc Discrepancy Reconciliation & Sim-to-Real Surprises (DST Build `768999`)

Independent in-memory audit of `version.txt`, `scripts.zip`, and `data/anim/*.zip` resolved all cross-document discrepancies between the three source reports. **Where any source report disagrees with this table, this table is authoritative:**

| # | Discrepancy / Claim | Source Doc Disagreement | Verified DST Build `768999` Ground Truth (`scripts.zip` / `anim/*.zip`) | Action Required in `combat_v1` |
|---|---|---|---|---|
| 1 | **`frankenpig` Pan Flute immunity** | `WILSON_MCP` listed `frankenpig` as susceptible (`res=3`); `OVERWORLD` flagged immune | `scripts/prefabs/pigman.lua:643` sets `sleeper:SetResistance(math.huge)` while keeping the `"sleeper"` entity tag (`pigman` + `"monster"` tag). `10 > math.huge` is `false` -> **100% Pan Flute IMMUNE** (same trap as seasonal `vampire_bunny`, `bunnyman.lua:444`). | `verb_mask[PLAY_PANFLUTE]` MUST check explicit species susceptibility table, NEVER `HasTag("sleeper")` alone. |
| 2 | **Pan Flute `diminishingreturns`** | `WILSON_MCP` applied `max(0.2, 1 - 0.1*extraresist)` generally; `OVERWORLD` noted none of its mobs enable it | Audited all `scripts/prefabs/*.lua`: **ZERO** mobs in our 39-species general combat roster enable `sleeper.diminishingreturns` (only bosses such as `dragonfly`, `beequeen`, `klaus`, `antlion`, `toadstool`, `eyeofterror`, `bat_boss`, `daywalker2` do). | Every Pan Flute cast on a susceptible general combat mob yields the full **`20.0 s`** sleep before the first wake test. |
| 3 | **Installed DST build version** | `WILSON_MCP` & `extract_arenas.py` cited `768736`; `CAVES` cited `768999` | `version.txt` is **`768999`** (all physics/prefab radii in `extract_arenas.py` remain unchanged in `768999`). | Pin contract provenance to DST Build **`768999`**. |
| 4 | **`bunnyman` `"hit"` & `doattack` cancel + eggs** | `CAVES` claimed `doattack` interrupts `hit` and hesitated on eggs | `scripts/stategraphs/SGbunnyman.lua:254-256` sets `hit` (`10f`) `tags = { "busy" }` ONLY (NO `"hit"` state tag!). Thus `doattack` (`:26-27`, `not busy or (hit and not electrocute)`) **cannot** cancel `hit`. Also verified `walk_pre/pst = 4f/4f`, `sleep = 20f/61f/32f`, `death = 31f`; `egg` & `tallbirdegg` BOTH have `FOODTYPE.MEAT` -> trigger `8 u` meat aggro. | Model `bunnyman` `hit` as full `10f` busy lock; include `egg`/`tallbirdegg` in `carrying_meat`. |
| 5 | **`rook` `"hit"` frames & `run` hit recovery** | `CAVES` listed `hit = 17f` (`busy` off F11) and `2.0s` hit recovery in `run` | `scripts/stategraphs/SGrook.lua:214, 461-490` & `rook.zip`: `hit` is **`11f`** (`0.367 s`), `"busy"` clears at **F7** (`0.233 s`, checking `CanQuickStartRun`), `taunt = 40f`, `death = 18f`, `sleep = 16f/54f/21f`. `ROOK_RUN_HIT_RECOVERY` is commented out at `:214` — melee uses `OnAttacked(nil, math.huge)` with `caninterrupt` gated strictly by `runcancels < 3`. | Implement exact `11f` / F7 `hit` and `MAX_RUN_CANCELS = 3` in `sim/dst-combat-sim`. |
| 6 | **`worm` `"attack"` state tags & `death` frames** | `CAVES` listed `{attack, busy, nohit}` and `death = 33f` | `scripts/stategraphs/SGworm.lua:280` & `worm.zip`: `attack` (`64f`, impact F25) has tags **`{attack, nohit}` ONLY (NO `"busy"` tag!)**. `death = 48f`. | On client, `HasTag("attack") == true` while `HasTag("busy") == false` during worm bite. |
| 7 | **Cave spider & misc `anim.bin` lengths** | `CAVES` listed `walk 7/16/7`, `sleep 11/26/11`, `death 25` for cave spiders; `OVERWORLD` listed `6/17/7`, `34/57/25`, `27` | Verified directly from `ds_spider_basic.zip`, `ds_spider_caves.zip`, `ds_spider2_caves.zip`: ALL spider banks share `walk_pre/loop/pst = 6f/17f/7f` and `sleep_pre/loop/pst = 34f/57f/25f`; `death = 27f` (`spider`/`warrior`/`dropper`) and **`36f`** (`hider`/`spitter`). Also verified: `slurtle` `shield` tags `{busy, hiding, shield, noknockback}` (replicates `"hiding"` + `"shell"`), `shield_end` `{busy}`, `walk_pre/pst = 1f/5f`; `ruinsnightmare` `taunt = 46f`; `slurper` `headslurpmiss` `{attack, busy}`, `roll_pst = 7f`, `sleep = 7f/31f/26f`, `death = 43f`; `monkey` `walk_pre/pst = 4f/4f`, `taunt = 41f`, `sleep = 17f/55f/14f`; `knight`/`bishop` `walk_pre/pst = 4f/9f`; `bat` `sleep = 30f/40f/20f`, `death = 37f`. | Use verified `anim.bin` frame counts in Rust sim & HTML5 viewer. |
| 8 | **Roster granularity in `SPECIES_ID`** | `WILSON_MCP` merged surface/`_nightmare` clockworks & sanity/fissure shadows and omitted `snurtle` (`33` IDs) | Distinct combat behaviors (OOC regen vs `AcidInfusible`, `+15/+33` vs `0` sanity on kill, passive `snurtle` vs `slurtle`, `bunnyman` vs `beardlord` aura) require clean unaliased IDs. | Freeze **`NUM_SPECIES = 40` (`0..=39`)** with distinct IDs for every variant + `is_variant_special` for dynamic modifiers. |

### Mandatory Sim-to-Real Mechanics Checklist (15 Non-Negotiable Ground-Truth Rules)

1. **`bishop` / `bishop_nightmare` Modern Rework (ZERO Projectile):** `SGbishop.lua:287` overwrites legacy `bishop_charge`. Casts `atk2_pre` (`9f`) + `atk2_loop` (`16f`, `1.0 s = 30f` timeout), spawning client-visible `bishop_targeting_fx` at **F6** (`[3, 12] u`), tracking target with `trackingspeed = 0.50 -> 0.02` (`-0.02/tick`, ~`25f` track + ~`5f` lock), then detonates `bishop_charge2_fx` at `atk2_pst` F1 (total **F31**). Hitbox radius is strict **`< 2.0 + r_target`** (`2.5 u` vs Wilson) and **lingers active for `18f` (`0.600 s`, F31..F48)**! Electric damage: `40` base -> **`60` dry (`1.5×`)** to **`100` soaked (`2.5×`)** + **`0.667 s` (`20f`) electrocute stun** (`20` insulated).
2. **`ruinsnightmare` & `nightmarecreature` Rules:** Fissure/Nightmarelight `crawlingnightmare`, `nightmarebeak`, `ruinsnightmare` aggro sane players, never deaggro, and restore **`0` sanity on kill** (`onkilledbyother` unwired; only sanity `crawlinghorror` `+15` & `terrorbeak` `+33` restore sanity on player kill). `ruinsnightmare` (`850 HP`, `3.5 u` reach, `r = 2.0`) shifts melee impact from **F16** (`atk_pre` `6f`) to **F20** (`atk_walk_pre` `10f`) when moving, dashes ONLY in Shadow Rifts (`planarentity`), and on `attacked` outside `attack`/`hit`/`noattack` has **`75%` chance** to play `14f` `disappear` then hide (`"invisible"`) and spawn **two opposite `ruinsnightmare_horn_attack` pincers** (`10 u` out from F14 player center, cubic `5.5 -> 13.5 u/s`, collision at horn-to-fixed-center `d² < 3` = `1.732 u` checked before damage, strict `< 1.25 + r_target` hitbox offset `0.4 u` forward, `50 dmg`, reappears `1.0 s` after collision).
3. **`firehound` & `icehound` Elemental Death Hazards:** On death, `firehound` flings **`3× houndfire`** (`6–12 s`, strict `< 3.0 u` normal / `< 2.01 u` Spring `0.67×` damage radius, `6.0–9.5 DPS` each, bypasses armor, requires **`> 1.0 s` continuous exposure** with `0.5 s` timeout and `120 DPS` cap, spreads heat `6–8 u`). `icehound` applies **`+2` coldness** within **`4.0 u`** to Wilson and nearby freezable mobs (Wilson freeze resistance = `4`, decays **`-1` per `3.0 s`** -> **2 icehound deaths within `4.0 u` inside `3.0 s` freeze Wilson for `180f` (`6.0 s`)**; after `3.0 s`, `2 - 1 + 2 = 3 < 4` requires a 3rd death).
4. **`spider_spitter` & `monkey` Missing `StartAttack()` Ranged Cadence:** Neither `SGspider.lua:375` (`spitter_attack`) nor `SGmonkey.lua:161` (`throw`) starts attack cooldown! `spider_spitter` fires non-homing `20 u/s` `spider_web_spit` (`hitdist = 1.0 + r`, `2.5f` hidden breadcrumb delay, F21 `12.5 u` weapon check) on a nominal **`64f` (`2.133 s` = `spit 33f + taunt 31f`)** sequence (subject to brain scheduling) rather than `5–7 s`; ordinary `monkey` throws `25 u/s` `monkeyprojectile` (`hitdist = 1.5 + r`, `0 HP / -10 sanity + flinch`, `20.5 u` throw trigger, `d² <= 10` melee split, no auto-refill) on a nominal **`29f` (`0.967 s`)** clip while holding `<= 3` poop ammo.
5. **`frog` Inventory-Item Steal & Discrete Hops:** `atk_pre (17f) + atk (28f) = 45f` -> impact **F25** (`10 dmg`) calls `thief:StealItem`, knocking **1 unit of the first non-`nosteal` main-inventory item onto the ground** (recoverable via `PICKUP_GROUND_GEAR`). Moves only in discrete `27f` hops (`15f` active: `2.0 u` walk / `4.0 u` run -> `2.22 / 4.44 u/s` effective). Ordinary `frog` is **not burnable**.
6. **`slurtle` & `snurtle` Hardcoded `95%` Shell DR & Fire Blast:** `SGslurtle.lua:128` hardcodes `SLURTLE_SHELL_ABSORB = 0.95` (**`95%` DR**) for **BOTH** `slurtle` (`>150 dmg` trigger) and `snurtle` (`>10 dmg` trigger); hitting resets the `2.0 s` hide timer; `emerge` (`23f`) has `0%` DR (accumulates shell dmg). Igniting either triggers `8.0 s` fuse -> **`300 dmg`, `3.0 u` radius explosion** (`lightonexplode = false`, does not ignite nearby mobs). Both are **Pan Flute IMMUNE**.
7. **`slurper` `headslurp` Helmet Knock-Off & `0t` Instant `DETACH_HEAD`:** `atk` (`37f`, `20 u/s` roll F20..30, `30 dmg` at F30 if `< 2.0 u` raw strict) unconditionally chains into `headslurp` (`24f`, `8 u/s` lunge F8..23, no re-face); at **F24** (`< 2.0 u` raw strict), **drops Wilson's helmet onto the ground and equips itself into `EQUIPSLOTS.HEAD`** (`-3 hunger / 2 s`, `0%` head armor). Because `cangoincontainer = false`, `SendRPCToServer(RPC.UseItemFromInvTile, ACTIONS.UNEQUIP.code, slurper)` detaches & drops it in **`0` ticks (`instant = true`)**!
8. **`bunnyman` Meat Aggro, `<33.3%` Flee & Identical Beardlord Stats:** Beardlord (`sanity <= 40%`) has **identical combat stats** (`200 HP` + `8.33 HP/5 s` regen, `40 dmg`, `2.0 s` period, `180°` HitArc, `< 0.333` HP panic flee `6 u -> 30 u`) to normal bunnyman — only `-40/min` aura & loot change (`BEARDLORD_DAMAGE=60` is dead code). Any `FOODTYPE.MEAT` non-`smallcreature` item in inventory/backpack (including **Pierogi**, **Jerky**, **Meatballs**, **Eggs**, **Tallbird Eggs**, NOT Ham Bat) triggers **`8.0 u` aggro + `30 u` `ShareTarget` (max 5)**.
9. **`worm` Underground `"invisible"` & `"nohit"` Attack:** Burrowed/moving/luring states carry `"invisible"` -> **completely untargetable & invulnerable** (`CanTarget == false`). Vulnerable ONLY when emerged (`attack` `64f`, `taunt` `62f`, `eat` `94f`); `attack` holds **`"nohit"`** (unflinchable) for all `64f` -> impact **F25** (`75 dmg`), leaving a clean **`39f` (`1.300 s`)** post-bite punish window before burrowing. Ordinary `worm` is **not burnable** and **Pan Flute IMMUNE**.
10. **`rook` / `rook_nightmare` Collateral & Structure Shattering:** No stationary melee (close target `<= 2.5 u` quick-starts charge). `run_start` (`atk_pre 7f + paw_loop 19f`, `30f` timeout) locks charge heading at **F15** and is melee-cancelable up to **`MAX_RUN_CANCELS = 3`** (`hit` `11f`, `busy` off F7). Charge (`16.0 u/s`) `DoRamAOE` (strict `< 2.0 + r_target`, strict front `< 75°` cone, coincident `(0,0)` accepted) sweeps all eligible victims in the same pass without halting on Wilson hit, deals **`45 dmg` to players**, **`90 dmg` to eligible non-ally mobs**, and queues 2-frame deferred shatter on `workable` structures (trees, boulders, statues, **Ancient Pseudoscience Stations**) at `speed² >= 42` (`>= 6.48 u/s`). Operator rule: give rooks room while fighting another enemy; back off if both engage.
11. **Exact Frame-Gated Stutter-Step Speeds:** NEVER use raw `walkspeed`/`runspeed` for:
    - All 6 Clockworks (`knight`/`bishop`/`rook` ± `_nightmare`): explicit F0 stop, `5.0 u/s` active F7..18 of `20f` `walk_loop` -> **`3.00 u/s` effective**.
    - `bunnyman`: `AddWalkStates`/`AddRunStates` enter moving at F0 (`commonstates.lua:615,715`), active F0..11/15 walk -> **`2.40 u/s`**; active F0..7/10 run -> **`4.80 u/s`** commanded loop averages.
    - `slurtle` / `snurtle`: explicit F0 stop, active F13..21/21 -> **`1.14 u/s`** (`slurtle`) / **`1.52 u/s`** (`snurtle`).
    - `frog`: discrete `27f` hops (`15f` active) -> **`2.22 u/s`** walk / **`4.44 u/s`** run (`4.0 u/hop`).
12. **`beefalo` Herd Split Engine Law:** `ChaseAndAttack` timer is **`6.0 s`** (NOT Spring-scaled) and resets **ONLY on outgoing `onattackother` / `onmissother` (NEVER on incoming `take_hit`)**, whereas `ShareTarget(30 u, 39.9 u Spring, max 5)` fires **ONLY on `attacked`**. Baiting a single missed swing renews one beefalo's pursuit without re-aggroing a herdmate once separated `> 30 u` (`> 39.9 u` Spring). Melee `max_hitreacts = math.huge` (`hit` `15f`, `{}` empty tags -> `doattack` interrupts immediately at `4.0 s` CD end).
13. **`werepig` vs `frankenpig` Divergence:** Both use `180°` front `HitArc` + forward lunge (`werepig` F16 impact `1.77 u` / `2.28 u` total, `525 HP`, `3.0/3.0 u`, `7 u/s`, `SafeToEat`, `ShareTarget 30 u` + `newcombattarget` cascade, Pan Flute `res=3`; `frankenpig` `SGpig` F12 impact skipping 4f of `were_atk_pre`, `1.37 u` / `1.88 u` total, `600 HP + 2.5 HP/s` regen, `2.5/3.0 u`, walks `3 s @ 0.8 u/s` then ramps `2.85 -> 5.93 -> 7.46 -> 8.23 -> 9.0 u/s` resetting on attack/hit/idle/sleep, no howl/share/food distract, **Pan Flute IMMUNE**).
14. **`spider_warrior` / `spider_dropper` Super-Armor & Taunt Cancel:** Super-armor during BOTH `attack` and `moving`; leap (`warrior_atk` `29f`, `20 u/s` F8..19, impact F19) triggers at raw `dist >= 3.0 u` (melee `atk` `43f` F25 at strict `< 3.0 u`) and forces `taunt` (`31f`, `60f` total). `"hit"` (`16f`) has **empty tags `{}`**, so hitting during `"taunt"` or `spider_dropper` `enter` (`79f`, `{busy}` only) breaks early; `spider_dropper` ceiling drop is `enter 79f + taunt 31f = 110f` (`3.667 s`, targetable & interruptible!).
15. **`tallbird` F14 Tag Drop & `64f` Taunt Walk-Lock:** `atk_pre (10f) + atk (21f)` hits at **F12** and removes `"attack"` + `"busy"` at **F14** (flinchable F14..30, yet cannot walk until F31 `idle`). `taunt` (`64f`, `{canrotate}`) likewise blocks walking while permitting instant `doattack` if Wilson steps inside `3.5 u`!

---

## 2. Master 30 Hz Roster Specification (`NUM_SPECIES = 40`) & Wilson Kit

### 2.1 Shared 30 Hz Combat Geometry & Engine Rules
- **Tick clock:** `30 Hz` (`1 frame = 1/30 s = 0.03333 s`).
- **Range law (`combat.lua:1022-1035, 1090-1098`):**
  - Attack trigger (`CalcAttackRangeSq`): `dist <= attackrange + target_phys_radius` (`+0.5 u` vs Wilson; attacker radius NOT added).
  - Impact validation (`CalcHitRangeSq`): `dist <= hitrange + target_phys_radius`.
  - Raw exceptions (`IsNear(target, R)` strict `<` without `+target_phys_radius`): `spider_warrior`/`spider_dropper` melee `< 3.0 u`, `spider_spitter` melee `< 2.0 u`, `slurper` roll & `headslurp` `< 2.0 u`.
  - Directional `HitArc`: connects iff coincident `(0, 0)` OR `2 * DiffAngle(attacker_rot, angle_to_target) <= hitarc` (`180°` = front `±90°` on `werepig`, `frankenpig`, `pigman`, `merm`, `bunnyman`, `bat`; `120°` = front `±60°` on `slurtle`; `150°` = strict `< 75°` on `rook` `DoRamAOE`).
- **`ChaseAndAttack` stop distance & `BattleCry -> Taunt` (`combat.lua:539-564, 829-843`, `chaseandattack.lua:30-34, 84-117`):** Runs to `self_radius + target_radius + 0.1` when running, or `CalcAttackRangeSq` (`attackrange + target_radius`) when walking (`bishop`). Both `onattackother` and `onmissother` (NEVER incoming `take_hit`) clear `startruntime = nil`; `BattleCry()` (`5.0 + U(0, 3) s`, immediately ready at spawn) fires on `ChaseAndAttack` entry (`READY -> RUNNING`) AND on a `0.125 s` (`4t`) brain visit ONLY when `TryAttack()` returns `false` (`!HasStateTag("attack") && InCooldown()`). For non-talker mobs with a `"taunt"` state while `not HasStateTag("busy")`, `BattleCry()` transitions into `"taunt"`:
  - **`worm` (`62f` = `2.07 s`, `{taunting}`, adds `"nohit"` at F20):** Fires on initial `ChaseAndAttack` entry and when underground (`!HasStateTag("attack")`) on cooldown. Because `SGworm` `attack` holds `"attack"` for all `64f`, `Combat:TryAttack()` returns `true` before checking cooldown, so **Worm NEVER triggers an automatic F29 post-bite taunt**! Hitting during initial/re-entry `taunt` F0..19 flinches into `hit` (`43f`, `{busy, hit}`).
  - **`tallbird` (`64f` = `2.13 s`, `{canrotate}`, walk-locked, flinchable `16f`):** Fires on initial aggro AND after F14 (`attack` & `busy` tags drop at F14, so the next `4t` visit sees `!HasStateTag("attack") && InCooldown()`).
  - **`knight` / `knight_nightmare` (`54f` = `1.80 s`, `{busy}`, adds `"caninterrupt"` at F30, clears `"busy"` at F48) & `rook` / `rook_nightmare` (`40f`, `{busy}`, `caninterrupt` F32 via `ChaseAndRam`):** Fires on initial aggro AND on `WhileNode(!InCooldown, ...)` re-entry every `5–8 s`.
  - **Other `ChaseAndAttack` `taunt` species (initial aggro; `attack` carries `"busy"`):** `bishop`/`bishop_nightmare` (`42f`, `{busy, caninterrupt, canrotate}`, clears `"busy"` F39), `spider*` (`31f`, `{busy}`, flinch-cancellable), `hound*` (`39f`, `{busy}`, flinch-cancellable), `slurtle` (`47f`, `{}`), `monkey*` (`41f`, `{busy}`, super-armor; `monkey_normal` also re-enters after `RunAway`), `crawling*` (`59f`) / `terrorbeak`/`nightmarebeak` (`40f`) / `ruinsnightmare` (`46f`) (hit teleports/pincers), `bat` (`48f`, `{busy, canrotate}`), `slurper` (`53f`, `{busy}`), `bee`/`killerbee` (`3f`, `{busy}`; `attack` carries `{attack}` only).
  - **No `ChaseAndAttack` `BattleCry -> Taunt`:** `pigman`, `werepig`, `frankenpig`, `merm`, `bunnyman`, `bunnyman_beardlord` (`talker` / `custombattlecryfn`); `beefalo`, `frog` (no `"taunt"` state); `snurtle`, `butterfly`, `mole`.
- **Hit-recovery cooldown (`commonstates.lua:93-143`):** Default `0.75 s` melee (`1.5 s` projectile, `max_hitreacts * 0` for projectiles). Idle-on-cooldown bypass allows flinch when `InCooldown() && idle` unless custom `skip_cooldown_fn` blocks it (`knight` always enforces `0.75 s` / `2.0 s` recovery).
- **Terrain speed:** Neither spiders (on web) nor ordinary merms (on marsh) gain a `1.3×` terrain bonus. Spiders, monkeys (`monkey.lua:450-454`), bees, bats, butterflies, moles, worms, shadows, and slurpers ignore spiderweb creep slow (`triggerscreep = false`); Wilson suffers `0.6×` (`3.6 u/s`) on creep, overriding road `1.3×` (`7.8 u/s`).
- **Spring Combat Mod:** `1.33×` scales `ShareTarget` radii and Spring-wrapped retarget/chase ranges (selective per species; `beefalo` `6.0 s`, `rook` `5.0 s`, `knight` `10 s`, `bunnyman` `10 s`, `frankenpig` `30 s`, `worm` `20 s` are NOT Spring-scaled; fire radius scales `0.67×`).

### 2.2 Canonical `SPECIES_ID` Table (`0..=39`, `NUM_SPECIES = 40`)

| ID | Canonical Name | Client Detection Rule (`prefab` / tags) | HP | Dmg (vs Player) | Period (s) | Atk / Hit (u) | Arc | Speed Raw -> Eff. (u/s) | `r` | Windup -> Impact -> End (`30 Hz`) | Stunlock / Super-Armor | Pan Flute (`res`) |
|---:|---|---|---:|---:|---:|---|---:|---|---:|---|---|---|
| `0` | `spider` | `spider` | 100 | 20 | 3.0 | 3.0 / 3.0 | 360° | 3.0 / 5.0 | 0.5 | `atk` -> **25f** -> 43f | **100% stunlock** (`16f {busy}`, interrupts `atk`) | Yes (`2`) |
| `1` | `spider_warrior` | `spider_warrior` | 400 | 20 | 4.0–6.0 | 6.0 / 3.0 (melee `<=3`) | 360° | 4.0 / 5.0 | 0.5 | Melee `25f/43f`; Leap `warrior_atk` (`20 u/s` f8–20) -> **19f** -> 29f + `taunt` 31f | Super-armor `atk`+`moving`; tagless `hit` `16f {}` cancels `taunt` | Yes (`2`) |
| `2` | `spider_hider` | `spider_hider` | 225 | 20 | 3.0 | 3.0 / 3.0 | 360° | 3.0 / 5.0 | 0.5 | `atk` -> **25f** -> 43f; `shield` (`>50` dmg, `75%` DR, `3s`); `unhide` 18f (`0%` DR) | Stunlockable outside `shield` (`hit_stunlock 16f`) | Yes (`2`) |
| `3` | `spider_spitter` | `spider_spitter` | 350 | 20 | 5–7 melee / **2.13** spit | 5.0 / 3.0 (melee `<=2`) | 360° | 4.0 / 5.0 | 0.5 | Melee `25f/43f`; `spit` -> **21f** (`20 u/s` proj) -> 33f + `taunt` 31f | Super-armor `atk`+`moving`; tagless `hit` `16f {}` | Yes (`2`) |
| `4` | `spider_dropper` | `spider_dropper` | 400 | 20 | 4.0–6.0 | 6.0 / 3.0 (melee `<=3`) | 360° | 4.0 / 5.0 | 0.5 | Same as `spider_warrior`; ceiling drop `enter 79f + taunt 31f = 110f` | Same as `spider_warrior` | Yes (`2`) |
| `5` | `tallbird` | `tallbird` | 800 | 50 | 2.0 | 3.0 / 3.0 | 360° | 7.0 walk-only | 0.5 | `atk_pre`(10)+`atk`(21) -> **12f** -> drop tags 14f -> 31f; `taunt` 64f | `0.75s` CD, super-armor f0–13; `hit` `16f {hit}` (`doattack` cancels) | Yes (`3`) |
| `6` | `beefalo` | `beefalo` (`scarytoprey` in `variant`) | 1000 (+0.69/s) | 34 | 4.0 | 3.0 / 3.0 | 360° | 1.0 / 7.0 | 0.5 | `atk_pre`(5)+`atk`(21) -> **15f** -> 26f | Super-armor `atk`; melee `max_hitreacts=inf`, `hit` `15f {}` (`doattack` cancels) | Yes (`3`) |
| `7` | `werepig` | `pigman` + `HasTag("werepig")` | 525 | 40 | 2.0 | 3.0 / 3.0 | **180°** | 3.0 / 7.0 | 0.5 | `were_atk_pre`(15)+`were_atk`(7)+`were_atk_pst`(10) -> **16f** (lunge `2.28u`) -> 32f | `0.75s`, max 2; super-armor f0–25; `hit` `14f {busy}` (locked) | Yes (`3`) |
| `8` | `frankenpig` | `pigman` + `HasTag("monster")` | 600 (+2.5/s) | 40 | 2.0 | **2.5 / 3.0** | **180°** | 0.8 (3s) -> ramp **9.0** | 0.5 | `were_atk_pre`[f4..15](11)+`were_atk`(7)+`halloween_atk_pst`(10) -> **12f** (lunge `1.88u`) -> 28f | `0.75s`, max 2; super-armor f0–21; `hit` `14f {busy}` (locked) | **IMMUNE** (`res=inf`) |
| `9` | `pigman` | `pigman` (normal) or `pigguard` (`600 HP`, `1.5s`, `res=3`) | 250 / 600 | 33 | 3.0 / 1.5 | 3.0 / 3.0 | **180°** | 3.0 / 5.0 | 0.5 | `atk` -> **13f** (drops `busy`/`atk` at 13f) -> 32f; `RunAway(5..8u)` on CD | `0.75s`, max 2; `hit` `14f {busy}` | Yes (`2`/`3`) |
| `10` | `hound` | `hound` | 150 | 20 | 2.0 | 3.0 / 3.0 | 360° | 10.0 run-only | 0.5 | `atk_pre`(14)+`atk`(9) -> **16f** -> 23f (1/3 `taunt` 39f / 2/3 `atk_pst` 4f) | No CD; super-armor `atk`; `hit` `13f {busy,hit}` (`doattack` cancels) | Yes (`3`) |
| `11` | `firehound` | `firehound` | 100 | 30 | 2.0 | 3.0 / 3.0 | 360° | 10.0 run-only | 0.5 | Same as `hound`; **death: 3× `houndfire`** (`3u`, `18–28.5 DPS`, `6–12s`) | Same as `hound` (fire-immune) | Yes (`3`) |
| `12` | `icehound` | `icehound` | 100 | 30 | 2.0 | 3.0 / 3.0 | 360° | 10.0 run-only | 0.5 | Same as `hound`; **death: `4u` `+2` coldness** (2 deaths freeze Wilson) | Same as `hound` (freeze-immune) | Yes (`3`) |
| `13` | `merm` | `merm` (`mermguard`/king in `variant`) | 500 (+0.52/s) | 30 | 3.0 | 3.0 / 3.0 | **180°** | 3.0 / 8.0 (flat) | 0.5 | `atk` -> **13f** -> 32f; `RunAway(5..8u)` during CD | `0.75s`, max 2; super-armor `atk`; `hit` `14f {hit,busy}` (`doattack` cancels) | Yes (`1`) |
| `14` | `bee` | `bee` (Spring angry in `variant`) | 100 | 10 | 2.0 | 0.6 / 0.6 | 360° | 4.0 flying | 0.5 | `atk` -> **15f** -> 27f; `RunAway(6..10u)` during CD | **100% stunlock** (`24f {busy}`, interrupts `atk`) | Yes (`1`) |
| `15` | `killerbee` | `killerbee` | 100 | 10 | 2.0 | 0.6 / 0.6 | 360° | 4.0 flying | 0.5 | `atk` -> **15f** -> 27f; `RunAway(3..6u)` during CD | **100% stunlock** (`24f {busy}`, interrupts `atk`) | Yes (`1`) |
| `16` | `frog` | `frog` | 100 | 10 | 1.0 | 3.0 / 3.0 | 360° | 4/8 hop -> **2.22/4.44** | 0.3 | `atk_pre`(17)+`atk`(28) -> **25f** (**steals 1 inv item!**) -> 45f | `0.75s`, max 1; super-armor `atk`; `hit` `11f {busy}` (locked) | Yes (`1`) |
| `17` | `butterfly` | `butterfly` | 1 | 0 | — | — | — | 4.0 flying | 0.5 | Non-combat; finishes `44f` `idle_flight_loop` before fleeing | Dies in 1 hit | **IMMUNE** |
| `18` | `mole` | `mole` | 30 | 0 | — | — | — | 2.75 underground | 0.5 | Non-combat; `"noattack"` underground; hammer -> `stunned` `6±2s` | `hit` `19f {busy}` aboveground | Yes (`1`, surfaces!) |
| `19` | `bunnyman` | `bunnyman` (player sanity `> 40%`) | 200 (+8.33/5s) | 40 | 2.0 | 3.0 / 3.0 | **180°** | 3/6 hop -> **2.40/4.80** | 0.5 | `atk` -> **13f** (drops `atk`/`busy` at 13f) -> 34f; flees `< 0.333` HP (`6->30u`) | `0.75s`, max 2; `hit` `10f {busy}` (**locked**, `doattack` cannot cancel!) | Yes (`2`) |
| `20` | `bunnyman_beardlord` | `bunnyman` (player sanity `<= 40%` or forced) | 200 (+8.33/5s) | 40 | 2.0 | 3.0 / 3.0 | **180°** | 3/6 hop -> **2.40/4.80** | 0.5 | **Identical combat stats & frames to `bunnyman`** + `-40/min` sanity aura | Identical to `bunnyman` | Yes (`2`) |
| `21` | `slurtle` | `slurtle` (`HasTag("shell")` in `variant`) | 1200 | 25 (300 blast) | 4.0 | 2.5 / 2.5 | **120°** | 3.0 -> **1.14** | 0.5 | `atk` -> **9f** -> 25f; `shield` (`>150` dmg, **`95%` DR**, `2s`); `emerge` 23f (`0%`) | `0.75s` (`hit_out` 12f); super-armor in `shield`/`emerge`; `8s` fire blast | **IMMUNE** |
| `22` | `snurtle` | `snurtle` (`HasTag("shell")` in `variant`) | 200 | 0 (300 blast) | — | — | — | 4.0 -> **1.52** | 0.5 | Passive flee `12..14u`; `shield` (`>10` dmg, **`95%` DR**, `2s`); `emerge` 23f | Same as `slurtle` (`8s` `300 dmg` fire blast) | **IMMUNE** |
| `23` | `worm` | `worm` | 900 | **75** | 4.0 | 3.0 / 3.0 | 360° | 4.0 underground | 0.5 | Burrowed `"invisible"` (invuln); `atk` (`{attack, nohit}`) -> **25f** -> 64f (`39f` punish!) | **Unflinchable** in `attack` (`nohit`); `hit` `43f` only in `taunt` F0..19 | **IMMUNE** |
| `24` | `monkey_normal` | `monkey` + `not HasTag("nightmare")` | 125 | 0 poop (-10 san) | **0.97** throw / 2.0 melee | **20.0** / 3.0 (`20.5u` vs Wilson) | 360° | **7.0** (creep-immune) | 0.25 | `throw` -> **14f** (`25 u/s` poop, 3 ammo, `d²<=10` melee split) -> 29f; `RunAway(7..15u)` | `0.75s` (`hit` `12f {busy}`) | Yes (`1`) |
| `25` | `monkey_nightmare` | `monkey` + `HasTag("nightmare")` | 125 | 20 | 2.0 | 3.0 / 3.0 | 360° | **7.0** | 0.25 | `atk` -> **17f** -> 34f; relentless chase, uncapped `30u` pack aggro | `0.75s` (`hit` `12f {busy}`) | Yes (`1`) |
| `26` | `knight` | `knight` | 900 (+5/s OOC) | 40 | 2.0 | 2.5 / 2.75 | 360° | 5.0 -> **3.00** | 0.5 | `atk` -> **14f** -> `busy` off 28f -> 30f; `RunAway(5..8u)` on CD | `0.75s` (`2.0s` dodging); `hit` `17f` (`busy` off F11) | Yes (`3`) |
| `27` | `knight_nightmare` | `knight_nightmare` | 900 (no regen) | 40 | 2.0 | 2.5 / 2.75 | 360° | 5.0 -> **3.00** | 0.5 | Identical to `knight`; `AcidInfusible=WEAKER` (`0.85×` dmg/spd, `1.25×` taken) | Identical to `knight` | Yes (`3`) |
| `28` | `bishop` | `bishop` | 900 (+5/s OOC) | **40 elec** (60 dry / 100 wet) | 4.0 | 8.0 cast; `2.0+r` blast | AoE | 5.0 -> **3.00** | 0.5 | `atk2_pre`(9)+`atk2_loop`(16, `30f` timeout, reticle F6) -> `atk2_pst`(19, **blast F1 = F31**, active **18f**) | Melee: **`max_hitreacts=inf`** outside `busy` (`hit` `17f`, `busy` off F8); Proj: `1.5s` | Yes (`3`) |
| `29` | `bishop_nightmare` | `bishop_nightmare` | 900 (no regen) | **40 elec** (60 dry / 100 wet) | 4.0 | 8.0 cast; `2.0+r` blast | AoE | 5.0 -> **3.00** | 0.5 | Identical to `bishop`; `AcidInfusible=WEAKER` | Identical to `bishop` | Yes (`3`) |
| `30` | `rook` | `rook` | 900 (+5/s OOC) | **45** player / **90** mobs | 2.0 | `2.0+r` ram AoE | ±75° | 5.0 -> **3.00** / **16.0** ram | **1.5** | `atk_pre`(7)+`paw_loop`(19, `30f` timeout, **lock F15**) -> `atk` ram -> `atk_collide`(18) / `atk_skid`(18) | Melee cancels `paw_loop`/`run` up to **`MAX_RUN_CANCELS=3`**; `hit` **`11f`** (`busy` off **F7**) | Yes (`3`) |
| `31` | `rook_nightmare` | `rook_nightmare` | 900 (no regen) | **45** player / **90** mobs | 2.0 | `2.0+r` ram AoE | ±75° | 5.0 -> **3.00** / **16.0** ram | **1.5** | Identical to `rook`; `AcidInfusible=WEAKER` | Identical to `rook` | Yes (`3`) |
| `32` | `crawlinghorror` | `crawlinghorror` | 300 | 20 | 2.5 | 3.0 / 3.0 | 360° | 3.0 ghost | **1.5** | `atk_pre`(9)+`atk`(17) -> **16f** -> 26f (1/3 `taunt` 59f); **`+15` sanity on kill** | Teleports on hit outside `atk`/`hit`/`noattack` (`disappear` 13f + `appear` 12f) | **IMMUNE** |
| `33` | `crawlingnightmare` | `crawlingnightmare` | 300 | 20 | 2.5 | 3.0 / 3.0 | 360° | 3.0 ghost | **1.5** | Same frames as `crawlinghorror`; always aggro; **`0` sanity on kill** | Same teleport rule | **IMMUNE** |
| `34` | `terrorbeak` | `terrorbeak` | 400 | 50 | 1.5 | 3.0 / 3.0 | 360° | **7.0** ghost | **1.5** | `atk_pre`(6)+`atk`(16) -> **16f** -> 22f (1/3 `taunt` 40f); **`+33` sanity on kill** | Teleports on hit outside `atk`/`hit`/`noattack` (`disappear` 13f + `appear` 15f) | **IMMUNE** |
| `35` | `nightmarebeak` | `nightmarebeak` | 400 | 50 | 1.5 | 3.0 / 3.0 | 360° | **7.0** ghost | **1.5** | Same frames as `terrorbeak`; always aggro; **`0` sanity on kill** | Same teleport rule | **IMMUNE** |
| `36` | `ruinsnightmare` | `ruinsnightmare` (rift in `variant`) | **850** | 50 (+25 rift) | 1.5 | **3.5 / 3.5** | 360° | 5.0 (6.5 rift) | **2.0** | Static `atk_pre`(6)+`atk`(16) -> **F16**; Moving `atk_walk_pre`(10)+`atk`(16) -> **F20** (`taunt` 46f); **`0` san** | Hit outside `atk`/`hit`: **75% double-horn pincer** (`invisible` until `1s` post-clash) / 25% teleport | **IMMUNE** |
| `37` | `bat` | `bat` | 50 | 20 (`0` heal) | 1.0 | **1.5 / 1.0** | **180°** | **8.0** flying | 0.5 | `atk` (`6 u/s` swoop f5–9) -> **10f** -> 21f; `>=3` bats `TeamLeader` `5u` orbit | `0.75s` (`hit` `12f`, `busy` off F10) | Yes (`3`) |
| `38` | `slurper` | `slurper` | 200 | 30 (+attach) | 5.0 | 8.0 trig; `<=2.0` raw | 360° | **9.0** roll | 0.5 | `atk` (`20 u/s` f20–30) -> **30f** -> `headslurp` (`8 u/s` f8–23, **attach F24**) -> `miss 17f + taunt 53f` | `0.75s` (`hit` `12f {busy}`); `0t` instant `UNEQUIP` detach | Yes (`1`) |
| `39` | `unknown_other` | Any other non-`minotaur` targetable mob | — | — | — | — | — | — | — | Generic fallback slot (never `minotaur`) | Standard | Check `sleeper` |

> **Pan Flute Explicit Immunity Set (`PANFLUTE_IMMUNE_SPECIES`):** `{ 8 (frankenpig), 17 (butterfly), 21 (slurtle), 22 (snurtle), 23 (worm), 32 (crawlinghorror), 33 (crawlingnightmare), 34 (terrorbeak), 35 (nightmarebeak), 36 (ruinsnightmare) }` (plus seasonal `vampire_bunny` if encountered live). All other 29 roster species (`0..7, 9..16, 18..20, 24..31, 37..38`) have `resistance <= 3` and enter deep sleep immediately for **`20.0 s`** (`10 > resistance`, zero diminishing returns).

### 2.3 Wilson 30 Hz Authoritative Kit Summary
- **Vitals & Physics:** Max HP `150`, Max Hunger `150` (`-0.15625/s`, starvation `-1.25 HP/s`), Max Sanity `200` (insanity enters `<= 30`, clears `>= 35`; lit cave/night `-5/min`, dark `-50/min`), `mass = 75`, `phys_radius = 0.5 u`, freeze resistance `4` (`3.0 s` wear-off).
- **Speed & Precedence:** Base run **`6.0 u/s`**; spiderweb creep **`0.6×` (`3.6 u/s`)** overrides road **`1.3×` (`7.8 u/s`)**. Zero walkspeed penalty on Wilson's core kit.
- **Darkness & Visibility:** `LightWatcher` dark `< 0.05`, lit `> 0.075`. Charlie (`grue.lua`) strikes after `U(5, 10) s` first / `U(5, 11) s` repeat for **`100.05` raw dmg (`20.01 HP` armored) + `-20` sanity + `24f` `hit_darkness` flinch**. `CanEntitySeeTarget` requires `GetLightAtPoint > 0` (finite light emitter reach; `wormlight_lesser` `60 s` / `+3 HP` shrinks over `60 s` vs full `wormlight` `240 s` / `+11 HP`).
- **Weapons (`range = 2.0 + target_phys_radius`, `0.40 s = 12t` `WILSON_ATTACK_PERIOD` for ALL swings, F8 impact, `13t` armed/lantern / `24t` unarmed `chainattack_cb`):**
  - Holding attack chains at `13t` (`0.433 s`) armed or lantern (`"light"` tag) / `24t` (`0.800 s`) unarmed; post-F8 walk/equip animation-canceling unlocks re-swing right at `F12` (`0.400 s`).
  - `hambat`: `59.5 * (0.5 + 0.5 * fresh)` (`59.5 -> 29.75`, `4800 s` perish, expires to rot at `0` freshness, `0` wear/hit).
  - `spear`: `34.0` (`150` uses, `1.0` wear/hit).
  - `axe` / `goldenaxe`: `27.2` (`100` / `400` effective hits).
  - `pickaxe` / `goldenpickaxe`: `27.2` (`33` / `132` effective hits).
  - `hammer`: `17.0` (`75` uses; stuns moles `6±2 s`).
  - `torch`: `17.0` (`75 s` / `150 s` w/ skill; rolls target flammability — `0.33` on spiders, `1.0` on other burnables, `0` on `frog`/`worm`/`firehound`/shadows — hazard vs `slurtle`!).
  - `lantern`: **`10.0` dmg, `13t` (`0.433 s`)** (`mininglantern.lua:247` `"light"` tag); `unarmed`: **`10.0` dmg, `24t` (`0.800 s`) slow `punch`**.
  - **Cancel rule:** `"attack"` lacks `"busy"` -> walking/equipping at F0..7 aborts swing (`CancelAttack`, `0` dmg); at F8+ cleanly cancels follow-through.
- **Multi-Armor Exact Split (`armorwood` `BODY` + `footballhat` `HEAD`, each `80%` DR / `315.0` durability):**
  - HP loss = `raw * (1 - max_i a_i)` = **`20%` of raw damage** (NOT `4%`!).
  - Per-piece durability wear = `raw * max_i(a_i) * (a_i / sum_j a_j)` -> wearing both splits wear **`50/50`** (`0.40 * raw` each, `630` combined pool). Fire proximity damage bypasses armor `100%`.
- **Action Frame Timings (`30 Hz`):**
  - `hit` flinch: **`6t`** (`10t` frozen); Charlie `hit_darkness`: **`24t` (`0.800 s`)**; `electrocute`: **`20t` (`0.667 s`)**; freeze (`FROZEN`+`THAWING`): **`180t` (`6.0 s`)** with coldness decay **`-1` per `3.0 s`**.
  - Instant `EQUIP` / `UNEQUIP` / `DETACH_HEAD` (`slurper`): **`0t`** (`instant = true`, requires `!busy`, cancels `"attack"`).
  - `doshortaction` (drop/pickup/refuel lantern): **`6t`** effect & busy clear (`10t` anim).
  - `TOSS_TORCH` (`wilson_torch_7`, `<= 8 u`, `15 u/s`, `g = -35`): **`7t`** release, **`14t`** busy clear.
  - `quickeat` (`trailmix` `+30`, `butterflymuffin` `+20`, `blue_cap` `+20/-15 san`, `butterflywings` `+8`, `wormlight_lesser` `60s` light): **`12t` (`0.400 s`)** apply & busy clear. *(TRAP: `blue_cap_cooked` is `-3 HP / +10 san` — strictly excluded from HP heals!)*
  - MEAT `eat` (`perogies` `+40`, `meat_dried` `+20/+15 san`, `smallmeat_dried` `+8/+10 san`): **`28t` (`0.933 s`)** apply, **`30t` (`1.000 s`)** busy clear (`2.5×` slower than `quickeat`!).
  - In-combat craft (`torch` `2 grass+2 twigs`, `rope` `3 grass`, `footballhat` `1 pigskin+1 rope`, `armorwood` `8 log+2 rope`): `dolongaction` **`30t` (`1.000 s`)** — **TRAP:** `"busy"` clears at **F4**, so `verb_mask` MUST treat `build_pre`/`build_loop` as busy (`move_mask` stays open for emergency dodge), and live executor MUST clear full-inventory `active_item` cursor overflow!
  - `PLAY_PANFLUTE` (`15 u`, `10` uses): **`30t` (`1.000 s`)** AoE pulse, **`52t` (`1.733 s`)** busy clear (flinch `< F30` aborts without spending charge; legal during non-busy `"attack"` per `SGwilson.lua:9288`, canceling the swing cleanly). **Group Aggro Early Wake-Up (`sleeper.lua:7-11, 310-321`, `hound.lua:168-172,586`):** `20.0 s` schedules a delayed wake **test** (not guaranteed fixed wake). NONE of `spider*`, `hound*`, `beefalo`, `bunnyman*`, `monkey*`, `werepig`/`pigman`, `merm`, `bee*`, `bat`, `frog`, or `clockwork*` filter out sleeping allies in `ShareTarget`:
    - **Sleeping hounds (`hound`/`firehound`/`icehound`) wake IMMEDIATELY** on `newcombattarget` (`hound.lua:168-172,586` `OnNewTarget -> sleeper:WakeUp()` -> `27f` `sleep_pst`), AND hounds also share targets on successful outgoing bites (`onattackother`, `:253-260,606`)!
    - **All other pack species** restart wake testing (`"newcombattarget"` -> `sleeper:StartTesting()`), canceling the `20.0 s` delay and waking after `testperiod + U(-0.5, +0.5)` (**`3.5–4.5 s`** default; **`3.5–8.5 s`** for `tallbird`).
    - Invisible/dead mobs (`sleeper.lua:280`) cannot sleep; `"nosleep"` defers SG sleep transition until exit (`knight`/`bishop`/`rook` stun, `merm` dodge, `beefalo` buck; NOT `rook` charge or `spider_warrior`/`dropper` leap/drop).

---

## 3. Strict Client-Visible Boundary (`SGTagsToEntTags`)

Per `scripts/stategraph.lua:501-523`, ONLY the following stategraph tags replicate onto entities as client-visible `ent:HasTag(...)`:
- **Replicated SG tags:** `attack`, `autopredict`, `busy`, `dirt`, `doing`, `fishing`, `flight`, `hiding`, `idle`, `invisible`, `lure`, `moving`, `nibble`, `noattack`, `nopredict`, `pausepredict`, `sleeping`, `working`, `boathopping`, `shouldautopausecontrollerinventory`.
- **Replicated explicit/pristine/component tags:** `monster`, `hostile`, `spider`, `spider_warrior`, `spider_hider`, `spider_spitter`, `werepig`, `nightmare`, `shadow_aligned`, `shell` (explicitly added/removed in `SGslurtle`), `fire`, `frozen`, `isdead`, `sleeper`, `scarytoprey`, `cavedweller`, `chess`, `knight`, `bishop`, `rook`, `shadowcreature`, `nightmarecreature`, `acidrainimmune`.
- **NEVER replicated (FORBIDDEN in `obs` & `verb_mask`):** `hit`, `jumping`, `running`, `caninterrupt`, `canrotate`, `hopping`, `landed`, `waking`, `nowake`, `nosleep`, `electrocute`, `knockback`, `nohit`, `shield`, `spitting`, `throwing`, `running_collides`.
- **FORBIDDEN hidden server state:** mob HP / max HP / HP%, mob attack cooldown timers, mob `damagetaken` shell counters, mob `runcancels` counters, mob `startruntime` chase timers, mob `hit_recovery` timers, server RNG state, unrevealed fog-of-war tiles.

---

## 4. Canonical `combat_v1` C-ABI, Tensor, Enum & JSON Contract

### 4.1 Frozen Enums

#### `GOAL_MODE` (`NUM_GOAL_MODES = 4`)
- `0 = ENGAGE_TARGET`: Eliminate MCP-designated `target_ids` (handling blocking/attacking mobs as needed).
- `1 = CLEAR_HOSTILES`: Clear all hostile/threatening mobs in encounter radius.
- `2 = DEFEND_ONLY`: Engage only mobs targeting Wilson or actively hostile/blocking; zero unprovoked aggro on neutrals.
- `3 = EVADE_AND_ESCAPE`: Disengage & escape (along optional `flee_bearing`), preserving life/light; `ATTACK(slot_k)` masked `0`.

#### `UNIFIED_ANIM` (`NUM_UNIFIED_ANIMS = 10`, Monotonic `state_elapsed`)
Priority order: evaluate tag overrides **(1)** before animation-name lookup **(2)** so underground `walk_*` never aliases with surface movement. `state_elapsed` increments monotonically across all raw clips sharing the same `UNIFIED_ANIM` ID and resets to `0.0` only when the unified ID changes!

| ID | Name | Priority / Raw Animation Names & Client Tag Mapping | Monotonic Grouping Rationale |
|---:|---|---|---|
| `0` | `IDLE` | `idle`, `idle_loop`, `idle_angry`, `were_idle_loop`, `halloween_idle_loop`, `idle_flight_loop`, `pollinate`, `land`, `take_off` | Stationary ready stance |
| `1` | `MOVE` | `walk_pre/loop/pst`, `run_pre/loop/pst`, `run2_pst`, `were_walk_*`, `were_run_*`, `halloween_walk_*`, `halloween_run_pre`, `jump_pre/jump/jump_pst`, `fly_loop`, `flight_cycle`, `roll_pre/loop/pst` *(only when NOT underground `invisible`/`mole+noattack`)* | Continuous across `pre -> loop -> pst` transitions |
| `2` | `WINDUP` | `atk_pre`, `atk_walk_pre`, `were_atk_pre`, `atk2_pre`, `atk2_loop`, `paw_loop` *(includes `worm` `atk_pre` with `can_attack=0`)* | Monotonic across `atk2_pre -> atk2_loop` (`30f` bishop) and `atk_pre -> paw_loop` (`30f` rook lock @ F15) |
| `3` | `ATTACK_ACTIVE` | `atk`, `were_atk`, `warrior_atk`, `spit`, `throw`, `headslurp` | Active swing/leap/charge/spit/headslurp (`state_elapsed` tracks exact frame to impact & follow-through) |
| `4` | `RECOVERY` | `were_atk_pst`, `halloween_atk_pst`, `atk_pst`, `atk2_pst`, `atk_collide`, `atk_skid`, `headslurpmiss`, `taunt`, `howl`, `burp`, `eat`, `unhide` (`0%` DR), `emerge` (`0%` DR), `enter` (`spider_dropper`), `transform_pig_were`, `transform_were_pig`, `mating_taunt1/2`, `bellow` | Open punish / post-attack recovery (`unhide`/`emerge` separated from armored `SHELL_HIDE`!) |
| `5` | `HIT_FLINCH` | `hit`, `hit_out`, `stun_loop`, `stun_hit`, `stun_pst`, `shock_to_stun`, `stunned_pre/loop/pst` | Monotonic across `stun_loop <-> stun_hit` (prevents AG Trial #53 timer reset bug) |
| `6` | `SLEEP` | `sleep_pre`, `sleep_loop`, `sleep_pst` | Combined with `is_sleeping` (`HasTag("sleeping")`): `1` = asleep, `0` = waking (`sleep_pst`) |
| `7` | `SHELL_HIDE` | `hide`, `hide_loop`, `hit_shield` (or `HasTag("shell")` / `HasTag("hiding")` while not `emerge`/`unhide`) | Armored `75%`/`95%` DR state — do not waste swings! |
| `8` | `BURROW_OR_TELEPORT` | **(Priority override 1)** `HasTag("invisible")` (except `atk_pre`) OR (`species==mole && HasTag("noattack")` when not stunned); plus `mound`, `mound_idle`, `mound_out`, `lure_enter`, `lure_exit`, `idle_under`, `exit` (mole), `disappear`, `appear` | Underground burrow or shadow teleport phasing *(ordinary shadow `disappear`/`appear` lack `"noattack"` and remain targetable; only despawn and `ruinsnightmare`'s hidden horn phase are untargetable!)* |
| `9` | `OTHER` | `death`, `action`, `peek`/`enter` (mole), `make_molehill`, `ruinsrespawn`, any unmapped clip | Clean fallback |

#### `HAZARD_KIND` (`NUM_HAZARD_KINDS = 18`)

| ID | Name | Tier | Prefabs / Client-Visible Source | Key Token Semantics |
|---:|---|---:|---|---|
| `0` | `SPITTER_SPIT` | 0 | `spider_web_spit`, `spider_web_spit_acidinfused` | `vx,vz` (`20 u/s`), `r = 1.5 u` vs Wilson, `is_damaging = 1` |
| `1` | `MONKEY_POOP` | 0 | `monkeyprojectile` | `vx,vz` (`25 u/s`), `r = 2.0 u`, `is_damaging = 1` |
| `2` | `RUINSNIGHTMARE_HORN` | 0 | `ruinsnightmare_horn_attack` | `vx,vz` (`5.5..13.5 u/s`), `r = 1.75 u`, `is_damaging = 1` |
| `3` | `BISHOP_TARGET_FX` | 0 | `bishop_targeting_fx` (`reticule_pre`/`loop`) | `r = 2.5 u`, `age_secs` tracks `0..1.0 s` lock, `is_damaging = 1` |
| `4` | `BISHOP_BLAST_FX` | 0 | `bishop_charge2_fx` (`crackle_hit` active `18f`) | `r = 2.5 u`, `is_active_or_landed = 1` during F0..17, `is_damaging = 1` |
| `5` | `ROOK_CHARGE_LANE` | 0 | **Client-derived** from any visible `rook`/`rook_nightmare` in `WINDUP` (`paw_loop`) or `ATTACK_ACTIVE` (`atk`) | Pos = `rook_pos + 6.0 * rook_facing`, `vx,vz = 16.0 * rook_facing`, `r = 2.5 u`, `is_damaging = 1`, `is_active_or_landed = (anim == ATTACK_ACTIVE)` |
| `6` | `HOUNDFIRE_OR_FIRE` | 1 | `houndfire`, `fire`, burning `slurtle`/`snurtle` (`HasTag("fire")` 8s fuse!) | `r = 3.0 u`, `is_damaging = 1`, `is_light_source = 1` |
| `7` | `FALLING_DEBRIS` | 0 | `warningshadow`, `cavein_debris`, `cavein_boulder` | `r = 2.0 u`, `is_damaging = 1` |
| `8` | `NIGHTMARE_FISSURE` | 1 | `fissure`, `fissure_lower`, `nightmarefissure`, `nightmarelight` | `r = 5.0..6.0 u`, `is_light_source = lit` |
| `9` | `SPIDERWEB_ZONE` | 3 | `spiderden*`, `spiderhole`, `dropperweb`, web turf cluster | `r = 5.0/9.0/2.5 u` (`0.6×` slow + den wake) |
| `10` | `DROPPED_LANTERN` | 2 | Ground `lantern` | `r = visible_light_r`, `is_light_source = lit`, `is_interactable = (dist<=3.5 && can_see)` |
| `11` | `GROUND_TORCH` | 2 | Landed or in-flight `torch` | `is_active_or_landed = landed`, `is_light_source = 1`, `is_interactable = (landed && dist<=3.5 && can_see)` |
| `12` | `CAMPFIRE_OR_AMBIENT_LIGHT` | 3 | `campfire`, `firepit`, `pigtorch`, `flower_cave*`, `mushtree*`, `wormlight_plant`, `cavelight*`, `lava_pond` | Capped to `<= 18.0 u` from Wilson (`rev 12` OOD light rule), `is_light_source = 1` |
| `13` | `DROPPED_GEAR` | 2 | Ground `footballhat`, parked `backpack`, dropped `armorwood`/weapons, frog-stolen inventory item | `is_interactable = (dist<=3.5 && can_see)` (pickup via `PICKUP_GROUND_GEAR`) |
| `14` | `DESTRUCTIBLE_OBSTACLE` | 4 | Trees, rocks, stalagmites, statues, walls, dens/structures, `ancient_altar*` hammer workables (`<= 14.0 u`) | `is_destructible = 1.0` (shattered by Rook charge!) |
| `15` | `PERMANENT_BARRIER` | 4 | `pillar_ruins`, `pillar_cave*`, `pillar_atrium`, `tentacle_pillar*`, `pigking` (`<= 14.0 u`) | `is_destructible = 0.0` (blocks Rook charges) |
| `16` | `WATER_OR_POND` | 4 | `pond*`, `lava_pond`, `oasislake`, `grotto_pool_*` (`<= 14.0 u`) | Impassable water/lava obstacle |
| `17` | `OTHER_HAZARD` | 4 | Fallback hazard/prop | `reserved = 0.0` |

### 4.2 Exact Flat `f32` Observation Layout (`OBS_DIM = 840`, `3,360 B/env`)

| Block | Offset | Shape | Floats | Network Role |
|---|---:|---|---:|---|
| `self_state` | `0..60` | `[60]` | `60` | Ego MLP branch |
| `goal_cond` | `60..72` | `[12]` | `12` | Concatenated with `self_state` (`[72]`) & Attention query |
| `mob_tokens` | `72..584` | `[16, 32]` | `512` | Entity-Attention tokens + pointer targets (`[0]=valid`, `[1]=species_id`) |
| `hazard_tokens` | `584..776` | `[12, 16]` | `192` | Hazard/Light/Obstacle Attention tokens (`[0]=valid`, `[1]=kind_id`) |
| `rays_16` | `776..840` | `[16, 4]` | `64` | 16-ray circular Conv1D/MLP aligned 1:1 with `move_17` dirs `1..16` |
| **Total** | **`0..840`** | **flat `[840]`** | **`840`** | **`OBS_SCHEMA_VERSION = "combat_v1"`** |

#### Block 1: `self_state[60]` (Offsets `0..60`)

| Indices | Count | Field(s) | Exact Formula / Range | Client-Visible Source |
|---|---:|---|---|---|
| `0..3` | 3 | `hp, hunger, sanity` | `hp/150, hun/150, san/200` | `replica.{health,hunger,sanity}:GetCurrent()` |
| `3..5` | 2 | `vx, vz` | `clamp(vx/8, -1, 1), clamp(vz/8, -1, 1)` | Finite diff over `dt` (covers `7.8 u/s` road) |
| `5..7` | 2 | `face_cos, face_sin` | `cos(rot_rad), sin(rot_rad)` (**`rot_rad = -math.radians(rot_deg)`**) | `Transform:GetRotation()` |
| `7..12` | 5 | `moving, busy, attacking, flinching, crafting` | `0/1` (`busy` includes `build_pre`/`build_loop`!) | `moving`/`attack` tags, `IsBusy()`, `AnimState` |
| `12..14` | 2 | `on_road, on_web` | `0/1` (`1.3×` road / `0.6×` web creep) | `RoadManager:IsOnRoad`, `GroundCreep:OnCreep` |
| `14..18` | 4 | `in_light, light_val, glow_rem, needs_light` | `0/1`, `[0,1]`, `clamp(rem/60,0,4)`, `0/1` | `IsInLight()`, `LightWatcher`, confirmed eat timer, phase/shard |
| `18..20` | 2 | `dark_elapsed, taking_fire_dmg` | `clamp(dark_s/10, 0, 1)`, `0/1` | Client dark timer, `replica.health:IsTakingFireDamage()` |
| `20..28` | 8 | `hands_onehot[8]` | `[unarmed/other, hambat, spear, axe_any, pickaxe_any, lantern, torch, other_tool]` | `equipped.hands.prefab` |
| `28..30` | 2 | `eq_wpn_dmg, eq_wpn_pct` | `dmg/60.0`, `perish_or_percentused` (`1.0` unarmed) | Prefab tuning + replica `perish`/`percentused` |
| `30..34` | 4 | `head_pct, body_pct, slurper_on_head, wearing_backpack` | `[0,1]`, `[0,1]`, `0/1`, `0/1` | `equipped.{head,body}` (`slurper` / `bat_boss*`) |
| `34..39` | 5 | `best_melee_dmg, hambat_fresh, has_spear, has_axe_any, has_pickaxe_any` | `dmg/60`, `[0,1]` (`0` if absent), `0/1`, `0/1`, `0/1` | Inventory + backpack weapon scan |
| `39..44` | 5 | `has_lantern_carried, lantern_pct, torch_cnt, spare_hats, spare_armorwood` | `0/1`, `[0,1]`, `cnt/4`, `cnt/4`, `cnt/4` | Carried kit + ground lantern radius estimate |
| `44..49` | 5 | `panflute_uses, quick_heal_cnt, slow_heal_cnt, glow_cnt, bulb_cnt` | `uses/10`, `cnt/10`, `cnt/10`, `cnt/4`, `cnt/20` | `panflute`, heal foods (excl. `blue_cap_cooked`!), `wormlight*`, `lightbulb` |
| `49..52` | 3 | `can_craft_torch, can_craft_hat, can_craft_armorwood` | `0/1` (checks `KnowsRecipe` + raw/rope ingredients) | `replica.builder` + inventory |
| `52..56` | 4 | `has_torch_toss, inv_free_slots, swing_elapsed, heal_allowed` | `0/1`, `clamp(free/15,0,1)`, `clamp(t/0.5,0,1)`, `0/1` | `skilltreeupdater`, `inv`, client attack timer, goal flag |
| `56..60` | 4 | `wetness_pct, is_electrocuted_or_frozen, carrying_meat, in_cold_chill` | `[0,1]`, `0/1`, `0/1`, `0/1` | `replica.moisture` (bishop `1.5+wet`), `shock`/`frozen` anim/tag, meat/egg inv scan (bunnyman `8u` aggro), `3.0s` client chill timer after nearby `icehound` death |

#### Block 2: `goal_cond[12]` (Offsets `60..72`)
`0..4`: `mode_onehot[4]` (`ENGAGE_TARGET`, `CLEAR_HOSTILES`, `DEFEND_ONLY`, `EVADE_AND_ESCAPE`); `4..6`: `flee_dx, flee_dz` (unit vector or `0,0`); `6`: `has_flee_bearing`; `7`: `has_explicit_targets`; `8`: `allow_panflute`; `9`: `allow_incombat_craft`; `10`: `preserve_backpack`; `11`: `time_budget_rem` (`clamp(rem_s / 60.0, 0, 1)`, `1.0` if unbounded).

#### Block 3: `mob_tokens[16][32]` (Offsets `72..584`, `ENTITY_OBS_RANGE = 32.0 u`)
**Deterministic Slot Sort Key:** `(0 if is_goal_target else 1, 0 if (targeting_player or is_attack_tag) else 1, 0 if hostile else 1, dist, entity_guid)`. Padded slots are all-`0.0` (`valid = 0.0`).
- `0`: `valid` (`0/1`)
- `1`: `species_id` (`0..=39` integer stored as `f32` -> `nn.Embedding(40, d_emb)`)
- `2..4`: `rel_x, rel_z` (`(mx - px)/25.0`, `(mz - pz)/25.0`)
- `4`: `dist` (`hypot/25.0`)
- `5..7`: `vx, vz` (`clamp(mv/18.0, -1, 1)`, client finite diff over `dt`)
- `7..9`: `face_cos, face_sin` (`rot_rad = -math.radians(rot_deg)`)
- `9`: `facing_wilson_dot` (`dot(mob_facing, unit(wilson - mob))` in `[-1, 1]`)
- `10`: `phys_radius` (`ent:GetPhysicsRadius(0.5) / 2.5`)
- `11`: `is_goal_target` (`0/1`)
- `12`: `targeting_player` (`0/1`, `ent.replica.combat:GetTarget() == player`)
- `13`: `hostile` (`0/1`, `HasTag("hostile")`, `HostileToPlayerTest`, or aggressive species)
- `14`: `can_attack` (`0/1`, `can_see && replica.combat:CanTarget(ent) && !noattack && !invisible && !isdead`)
- `15`: `can_see` (`0/1`, `CanEntitySeeTarget(player, ent)`)
- `16..26`: `anim_state_onehot[10]` (`UNIFIED_ANIM` `0..=9`)
- `26`: `state_elapsed` (`clamp(elapsed_s / 4.0, 0, 2)`, monotonic within `UNIFIED_ANIM`!)
- `27`: `is_attack_tag` (`0/1`, replicated `ent:HasTag("attack")`)
- `28`: `is_burning` (`0/1`, replicated `ent:HasTag("fire")`)
- `29`: `is_sleeping` (`0/1`, replicated `ent:HasTag("sleeping")`)
- `30`: `is_variant_special` (`0/1`: mating beefalo `scarytoprey`, Spring angry bee, acid-infused cave mob, `mermguard`/king-buffed, rift `ruinsnightmare`, or shelled `HasTag("shell")` slurtle/snurtle)
- `31`: `in_melee_range` (`0/1`, `dist <= 2.0 + phys_radius + 0.1`)

#### Block 4: `hazard_tokens[12][16]` (Offsets `584..776`)
**Deterministic Slot Sort Key:** `(priority_tier [0..4], dist, entity_guid)`. Padded slots are all-`0.0`.
- `0`: `valid` (`0/1`); `1`: `kind_id` (`0..=17` integer as `f32` -> `nn.Embedding(18, d_emb)`); `2..4`: `rel_x, rel_z` (`/25.0`); `4`: `dist` (`/25.0`); `5..7`: `vx, vz` (`/30.0`, clamped `[-1, 1]`); `7`: `radius` (`/10.0`); `8`: `is_damaging`; `9`: `is_light_source`; `10`: `is_interactable` (`dist <= 3.5 && can_see`); `11`: `is_active_or_landed`; `12`: `age_secs` (`clamp(age/5.0, 0, 2)`); `13`: `can_see`; `14`: `is_destructible`; `15`: `reserved` (`0.0`).

#### Block 5: `rays_16[16][4]` (Offsets `776..840`)
Angles $\theta_i = i \cdot \frac{2\pi}{16}$ (`i = 0..15`, 1:1 with `move_17` dirs `1..=16`, max range `20.0 u`):
- `[0]` `ground_obs_clr / 20.0`: `0.5 u` march + 2-step binary refine (`0.125 u`) against `IsPassableAtPoint` / arena `passable_grid`, clipped against all solid obstacles (`rad + 0.5 u`) using strictly **`proj > 0`** (escape-hemisphere invariant — brushing an obstacle NEVER zeros backward rays!).
- `[1]` `web_clr / 20.0`: distance to first webbed creep tile (`0.0` if standing on web, `1.0` if clear all `20 u`).
- `[2]` `light_cov`: fraction `[0, 1]` of `[0, min(8.0 u, clr)]` illuminated (`1.0` in day/dusk/full moon or holding lit hand light).
- `[3]` `road_ahead`: `1.0` if road tile lies in `[1.0 u, min(6.0 u, clr)]` along ray.

### 4.3 Factored Action Space (`MOVE_ACTIONS = 17`, `VERB_ACTIONS = 40`)

- **Head 1 (`move_17`, `0..=16`):** `0 = STOP/HOLD`; `1..=16 = (cos((m-1)*2π/16), sin((m-1)*2π/16))`. `move_mask[17]` = all `1` while alive, all `0` on terminal/dead frames.
- **Head 2 (`verb_40`, `0..=39` = `24` Utility Verbs + `16` Pointer Attacks):**

| Verb ID | Name | Exact Legality Mask (`verb_mask[v] == 1`) | Native DST RPC Dispatch |
|---:|---|---|---|
| `0` | `NONE` | Always `1` while alive | Movement (`DirectWalking`/`StopWalking`) only |
| `1` | `EQUIP_HAMBAT` | `!busy && has_hambat && hands != hambat` | `UseItemFromInvTile(EQUIP, hambat)` *(0t instant)* |
| `2` | `EQUIP_SPEAR` | `!busy && has_spear && hands != spear` | `UseItemFromInvTile(EQUIP, spear)` *(0t instant)* |
| `3` | `EQUIP_AXE` | `!busy && has_axe_any && hands != axe/goldenaxe` | `UseItemFromInvTile(EQUIP, goldenaxe or axe)` *(0t instant)* |
| `4` | `EQUIP_PICKAXE` | `!busy && has_pickaxe_any && hands != pickaxe/goldenpickaxe` | `UseItemFromInvTile(EQUIP, goldenpickaxe or pickaxe)` *(0t instant)* |
| `5` | `UNEQUIP_HANDS` | `!busy && hands != nil && inv_free_slots > 0` | `UseItemFromInvTile(UNEQUIP, hands)` *(0t instant)* |
| `6` | `EQUIP_FOOTBALLHAT` | `!busy && !slurper_on_head && spare_hats > 0 && (head != footballhat \|\| head_pct < 0.25)` | `UseItemFromInvTile(EQUIP, best_spare_hat)` *(0t instant)* |
| `7` | `EQUIP_ARMORWOOD` | `!busy && spare_armorwood > 0 && (body != armorwood \|\| body_pct < 0.25) && (!preserve_backpack \|\| head_pct == 0 \|\| !wearing_backpack)` | `UseItemFromInvTile(EQUIP, armorwood)` *(0t; records `displaced_backpack_id`)* |
| `8` | `DETACH_HEAD` | `!busy && slurper_on_head` | `UseItemFromInvTile(UNEQUIP, slurper)` *(0t instant eject!)* |
| `9` | `PICKUP_GROUND_GEAR` | `!busy && !attacking && visible ground footballhat/backpack/armorwood/weapon/stolen_item <= 3.5 u` | `LeftClick(PICKUP, item)` (`6t` `doshortaction`) |
| `10` | `EQUIP_LANTERN` | `!busy && has_lantern_carried && lantern_pct > 0 && hands != lantern` | `UseItemFromInvTile(EQUIP, lantern)` *(0t instant)* |
| `11` | `EQUIP_TORCH` | `!busy && torch_cnt > 0 && hands != torch` | `UseItemFromInvTile(EQUIP, torch)` *(0t instant)* |
| `12` | `DROP_LANTERN` | `!busy && has_lantern_carried && lantern_pct > 0 && no_ground_lantern` | `DropItemFromInvTile(lantern, false)` (`6t`) |
| `13` | `PICKUP_LANTERN` | `!busy && visible ground lantern <= 3.5 u` | `LeftClick(PICKUP, lantern)` (`6t`) |
| `14` | `TOSS_TORCH` | `!busy && !attacking && has_torch_toss && torch_cnt > 0` | 2-step `EQUIP torch` -> `RightClick(TOSS, tx, tz)` (`14t`, restores hands) |
| `15` | `PICKUP_TORCH` | `!busy && !attacking && visible landed torch <= 3.5 u` | `LeftClick(PICKUP, torch)` (`6t`) |
| `16` | `REFUEL_LANTERN` | `!busy && !attacking && bulb_cnt > 0 && (carried_lantern < 0.995 \|\| lit_ground_lantern <= 3.5 u && 0.015 <= pct < 0.995)` | `ADDFUEL` / `ADDWETFUEL` (`6t`) |
| `17` | `EAT_GLOWBERRY` | `!busy && !attacking && glow_cnt > 0` | `UseItemFromInvTile(EAT, wormlight_lesser or wormlight)` (`12t`) |
| `18` | `EAT_HEAL_QUICK` | `!busy && !attacking && heal_allowed && hp < 148 && quick_heal_cnt > 0` | `UseItemFromInvTile(EAT, trailmix > butterflymuffin > blue_cap > butterflywings)` (`12t`) |
| `19` | `EAT_HEAL_MEAT` | `!busy && !attacking && heal_allowed && hp < 148 && slow_heal_cnt > 0` | `UseItemFromInvTile(EAT, perogies > meat_dried > smallmeat_dried)` (`30t`) |
| `20` | `PLAY_PANFLUTE` | `!busy && allow_panflute && panflute_uses > 0 && >=1 awake mob <= 15.0 u with species NOT in PANFLUTE_IMMUNE_SPECIES` *(legal during non-busy `"attack"`, cancels swing!)* | `UseItemFromInvTile(PLAY, panflute)` (`30t` AoE, `52t` busy) |
| `21` | `CRAFT_TORCH` | `!busy && !attacking && allow_incombat_craft && can_craft_torch` | `MakeRecipeFromMenu(torch)` (`30t`; mask `build_pre`/`loop` as busy!) |
| `22` | `CRAFT_FOOTBALLHAT` | `!busy && !attacking && allow_incombat_craft && can_craft_hat` | `MakeRecipeFromMenu(rope or footballhat)` (`30t`) |
| `23` | `CRAFT_ARMORWOOD` | `!busy && !attacking && allow_incombat_craft && can_craft_armorwood` | `MakeRecipeFromMenu(rope or armorwood)` (`30t`) |
| `24..39` | **`ATTACK(slot_k)`** (`k=0..15`) | `!busy && (attacking \|\| swing_cd <= 0) && mode != EVADE_AND_ESCAPE && mob[k].valid && mob[k].can_attack && mob[k].can_see && (mode != DEFEND_ONLY \|\| mob[k].targeting_player \|\| mob[k].hostile \|\| mob[k].is_goal_target)` | Mid-swing in melee range -> `AttackButton(target, force, nil, false, true)`; else -> `LeftClick(ATTACK, tx, tz, target, true, controlmods, true)` (`controlmods=2` for neutral species!) |

### 4.4 Entity-Attention + GRU Pointer Architecture (`sim/combat_train/model.py`)
- `ego_enc = MLP(cat(self_state[60], goal_cond[12], CircularConv1D_or_MLP(rays_16[16,4])))` -> `d_model = 128`.
- `mob_embs[16, 128] = MLP(cat(mob_tokens[:, 2:32], Emb_species(40, 24)))` (key padding mask from `mob_tokens[:, 0] == 0`).
- `haz_embs[12, 128] = MLP(cat(hazard_tokens[:, 2:16], Emb_kind(18, 16)))` (key padding mask from `hazard_tokens[:, 0] == 0`).
- 2-layer 4-head masked Transformer over `[ego_token, mob_embs[16], haz_embs[12]]` -> `ego_ctx[128]` + contextualized `mob_ctx[16, 128]`.
- `h_t = GRU(cat(ego_enc, ego_ctx), h_{t-1})` (`H = 256`).
- `move_logits[17] = Linear(256, 17)` (masked by `move_mask[17]`).
- `verb_logits[40] = cat(Linear(256, 24), (W_q(h_t) @ W_k(mob_ctx)^T) / sqrt(d_k))` (masked by `verb_mask[40]`).
- `value = Linear(256, 1)` (critic head; optional privileged critic during training ONLY if strictly kept out of actor `obs[840]`, default symmetric actor-critic).

### 4.5 Rust C-ABI (`sim/dst-combat-sim/src/ffi.rs`) & HTTP `/act` JSON (`127.0.0.1:8769`)
- **Zero-Copy C-ABI (`#[no_mangle] extern "C"`):**
  - `combat_pool_create(cfg_json_ptr: *const u8, cfg_json_len: usize, arena_bank_ptr: *const u8, arena_bank_len: usize, num_envs: usize, num_threads: usize) -> *mut CombatPool`
  - `combat_pool_destroy(pool: *mut CombatPool)`
  - `combat_pool_reset(pool: *mut CombatPool, seeds_ptr: *const u64, obs_out: *mut f32, move_mask_out: *mut u8, verb_mask_out: *mut u8)` (`obs_out[N * 840]`, `move_mask_out[N * 17]`, `verb_mask_out[N * 40]`)
  - `combat_pool_step(pool: *mut CombatPool, moves_in: *const u8, verbs_in: *const u8, obs_out: *mut f32, move_mask_out: *mut u8, verb_mask_out: *mut u8, rew_out: *mut f32, done_out: *mut u8, info_out: *mut StepInfo)`
  - `combat_schema_hash() -> u64` (`COMBAT_OBS_SCHEMA_HASH`), `combat_engine_fingerprint() -> u64` (`COMBAT_ENGINE_FINGERPRINT`), `combat_abi_dims(out: *mut AbiDims)` (`obs_dim=840, move_actions=17, verb_actions=40, num_species=40, num_hazard_kinds=18, num_unified_anims=10`).
- **`StepInfo` (`#[repr(C)]`, 64 bytes/env):** `won: u8, died: u8, escaped: u8, timed_out: u8, hits_taken: u16, hits_landed: u16, kills: u16, mobs_remaining: u16, hp_end: f32, dmg_taken: f32, armor_lost: f32, steps: u32, scenario_id: u32, arena_id: u32, illegal_action_attempts: u16, flags: u16, reserved: [u32; 6]`.
- **Loopback HTTP Server (`http://127.0.0.1:8769`, `Host` strictly `127.0.0.1:8769`/`localhost:8769`, `Origin` -> `403`):**
  - `GET /health`: `{ ok, ckpt, ckpt_sha256, obs_schema_version: "combat_v1", obs_dim: 840, move_actions: 17, verb_actions: 40, num_species: 40, num_hazard_kinds: 18, obs_schema_hash, engine_fingerprint, device, episode_id, episode_steps, last_latency_ms }`.
  - `POST /reset`: clears `CombatObsTracker` + GRU hidden state.
  - `POST /act`: accepts `10 Hz` client JSON snapshot (`session`, `sim_t`, `seq`, `lc`, `world`, `goal`, `p` incl. `wetness`, `electrocuted`, `frozen`, `carrying_meat`, `rays16`, `mobs[]`, `hazards[]`, `rpcs[]`); returns `{ ok, active, episode_id, step, move, move_dx, move_dz, verb, verb_name, target_id, legal_verbs, latency_ms }`. Whenever `verb >= 24`, `"target_id"` carries the exact GUID of `mob_tokens[verb - 24]`.
- **Live Adapter & MCP Integration Invariants (`mod/modmain.lua` & `src/`):**
  - Separate `build_combat_frame` + `combat_rl` (`8769`) from AG `build_arena_frame` + `rl_policy` (`8767`) and legacy `combat.lua`.
  - Whitelist projectile/AoE FX (`bishop_targeting_fx`, `bishop_charge2_fx`, `ruinsnightmare_horn_attack`, `spider_web_spit*`, `monkeyprojectile`, `warningshadow`, `cavein_*`, `houndfire`, `fire`) BEFORE skipping `"FX"`.
  - Enforce monotonic `req_id`, `move_hold_req_id` pre-dispatch move filter, `< 1 s` out-of-order frame drop without GRU reset, `rot_rad = -math.radians(rot_deg)`, `active_item` cursor overflow cleanup, and `build_pre`/`build_loop` busy masking.
  - Thin client-side ambush trigger arms `defend_only` locally if attacked/targeted within `10 u` during MCP lag/disconnect; `bridge.mjs` suspends active task deadlines during `combat_rl` encounters; terminal handoff receipt returns `outcome`, `end_reason`, `confirmed_kills`, `health_before/after`, `displaced_backpack_id`, `ground_lantern_id`, `ground_torch_ids`, `steps` for immediate `tasks.mjs` gear/light/loot recovery.

---

## 5. Arena Binary Ingestion Contract (`DSTCA001` v1)

Rust `sim/dst-combat-sim` loads `.local/combat_arenas/{train,val,test}.bin` directly with zero allocation, matching [extract_arenas.py](../sim/combat_train/extract_arenas.py) and `.local/combat_arenas/manifest.json` byte-for-byte.

### 5.1 Binary Layout (Little-Endian, `#[repr(C)]`, Zero Padding)

| Section | Offset / Stride | Struct Layout | Exact Fields |
|---|---|---|---|
| **File Header** | Offset `0`, **`64 B`** | `<8s12I8s` | `magic: [u8; 8]` (`b"DSTCA001"`), `version: u32` (`1`), `split: u32` (`0..2`), `num_arenas: u32`, `num_obstacles: u32`, `num_lights: u32`, `num_webs: u32`, `num_spawns: u32`, `arena_stride: u32` (`1600`), `obstacle_stride: u32` (`16`), `light_stride: u32` (`16`), `web_stride: u32` (`16`), `spawn_stride: u32` (`16`), `reserved: [u8; 8]` |
| **Section 1: `ArenaRecord[]`** | `64 + i * 1600`, **`1600 B`** (8-byte aligned) | `<IBBBBfffffI8I` (`64 B`) + `3 × <64Q` (`1536 B`) | `id: u32`, `split: u8`, `shard: u8`, `source: u8`, `archetype: u8`, `size_u: f32` (`64.0`), `grid_res: f32` (`1.0`), `origin_x: f32` (`-32.0`), `origin_z: f32` (`-32.0`), `passable_frac: f32`, `source_world_id: u32`, `obs_off: u32`, `obs_cnt: u32`, `light_off: u32`, `light_cnt: u32`, `web_off: u32`, `web_cnt: u32`, `spawn_off: u32`, `spawn_cnt: u32`, `passable_grid: [u64; 64]`, `road_grid: [u64; 64]`, `web_grid: [u64; 64]` |
| **Section 2: `ObstacleRec[]`** | Contiguous after arenas, **`16 B`** | `<fffBBH` | `x: f32`, `z: f32`, `radius: f32`, `kind: u8` (`0..6`), `flags: u8`, `reserved: u16` |
| **Section 3: `LightRec[]`** | Contiguous after obstacles, **`16 B`** | `<fffBBH` | `x: f32`, `z: f32`, `radius: f32`, `kind: u8` (`0..9`), `flags: u8`, `reserved: u16` |
| **Section 4: `WebRec[]`** | Contiguous after lights, **`16 B`** | `<fffBBH` | `x: f32`, `z: f32`, `radius: f32`, `kind: u8` (`0..3`), `flags: u8`, `reserved: u16` |
| **Section 5: `SpawnRec[]`** | Contiguous after webs, **`16 B`** | `<fffBBH` | `x: f32`, `z: f32`, `clearance: f32`, `role: u8` (`0..2`), `flags: u8`, `reserved: u16` |

- **Bitgrid Coordinate Rule:** Local box is `[-32.0, 32.0) × [-32.0, 32.0)` at `1.0 u` cells. Cell index: `ix = floor(x + 32.0)` (`0..63`), `iz = floor(z + 32.0)` (`0..63`). Bit test: `(grid[iz] >> ix) & 1 != 0`. Out-of-bounds cells are impassable (`false`).
- **Exact Enums & Bitflags:**
  - `split`: `0=train, 1=val, 2=test`; `shard`: `0=surface, 1=caves`; `source`: `0=map_dataset_10k, 1=worldgen_save, 2=procedural_benchmark`.
  - `archetype` (`0..14`): `0=surface_open_field`, `1=surface_coast`, `2=surface_road`, `3=surface_forest`, `4=surface_rocky`, `5=surface_savanna`, `6=surface_swamp`, `7=surface_pig_village`, `8=surface_spider_nest`, `9=caves_mud`, `10=caves_fungal`, `11=caves_stalagmite`, `12=caves_ruins_room`, `13=caves_labyrinth_bridge`, `14=caves_bunny_village`.
  - `obstacle_kind` (`0..6`): `0=tree, 1=rock, 2=pillar, 3=structure, 4=statue_wall, 5=pond, 6=small_blocker`.
  - `obstacle_flags`: `1=destructible`, `2=charge_barrier`, `4=water_hazard`, `8=small_obstacle`, `16=spawner`, `32=non_solid`. *(Rust Rook charge destroys obstacles with `destructible` set and stops on `charge_barrier`; `non_solid` obstacles do not block movement or rays.)*
  - `light_kind` (`0..9`): `0=flower_cave_single, 1=flower_cave_multi, 2=nightmarelight, 3=nightmarefissure, 4=campfire, 5=pigtorch, 6=lava_pond, 7=mushtree_glow, 8=wormlight_plant, 9=cavelight`. `light_flags`: `1=always_on, 2=flower_cycle, 4=nightmare_cycle`.
  - `web_kind` (`0..3`): `0=spiderden_creep, 1=spiderhole_creep, 2=dropperweb_creep, 3=web_turf`. `web_flags`: `1=triggers_spawn`.
  - `spawn_role` (`0..2`): `0=player_or_any, 1=mob_spawn, 2=anchor_center`. `spawn_flags`: `1=on_road, 2=on_web, 4=in_light`.

### 5.2 Verified `.local/combat_arenas/` Bank Provenance (Strictly Split-Disjoint)

- **`manifest.json` SHA-256:** `2934713133f1b2eba268988382849663128a0bcee633aba6c5cdebabe21208fe` (`4,552` total arenas; `map_dataset` `taxonomy_hash = 3ad1b680272899b5`, `splits.json` SHA-256 `20167f98...`; zero map/world overlap across splits).
- **`train.bin` (`7,526,576 B`, SHA-256 `5bf889f94054302efcfc7b9f45ec349f23df736755c0b295c5a2399bc7a8094b`):** `3,206` arenas (`1,612` surface / `1,594` caves; `1,800` `map_dataset_10k` + `1,280` `worldgen_save` + `126` `procedural_benchmark`; `76,062` obstacles, `19,676` lights, `2,878` webs, `51,191` spawns).
- **`val.bin` (`1,590,240 B`, SHA-256 `5e9926766fd8b8733e6cae596bc40974b70dec34c3fc60fe6713d9383fc72cda`):** `673` arenas (`340` surface / `333` caves; `240` `map_dataset_10k` + `384` `worldgen_save` + `49` `procedural_benchmark`; 7 canonical benchmarks IDs `3830, 3837, 3844, 3851, 3858, 3865, 3872`).
- **`test.bin` (`1,574,528 B`, SHA-256 `971a96df39c569fd4e0f57ce176aebcee31228e921c3262baa02fc40c4585095`):** `673` arenas (`340` surface / `333` caves; `240` `map_dataset_10k` + `384` `worldgen_save` + `49` `procedural_benchmark`; 7 canonical benchmarks IDs `4503, 4510, 4517, 4524, 4531, 4538, 4545`).

---

## 6. Phase 2 `$0` Adversarial Truth Gate Checklist (`sim/combat_train/tests/truth_gate.py`)

**HARD GATE:** ZERO cloud GPU spend (`>$10`) is permitted until ALL **8 automated local `$0` invariants** pass with `0` warnings and `0` skips:

1. **Invariant 1 — Full-Roster & Survival-Kit Milestone Reachability (`count > 0` via legal RL ops only):**
   - Scripted oracle using ONLY legal `(move_17, verb_40)` actions kills every active combat species (`0..16, 18..38`, all `37` non-trivial species + `butterfly` `17`), verifying exact expected hit counts, special states, and survival kit actions:
     - `bishop` reticle dodge + `18f` lingering blast damage/electrocute (`60` dry / `100` wet).
     - `ruinsnightmare` F16/F20 melee + 75% double-horn pincer spawn & dodge + `0` sanity on kill vs `terrorbeak` `+33` / `crawlinghorror` `+15`.
     - `firehound` `3× houndfire` DPS & `icehound` double-death freeze at `4` coldness.
     - `spider_spitter` `64f` spit cadence, `spider_hider` `75%` shell DR, `spider_dropper` `110f` drop + `60f` leap.
     - `slurtle`/`snurtle` `95%` shell DR + `8s` `300 dmg` fire explosion.
     - `slurper` `headslurp` helmet knock-off + `0t` `DETACH_HEAD` + `PICKUP_GROUND_GEAR`.
     - `frog` inventory-item steal + `PICKUP_GROUND_GEAR`.
     - `bunnyman` `8 u` meat/Pierogi aggro + `<33.3%` flee + non-cancellable `10f` `hit`.
     - `worm` `"invisible"` untargetable burrow + `"nohit"` `64f` bite (`39f` punish).
     - `rook` `paw_loop` F15 lock, `MAX_RUN_CANCELS=3`, `45` player / `90` non-chess collateral, `destructible` obstacle shatter.
     - `beefalo` 2-mob herd split (`6.0 s` miss reset vs `30 u` hit-only `ShareTarget`).
     - `frankenpig` Pan Flute immunity (`verb_mask[PLAY_PANFLUTE] == 0` when only `frankenpig`/immune mobs present) vs `werepig`/`bishop`/`monkey_nightmare` `20 s` deep sleep.
     - Full kit reachability: weapon swap (`axe`/`spear`/`hambat`/`pickaxe`), `armorwood`+`footballhat` `50/50` wear split, lantern drop/refuel/pickup, torch toss/pickup, glowberry `1.95 u` pinhole, `quickeat` (`12t`) vs `meat eat` (`30t`), in-combat `CRAFT_TORCH`/`FOOTBALLHAT`/`ARMORWOOD`, and `EVADE_AND_ESCAPE` clean disengage.
2. **Invariant 2 — Lag-Comp-OFF RTT Queue & Cancel Parity:**
   - Assert FIFO latency queue at `150–220 ms` (`5–7` ticks): moving during F0..7 aborts swing (`0` dmg); moving at F8+ cancels follow-through after damage lands; `chainattack_cb` fires at F13/F14; `build_pre`/`build_loop` F4..29 masks verbs so crafts succeed rather than self-cancelling.
3. **Invariant 3 — Zero-Takeover Invariant (`0.0%`):**
   - Across `100` full-horizon (`0 -> T_end`) episodes covering all 4 `GOAL_MODE`s and all 15 arena archetypes, verify `0.0%` hidden auto-play, zero synthetic AFK wins, and zero illegal forced resets.
4. **Invariant 4 — Strict Zero-Cheat & Client-Visibility Differential Test:**
   - Clone simulator state, perturb hidden mob HP (while keeping `> 0`), hidden attack cooldown, hidden `damagetaken` shell counter, hidden `runcancels`, and server RNG seed; assert **`max(|obs_A - obs_B|) == 0.0`** and **`verb_mask_A == verb_mask_B`**! Verify ZERO un-replicated SG tags (`hit`, `jumping`, `running`, `caninterrupt`) leak into `obs`.
5. **Invariant 5 — Random-Floor Sanity Alarm (`Random < Fair AI`):**
   - Run uniform-random legal policy over the full Val eval matrix (`150–220 ms` RTT): assert `Random` win rate `< 5%` across non-trivial singles/groups/waves (auto-HALT if any combat scenario is trivially winnable by random moves).
6. **Invariant 6 — Terminal-Once, `alive_mask`, Determinism & Tick Equivalence:**
   - Terminal reward fires at most once per episode; dead/terminal frames emit `move_mask == 0` & `verb_mask == 0`; zero NaN/Inf across `100,000` fuzzed steps; `step_ticks(3) == 3 × step_single_tick()` bit-for-bit; multi-thread pool == single-thread execution bit-for-bit for identical seeds.
7. **Invariant 7 — Binary, Arena & Schema SHA Lock:**
   - Verify `combat_schema_hash()`, `combat_engine_fingerprint()`, `combat_abi_dims()` (`840/17/40/40/18/10`), and `DSTCA001` bank SHA-256 (`train.bin`, `val.bin`, `test.bin`) match manifest & Python constants; assert intentional mismatch aborts startup immediately.
8. **Invariant 8 — Rust ↔ Python Obs Parity & Visual Verifier Live Check:**
   - Compare Rust `obs.rs` against Python `CombatObsTracker` across `1,000` diverse snapshots (including `proj > 0` obstacle-hug, `rot_rad = -rad(rot)`, monotonic `state_elapsed` flips, bishop FX, rook charge lane, `frankenpig` Pan Flute mask): assert **`max(|obs_rs - obs_py|) < 1e-5`** and **100% mask equality**. Verify HTML5 replay viewer (`sim/combat_viewer`) renders all arenas, mobs, hazards, and 16-ray overlays live in browser with zero console errors / zero 404s.

---

## 7. 3-Stage Curriculum, Stratified Eval Matrix & Acceptance Bars

### 7.1 Strictly Disjoint Seed & Arena Partitions

| Partition | Arena Bank (`.local/combat_arenas/`) | Episode Seeds | Usage Policy |
|---|---|---|---|
| **Train** | `train.bin` (`3,206` arenas; `0` overlap) | `[0 .. 999_999]` | Online RL training + curriculum sampling + PFSP/hard-scenario weighting |
| **Validation** | `val.bin` (`673` arenas; 7 canonical benchmarks `3830..3872`) | `[1_000_000 .. 1_999_999]` | Periodic async eval, hyperparameter selection, Behavior Runner 4-table diagnostics |
| **Locked Final Test** | `test.bin` (`673` arenas; 7 canonical benchmarks `4503..4545`) | `[2_000_000 .. 2_999_999]` | **LOCKED.** Run ONLY after fresh-context `BehaviorChecker` returns `PASS` on Val! |

### 7.2 3-Stage Training Curriculum (`120–260 ms` Randomized RTT + Jitter)

- **Stage 1 — Full-Roster Singles Mastery (`ENGAGE_TARGET` & `DEFEND_ONLY`):**
  - **Species:** All active singles across overworld, caves, clockworks, shadows, and minor mobs (`spider`, `spider_warrior`, `spider_hider`, `spider_spitter`, `spider_dropper`, `tallbird`, `beefalo`, `werepig`, `frankenpig`, `hound`, `firehound`, `icehound`, `merm`, `bee`, `killerbee`, `frog`, `bunnyman`, `bunnyman_beardlord`, `slurtle`, `snurtle`, `worm`, `monkey_normal`, `monkey_nightmare`, `knight`, `knight_nightmare`, `bishop`, `bishop_nightmare`, `rook`, `rook_nightmare`, `crawlinghorror`, `crawlingnightmare`, `terrorbeak`, `nightmarebeak`, `ruinsnightmare`, `bat`, `slurper`, plus `butterfly`/`mole` opportunistic targets).
  - **Kit Matrix:** Weapons `{axe, goldenaxe, spear, hambat (fresh 0.25..1.0), pickaxe}` × Armor `{armorwood, footballhat, armorwood+footballhat, spare armor re-equip}` × Arenas `{open_field benchmark + real 10k/worldgen surface & cave arenas}` × Spawn states `{idle/neutral warmup, patrol, taunt, pre-aggroed, ambush}` × Light `{day, dusk, night w/ lantern/torch/campfire}`.
  - **Exit Gate to Stage 2:** Val singles win rate `>= 92%` across all strata, zero dead/buried core verbs.
- **Stage 2 — Tactical Groups, Herds, Special Mechanics & Escape (`ALL 4 GOAL_MODES`):**
  - **Groups & Herds:** `3× spider`, `2× spider + spider_warrior`, cave spider mixes (`hider + spitter`, `dropper` ambush on web bridge), **`beefalo_pair` daylight** and **`beefalo_pair_dusk` crossing into night** (zero hits on pursuing pair before `> 30 u` split!), `shadow_pair` (`crawlinghorror + terrorbeak`), `shadow_trio`, `clockwork_pair` (`bishop + knight`), `knight + rook` spacing (operator rule: back off when both engage!), `2× werepig`, `3× bat` (`TeamLeader` orbit), `3× frog` (item steal + recovery), `2× bunnyman` (meat aggro + low-HP chase).
  - **Special Kit & Survival Stressors:** Dark/night fights requiring `DROP_LANTERN`, `TOSS_TORCH`, `REFUEL_LANTERN`, `EAT_GLOWBERRY` (`1.95 u` pinhole), `CRAFT_TORCH` / `CRAFT_FOOTBALLHAT` / `CRAFT_ARMORWOOD` under pressure, `DETACH_HEAD` + helmet recovery vs `slurper`, `PLAY_PANFLUTE` crowd control (with immune `frankenpig`/`worm`/`shadow`/`slurtle` distractors!), zero-heal (`heal_allowed=0`) vs emergency heal (`quickeat` vs `perogies`), and `EVADE_AND_ESCAPE` with explicit `flee_bearing` against fast pursuers (`7–10 u/s`).
  - **Exit Gate to Stage 3:** Val singles `>= 95%` (`<= 1.0` avg hits), Val groups `>= 88%`.
- **Stage 3 — Waves, Endurance & Mixed Ruins Clutter (PFSP Hard-Slice Mining):**
  - **Waves:** Surface hound waves (`3–7` mixed `hound` + `firehound` + `icehound` testing fire avoidance & 2-icehound freeze avoidance); Cave depthworm waves (`2–5` staggered emerging worms).
  - **Clockwork Endurance:** `clockwork_trio` (`bishop + knight + rook`) with `2× axe` (`102` hits required -> mandatory mid-fight spare axe swap!) and `rook` friendly-fire / destructible-obstacle awareness.
  - **Mixed Ruins Clutter:** `caves_ruins_room` & `caves_labyrinth_bridge` arenas with pillars, webs, ambient `flower_cave`s, darkness/nightmare phase, `nightmare_monkey` pack + `bishop_nightmare` + `rook_nightmare` + `ruinsnightmare` / `nightmarebeak` + `slurper`!
  - **Sampling:** Mix `30%` Stage 1 + `35%` Stage 2 + `35%` Stage 3 with PFSP overweighting any species/scenario below acceptance bar so singles never regress.

### 7.3 Stratified Evaluation Matrix & Quantitative Acceptance Bars

All evaluation scores are reported **stratified by tier AND per-species/per-archetype** at **`150–220 ms` RTT (Lag Compensation OFF)** on **Val** (during development) and **Locked Test** (final certification), with `heal_allowed = false` on all zero-heal `COMBAT_TRIALS.md` parity fixtures:

| Eval Tier | Stratified Scenario Slices | Win / Survival Bar | Damage / Quality Bar |
|---|---|---:|---|
| **Tier 1: Singles** | All 37 active combat species × `{axe, spear, hambat}` × `{open benchmark, real cluttered arenas}` × `{neutral warmup, pre-aggro}` | **`>= 95%`** overall (`>= 90%` min on every single species!) | **`<= 1.0` avg hits received**; `0` broken armor in standard trials |
| **Tier 2: Groups & Herds** | `3× spider`, `2× spider + warrior`, cave spider mixes, `beefalo_pair` (day & dusk->night), `shadow_pair`/`trio`, `clockwork_pair`/`trio` (2-axe swap), `knight+rook`, `3× bat`, `2× bunnyman`, `slurper` detach, `panflute` crowd control | **`>= 90%`** overall | **`<= 2.0` avg hits** on standard groups; **`0` hits on pursuing beefalo pair before `> 30 u` (`> 39.9 u` Spring) split**; `100%` `slurper` detach & gear recovery |
| **Tier 3: Waves, Ruins & Escape** | Mixed hound waves (`hound`/`firehound`/`icehound`), `2–5` depthworm waves, mixed Ruins pillar/web rooms (clockworks + nightmare monkeys + `ruinsnightmare` + darkness), `EVADE_AND_ESCAPE` (`flee_bearing`) | **`>= 85%`** overall | Zero `icehound` double-freeze deaths; zero Charlie darkness deaths; clean `EVADE_AND_ESCAPE` disengage |
| **Tier 4: Live Steam Parity Gate** | Controlled `scripts/combat-trial.mjs` (`127.0.0.1:8769`, Lag Comp OFF) + ordinary survival MCP handoffs | Matches/beats all [COMBAT_TRIALS.md](COMBAT_TRIALS.md) series | Only after Tier 4 passes may [combat.lua](../mod/scripts/dst_mcp/combat.lua) be deleted |

---

## 8. Phase 1 Ontology Verdict

- **Clean-Room Audit:** **PASS** (zero copied Klei Lua code across all four `docs/COMBAT_ONTOLOGY*.md` files; all constants verified in memory against DST Build `768999`).
- **Cross-Doc Parity & Discrepancy Reconciliation:** **PASS** (all 8 factual discrepancies reconciled and peer fix notices sent to source authors; `DSTCA001` v1 binary arena bank verified `4,552` arenas, `8/8` tests passing).
- **Contract Freeze:** **PASS — READY FOR PHASE 2** (`sim/dst-combat-sim`, `sim/combat_train`, `sim/combat_viewer`, `mod/modmain.lua`, and `src/` may now build directly against `combat_v1` in this document).
