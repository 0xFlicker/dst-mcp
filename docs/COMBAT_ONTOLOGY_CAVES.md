# Cave, Ruins & Shadow Mob Combat Ontology (30 Hz Simulator Spec)

Clean-room 30 Hz technical specification for cave, ruins, clockwork, and shadow mobs in **Don't Starve Together (DST Build 768999)**, audited in memory from `data/databundles/scripts.zip` and `data/anim/*.zip` (`anim.bin` frame counts) for building `sim/dst-combat-sim` (replacing `mod/scripts/dst_mcp/combat.lua`).

- **Tick rate**: `30 Hz` (`1 frame = 1/30 s ≈ 0.03333 s`; `FRAMES = 1/30`).
- **Player baseline (Wilson)**: `physics_radius = 0.5`, base `runspeed = 6.0 u/s` (`3.6 u/s` = `0.6x` `slowmultiplier` on spider creep, `scripts/components/locomotor.lua:305, 637`), unarmed/melee `attackrange = 2.0–3.0` depending on weapon, `scarytoprey` tag present (`scripts/prefabs/player_common.lua:2454`).
- **Scope**: Authoritative server mechanics (needed to simulate DST faithfully) are strictly separated from **client-visible observables** (the only inputs the RL policy may read on the live Steam client). No verbatim Klei Lua source is reproduced in this document; all citations reference internal paths within `scripts.zip`.

---

## 0. Master Sim-to-Real Surprises & Cross-Reference Audit

Before diving into per-species tables, the following verified Build 768999 behaviors diverge sharply from common intuition, legacy DST wikis, or existing repo code (`mod/scripts/dst_mcp/combat.lua`, `sim/dst-ag-sim/src/shadows.rs`, `sim/dst-ag-sim/src/spiders.rs`, `sim/dst-ag-sim/src/config.rs`):

| # | Species | Verified DST Build 768999 Ground Truth | Trap / Discrepancy in Existing Repo or Common Lore |
|---|---|---|---|
| 1 | **`bishop` / `bishop_nightmare`** | **Modern rework uses ZERO projectile.** Casts a tracking ground reticle (`bishop_targeting_fx`) for `1.0s` (`30f`: tracks ~25f with decaying gain, locks final ~5f), then fires a stationary electric AoE blast (`bishop_charge2_fx`) at Frame 31 (`atk2_pst` F1) of radius `2.0 + r_target` (`2.5u` vs Wilson) that **lingers active for 18 frames (`0.60s`)**. Deals `40` base electric damage -> **`60 dmg` dry (`1.5x`) to `100 dmg` soaked (`2.5x`)** + `0.8s` electrocute stun (`20 dmg` insulated). | Legacy `bishop_charge` projectile code is unreachable (`SGbishop.lua:252` is overwritten by L287). `combat.lua:1173` already tracks `bishop_targeting_fx` and `bishop_charge2_fx`, using `splash = 2 + r + 0.25`. |
| 2 | **`crawlingnightmare`, `nightmarebeak`, `ruinsnightmare`** | Fissure/Nightmarelight creatures (`nightmarecreature.lua`) target players regardless of sanity, **never deaggro when sane**, and **grant `0` sanity on kill** (`onkilledbyother` is never wired despite `sanityreward` fields in the table!). Only sanity-spawned `crawlinghorror` (`+15`) and `terrorbeak` (`+33`) restore sanity (`shadowcreature.lua:258`). | `sim/dst-ag-sim/src/shadows.rs` models sanity shadows (`crawlinghorror`/`terrorbeak`) accurately on frames/ranges, but `sim/dst-combat-sim` must NOT award sanity for killing `crawlingnightmare`, `nightmarebeak`, or `ruinsnightmare`. |
| 3 | **`ruinsnightmare`** | `850 HP`, `3.5u` melee range (`4.0u` vs Wilson), `physics_radius = 2.0`. Moving melee shifts impact from Frame 16 (`atk_pre` 6f) to **Frame 20 (`atk_walk_pre` 10f)**. Melee dash velocity occurs **ONLY when shadow rifts are active** (`planarentity ~= nil`). On `attacked` outside attack/hit, **75% chance** spawns two opposite-side `ruinsnightmare_horn_attack` pincers (`10u` out, accelerating `5.5 -> 13.5 u/s`, hit radius `1.25 + r_target` offset `0.4u` forward) while body is hidden/`"invisible"` until `1.0s` after pincers collide. | `combat.lua:39` puts `ruinsnightmare` in `avoidance_species` outside the AG arena and watches `ruinsnightmare_horn_attack` (`combat.lua:2681`), and correctly notes F16 vs F20 at `combat.lua:3249`. |
| 4 | **`spider_spitter` & `monkey` (ranged)** | Neither `SGspider.lua:375` (`spitter_attack`) nor `SGmonkey.lua:161` (`throw`) calls `combat:StartAttack()` or `RestartCooldown()`! Pure ranged spits fire every **`64f` (`2.133s` = `spit` 33f + `taunt` 31f)** rather than `5..7s`; monkey poop throws fire every **`29f` (`0.967s`)** (limited by RunAway & 3 poop ammo). `SPIDER_SPITTER_ATTACK_PERIOD` (`5..7s`) only triggers after a `<= 2.0u` melee bite! | Naive simulators applying `attack_period = 5..7s` to spitter ranged attacks will drastically under-represent spitter fire rate (more than 2.5x too slow!). |
| 5 | **`spider_dropper` & `spider_warrior`** | Dropper ceiling entrance is `enter` (`79f`) + `taunt` (`31f`) = **`110f` (`3.667s`)** of `busy` state. Warrior/dropper leap is `warrior_atk` (`29f`, lunge `20 u/s` F8..F20, impact F19) + `taunt` (`31f`) = **`60f` (`2.000s`)** total busy time. | `sim/dst-ag-sim/src/config.rs:106` uses `SPIDER_DROPPER_DROP_SECS = 0.60` (`18f`) instead of `110f`, and `SPIDER_WARRIOR_LEAP_TOTAL_TICKS = 40` instead of `60f` (`29 + 31`). |
| 6 | **`bunnyman` (Beardlord form)** | `beardbunnymanbrain.lua` is **unused** (`--Unused, not maintained`), and `BEARDLORD_DAMAGE=60` / `BEARDLORD_ATTACK_PERIOD=1` / `BEARDLORD_PANIC_THRESH=0.25` in `tuning.lua` are **NEVER applied**. Beardlord has **identical combat stats** (`200 HP`, `40 dmg`, `2s` period, `0.333` flee threshold) to normal bunnyman — only visual build (`sanity <= 0.40`), `-40/min` sanity aura, loot, and staying out during `iscaveday` change. | Modeling beardlords with `60 dmg` / `1s` period is a classic wiki/single-player myth in DST. Also note bunnymen **stutter-step**: effective run speed is `2.4 u/s` (4/10 frames at `6 u/s`), NOT `6 u/s`! |
| 7 | **`slurtle` & `snurtle`** | `SGslurtle.lua:128` hardcodes `SLURTLE_SHELL_ABSORB` (`0.95` = **95%**) in the `shield` state for **both** slurtle and snurtle (`SNURTLE_SHELL_ABSORB = 0.80` is unused!). Both have **stutter-step walk** (active 8/21 frames -> `1.14 u/s` slurtle, `1.52 u/s` snurtle) and **NO `sleeper` component** (Pan Flute immune). | Slurtle shell requires **2.0s** without hits to exit; hitting a shelled slurtle resets the 2s timer and only deals 5% damage. Burning to completion (`8s`) triggers a **`300 dmg`, `3u` radius** explosion. |
| 8 | **`worm` (Depthworm)** | Burrowed/moving/luring states carry the **`"invisible"`** state tag -> **completely untargetable and invulnerable** (`combat_replica:CanTarget == false`). Vulnerable ONLY during emerged states (`attack` 64f, `taunt` 62f, `eat` 94f, `action` 45f), and `attack` holds **`"nohit"`** for its entire 64f (cannot be hit-stunned during bite!). Impact is Frame 25 (`75 dmg`), leaving **39 frames (`1.30s`)** post-bite to punish before returning underground. Pan Flute immune. | `combat.lua:28,182` only dodges `worm` (`atk` F<25) as a passage pursuer; it does not currently fight depthworms. |
| 9 | **`knight` / `bishop` / `rook` (`_nightmare` vs surface)** | Combat stats, ranges, speeds, and stategraphs are **identical** between surface and `_nightmare` variants. Differences: surface clockworks have **out-of-combat health regen** (`15 HP / 3s` after `6s` out of combat); `_nightmare` variants have **no regen**, tags `"cavedweller"` + `"shadow_aligned"`, and `AcidInfusible = WEAKER` (`0.85x` dmg/spd, `1.25x` dmg taken). All 6 stutter-step walk (`3.0 u/s` effective) and **ARE Pan Flute sleepable** (`resistance = 3`, `20s`). | Rook deals **`90 dmg` to non-player mobs** vs **`45 dmg` to players** (`playerdamagepercent = 0.5`), and shatters any `workable` structure (including Ancient Pseudoscience Stations!) on collision at speed `>= 6.48 u/s`. |
| 10 | **`bat`** | **Zero vampire lifesteal** on the `bat` mob (lifesteal exists only on the player weapon `batbat`). Flies at `8.0 u/s` (ignores creep/ground mult). With **`>= 3` bats**, `TeamLeader` orbits player at `5u` and sends 1 (75%) or 2 (25%) bats every `3s`, dropping target after hitting. | `bat` has `50 HP` (2 axe hits / 1 fresh hambat hit) and `attackrange = 1.5, hitrange = 1.0` (`2.0u / 1.5u` vs Wilson), `HitArc = 180°`. |
| 11 | **`slurper`** | Rolls at `9.0 u/s` (faster than Wilson). `attack` (`37f`) lunges `20 u/s` over F20..30 (`6.67u`), deals `30 dmg` at F30 if `dist <= 2.0u`, and **unconditionally chains into `headslurp` (`24f`, `8 u/s` lunge F8..23)** if target can wear hats. At `headslurp` F24 (`dist <= 2.0u`), **drops Wilson's equipped helmet onto the ground and equips ITSELF into `EQUIPSLOTS.HEAD`**, draining `-3 hunger / 2s` until Wilson equips another hat or unequips/drops the head slot. | `slurper` attachment is NOT a stun/pin — Wilson can still move/attack, and ANY standard head-slot unequip or helmet re-equip drops the slurper back onto the ground (`slurper.lua:175-205`). |

---

## 1. Master Comparison Table (All 20 Target Prefabs)

Distances in DST world units (`1 tile = 4.0 u`). `Atk/Hit (vs Wilson)` adds Wilson's `0.5` physics radius where DST uses `CalcAttackRangeSq` / `CalcHitRangeSq` (exceptions noted where `IsNear` ignores physics radius).

| Prefab | HP | Base Dmg (vs Player) | Atk Period | Atk / Hit Range (+0.5 Wilson) | HitArc | Walk / Run Speed (Raw -> Eff.) | Phys Rad | Hit Recovery / Stunlock | Sanity Aura (/min) | Pan Flute Sleep (Res) | Key Client Tags |
|---|---:|---:|---:|---:|---:|---|---:|---|---:|---|---|
| `spider_hider` | 225 | 20 | 3.0s | 3.0 / 3.0 (3.5 / 3.5) | 360° | 3.0 / 5.0 | 0.5 | **Stunlock** (`hit_stunlock` 16f, except in `shield`) | -40 | Yes (2) | `monster`, `hostile`, `spider`, `spider_hider`, `cavedweller` |
| `spider_spitter` | 350 | 20 (melee & spit) | 5–7s melee / **2.13s** spit* | 5.0 / 3.0 melee (`<=2.0u` raw); spit hitdist `1.0+r` | 360° | 4.0 / 5.0 | 0.5 | Non-busy `hit` 16f (no stunlock) | -40 | Yes (2) | `monster`, `hostile`, `spider`, `spider_spitter`, `cavedweller` |
| `spider_dropper` | 400 | 20 | 4–6s | 6.0 / 3.0 (6.5 / 3.5); melee `<3.0u` raw | 360° | 4.0 / 5.0 | 0.5 | Non-busy `hit` 16f (no stunlock) | -40 | Yes (2) | `monster`, `hostile`, `spider`, `spider_warrior`, `cavedweller` |
| `bunnyman` (normal / beardlord) | 200 (+1.67/s regen) | 40 | 2.0s | 3.0 / 3.0 (3.5 / 3.5) | **180°** | 3.0 -> **1.6** / 6.0 -> **2.4** | 0.5 | `0.75s` cd, max **2** stunlocks (`hit` 10f `{busy}` only; `doattack` cannot interrupt `hit`) | 0 (normal) / **-40** (beardlord) | Yes (2) | `character`, `manrabbit`, `cavedweller` (never `monster`) |
| `slurtle` | 1200 | 25 (300 explode) | 4.0s | 2.5 / 2.5 (3.0 / 3.0) | **120°** | 3.0 -> **1.14** / — | 0.5 | Standard `0.75s` (`hit_out` 12f); none in `shield` | 0 | **IMMUNE** | `cavedweller`, `animal`, `slurtle`, `explosive` (+ `shell` in hide) |
| `snurtle` | 200 | 5 (passive; 300 explode) | — | — | — | 4.0 -> **1.52** / — | 0.5 | Standard `0.75s`; hides on `>10` dmg | 0 | **IMMUNE** | `cavedweller`, `animal`, `snurtle`, `explosive` (+ `shell` in hide) |
| `worm` | 900 | **75** | 4.0s | 3.0 / 3.0 (3.5 / 3.5) | 360° | 4.0 (underground) / — | 0.5 | **Unflinchable** in `attack` (`nohit`); `"invisible"` burrowed | -25 (0 in lure) | **IMMUNE** | `monster`, `hostile`, `worm`, `cavedweller` (+ `invisible` underground) |
| `monkey` (normal) | 125 | 0 poop (-10 san) / 20 melee vs mobs | 2.0s melee / **0.97s** throw* | 17.0 ranged (`hitdist 1.5+r`) / 3.0 melee | 360° | 7.0 / — (continuous) | 0.25 | Standard `0.75s` (`hit` 12f) | 0 | Yes (1) | `cavedweller`, `monkey`, `animal` |
| `monkey` (`nightmare`) | 125 | 20 (melee only) | 2.0s | 3.0 / 3.0 (3.5 / 3.5) | 360° | 7.0 / — (continuous) | 0.25 | Standard `0.75s` (`hit` 12f) | 0 | Yes (1) | `cavedweller`, `monkey`, `animal`, **`nightmare`**, **`shadow_aligned`** |
| `knight` / `knight_nightmare` | 900 (+5/s OOC surface only) | 40 | 2.0s | 2.5 / 2.75 (3.0 / 3.25) | 360° | 5.0 -> **3.0** / — | 0.5 | `0.75s` (`2.0s` while dodging!), `hit` 17f (`busy` off F11) | 0 | Yes (3) | `chess`, `knight`, `hostile`, `monster` (+ `cavedweller`, `shadow_aligned` on `_nightmare`) |
| `bishop` / `bishop_nightmare` | 900 (+5/s OOC surface only) | **40 electric** (60 dry / 100 wet / 20 insul.) | 4.0s | 8.0 cast; reticle `[3, 12]`; blast `2.0 + r` (`2.5u`) | AoE | 5.0 -> **3.0** / — | 0.5 | Melee: **always reacts** when not `busy` (`max_hitreacts=inf`); Proj: `1.5s` cd | 0 | Yes (3) | `chess`, `bishop`, `hostile`, `monster` (+ `cavedweller`, `shadow_aligned` on `_nightmare`) |
| `rook` / `rook_nightmare` | 900 (+5/s OOC surface only) | **90** (**45** vs player; 90 vs mobs) | 2.0s | Ram AoE `2.0 + r` (`2.5u`), front ±75°; no stationary melee | ±75° cone | 5.0 -> **3.0** / **16.0** charge | 1.5 | Melee: `OnAttacked(nil, inf)` cancels `run_start`/`run` while `runcancels < 3` (`ROOK_RUN_HIT_RECOVERY` commented out); `hit` **11f** (`busy` off F7) | 0 | Yes (3) | `chess`, `rook`, `hostile`, `monster` (`largecreature` surface only; `cavedweller`, `shadow_aligned` on `_nightmare`) |
| `crawlinghorror` | 300 | 20 | 2.5s | 3.0 / 3.0 (3.5 / 3.5) | 360° | 3.0 / — (ghost physics) | 1.5 | Teleports on ANY hit outside `attack`/`hit`/`noattack` | -100 (only w/ target & crazy) | **IMMUNE** | `shadowcreature`, `gestaltnoloot`, `monster`, `hostile`, `shadow`, `notraptrigger`, `shadow_aligned` |
| `crawlingnightmare` | 300 | 20 | 2.5s | 3.0 / 3.0 (3.5 / 3.5) | 360° | 3.0 / — (ghost physics) | 1.5 | Teleports on ANY hit outside `attack`/`hit`/`noattack` | **-100** (always) | **IMMUNE** | `shadowcreature`, `nightmarecreature`, `monster`, `hostile`, `shadow`, `notraptrigger`, `shadow_aligned`, `cavedweller` |
| `terrorbeak` | 400 | 50 | 1.5s | 3.0 / 3.0 (3.5 / 3.5) | 360° | 7.0 / — (ghost physics) | 1.5 | Teleports on ANY hit outside `attack`/`hit`/`noattack` | -100 (only w/ target & crazy) | **IMMUNE** | Same as `crawlinghorror` |
| `nightmarebeak` | 400 | 50 | 1.5s | 3.0 / 3.0 (3.5 / 3.5) | 360° | 7.0 / — (ghost physics) | 1.5 | Teleports on ANY hit outside `attack`/`hit`/`noattack` | **-100** (always) | **IMMUNE** | Same as `crawlingnightmare` |
| `ruinsnightmare` | 850 | 50 (+25 planar in rifts) | 1.5s | **3.5 / 3.5** (4.0 / 4.0) | 360° | 5.0 (6.5 rifts) / — | **2.0** | Hit outside `attack`/`hit`/`noattack`: **75% double-horn pincer**, 25% teleport | **-100** (always) | **IMMUNE** | Same as `crawlingnightmare` (+ `invisible` during `horn_attack`) |
| `bat` | 50 | 20 | 1.0s | **1.5 / 1.0** (2.0 / 1.5) | **180°** | **8.0** / 8.0 (flying) | 0.5 | Standard `0.75s` (`hit` 12f, `busy` off F10, `doattack` queued) | -25 (-40 acid) | Yes (3) | `cavedweller`, `monster`, `hostile`, `bat`, `scarytoprey`, `flying`, `ignorewalkableplatformdrowning` |
| `slurper` | 200 | 30 (+ head-attach) | 5.0s | 8.0 / 8.0 trigger; hit & attach **`<=2.0u` raw** (`IsNear`) | 360° | **9.0** / — (roll) | 0.5 | Standard `0.75s` (`hit` 12f) | -25 | Yes (1) | `cavedweller`, `slurper`, `monster`, `hostile`, `lightbattery` |

---

## 2. Shared Engine Mechanics (Simulator Core Rules)

### 2.1 Attack Range, Hit Range & `HitArc` (`scripts/components/combat.lua`)
- **Defaults**: `attackrange = 3`, `hitrange = 3`, `min_attack_period = 4`, `hitarc = nil` (360°) (`combat.lua:29-30`).
- **Range checks** (`combat.lua:1022-1035, 1076-1097`):
  - Trigger distance (`CalcAttackRangeSq`): `dist(mob, target) <= combat:GetAttackRange() + target:GetPhysicsRadius(0)`.
  - Hit confirmation (`CanHitTarget` -> `CalcHitRangeSq`): `dist(mob, target) <= combat:GetHitRange() + target:GetPhysicsRadius(0)`. Note: `mob`'s own physics radius is **NOT** added — only `target:GetPhysicsRadius(0)` (`0.5` for Wilson).
  - Exception: Explicit `inst:IsNear(target, R)` checks (used by `spider_dropper` melee threshold, `spider_spitter` melee threshold, and `slurper` roll/headslurp hit checks) compare raw center-to-center distance `< R` without adding `target:GetPhysicsRadius(0)`.
- **HitArc (`combat.lua:1090-1097`)**: When `hitarc` is set (e.g., `DEFAULT_HIT_ARC = 180` on `bunnyman` and `bat`, `SLURTLE_HIT_ARC = 120` on `slurtle`), `CanHitTarget` requires `DiffAngle(mob_rotation, angle_to_target) * 2 <= hitarc` (i.e., target must lie within `±(hitarc / 2)` of the mob's facing angle at impact frame — sidestepping behind a bunnyman, bat, or slurtle causes its attack to whiff even inside hit range!).

### 2.2 Hit-Recovery & Stunlock Rules (`scripts/stategraphs/commonstates.lua:93-143, 299-321`)
- **Constants** (`tuning.lua:110-112`): `DEFAULT_HIT_RECOVERY = 0.75s`, `DEFAULT_PROJECTILE_HIT_RECOVERY_MULTIPLIER = 2` (`1.5s`), `DEFAULT_PROJECTILE_MAX_HITREACTS_MULTIPLIER = 0`.
- **`CommonHandlers.OnAttacked(delay, max_hitreacts, skip_cooldown_fn)`** (`commonstates.lua:299-321`):
  1. Ignores dead mobs or states with `"busy"` (unless `"caninterrupt"` or `"frozen"`).
  2. Evaluates `CommonHandlers.HitRecoveryDelay(inst, delay, max_hitreacts, skip_cooldown_fn, isprojectile)` (`commonstates.lua:93-143`):
     - Recovery window is `(delay or combat.hit_recovery or 0.75) * (isprojectile and 2 or 1)`.
     - If `t <= _last_hitreact_time + delaytime`:
       - If `max_hitreacts` is set (scaled by `0` for projectiles!), increments `_hitreact_count` and allows flinching while `_hitreact_count <= max_hitreacts` (e.g. `bunnyman` `max_hitreacts = 2` allows 2 consecutive melee flinches; `bishop`/`rook` `max_hitreacts = math.huge` means **every non-busy melee hit flinches**, while projectiles get `0` -> full `1.5s` cooldown!).
       - Otherwise checks `skip_cooldown_fn` (default: `combat:InCooldown() and sg:HasStateTag("idle")`) — so an idle mob waiting on attack cooldown still flinches unless a custom `skip_cooldown_fn` prevents it (as on `knight` while dodging).
     - Entering `hit` updates `_last_hitreact_time = GetTime()` (`commonstates.lua:149-151`).

### 2.3 Non-Homing Projectiles (`scripts/components/projectile.lua:367-489`)
Used by `spider_web_spit` (`speed = 20, hitdist = 1`) and `monkeyprojectile` (`speed = 25, hitdist = 1.5`):
- **Aim & Flight**: On `Throw`, aims in a straight line toward `target:GetPosition()` at launch frame (`homing = false`). Moves at `speed` along initial heading; does **not** track target movement after launch.
- **Hit Check (`projectile.lua:374-395`)**: Each tick, hits `target` if `dist(proj, target) < target:GetPhysicsRadius(0) + hitdist` (`< 1.5u` for spider spit vs Wilson; `< 2.0u` for monkey poop vs Wilson).
- **Miss / Stuck Conditions (`projectile.lua:312-394`)**:
  - Exceeds `range` (`dist(start, pos) > range`; `nil` on normal spit, `12u` on acid-infused spit, `30u` on monkey poop).
  - Stuck/overshoot detector (`CheckStuck`): misses after `STUCKCHECK_TIME_TO_BE_STUCK = 1.0s` of moving away from target or failing to advance at expected speed (`STUCKCHECK_2D_DIST_TO_NONMOVING_TARGET = 4u`).
  - Offscreen (`OnEntitySleep`): misses after `DOZE_OFF_TIME = 2.0s`.
- **Visibility Delay (`projectile.lua:469-522`, `weapon.lua:143-145`)**: `spider_web_spit` sets `projectiledelay = 2.5 * FRAMES` (`0.083s`). While hidden, server still moves the projectile and records `delaypos` breadcrumbs; when revealed, replays `DoUpdate` across all buffered positions so short-range shots cannot tunnel past the player.

### 2.4 Electric Damage & Electrocute (`scripts/components/combat.lua:1200-1210`, `scripts/tuning.lua:659-660, 8688-8695`)
- **Damage Multiplier**: Non-electric-immune targets (`not HasTag("electricdamageimmune")` and not `inventory:IsInsulated()`) take `mult = ELECTRIC_DAMAGE_MULT + ELECTRIC_WET_DAMAGE_MULT * target:GetWetMultiplier()` = **`1.5 + 1.0 * wetness_frac`** (`1.5x` dry, `2.5x` at 100% wetness).
- **Electrocute Stun**: `ELECTROCUTE_DEFAULT_DURATION = 0.8s` (`24f`), `ELECTROCUTE_SHORT_DURATION = 0.4s` (`12f`), cooldown delay `2..4s` (`componentutil.lua:1003-1018`). Clockworks have special `shock_to_stun` -> `stun_loop` follow-up states when electrocuted.

### 2.5 Pan Flute & Sleep (`scripts/prefabs/panflute.lua:29-56`, `scripts/components/sleeper.lua:13-335`, `scripts/tuning.lua:1930-1932`)
- **Pan Flute**: `PANFLUTE_SLEEPRANGE = 15`, `PANFLUTE_SLEEPTIME = 20s`, `PANFLUTE_USES = 10`.
- Applies `sleeper:AddSleepiness(10, 20)` to all entities within `15u` having tag `"sleeper"` (and not frozen/pinned/fossilized).
- Since every sleepable cave mob has `resistance <= 3`, `10 > resistance` guarantees **immediate sleep for `20.0s`**.
- **Effects of Sleep**: Immediately calls `combat:SetTarget(nil)` (`sleeper.lua:282`), pauses brain, enters `sleep` -> `sleeping` loop. Wakes early if attacked, ignited/burning, or when `wake_test` passes after `20s`.
- **Pan Flute Immunity (no `sleeper` component)**: `slurtle`, `snurtle`, `worm`, `crawlinghorror`, `crawlingnightmare`, `terrorbeak`, `nightmarebeak`, `ruinsnightmare`.
- **Pan Flute Susceptible**: All cave spiders (`res=2`), `bunnyman` (`res=2`; Halloween `vampire_bunny` `res=inf`), `monkey` normal & nightmare (`res=1`), all 6 clockworks (`res=3`), `bat` (`res=3`), `slurper` (`res=1`).

### 2.6 Acid Rain Infusion (`scripts/tuning.lua:8228-8246`) & Spring Combat Mod (`tuning.lua:433`)
- **Acid Infusible Profiles** (active in Caves during Acid Rain when lunar rifts are active):
  - `BERSERKER` (`worm`, `monkey` nightmare, `bat`): `dmg 1.5x`, `dmg_taken 1.25x`, `speed 1.25x`.
  - `STRONGER` (all cave spiders): `dmg 1.5x`, `dmg_taken 0.75x`, `speed 1.15x` (also unlocks spitter kiting + `12u` AoE puff projectile).
  - `WEAKER` (`knight_nightmare`, `bishop_nightmare`, `rook_nightmare`): `dmg 0.85x`, `dmg_taken 1.25x`, `speed 0.85x`.
- **Spring Combat Mod**: `SPRING_COMBAT_MOD = 1.33` scales `ShareTarget` radii (`combat.lua:200`) and spider target/chase ranges during Spring.

### 2.7 Sanity Aura Constants (`scripts/tuning.lua:2214-2220`)
`SEG_TIME = 30s`: `SANITYAURA_TINY = 100/960` (`-6.25/min`), `SANITYAURA_SMALL = 100/240` (`-25/min`), `SANITYAURA_MED = 100/150` (`-40/min`), `SANITYAURA_LARGE = 100/60` (`-100/min`).

---

## 3. Species Family 1: Cave Spiders (`spider_hider`, `spider_spitter`, `spider_dropper`)

**Sources**: `scripts/prefabs/spider.lua`, `scripts/prefabs/spider_web_spit.lua`, `scripts/prefabs/dropperweb.lua`, `scripts/prefabs/spiderhole.lua`, `scripts/brains/spiderbrain.lua`, `scripts/stategraphs/SGspider.lua`, `scripts/behaviours/useshield.lua`, `scripts/tuning.lua:1020-1047, 6138-6143`.

### 3.1 Tuning & Stats
- **Shared across all 3 cave spiders**: `physics_radius = 0.5`, `ignorecreep = true`, `sanityaura = -40/min` (`-SANITYAURA_MED`), `sleeper` resistance `2` (sleeps during `iscaveday` when targetless & away from home; Pan Flute sleeps `20s`), `AcidInfusible = STRONGER`, `ShareTarget(attacker, 30 * SpringMod, same-leader spider, max 10)` (`spider.lua:325`).
- **`spider_hider`** (`spider.lua:815-842`, `tuning.lua:1027-1037`):
  - `225 HP` (`150 * 1.5`), `20 dmg`, `3.0s` attack period, default `attackrange = 3.0`, `hitrange = 3.0`, `walk = 3.0`, `run = 5.0`, retarget every `1.0s` within `10u` (`WarriorRetarget`).
  - Shell absorption: **`75%`** (`SPIDER_HIDER_SHELL_ABSORB = 0.75`).
- **`spider_spitter`** (`spider.lua:413-437, 844-878`, `tuning.lua:1039-1047`):
  - `350 HP` (`175 * 2`), `20 dmg` melee AND `20 dmg` ranged, `attack_period = 5.0 + rand()*2` (`5..7s` — **melee only! See 3.2**), `attackrange = 5.0`, `hitrange = 3.0` (melee), `MELEE_RANGE = 2.0` (raw center-to-center), `walk = 4.0`, `run = 5.0`, retarget every `2.0s` within `10u`.
  - Hidden hand weapon equipped ONLY during `spitter_attack`: `range = 5.0`, `hitrange = 9.0` (`attackrange + 4`), `projectile = "spider_web_spit"` (or `"spider_web_spit_acidinfused"`), `projectiledelay = 2.5 * FRAMES`.
  - Projectile `spider_web_spit` (`spider_web_spit.lua:65-71`): `speed = 20 u/s`, `homing = false`, `hitdist = 1.0` (`1.5u` vs Wilson), `range = nil` (unlimited until stuck/sleep; `12u` when acid-infused).
- **`spider_dropper`** (`spider.lua:880-908`, `tuning.lua:1018-1026`):
  - Uses `SPIDER_WARRIOR_*` stats + carries tag **`"spider_warrior"`**!
  - `400 HP`, `20 dmg`, `attack_period = 4.0 + rand()*2` (`4..6s`), `attackrange = 6.0`, `hitrange = 3.0`, `MELEE_RANGE = 3.0` (raw), `walk = 4.0`, `run = 5.0`, retarget every `2.0s` within `10u`.

### 3.2 30 Hz Stategraph Frame Tables (`SGspider.lua`, `ds_spider_basic.zip`, `ds_spider_caves.zip`, `ds_spider2_caves.zip`)

| State | Applies To | Anim(s) & Exact Frames @ 30 Hz | Tags | Impact / Velocity / Special Events |
|---|---|---|---|---|
| `attack` | All 3 (hider always; spitter if `dist < 2.0u`; dropper if `dist < 3.0u`) | `atk` **`43f`** (`1.433s`) | `attack`, `busy` | Calls `StartAttack()` on enter. **F25 (`0.833s`)**: `DoAttack` (`hitrange 3.0 + r_target`). `animover -> idle`. |
| `warrior_attack` | `spider_dropper` (`dist >= 3.0u`) | `warrior_atk` **`29f`** (`0.967s`) -> **`taunt` `31f`** (`1.033s`) = **`60f` (`2.000s`)** | `attack`, `busy`, `jumping` -> `busy` | Calls `StartAttack()` on enter. **F8..F20** (`12f` = `0.40s`): `SetMotorVelOverride(20,0,0)` (**`8.0u` straight lunge**, ground speed mult disabled!). **F19 (`0.633s`)**: `DoAttack` (`3.5u` vs Wilson). **F20**: stops lunge. `animover -> taunt` (`31f`). |
| `spitter_attack` | `spider_spitter` (`dist >= 2.0u`) | `spit` **`33f`** (`1.100s`) -> **`taunt` `31f`** (`1.033s`) = **`64f` (`2.133s`)** | `attack`, `busy`, `spitting` -> `busy` | **DOES NOT CALL `StartAttack()`!** Equips hidden weapon on enter, unequips on exit. `onupdate` tracks target facing every tick (`ForceFacePoint`). **F21 (`0.700s`)**: `DoAttack` launches non-homing `spider_web_spit` (`20 u/s`, `2.5f` hidden delay). `animover -> taunt` (`31f`). |
| `shield` | `spider_hider` | `hide` **`18f`** (`0.600s`) -> `hide_loop` `1f` | `busy`, `hide`, `shield` | `onenter`: `SetAbsorptionAmount(0.75)`. `onexit`: resets absorption to **`0.0`**. Hit while in `shield` plays `hit_shield` **`10f`** -> `hide_loop` and resets `timelastattacked`. |
| `shield_end` | `spider_hider` | `unhide` **`18f`** (`0.600s`) | `busy`, `shield` | Absorption is ALREADY `0.0` during `unhide`, but state tag `"shield"` still suppresses hit-stunlock and shell-damage accumulation! `animover -> idle`. |
| `dropper_enter` | `spider_dropper` (from `dropperweb`) | `enter` **`79f`** (`2.633s`) -> `taunt` **`31f`** (`1.033s`) = **`110f` (`3.667s`)** | `busy` | Plays on drop from ceiling web; transitions to `taunt` (`31f`) on `animover` -> `idle`. |
| `hit_stunlock` | `spider_hider` only | `hit` **`16f`** (`0.533s`) | `busy` | Interrupts `attack` / `moving` (stunlockable!). Does NOT interrupt `"shield"` or `"knockback"`. |
| `hit` | `spider_spitter`, `spider_dropper` | `hit` **`16f`** (`0.533s`) | *(none!)* | Only entered when NOT `busy`/`attack`/`moving`; has NO `"busy"` tag so `doattack` can fire out of it. |
| `walk` / `sleep` / `death` | All 3 | `walk_pre` `6f`, `walk_loop` `17f`, `walk_pst` `7f`; `sleep_pre` `34f`, `sleep_loop` `57f`, `sleep_pst` `25f`; `death` `36f` (`hider`/`spitter`) / `27f` (`dropper`) | Standard | Continuous walk (no stutter-step). |

### 3.3 Brain, Spawners & Shell Rules (`spiderbrain.lua`, `useshield.lua`, `dropperweb.lua`, `spiderhole.lua`)
- **Shell Trigger (`spiderbrain.lua:18-21, 153-155`, `useshield.lua:30-130`)**:
  - `DAMAGE_UNTIL_SHIELD = 50` (strictly `>` — 2 axe hits = `54.4` or 1 fresh hambat hit = `59.5` triggers shield immediately!), `SHIELD_TIME = 3.0s`, `AVOID_PROJECTILE_ATTACKS = false`, `HIDE_WHEN_SCARED = true`.
  - Also hides immediately on `takingfiredamage` or `epicscare`.
  - Exits `shield` when `GetTime() - timelastattacked >= 3.0s` (and not on fire / scared), resetting `damagetaken = 0`.
  - **Combat rule**: Stop hitting a shelled `spider_hider` immediately — every swing resets the `3.0s` timer and deals only `25%` damage; wait `3.0s` and punish during `unhide` (`18f`, `0%` armor, cannot re-trigger shield until `unhide` ends!).
- **Acid-Infused Spitter Kiting (`spiderbrain.lua:105-128, 162-163`)**: When acid-infused AND `combat:InCooldown()`, runs away from target if `< 4.5u` until `5.0u` (note: because `spitter_attack` never sets cooldown, this only activates after a `<= 2.0u` melee bite!).
- **Aggro & KeepTarget (`spider.lua:200-250`, `spiderbrain.lua:158-167`)**:
  - `WarriorRetarget`: radius `10u * SpringMod` for `_combat` + `character` (player or non-monster), excluding `spiderwhisperer`/`spiderdisguise`/same-leader allies.
  - `KeepTarget`: target alive, valid, not same leader. `ChaseAndAttack(max_chase_time = 8 * SpringMod)`.
- **Spawners**:
  - **`spiderhole`** (`spiderhole.lua:148, 223-243`, `tuning.lua:6138-6143`): Creep radius `5u`, `2..3` children (`spider_hider` default, `33%` rare `spider_spitter`), emergency spawns `1` `spider_spitter` per player. Stepping on creep fires `creepactivate` -> spawns investigators.
  - **`dropperweb`** (`dropperweb.lua:1-130`): Creep radius `5u`, `2..3` `spider_dropper` children (regen `120s`, release `240s`). Stepping on creep drops `min(2, childreninside)` at radius `3u` in state `dropper_enter` (`110f` total before acting).

### 3.4 Client-Visible Observables & Sim-to-Real Traps
- **Observables**: `AnimState:IsCurrentAnimation(...)` for `"atk"`, `"warrior_atk"`, `"spit"`, `"taunt"`, `"hide"`, `"hide_loop"`, `"unhide"`, `"hit_shield"`, `"enter"`, `"hit"`; projectile prefab `"spider_web_spit"` / `"spider_web_spit_acidinfused"` (world pos + rotation); `replica.combat:GetTarget()`.
- **Traps**:
  1. `spider_spitter` ranged attacks bypass `min_attack_period` (`2.133s` cadence) and track facing until F21; sidestep perpendicular AFTER F21 (`20 u/s` non-homing projectile, `1.5u` hit radius vs Wilson — at `5u` distance, travel time is `0.25s`, requiring ~`0.25s` of perpendicular movement = `1.5u` clearance!).
  2. `spider_dropper` has `110f` (`3.67s`) drop+taunt invulnerability? **NO** — it is targetable and killable during `enter` (`79f`) + `taunt` (`31f`), giving a huge free-DPS window (`sim/dst-ag-sim/src/config.rs` underestimates both `dropper_enter` at `0.60s` and `warrior_attack` recovery at `40f` instead of `60f`).
  3. Standing on `spiderhole` / `dropperweb` `5u` creep slows Wilson to `0.6x` (`3.6 u/s`, overriding roads), making spitter dodge and dropper leap dodge much tighter unless Wilson steps off creep first.

---

## 4. Species Family 2: `bunnyman` (Normal & Beardlord)

**Sources**: `scripts/prefabs/bunnyman.lua`, `scripts/brains/bunnymanbrain.lua`, `scripts/brains/beardbunnymanbrain.lua` (unused), `scripts/stategraphs/SGbunnyman.lua`, `scripts/componentutil.lua:768-780`, `scripts/tuning.lua:2358-2393`.

### 4.1 Tuning & Stats
- **Identical combat stats for Normal AND Beardlord** (`bunnyman.lua:560-685`, `tuning.lua:2358-2393`):
  - `200 HP` (`BUNNYMAN_HEALTH`), continuous health regen **`+8.333 HP` every `5.0s`** (`BUNNYMAN_HEALTH / 24 = 8.333 HP/5s = 1.667 HP/s`, `bunnyman.lua:597`).
  - `40 dmg` (`BUNNYMAN_DAMAGE`), `2.0s` attack period (`BUNNYMAN_ATTACK_PERIOD`), default `attackrange = 3.0`, `hitrange = 3.0` (`3.5u` vs Wilson), **`HitArc = 180°`** (`DEFAULT_HIT_ARC`, `bunnyman.lua:606`).
  - `walkspeed = 3.0`, `runspeed = 6.0` (`bunnyman.lua:678-679` overwrites lines `582-583`!), **stutter-step locomotion** -> effective walk `1.60 u/s`, effective run **`2.40 u/s`**!
  - `physics_radius = 0.5`, visual scale `1.25`.
  - `sleeper` resistance `2`, `NocturnalSleepTest` (sleeps during `iscaveday` unless `beardlord` or has target). Pan Flute sleeps immediately for `20s`.
- **Normal vs Beardlord Exact Differences (`bunnyman.lua:68-97, 175-180, 548, 635-652`, `bunnymanbrain.lua:190`)**:
  - **Visual & Sanity Trigger**: `SetClientsideBuildOverride("insane", "manrabbit_build", "manrabbit_beard_build")` switches appearance per-client when observer sanity `<= 40%` (`BEARDLING_SANITY = 0.40`, or `<= 30%` with `dappereffects`), or globally when forced nightmare (`inst.beardlord` flag, e.g., Shadow Atrium / Nightmare Amulet).
  - **Sanity Aura**: `0` when observer is sane; **`-40/min` (`-SANITYAURA_MED`)** when observer is insane (`<= 40%`) or `inst.beardlord` is active.
  - **Loot**: Beardlord drops `2x beardhair + 1x monstermeat` instead of `2x carrot + 1x meat` (`25%` bunny puff).
  - **Schedule**: `inst.beardlord` skips `iscaveday` `GoHomeAction`.
  - **NOT changed**: `BEARDLORD_DAMAGE = 60`, `BEARDLORD_ATTACK_PERIOD = 1`, `BEARDLORD_PANIC_THRESH = 0.25`, and `beardbunnymanbrain.lua` are dead/unused in Build 768999!
- *(Seasonal Event Note: Hallowed Nights `MakeVampireBunny` adds `monster`/`hostile`, sets `sleeper` resist to `math.huge`, and uses `hn_attack` `12f` lunge; out of scope for ordinary caves.)*

### 4.2 30 Hz Stategraph Frame Table (`SGbunnyman.lua`, `manrabbit_basic.zip`)

| State | Anim & Exact Frames @ 30 Hz | Tags | Impact / Movement / Recovery Details |
|---|---|---|---|
| `attack` | `atk` **`34f`** (`1.133s`) | `attack`, `busy` (F0..12), then **cleared at F13**! | Calls `StartAttack()` on enter. **F13 (`0.433s`)**: `DoAttack` (`3.5u` vs Wilson, `HitArc = 180°`) AND immediately removes `"attack"` and `"busy"` tags (`SGbunnyman.lua:220-221`), allowing instant flee/walk/hit-react after F13! |
| `hit` | `hit` **`10f`** (`0.333s`) | `busy` *(no `"hit"` tag!)* | `CommonHandlers.OnAttacked(nil, BUNNYMAN_MAX_STUN_LOCKS=2)` (`SGbunnyman.lua:19`): max **2** consecutive melee hit-reacts within `0.75s` hit recovery cooldown. Because `hit` (`SGbunnyman.lua:254-256`) sets `tags = { "busy" }` **without** a `"hit"` tag, the `doattack` handler (`SGbunnyman.lua:24-32`) **cannot** interrupt `hit`! |
| `walk` (hop) | `walk_pre` `4f`, `walk_loop` **`15f`**, `walk_pst` `4f` | `moving`, `canrotate` | `walk_loop`: stops F0, `WalkForward` F4..F12 (`8/15` active -> **`1.60 u/s`** effective). |
| `run` (hop) | `run_pre` `3f`, `run_loop` **`10f`**, `run_pst` `3f` | `moving`, `running`, `canrotate` | `run_loop`: `RunForward` F4..F8 (`4/10` active -> **`2.40 u/s`** effective!). |
| `sleep` / `death` | `sleep_pre` `20f`, `sleep_loop` `61f`, `sleep_pst` `32f`; `death` `31f` | Standard | Standard `AddSleepStates`. |

### 4.3 Brain, Meat Aggro & HP-Threshold Flee (`bunnyman.lua:238-284`, `bunnymanbrain.lua:1-210`, `componentutil.lua:768-780`)
- **Meat Aggro Check (`HasMeatInInventoryFor`, `componentutil.lua:768-780`, `bunnyman.lua:245-251`)**:
  - Retargets every `3.0s` within `PIG_TARGET_DIST = 16u` for `"monster"` / `"wonkey"` / `"pirate"`.
  - For players (without `"monster"`), aggros within **`BUNNYMAN_SEE_MEAT_DIST = 8.0u`** if player carries ANY item (in inventory, backpack, or active slot!) that has `edible.foodtype == FOODTYPE.MEAT` AND does NOT have tag `"smallcreature"`, unless the player wears a `"hidesmeats"` equip.
  - **What triggers meat aggro**: Meat, Monster Meat, Morsel, Jerky, Frog Legs, Drumstick, Batilisk Wing, Cooked Meats, **Egg**, **Tallbird Egg**, **Pierogi**, **Meatballs**, **Bacon & Eggs**, **Meaty Stew**, Fish/Eel (`FOODTYPE.MEAT`)!
  - **What does NOT trigger meat aggro**: **Ham Bat** (not edible!), Pig Skin, Bunny Puff, Trail Mix, Dragonpie, Blue/Green Caps, Lichen, Butterflies (not `MEAT`), live rabbits/moles (`"smallcreature"` tag).
- **Herd `ShareTarget` (`bunnyman.lua:286-306`)**:
  - Triggered on BOTH `attacked` AND `newcombattarget`!
  - Calls `ShareTarget(target, 30 * SpringMod, IsBunnyMan, max 5)` (only shares with bunnymen whose HP `>= 33.3%`, i.e., not currently fleeing!). One bunnyman spotting meat within `8u` alerts up to 5 others within `30u`.
- **HP-Threshold Flee (`bunnymanbrain.lua:176-178`, `tuning.lua:2391`)**:
  - When `health:GetPercent() < BUNNYMAN_PANIC_THRESH` (`0.333`, i.e. **`< 66.67 HP`**), brain branch overrides `ChaseAndAttack` with `RunAway(inst, "scarytoprey", SEE_PLAYER_DIST=6, STOP_RUN_DIST=30)`.
  - Wilson has `"scarytoprey"` (`player_common.lua:2454`), so wounded bunnymen (`< 67 HP`) **flee continuously away from Wilson until `30u` away** (while regenerating `8.33 HP / 5s` — after ~10–15s if undamaged they cross `>= 67 HP` and re-engage!).
- **Chase & KeepTarget (`bunnyman.lua:254-268`, `bunnymanbrain.lua:182`)**:
  - `ChaseAndAttack(MAX_CHASE_TIME = 10s, MAX_CHASE_DIST = 30u)`.
  - `KeepTarget`: drops if target is dead/invalid or bunnyman > `30u` from home (if it has a rabbit hutch) and not following a leader.

### 4.4 Client-Visible Observables & Sim-to-Real Traps
- **Observables**: `AnimState` `"atk"` (impact F13!), `"hit"`, `"run_loop"`, `"walk_loop"`, `"sleep_loop"`; `replica.combat:GetTarget()` (turns non-nil immediately on meat detection or `ShareTarget`); visual beardlord build override is purely client-side and carries zero combat stat difference.
- **Traps**:
  1. Carrying **Pierogi** (Wilson's standard healing food!) triggers `8u` bunnyman meat aggro + `30u` `ShareTarget` chain!
  2. Bunnyman's `2.4 u/s` stutter-step run speed means Wilson (`6.0 u/s`) effortlessly outruns both attacking and fleeing bunnymen, making low-HP chasing easy (and kiting 1v1 trivial via `HitArc = 180°` sidestep or 2-hit bait around F13).
  3. `bunnyman` is in `combat.lua:39` `avoidance_species` — the current heuristic refuses to fight bunnymen defensively even if cornered.

---

## 5. Species Family 3: `slurtle` & `snurtle`

**Sources**: `scripts/prefabs/slurtle.lua`, `scripts/prefabs/slurtlehole.lua`, `scripts/brains/slurtlebrain.lua`, `scripts/brains/slurtlesnailbrain.lua`, `scripts/stategraphs/SGslurtle.lua`, `scripts/behaviours/useshield.lua`, `scripts/components/explosive.lua`, `scripts/components/burnable.lua:291-315`, `scripts/standardcomponents.lua:264-272`, `scripts/tuning.lua:627-645, 6064-6068`.

### 5.1 Tuning & Stats
- **`slurtle`** (`slurtle.lua:194-240`, `tuning.lua:627-638`):
  - `1200 HP` (`600 * 2`), `25 dmg`, `4.0s` attack period, `attackrange = 2.5`, `hitrange = 2.5` (`3.0u` vs Wilson), **`HitArc = 120°`** (`±60°` narrow front cone!), `walkspeed = 3.0` -> stutter-step effective **`1.14 u/s`**, `physics_radius = 0.5`, `sanityaura = 0`, **NO `sleeper` (Pan Flute IMMUNE)**.
  - Shell trigger: `DAMAGE_UNTIL_SHIELD = 150` (strictly `>`; e.g., 6 axe hits = `163.2` or 3 hambat hits = `178.5`), `SHIELD_TIME = 2.0s`, absorption **`95%`** (`SLURTLE_SHELL_ABSORB = 0.95`).
- **`snurtle`** (`slurtle.lua:242-265`, `tuning.lua:640-645`):
  - `200 HP`, `5 dmg` (passive — `slurtlesnailbrain` has NO `ChaseAndAttack`, runs away from `"character"` `12u..14u`), `walkspeed = 4.0` -> stutter-step effective **`1.52 u/s`**, `physics_radius = 0.5`, `sanityaura = 0`, **NO `sleeper` (Pan Flute IMMUNE)**.
  - Shell trigger: `DAMAGE_UNTIL_SHIELD = 10` (hides after ANY hit `> 10 dmg`), `SHIELD_TIME = 2.0s`.
  - **Verified DST Bug/Quirk (`SGslurtle.lua:128`)**: `shield` state hardcodes `SetAbsorptionAmount(TUNING.SLURTLE_SHELL_ABSORB)` = **`0.95` (95%)** for BOTH `slurtle` and `snurtle` (`SNURTLE_SHELL_ABSORB = 0.80` is unused!).

### 5.2 30 Hz Stategraph Frame Table (`SGslurtle.lua`, `slurtle.zip`)

| State | Anim & Exact Frames @ 30 Hz | Tags | Impact / Movement / Special Events |
|---|---|---|---|
| `attack` | `atk` **`25f`** (`0.833s`) | `attack`, `busy` | `CommonStates.AddCombatStates`: calls `StartAttack()` on enter. **F9 (`0.300s`)**: `DoAttack` (`3.0u` vs Wilson, **`HitArc = 120°`**!). |
| `shield` | `hide` **`10f`** (`0.333s`) -> `hide_loop` **`6f`** | `busy`, **`hiding`**, `shield`, `noknockback` | `onenter`: adds entity tag **`"shell"`** (client-visible, alongside `"hiding"` via `SGTagsToEntTags`), sets absorption = **`0.95`**. `onexit`: removes `"shell"`, resets absorption = **`0.0`**. Hit while shelled plays `hit_shield` **`10f`** -> `hide_loop` and resets `timelastattacked`. |
| `shield_end` | `emerge` **`23f`** (`0.767s`) | `busy` | Absorption is ALREADY `0.0` during `emerge` (`23f` free DPS window, though still `busy` so no hit-flinch). |
| `hit` | `hit_out` **`12f`** (`0.400s`) | `busy` | Standard `CommonHandlers.OnAttacked()` (`0.75s` hit recovery). |
| `walk` (slide) | `walk_pre` `1f`, `walk_loop` **`21f`**, `walk_pst` `5f` | `moving`, `canrotate` | `walk_loop`: stops F0, `WalkForward` F13..F21 (`8/21` active -> `1.14 u/s` slurtle, `1.52 u/s` snurtle). |
| `steal` | `atk` **`25f`** (`0.833s`) | `busy` | Steals mineral item from player/chest at **F11** (`0.367s`)! |
| `death` | `death` **`33f`** (`1.100s`) | `busy` | Drops `2x slurtleslime` + `10%` `slurtlehat` (`slurtle`) or `75%` `armorsnurtleshell` (`snurtle`). |

### 5.3 Brain, Mineral Stealing & Fire/Explosion (`slurtlebrain.lua`, `slurtlesnailbrain.lua`, `slurtle.lua:51-80, 172-184`, `slurtlehole.lua`)
- **UseShield (`slurtlebrain.lua:11-14, 136`, `useshield.lua`)**: `AVOID_PROJECTILE_ATTACKS = true` (hides immediately when a projectile is aimed at it!), `HIDE_WHEN_SCARED = true`, `SHIELD_TIME = 2.0s`, also hides when `takingfiredamage`.
- **Aggro & ShareTarget (`slurtle.lua:43-64`)**:
  - Neutral until attacked (does NOT retarget players passively!).
  - On `attacked`: `slurtle` sets attacker as target AND calls `ShareTarget(attacker, 40 * SpringMod, IsSlurtle, max 5)`. `snurtle` ONLY calls `ShareTarget` (does not attack back).
  - `KeepTarget`: target within `40u` of slurtle's `"home"`. `ChaseAndAttack(max_chase_time = 60s, max_chase_dist = 40u)`.
  - **Mineral Stealing (`slurtlebrain.lua:142`)**: Seeks rocks/flint/nitre/gold/gems within `SEE_FOOD_DIST = 13u` (`ACTIONS.STEAL` from player inventory/backpacks if carrying minerals!).
- **Fire / Explosion (`slurtle.lua:66-79, 172-183`, `burnable.lua:291-305`, `standardcomponents.lua:264-269`, `explosive.lua`)**:
  - Tag `"explosive"`, `MakeMediumBurnableCharacter` -> **`burntime = 8.0s`** (`canlight = false`, ignited via Fire Staff / Torch / burning spread).
  - On ignite: enters `shield` (`takingfiredamage`), plays `"rattle"` fuse loop, `persists = false`.
  - When `burntime` (`8.0s`) finishes (`DoneBurning` -> `explosive:OnBurnt()`): explodes with **`explosiverange = 3.0u`**, **`explosivedamage = 300`** (`60 HP` through 80% armor!), `lightonexplode = false`, killing itself and igniting nearby slime/slurtles.
- **Spawner `slurtlehole`** (`slurtlehole.lua:63-165`, `tuning.lua:6064-6068`): `350 HP`, `1..2` children (`10%` `snurtle`), releases all on ignite and explodes (`50 dmg`) when burnt.

### 5.4 Client-Visible Observables & Sim-to-Real Traps
- **Observables**: Entity tag **`"shell"`** added/removed synchronously with `shield`; `AnimState` `"atk"` (fast F9 impact!), `"hide"`, `"hide_loop"`, `"hit_shield"`, `"emerge"`, `"hit_out"`; fire FX on shell (8s countdown to `300 dmg` blast!).
- **Traps**:
  1. `atk` impact is **Frame 9 (`0.30s`)** — one of the fastest windups in DST — but `HitArc = 120°` and `1.14 u/s` walk speed mean circling slightly off-axis completely dodges it.
  2. Never swing into `"shell"` (`95%` DR + resets `2.0s` hide timer); stop at `<= 150` cumulative damage or pause `2.0s` and hit during `emerge` (`23f`, `0%` DR).
  3. Never ignite a slurtle (e.g., torch attack at night!) unless stepping `> 3.0u` clear before the `8.0s` fuse completes (`300 dmg` blast).

---

## 6. Species Family 4: `worm` (Depthworm)

**Sources**: `scripts/prefabs/worm.lua`, `scripts/brains/wormbrain.lua`, `scripts/stategraphs/SGworm.lua`, `scripts/prefabs/cave.lua:240-315`, `scripts/components/hounded.lua:120-149, 896-1020`, `scripts/tuning.lua:1166-1178`.

### 6.1 Tuning & Stats
- **`worm`** (`worm.lua:280-360`, `tuning.lua:1166-1178`):
  - `900 HP`, **`75 dmg`** (`15 HP` through 80% armor; `75 HP` unarmored!), `4.0s` attack period, `attackrange = 3.0`, `hitrange = 3.0` (`3.5u` vs Wilson), `walkspeed = 4.0` (continuous underground dirt mound), `physics_radius = 0.5` (mass `1000`, `ignorecreep = true`, `ignorebridges = true`).
  - `sanityaura = -25/min` (`-SANITYAURA_SMALL`; `0` while in `lure` state).
  - **NO `sleeper` (Pan Flute IMMUNE)**. `AcidInfusible = BERSERKER` (`112.5 dmg`, `5.0 u/s` speed during Acid Rain!).

### 6.2 30 Hz Stategraph Frame Table (`SGworm.lua`, `worm.zip`)
**CRITICAL INVULNERABILITY RULE (`SGworm.lua:10, 60-380`, `combat_replica.lua:320, 415`)**: Every underground/dirt/lure state carries state tag **`"invisible"`** (and sets `"dirt"` or `"lure"`). While `"invisible"`, `combat_replica:CanTarget` / `CanBeAttacked` returns **`false`** and `SGworm.lua:10` ignores `attacked` events. The depthworm is **completely untargetable and invulnerable while burrowed, moving, luring, or winding up `attack_pre`!**

| State | Anim & Exact Frames @ 30 Hz | Tags | Targetable? | Impact / Special Events |
|---|---|---|---|---|
| `idle_enter` / `idle` / `idle_exit` | `mound` `36f` / `mound_idle` `3f` / `mound_out` `39f` | `idle`/`busy`, **`invisible`**, `dirt` | **NO** | Underground stationary dirt mound. |
| `walk_start` / `walk` / `walk_stop` | `walk_pre` `7f` / `walk_loop` **`27f`** / `walk_pst` `7f` | `moving`, `canrotate`, **`invisible`**, `dirt` | **NO** | Continuous **`4.0 u/s`** underground pursuit (`walk_loop` loops smoothly; spawns dirt mound FX). |
| `attack_pre` | `atk_pre` **`25f`** (`0.833s`) | `canrotate`, **`invisible`**, `dirt` | **NO** | Only entered from `lure` ambush (not from chasing!). Rotates toward player, then enters `attack`. |
| **`attack`** | `atk` **`64f`** (`2.133s`) | `attack`, **`nohit`** *(no `"busy"` tag)* | **YES (all 64f!)** | Calls `StartAttack()` on enter (`SGworm.lua:279-286`). **Unflinchable** (`nohit` tag for entire 64f!). **F25 (`0.833s`)**: `DoAttack` (`75 dmg`, `3.5u` vs Wilson). **F35**: adds `noelectrocute`. **F36**: extinguishes fire. **F40**: retract sound. **Post-bite punish window = F26..F64 (`39f` = `1.300s`)** before `animover -> idle` returns `"invisible"`! |
| `taunt` | `taunt` **`62f`** (`2.067s`) | `busy` (+ `nohit` at **F20**) | **YES** | Can be hit-stunned ONLY during F0..F19 (`hit` 43f); `nohit` added F20. `animover -> idle`. |
| `hit` | `hit` **`43f`** (`1.433s`) | `busy`, `hit` | **YES** | **NOT reachable during `attack`**! Only reachable during F0..19 of `taunt`, F0..9 of `action` (`pickup` `45f`), or F0..59 of `eat` (`eat` `94f`). |
| `lure_enter` / `lure` / `lure_exit` | `lure_enter` `34f` / `idle_loop` `34f` (`30 ± 10s`) / `lure_exit` `16f` | `busy`/`idle`, **`invisible`**, `lure` | **NO** | Glowing berry lure (`Light:SetRadius(1.5)` over 20f, `pickable = true`). `playerprox` `2u` near triggers `attacktask` after `2 + rand()`s (or instant if picked!) -> `attack_pre` (`25f`) -> `attack` (`64f`). |
| `death` | `death` **`48f`** (`1.600s`) | `busy` | — | Drops `4x monstermeat` + `1x wormlight`. |

### 6.3 Brain, Pack Targeting & Cave Wave Spawn Cadence (`worm.lua`, `wormbrain.lua`, `cave.lua:240-315`, `hounded.lua:120-149, 928-992`)
- **Aggro & Chase (`worm.lua:115-145, 228-237`, `wormbrain.lua`)**:
  - Retargets every `2.0 ± 0.5s` within `WORM_TARGET_DIST = 20u` (disabled while in `lure`).
  - `KeepTarget`: within `WORM_CHASE_DIST = 50u` of `"home"` (or of worm itself if wave-spawned with no home).
  - `ShareTarget(attacker, 40 * SpringMod, IsWorm, max 3)` on `attacked`.
  - `ChaseAndAttack(WORM_CHASE_TIME = 20s, WORM_CHASE_DIST = 50u)`.
- **Cave Depthworm Waves (`cave.lua:240-263`, `hounded.lua:120-149, 977-986`)**:
  - Replaces surface hound attacks in Caves via `hounded` component (`SPAWN_DIST = 30u`, immediately calls `SuggestTarget(player)` on each spawned worm):

| World Day | Tier | Wave Delay (Days) | Warning Time | Worms / Wave | Inter-Worm Spawn Interval (`timetonext`) |
|---|---|---:|---:|---:|---|
| `< 8` | Intro | `6.0 – 8.5` | `120s` | `1` (applies `< 10` days) | `3.0 – 8.0s` (day `< 20`) |
| `8 – 24` | Light | `7.0 – 9.5` | `60s` (`90s` worm_boss) | `1 – 2` | `3.0 – 8.0s` (`< 20`), `2.0 – 5.0s` (`>= 20`) |
| `25 – 49` | Med | `8.0 – 10.5` | `45s` (`90s` worm_boss) | `1 – 2` | `2.0 – 5.0s` |
| `50 – 99` | Heavy | `9.0 – 11.5` | `30s` (`60s` worm_boss) | `2 – 3` | `2.0 – 5.0s` (`< 60`), `0.5 – 3.5s` (`>= 60`) |
| `>= 100` | Crazy | `10.0 – 12.5` | `30s` (`60s` worm_boss) | `3 – 5` | `0.5 – 1.5s` |

### 6.4 Client-Visible Observables & Sim-to-Real Traps
- **Observables**: Entity `"invisible"` state (`not player.replica.combat:CanTarget(worm)`); dirt-mound animations (`mound_idle`, `walk_loop`, `atk_pre`) are visually visible as dirt mounds moving at `4.0 u/s` even though untargetable! Emerged `"atk"` frame counter (`0..63`, impact **F25**); `replica.combat:GetTarget()`.
- **Traps**:
  1. **Zero-damage trap**: Attempting to attack a depthworm outside `attack`/`taunt`/`eat`/`action` fails `CanTarget` completely. Optimal 1v1 cadence: bait `atk` at `<= 3.5u`, step out past `3.5u` before F25 (`0.833s`), immediately step back in and land **2–3 melee swings** during F26..F64 (`1.30s` window) before it submerges (`4.0s` cooldown means ~`1.87s` underground before next bite).
  2. **Pack synchronization**: In a 2–5 worm wave, worms stagger-emerge `0.5..5s` apart; never commit to a punish swing on Worm A while Worm B's `atk` is approaching F25 within `3.5u`.
  3. **75 damage hits** kill an unarmored Wilson in 2 bites (`150 HP`); always keep armor equipped vs depthworms.

---

## 7. Species Family 5: `monkey` (Nightmare / Shadow Monkey vs Ordinary Splumonkey)

**Sources**: `scripts/prefabs/monkey.lua`, `scripts/prefabs/monkeyprojectile.lua`, `scripts/prefabs/monkeybarrel.lua`, `scripts/brains/monkeybrain.lua`, `scripts/brains/nightmaremonkeybrain.lua`, `scripts/stategraphs/SGmonkey.lua`, `scripts/tuning.lua:2417-2424`.

### 7.1 Tuning & Contrast Table (Ordinary vs Nightmare Monkey)

| Property | Ordinary Splumonkey (`not HasTag("nightmare")`) | Nightmare / Shadow Monkey (`HasTag("nightmare")`) |
|---|---|---|
| **HP / Phys Radius** | `125 HP`, `physics_radius = 0.25` | `125 HP`, `physics_radius = 0.25` |
| **Walk Speed** | **`7.0 u/s`** continuous (faster than Wilson `6.0 u/s`!) | **`7.0 u/s`** continuous (faster than Wilson `6.0 u/s`!) |
| **Sanity Aura** | `0` | `0` |
| **Pan Flute Sleep** | **Yes** (`sleeper` resistance **`1`**, `20s` sleep!) | **Yes** (`sleeper` resistance **`1`**, `20s` sleep!) |
| **Acid Infusible** | None | `BERSERKER` (`30 dmg`, `8.75 u/s`, `1.25x` dmg taken) |
| **Equipped Weapon vs Player** | `thrower` (`range = 17`, `0 HP`, **`-10 sanity`**, flinch) | `hitter` (`range = 0` -> base `3.0u`, **`20 dmg`** melee) |
| **Equipped Weapon vs Non-Player** | `hitter` (`20 dmg` melee) | `hitter` (`20 dmg` melee) |
| **Passive Aggro / Retarget** | None (curious follower; steals ground/chest items) | **Aggressive**: retargets ANY character/monster within **`20u`** every `1.0s` (`monkey.lua:279`) |
| **KeepTarget** | Drops after `55..65s` `_ForgetTarget` timer (or when another monkey dies to player) | **`return true` unconditionally** (`monkey.lua:282`); never forgets while nightmare! |
| **Kiting / RunAway** | Runs away from player if `< 7u` until `15u` (`monkeybrain.lua:272`); flees home if ANY monkey dies to player | **Never flees**; relentless `ChaseAndAttack(60s, 40u)` |
| **Client-Visible Tags / Build** | `cavedweller`, `monkey`, `animal`; normal skin | Adds **`"nightmare"`**, **`"shadow_aligned"`**; `kiki_nightmare_skin`, alpha `0.6` |

### 7.2 30 Hz Stategraph Frame Table (`SGmonkey.lua`, `kiki_basic.zip`)

| State | Anim & Exact Frames @ 30 Hz | Tags | Impact / Cooldown / Special Events |
|---|---|---|---|
| `attack` (melee) | `atk` **`34f`** (`1.133s`) | `attack`, `busy` | `CommonStates.AddCombatStates`: calls `StartAttack()` (`2.0s` period). Entered if `distsq <= 3^2 + 1 = 10` (`dist <= 3.162u`, `SGmonkey.lua:32`). **F17 (`0.567s`)**: `DoAttack` (`20 dmg`, `3.5u` vs Wilson). |
| `throw` (poop) | `throw` **`29f`** (`0.967s`) | `attack`, `busy`, `canrotate`, `throwing` | Entered if `dist > 3.162u` (immediately exits to `idle` if `not HasAmmo()`). **DOES NOT CALL `StartAttack()`!** **F14 (`0.467s`)**: launches `monkeyprojectile` (`speed = 25 u/s`, `homing = false`, `hitdist = 1.5` -> `2.0u` vs Wilson, `range = 30u`, consumes 1 poop ammo, max 3; poop regenerates via `periodicspawner` every `30..40s`). |
| `hit` | `hit` **`12f`** (`0.400s`) | `busy` | Standard `CommonHandlers.OnAttacked()` (`0.75s` hit recovery). |
| `walk` | `walk_pre` `4f`, `walk_loop` **`12f`**, `walk_pst` `4f` | `moving`, `canrotate` | Continuous **`7.0 u/s`**. |
| `taunt` / `sleep` / `death` | `taunt` `41f`; `sleep_pre` `17f`, `sleep_loop` `55f`, `sleep_pst` `14f`; `death` `32f` | Standard | Standard `AddSleepStates`. |

### 7.3 Nightmare Cycle Transformation & Pack Aggro (`monkey.lua:116-136, 264-383`, `monkeybarrel.lua`)
- **Nightmare Cycle Transformation (`monkey.lua:264-383`)**:
  - Watches `TheWorld.state.nightmarephase`: transitions to Nightmare Monkey during **`"wild"`** or **`"dawn"`** ONLY if the monkey is currently in a `"Nightmare"` area tag (`monkey.lua:342-354`).
  - On transform -> nightmare: adds `"nightmare"` + `"shadow_aligned"`, switches brain to `nightmaremonkeybrain`, cancels `_ForgetTarget`, **drops current target (`SetTarget(nil)`)**, then retargets within `20u` on next `1.0s` tick.
  - On revert (`"calm"` / `"warn"`): removes `"nightmare"` + `"shadow_aligned"`, restores `monkeybrain`, drops target (`SetTarget(nil)`).
- **Uncapped Pack Aggro (`monkey.lua:116-136`)**:
  - When ANY monkey is attacked (`OnAttacked`), iterates ALL `"monkey"` entities within **`30u`** (NO cap on count!) and calls `SuggestTarget(attacker)` + schedules `55..65s` `_ForgetTarget` (cancelled if nightmare).
- **Barrel Spawner (`monkeybarrel.lua`)**: `4` children per barrel (`monkey`), releases all if attacked/hammered/burnt.

### 7.4 Client-Visible Observables & Sim-to-Real Traps
- **Observables**: Entity tag **`"nightmare"`** (exact client-visible test used in `combat.lua:146`); `AnimState` `"atk"` (impact F17), `"throw"` (release F14), `"hit"`, `"walk_loop"`; projectile `"monkeyprojectile"`; `replica.combat:GetTarget()`.
- **Traps**:
  1. **`7.0 u/s` speed trap**: Nightmare monkeys outrun Wilson (`6.0 u/s`) in a straight line! Escaping a nightmare monkey pack on foot without a walking cane / magiluminescence / road is impossible unless waiting for `"calm"` phase or breaking aggro via Pan Flute / sinkhole / baiting individual strikes.
  2. **1v1 kiting cadence**: Because `atk` impact is **F17 (`0.567s`)** and `atk` total is `34f` (`1.133s`) with `2.0s` period, Wilson (`6.0 u/s`) CAN bait an isolated nightmare monkey at `<= 3.16u`, step out past `3.5u` before F17 (`combat.lua:18-19`: `bait_range=3.1, safe_range=3.8`), and punish with **2 swings** (`125 HP` = 3 hambat hits or 5 axe hits).
  3. **Pan Flute works on nightmare monkeys!** (`res = 1`, `20s` sleep — huge emergency escape against packs in the Ruins!).
  4. **Poop throw flinch**: Ordinary monkey poop deals `0 HP` and `-10` sanity, BUT pushes an `attacked` event that **interrupts Wilson's attack/eat/channel actions**!

---

## 8. Species Family 6: Clockworks (`knight`, `bishop`, `rook` & `_nightmare` Variants)

**Sources**: `scripts/prefabs/clockwork_common.lua`, `scripts/prefabs/knight.lua`, `scripts/prefabs/bishop.lua`, `scripts/prefabs/bishop_charge.lua`, `scripts/prefabs/rook.lua`, `scripts/brains/knightbrain.lua`, `scripts/brains/bishopbrain.lua`, `scripts/brains/rookbrain.lua`, `scripts/behaviours/chaseandram.lua`, `scripts/stategraphs/SGknight.lua`, `scripts/stategraphs/SGbishop.lua`, `scripts/stategraphs/SGrook.lua`, `scripts/tuning.lua:593-617, 9360-9362`.

### 8.1 Surface vs Damaged (`_nightmare`) Exact Differences & Shared Mechanics
- **Identical across surface & `_nightmare`**: HP (`900`), damage, attack period, ranges, walk/run speeds, physics radius, stategraphs, brains, and `sleeper` resistance (`3`, **all 6 are Pan Flute sleepable for `20s`!**).
- **Exact Differences (`clockwork_common.lua:200-230`, `knight.lua`, `bishop.lua`, `rook.lua`)**:
  - **Surface (`knight`, `bishop`, `rook`)**: Have out-of-combat health regen (`MakeHealthRegen`: after `6.0s` without taking damage, regens **`15 HP` every `3.0s` = `5.0 HP/s`**). Surface `rook` also carries tag `"largecreature"`.
  - **Damaged Cave (`knight_nightmare`, `bishop_nightmare`, `rook_nightmare`)**: **NO health regen**, carry tags `"cavedweller"` + `"shadow_aligned"`, and have `AcidInfusible = WEAKER` (`0.85x` dmg & speed, `1.25x` dmg taken). `rook_nightmare` does NOT have `"largecreature"`.
- **Shared Stutter-Step Walk (`SGknight`/`SGbishop`/`SGrook`, `20f` `walk_loop`)**:
  - Stopped F0..F6, `WalkForward` **F7..F18** (`12f`), `StopMoving` F19 -> `5.0 * 12/20` = **`3.0 u/s` effective walk speed**! (Half Wilson's `6.0 u/s`!)
- **Shared Aggro & Ally Rules (`clockwork_common.lua:145-185`)**:
  - Wild clockworks treat all other wild `"chess"` entities as allies (`IsAlly` -> wild rooks do NOT damage wild knights/bishops, and wild clockworks ignore accidental friendly fire).
  - On `attacked`: `ShareTarget(attacker, 40 * SpringMod, IsWildChess, max 5)`.
  - `KeepTarget`: drops if target is `> 40u` from `"home"` (or `> 40u` from self if no home).
- **Rework Electrocute -> Stun Loop**: When electrocuted, all 3 clockworks transition into `shock_to_stun` -> `stun_loop` (`28f`) -> `stun_pst` (vulnerable stun window; taking `>= 4` hits during stun ends it early).

### 8.2 `knight` & `knight_nightmare`
- **Stats** (`knight.lua`, `tuning.lua:593-600`): `900 HP`, `40 dmg`, `2.0s` period, `attackrange = 2.5`, `hitrange = 2.75` (`3.0u` trigger / `3.25u` hit vs Wilson), `target_dist = 10u`, `walk = 5.0` (`3.0 u/s` eff.), `physics_radius = 0.5`.
- **30 Hz Stategraph (`SGknight.lua`, `knight.zip`)**:
  - `attack`: `atk` **`30f`** (`1.000s`), `StartAttack()` on enter, **impact Frame 14 (`0.467s`)**, `busy` removed **Frame 28** (`0.933s`).
  - `hit`: `hit` **`17f`** (`0.567s`), `busy` removed **Frame 11** (`0.367s`), queues `doattack` at F11. `OnAttacked` uses `0.75s` hit recovery normally, **`2.0s` (`KNIGHT_DODGE_HIT_RECOVERY`) while dodging**, and skips cooldown only when `hit_recovery == nil` AND `InCooldown()` AND `idle` (`SGknight.lua:4-9, 21`).
  - `taunt`: `taunt` **`54f`** (`1.800s`), `caninterrupt` F30, `busy` removed F48.
  - `walk` / `sleep` / `death`: `walk_pre` `4f`, `walk_loop` `20f` (F7..18 moving), `walk_pst` `9f`; `sleep_pre` `21f`, `sleep_loop` `33f`, `sleep_pst` `25f`; `death` `27f`.
  - *(Note: `joust_pre`/`joust_loop`/`joust_pst`/`joust_collide` in `SGknight.lua:329-630` belong exclusively to the seasonal `yoth_knight`, NOT `knight`/`knight_nightmare`.)*
- **Brain Back-Away / Dodge (`knightbrain.lua:68-80, 333-342`)**:
  - While `combat:InCooldown()`, `ShouldDodge` sets `combat.hit_recovery = 2.0s` and runs **`RunAway` from target (`5.0u..8.0u`)**! Because its effective walk speed is only `3.0 u/s`, Wilson (`6.0 u/s`) easily catches it for **2–3 punish swings** after baiting an `atk` (`combat.lua:13`: `bait_range=2.8, safe_range=3.7, strike=14/30`).
  - When ready to attack: `ChaseAndAttack(MAX_CHASE_TIME = 10s, MAX_CHASE_DIST = 20u)`.

### 8.3 `bishop` & `bishop_nightmare` (Modern DST Rework — Ground-Marker Electric AoE!)
- **Stats** (`bishop.lua`, `bishop_charge.lua`, `tuning.lua:602-608`):
  - `900 HP`, **`40` base electric dmg** (`stimuli = "electric"` -> **`60 dmg` dry**, up to **`100 dmg` wet** + **`0.8s` electrocute stun**; **`20 dmg` (`0.5x`)** to electric-immune/insulated targets with NO stun!).
  - `4.0s` period, `attackrange = 8.0`, `target_dist = 12u`, `walk = 5.0` (`3.0 u/s` eff.), `physics_radius = 0.5`.
- **30 Hz Stategraph & Ground-Blast Mechanics (`SGbishop.lua:24-83, 287-446`, `bishop_charge.lua:157-203`, `bishop.zip`, `bishop_attack.zip`)**:
  - **Deprecated code warning**: `SGbishop.lua:252` defines an old projectile `attack` state that is immediately **overwritten** by the reworked `State{ name = "attack" }` at `SGbishop.lua:287`. Old `bishop_charge` projectile is never spawned.
  - **`attack` (cast & track)**: Plays `atk2_pre` **`9f`** -> `atk2_loop` **`16f`**, with **`SetTimeout(1.0s)` (`30 frames`)** and `StartAttack()` on enter.
    - **Frame 6 (`0.200s`)**: Spawns client-visible ground reticle **`bishop_targeting_fx`** (`reticule_pre` `8f` -> `reticule_loop` `12f`), clamped to `[3.0u, 12.0u]` from bishop.
    - **Tracking law (`SGbishop.lua:24-83`)**: Every tick during `attack`, `LerpTargetingXZDir` moves reticle toward target (aborts tracking if angular delta `>= 90°`) with `trackingspeed` starting at `0.50` and decrementing by `-0.02` per tick until `<= 0.02`. Thus the reticle **tracks Wilson for ~25 ticks (`0.833s`), then LOCKS stationary for the final ~5 ticks (`0.167s`)** before `t = 1.0s`!
    - **Frame 30 (`1.000s`, `ontimeout`)**: Kills reticle (`reticule_pst` `7f`) and transitions to `attack_shoot`.
  - **`attack_shoot` (detonation)**: Plays `atk2_pst` **`19f`** (`0.633s`, `caninterrupt` F12, `busy` removed F14).
    - **`atk2_pst` Frame 1 (total Frame 31 = `1.033s` from cast start)**: Spawns **`bishop_charge2_fx`** (`crackle_hit` `25f`) at locked `(tgtx, 0, tgtz)`.
    - **Lingering AoE Hitbox (`bishop_charge.lua:157-203`)**: Radius **`2.0 + target:GetPhysicsRadius(0)`** (**`2.5u`** vs Wilson!). **Stays actively damaging for `HIT_DURATION = 18 * FRAMES` (`0.600s`, F31..F48)**, hitting each non-ally entity at most once! (Can damage other non-clockwork mobs!)
  - **`hit`**: `hit` **`17f`** (`0.567s`, `busy` removed **F8**). `OnAttacked(nil, math.huge)` (`SGbishop.lua:12`): because `max_hitreacts = math.huge` and `DEFAULT_PROJECTILE_MAX_HITREACTS_MULTIPLIER = 0`, **every melee hit while bishop is not `busy` (walk/idle/caninterrupt) forces a `hit` flinch**, whereas projectiles observe `1.5s` hit recovery!
  - **`walk` / `taunt` / `sleep` / `death`**: `walk_pre` `4f`, `walk_loop` `20f` (F7..18 moving), `walk_pst` `9f`; `taunt` `42f`; `sleep_pre` `39f`, `sleep_loop` `33f`, `sleep_pst` `25f`; `death` `43f`.
- **Brain (`bishopbrain.lua`)**: `ChaseAndAttack(60s, 40u, walk=true)`. Does NOT back away during cooldown — leaving a huge **`~2.5s` melee punish window** once Wilson steps clear of the locked `2.5u` blast zone (without walking back into the `18f` lingering `bishop_charge2_fx`!).

### 8.4 `rook` & `rook_nightmare`
- **Stats** (`rook.lua`, `tuning.lua:610-617`):
  - `900 HP`, **`90` base dmg** with `playerdamagepercent = 0.5` -> **`45 dmg` to players, `90 dmg` to ALL non-chess mobs**!
  - `2.0s` period, `combat:SetRange(2)` (`hitrange = 2.0`), `walk = 5.0` (`3.0 u/s` eff.), **`run = 16.0 u/s`**, `target_dist = 12u`, `physics_radius = 1.5`, visual scale `0.66`.
- **NO Stationary Melee State (`SGrook.lua:18-32`)**: `doattack` enters `runningattack` if already in `run`, or `run(true)` (quick 7f charge into `runningattack`) if stationary.
- **30 Hz Stategraph (`SGrook.lua:160-460`, `rook.zip`)**:
  - **`run_start` (charge telegraph)**: Plays `atk_pre` **`7f`** -> `paw_loop` **`19f`**, `SetTimeout(1.0s)` (**`30 frames`**).
    - **Frame 15 (`0.500s`)**: Removes `canrotate` -> **charge heading locks**!
    - **Cancelable up to 3 times (`MAX_RUN_CANCELS = 3`)**: Holds `caninterrupt` during `run_start` and initial `run` while `(runcancels or 0) < 3`; melee hits use `OnAttacked(nil, math.huge)` to trigger `hit` (**`11f`**, `busy` removed at **F7**, `SGrook.lua:461-490`) and increment `runcancels`. On the 4th charge (or `CanQuickStartRun`), skips `run_start` straight into `run` without `caninterrupt`!
  - **`run` (charge)**: Plays `atk` **`7f` loop** at **`16.0 u/s`** (note: `ROOK_RUN_HIT_RECOVERY` is commented out at `SGrook.lua:214`; melee interruption is gated by `caninterrupt` / `runcancels < 3`, not a `2.0s` hit recovery!). Every `onupdate` runs **`DoRamAOE`** (`SGrook.lua:60-115`):
    - Hits ALL non-ally targets within **`2.0 + target:GetPhysicsRadius(0)`** (`2.5u` vs Wilson) inside front cone **`DiffAngle < 75°`** (`3.0s` `recentlycharged` debounce per victim).
    - Instantly destroys `"smashable"` props and deals **`90 dmg`** to non-chess mobs (great tactical tool in the Ruins — can clear spiders/monkeys/shadows, but wild clockworks are immune via `IsAlly`).
    - **Structure destruction (`rook.lua:59-97`)**: `oncollide` destroys ANY `workable` (except `ACTIONS.NET` — trees, boulders, statues, **Ancient Pseudoscience Stations**, pig houses!) 2 frames after collision whenever `speed^2 >= 42` (`>= 6.48 u/s`).
  - **`runningattack`**: `atk_collide` **`18f`** (`0.600s`, `caninterrupt` F12). Calls `StartAttack()` (`2.0s` cd), executes `DoRamAOE`; if nothing hit within last 6f, transitions to `run_stop`.
  - **`run_stop`**: `atk_skid` **`18f`** (`0.600s`, `caninterrupt`, `busy` off F12). Decelerates `0.8x -> 0.4x (F2) -> 0.2x (F4) -> 0.1x (F6) -> Stop (F8)`, restarts `2.0s` attack cooldown (`SGrook.lua:279`).
  - **`walk` / `taunt` / `sleep` / `death`**: `walk_pre` `4f`, `walk_loop` `20f` (F7..18 moving), `walk_pst` `9f`; `taunt` `40f`; `sleep_pre` `16f`, `sleep_loop` `54f`, `sleep_pst` `21f`; `death` `18f`.
- **Brain (`rookbrain.lua`, `chaseandram.lua`)**:
  - `ChaseAndRam(MAX_CHASE_TIME = 5.0s, CHASE_GIVEUP_DIST = 10u, MAX_CHARGE_DIST = 25u)`: aborts charge if target angle offset `> 60°` AND `dist >= 10u`.
  - While `combat:InCooldown()`, runs **`RunAway` (`5.0u..8.0u`)** at `3.0 u/s` effective walk speed (punish window!).

### 8.5 Client-Visible Observables & Sim-to-Real Traps
- **Observables**:
  - Knight: `"atk"` (F14 impact), `"taunt"`, `"hit"`.
  - Bishop: `"atk2_pre"`, `"atk2_loop"`, `"atk2_pst"` (F1 blast), ground prefabs **`"bishop_targeting_fx"`** (`reticule_pre`/`reticule_loop`/`reticule_pst`) and **`"bishop_charge2_fx"`** (`crackle_hit`, active F0..17!).
  - Rook: `"atk_pre"`, `"paw_loop"` (heading locks at F15!), `"atk"` (`16 u/s` charge along `Transform:GetRotation()`), `"atk_collide"`, `"atk_skid"`.
- **Traps**:
  1. **Bishop lingering hitbox**: Stepping back into `bishop_charge2_fx` within `0.60s` (`18f`) of detonation still hits Wilson for `60–100 dmg` + `0.8s` stun!
  2. **Rook + second mob (Operator Rule)**: Never trade melee with another mob inside a rook's `paw_loop` / `atk` lane — back off and face one at a time, OR intentionally bait rook charges through non-chess mobs (`90 dmg` friendly fire!) while keeping Ancient Pseudoscience Stations out of the charge lane.
  3. **Bishop wet penalty**: Wetness pushes bishop damage from `60` up to `100` (`20 HP` armored!) + stun; dodging the locked `2.5u` reticle is mandatory.

---

## 9. Species Family 7: Sanity Shadows & Ruins Nightmare (`crawlinghorror`, `crawlingnightmare`, `terrorbeak`, `nightmarebeak`, `ruinsnightmare`)

**Sources**: `scripts/prefabs/shadowcreature.lua`, `scripts/prefabs/nightmarecreature.lua`, `scripts/prefabs/ruinsnightmare_horn_attack.lua`, `scripts/brains/shadowcreaturebrain.lua`, `scripts/brains/nightmarecreaturebrain.lua`, `scripts/stategraphs/SGshadowcreature.lua`, `scripts/stategraphs/SGruinsnightmare.lua`, `scripts/components/shadowcreaturespawner.lua`, `scripts/prefabs/nightmarefissure.lua`, `scripts/prefabs/nightmarelight.lua`, `scripts/components/nightmareclock.lua`, `scripts/components/combat_replica.lua:459-489`, `scripts/tuning.lua:2065-2085, 2781-2788, 6145-6165, 8406-8416`.

### 9.1 Critical Distinction: Sanity Shadows vs Fissure/Nightmarelight Creatures

| Property | Sanity Shadows (`crawlinghorror`, `terrorbeak`) (`shadowcreature.lua`) | Nightmare Creatures (`crawlingnightmare`, `nightmarebeak`, `ruinsnightmare`) (`nightmarecreature.lua`) |
|---|---|---|
| **Spawner** | `shadowcreaturespawner.lua` (player sanity `<= 15%`; maxpop `1` at `10–15%`, `2` at `<= 10%`; `50%` `terrorbeak` below `10%`, spawn interval `5..15s`) | `nightmarefissure` (max `1`) & `nightmarelight` (`1..2`) during `"wild"`/`"dawn"` (`65%` crawler, `35%` rare -> `40%` `ruinsnightmare` / `60%` `nightmarebeak`; `90%` `ruinsnightmare` in shadow rifts) |
| **Aggro Condition** | Only insane players (`IsCrazy()`: `<= 15%`, clears at `>= 17.5%`) within `20u` (retarget `3s`) | **ALL players** within `20u` regardless of sanity (retarget `1s`) |
| **Deaggro / Despawn** | `ShouldKeepTarget` drops when sane after `2.5s` (unless attacked within `6.0s` or player swung at it within `5.0s`); despawns when targetless & sane | **NO `ShouldKeepTarget`** — pursues forever until killed or `"dawn"` `ScheduleCleanup` (`0..60s` random despawn with empty loot!) |
| **Sanity Restore on Kill** | **`+15`** (`crawlinghorror`), **`+33`** (`terrorbeak`) (`shadowcreature.lua:258`) | **`0` (ZERO!)** (`onkilledbyother` is NOT wired in `nightmarecreature.lua`!) |
| **Sanity Aura** | `-100/min` ONLY when `HasTarget()` AND observer `IsCrazy()` | **`-100/min` unconditionally** |
| **Client `CanTarget` / `HostileToPlayerTest`** | Sane player CANNOT target unless `GetTarget() == player` (or hostile to another valid target); insane player can always target (`shadowcreature.lua:225-238`) | Always returns `true` (unless player has `shadowdominance` like Bone Helm) |
| **Physics / Pan Flute** | Ghost physics (`COLLISION.SANITY` only — walks through walls/pillars!); **Pan Flute IMMUNE** | Ghost physics (walks through walls/pillars!); **Pan Flute IMMUNE** |

### 9.2 Exact Stats & 30 Hz Stategraph Frames (`SGshadowcreature.lua`, `SGruinsnightmare.lua`)

| Prefab | HP | Dmg | Period | Atk / Hit Range (+0.5 Wilson) | Speed | Phys Rad | Attack Anim & Frames @ 30 Hz | Impact Frame | Teleport / Special Timings @ 30 Hz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| `crawlinghorror` / `crawlingnightmare` | 300 | 20 | 2.5s | 3.0 / 3.0 (3.5 / 3.5) | 3.0 | 1.5 | `atk_pre` `9f` + `atk` `17f` = **`26f`** (`0.867s`) | **F16** (`0.533s`) | `disappear` **`13f`** -> `appear` **`12f`** (`25f` total); post-attack 33.3% `taunt` **`59f`**, 66.7% `idle` |
| `terrorbeak` / `nightmarebeak` | 400 | 50 | 1.5s | 3.0 / 3.0 (3.5 / 3.5) | 7.0 | 1.5 | `atk_pre` `6f` + `atk` `16f` = **`22f`** (`0.733s`) | **F16** (`0.533s`) | `disappear` **`13f`** -> `appear` **`15f`** (`28f` total); post-attack 33.3% `taunt` **`40f`**, 66.7% `idle` |
| `ruinsnightmare` | **850** | 50 (+25 planar in rifts) | 1.5s | **3.5 / 3.5** (4.0 / 4.0) | 5.0 (6.5 rifts) | **2.0** | Stationary: `atk_pre` `6f` + `atk` `16f` = **`22f`**; **Moving**: `atk_walk_pre` `10f` + `atk` `16f` = **`26f`** | **F16** (static) / **F20** (moving!) | `disappear` **`14f`** -> `appear` **`15f`**; on hit: **75% `horn_attack`**, 25% teleport; post-attack 33.3% `taunt` **`46f`** |

### 9.3 Hit-Teleport Window & `ruinsnightmare` Double-Horn Pincer Counterattack
- **Teleport-on-Hit Rule (`SGshadowcreature.lua:16-20, 159-184`, `SGruinsnightmare.lua:12-16`)**:
  - `attacked` event triggers teleport/counterattack **UNLESS** current state has tag `"attack"`, `"hit"`, or `"noattack"`.
  - State `"attack"` holds `"attack"` tag for the **entire `atk_pre + atk` sequence** (`26f` Crawler, `22f` Beak, `22f`/`26f` Ruinsnightmare) until `animqueueover`.
  - **Practical consequence**: Hitting a shadow DURING its `attack` recovery (`F17..F25` on Crawler, `F17..F21` on Beak) deals damage **WITHOUT teleporting it** — letting Wilson land a second immediate hit once it enters `idle`/`taunt` (which THEN triggers teleport!). Conversely, hitting it while `idle`/`walk`/`taunt` triggers immediate `disappear` (`13f`) -> random passable teleport within `x0 ± 10, z0 ± 10` (4 attempts) -> `appear` (`12f`/`15f`).
- **`ruinsnightmare` Rift-Only Melee Dash (`SGruinsnightmare.lua:200-280`)**:
  - Forward velocity bursts (`10 -> 20 -> 10 -> 5 -> 2.5 -> 1.25 -> 0.67 -> 0` over F9..22 static or F13..26 moving) execute **ONLY when `inst.components.planarentity ~= nil`** (active Shadow Rifts)! In pre-rift caves, `ruinsnightmare` melee is stationary after entering `attack`.
- **`ruinsnightmare` Double-Horn Pincer (`SGruinsnightmare.lua:301-325`, `ruinsnightmare_horn_attack.lua`)**:
  - On `attacked` outside `attack`/`hit`/`noattack`, **`75%`** chance (`RUINSNIGHTMARE_HORNATTACK_CHANCE = 0.75`) enters `horn_attack`:
    1. Plays `disappear` (`14f`), teleports (`TryReappearingTeleport`), **calls `inst:Hide()` and adds `"invisible"` tag** (untargetable).
    2. Spawns **two `ruinsnightmare_horn_attack` pincers** on opposite sides of target (`10u` out along a random 45°-quantized axis), aimed straight at target's snapshotted position.
    3. Pincers accelerate cubically from **`5.5 -> 13.5 u/s`** (`+1.5 u/s` in rifts) over `0.7s`, checking hits every tick at radius **`1.25 + player_radius` (`1.75u` vs Wilson)** offset **`0.4u` forward** along heading, dealing **`50 dmg`** (+25 planar & knockback in rifts).
    4. When the two pincers meet (`distsq < 3`), both play `horn_atk_pst` (`20f`) and schedule `ruinsnightmare` to **`reappear` `1.0s` later** (`appear` `15f`).
  - **Dodge rule**: Stepping `>= 2.0u` perpendicular to the pincer line easily dodges both converging horns.
- **Nightmare Cycle Timing (`nightmareclock.lua`, `tuning.lua:2781-2788`)**:
  - `CALM = 12 segs` (`360s`), `WARN = 3 segs` (`90s`), `WILD = 5 segs` (`150s`), `DAWN = 2 segs` (`60s`), each `+ rand() * 3 segs` (`0..90s`).
  - `ShareTarget(attacker, 30, shadowcreature, max 1)` (`shadowcreature.lua:135`).

### 9.4 Cross-Reference vs `sim/dst-ag-sim/src/shadows.rs` & `mod/scripts/dst_mcp/combat.lua`
- `sim/dst-ag-sim/src/shadows.rs` matches `crawlinghorror`/`terrorbeak` speeds (`3`/`7`), HP (`300`/`400`), dmg (`20`/`50`), periods (`2.5s`/`1.5s`), attack lengths (`26f`/`22f`), impact (`F16`), and teleport-after-hit rules accurately. For `sim/dst-combat-sim`, add: (a) `nightmarecreature` 0-sanity-reward & sane-aggro rules, (b) `ruinsnightmare` (`850 HP`, `3.5u` reach, `2.0` phys radius, F16 static vs F20 moving impact, 75% `horn_attack` pincer state, rift-only dash), and (c) `ShouldKeepTarget` `2.5s / 6.0s / 5.0s` timers for sanity shadows.
- `combat.lua:201-207, 2681, 3248-3254` correctly checks `CanTarget`, `HostileToPlayerTest`, `"disappear"`/`"appear"`, `ruinsnightmare_horn_attack`, and F16 vs F20 impact timing.

---

## 10. Species Family 8: Minor Cave Mobs (`bat` & `slurper`)

### 10.1 `bat` (Batilisk)
**Sources**: `scripts/prefabs/bat.lua`, `scripts/brains/batbrain.lua`, `scripts/stategraphs/SGbat.lua` (`L186-199, 821-953, 1700-1855`), `scripts/components/teamleader.lua`, `scripts/components/teamattacker.lua`, `scripts/tuning.lua:987-995`.

- **Tuning & Stats (`bat.lua`, `tuning.lua:987-995`)**:
  - `50 HP`, `20 dmg`, `1.0s` attack period, **`attackrange = 1.5`, `hitrange = 1.0`** (`2.0u` trigger / `1.5u` hit vs Wilson!), **`HitArc = 180°`** (`DEFAULT_HIT_ARC`).
  - **`walkspeed = runspeed = 8.0 u/s`** (`MakeGhostPhysics(1, 0.5)`, `flying`, `allowocean = true`, ignores creep and ground speed multipliers!).
  - `target_dist = 8.0u`, `sanityaura = -25/min` (`-40/min` when acid-infused), `sleeper` resistance **`3`** (`AddSleepExStates` -> **Pan Flute sleeps `20s`** and lands bat on ground).
  - **NO VAMPIRE HEAL** on `bat`! (`bat` never heals on attack; vampire lifesteal belongs solely to the crafted `batbat` weapon. Acid-infused bats get `BERSERKER` `30 dmg / 10.0 u/s` and steal nitre.)
  - *(Note: `SGbat.lua:1030-1699` `chomp_attack`/`howl` states are exclusively for `bat_boss`, NOT ordinary `bat`.)*
- **30 Hz Stategraph (`SGbat.lua:186-199, 821-953, 1700-1805`, `bat_basic.zip`)**:
  - **`attack`**: `atk` **`21f`** (`0.700s`), `StartAttack()` on enter. Forward swoop via `SetMotorVelOverride`: F0..F4 `1.5 u/s`, **F5..F9 `6.0 u/s`**, **F10 (`0.333s`)**: `DoAttack` (`1.5u` vs Wilson, `HitArc = 180°`) + vel `2.0`, F11 `1.0`, F12 `0.5`, F13 Stop, F15 `caninterrupt`. Total swoop displacement ~`1.35u`.
  - **`hit`**: `hit` **`12f`** (`0.400s`), `caninterrupt` F9, `busy` removed F10, queues `doattack` at F10. Standard `0.75s` hit recovery (`HitRecoveryDelay`).
  - **`walk` / `sleep` / `death`**: `fly_loop` `20f` continuous (`8.0 u/s`); `sleep_pre` `30f`, `sleep_loop` `40f`, `sleep_pst` `20f`; `death` **`37f`** (`1.233s`, lands at F15).
- **Brain & `TeamLeader`/`TeamAttacker` Flock Orbit (`bat.lua:58-110`, `batbrain.lua`, `teamleader.lua`, `teamattacker.lua`)**:
  - **Solo / Pair (`< 3` bats)**: Direct `ChaseAndAttack` + `ShareTarget(attacker, 40 * SpringMod, IsBat, max 5)` on `attacked`.
  - **Flock (`>= 3` bats, `min_team_size = 3`, `max_team_size = 6`)**: Automatically forms a `TeamLeader` orbiting the player at **`radius = 5.0u`** (`ORDERS.HOLD`, rotating around target!). Every **`3.0s`** (`timebetweenattacks`), sends **`1` bat (75%) or `2` bats (25%)** into `0.5s` `ORDERS.WARN` (steps inward `1u`) -> `ORDERS.ATTACK`. As soon as a bat lands a hit, it drops target and returns to the `5u` orbit!
- **Client Observables & Traps**:
  - `AnimState` `"atk"` (fast **F10 = 0.333s** impact!), `"hit"`, `"fly_loop"`; `replica.combat:GetTarget()`.
  - Because `bat` has `50 HP` (1 fresh hambat hit or 2 axe hits) and `8.0 u/s` flight speed, trying to outrun an aggroed bat on foot fails — baiting its tiny `1.5u` hit range / `180°` arc or one-shotting it with a hambat is far cleaner.

### 10.2 `slurper`
**Sources**: `scripts/prefabs/slurper.lua`, `scripts/brains/slurperbrain.lua`, `scripts/stategraphs/SGslurper.lua`, `scripts/components/inventory.lua:721-735, 1219-1280`, `scripts/tuning.lua:647-651`.

- **Tuning & Stats (`slurper.lua:254-340`, `tuning.lua:647-651`)**:
  - `200 HP`, `30 dmg`, `5.0s` attack period, `attackrange = 8.0`, `hitrange = 8.0` (triggers roll from **`8.5u`**, but actual damage & head-attach check **`inst:IsNear(target, 2.0)`** raw center-to-center!).
  - **`walkspeed = 9.0 u/s`** (`roll_loop` continuous — faster than Wilson!).
  - `physics_radius = 0.5`, `sanityaura = -25/min` (`-SANITYAURA_SMALL`), `sleeper` resistance **`1`** (sleeps when `< 5u` of home & `cansleep`; **Pan Flute sleeps `20s`**).
  - Emits `slurperlight`: **`radius = 1.0`** on ground, **`radius = 3.0`** while attached to a player's head!
- **30 Hz Stategraph (`SGslurper.lua:98-268`, `slurper_basic.zip`)**:

| State | Anim & Exact Frames @ 30 Hz | Tags | Impact / Lunge / Head-Attach Details |
|---|---|---|---|
| **`attack`** | `atk` **`37f`** (`1.233s`) | `attack`, `busy` | Calls `StartAttack()` (`5.0s` cd) on enter. Stationary windup F0..F19 (`0.667s`, tracks facing on enter). **F20..F30 (`10f` = `0.333s`)**: `SetMotorVelOverride(20, 0, 0)` (**`6.67u` straight roll**!). **F30 (`1.000s`)**: stops, deals **`30 dmg`** ONLY if `inst:IsNear(target, 2.0)` (`<= 2.0u` raw!). Regardless of whether roll hit, if `HatTest(target)` is true (target has inventory/canwearhat and current head item lacks `"monsterhat"` tag — note **`footballhat` / `slurtlehat` / `minerhat` do NOT have `"monsterhat"`!**), **immediately transitions to `headslurp` at F30**! |
| **`headslurp`** | `headslurp` **`24f`** (`0.800s`) | `attack`, `busy` | **F8..F23 (`15f` = `0.500s`)**: jumps forward at **`8.0 u/s`** (**`4.0u` lunge**). **F24 (`0.800s`)**: if `inst:IsNear(target, 2.0)` AND `HatTest(target)`: calls **`target.components.inventory:DropItem(oldhat)`** (knocking helmet onto ground!) and **`target.components.inventory:Equip(inst)`** (attaching ITSELF into `EQUIPSLOTS.HEAD`!). If miss -> `headslurpmiss`. |
| `headslurpmiss` | `headslurpmiss` **`17f`** (`0.567s`) | `attack`, `busy` | Transitions to `taunt` **`53f`** (`1.767s`, or `burp` `43f` if previously fed) -> huge **`70f` (`2.333s`)** punish window on missed headslurp! |
| `hit` | `hit` **`12f`** (`0.400s`) | `busy` | Standard `CommonHandlers.OnAttacked()` (`0.75s` hit recovery). |
| `walk` / `sleep` / `death` | `roll_pre` `7f`, `roll_loop` `12f`, `roll_pst` `7f`; `sleep_pre` `7f`, `sleep_loop` `31f`, `sleep_pst` `26f`; `death` **`43f`** (`1.433s`) | Standard | Continuous `9.0 u/s` roll. |

- **Head-Attachment & Unequipping Mechanics (`slurper.lua:124-212`, `inventory.lua:1219-1280`)**:
  - **Hunger Drain**: Periodic task every **`2.0s`** subtracts **`-3 hunger`** (`-1.5 hunger/s`) while `hunger > 0` (or `-5 HP / 2s` if owner lacks a `hunger` component).
  - **Light & Armor Loss**: Replaces Wilson's helmet (dropping the helmet on the floor!) — **Wilson instantly loses head-slot armor protection** until re-equipping a helmet! Slurper emits `radius 3` light (`hat_slurper` override).
  - **Detaching via Normal Client Action**: `slurper` has NO `ShouldPreventUnequipping()` restriction and sets **`cangoincontainer = false`** (`slurper.lua:293`)! Therefore `RPC.UseItemFromInvTile` (unequip head slot) or equipping another helmet calls `Inventory:Unequip` -> `Inventory:DropItem` **instantly (`0t`, `inventory.lua:1254-1263`)**, running `slurper`'s `OnUnequip`: drops the slurper alive onto the ground at Wilson's feet, cancels the hunger drain task, resets its `"home"` to the drop location, and sets `cansleep = true` after `10.0s`.
- **Brain (`slurper.lua:96-122`, `slurperbrain.lua`)**:
  - Retargets every `3.0s` within **`15u`** (only if `< 30u` from `"home"`).
  - `KeepTarget`: drops when slurper `>= 30u` from `"home"`. No `ShareTarget`.
- **Client-Visible Observables & Sim-to-Real Traps**:
  - **Observables**: `AnimState` `"atk"` (windup F0..19, roll F20..30!), `"headslurp"` (jump F8..23, attach F24!), `"headslurpmiss"`, `"taunt"`; `player.replica.inventory:GetEquippedItem(EQUIPSLOTS.HEAD)` equals prefab `"slurper"` when attached!
  - **Traps**:
    1. **Perpendicular sidestep beats both stages**: Because `atk` rolls `6.67u` straight along locked facing (F20..30) and `headslurp` jumps `4.0u` straight (F8..23), stepping perpendicular (`combat.lua:177-181, 761-767`) avoids BOTH the `30 dmg` roll AND the helmet knock-off, opening a **`70f` (`2.33s`)** punish window (`headslurpmiss` 17f + `taunt` 53f).
    2. **Head-slot recovery**: If attached in a multi-mob fight (e.g., Ruins!), Wilson loses head armor immediately (`footballhat` is on the ground!). The RL policy / actuator MUST observe `head_slot.prefab == "slurper"` and immediately trigger head-slot unequip/drop (or swap helmet) and pick up the dropped helmet once safe.

---

## 11. Simulator Implementation Checklist (`sim/dst-combat-sim`)

To guarantee zero sim-to-real drift across all cave & ruins encounters (including `docs/COMBAT_TRIALS.md` multi-mob scenarios):

1. **Exact Stutter-Step Integrators**: Model frame-gated locomotion for `bunnyman` (`walk_loop` F4..12 / 15, `run_loop` F4..8 / 10), `slurtle`/`snurtle` (`walk_loop` F13..21 / 21), and all 6 clockworks (`walk_loop` F7..18 / 20). Do NOT substitute raw `walkspeed`/`runspeed`.
2. **Cooldown Quirks**: Replicate missing `StartAttack()` in `spider_spitter`'s `spitter_attack` (`64f` cadence) and `monkey`'s `throw` (`29f` cadence), plus `bunnyman` clearing `busy`/`attack` at F13 of `atk`.
3. **Armor & Hit-Reaction Quirks**: Replicate `spider_hider` (`75%` DR in `shield`, `0%` DR + `shield` tag in `unhide`), `slurtle`/`snurtle` (`95%` DR hardcoded for both, `0%` in `emerge`), `bishop` melee always-flinch outside `busy` (`max_hitreacts = inf`), `rook` `MAX_RUN_CANCELS = 3`, `worm` `"invisible"` underground invulnerability & `"nohit"` during `attack`, and `shadowcreature`/`ruinsnightmare` no-teleport during `"attack"` state.
4. **Modern Reworks & Special Interactions**:
   - `bishop` tracking reticle (`trackingspeed` `0.50 -> 0.02`, `-0.02/tick`) + `18f` lingering `2.0 + r` electric AoE (`1.5x–2.5x` wet scaling + `0.8s` stun).
   - `rook` `DoRamAOE` (`2.0 + r`, ±75° cone, `45` vs player / `90` vs non-chess mobs, `workable` structure destruction).
   - `ruinsnightmare` F16 static vs F20 moving impact, 75% double-horn pincer counterattack (`10u` opposite spawn, cubic `5.5 -> 13.5 u/s`, `1.25 + r` hit radius offset `0.4u` forward), and `0` sanity reward on all `nightmarecreature` prefabs.
   - `slurper` `headslurp` helmet knock-off + head-slot attachment (`-3 hunger / 2s`) + client unequip action.
   - `bat` `TeamLeader` `5u` orbit when `>= 3` bats.
5. **Observation Boundary**: Expose ONLY client-visible fields (`x, z, rot`, `prefab`, client tags like `"nightmare"` / `"shell"` / `"invisible"`, `AnimState` animation name + frame index, `replica.combat:GetTarget()`, visible FX/projectiles like `bishop_targeting_fx`, `bishop_charge2_fx`, `spider_web_spit`, `monkeyprojectile`, `ruinsnightmare_horn_attack`, and Wilson's own inventory/head-slot state). Never expose hidden server HP, cooldown timers, `damagetaken` shell counters, or `runcancels` directly to the policy.
