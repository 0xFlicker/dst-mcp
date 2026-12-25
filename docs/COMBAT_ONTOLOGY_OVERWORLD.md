# DST Overworld Mob Combat Ontology (Clean-Room 30 Hz Specification)

Clean-room mechanical specification for building the 30 Hz Rust combat simulator (`sim/dst-combat-sim`) that replaces the scripted encounter controller in [combat.lua](../mod/scripts/dst_mcp/combat.lua) with a unified RL combat policy.

> **Provenance & Clean-Room Boundary:** All numerical constants, frame timelines, state-transition rules, and animation lengths below were audited in memory from the locally installed Don't Starve Together game bundles (`scripts.zip` and `data/anim/*.zip`) and cross-referenced against [combat.lua](../mod/scripts/dst_mcp/combat.lua), [COMBAT_TRIALS.md](COMBAT_TRIALS.md), and [server-operations.mjs](../scripts/server-operations.mjs). Citations refer to internal archive paths (`scripts/...:line` and `anim/*.zip`). No Klei Lua source is copied into this document.

---

## 1. Shared 30 Hz Engine & Combat Rules

### 1.1 Simulation Clock, Scaling, and Geometry

- **Tick rate:** Fixed 30 Hz (`FRAMES = 1/30 s = 0.03333 s`). Stategraph frame-timed events fire on frame `N` after state entry (`0`-indexed). Animation lengths below are exact 30 FPS frame counts from the corresponding `anim.bin` asset files (`animover` / `animqueueover` fires when the clip completes).
- **Spring Combat Modifier (`SpringCombatMod`):** `TUNING.SPRING_COMBAT_MOD = 1.33` (`scripts/tuning.lua:433`). Multiplies any radius or chase timer wrapped in `SpringCombatMod(x)` during Spring (notably `Combat:ShareTarget` range and several retarget/chase constants).
- **Player baseline (Wilson):** Mass `75`, physics radius `0.5` (`scripts/prefabs/player_common.lua:2451`), walk `4.0 u/s`, run `6.0 u/s` (`scripts/components/locomotor.lua:301-302`), freeze resistance `4` with `3.0 s` wear-off (`scripts/prefabs/player_common.lua:2714-2715`, `scripts/tuning.lua:2276`).
- **Combat component defaults (`scripts/components/combat.lua:29-30, 69`):** If a prefab does not call `SetRange` or `SetAttackPeriod`, it inherits `attackrange = 3.0`, `hitrange = 3.0`, `min_attack_period = 4.0`.
- **Range checks (3D Euclidean, target physics radius added, attacker radius NOT added):**
  - Attack trigger (`CalcAttackRangeSq`, `scripts/components/combat.lua:1022-1025`): `dist <= attackrange + target_physics_radius`.
  - Impact validation (`CalcHitRangeSq`, `scripts/components/combat.lua:1032-1035`): `dist <= hitrange + target_physics_radius`.
  - **Hit Arc (`SetHitArc`, `scripts/components/combat.lua:1090-1098`):** Optional directional cone check at impact. When `hitarc` is set (e.g., `TUNING.DEFAULT_HIT_ARC = 180` degrees on pigs/werepigs/frankenpigs/merms, `scripts/tuning.lua:109`), the hit connects only if `2 * DiffAngle(attacker_rotation, angle_to_target) <= hitarc` (i.e. target lies within `±90°` of attacker's locked facing at impact).
- **Attack start vs impact:**
  - `Combat:CanAttack` (`scripts/components/combat.lua:780-795`) requires: valid target, `canattack`, not `InCooldown()`, distance within `CalcAttackRangeSq`, and `not sg:HasStateTag("busy") or sg:HasStateTag("hit")`.
  - `Combat:StartAttack` (`scripts/components/combat.lua:763-768`) snaps facing toward the target (`ForceFacePoint`, assuming default `forcefacing = true`) and immediately starts the attack cooldown (`laststartattacktime = now`; `InCooldown()` is true until `now >= laststartattacktime + min_attack_period`).
  - `Combat:DoAttack` (`scripts/components/combat.lua:1120-1242`) runs at the stategraph's impact frame: re-checks `CanHitTarget` (hit range + hit arc), emits `onattackother` on hit or `onmissother` on miss.

### 1.2 `ChaseAndAttack`, `BattleCry`, and `ShareTarget`

- **`ChaseAndAttack` (`scripts/behaviours/chaseandattack.lua:1-120`):**
  - Sleeps `0.125 s` between visits (`chaseandattack.lua:117`).
  - **Stop-vs-move threshold (`chaseandattack.lua:85-94`):** When running (`locomotor:WantsToRun()`), it walks/runs toward the target until `dist <= self_radius + target_radius` (note: `-0.1 + 0.1` cancels), i.e., **collision contact**, rather than stopping at `attackrange`! When walking (`walk = true`), it stops at `CalcAttackRangeSq`. Attack attempts (`TryAttack()`) still fire as soon as `dist <= CalcAttackRangeSq`.
  - **Chase timeout reset (`chaseandattack.lua:17-18, 30-34, 96-115`):** Listens for **both** `onattackother` and `onmissother`. Either event clears `startruntime = nil`, which resets the `max_chase_time` clock on the next visit! This is the exact engine mechanism behind beefalo herd splitting: baiting a single missed swing renews a beefalo's `6.0 s` chase clock without dealing damage or triggering `ShareTarget`.
  - **`BattleCry` (`scripts/components/combat.lua:539-564`):** Called when `ChaseAndAttack` starts and whenever `startruntime` resets after a swing. Default cooldown is `5 + rand(0, 3)` seconds (`5–8 s`). For non-talking mobs whose stategraph defines a `"taunt"` state and is not `"busy"`, `BattleCry` immediately forces `GoToState("taunt")`.
- **`ShareTarget` (`scripts/components/combat.lua:188-218`):** Scans `SpringCombatMod(range)` around the **attacked/calling mob** (not the player) for up to `maxnum` living allies passing `fn`, calling `SuggestTarget(target)` (which only sets a target if the ally currently has `target == nil`).

### 1.3 Hit Reactions, Super-Armor, and Stunlock Matrix

- **Standard hit-recovery cooldown (`scripts/stategraphs/commonstates.lua:93-143, 299-321`):**
  - Default melee hit-recovery window: `TUNING.DEFAULT_HIT_RECOVERY = 0.75 s` (`scripts/tuning.lua:110`).
  - Projectile multiplier: `2.0x` delay (`1.5 s`), and `DEFAULT_PROJECTILE_MAX_HITREACTS_MULTIPLIER = 0` disables multi-hit stunlock allowance for ranged attacks (`scripts/tuning.lua:111-112`).
  - If `max_hitreacts` is set (e.g., `2` for pigs/werepigs/frankenpigs/merms, `math.huge` for beefalo), the mob allows up to `max_hitreacts` hit reactions within the cooldown before ignoring further flinches.
  - **Idle-on-cooldown bypass (`commonstates.lua:133`):** Even while hit-recovery is on cooldown, `CommonHandlers.OnAttacked` still allows a hit reaction if `combat:InCooldown() and sg:HasStateTag("idle")`.
  - **`CommonHandlers.OnAttacked` busy guard (`commonstates.lua:304-306`):** Blocks entering `"hit"` whenever the current state has `"busy"` unless it also has `"caninterrupt"` or `"frozen"`.
  - **`CommonHandlers.OnAttack` hit-cancel (`commonstates.lua:351-359`):** Allows `doattack` to interrupt any state with tag `"hit"` (unless `"electrocute"`), even if that state also carries `"busy"`!

| Mob | `attacked` Handler | Hit-Recovery Delay | Max Stun Locks | Super-Armor States | `"hit"` Anim & Tags | Can `doattack` Cancel `"hit"`? |
| --- | --- | --- | --- | --- | --- | --- |
| `spider` | Custom (`SGspider:30-45`) | **None** | **Infinite** | `shield`, `knockback`, `electrocute` only (NOT `attack`!) | `hit` (16f), `{busy}` (`hit_stunlock`) | **No** (100% stunlockable) |
| `spider_warrior` | Custom (`SGspider:30-45`) | **None** | **Infinite** (when vulnerable) | **`attack`, `moving`**, `knockback`, `electrocute` | `hit` (16f), **`{}` (no `busy`!)** | **Yes** (immediately, also `locomote` cancels!) |
| `tallbird` | `CommonHandlers.OnAttacked()` | `0.75 s` | `1` | `attack` (frames 0–13 only!), `busy` | `hit` (16f), `{hit}` (no `busy`!) | **Yes** (both `SG` & `CanAttack` allow) |
| `beefalo` | Custom (`SGBeefalo:55-66`) | `0.75 s` (proj only) | **`math.huge` (melee)** / `1` (proj) | **`attack`**, `electrocute` | `hit` (15f), **`{}` (no `busy`!)** | **Yes** (breaks melee chain when 4s CD ends) |
| `werepig` | `CommonHandlers.OnAttacked(nil, 2)` | `0.75 s` | `2` (`PIG_MAX_STUN_LOCKS`) | `attack` (f0–25), `howl`, `eat`, `busy` (NOT `transformWere`!) | `hit` (14f), `{busy}` (no `hit`!) | **No** (locked full 14f) |
| `frankenpig` | `CommonHandlers.OnAttacked(nil, 2)` | `0.75 s` | `2` (`PIG_MAX_STUN_LOCKS`) | `hn_attack` (f0–21), `busy` | `hit` (14f), `{busy}` (no `hit`!) | **No** (locked full 14f) |
| `hound` / `firehound` / `icehound` | Custom (`SGhound:23-32`) | **None** | **Infinite** (outside `attack`) | **`attack`**, `electrocute`, `knockback` | `hit` (13f), `{busy, hit}` | **Yes** (immediately when 2s CD ends) |
| `bee` / `killerbee` | Custom (`SGbee:13-21`) | **None** | **Infinite** | `electrocute`, `knockback` only (NOT `attack`!) | `hit` (24f), `{busy}` | **No** (100% stunlockable, interrupts `attack`!) |
| `frog` | Custom (`SGfrog:39-47`) | `0.75 s` | `1` | `busy`, **`attack`** | `hit` (11f), `{busy}` | **No** (locked full 11f) |
| `merm` | Custom w/ `HitRecoveryDelay` (`SGmerm:105-117`) | `0.75 s` | `2` (`MERM_MAX_STUN_LOCKS`) | `attack`, `busy` | `hit` (14f), `{hit, busy}` | **Yes** (breaks out when 3s CD ends) |
| `butterfly` | None (1 HP dies on hit) | N/A | N/A | N/A | None | N/A |
| `mole` | Custom (`SGmole:25-43`) | **None** | N/A | `busy` (non-hammer); `noattack` underground | `hit` (19f) / hammer->`stunned` (`6±2s`) | N/A (non-combat) |

### 1.4 Locomotion & Ground Modifiers (`scripts/components/locomotor.lua:305-306, 620-652`)

- **Spider creep (`GroundCreep`):** Entities with `triggerscreep = true` (default, including Wilson) suffer `slowmultiplier = 0.6` (`60%` speed -> Wilson runs at `3.6 u/s`) and fire `creepactivate` on overlapping spider dens. Entities with `triggerscreep = false` (spiders, bees, butterflies, moles) ignore creep slow and do not wake dens.
- **Speed bonus tiles (`fastmultiplier = 1.3`):** Applied only when `FasterOnRoad()` (roads/cobblestone), `FasterOnCreep()`, or `SetFasterOnGroundTile(tile, true)` is enabled. **Neither normal spiders (on web) nor normal merms (on marsh) have a speed boost**—spiders only disable the slow (`SetSlowMultiplier(1)`), and marsh tile speed bonus belongs solely to Wurt (`scripts/prefabs/wurt.lua:39-41, 669`).

### 1.5 Client-Visible Observables (Lag Compensation OFF)

Because the actor runs strictly client-side with Lag Compensation OFF, the RL observation interface in `sim/dst-combat-sim` must expose **only** values replicated to DST clients:
- **Replicated entity tags (`scripts/stategraph.lua:501-523` `SGTagsToEntTags`):** Only specific SG state tags replicate onto the entity as client-visible `HasTag(...)`: **`attack`**, **`busy`**, **`idle`**, **`moving`**, **`noattack`**, **`sleeping`**, `doing`, `hiding`, `invisible`, `working`, `boathopping`, `flight`, `lure`, `nibble`, `dirt`.
  - **NOT replicated:** `hit`, `jumping`, `running`, `caninterrupt`, `canrotate`, `hopping`, `landed`, `waking`, `nowake`, `nosleep`, `electrocute`, `knockback`. Never expose these directly to the policy!
- **Replicated prefab & component tags:** Pristine tags (`monster`, `hostile`, `spider`, `spider_warrior`, `tallbird`, `beefalo`, `pig`, `werepig`, `hound`, `bee`, `worker`, `killer`, `frog`, `merm`, `butterfly`, `mole`, `scarytoprey`, `largecreature`, `smallcreature`, `flying`, `herdmember`), plus dynamic component tags: `"isdead"` (health replica), `"sleeper"` (sleeper component).
- **Combat replica:** `mob.replica.combat:GetTarget()` replicates the mob's current aggro target entity (used for beefalo herd split detection, pursuit tracking, and defensive encounter triggers). Mob HP and attack cooldown are **not** replicated.
- **Animation & Transform:** `AnimState:IsCurrentAnimation(name)`, `AnimState:GetCurrentAnimationFrame()` (30 Hz index), `Transform:GetWorldPosition()`, and `Transform:GetRotation()` (4-faced or 2-faced visual facing, though entity rotation tracks server heading accurately on committed attacks/lunges).
- **Lag Compensation OFF timing quirks (live-observed in [combat.lua](../mod/scripts/dst_mcp/combat.lua) & [COMBAT_TRIALS.md](COMBAT_TRIALS.md)):**
  - Client-side movement/attack RPCs incur round-trip latency (~1–3 ticks on localhost; [combat.lua](../mod/scripts/dst_mcp/combat.lua#L16) budgets `0.12–0.15 s` = 4–5 ticks reaction/dispatch margin before impact).
  - Earliest ordinary Wilson melee release is `8/30 s` (`combat.lua:17`), which is not proof of damage; confirmed hits are observable via weapon durability decrement (`finiteuses`) or death (`isdead`).
  - A `WALKTO` RPC cancels player post-swing recovery and discards queued attack chains (`combat.lua:129`).

### 1.6 Pan Flute Sleep Rules (`scripts/prefabs/panflute.lua:9-56, 129`, `scripts/components/sleeper.lua:13-335`)

- **Range & potency:** `TUNING.PANFLUTE_SLEEPRANGE = 15.0 u`, `TUNING.PANFLUTE_SLEEPTIME = 20.0 s`, `PANFLUTE_USES = 10` (`scripts/tuning.lua:1930-1932`).
- **Eligibility check (`panflute.lua:29-55`):** Affects every entity within 15 u (excluding musician) that has tag `"sleeper"` (or `"player"` in PvP), is not frozen, pinned, or fossilized, and has a `sleeper` component. Calls `sleeper:AddSleepiness(10, 20)`.
- **Resistance resolution (`sleeper.lua:248-257`):**
  - `sleepiness > resistance`: **Instant** `GoToSleep(20)`.
  - `sleepiness == resistance`: Delayed `GoToSleep(20)` after `resistance` seconds.
  - `sleepiness < resistance`: No sleep; `sleepiness` decays by `1` every `wearofftime` (`10 s`).
- **On `GoToSleep(sleeptime)` (`sleeper.lua:279-308`):** Stops brain, **clears `combat.target = nil`**, stops locomotor, fires `"gotosleep"` event, and schedules the first `waketestfn` poll after `sleeptime` (`20 s`, multiplied by diminishing-returns factor if enabled—**none** of the overworld mobs in this audit enable `diminishingreturns`, so every flute use yields the full `20 s` before the first wake test!). Subsequent wake tests poll every `testperiod + rand(-0.5, 0.5)` seconds (default `testperiod = 4 s`).
- **Wake-on-hit (`sleeper.lua:1-5, 34-36`):** Any `attacked`, `onignite`, or `firedamage` event calls `WakeUp()` immediately, restarting the brain and emitting `"onwakeup"`.
  - **Sleep state transitions (`commonstates.lua:1203-1268, 1726-1815`):**
    - `AddSleepStates`: `sleep` (`sleep_pre`, tags `{busy, sleeping}`) -> `sleeping` (`sleep_loop`, `{busy, sleeping}`) -> on `onwakeup`, transitions to `wake` (`sleep_pst`, `{busy, waking}`). Note: if attacked while asleep, `attacked` fires `WakeUp()` AND (if SG checks `attacked`) either enters `"wake"` (`sleep_pst`) or `"hit"` depending on SG busy-guard! Most SGs using `CommonHandlers.OnAttacked()` ignore `"hit"` while `"busy"` (sleeping), so hitting a sleeping mob wakes it into `"wake"` (`sleep_pst`, full wake animation duration!)—**EXCEPT** mobs whose custom `attacked` ignores `"busy"` (spiders, beefalo, hounds, bees) immediately interrupt sleep directly into `"hit"`!
    - `AddSleepExStates` (used by `beefalo`, `bee`/`killerbee`): `sleep` (`sleep_pre`) carries `"nowake"`, delaying wake transition until `sleep_pre` finishes, and `wake` (`sleep_pst`) carries `"nosleep"`.

---

## 2. Master Summary Table (All Target Overworld Species)

| Prefab / Form | HP | Dmg | Atk Period (s) | Atk / Hit Range (u) | Hit Arc | Walk / Run (u/s) | Radius / Mass | Windup -> Impact -> End (30 Hz frames) | Pan Flute Sleep? (Res) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `spider` | 100 | 20 | 3.0 | 3.0 / 3.0 | 360° | 3.0 / 5.0 | 0.5 / 10 | `atk` 0 -> **25f** -> 43f (1.433s) | Yes (res 2, 20s) |
| `spider_warrior` | 400 | 20 | 4.0–6.0* | 6.0 / 3.0 (melee `<=3.0`) | 360° | 4.0 / 5.0 | 0.5 / 10 | Melee: `atk` -> **25f** -> 43f; Leap: `warrior_atk` (dash f8–20 @ 20u/s) -> **19f** -> 29f -> `taunt` 31f | Yes (res 2, 20s) |
| `tallbird` | 800 | 50 | 2.0 | 3.0 / 3.0 | 360° | 7.0 / — | 0.5 / 10 | `atk_pre`(10f)+`atk`(21f) -> **12f** -> clear tags 14f -> 31f | Yes (res 3, 20s) |
| `beefalo` (wild) | 1000 | 34 | 4.0 | 3.0 / 3.0 | 360° | 1.0 / 7.0 | 0.5 / 100 | `atk_pre`(5f)+`atk`(21f) -> **15f** -> 26f | Yes (res 3, 20s) |
| `pigman` (`werepig`) | 525 | 40 | 2.0 | 3.0 / 3.0 | **180°** | 3.0 / 7.0 | 0.5 / 50 | `were_atk_pre`(15f)+`were_atk`(7f)+`were_atk_pst`(10f) -> **16f** (lunge f0–21) -> 32f | Yes (res 3, 20s) |
| `pigman` (`frankenpig`) | 600† | 40 | 2.0 | **2.5 / 3.0** | **180°** | 0.8 / 9.0‡ | 0.5 / 50 | `were_atk_pre`[f4..15](11f)+`were_atk`(7f)+`halloween_atk_pst`(10f) -> **12f** (lunge f0–17) -> 28f | **NO** (`res = inf`) |
| `hound` | 150 | 20 | 2.0 | 3.0 / 3.0 | 360° | — / 10.0 | 0.5 / 10 | `atk_pre`(14f)+`atk`(9f) -> **16f** -> 23f (33% `taunt` 39f / 67% `idle`+`atk_pst` 4f) | Yes (res 3, 20s) |
| `firehound` | 100 | 30 | 2.0 | 3.0 / 3.0 | 360° | — / 10.0 | 0.5 / 10 | Same as `hound`; **death: 3x `houndfire`** (3u dmg radius, 6–9.5 DPS) | Yes (res 3, 20s) |
| `icehound` | 100 | 30 | 2.0 | 3.0 / 3.0 | 360° | — / 10.0 | 0.5 / 10 | Same as `hound`; **death: 4u cold blast (`+2` coldness)** | Yes (res 3, 20s) |
| `bee` | 100 | 10§ | 2.0 | 0.6 / 0.6 | 360° | 4.0 / — | 0.5 / 1 | `atk` -> **15f** -> 27f | Yes (res 1, 20s) |
| `killerbee` | 100 | 10§ | 2.0 | 0.6 / 0.6 | 360° | 4.0 / — | 0.5 / 1 | `atk` -> **15f** -> 27f | Yes (res 1, 20s) |
| `frog` | 100 | 10 | 1.0 | 3.0 / 3.0 | 360° | 4.0 / 8.0 (hops) | 0.3 / 1 | `atk_pre`(17f)+`atk`(28f) -> **25f** (steals 1 inv item!) -> 45f | Yes (res 1, 20s) |
| `merm` | 500‖ | 30‖ | 3.0 | 3.0 / 3.0 | **180°** | 3.0 / 8.0 | 0.5 / 50 | `atk` -> **13f** -> 32f | Yes (res 1, 20s) |
| `butterfly` | 1 | 0 | — | — | — | 4.0 / — | 0.5 / 1 | Non-combat; hover `idle_flight_loop` 44f before `moving` | **NO** (no sleeper) |
| `mole` | 30 | 0 | — | — | — | 2.75 / — | 0.5 / 99999 | Non-combat; underground `"noattack"`; hammer -> `stunned` 6±2s | Yes (res 1, surfaces!) |

\* `spider_warrior` attack period is randomized at spawn to `4.0 + rand(0, 2)` s (`scripts/prefabs/spider.lua:797`).
† `frankenpig` regenerates `12.5 HP` every `5 s` (`2.5 HP/s`, `scripts/tuning.lua:9849-9850`).
‡ `frankenpig` ramps run speed from `0.8` -> `2.85` -> `5.925` -> `7.46` -> `8.23` -> `9.0 u/s` (`scripts/stategraphs/SGpig.lua:483-514`).
§ Bees deal `+10` bonus damage (`20` total) to targets with `"allergictobees"` (`scripts/prefabs/bee.lua:56-58`, `scripts/tuning.lua:1108`).
‖ `merm` increases to `560 HP` / `40 dmg` while a Merm King is alive (`scripts/tuning.lua:4731-4732`), plus passive regen `500/(480*2)*10 = 5.208 HP` every `10 s` (`scripts/tuning.lua:4710-4711`).

---

## 3. Detailed Per-Species Combat Specifications

### 3.1 `spider` (Normal Overworld Spider)

**Citations:** `scripts/prefabs/spider.lua:200-332, 572-783`, `scripts/brains/spiderbrain.lua:1-209`, `scripts/stategraphs/SGspider.lua:1-333, 499-528, 689-706`, `scripts/prefabs/spiderden.lua:142-176, 340-425`, `scripts/tuning.lua:1007-1018, 1117-1124, 6296-6305`, `anim/ds_spider_basic.zip`.

- **Core stats:** HP `100`, damage `20`, attack period `3.0 s`, attack range `3.0 u`, hit range `3.0 u` (default), hit arc `360°`, walkspeed `3.0 u/s`, runspeed `5.0 u/s`, physics mass `10`, radius `0.5 u`.
- **Web / creep speed:** Sets `locomotor:SetSlowMultiplier(1)`, `SetTriggersCreep(false)`, `pathcaps = { ignorecreep = true }` (`spider.lua:573, 636-638`). **Does NOT receive a `1.3x` web speed bonus** (does not call `SetFasterOnCreep(true)`). It simply moves at full `5.0 u/s` on creep while Wilson is slowed to `0.6x = 3.6 u/s`.
- **Stategraph timings @ 30 Hz (`SGspider.lua`, `ds_spider_basic.zip`):**
  - `premoving`: `walk_pre` (`6f = 0.200 s`), tags `{moving, canrotate}`, calls `WalkForward()` (`3.0 u/s`) -> transitions to `moving`.
  - `moving`: `walk_loop` (`17f = 0.567 s`), tags `{moving, canrotate}`, calls `RunForward()` (`5.0 u/s`).
  - `idle`: `idle` (`2f` looping; `walk_pst` `7f` pushed on stop), tags `{idle, canrotate}`; `30%` chance to set random `2–4 s` timeout to `taunt`.
  - `taunt` / `born` / `investigate`: `taunt` (`31f = 1.033 s`), tags `{busy}` -> `idle`.
  - `attack`: `atk` (`43f = 1.433 s`), tags `{attack, busy}`.
    - `0f`: `Physics:Stop()`, `StartAttack()` (faces target, restarts 3.0s cooldown).
    - `10f`: attack sounds.
    - **`25f` (`0.833 s`)**: `combat:DoAttack(target)` (checks `dist <= 3.0 + 0.5 = 3.5 u` vs Wilson).
    - `43f` (`animover`): -> `idle`.
  - `hit_stunlock`: `hit` (`16f = 0.533 s`), tags `{busy}`, `Physics:Stop()` -> `idle`.
  - `death`: `death` (`27f = 0.900 s`), tags `{busy}`, removes colliders & drops loot on entry.
  - `sleep` / `sleeping` / `wake`: `sleep_pre` (`34f`), `sleep_loop` (`57f`), `sleep_pst` (`25f`).
- **Stunlock & hit-state rules (CRITICAL):**
  - On `attacked` (`SGspider.lua:30-45`), normal spiders (lacking `spider_warrior`/`spider_spitter`/`spider_moon`) transition to `"hit_stunlock"` whenever not in `shield`, `knockback`, or `electrocute`.
  - **No hit-recovery cooldown and NO `"attack"` super-armor:** Every hit interrupts `"attack"`, `"moving"`, `"taunt"`, `"sleep"`, or an ongoing `"hit_stunlock"` and resets it to frame 0 of `"hit_stunlock"` (16f busy lock). Because `"hit_stunlock"` has `{busy}` and NOT `"hit"`, `doattack` cannot cancel it. Wilson's normal melee period easily locks a single spider to death with zero counter-swings (verified in [COMBAT_TRIALS.md](COMBAT_TRIALS.md#L152-L162) and `combat.lua:5857-5860`).
- **Brain & aggro (`spiderbrain.lua`, `spider.lua`):**
  - `Retarget` every `1.0 s` (`spider.lua:771`): targets `"character"` (non-`spiderwhisperer`, non-`spiderdisguise`, player or non-monster) within `SpringCombatMod(4.0)` (`5.32 u` Spring), or `SpringCombatMod(6.0)` (`7.98 u` Spring) while investigating creep (`SPIDER_INVESTIGATETARGET_DIST`).
  - `KeepTarget` (`spider.lua:236-243`): retains any living non-ally target until `ChaseAndAttack` times out (`SpringCombatMod(8.0) = 8.0 s` / `10.64 s` Spring, `spiderbrain.lua:165`).
  - `OnAttacked` (`spider.lua:308-332`): sets target to attacker and calls `ShareTarget(attacker, 30, same-leader spider, 10)` (`39.9 u` in Spring, up to 10 spiders).
  - `OnHit` (`SummonFriends`, `spider.lua:292-302`): when a spider is hit within `SpringCombatMod(12.0)` (`15.96 u` Spring) of a `spiderden`, triggers the den's `OnHit` (`SpawnDefenders`)!
- **Den wake & creep (`spiderden.lua:142-176, 344-425`, `tuning.lua:1117-1124, 6305`):**
  - Creep radius by stage (T1/T2/T3): `{5, 9, 9}` u (`4` u if bedazzled). Max normal children: `{3, 6, 9}` (`floor(SpringCombatMod)`). Max warriors per hit: `{0, 1, 3}`. Emergency warriors (1 per player within `{10, 15, 20}` u): `{0, 4, 8}`.
  - **Creep step (`creepactivate` -> `SpawnInvestigators`):** releases up to `{1, 2, 3}` (`floor(SpringCombatMod)`) regular spiders (minus existing investigators) with `"investigate"` location at intruder's position (no attack blankout).
  - **Attacking den or hitting spider within 12 u (`SpawnDefenders`):** releases up to `{2, 4, 6}` spiders (prioritizing warriors up to stage cap) + 1 emergency warrior, targeting attacker, with **`combat:BlankOutAttacks(1.5 + rand(0, 2))`** (`1.5–3.5 s` initial attack lockout!).
- **Sleep & Pan Flute:** `sleeper` resistance `2` (Pan Flute `+10 > 2` -> instant `20 s` sleep). Sleeps naturally during `iscaveday` if homeless and no target; wakes on dusk/night, combat target, or hit (interrupts straight into `hit_stunlock`).
- **Client-visible observables:** Tags: `cavedweller`, `monster`, `hostile`, `scarytoprey`, `smallcreature`, `spider`, `canbetrapped`, `trader`, `sleeper` + active `SGTagsToEntTags` (`attack`, `busy`, `idle`, `moving`, `sleeping`). Anims: `atk`, `taunt`, `hit`, `death`, `walk_pre`, `walk_loop`, `walk_pst`, `idle`, `sleep_pre`, `sleep_loop`, `sleep_pst`.

---

### 3.2 `spider_warrior` (Spider Warrior)

**Citations:** `scripts/prefabs/spider.lua:232-234, 259-264, 572-756, 785-813`, `scripts/brains/spiderbrain.lua:132-209`, `scripts/stategraphs/SGspider.lua:30-84, 276-290, 311-372, 499-511`, `scripts/tuning.lua:1020-1030`, `anim/ds_spider_basic.zip`, `anim/ds_spider_warrior.zip`.

- **Core stats:** HP `400` (`200 * 2`), damage `20`, **attack period `4.0 + rand(0, 2)` s (`4.0–6.0 s` rolled once per instance at spawn!)**, attack range `6.0 u` (`SPIDER_WARRIOR_ATTACK_RANGE`), hit range `3.0 u` (`SPIDER_WARRIOR_HIT_RANGE`), melee trigger distance `3.0 u` (`SPIDER_WARRIOR_MELEE_RANGE`), hit arc `360°`, walkspeed `4.0 u/s`, runspeed `5.0 u/s`, physics mass `10`, radius `0.5 u`. Same creep immunity (`slowmultiplier = 1`, `triggerscreep = false`, no speed bonus).
- **Melee vs Leap (`warrior_attack`) decision (`SGspider.lua:49-56`):**
  - `ChaseAndAttack` calls `TryAttack()` as soon as `dist <= 6.0 + target_phys_radius` (`6.5 u` vs Wilson) and off cooldown.
  - Inside `doattack`:
    - If **`inst:IsNear(target, 3.0)`** (`dist <= 3.0 u`, center-to-center — **does NOT add target physics radius**): enters normal **`attack`** (`atk`, 43f, impact at `25f = 0.833 s`, zero lunge!).
    - If **`dist > 3.0 u`** (i.e., `3.0 < dist <= 6.5 u` vs Wilson): enters **`warrior_attack`** (leap!).
- **Leap (`warrior_attack`) exact 30 Hz kinematics (`SGspider.lua:335-372`, `ds_spider_warrior.zip`):**
  - Animation: `warrior_atk` (`29f = 0.967 s`), tags `{attack, busy, jumping}`.
  - `0f`: `locomotor:Stop()`, `EnableGroundSpeedMultiplier(false)`, `StartAttack()` (snaps rotation to target, restarts `4–6 s` cooldown!). Facing is **locked for the entire leap**.
  - `8f`: `Physics:SetMotorVelOverride(20, 0, 0)` (bursts straight forward at **`20.0 u/s`** along locked facing).
  - **`19f` (`0.633 s`)**: `combat:DoAttack(target)` — checks `CanHitTarget` using `hitrange = 3.0 + target_phys_radius` (`3.5 u` vs Wilson) from the warrior's **current** position after 11 frames of dash (`11/30 * 20 = 7.333 u` unobstructed travel!). Collision with the target or obstacles can halt travel earlier.
  - `20f`: `Physics:ClearMotorVelOverride()`, `locomotor:Stop()` (total dash window: `12` frames = `0.400 s` = `8.0 u` max unobstructed travel).
  - `29f` (`animover`): **Mandatory transition to `"taunt"`** (`taunt` anim, `31f = 1.033 s`, tags `{busy}`)! Total unobstructed leap+taunt lock = `60f = 2.000 s` unless interrupted!
- **Stunlock & SUPER-ARMOR traps (CRITICAL SIM-TO-REAL):**
  - On `attacked` (`SGspider.lua:36-39`), `spider_warrior` ignores flinch completely if it has state tag **`"attack"`**, **`"moving"`**, or **`"knockback"`** (unless `"caninterrupt"`). Thus **it has full super-armor while walking/running (`premoving`/`moving`) AND during both melee `attack` and leap `warrior_attack`!**
  - When vulnerable (standing in `"idle"`, `"taunt"`, `"sleep"`), `attacked` sends it to **`"hit"`** (`SGspider.lua:499-511`, `hit` anim `16f = 0.533 s`).
  - **TRAP #1 — `"hit"` has NO `"busy"` tag (`tags = nil`)!** Therefore, the warrior can immediately cancel `"hit"` into `locomote` or `doattack` on the next `ChaseAndAttack` tick (`<= 0.125 s`)!
  - **TRAP #2 — Hitting a warrior during post-leap `"taunt"` CANCELS `"taunt"`!** `"taunt"` has tags `{busy}` (NO `"attack"` or `"moving"`), so hitting the warrior during `"taunt"` pushes it into non-busy `"hit"`, breaking the remaining `31f` taunt freeze and letting it resume walking/chasing early (still constrained by its `4–6 s` attack cooldown, which makes the 6–8 hit punish window viable as observed in [COMBAT_TRIALS.md](COMBAT_TRIALS.md#L59-L66,L144-L150)).
  - **Live-observed tactic (`combat.lua:34, 743, 5086`, [COMBAT_TRIALS.md](COMBAT_TRIALS.md#L56-L66)):** Staying within `<= 3.0 u` elicits the shorter, stationary `25f` melee `atk` instead of the `19f` `20 u/s` leap, and stepping tangentially off the locked leap heading at `0f–18f` evades the committed `warrior_atk` vector.
- **Brain, aggro & sleep:**
  - `Retarget` every `2.0 s` within `SpringCombatMod(10.0)` (`13.3 u` Spring, `spider.lua:232-234, 799`).
  - `ShareTarget`: same `30 u` / `10` allies; `SummonFriends` within `12 u` of den.
  - `ShouldWake` (`spider.lua:259-264`): additionally wakes during daytime if a target enters `SpringCombatMod(6.0)` (`SPIDER_WARRIOR_WAKE_RADIUS`).
  - Pan Flute: eligible (`res 2`, instant `20 s` sleep).
- **Client-visible observables:** Same tags as `spider` PLUS **`"spider_warrior"`**. Anims include **`"warrior_atk"`** (29f) in addition to `ds_spider_basic.zip` set. Note: `"hit"` state clears `"busy"` on the client entity!

---

### 3.3 `tallbird`

**Citations:** `scripts/prefabs/tallbird.lua:1-257`, `scripts/prefabs/tallbirdnest.lua:51-75, 166`, `scripts/brains/tallbirdbrain.lua:1-90`, `scripts/stategraphs/SGtallbird.lua:1-278, 311-413`, `scripts/tuning.lua:1214-1220, 3230`, `anim/ds_tallbird_basic.zip`.

- **Core stats:** HP `800` (`400 * 2`), damage `50`, attack period `2.0 s`, attack range `3.0 u`, hit range `3.0 u` (`SetRange(3)`), hit arc `360°`, **walkspeed `7.0 u/s`** (walk-only: `CommonHandlers.OnLocomote(false, true)`, NO run state — outruns Wilson's `6.0 u/s`!), physics mass `10`, radius `0.5 u`.
- **Stategraph timings @ 30 Hz (`SGtallbird.lua`, `ds_tallbird_basic.zip`):**
  - `walk_start` / `walk` / `walk_stop`: `walk_pre` (`5f`), `walk_loop` (`24f`), `walk_pst` (`7f`), tags `{moving, canrotate}` (stop has `{canrotate}`).
  - `idle`: `idle` (`40f`), tags `{idle, canrotate}`.
  - **`taunt` (hostility warmup & periodic battlecry, `SGtallbird.lua:227-250`):**
    - Animation: `taunt` (`64f = 2.133 s`), **tags `{canrotate}` ONLY (NO `"idle"`, NO `"busy"`, NO `"moving"`)**.
    - Triggered by `Combat:BattleCry()` (`combat.lua:543-564`, `5–8 s` cooldown) when `ChaseAndAttack` first acquires a target AND again `5–8 s` later right after an attack resets `startruntime` (once `"busy"` clears at frame 14!).
    - `0f`: `Physics:Stop()`, faces combat target. `6f` & `30f`: ground-scratch sounds. `64f`: -> `idle`.
    - **SIM-TO-REAL TRAP #1:** Because `"taunt"` lacks `"idle"`, `CommonHandlers.OnLocomote` **cannot** interrupt `"taunt"` to walk—so if the player stays outside `3.5 u`, the bird stands stationary for the entire `2.133 s` warmup. **However**, because `"taunt"` lacks `"busy"`, **walking inside `3.5 u` while off cooldown lets `doattack` immediately cancel `"taunt"` into `"attack"`**, and hitting the bird cancels `"taunt"` into `"hit"`!
    - **Live-observed quirk ([COMBAT_TRIALS.md](COMBAT_TRIALS.md#L117-L124), `combat.lua:5862`):** Mid-fight ground-scratching (`taunt` re-triggered by `BattleCry` every 5–8 s) was misread by an early controller as a fresh opener; during recovery cycles it is still subject to the normal `2.0 s` attack cooldown.
  - **`attack` (`SGtallbird.lua:252-277`):**
    - Animations: `atk_pre` (`10f`) pushed with `atk` (`21f`) = **`31f` total (`1.033 s`)**, initial tags `{attack, busy}`.
    - `0f`: `Physics:Stop()`, `StartAttack()` (snaps facing, starts `2.0 s` cooldown).
    - `10f`: attack sound.
    - **`12f` (`0.400 s`)**: `combat:DoAttack()` (checks `dist <= 3.0 + 0.5 = 3.5 u` vs Wilson; matches `combat.lua:29` `strike = 0.4`).
    - **`14f` (`0.467 s`)**: **Removes `"attack"` AND `"busy"` state tags!**
      - **SIM-TO-REAL TRAP #2:** After frame 14, the state has **empty tags `{}`** (neither `"idle"` nor `"moving"` nor `"busy"`). Therefore: (a) `OnLocomote` **still cannot walk** until `animqueueover` at `31f` transitions to `"idle"` (giving Wilson a guaranteed stationary bird from `0f` to `31f` = `1.033 s`!), **BUT** (b) `OnAttacked` **CAN** interrupt the bird into `"hit"` (`16f`) from frame `14` onward! Hitting at frame `25` pushes `"idle"` back to `25 + 16 = 41f`, whereas hitting at frame `14` finishes `"hit"` at `30f`!
    - `31f` (`animqueueover`): -> `idle`.
  - **`hit` (`SGtallbird.lua:311-326`):**
    - Animation: `hit` (`16f = 0.533 s`), **tags `{hit}` ONLY (NO `"busy"`, NO `"idle"`)**. Calls `UpdateHitRecoveryDelay(inst)` (`0.75 s` melee cooldown via `CommonHandlers.OnAttacked()`).
    - Because `"hit"` lacks `"idle"`, the bird cannot walk during `hit`, **BUT** `doattack` (`SGtallbird.lua:14`) **immediately interrupts `"hit"` into `"attack"`** once the `2.0 s` cooldown expires! (Hence the opening-hit -> immediate-counter pattern noted in [COMBAT_TRIALS.md](COMBAT_TRIALS.md#L106-L109).)
  - `death`: `death` (`30f = 1.000 s`), tags `{busy}`.
  - `sleep` / `sleeping` / `wake`: `sleep_pre` (`48f`), `sleep_loop` (`2f`), `sleep_pst` (`46f`).
- **Brain, nest tether & aggro (`tallbird.lua:16-122`, `tallbirdbrain.lua:6-84`):**
  - `Retarget` every `3.0 s` (`tallbird.lua:213`), priority order:
    1. Any living `character`/`animal`/`monster` (non-`tallbird`) within **`SpringCombatMod(12.0)`** (`15.96 u` Spring) of its **home nest** (`TALLBIRD_DEFEND_DIST`).
    2. Any living `pig` (non-`werepig`) within `SpringCombatMod(8.0)` (`10.64 u` Spring) of self.
    3. Any living `character`/`monster` (non-`tallbird`) within **`SpringCombatMod(8.0)`** (`10.64 u` Spring) of self (`TALLBIRD_TARGET_DIST`).
  - **Nest defense approach (`tallbirdbrain.lua:70-72`):** When idle and a non-tallbird threat is within `6.0 u` of its nest, walks back to its nest (`DefendHomeAction`).
  - **Egg theft (`tallbirdnest.lua:51-60`):** Picking the nest sets `nest.thief = picker` and calls `SuggestTarget(picker)` on the owning tallbird.
  - **`KeepTarget` (`tallbird.lua:60-72`):** Drops target when bird's distance from home nest exceeds **`SpringCombatMod(32.0)`** (`42.56 u` Spring), OR **`SpringCombatMod(256.0)`** (`340.48 u` Spring) if target is `home.thief` and the nest egg is still missing. Homeless tallbirds never drop by distance.
  - **`ChaseAndAttack` timeout (`tallbirdbrain.lua:69`):** `SpringCombatMod(20.0)` (`20.0 s` / `26.6 s` Spring), reset on hit or miss.
  - **Attacker stickiness (`tallbird.lua:82-122`):** Does **NOT** share aggro (`No ShareTarget`). Keeps its current target if that target is the egg thief or attacked the bird within `TALLBIRD_ATTACK_AGGRO_TIMEOUT = 2.0 s`; otherwise switches to the new attacker.
- **Sleep & Pan Flute:** `sleeper` resistance `3` (Pan Flute `+10 > 3` -> instant `20 s` sleep; `testperiod = 6 ± 2 s`). Sleeps at night if no combat target; wakes on day or target/hit (since `CommonHandlers.OnAttacked()` blocks `"hit"` during `{busy, sleeping}`, hitting a sleeping tallbird wakes it via the **`46f` (`1.533 s`) `sleep_pst` wake animation**!).
- **Client-visible observables:** Tags: `tallbird`, `animal`, `largecreature`, `sleeper` (**NO `"hostile"` or `"monster"` tag!**) + active `SGTagsToEntTags` (`attack` & `busy` drop at frame 14 of attack!). Anims: `atk_pre` (10f), `atk` (21f), `taunt` (64f), `hit` (16f), `death` (30f), `walk_pre`/`walk_loop`/`walk_pst`, `idle`, `sleep_pre`/`sleep_loop`/`sleep_pst`.

---

### 3.4 `beefalo`

**Citations:** `scripts/prefabs/beefalo.lua:246-373, 597-604, 898-921, 1075-1246`, `scripts/prefabs/beefaloherd.lua:28-139`, `scripts/brains/beefalobrain.lua:16-66, 197-258`, `scripts/stategraphs/SGBeefalo.lua:25-193, 560-658, 886-1019`, `scripts/tuning.lua:875-903, 947-948`, `anim/beefalo_basic.zip`, `anim/beefalo_actions.zip`.

- **Core stats (feral / default):** HP `1000` (`500 * 2`), passive regen `6.944 HP` every `10 s` (`1000 / (480 * 3) * 10`, `0.694 HP/s`), damage `34` (domesticated tendencies: Rider `25`, Ornery `50`, Pudgy `20`), **attack period `4.0 s`** (Combat default), **attack range `3.0 u` / hit range `3.0 u`** (Combat default), hit arc `360°`, **walkspeed `1.0 u/s`, runspeed `7.0 u/s`** (Rider `8.0`, Ornery `7.0`, Pudgy `6.5` — feral beefalo outruns Wilson's `6.0 u/s`!), physics mass `100`, radius `0.5 u`.
- **Stategraph timings @ 30 Hz (`SGBeefalo.lua`, `beefalo_basic.zip`, `beefalo_actions.zip`):**
  - `run_start` / `run` / `run_stop`: `run_pre` (`3f`), `run_loop` (`12f`), `run_pst` (`21f`, `SGBeefalo.lua:926-933`; `run_stop` carries tag `{idle}` and uses `run_pst` while targeting or `run2_pst` otherwise, whereas `run_start`/`run` have `{moving, running, canrotate}` and call `RunForward()` at `7.0 u/s`).
  - `walk_start` / `walk` / `walk_stop`: `walk_pre` (`12f` or `7f` depending on facing!), `walk_loop` (`56f`), `walk_pst` (`9f`).
  - `idle`: `idle_loop` (`72f`), tags `{idle, canrotate}`.
  - **`attack` (`SGBeefalo.lua:604-626`):**
    - Animations: `atk_pre` (`5f`) pushed with `atk` (`21f`) = **`26f` total (`0.867 s`)**, tags `{attack, busy}`.
    - `0f`: `StartAttack()` (snaps facing, starts `4.0 s` cooldown), `StopMoving()`.
    - **`15f` (`0.500 s`)**: `combat:DoAttack(target)` (checks `dist <= 3.0 + 0.5 = 3.5 u` vs Wilson; matches `combat.lua:31` `strike = 0.5`).
    - `26f` (`animqueueover`): -> `idle`. (Unlike tallbird, `"attack"` and `"busy"` stay active through all 26 frames!)
  - **`hit` (`SGBeefalo.lua:1000`, `commonstates.lua:457-485`):**
    - Animation: `hit` (`15f = 0.500 s`), **tags `{}` (empty! NO `"busy"`, NO `"idle"`, NO `"hit"`)**. Stops moving, calls `UpdateHitRecoveryDelay`.
    - **SIM-TO-REAL MECHANIC:** `SGBeefalo.lua:55-66` checks `not (sg:HasAnyStateTag("attack", "electrocute") or HitRecoveryDelay(inst, nil, math.huge))`. For **melee** attacks, `max_hitreacts = math.huge` disables the hit-recovery cooldown completely! So:
      1. During `"attack"` (frames `0–25`), beefalo has **100% super-armor** against melee flinch.
      2. During its `4.0 s` cooldown (frames `26–120`), **every melee hit resets it into `"hit"` (`15f = 0.500 s`)**, stopping its movement (`OnLocomote` cannot fire because `"hit"` lacks `"idle"` and `"moving"`).
      3. As soon as `4.0 s` (`120f`) elapses since `StartAttack`, `Combat:CanAttack` is true (because `"hit"` lacks `"busy"`!) and `doattack` (`SGBeefalo.lua:45-49`) **immediately interrupts `"hit"` into `"attack"`**! This is why Wilson safely lands `5–6` axe hits per `4.0 s` window ([COMBAT_TRIALS.md](COMBAT_TRIALS.md#L140-L157), `combat.lua:31`).
      4. For **ranged/projectile** attacks, `DEFAULT_PROJECTILE_MAX_HITREACTS_MULTIPLIER = 0` overrides `math.huge`, applying the `1.5 s` projectile hit-recovery cooldown.
  - `death`: `death` (`34f = 1.133 s`), tags `{busy, nointerrupt}`, erodes after `2 s`.
  - `sleep` / `sleeping` / `wake` (`AddSleepExStates`): `sleep_pre` (`34f`, `{busy, sleeping, nowake}`), `sleep_loop` (`72f`), `sleep_pst` (`33f`, `{busy, waking, nosleep}`).
  - Mating idle anims: `matingcall` (`mating_taunt1`, `53f`), `tailswish` (`mating_taunt2`, `71f`), `bellow` (`51f`).
- **Herd social aggro, chase drop & mating rules (`beefalo.lua:292-372`, `beefaloherd.lua:109-126`, `beefalobrain.lua:23, 205`):**
  - **Normal aggro:** Passive unless attacked (or in mating mood).
  - **`OnAttacked` -> `ShareTarget` (`beefalo.lua:343-368`):** Sets target to attacker and calls **`ShareTarget(attacker, 30, CanShareTarget, 5)`** — alerts up to **5** living non-player `"beefalo"` within **`30.0 u`** (**`39.9 u` in Spring** due to `SpringCombatMod(30)` inside `Combat:ShareTarget`!). Crucially, **only `OnAttacked` calls `ShareTarget`**; a beefalo attacking or missing Wilson does **NOT** share aggro!
  - **Exact chase timer (`beefalobrain.lua:23, 205`):** `ChaseAndAttack(inst, 6)` -> **`MAX_CHASE_TIME = 6.0 s`** (**NOT** wrapped in `SpringCombatMod`!). Reset to `0` on **both** `onattackother` and `onmissother` (`chaseandattack.lua:17-18, 30-34`). No `give_up_dist` argument is passed to `ChaseAndAttack`.
  - **Herd-split mechanism (live-verified in [COMBAT_TRIALS.md](COMBAT_TRIALS.md#L81-L102,L136-L143), `combat.lua:929-1155`):** When 2+ beefalo pursue Wilson, he runs away without hitting either until one beefalo lags behind and times out its `6.0 s` chase timer (`replica.combat:GetTarget()` becomes `nil`). Wilson then turns back to bait a missed swing from the remaining pursuer (renewing *only* its `6.0 s` timer without triggering `ShareTarget`) until the two beefalo are separated by `> 30.0 u` (`> 39.9 u` in Spring), at which point Wilson can strike and kill the isolated beefalo without re-aggroing the herdmate.
  - **Mating season / heat (`beefaloherd.lua:120-125`, `beefalo.lua:292-335`):** Occurs for `3` days every `20` days and throughout all of Spring. While in mood:
    - Gains tag **`"scarytoprey"`** (client-visible indicator of heat alongside red butt build override!).
    - `Retarget` every `1.0 s` (`beefalo.lua:1159`): attacks any non-`beefalo`, non-`wall` target within **`5.0 u`** (`TUNING.BEEFALO_TARGET_DIST`, not Spring-scaled; ignores players mounted on a beefalo).
    - `KeepTarget` (`beefalo.lua:332-335`): while in mood, drops target if beefalo moves `> 30.0 u` (`BEEFALO_CHASE_DIST`) from its `beefaloherd` center! Outside mating mood, `KeepTarget` always returns `true` (so only the `6.0 s` chase timer drops pursuit).
- **Sleep & Pan Flute:** `sleeper` resistance `3` (Pan Flute `+10 > 3` -> instant `20 s` sleep via `AddSleepExStates`). Naturally sleeps at night when not ridden/hitched and no target. Because `SGBeefalo.lua:55-66` does NOT check `"busy"`, hitting a sleeping beefalo interrupts sleep directly into `"hit"` (`15f`) AND calls `WakeUp()`.
- **Client-visible observables:** Tags: `beefalo`, `animal`, `largecreature`, `herdmember`, `bearded`, `trader`, `saddleable`, `domesticatable`, `saltlicker`, `sleeper`, plus `scarytoprey` (only while in mating mood) and `SGTagsToEntTags`. Anims: `atk_pre` (5f), `atk` (21f), `hit` (15f), `death` (34f), `run_pre`/`run_loop`/`run_pst`, `walk_pre`/`walk_loop`/`walk_pst`, `idle_loop`, `sleep_pre`/`sleep_loop`/`sleep_pst`.

---

### 3.5 `pigman` — Werepig (`werepig`) & Hallowed Nights Frankenswine (`frankenpig`)

Both forms are runtime mutations of the `pigman` prefab (`scripts/prefabs/pigman.lua`), sharing mass `50`, physics radius `0.5 u`, and **`SetHitArc(180)`** (`pigman.lua:757, 839` — front `±90°` cone only!). However, they use **completely different brains, stategraphs, speeds, ranges, attack frame timings, and sleep immunities**.

#### 3.5.1 Normal Werepig (`pigman` with `"werepig"` tag)

**Citations:** `scripts/prefabs/pigman.lua:44-45, 136-148, 174-232, 496-588, 748-915`, `scripts/components/werebeast.lua:1-150`, `scripts/brains/werepigbrain.lua:1-59`, `scripts/stategraphs/SGwerepig.lua:1-394`, `scripts/stategraphs/SGpig.lua:214-247`, `scripts/tuning.lua:442-443, 466-468, 479-480`, `anim/werepig_basic.zip`, `anim/werepig_actions.zip`, `anim/ds_pig_actions.zip`.

- **Core stats:** HP `525` (`350 * 1.5`), damage `40`, attack period `2.0 s`, attack range `3.0 u`, hit range `3.0 u` (default), **hit arc `180°`**, walkspeed `3.0 u/s`, runspeed `7.0 u/s`, mass `50`, radius `0.5 u`. Sanity aura: `-TUNING.SANITYAURA_LARGE`.
- **Transformation rules (`werebeast.lua:1-149`, `pigman.lua:136-148, 852-854`):**
  - Triggers on eating `4` negative-health foods (e.g., 4 monster meat, `triggerlimit = 4`) or during Full Moon (with `0–3 s` staggered delay).
  - Duration: `4 * SEG_TIME = 120 s` (`werebeast.lua:61`) or until end of full moon.
  - `transformWere` (`SGwerepig.lua:94-124`): plays `transform_pig_were` (`116f = 3.867 s`), tags `{transform, busy}`, **HOWEVER has a local `attacked` handler that interrupts straight into `"hit"` (`14f`)** (canceling the remaining transformation and skipping the post-transform `"howl"`!). On normal `animover` (116f), wakes up and chains into `"howl"` (`82f = 2.733 s`, tags `{busy}`).
  - Revert (`transformNormal`, `SGpig.lua:214-247`): plays `transform_were_pig` (`45f = 1.500 s`, `{transform, busy, sleeping, noelectrocute, noknockback}`), then forces `GoToSleep(15 + rand(0, 4))` (`15–19 s`).
- **Stategraph timings @ 30 Hz (`SGwerepig.lua`, `werepig_*.zip`, `ds_pig_actions.zip`):**
  - `run_start` / `run` / `run_stop`: `were_run_pre` (`6f`), `were_run_loop` (`16f`), `were_run_pst` (`7f`).
  - `walk_start` / `walk` / `walk_stop`: `were_walk_pre` (`6f`), `were_walk_loop` (`20f`), `were_walk_pst` (`6f`).
  - **`attack` (Forward-Lunging Swipe, `SGwerepig.lua:143-214`):**
    - Animations: `were_atk_pre` (`15f`) + `were_atk` (`7f`) + `were_atk_pst` (`10f`) = **`32f` total (`1.067 s`)**, tags `{attack, busy, jumping}`.
    - `0f`: stops locomotor, calls `StartAttack()` (snaps facing, starts `2.0 s` cooldown). Computes `speedmult = 1.0` against any moving target (entity with `locomotor`), or `clamp(distsq, 0, 1.883) / 1.883` against stationary structures. Sets forward velocity override **`3.0 u/s`** (`SetMotorVelOverride(3 * speedmult, 0, 0)`).
    - `15f`: bursts forward velocity to **`8.0 u/s`**.
    - **`16f` (`0.533 s`)**: `combat:DoAttack()` — checks `dist <= 3.0 + 0.5 = 3.5 u` AND **`180°` front cone** from the werepig's lunged position (`15*(3/30) + 1*(8/30) = 1.767 u` forward of frame-0 position!).
    - `17f–20f`: velocity decays `4.0` -> `2.0` -> `1.0` -> `0.5 u/s`.
    - `21f`: `ClearMotorVelOverride()`, `Physics:Stop()`, removes `"jumping"` tag. Total lunge displacement (f0–21): **`2.283 u`**.
    - `26f` (`15 + 7 + 4`, `0.867 s`): if `HasTarget()` or `70%` chance, adds **`"caninterrupt"`** (now vulnerable to `"hit"` flinch).
    - `32f` (`animqueueover`): transitions to `"idle"` if `"caninterrupt"` was added, else **`"howl"`** (`82f = 2.733 s`, `{busy}`).
  - **`howl` (`SGwerepig.lua:65-92`):** `howl` (`82f = 2.733 s`), tags `{busy}` (super-armor, immovable). Triggered on `giveuptarget`, `30%` chance on `newcombattarget`, after `transformWere`, or `30%`/no-target after `eat`.
  - **`eat` (`SGwerepig.lua:330-352`):** `eat` (`47f = 1.567 s`), tags `{busy}`, performs eat at `20f` -> `howl` if no target or `30%` else `idle`.
  - **`hit` (`SGwerepig.lua:354-371`):** `hit` (`14f = 0.467 s`), **tags `{busy}` (NO `"hit"` tag!)**, calls `UpdateHitRecoveryDelay`. Handler: `CommonHandlers.OnAttacked(nil, 2)` (`PIG_MAX_STUN_LOCKS = 2`, `0.75 s` delay). **Because `"hit"` lacks the `"hit"` tag, `doattack` cannot cancel `"hit"` early.**
  - `death`: `death` (`31f = 1.033 s`), `{busy}`.
  - `sleep` / `sleeping` / `wake`: `sleep_pre` (`20f`), `sleep_loop` (`61f`), `sleep_pst` (`32f`).
- **Brain & aggro (`werepigbrain.lua:1-59`, `pigman.lua:194-232, 496-516`):**
  - **Food distraction (`SafeToEat`, `werepigbrain.lua:24-30, 44-46`):** Prioritizes eating ground food within `10 u` ABOVE `ChaseAndAttack` whenever the combat target is NOT actively targeting the werepig back with `defaultdamage > 0`! (Note: players have `combat.target == nil` unless mid-swing/server-targeted, or if the player is merely kiting without targeting the werepig, dropped berries/veggies/meat within 10 u distract the werepig into `eat`!)
  - `Retarget` every `3.0 s` (`pigman.lua:498-510, 580`): any `_combat` entity (excluding `werepig`, `alwaysblock`, `wereplayer`, `franken`, transforming) within `SpringCombatMod(16.0)` (`21.28 u` Spring).
  - `KeepTarget`: retains target unless dead/untargetable/werepig/transforming; `ChaseAndAttack(SpringCombatMod(10), SpringCombatMod(30))` (`10 s` / `30 u` normal; `13.3 s` / `39.9 u` Spring).
  - `ShareTarget`: **`30 u` (`39.9 u` Spring), max `5` other `"werepig"` allies**, triggered on **BOTH `attacked` AND `newcombattarget`** (`pigman.lua:211-212, 222-228`)!
- **Sleep & Pan Flute:** `sleeper` resistance `3` (Pan Flute `+10 > 3` -> instant **`20 s` sleep**). `WerepigSleepTest` always returns `false` (never sleeps naturally); `WerepigWakeTest` always returns `true` (wakes immediately on the first wake test at `t = 20 s` after Pan Flute!). Hitting a sleeping werepig wakes it into `sleep_pst` (`32f = 1.067 s`) because `CommonHandlers.OnAttacked` respects `"busy"`.
- **Client-visible observables:** Tags: `character`, `pig`, `werepig`, `hostile`, `scarytoprey`, `canwearhat`, `sleeper` + `SGTagsToEntTags`. Anims: `were_atk_pre`, `were_atk`, `were_atk_pst`, `howl`, `transform_pig_were`, `were_run_pre`/`were_run_loop`/`were_run_pst`, `were_idle_loop`, `hit`, `eat`, `death`.

#### 3.5.2 Hallowed Nights Frankenswine (`pigman` with `inst.franken = true`)

**Citations:** `scripts/prefabs/pigman.lua:207-208, 312-322, 590-688, 916-921`, `scripts/brains/frankenpigbrain.lua:1-65`, `scripts/stategraphs/SGpig.lua:24-59, 323-346, 402-611`, `scripts/tuning.lua:9847-9855`, `anim/ds_pig_halloween.zip`, `anim/werepig_actions.zip`, `anim/werepig_basic.zip`, `anim/ds_pig_actions.zip`, [combat.lua](../mod/scripts/dst_mcp/combat.lua#L38,L89-L93,L145,L606-L645,L5057-L5082), [server-operations.mjs](../scripts/server-operations.mjs#L369-L396).

- **Core stats:** HP `600` (`HN_MONSTER_HEALTH`) with **passive regen `12.5 HP` every `5 s` (`2.5 HP/s`)**, damage `40`, attack period `2.0 s`, **attack range `2.5 u` / hit range `3.0 u`** (`SetRange(2.5, 3)` — shorter trigger than werepig!), **hit arc `180°`** (inherited from `pigman.lua:839`), **walkspeed `0.8 u/s`, max runspeed `9.0 u/s`**, mass `50`, radius `0.5 u`. Sanity aura: `-TUNING.SANITYAURA_LARGE`. Uses **`SGpig`** (NOT `SGwerepig`) and removes `werebeast` component!
- **Unique walk-then-accelerate locomotion (`frankenpigbrain.lua:39-51`, `SGpig.lua:402-536`):**
  - When aggroed and not already running, `frankenpigbrain` first chases with **`walk = true`** (`hn_walk_start` `7f` -> `hn_walk` `56f` @ `0.8 u/s`) for **`3.0 s`** (`hn_walk_t0 + 3 >= now`).
  - After `3.0 s` walking (or while already running) **and `not combat:InCooldown()`**, it switches to **`hn_run_start`** (`halloween_run_pre`, `14f = 0.467 s`), which resets `runspeed = 0.8` and at `11f` sets `runspeed = 2.85 u/s`.
  - Each `hn_run` loop (`were_run_loop`, `16f = 0.533 s`) halves the gap to `9.0 u/s`: `runspeed = (runspeed + 9.0) * 0.5` -> Loop 1: **`5.925 u/s`**, Loop 2: **`7.4625 u/s`**, Loop 3: **`8.231 u/s`**, asymptotically approaching `9.0 u/s`!
- **`hn_attack` — 4-Frame-Skipped Lunging Swipe (`SGpig.lua:538-611`):**
  - Animations: `were_atk_pre` **starting at `SetFrame(4)` (`11f` remaining, NOT `15f`!)** + `were_atk` (`7f`) + **`halloween_atk_pst`** (`10f`) = **`28f` total (`0.933 s`)**, tags `{attack, busy, jumping}`.
  - `0f`: stops locomotor, calls `StartAttack()` (locks facing, starts `2.0 s` cooldown), sets forward velocity override **`3.0 u/s`**.
  - `11f` (`15 - 4`): bursts forward velocity to **`8.0 u/s`**.
  - **`12f` (`16 - 4`, `0.400 s`)**: `combat:DoAttack()` — checks `dist <= 3.0 + 0.5 = 3.5 u` AND **`180°` front cone** after **`1.367 u`** of forward lunge! (Exact match with `combat.lua:38` `strike = 12/30` and `combat.lua:5080-5082`!)
  - `13f–16f`: decels `4.0` -> `2.0` -> `1.0` -> `0.5 u/s`.
  - `17f` (`21 - 4`): clears override, stops physics, removes `"jumping"`. Total forward lunge displacement: **`1.883 u`**.
  - `22f` (`15 - 4 + 7 + 4`, `0.733 s`): unconditionally adds **`"caninterrupt"`**.
  - `28f` (`animqueueover`): -> `"idle"` (**never howls**).
  - **Live-observed shoulder-circle kite ([combat.lua](../mod/scripts/dst_mcp/combat.lua#L606-L645)):** Because frankenpig lunges `1.367 u` forward during `0f–12f` with a locked `180°` front cone, standing stationary at ~2.3 u or reversing across its front causes hits; circling continuously past the same shoulder behind its locked heading cleanly clears the `180°` front cone and opens a `2`-hit punish window.
- **Hit stunlock (`SGpig.lua:24, 323-346`):** Identical to werepig (`CommonHandlers.OnAttacked(nil, 2)`, `hit` `14f` `{busy}` no `"hit"` tag, super-armor during `hn_attack` frames `0–21`).
- **Brain, aggro & sleep (`pigman.lua:207-208, 592-599, 643-657`, `frankenpigbrain.lua:6-7, 39-55`):**
  - `Retarget` every `3.0 s`: nearest living player within **`8.0 u`** (`HN_MONSTER_TARGET_DISTSQ = 64`, not Spring-scaled).
  - `KeepTarget`: `CanTarget(target)`; `ChaseAndAttack(30, 30)` (`30 s` / `30 u`, not Spring-scaled).
  - **NO social aggro sharing:** `ShareTarget` is commented out for `inst.franken` (`pigman.lua:207-208`).
  - **NO food distraction**, returns home to its `pighouse` during day when no target.
  - **PAN FLUTE IMMUNE:** Calls `inst.components.sleeper:SetResistance(math.huge)` (`pigman.lua:643`)! Even though the `"sleeper"` tag is still present on the entity, `10 > math.huge` is always `false`, so Pan Flute has **zero effect**.
- **Client-visible observables:** Prefab name is still **`"pigman"`** (with `SetPrefabNameOverride("franken_pig")`), distinguished on the client by **`mob.prefab == "pigman" and mob:HasTag("monster")`** (`combat.lua:145`; tags: `character`, `pig`, `monster`, `hostile`, `scarytoprey`, `canwearhat`, `sleeper`, **NO `"werepig"` tag**). Anims: `were_atk_pre` (starts at frame 4!), `were_atk`, `halloween_atk_pst`, `halloween_idle_loop`, `halloween_walk_pre`/`halloween_walk_loop`/`halloween_walk_pst`, `halloween_run_pre`, `were_run_loop`, `hit`, `death`.

---

### 3.6 `hound`, `firehound`, `icehound`

**Citations:** `scripts/prefabs/hound.lua:144-261, 460-715, 838-861`, `scripts/brains/houndbrain.lua:16-40, 126-147, 196-253`, `scripts/stategraphs/SGhound.lua:21-66, 200-252, 571-739, 1039-1078`, `scripts/components/hounded.lua:19-130, 395-465`, `scripts/standardcomponents.lua:190-245`, `scripts/components/propagator.lua:174-237`, `scripts/tuning.lua:1490-1523`, `anim/hound_basic.zip`.

- **Core stats:**
  - `hound`: HP `150`, damage `20`, attack period `2.0 s`, attack/hit range `3.0 / 3.0 u` (default), hit arc `360°`, runspeed `10.0 u/s` (amphibious swim `3.5 u/s`; run-only SG: `CommonHandlers.OnLocomote(true, false)`), mass `10`, radius `0.5 u`.
  - `firehound`: HP `100`, damage `30`, attack period `2.0 s`, runspeed `10.0 u/s`, **fire-immune** (no `burnable` component), freeze resistance `4`.
  - `icehound`: HP `100`, damage `30`, attack period `2.0 s`, runspeed `10.0 u/s`, **freeze-immune** (no `freezable` component while alive), burnable (medium).
- **Stategraph timings @ 30 Hz (`SGhound.lua`, `hound_basic.zip`):**
  - `run_start` / `run` / `run_stop`: `run_pre` (`3f`), `run_loop` (`8f`), `run_pst` (`8f`).
  - `idle`: `idle` (`10f`), tags `{idle, canrotate}`.
  - **`attack` (`SGhound.lua:221-251`):**
    - Animations: `atk_pre` (`14f`) pushed with `atk` (`9f`) = **`23f` total (`0.767 s`)**, tags `{attack, busy}`.
    - `0f`: `Physics:Stop()`, `StartAttack()` (snaps facing, starts `2.0 s` cooldown).
    - `14f`: attack sound.
    - **`16f` (`0.533 s`)**: `combat:DoAttack(target)` (checks `dist <= 3.0 + 0.5 = 3.5 u` vs Wilson).
    - **`23f` (`animqueueover`) — Stochastic Bark Split:**
      - **`1/3` chance (`< 0.333`):** **Drops target (`SetTarget(nil)`)** and transitions to **`"taunt"`**!
      - **`2/3` chance:** Transitions to `"idle"` with `atk_pst` (`4f = 0.133 s`) as lead-in animation (because `"idle"` tags are already active, `OnLocomote` can immediately cancel `atk_pst` into `run_start` on frame 23!).
  - **`taunt` (Barking, `SGhound.lua:603-634`):**
    - Animation: `taunt` (`39f = 1.300 s`), tags `{busy}`, `Physics:Stop()`. Barks at `13f` and `24f`.
    - On `animover` (`39f`): **`1/3` chance (`< 0.333`) to chain into another `39f` `"taunt"`** (unbounded geometric loop for wild hounds!), else -> `"idle"`.
    - **SIM-TO-REAL OPPORTUNITY:** Because `attacked` ignores `"busy"` (only checking `"attack"`, `"electrocute"`, `"knockback"`), hitting a barking hound cancels `"taunt"` into `"hit"` (`13f`) AND immediately re-aggros it via `OnAttacked`! Leaving it unhit during `"taunt"` gives `1.300+ s` of dropped aggro and stationary separation.
  - **`hit` (`SGhound.lua:571-584`):**
    - Animation: `hit` (`13f = 0.433 s`), tags **`{busy, hit}`**.
    - **`SGhound.lua:23-32`:** **NO `HitRecoveryDelay`!** Super-armor during **`"attack"`** (and `electrocute`/`knockback`), but outside `"attack"` **every hit flinches the hound into `"hit"`**!
    - **TRAP:** Because `"hit"` carries tag `"hit"`, **`doattack` (`SGhound.lua:41-47`) CAN immediately cancel `"hit"` into `"attack"` once its `2.0 s` cooldown expires!** (Hounds cannot be permanently stunlocked past `2.0 s`.)
  - `death`: `death` (`25f = 0.833 s`), tags `{busy}`.
  - `sleep` / `sleeping` / `wake`: `sleep_pre` (`17f`), `sleep_loop` (`47f`), `sleep_pst` (`27f`).
- **Elemental death hazards (CRITICAL FOR RL SIMULATOR):**
  - **`firehound` (`DoFireExplosion`, `hound.lua:634-645, 838-861`, `standardcomponents.lua:190-245`, `propagator.lua:174-237`):**
    - Immediately on `"death"`, flings **`3` `houndfire` entities** (`lootdropper:SpawnLootPrefab("houndfire")`) at its death location.
    - Each `houndfire` burns for **`6 + rand(0, 6)` s (`6–12 s`)** with `MakeLargePropagator`:
      - **`damagerange = 3.0 u`** (`3.0 * SPRING_FIRE_RANGE_MOD` in Spring), dealing **`heatoutput = 6.0–9.5 DPS` fire damage per fire** to any entity with `propagator` + `health` inside `3.0 u` (all 3 fires overlapping deal `18–28.5 DPS`, capped at `MAX_FIRE_DAMAGE_PER_SECOND = 120`!).
      - **`propagaterange = 6.0–8.0 u`**: spreads heat (`6–9.5 heat/s` scaled by `max(0.1, 1 - dsq/prop_range^2)`) to nearby burnables/loot/structures (`monstermeat` cooked/ash, nearby grass/forest ignited!).
  - **`icehound` (`DoIceExplosion`, `hound.lua:671-691`):**
    - Immediately on `"death"`, scans all entities with `"freezable"` tag within **`4.0 u`** radius and applies **`+2` coldness** (`AddColdness(2)`).
    - Wilson's freeze resistance is **`4`** (`player_common.lua:2714`, wears off over `3.0 s`). One icehound death chills Wilson (`2/4`, no freeze if clean); **killing 2 icehounds within `4.0 u` inside ~3 s adds `4` coldness -> FREEZES Wilson solid**, leaving him helpless against remaining pack hounds!
- **Brain, pack aggro & wave behavior (`hound.lua:174-260`, `houndbrain.lua:196-250`, `hounded.lua:19-130, 395-465`):**
  - `Retarget` every `3.0 s`: `20.0 u` (`HOUND_TARGET_DIST`, not Spring-scaled) for wild/wave hounds; `10.0 u` for followers/pet hounds; excludes `wall`, `houndmound`, `hound`, `houndfriend`.
  - `KeepTarget`: wild/wave hounds keep any valid target indefinitely; `ChaseAndAttack`: **`100 s`** (no distance limit) for homeless/wave hounds (`houndbrain.lua:232`), **`10 s` / `20 u`** for mound hounds (`houndbrain.lua:231`, plus `Leash` `40–50 u` to mound).
  - **Pack `ShareTarget` (`hound.lua:243-260`):** Calls `ShareTarget(target, 30, hound/houndfriend, 5)` (`39.9 u` Spring, max 5 allies) on **BOTH `attacked` AND `onattackother`**.
  - **Carcass/food distraction (`houndbrain.lua:206-227, 236-237`):** Non-mutated hounds switch to chomping a `"creaturecorpse"` within `30 u` if not targeting anyone OR not attacked in the last `10.0 s` (`HOUND_FIND_CARCASS_DELAY`), and eat ground meat within `30 u` when idle (no target).
  - **Wave composition (`hounded.lua`):** Spawns `30 u` from player (`SPAWN_DIST = 30`) and immediately calls `SuggestTarget(player)`. Escalation by player age: Intro (`<8d`, `1` hound, `120 s` warn), Light (`<25d`, `3–4`, `60 s`), Med (`<50d`, `4–6`, `45 s`), Heavy (`5–7`, `30 s`), Crazy (`7–10`, `30 s`). Elemental chance (`HOUND_SPECIAL_CHANCE`): `0%` (d0–14), `10%` (d15–29), `20%` (d30–49), `33.3%` (d50–74), `50%` (d75+), **`1.5x` in Summer**. Spawns `firehound` in Summer/Autumn, `icehound` in Winter/Spring.
- **Sleep & Pan Flute:** `sleeper` resistance `3` (Pan Flute `+10 > 3` -> instant `20 s` sleep). Wild/wave hounds never sleep naturally (`ShouldSleep` requires `"pet_hound"`). Because `SGhound` `attacked` does NOT check `"busy"`, hitting a sleeping hound interrupts sleep directly into `"hit"` (`13f`) and wakes it!
- **Client-visible observables:** Tags: `scarytoprey`, `scarytooceanprey`, `monster`, `hostile`, `hound`, `canbestartled`, `sleeper` + `SGTagsToEntTags`. Prefab string distinguishes `hound` / `firehound` / `icehound`. Anims: `atk_pre` (14f), `atk` (9f), `atk_pst` (4f), `taunt` (39f), `hit` (13f), `death` (25f), `run_pre`/`run_loop`/`run_pst`, `idle`, `sleep_*`.

---

### 3.7 Minor En-Route Surface Mobs

#### 3.7.1 `bee` & `killerbee`

**Citations:** `scripts/prefabs/bee.lua:1-320`, `scripts/prefabs/beehive.lua:88-111`, `scripts/prefabs/wasphive.lua:33-54, 127-164`, `scripts/brains/beecommon.lua:1-64`, `scripts/brains/beebrain.lua:1-91`, `scripts/brains/killerbeebrain.lua:1-44`, `scripts/stategraphs/SGbee.lua:1-380`, `scripts/tuning.lua:1103-1108, 1148-1160`, `anim/bee.zip`.

- **Core stats (both `bee` and `killerbee`):** HP `100`, damage `10` (`+10` bonus vs `"allergictobees"`), attack period `2.0 s`, **attack range `0.6 u` / hit range `0.6 u`** (`1.1 u` effective vs Wilson's `0.5 u` radius!), hit arc `360°`, flying speed **`4.0 u/s`** (`locomotor` default `walkspeed = 4.0`; `SGbee` only calls `WalkForward()`, `EnableGroundSpeedMultiplier(false)`, `SetTriggersCreep(false)`), flying character physics mass `1`, radius `0.5 u`. Sets `PLAYERSTUNLOCK.RARELY` (`constants.lua:2447`).
- **Stategraph timings @ 30 Hz (`SGbee.lua`, `bee.zip`):**
  - `premoving` / `moving`: `walk_pre` (`6f`), `walk_loop` (`30f`), tags `{moving, canrotate}`.
  - `attack`: `atk` (`27f = 0.900 s`), **tags `{attack}` ONLY (NO `"busy"`)**. `0f`: `Physics:Stop()`, `StartAttack()`. `10f`: attack sound. **`15f` (`0.500 s`)**: `combat:DoAttack()` (matches `combat.lua:16` `strike = 15/30`). `27f`: -> `idle`.
  - `hit`: `hit` (`24f = 0.800 s`), tags `{busy}`, `Physics:Stop()` -> `idle`.
  - **100% STUNLOCKABLE (`SGbee.lua:13-21`):** `attacked` ignores `"attack"` and `"busy"` (only checking `electrocute`/`knockback`) and has **NO `HitRecoveryDelay`**! Every melee hit interrupts `"attack"` (or `"hit"` or `"sleep"`) into the `24f` (`0.800 s`) `"hit"` lock, and `doattack` checks `not busy` so the bee cannot cancel `"hit"`.
  - `death`: `death` (`26f = 0.867 s`), lands at `12f`.
  - `sleep` / `sleeping` / `wake` (`AddSleepExStates`): `sleep_pre` (`34f`, lands `10f`), `sleep_loop` (`54f`), `sleep_pst` (`37f`, raises `20f`, removes `busy` at `24f`).
- **Kiting/retreat brain, Spring & Hive aggro:**
  - **Cooldown kite (`beebrain.lua:63-66`, `killerbeebrain.lua:29-32`):** Both species chase/attack ONLY when `not InCooldown()`; **while on their `2.0 s` cooldown, they actively `RunAway` from their target!**
    - `bee`: `ChaseAndAttack(SpringMod(8), SpringMod(15))`; during cooldown `RunAway` (`6.0 u` start, `10.0 u` stop).
    - `killerbee`: `ChaseAndAttack(SpringMod(10), SpringMod(25))`; during cooldown `RunAway` (`3.0 u` start, `6.0 u` stop).
  - **`bee` Spring aggro (`bee.lua:126-137, 251-278`):** Passive in Autumn/Winter/Summer. In **Spring**, switches build to `bee_angry_build` and `SpringBeeRetarget` (every `2.0 s`) aggros any non-`insect`/non-`plantkin` `character`/`animal`/`monster` within **`4.0 u`** (not Spring-scaled).
  - **`killerbee` aggro (`bee.lua:115-124, 307`):** Always aggressive; `KillerRetarget` (every `2.0 s`) within `SpringCombatMod(8.0)` (`10.64 u` Spring).
  - **Hive defense & swarm share (`beecommon.lua:12-34`, `beehive.lua:88-97`, `wasphive.lua:33-54, 155-158`):**
    - Attacking or bug-netting any bee releases **all** bees inside its home hive as **`killerbee`** targeting the attacker, AND calls `ShareTarget(attacker, 30, same-hive/homeless bee, 10 - children_released)` (`39.9 u` Spring).
    - `beehive` (`5` bees; `7` in Spring) releases all children as `killerbee` when hit.
    - `wasphive` (`5` wasps + up to `8` emergency wasps) triggers `playerprox` at **`10.0 u`** (reset `13.0 u`) and releases all `killerbee`s targeting the passing player! (Live passage note in `combat.lua:275, 309`: Wilson can outrun `4.0 u/s` killerbees at `6.0 u/s` during travel.)
- **Sleep & Pan Flute:** `sleeper` default resistance `1` (Pan Flute `+10 > 1` -> instant `20 s` sleep; wakes/flinches directly into `hit` `24f` if struck).
- **Client-visible observables:** Shared tags: `bee`, `insect`, `smallcreature`, `flying`, `sleeper` + `SGTagsToEntTags`. Worker adds `worker`, `pollinator` (NO `hostile` tag, even in Spring!). Killerbee adds `killer`, `scarytoprey` (also NO `hostile` tag!). Anims: `atk` (27f), `hit` (24f), `death` (26f), `walk_pre`/`walk_loop`, `idle`/`idle_angry`, `land`/`take_off`.

#### 3.7.2 `frog`

**Citations:** `scripts/prefabs/frog.lua:59-211`, `scripts/components/thief.lua:1-60`, `scripts/brains/frogbrain.lua:1-52`, `scripts/stategraphs/SGfrog.lua:1-291`, `scripts/tuning.lua:1485-1488`, `anim/frog.zip`.

- **Core stats:** HP `100`, damage `10`, **attack period `1.0 s`**, attack/hit range `3.0 / 3.0 u` (Combat default), hit arc `360°`, walkspeed `4.0 u/s`, runspeed `8.0 u/s` (delivered in **discrete hops**, NOT continuous motion!), physics mass `1`, **radius `0.3 u`**.
- **Hop kinematics & Stategraph timings @ 30 Hz (`SGfrog.lua`, `frog.zip`):**
  - `hop` (walk) & `aggressivehop` (run) (`SGfrog.lua:113-167`): `jump_pre` (`4f`) + `jump` (`17f`) + `jump_pst` (`6f`) = **`27f` (`0.900 s`)**, tags `{moving, canrotate, hopping}` (+ `running` for aggressive).
    - `0f–4f`: stationary (`Physics:Stop()`).
    - `5f–19f` (`15` frames = `0.500 s`): calls `WalkForward()` (`4.0 u/s` -> **`2.0 u`/hop**, effective `2.22 u/s`) or `RunForward()` (`8.0 u/s` -> **`4.0 u`/hop**, effective `4.44 u/s`).
    - `20f`: `Physics:Stop()`. `27f`: -> `idle` (then immediately re-hops if chasing).
  - **`attack` (`SGfrog.lua:169-191`):**
    - Animations: `atk_pre` (`17f`) + `atk` (`28f`) = **`45f` total (`1.500 s`)**, tags `{attack}` (no `"busy"`).
    - `0f`: `Physics:Stop()`, `StartAttack()` (snaps facing, starts `1.0 s` cooldown).
    - `20f`: spit & voice sounds.
    - **`25f` (`0.833 s`)**: `combat:DoAttack()` (checks `dist <= 3.0 + 0.5 = 3.5 u` vs Wilson).
    - `45f`: -> `idle`. (Note: cooldown `1.0 s = 30f` finishes BEFORE `atk` ends at `45f`, so the frog can attack again on the very next frame after `45f` -> effective attack cadence `1.50 s`!)
  - **ITEM STEAL ON HIT (`frog.lua:97-119`, `thief.lua:15-58`):**
    - Whenever a frog's attack connects on a victim whose damage was **not redirected** (e.g., unmounted Wilson), `OnHitOther` calls `thief:StealItem(victim)`.
    - `StealItem` searches the victim's `inventory` (`FindItem`) for the **first item without the `"nosteal"` tag** (main inventory slots; does NOT steal equipped hands/body/head items) and calls `inventory:DropItem(item, false, direction)` — **knocking 1 unit of that stack onto the ground** in the vector from victim toward the frog! (Not destroyed, but forces recovery and can disarm/disrupt inventory; lunar frogs steal `2–4` items and add `0.35` grogginess.)
  - **`hit` (`SGfrog.lua:39-47, 223-238`):**
    - Animation: `hit` (`11f = 0.367 s`), tags `{busy}`, calls `UpdateHitRecoveryDelay`.
    - **SUPER-ARMOR during `"attack"` AND `"busy"`**, plus standard **`0.75 s` `HitRecoveryDelay`** (`max_hitreacts = 1`)! Cannot be stunlocked out of an attack; `doattack` cannot cancel `"hit"`.
  - `death`: `death` (`27f = 0.900 s`), `{busy}`.
  - `sleep` / `sleeping` / `wake`: `sleep_pre` (`16f`), `sleep_loop` (`30f`), `sleep_pst` (`15f`).
- **Brain & aggro (`frog.lua:59-91`, `frogbrain.lua:12-48`):**
  - `Retarget` every `3.0 s`: any living entity with **`components.inventory ~= nil`** (excluding `"merm"`) within **`4.0 u`** (`FROG_TARGET_DIST`, not Spring-scaled).
  - `OnAttacked`: sets target and **`ShareTarget(attacker, 30, frog, 5)`** (`39.9 u` Spring, max 5 frogs — notorious frog-pond chain-aggro!).
  - `ChaseAndAttack(8)` (`8.0 s` chase timeout, no distance limit; returns to pond at dusk/night or winter).
  - **Live-observed note (`combat.lua:39`, `server-operations.mjs:10, 267-292`):** Because frogs chain-aggro in packs and knock items out of inventory on every 10-dmg hit, `combat.lua` treats ordinary frogs as an avoidance/passage species (`frog_pin` scenario) rather than a default duel target.
- **Sleep & Pan Flute:** `sleeper` default resistance `1` (Pan Flute `+10 > 1` -> instant `20 s` sleep; hitting wakes via `sleep_pst` `15f` because `attacked` checks `not busy`). Homeless frogs sleep at night; pond frogs go home instead. (Lunar frogs lack a `sleeper` component and are Pan Flute immune.)
- **Client-visible observables:** Tags: `animal`, `prey`, `hostile`, `smallcreature`, `frog`, `canbetrapped`, `sleeper` + `SGTagsToEntTags`. Anims: `atk_pre` (17f), `atk` (28f), `hit` (11f), `jump_pre`/`jump`/`jump_pst`, `death` (27f), `idle` (89f), `sleep_*`.

#### 3.7.3 `merm`

**Citations:** `scripts/prefabs/merm.lua:115-236, 470-525, 591-600, 877-892, 1031-1189, 1433-1497`, `scripts/brains/mermbrain.lua:9-16, 109-111, 451-455`, `scripts/stategraphs/SGmerm.lua:54-122, 992-1075, 1313-1346`, `scripts/tuning.lua:4708-4733`, `anim/ds_pig_basic.zip`, `anim/ds_pig_actions.zip`, `anim/ds_pig_attacks.zip`.

- **Core stats:** HP `500` (`250 * 2`; `560` with Merm King), passive regen `5.208 HP` every `10 s` (`0.521 HP/s`), damage `30` (`40` with Merm King), attack period `3.0 s`, attack/hit range `3.0 / 3.0 u` (Combat default), **hit arc `180°`** (`SetHitArc(180)`, `merm.lua:1116`), **walkspeed `3.0 u/s`, runspeed `8.0 u/s`** (outruns Wilson's `6.0 u/s`!), physics mass `50`, radius `0.5 u`.
- **Marsh speed check:** **Ordinary `merm` has NO marsh tile speed multiplier** (`SetFasterOnGroundTile` is only called on Wurt in `scripts/prefabs/wurt.lua:669`). Merms run at a flat `8.0 u/s` on all passable tiles (still subject to spider creep slow `0.6x = 4.8 u/s`, unlike shadow merms which set `SetTriggersCreep(false)`).
- **Stategraph timings @ 30 Hz (`SGmerm.lua`, uses `pigman` anim bank: `ds_pig_*.zip`):**
  - `run_start` / `run` / `run_stop`: `run_pre` (`6f`), `run_loop` (`16f`), `run_pst` (`6f`).
  - `walk_start` / `walk` / `walk_stop`: `walk_pre` (`6f`), `walk_loop` (`20f`), `walk_pst` (`5f`).
  - **`attack` (`SGmerm.lua:992-1025`):**
    - Animation: `atk` (`32f = 1.067 s`), tags `{attack, busy}` (stays `busy` for the full 32 frames, unlike ordinary `SGpig` which clears tags at `13f`!).
    - `0f`: `StopMoving()`, `StartAttack()` (snaps facing, starts `3.0 s` cooldown).
    - **`13f` (`0.433 s`)**: `combat:DoAttack()` (checks `dist <= 3.0 + 0.5 = 3.5 u` AND **`180°` front cone**).
    - `32f` (`animover`): -> `idle`.
  - **`hit` (`SGmerm.lua:105-117, 1027-1058`):**
    - Animation: `hit` (`14f = 0.467 s`), tags **`{hit, busy}`**.
    - Handler enforces `HitRecoveryDelay(inst, nil, 2)` (`MERM_MAX_STUN_LOCKS = 2`, `0.75 s` cooldown) AND blocks flinch during `"busy"` (**super-armor during `"attack"`**).
    - Because `"hit"` carries tag `"hit"`, **`doattack` (`SGmerm.lua:75-83`) CAN immediately cancel `"hit"` into `"attack"` when the `3.0 s` cooldown expires!**
  - `death`: `death` (`31f = 1.033 s`), `{busy}`.
  - `sleep` / `sleeping` / `wake`: `sleep_pre` (`20f`), `sleep_loop` (`61f`), `sleep_pst` (`32f`).
- **Kiting / retreat brain & aggro (`mermbrain.lua:12-15, 451-455`, `merm.lua:123-155, 194-229`):**
  - **Hit-and-run kiting loop (CRITICAL):**
    - While `target == nil or not combat:InCooldown()`: runs `ChaseAndAttack(SpringCombatMod(10), SpringCombatMod(20))` (`10 s` / `20 u`; `13.3 s` / `26.6 u` Spring).
    - **While `target ~= nil and combat:InCooldown()`** (the `~1.93 s` remaining after `32f` attack ends): executes **`RunAway(target, 5.0, 8.0)`** at **`8.0 u/s`**! Because merms run faster than Wilson (`8.0` vs `6.0 u/s`), chasing a retreating merm on foot wastes the punish window unless Wilson intercepts/corners it or baits its next swing!
  - `Retarget` every `1.0 s` (`merm.lua:125-140, 1473`): disabled if Merm King exists or player-led. Otherwise finds non-`merm` `"character"` within `SpringCombatMod(10.0)` (`13.3 u` Spring) of its home `mermhouse` (if merm is within `30.0 u` `MERM_DEFEND_DIST` of home) or of itself.
  - `KeepTarget` (`merm.lua:142-154`): if homed and unled, drops target when **either** target or merm moves `>= 30.0 u` from its `mermhouse`.
  - `OnAttacked` (`merm.lua:194-221`): if already has target and within `40 u` of home, releases **all** merms from its `mermhouse`, and calls **`ShareTarget(attacker, 40, IsNonPlayerMerm, 5 - children_released)`** (`53.2 u` Spring, max 5 allies).
  - *(Note: Hallowed Nights `mummy` merm variant shares `frankenpig`'s `HN_MONSTER_*` 600 HP / 40 dmg / `0.8->9.0` speed / `hn_attack` 12f strike / no sleeper profile; see `merm.lua:1345-1409`.)*
- **Sleep & Pan Flute:** `sleeper` default resistance `1`, nocturnal (`ShouldSleep` during day away from home). Pan Flute (`+10 > 1`) -> instant `20 s` sleep; hitting wakes via `sleep_pst` (`32f`) because `attacked` checks `not busy`.
- **Client-visible observables:** Tags: `character`, `merm`, `wet`, `canwearhat`, `merm_npc`, `sleeper` (**NO `"hostile"` or `"monster"` tag** on ordinary merms!) + `SGTagsToEntTags`. Anims: `atk` (32f), `hit` (14f), `death` (31f), `run_pre`/`run_loop`/`run_pst`, `walk_*`, `idle_loop`, `sleep_*`.

#### 3.7.4 `butterfly`

**Citations:** `scripts/prefabs/butterfly.lua:74-199`, `scripts/brains/butterflybrain.lua:1-66`, `scripts/stategraphs/SGbutterfly.lua:1-161`, `anim/butterfly_basic.zip`.

- **Core stats:** HP `1` (dies in 1 hit of any damage, including unarmed punch `10`), damage `0` (no attack state), flying speed **`4.0 u/s`** (`locomotor` default `walkspeed = 4.0`, `EnableGroundSpeedMultiplier(false)`, `SetTriggersCreep(false)`; note `SGbutterfly.lua:3` defines an unused local `WALK_SPEED = 5`), tiny flying physics mass `1`, radius `0.5 u`.
- **Stategraph timings @ 30 Hz (`SGbutterfly.lua`, `butterfly_basic.zip`):**
  - `idle`: `idle_flight_loop` (`44f = 1.467 s`), tags `{idle}`, `Physics:Stop()`, sets timeout = `44f`.
  - **SIM-TO-REAL HOVER-COMMIT QUIRK (`SGbutterfly.lua:19-31, 66-85`):** When the brain triggers `RunAway` and fires `locomote` while the butterfly is in `"idle"`, the event handler does **NOT** transition immediately to `"moving"`—it only flags `statemem.wantstomove = true`, waiting for the remaining frames of `idle_flight_loop` (`44f`) to finish! Once `"moving"` (`flight_cycle`, `30f` looping, `{moving, canrotate}`), stopping immediately returns to `"idle"`.
  - `land` (`land`, `16f`), `pollinate` (`idle`, `3 ± 1 s`, landed), `takeoff` (`take_off`, `16f`), `death` (`death`, `21f`, lands at `10f`, drops `butterflywings` `98%` / `butter` `2%`).
- **Brain (`butterflybrain.lua:7-58`):** `RunAway` from `"scarytoprey"` (including players) starting at `5.0 u`, stopping at `10.0 u` (1.0 s BT tick!). Returns into flowers at dusk/night (`GoHomeAction` removes entity on landing).
- **Sleep & Pan Flute:** **PAN FLUTE IMMUNE** — no `sleeper` component and no `"sleeper"` tag!
- **Client-visible observables:** Tags: `butterfly`, `flying`, `insect`, `smallcreature`, `pollinator`, `plantcreature`, `deployedplant`, `wildfireprotected` + `SGTagsToEntTags`. Anims: `idle_flight_loop` (44f), `flight_cycle` (30f), `land` (16f), `idle` (66f), `take_off` (16f), `death` (21f).

#### 3.7.5 `mole` (Moleworm)

**Citations:** `scripts/prefabs/mole.lua:22-285`, `scripts/brains/molebrain.lua:1-119`, `scripts/stategraphs/SGmole.lua:1-678`, `scripts/tuning.lua:1483`, `anim/mole_basic.zip`.

- **Core stats:** HP `30` (`MOLE_HEALTH` — **2 axe hits** at `27.2 dmg`, or **1 spear/ham bat hit** at `34+ dmg`!), damage `0` (non-combat prey), underground `walkspeed = 2.75 u/s` (`SetSlowMultiplier(1)`, `SetTriggersCreep(false)`, `pathcaps = { ignorecreep = true, ignorebridges = true }`), physics mass **`99999`** (immovable by bumping; drops to `1` while `"stunned"`), radius `0.5 u`. `fire_damage_scale = 0`.
- **Underground untargetability (`"noattack"` tag) & Stategraph timings @ 30 Hz (`SGmole.lua`, `mole_basic.zip`):**
  - **Underground (`isunder == true`, untargetable — carries replicated `"noattack"` tag!):**
    - `idle` (when `isunder`): `idle_under` (`4f`), tags `{idle, canrotate, noattack, noelectrocute}`.
    - `walk_pre` (`7f`), `walk` (`walk_loop`, `27f`, spawns `mole_move_fx` every `5f`), `walk_pst` (`7f`): tags `{moving/..., canrotate, noattack, noelectrocute}`.
    - `make_molehill`: `mound` (`42f`), starts with `noattack`, **removes `"noattack"` at `16f`** (targetable f16–42), burrows again on `42f`.
  - **Aboveground targetable windows (NO `"noattack"` tag!):**
    - `peek` (triggered every `15–25 s` when idle): `enter` (`28f = 0.933 s`, `{busy}`) -> `exit` (`60f = 2.000 s`, `{busy}`) -> returns underground at `exit` frame `60`. **Total exposed window: `88f = 2.933 s`!**
    - `steal_pre_under` -> `steal` -> `exit` (when stealing dropped mineral bait like flint/rock/nitre/gold within `20 u`): `enter` (`28f`) + `idle` (`58f`) + `action` (`27f`, steals at `12f`) + `idle` (`58f`) + `exit` (`60f`) = **`231f = 7.700 s` exposed!**
  - **Hit vs Hammer Stun (`SGmole.lua:25-43, 489-578`):**
    - **Hammer hit (`weapon:HasTag("hammer")`):** Drops carried minerals, enters **`"stunned"`** (`stunned_pre` `19f` + `stunned_loop` `24f` for `6 ± 2 s`, tags `{busy, noattack}` — cannot be attacked again while stunned, `canbepickedup = true`!) -> `stunned_pst` (`33f`, targetable again!) -> `idle` (aboveground).
    - **Non-hammer melee hit (e.g., axe/spear):** If not `"busy"`, enters **`"hit"`** (`hit` `19f = 0.633 s`, `{busy}`, stays aboveground -> `idle` aboveground -> next `locomote` triggers `exit` `60f` to burrow!). Note: while in `"peek"`/`"exit"`/`"steal"`, the mole is `"busy"`, so a non-hammer hit deals damage **without** entering `"hit"` (mole finishes `exit` and burrows), whereas a `30+` dmg weapon one-shots it cleanly!
    - **Alert & flee (`mole.lua:23-42`, `SGmole.lua:26-27`):** Any hit sets `flee = true` for `3–6 s` (`RunAway` from `scarytoprey` `4–6 u`) and pushes `"gohome"` to up to `5` moles within `30 u`.
  - `death`: `death` (`23f = 0.767 s`), surfaces & drops `smallmeat` + carried minerals.
- **Sleep & Pan Flute:** `sleeper` default resistance `1`, nocturnal (`SetNocturnal(true)` — naturally sleeps during day away from molehill). **Pan Flute (`+10 > 1`) forces an underground mole to surface!** `SGmole.lua:580-613` plays `enter` (`28f`) + `sleep_pre` (`24f`) -> `sleep_loop` (`48f`) aboveground with **NO `"noattack"` tag**, exposing it to an easy kill or hammer whack (`wake` plays `sleep_pst` `23f` aboveground).
- **Client-visible observables:** Tags: `animal`, `prey`, `mole`, `smallcreature`, `baitstealer`, `whackable`, `sleeper`, plus replicated **`"noattack"`** whenever underground or stunned (`combat.lua:5895` gates swings on `not target:HasTag("noattack")`, and `combat.lua:4868-4890` waits up to `5 s` for a burrowed mole to resurface!). Anims: `idle_under`, `walk_pre`/`walk_loop`/`walk_pst`, `enter` (28f), `idle` (58f), `action` (27f), `exit` (60f), `hit` (19f), `stunned_pre`/`stunned_loop`/`stunned_pst`, `death` (23f), `sleep_*`.

---

## 4. Critical Sim-to-Real Traps Checklist for `sim/dst-combat-sim`

1. **Non-`busy` `"hit"` states break naive stunlock assumptions:** `spider_warrior` (`{}`), `tallbird` (`{hit}`), and `beefalo` (`{}`) allow `doattack` to interrupt `"hit"` the instant attack cooldown ends; `hound` (`{busy, hit}`) and `merm` (`{hit, busy}`) likewise permit `doattack` out of `"hit"`. Only `spider` (`hit_stunlock`), `bee`/`killerbee`, `frog`, `werepig`, and `frankenpig` keep the mob locked in `"hit"` until `animover`.
2. **Mid-attack super-armor vs interruption:** `spider` and `bee`/`killerbee` have **no** super-armor during `attack` (can be interrupted before impact frame!). `spider_warrior`, `beefalo`, `hound`, `frog`, `merm`, `werepig` (f0–25), `frankenpig` (f0–21), and `tallbird` (f0–13) **cannot** be interrupted out of active swing windup.
3. **Tallbird frame-14 tag drop & `"taunt"` walk lock:** Tallbird clears `"attack"` and `"busy"` at `14f`, making it flinchable from `14f–30f`, yet it still cannot walk until `31f` because `OnLocomote` requires `"idle"` or `"moving"`. Same rule freezes tallbird during its `64f` `"taunt"` (`{canrotate}`), while still allowing instant `doattack` if Wilson steps inside `3.5 u`!
4. **Spider warrior `"taunt"` cancellation:** Hitting a spider warrior during its post-leap `31f` `"taunt"` knocks it into tagless `"hit"`, letting it resume chasing early rather than finishing the taunt.
5. **Werepig vs Frankenpig divergence:** Frankenpig runs on `SGpig`, skips 4 frames of `were_atk_pre` (`12f` impact vs werepig's `16f`), triggers attack closer (`2.5 u` vs `3.0 u`), walks `3 s` at `0.8 u/s` before accelerating to `9.0 u/s`, never shares aggro, never howls, regenerates `2.5 HP/s`, and is **Pan Flute immune** (`resistance = math.huge`). Both use a locked **`180°` front hit arc** with forward lunge displacement.
6. **Beefalo `6.0 s` chase clock vs `30 u` (`39.9 u` Spring) `ShareTarget`:** Only damaging hits call `ShareTarget`; missed beefalo swings renew the attacker's `6.0 s` timer without alerting herdmates.
7. **Elemental hound death zones:** `firehound` drops `3` overlapping `houndfire` hazards (`3.0 u` damage radius, `18–28.5 DPS` combined, `6–12 s`); `icehound` triggers an instant `4.0 u` `+2` coldness blast (2 deaths freeze Wilson).
8. **Kiting brains (`bee`, `killerbee`, `merm`):** All three actively `RunAway` during their attack cooldown; simulating them as naive chase-and-attack mobs breaks spacing and DPS transfer.
9. **Discrete kinematics (`frog`, `butterfly`, `mole`):** Frogs displace in `15f` bursts (`4.0 u` run hops) with inventory-steal on hit; butterflies finish their `44f` hover loop before flying away; moles toggle replicated `"noattack"` underground and surface on Pan Flute.
10. **Observation fidelity:** Expose only `SGTagsToEntTags` (`attack`, `busy`, `idle`, `moving`, `noattack`, `sleeping`), pristine/component tags, `replica.combat:GetTarget()`, current animation name + 30 Hz frame index, positions, headings, and player-side state (weapon durability, health, armor, inventory). Never leak hidden mob HP, server cooldowns, or un-replicated SG tags (`hit`, `jumping`, `caninterrupt`, `running`).
