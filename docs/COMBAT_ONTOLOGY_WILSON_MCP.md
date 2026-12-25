# Combat Ontology: Wilson Mechanics, Sim-to-Real Parity & MCP Control Contract

> **Scope & Provenance:** Authoritative clean-room architecture and specification for replacing `mod/scripts/dst_mcp/combat.lua` with a unified RL combat module (`sim/dst-combat-sim` + `sim/combat_train` + `npm run combat:serve` on `127.0.0.1:8769`).
> All Wilson gameplay numbers, 30 Hz stategraph frame counts, and component behaviors below were audited strictly **in memory** against locally installed Don't Starve Together build **`768999`** (`version.txt`, `scripts.zip`). **Zero Klei Lua source code is copied into this document or repository.**
>
> **Locked Deployment Boundaries:**
> - **Specialist Boundary:** Ancient Guardian (`minotaur`) remains on its separate specialist RL server (`http://127.0.0.1:8767/act`, `dst_rl_policy`).
> - **General Combat RL Server:** `http://127.0.0.1:8769` (`npm run combat:serve`, `10 Hz` `/act`, `/reset`, `/health`), strictly loopback-only (Host/Origin validated), operating with **Lag Compensation OFF** (`150–220 ms` RTT).
> - **Coexistence & Deletion Gate:** `mod/scripts/dst_mcp/combat.lua` stays completely untouched during live A/B comparison and is deleted only after RL combat passes live Steam trials across the roster.
> - **Strict Visibility Invariant:** The policy observation and legality mask consume **100% client-visible state** — zero hidden mob HP, zero RNG state, zero hidden server cooldowns, and zero unrevealed map data.

---

## 1. Wilson 30 Hz Authoritative Mechanics (DST Build 768999)

All tick counts below use DST's fixed simulation rate: **`30 Hz` (`1 FRAME = 1/30 s = 33.333 ms`)**. Policy inference runs at **`10 Hz` (`3` sim ticks per action step)**.

### 1.1 Vitals, Physics, Speed Multipliers & Ground Modifiers

| Parameter | Exact Value | Source Citation (`scripts.zip`) | Notes |
|---|---:|---|---|
| Max Health | `150.0` | `tuning.lua:38,118` | Starvation deals `-1.25 HP/s` when hunger is `0` |
| Max Hunger | `150.0` | `tuning.lua:39,120` | Drain `75 / 480 s = 0.15625 / s` (`calories_per_day = 75`, `total_day_time = 480 s`) |
| Max Sanity | `200.0` | `tuning.lua:40,122` | Insanity hysteresis: enters insane `<= 30.0` (`15%`), clears `>= 35.0` (`17.5%`) |
| Lit Cave / Night Sanity Drain | `-5.0 / min` (`-0.08333 / s`) | `tuning.lua:2202-2203` | `SANITY_NIGHT_LIGHT = -100 / (60 * 20)` |
| Darkness Sanity Drain | `-50.0 / min` (`-0.83333 / s`) | `tuning.lua:2204` | `SANITY_NIGHT_DARK = -100 / (60 * 2)` |
| Physics Mass & Radius | `mass = 75`, `r = 0.5 u` | `prefabs/player_common.lua:2451` | `MakeCharacterPhysics(inst, 75, 0.5)` |
| Base Run Speed | **`6.0 u/s`** | `tuning.lua:504`, `locomotor.lua:302` | Wilson always runs under `DirectWalking` / `WALKTO` (`WILSON_WALK_SPEED = 4.0` unused) |
| Road / Cobblestone Multiplier | **`1.3×` (`7.8 u/s`)** | `locomotor.lua:306,646-650` | `fastmultiplier = 1.3` when `RoadManager:IsOnRoad(x,0,z)` or tile in `GROUND_ROADWAYS` |
| Spiderweb Creep Multiplier | **`0.6×` (`3.6 u/s`)** | `locomotor.lua:305,622-638` | `slowmultiplier = 0.6` when `GroundCreep:OnCreep(x,0,z)` and `triggerscreep == true` |
| Equipment Speed Penalty | **`1.0×` (none)** | `prefabs/{armor_wood,hats,hambat,spear,axe,pickaxe}.lua` | None of Wilson's core survival-combat kit carries a `walkspeedmult < 1` penalty |

**Exact Ground-Speed Precedence & Update Rule (`components/locomotor.lua:620-652, 1558-1566`):**
1. `LocoMotor:UpdateGroundSpeedMultiplier()` evaluates `GroundCreep:OnCreep(x, 0, z)` **first**. If Wilson is on webbed creep (and lacks `"vigorbuff"`), `groundspeedmultiplier = 0.6` (`3.6 u/s`), **overriding** any road bonus underneath, and fires `"creepactivate"` on nearby creep spawners (`spiderden`, `dropperweb`).
2. Otherwise, if `RoadManager:IsOnRoad(x, 0, z)` or the ground tile is in `GROUND_ROADWAYS`, `groundspeedmultiplier = 1.3` (`7.8 u/s`); else `1.0` (`6.0 u/s`).
3. `LocoMotor:OnUpdate` refreshes `groundspeedmultiplier` whenever Wilson's tile coordinates `(tx, ty) = GetTileCoordsAtPoint(x, 0, z)` change (plus creep triggers). In `sim/dst-combat-sim`, evaluating `on_web` and `on_road` at 30 Hz (or tile-crossings for road) with `0.6x` overriding `1.3x` matches live movement cleanly.

### 1.2 Darkness, LightWatcher, Charlie (Grue) & `CanEntitySeeTarget`

- **`LightWatcher` Thresholds (`prefabs/player_common.lua:2447-2449`):**
  - `SetLightThresh(0.075)` (light intensity to transition dark → lit).
  - `SetDarkThresh(0.05)` (light intensity to transition lit → dark).
  - `SetMinLightThresh(0.61)` (sanity light calculation threshold).
- **Charlie / Grue Darkness Attack (`components/grue.lua:111-175`, `tuning.lua:765,2045`):**
  - Starts whenever `not inst:IsInLight()` and Wilson is not invincible/immune.
  - **First strike timer:** `U(5.0, 10.0) s` (`5 + rand() * 5`).
  - **Repeat strike timer (staying continuously dark):** `U(5.0, 11.0) s`.
  - **Warning cue:** sound fires at `nextHitTime * U(0.4, 0.8)`.
  - **Damage & Sanity:** **`100.05` raw damage** (`GRUEDAMAGE = 150 * 0.667`; **`20.01 HP`** through 80% armor!) + **`-20.0` sanity** (`-SANITY_MEDLARGE`) + standard 6-frame hit flinch.
  - Entering light resets `dark_timer = 0` and stops `Grue` immediately.
- **Target Visibility Rules (`simutil.lua:541-558`, `tuning.lua:105`):**
  - `CanEntitySeePoint(inst, x, y, z)` returns `true` iff Wilson is not inked, (`TheSim:GetLightAtPoint(x, y, z) > 0` (`DARK_CUTOFF = 0`) OR nightvision active), and (not inside a sandstorm/moonstorm/miasma OR wearing goggles OR within `SANDSTORM_VISION_RANGE_SQ`).
  - `CanEntitySeeTarget(inst, target)` calls `CanEntitySeePoint` at `target`'s world position.
  - **Critical `wormlight_lesser` Pinhole Trap (`prefabs/wormlight.lua:25,333,356`):** A Lesser Glow Berry lasts `60.0 s` (`240 s * 0.25`) with radius shrinking linearly `r(t) = 3.0 * (1 - t / 60)`. Wilson's `IsInLight()` remains `true` for the full `60 s` (blocking Charlie), **but** after `~21.6 s` (`r < ~1.95 u`), mobs outside that shrinking pinhole drop to `GetLightAtPoint == 0`, making `CanEntitySeeTarget` return `false` and blocking `ATTACK` unless the mob stands inside another light source (ground lantern, tossed torch, `flower_cave`, campfire, or burning entity).

### 1.3 Weapons, Attack Range, 30 Hz Melee Cadence & Lag-Comp-OFF Cancel Rules

| Weapon Prefab | Raw Damage | Max Uses / Lifespan | Wear / Hit | Effective Hits | Attack Range (`+ target_r`) | SG Anim | Server Cooldown (`@ 30 Hz`) | Special Effects | Source (`scripts.zip`) |
|---|---:|---|---:|---:|---:|---|---:|---|---|
| `hambat` | `59.5 * (0.5 + 0.5 * fresh)` (`59.5` → `29.75`) | `10 days` (`4800 s` perish) | `0` | Infinite | `2.0 u` | `atk_pre` → `atk` | `13t` (`0.433 s`) | Beats `spear` while `fresh > 14.3%`; updates on equip/unequip/hit | `prefabs/hambat.lua:7-13`, `tuning.lua:353-354` |
| `spear` | `34.0` | `150` uses | `1.0` | `150` | `2.0 u` | `atk_pre` → `atk` | `13t` (`0.433 s`) | Standard mid-game melee | `prefabs/spear.lua:55-64`, `tuning.lua:166,355` |
| `axe` | `27.2` (`34 * 0.8`) | `100` uses | `1.0` | `100` | `2.0 u` | `atk_pre` → `atk` | `13t` (`0.433 s`) | Dual tool + early combat weapon | `prefabs/axe.lua:112-125`, `tuning.lua:157,358` |
| `goldenaxe` | `27.2` (`34 * 0.8`) | `100` uses | `0.25` | **`400`** | `2.0 u` | `atk_pre` → `atk` | `13t` (`0.433 s`) | `attackwear = 1 / GOLDENTOOLFACTOR` (`1/4`) | `prefabs/axe.lua:151-158`, `tuning.lua:95` |
| `pickaxe` | `27.2` (`34 * 0.8`) | `33` uses | `1.0` | `33` | `2.0 u` | `atk_pre` → `atk` | `13t` (`0.433 s`) | Fallback melee (`PICK_DAMAGE`) | `prefabs/pickaxe.lua:98-110`, `tuning.lua:162,359` |
| `goldenpickaxe` | `27.2` (`34 * 0.8`) | `33` uses | `0.25` | **`132`** | `2.0 u` | `atk_pre` → `atk` | `13t` (`0.433 s`) | `attackwear = 0.25` | `prefabs/pickaxe.lua:140-143`, `tuning.lua:95` |
| `hammer` | `17.0` (`34 * 0.5`) | `75` uses | `1.0` | `75` | `2.0 u` | `atk_pre` → `atk` | `13t` (`0.433 s`) | Emergency fallback; stuns moles instead of killing | `tuning.lua:158,362` |
| `torch` | `17.0` (`34 * 0.5`) | `75 s` (`150 s` w/ `wilson_torch_3`) | fuel | time-based | `2.0 u` | `atk_pre` → `atk` | `13t` (`0.433 s`) | **`100%` ignite** on burnable mobs (`TORCH_ATTACK_IGNITE_PERCENT = 1`) — fire risk! | `prefabs/torch.lua:457-460`, `tuning.lua:361,421` |
| `unarmed` / `lantern` | **`10.0`** | Infinite | `0` | Infinite | `2.0 u` | **`punch`** | **`24t` (`0.800 s`)** | **`mininglantern.lua` has NO `weapon` component!** Enters slow `punch` state! | `prefabs/player_common.lua:2688`, `SGwilson.lua:10973-10977` |

**Exact 30 Hz Melee Execution & Cancel Semantics (`SGwilson.lua:10799-11131`, `playercontroller.lua:1944-1968, 3125-3135`):**
- **State tags on entry:** `{"attack", "notalking", "abouttoattack", "autopredict"}` — critically **NOT `"busy"`**!
- **Frame 0:** `combat:SetTarget(target)`, `combat:StartAttack()`, `locomotor:Stop()`, `SetTimeout(cooldown)` where `cooldown = max(WILSON_ATTACK_PERIOD=0.4, 13*FRAMES)` = **`13` ticks (`0.433 s`)** for all weapons with a `weapon` component, or **`24` ticks (`0.800 s`)** for unarmed / lantern punch.
- **Frame 8 (`8 * FRAMES = 0.267 s`):** `PerformBufferedAction()` resolves hit, applies damage & weapon wear, and removes `"abouttoattack"`.
- **Frame 13 (`0.433 s` armed) / Frame 24 (`0.800 s` unarmed):** `ontimeout` removes `"attack"` and adds `"idle"`.
- **`chainattack_cb` under Lag Compensation OFF:** When `RPC.AttackButton(target, force_attack, noforce=nil, isleftmouse=false, isreleased=true)` arrives while `"attack"` is active (`playercontroller.lua:1951-1954`), the server queues `sg.statemem.chainattack_cb`. On the first tick after `"attack"` clears (`playercontroller.lua:3129-3133`), it triggers the next swing cleanly (empirical p50 cadence `14` ticks / `0.467 s`).
- **Movement & Equip Cancellation (`SGwilson.lua:1828, 11113-11114`):**
  - Because `"attack"` does **not** carry `"busy"`, ANY `DirectWalking`/`WALKTO` (`"locomote"`) or `EQUIP`/`UNEQUIP` (`"equip"`/`"unequip"`) exits `"attack"` immediately!
  - **Post-Frame-8 move-cancel (kiting):** Walking at Frame 8+ cancels follow-through frames cleanly after damage lands.
  - **Pre-Frame-8 abort:** Exiting `"attack"` while `"abouttoattack"` is still set (Frames `0..7`) invokes `combat:CancelAttack()` in `onexit` — zero damage dealt, swing cooldown refunded. Under `150–220 ms` RTT, stepping away too early after issuing `ATTACK` aborts the swing before Frame 8!

### 1.4 Armor & Multi-Armor Damage Split

| Armor Prefab | Equip Slot | Absorption | Durability | Special Properties | Source (`scripts.zip`) |
|---|---|---:|---:|---|---|
| `armorwood` (Log Suit) | `BODY` | **`80%`** | **`315.0`** (`150 * 3 * 0.7`) | Replaces `backpack` (drops backpack at feet!); flammable when dropped; no walkspeed penalty | `prefabs/armor_wood.lua:68-76`, `tuning.lua:33,1829-1830` |
| `footballhat` (Football Helmet) | `HEAD` | **`80%`** | **`315.0`** (`150 * 3 * 0.7`) | Preserves `backpack` in `BODY`; `20%` waterproofness; no walkspeed penalty | `prefabs/hats.lua:372-389`, `tuning.lua:33,1841-1842` |

**Exact Multi-Armor Split Formula (`components/inventory.lua:408-499`):**
When Wilson wears multiple armor items simultaneously with absorptions $a_1, \dots, a_k$ (e.g., `armorwood` `0.80` + `footballhat` `0.80`):
1. Any `damagetyperesist` multipliers apply to raw damage first: $D = D_{\text{raw}} \cdot \prod r_i$.
2. Effective HP absorption is the **maximum**, NOT multiplicative stacking:
   $$A_{\max} = \max_i a_i, \qquad D_{\text{abs}} = D \cdot A_{\max}, \qquad D_{\text{hp}} = D - D_{\text{abs}} = D \cdot (1 - A_{\max})$$
3. Absorbed durability loss is **split proportionally** across all worn armors by their individual absorption:
   $$A_{\text{tot}} = \sum_{j=1}^{k} a_j, \qquad \Delta \text{dur}_i = D_{\text{abs}} \cdot \frac{a_i}{A_{\text{tot}}} + \text{bonus}_i$$
4. **Exact consequence for `armorwood` + `footballhat`:**
   - Wilson STILL takes **`20%` HP damage** (NOT `4%`).
   - Each piece loses **`40%` of raw damage** in durability (`0.80 * 0.80 / 1.60 = 0.40`), halving per-piece wear and doubling total effective armor pool to **`630.0` absorbed damage** (`157.5 HP` of armored hits before break).
   - **Fire proximity damage (`Health:DoFireDamage`) bypasses armor completely** (`100%` unarmored HP loss).

### 1.5 Hit Flinch, Pan Flute, Eating, In-Combat Crafting & Item Actions (30 Hz Frame Table)

| Action / State | SG State (`SGwilson.lua`) | Tags on Entry | Effect / Trigger Frame | `"busy"` Cleared Frame | Total / Exit Frame | Interruption & Sim-to-Real Notes |
|---|---|---|---:|---:|---:|---|
| Melee Attack (armed) | `attack` (`:10799`) | `attack`, `abouttoattack` *(NOT busy)* | **F8** (`0.267 s`) | *(never busy)* | **F13** (`0.433 s`) `idle` | Cancelled by `locomote`, `equip`/`unequip`, or `hit` |
| Melee Punch (unarmed / lantern) | `attack` (`:10973`) | `attack`, `abouttoattack` *(NOT busy)* | **F8** (`0.267 s`) | *(never busy)* | **F24** (`0.800 s`) `idle` | Nearly `2×` slower than armed melee |
| Hit Flinch (normal / frozen) | `hit` (`:12766`) | `busy`, `pausepredict` | F0 (`ClearBufferedAction`) | **F6** (`0.200 s`) / **F10** frozen | **F6** (`0.200 s`) | Interrupts craft, eat, flute, short action, toss, and swing |
| Instant Equip / Unequip / **Detach Slurper** | *(instant action)* `actions.lua:400-401,873` | *(none)* | **F0** (`0.000 s`) | **F0** (`0.000 s`) | **F0** | Requires `!busy`; interrupts `"attack"` (`equip`/`unequip` events) |
| Drop Item / Pickup / Refuel Lantern | `doshortaction` (`:8031`) | `doing`, `busy` | **F6** (`0.200 s`) | **F6** (`0.200 s`) | **F10** (`0.333 s`) | `DirectWalking` during F0..5 clears buffered action while staying busy until F6! |
| Toss Torch (`wilson_torch_7`) | `throw_keep_equip` (`:10600`) | `busy` | **F7** (`0.233 s`) launch | **F14** (`0.467 s`) | **F14** (`0.467 s`) | Speed `15 u/s`, gravity `-35`, range `<= 8 u` (`torch.lua:480-481`, `actions.lua:501`) |
| Quick Eat (Veggies / Glowberry / Blue Cap / Trail Mix / Muffin / Wings) | `quickeat` (`:6538`) | `busy` | **F12** (`0.400 s`) | **F12** (`0.400 s`) | **F21+** (move-cancel @ F12) | Fast emergency heal/light window! Interruptible by hit-flinch before F12 |
| Slow Eat (**MEAT** foods: **Pierogi**, **Jerky**, Meatballs, Cooked Meat) | `eat` (`:6423`) | `busy` | **F28** (`0.933 s`) | **F30** (`1.000 s`) | **F70+** (move-cancel @ F30) | **`2.5×` longer busy window than `quickeat`!** (`SGwilson.lua:1256-1260`) |
| In-Combat Craft (`torch`, `rope`, `footballhat`, `armorwood`) | `dolongaction` (`:8364`) | `doing`, `busy` | **F30** (`1.000 s`) | **F4** (`0.133 s`) *(TRAP!)* | **F30** (`1.000 s`) `build_pst` | `"busy"` clears at **F4**, so ANY move/verb at F4..29 **aborts craft!** Must mask verbs during `build_pre`/`build_loop`! |
| Play Pan Flute | `play_flute` (`:9288`) | `doing`, `busy`, `playing` | **F30** (`1.000 s`) AoE pulse | **F52** (`1.733 s`) (`F36` if failed) | **F85+** (move-cancel @ F52) | Hit-flinch before F30 aborts cast without spending charge! |

### 1.6 Pan Flute AoE, Uses & Full Roster Sleep Susceptibility Matrix

- **Constants (`tuning.lua:1930-1932`, `prefabs/panflute.lua:9-56`, `components/sleeper.lua:248-308`):**
  - `PANFLUTE_USES = 10` (`-10%` per play), `PANFLUTE_SLEEPRANGE = 15.0 u`, `PANFLUTE_SLEEPTIME = 20.0 s`.
  - Applies `sleeper:AddSleepiness(10, 20)` to all valid entities within `15 u` carrying tag `"sleeper"` (unless frozen, pinned, or fossilized).
  - If `sleepiness > resistance`, mob enters **deep sleep** immediately: brain stops, `combat:SetTarget(nil)` clears aggro, and mob stays asleep for the full **`20.0 s`** before its first wake test (`sleeper.lua:301` `diminishingreturns` is enabled only on bosses — **ZERO** general combat roster mobs enable `diminishingreturns`, so every cast yields the full `20.0 s` unless woken early by taking damage).

| Pan Flute Outcome | Roster Species (Verified in `scripts.zip`) | Sleep Resistance | Notes |
|---|---|---:|---|
| **SUSCEPTIBLE (Instant 20s Deep Sleep)** | `spider`, `spider_warrior`, `spider_hider`, `spider_spitter`, `spider_dropper` (`spider.lua:674`) | `2` | Wakes on hit; clears aggro on sleep |
| **SUSCEPTIBLE** | `tallbird` (`tallbird.lua:234`), `beefalo` (`beefalo.lua:1226`), `hound` / `firehound` / `icehound` (`hound.lua:582`), `bat` (`bat.lua:271`) | `3` | High-value pack reset against hound waves / beefalo pairs |
| **SUSCEPTIBLE** | `pigman` normal (`2`), ordinary `werepig` (`3`) (`pigman.lua:345,564`) | `2` / `3` | Ordinary werepigs sleep (`res = 3`); **Hallowed Nights `frankenpig` is IMMUNE (see below!)** |
| **SUSCEPTIBLE** | `bunnyman` (normal & beardlord, `bunnyman.lua:669`) | `2` | *Exception:* rare event `vampire_bunny` sets `resistance = math.huge` (`:444`, IMMUNE!) |
| **SUSCEPTIBLE** | `knight`, `knight_nightmare`, `bishop`, `bishop_nightmare`, `rook`, `rook_nightmare` (`knight.lua:151`, `bishop.lua:271`, `rook.lua:220`) | `3` | **Primary tactical counter** to Ruins Bishops & multi-clockwork rooms! |
| **SUSCEPTIBLE** | `monkey` (BOTH ordinary AND nightmare `monkey`! `monkey.lua:283-303,480`) | `1` (default) | `SetNightmareMonkey` retains `sleeper` component! |
| **SUSCEPTIBLE** | `slurper` (`slurper.lua:326`), `frog` (`frog.lua:202`), `bee` / `killerbee` (`bee.lua:220`), `merm` (`merm.lua:592`), `mole` (`mole.lua:256`) | `1` (default) | `slurper` `cansleep` only gates natural sleep, NOT `AddSleepiness`; Pan Flute forces underground `mole` to surface |
| **IMMUNE (Infinite Resistance — keeps `"sleeper"` tag!)** | **`frankenpig`** (`pigman` + `HasTag("monster")`, `pigman.lua:643`), **`vampire_bunny`** (`bunnyman.lua:444`) | `math.huge` | **TRAP:** Still carries the `"sleeper"` tag! `verb_mask[PLAY_PANFLUTE]` MUST NOT rely solely on `HasTag("sleeper")` — explicitly exclude `frankenpig` (`pigman` + `"monster"` tag) and `vampire_bunny`! |
| **IMMUNE (No `sleeper` component)** | **`slurtle` / `snurtle`** (`slurtle.lua`), **`worm` (Depth Worm)** (`worm.lua`), **All Sanity/Ruins Shadows** (`crawlinghorror`, `crawlingnightmare`, `terrorbeak`, `nightmarebeak`, `ruinsnightmare` — `shadowcreature.lua`, `nightmarecreature.lua`), **`butterfly`** (`butterfly.lua`) | N/A | **NEVER waste Pan Flute charges** if only immune mobs are within `15 u`! `verb_mask[PLAY_PANFLUTE]` MUST check for `>= 1` awake susceptible mob within `15 u`! |

### 1.7 Combat Foods & Healing Table (Exact DST Prefab Names)

> **Freshness multipliers (`tuning.lua:1656-1657, 2099-2103`):** Fresh (`>= 50%`): `1.0× HP / 1.0× Hun / 1.0× San`. Stale (`20–50%`): **`0.333× HP`**, `0.667× Hun`, `0` positive San. Spoiled (`< 20%`): **`0.0× HP`**, `0.5× Hun`, `-10` San (for positive-sanity foods).

| Exact Prefab ID | Common Name | `FOODTYPE` | Eat State (Busy / Apply) | Fresh HP | Fresh Hunger | Fresh Sanity | Perish Time | Combat Role & Traps | Source (`scripts.zip`) |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| `perogies` | Pierogi *(not `pierogi`!)* | `MEAT` | **`eat` (`30t` / `28t`)** | **`+40`** | `+37.5` | `+5` | `20 d` | Premier big heal, **slow `1.0 s` busy window!** | `preparedfoods.lua:211-223` |
| `trailmix` | Trail Mix | `VEGGIE` | **`quickeat` (`12t`)** | **`+30`** | `+12.5` | `+5` | `15 d` | Fastest high-HP combat heal (`0.40 s`) | `preparedfoods.lua:411-422` |
| `butterflymuffin` | Butter Muffin *(not `butter_muffin`!)* | `VEGGIE` | **`quickeat` (`12t`)** | **`+20`** | `+37.5` | `+5` | `15 d` | Fast mid-combat heal (`0.40 s`) | `preparedfoods.lua:3-15` |
| `blue_cap` | Raw Blue Cap | `VEGGIE` | **`quickeat` (`12t`)** | **`+20`** | `+12.5` | `-15` | `10 d` | Fast cave heal; costs sanity (shadow spawn risk!) | `prefabs/mushrooms.lua:476-487` |
| `blue_cap_cooked` | Cooked Blue Cap *(not `cookedbluecap`!)* | `VEGGIE` | `quickeat` (`12t`) | **`-3`** | `0` | `+10` | `10 d` | **TRAP: Hurts HP (`-3`)!** Sanity recovery only — exclude from HP heals! | `prefabs/mushrooms.lua:483-485` |
| `meat_dried` | Jerky | `MEAT` | **`eat` (`30t` / `28t`)** | **`+20`** | `+25.0` | `+15` | `20 d` | Balanced HP+Sanity heal, slow `1.0 s` window | `prefabs/meats.lua:370-385` |
| `smallmeat_dried` | Small Jerky | `MEAT` | **`eat` (`30t` / `28t`)** | **`+8`** | `+12.5` | `+10` | `20 d` | Minor slow heal + sanity | `prefabs/meats.lua:451-467` |
| `butterflywings` | Butterfly Wings | `VEGGIE` | **`quickeat` (`12t`)** | **`+8`** | `+9.375` | `0` | `6 d` | Fast early-game opportunistic heal | `prefabs/butterflywings.lua:36-52` |
| `wormlight_lesser` | Lesser Glow Berry | `VEGGIE` | **`quickeat` (`12t`)** | `+3` | `+12.5` | `-10` | `10 d` | **`60 s` personal light** (`r = 3 → 0 u`, clear combat vision `< 21.6 s`) | `prefabs/wormlight.lua:25,133-147` |
| `wormlight` | Glow Berry | `VEGGIE` | **`quickeat` (`12t`)** | `+11` | `+25.0` | `-10` | `10 d` | **`240 s` personal light** (`r = 3 → 0 u`) | `prefabs/wormlight.lua:24,117-131` |
| `meatballs` | Meatballs | `MEAT` | `eat` (`30t` / `28t`) | `+3` | `+62.5` | `+5` | `10 d` | Hunger ration (not emergency HP heal) | `preparedfoods.lua:185-197` |
| `cutlichen` | Lichen | `VEGGIE` | `quickeat` (`12t`) | `+3` | `+12.5` | `-5` | `2 d` | Cave emergency hunger only | `prefabs/cutlichen.lua:38-47` |

### 1.8 In-Combat Crafting Recipes & Overflow Mechanics (`recipes.lua`, `builder.lua`, `inventory.lua`)

| Recipe | Ingredients | Tech Requirement | Craft Steps | Total Cast Time (`@ 30 Hz`) | Notes |
|---|---|---|---:|---:|---|
| `torch` | `2 cutgrass + 2 twigs` | `TECH.NONE` | `1` | `30t` (`1.0 s`) | Auto-equips into empty `HANDS`! |
| `rope` | `3 cutgrass` | `TECH.SCIENCE_ONE` | `1` | `30t` (`1.0 s`) | Prerequisite for `footballhat` & `armorwood` |
| `footballhat` | `1 pigskin + 1 rope` | `TECH.SCIENCE_TWO` | `1` (or `2` w/ `rope`) | `30t` / `60t` | Must already be known (`KnowsRecipe`) for field craft |
| `armorwood` | `8 log + 2 rope` | `TECH.SCIENCE_ONE` | `1` (or `2–3` w/ `rope`) | `30t`–`90t` | Must already be known (`KnowsRecipe`) |

- **Cursor Overflow Trap (`components/inventory.lua:1178-1186`):** When `MakeRecipeFromMenu` finishes with a full inventory (and mouse/keyboard client), `Inventory:GiveItem` places the crafted item onto the **mouse cursor (`active_item`)** instead of dropping it! While `active_item ~= nil`, `UseItemFromInvTile` attempts to use `active_item` on the target slot instead of equipping/eating. The live executor **MUST** clear `active_item` immediately (`RPC.EquipActiveItem` if matching bare armor slot, else `RPC.ReturnActiveItem`).

### 1.9 Lantern, Torch, Drop/Pickup & Slurper Head Detachment

- **Lantern (`prefabs/mininglantern.lua`, `prefabs/lightbulb.lua`):**
  - Capacity `468.0 s`, radius `Lerp(3.0, 5.0, fuel_pct)`. Burns when held in `HANDS` OR lit on the ground (`ondropped` calls `turnon` if `fuel > 0`). Extinguishing on ground (`nofuel` -> `turnoff`) leaves it OFF even if refueled on the ground (`ontakefuel`) — ground refuel is only legal while lit with `>= 1.5%` fuel (`7.02 s`, `r >= 3.03 u`).
  - Refuel via `lightbulb`: `+90.0 s` (`MED_LARGE_FUEL`, `+19.23%`), `doshortaction` (`6t` busy). Must send `ACTIONS.ADDWETFUEL` if the bulb has `GetIsWet() / HasTag("wet")`, else `ACTIONS.ADDFUEL`.
- **Torch & Toss (`prefabs/torch.lua`, `tuning.lua:7061-7084`):**
  - Base `75.0 s` fuel, `2.0 u` radius. Wilson Torch skill tree: `wilson_torch_1/2/3` fuel mult `0.84 / 0.68 / 0.50` (`150 s` max), `wilson_torch_4/5/6` radius `3 / 4 / 5 u`, `wilson_torch_7` unlocks `ACTIONS.TOSS` (`throw_keep_equip`, Frame 7 release, Frame 14 idle, max distance `8.0 u`, horizontal speed `15 u/s`, gravity `-35`).
- **Slurper Head-Attach Detachment (`prefabs/slurper.lua:138-210,291-300`, `actions.lua:401,873-885`):**
  - A successful Slurper `headslurp` equips the Slurper into `EQUIPSLOTS.HEAD` (displacing Wilson's worn `footballhat` into inventory or onto the ground!), drains `-3 hunger / 2 s` (`-1.5 / s`), and strips head armor to `0%`.
  - Because `slurper.components.inventoryitem.cangoincontainer = false` and `ShouldPreventUnequipping() == false`, **`SendRPCToServer(RPC.UseItemFromInvTile, ACTIONS.UNEQUIP.code, slurper)`** executes `ACTIONS.UNEQUIP` (**`instant = true` -> `0` busy ticks!**) and invokes `inventory:DropItem(slurper, true, true)`, ejecting the Slurper immediately onto the ground even with a full inventory! (Superior to `DropItemFromInvTile`, which invokes `ACTIONS.DROP` -> 6-tick `doshortaction`). Note: biting cave bat bosses (`bat_boss*`) still use `DropItemFromInvTile` if `UNEQUIP` is unavailable.

---

## 2. Carry-Forward Sim-to-Real Lessons from AG RL (`SIM_SEMANTICS_REV = 1..12`)

Every lesson below was proven by real Windows Steam DST build `768736` live trials (Trials #1–#62, Lag Comp OFF) and MUST be enforced from Day 1 in `sim/dst-combat-sim`, `sim/combat_train`, and `mod/modmain.lua`:

| # | AG RL Revision / Trial Evidence | Root Cause Discovered Live | Mandatory Invariant for General Combat RL |
|---|---|---|---|
| 1 | **`rev 11`, Trials #15–#17** (`p.clr8`, `proj > 0`) | Flat arena boxes hid a real tapered cliff notch (`18.0 s` stall in Trial #15); naive `proj + r > 0` obstacle ray-clipping zeroed all 8 rays on `771` pillar-hug frames in Trial #16. | Compute live `16`-ray clearance from `TheWorld.Map:IsPassableAtPoint(x,0,z,false,true)` (`0.5 u` march + 2-step binary refine to `0.125 u`) intersected with all `COLLISION.CHARACTERS` blockers using strictly **`proj > 0`** so backward escape rays stay open when brushing any obstacle. |
| 2 | **`rev 12`, Trials #53, #59, #61** (Monotonic anim timers) | Live DST flips `stun_loop ↔ stun_hit` on every hit (`253` bogus timer resets in Trial #53) and splits `atk_pre → paw_loop` / `atk2_pre → atk2_loop`. | Map raw Klei animation names into **10 unified semantic states** and hold `state_elapsed` monotonic across sub-animation flips within the same unified state. |
| 3 | **`rev 12`, `04bffea` / `3dc044a`** (`CanEntitySeeTarget`) | Heuristic light math diverged from engine lighting at darkness fringes, causing illegal `ATTACK` attempts or blind hesitation. | Emit exact client `CanEntitySeeTarget(player, ent)` on every visible mob and ground item/light; mirror the exact `wormlight_lesser` `< 1.95 u` pinhole rule in Rust `sim/dst-combat-sim`. |
| 4 | **`rev 9`, Trials #9–#10** (Mid-craft `p_busy` mask) | `dolongaction` removes `"busy"` at Frame 4 while crafting continues to Frame 30 (`1.0 s`), letting verbs cancel crafts mid-loop (`0 → 7` successful live crafts after fix). | Treat `p_anim in ("build_pre", "build_loop")` as `p_busy = true` for `verb_mask` (keeping `move_mask` all-`1` so intentional emergency dodges can still abort a craft). |
| 5 | **`rev 12`, Trials #18 & #46** (OOD lights & stale decals) | Off-arena corridor `flower_cave`s (`19–32 u`) caused `178` dark hand-swaps; lingering `minotaur_blood_big` decals (`400 s+`) flooded hazard slots. | Cap ambient light tokens to **`18.0 u`** (while keeping full lights for `can_see` fallback) and filter despawning anims (`breach_pst`, `atk_pst`, `death`) and expired visual decals. |
| 6 | **`rev 2, 8`, `latency.rs` & `live_policy.py`** (Lag Comp OFF RTT & HTTP pipelining) | 2-slot async `QueryServer` can deliver pre-dispatch movement replies after a `DROP`/`EAT`/`CRAFT`/`PLAY` dispatch, cancelling the action; minor `< 1 s` out-of-order frames would wipe GRU hidden state if naively treated as resets. | Simulate FIFO RTT queue (`150–220 ms`, randomized `120–260 ms` + jitter in training) with exact `rev 8` cancel/busy rules. On live client: enforce monotonic `req_id`, filter stale pre-dispatch moves via `move_hold_req_id`, and drop `< 1 s` out-of-order frames server-side without resetting GRU state (still ingesting their batched `rpcs`). |
| 7 | **`modmain.lua:5080-5280`** (Replicated confirmation & cursor overflow) | Dispatching `ADDFUEL`, `TOSS`, `EAT`, `PLAY`, or `CRAFT` is not completion; full-inventory crafts spill onto `active_item` cursor and lock all subsequent clicks. | Confirm every stateful item action strictly from replicated deltas (`percentused`, light radius jump, `INLIMBO`, `sleeping` tag). Auto-clear `active_item` via `EquipActiveItem`/`ReturnActiveItem`. Gate `ATTACK` until `restore_hands` confirms weapon equip after 2-step `TOSS_TORCH`. |
| 8 | **`dataset.py:7` & Trial #62** (Rotation sign & spawn wake-up) | DST `Transform:GetRotation()` has inverted Z sign (`rot_rad = -math.radians(rot_deg)`); spawning mobs always pre-aggroed at tick 0 hides real `idle → taunt` wake-up timing (`-20 HP` opening tax in AG Trial #62). | Enforce `rot_rad = -math.radians(rot_deg)` everywhere. Randomize initial mob states in `sim/dst-combat-sim` across `idle`/`patrol`/`taunt`/pre-aggroed/ambush spawns. |
| 9 | **`obs.rs` / `dataset.py` / `live_policy.py`** (Single source of truth) | Any divergence between Rust `obs.rs` and Python live extractor silently degrades transfer. | Maintain a single Python `CombatObsTracker` shared by tests, offline replay, and `127.0.0.1:8769/act`, plus immutable `COMBAT_OBS_SCHEMA_HASH` and `COMBAT_ENGINE_FINGERPRINT` locks verified on `/health` and checkpoint load. |

---

## 3. Unified Entity-Attention + GRU Tensor, C-ABI & JSON Schema

### 3.1 Observation Tensor Layout (`OBS_DIM = 836` `f32`, `3,344` bytes/env, 100% Client-Visible)

Packed contiguously in Rust (`#[repr(C)]`) for zero-copy FFI and identically constructed by Python `CombatObsTracker` from live Lua snapshots. **Zero hidden server state** (no mob HP, no RNG, no hidden cooldowns).

| Block | Offset | Shape | Floats | Network Input Role |
|---|---:|---|---:|---|
| `self_state` | `0..56` | `[56]` | `56` | Ego Wilson MLP branch → fused into GRU |
| `goal_cond` | `56..68` | `[12]` | `12` | Concatenated with `self_state` (`[68]`) & broadcast to Attention query |
| `mob_tokens` | `68..580` | `[16, 32]` | `512` | `K = 16` Entity-Attention tokens (with `species_id` embedding & pointer head!) |
| `hazard_tokens` | `580..772` | `[12, 16]` | `192` | `M = 12` Hazard/Light/Obstacle Attention tokens (with `kind_id` embedding) |
| `rays_16` | `772..836` | `[16, 4]` | `64` | 16-ray circular 1D-Conv / MLP aligned 1:1 with `move_17` compass dirs `1..16` |
| **Total** | **`0..836`** | **flat `[836]`** | **`836`** | **`OBS_SCHEMA_VERSION = "combat_v1"`** |

#### Block 1: `self_state[56]` (Offsets `0..56`)

| Indices | Count | Field(s) | Formula / Range | Client-Visible Source |
|---|---:|---|---|---|
| `0..3` | 3 | `hp, hunger, sanity` | `hp/150, hun/150, san/200` | `replica.{health,hunger,sanity}:GetCurrent()` |
| `3..5` | 2 | `vx, vz` | `clamp(vx/8, -1, 1), clamp(vz/8, -1, 1)` | Finite difference over `dt` (covers `7.8 u/s` road) |
| `5..7` | 2 | `face_cos, face_sin` | `cos(rot_rad), sin(rot_rad)` (`rot_rad = -rad(rot)`) | `Transform:GetRotation()` |
| `7..12` | 5 | `moving, busy, attacking, flinching, crafting` | `0/1` (`busy` includes `build_pre`/`build_loop`!) | Tags `moving`/`attack`, `ctrl:IsBusy()`, `AnimState` |
| `12..14` | 2 | `on_road, on_web` | `0/1` (`1.3×` road / `0.6×` spiderweb creep) | `RoadManager:IsOnRoad`, `GroundCreep:OnCreep` |
| `14..18` | 4 | `in_light, light_val, glow_rem, needs_light` | `0/1`, `[0,1]`, `clamp(rem/60,0,4)`, `0/1` | `IsInLight()`, `LightWatcher:GetLightValue()`, confirmed eat timer, `world.shard/phase/full_moon` |
| `18..20` | 2 | `dark_elapsed, taking_fire_dmg` | `clamp(dark_s/10, 0, 1)`, `0/1` | Client timer while `!in_light`, `replica.health:IsTakingFireDamage()` |
| `20..28` | 8 | `hands_onehot[8]` | `[unarmed_or_other, hambat, spear, axe_any, pickaxe_any, lantern, torch, other_tool]` | `equipped.hands.prefab` |
| `28..30` | 2 | `eq_wpn_dmg, eq_wpn_pct` | `dmg/60.0`, `perish_or_percentused` (`1.0` unarmed) | Prefab tuning + replica `perish`/`percentused` |
| `30..34` | 4 | `head_pct, body_pct, slurper_on_head, wearing_backpack` | `[0,1]`, `[0,1]`, `0/1`, `0/1` | `equipped.{head,body}` (`slurper` / `bat_boss*`) |
| `34..39` | 5 | `best_melee_dmg, hambat_fresh, has_spear, has_axe_any, has_pickaxe_any` | `dmg/60`, `[0,1]` (`0` if absent), `0/1`, `0/1`, `0/1` | Carried weapons across inventory + backpack |
| `39..44` | 5 | `has_lantern_carried, lantern_pct, torch_cnt, spare_hats, spare_armorwood` | `0/1`, `[0,1]` (carried or ground est.), `cnt/4`, `cnt/4`, `cnt/4` | `replica.inventory` + ground lantern radius tracker |
| `44..49` | 5 | `panflute_uses, quick_heal_cnt, slow_heal_cnt, glow_cnt, bulb_cnt` | `uses/10`, `cnt/10`, `cnt/10`, `cnt/4`, `cnt/20` | Carried `panflute`, heal foods, `wormlight*`, `lightbulb` |
| `49..52` | 3 | `can_craft_torch, can_craft_hat, can_craft_armorwood` | `0/1` (checks `KnowsRecipe` + raw/rope ingredients) | `replica.builder` + inventory counts |
| `52..56` | 4 | `has_torch_toss, inv_free_slots, swing_elapsed, heal_allowed` | `0/1`, `clamp(free/15,0,1)`, `clamp(t/0.5,0,1)`, `0/1` | `skilltreeupdater`, `inv`, client attack timer, mode flag |

#### Block 2: `goal_cond[12]` (Offsets `56..68`)

| Index | Field | Values / Semantics |
|---:|---|---|
| `0..4` | `mode_onehot[4]` | `[engage_target, clear_hostiles, defend_only, evade_and_escape]` |
| `4..6` | `flee_dx, flee_dz` | Unit vector of escape bearing when provided, else `(0.0, 0.0)` |
| `6` | `has_flee_bearing` | `1.0` if explicit flee bearing provided, else `0.0` |
| `7` | `has_explicit_targets` | `1.0` if MCP supplied non-empty `target_ids`, else `0.0` |
| `8` | `allow_panflute` | `1.0` if Pan Flute allowed, `0.0` if masked/reserved |
| `9` | `allow_incombat_craft` | `1.0` if crafting allowed, `0.0` if masked |
| `10` | `preserve_backpack` | `1.0` if policy should avoid dropping backpack unless bare-head emergency |
| `11` | `time_budget_rem` | `clamp(remaining_secs / 60.0, 0, 1)` (`1.0` if unbounded) |

#### Block 3: `mob_tokens[16][32]` (Offsets `68..580`, `ENTITY_OBS_RANGE = 32.0 u`)

**Slot Sorting Priority:** `(0 if is_goal_target else 1, 0 if (targeting_player or attacking) else 1, 0 if hostile else 1, distance, entity_guid)`. Padded slots are all-zero with `valid = 0.0` (attention key padding mask).

| Local Index | Count | Field | Formula / Semantics (100% Client-Visible) |
|---|---:|---|---|
| `0` | 1 | `valid` | `1.0` if slot occupied, `0.0` if empty |
| `1` | 1 | `species_id` | Integer `0..=32` (stored as `f32` in flat buffer; routed to `nn.Embedding(33, d_emb)`) |
| `2..4` | 2 | `rel_x, rel_z` | `(mx - px) / 25.0`, `(mz - pz) / 25.0` |
| `4` | 1 | `dist` | `hypot(mx - px, mz - pz) / 25.0` |
| `5..7` | 2 | `vx, vz` | `clamp(mvx / 18.0, -1, 1)`, `clamp(mvz / 18.0, -1, 1)` (client finite diff) |
| `7..9` | 2 | `face_cos, face_sin` | `cos(-rad(rot))`, `sin(-rad(rot))` |
| `9` | 1 | `facing_wilson_dot` | `dot(mob_facing, unit(wilson - mob))` in `[-1, 1]` |
| `10` | 1 | `phys_radius` | `ent:GetPhysicsRadius(0.5) / 2.5` (exact melee reach `= 2.0 + r`) |
| `11` | 1 | `is_goal_target` | `1.0` if entity GUID is in MCP `target_ids` |
| `12` | 1 | `targeting_player` | `1.0` if `ent.replica.combat:GetTarget() == player` |
| `13` | 1 | `hostile` | `1.0` if hostile (`HostileToPlayerTest` for shadows, `hostile` tag, werepig, or aggressive species) |
| `14` | 1 | `can_attack` | `1.0` if `can_see && replica.combat:CanTarget(ent) && !noattack && !isdead` |
| `15` | 1 | `can_see` | `1.0` if `CanEntitySeeTarget(player, ent)` |
| `16..26` | 10 | `anim_state_onehot[10]` | Unified monotonic semantic state: `0:IDLE`, `1:MOVE`, `2:WINDUP`, `3:STRIKE`, `4:RECOVERY`, `5:HIT_FLINCH`, `6:SLEEP`, `7:SHELL_HIDE`, `8:BURROW_OR_TELEPORT`, `9:OTHER` |
| `26` | 1 | `state_elapsed` | `clamp(elapsed_secs / 4.0, 0, 2)` — monotonic within unified semantic state! |
| `27` | 1 | `is_attack_tag` | `1.0` if `ent:HasTag("attack")` |
| `28` | 1 | `is_burning` | `1.0` if `ent:HasTag("fire")` |
| `29` | 1 | `is_sleeping` | `1.0` if `ent:HasTag("sleeping")` or `sleep_*` anim |
| `30` | 1 | `is_variant_special` | `1.0` for nightmare clockwork (`*_nightmare`), beardlord bunnyman, mating beefalo, `frankenpig`, `mermguard` |
| `31` | 1 | `in_melee_range` | `1.0` if `dist <= 2.0 + phys_radius + 0.1` |

**Canonical `species_id` Vocabulary (`NUM_SPECIES = 33`, `0..=32`):**
`0:spider`, `1:spider_warrior`, `2:spider_hider`, `3:spider_spitter`, `4:spider_dropper`, `5:tallbird`, `6:beefalo`, `7:werepig`, `8:frankenpig`, `9:pigman_or_guard`, `10:hound`, `11:firehound`, `12:icehound`, `13:bunnyman`, `14:slurtle`, `15:worm`, `16:monkey_nightmare`, `17:monkey_normal`, `18:knight`, `19:bishop`, `20:rook`, `21:crawlinghorror`, `22:terrorbeak`, `23:ruinsnightmare`, `24:bat`, `25:slurper`, `26:frog`, `27:bee`, `28:killerbee`, `29:merm`, `30:butterfly`, `31:mole`, `32:unknown_other`.

#### Block 4: `hazard_tokens[12][16]` (Offsets `580..772`)

**Slot Sorting Priority:** `(priority_tier, distance, entity_guid)` where tier `0` = incoming projectiles / `bishop_targeting_fx` / `bishop_charge2_fx` / `ruinsnightmare_horn_attack` / falling debris; tier `1` = `houndfire` / burning fire / active nightmare fissures; tier `2` = dropped `lantern` / landed `torch` / displaced `footballhat` / parked `backpack`; tier `3` = ambient lights (`<= 18.0 u`) & web centers (`spiderden`/`dropperweb`); tier `4` = nearest solid obstacles (`<= 14.0 u`).

| Local Index | Count | Field | Formula / Semantics |
|---|---:|---|---|
| `0` | 1 | `valid` | `1.0` if slot occupied, `0.0` if empty |
| `1` | 1 | `kind_id` | Integer `0..=15` (`nn.Embedding(16, d_emb)`): `0:PROJ_SPIT`, `1:PROJ_POOP`, `2:PROJ_HORN`, `3:AOE_BISHOP_TARGET`, `4:AOE_BISHOP_BLAST`, `5:FALLING_DEBRIS`, `6:FIRE_HAZARD`, `7:NIGHTMARE_FISSURE`, `8:WEB_ZONE`, `9:GROUND_LANTERN`, `10:GROUND_TORCH`, `11:AMBIENT_LIGHT`, `12:GROUND_ARMOR_OR_PACK`, `13:SOLID_OBSTACLE`, `14:VOID_OR_WATER`, `15:OTHER` |
| `2..4` | 2 | `rel_x, rel_z` | `(hx - px) / 25.0`, `(hz - pz) / 25.0` |
| `4` | 1 | `dist` | `hypot(hx - px, hz - pz) / 25.0` |
| `5..7` | 2 | `vx, vz` | `clamp(hvx / 30.0, -1, 1)`, `clamp(hvz / 30.0, -1, 1)` (projectiles / falling debris) |
| `7` | 1 | `radius` | `radius / 10.0` (AoE, blast, light visible radius `max(0, raw*0.75-0.5)`, web radius, or obstacle clearance) |
| `8` | 1 | `is_damaging` | `1.0` for projectiles, bishop AoE, falling debris, fire |
| `9` | 1 | `is_light_source` | `1.0` for lit lantern, landed torch, lit `flower_cave*`, campfire/firepit |
| `10` | 1 | `is_interactable` | `1.0` if pickupable/refuelable within `3.5 u` and `can_see` |
| `11` | 1 | `is_active_or_landed` | `1.0` for landed torch, lit lantern, live blast; `0.0` for in-flight torch or extinguished lantern |
| `12` | 1 | `age_secs` | `clamp(age / 5.0, 0, 2)` (time since AoE marker / falling shadow appeared) |
| `13` | 1 | `can_see` | `1.0` if `CanEntitySeeTarget` / `CanEntitySeePoint` |
| `14` | 1 | `is_destructible` | `1.0` for trees/boulders/structures smashable by Rook charge, `0.0` for permanent pillars/walls |
| `15` | 1 | `reserved` | `0.0` |

#### Block 5: `rays_16[16][4]` (Offsets `772..836`)

Computed at world-space compass angles $\theta_i = i \cdot \frac{2\pi}{16}$ (`i = 0..15`, matching `move_17` directions `1..=16`, max range `20.0 u`):
- `[0]` `ground_obs_clr / 20.0`: distance to first impassable tile (`IsPassableAtPoint(x,0,z,false,true) == false`, `0.5 u` march + 2-step binary refine) clipped against all `COLLISION.CHARACTERS` solid obstacles (`rad + 0.5 u`) using the **`proj > 0`** escape-hemisphere invariant.
- `[1]` `web_clr / 20.0`: distance to first visible webbed creep tile (`GroundCreep:OnCreep`); `0.0` if currently standing on web, `1.0` if web-free all `20 u`.
- `[2]` `light_cov`: fraction `[0, 1]` of `[0, min(8.0 u, clr)]` along ray covered by light (`1.0` during day/dusk/full moon or while holding lit hand light).
- `[3]` `road_ahead`: `1.0` if a road tile lies along `[1.0 u, min(6.0 u, clr)]` on this ray.

---

### 3.2 Factored Action Space (`move_17` + `verb_40` = 24 Utility Verbs + 16 Pointer Attacks)

#### Head 1: `move_17` (`0..=16`)
- `0 = STOP / HOLD`; `1..=16 = (cos((m-1)*2π/16), sin((m-1)*2π/16))` (`dx^2 + dz^2 = 1.0 < 1.01`).
- `move_mask[17]`: all `1` while Wilson is alive; all `0` on terminal/dead frames.

#### Head 2: `verb_40` (`0..=39`) — Unified Masked Categorical with Pointer Attention

| Verb ID | Name | Legality Mask (`verb_mask[v] == 1`) | Native DST RPC Dispatch |
|---:|---|---|---|
| `0` | `NONE` | Always `1` while alive | Movement (`DirectWalking`/`StopWalking`) only |
| `1` | `EQUIP_HAMBAT` | `!busy && has_hambat && hands != hambat` | `UseItemFromInvTile(EQUIP, hambat)` *(instant, alongside move)* |
| `2` | `EQUIP_SPEAR` | `!busy && has_spear && hands != spear` | `UseItemFromInvTile(EQUIP, spear)` *(instant, alongside move)* |
| `3` | `EQUIP_AXE` | `!busy && has_axe_any && hands != axe/goldenaxe` | `UseItemFromInvTile(EQUIP, goldenaxe or axe)` *(instant, alongside move)* |
| `4` | `EQUIP_PICKAXE` | `!busy && has_pickaxe_any && hands != pickaxe/goldenpickaxe` | `UseItemFromInvTile(EQUIP, goldenpickaxe or pickaxe)` *(instant, alongside move)* |
| `5` | `UNEQUIP_HANDS` | `!busy && hands != nil && inv_free_slots > 0` | `UseItemFromInvTile(UNEQUIP, hands)` *(instant; for mole strike / daylight stow)* |
| `6` | `EQUIP_FOOTBALLHAT` | `!busy && !slurper_on_head && spare_hats > 0 && (head != footballhat \|\| head_pct < 0.25)` | `UseItemFromInvTile(EQUIP, best_spare_hat)` *(instant, alongside move)* |
| `7` | `EQUIP_ARMORWOOD` | `!busy && spare_armorwood > 0 && (body != armorwood \|\| body_pct < 0.25) && (!preserve_backpack \|\| head_pct == 0 \|\| !wearing_backpack)` | `UseItemFromInvTile(EQUIP, armorwood)` *(instant; remembers dropped backpack GUID!)* |
| `8` | `DETACH_HEAD` | `!busy && slurper_on_head` | `UseItemFromInvTile(UNEQUIP, slurper)` *(instant 0t eject!)* or `DropItemFromInvTile` for `bat_boss*` |
| `9` | `PICKUP_ARMOR_OR_PACK` | `!busy && !attacking && visible ground footballhat/backpack <= 3.5 u` | `LeftClick(PICKUP, item)` (`6t` `doshortaction`) |
| `10` | `EQUIP_LANTERN` | `!busy && has_lantern_carried && lantern_pct > 0 && hands != lantern` | `UseItemFromInvTile(EQUIP, lantern)` *(instant, alongside move)* |
| `11` | `EQUIP_TORCH` | `!busy && torch_cnt > 0 && hands != torch` | `UseItemFromInvTile(EQUIP, torch)` *(instant, alongside move)* |
| `12` | `DROP_LANTERN` | `!busy && has_lantern_carried && lantern_pct > 0 && no_ground_lantern` | `DropItemFromInvTile(lantern, false)` (`6t` `doshortaction`) |
| `13` | `PICKUP_LANTERN` | `!busy && visible ground lantern <= 3.5 u` | `LeftClick(PICKUP, lantern)` (`6t` `doshortaction`) |
| `14` | `TOSS_TORCH` | `!busy && !attacking && has_torch_toss && torch_cnt > 0` | 2-step `EQUIP torch` (if needed) → `RightClick(TOSS, tx, tz)` (`14t`, restores `prev_hands`) |
| `15` | `PICKUP_TORCH` | `!busy && !attacking && visible landed torch <= 3.5 u` | `LeftClick(PICKUP, torch)` (`6t` `doshortaction`) |
| `16` | `REFUEL_LANTERN` | `!busy && !attacking && bulb_cnt > 0 && (carried_lantern < 0.995 \|\| lit_ground_lantern <= 3.5 u && 0.015 <= pct < 0.995)` | `ControllerUseItemOnItemFromInvTile` / `ControllerUseItemOnSceneFromInvTile` (`ADDFUEL`/`ADDWETFUEL`, `6t`) |
| `17` | `EAT_GLOWBERRY` | `!busy && !attacking && glow_cnt > 0` | `UseItemFromInvTile(EAT, wormlight_lesser or wormlight)` (`12t` `quickeat`) |
| `18` | `EAT_HEAL_QUICK` | `!busy && !attacking && heal_allowed && hp < 148 && quick_heal_cnt > 0` | `UseItemFromInvTile(EAT, trailmix > butterflymuffin > blue_cap > butterflywings)` (`12t` `quickeat`) |
| `19` | `EAT_HEAL_MEAT` | `!busy && !attacking && heal_allowed && hp < 148 && slow_heal_cnt > 0` | `UseItemFromInvTile(EAT, perogies > meat_dried > smallmeat_dried)` (`30t` `eat`) |
| `20` | `PLAY_PANFLUTE` | `!busy && !attacking && allow_panflute && panflute_uses > 0 && >=1 awake susceptible mob <= 15 u` *(excluding `frankenpig` & `vampire_bunny` despite `"sleeper"` tag!)* | `UseItemFromInvTile(PLAY, panflute)` (`30t` AoE, `52t` busy) |
| `21` | `CRAFT_TORCH` | `!busy && !attacking && allow_incombat_craft && can_craft_torch` | `MakeRecipeFromMenu(torch)` (`30t` `dolongaction`) |
| `22` | `CRAFT_FOOTBALLHAT` | `!busy && !attacking && allow_incombat_craft && can_craft_hat` | `MakeRecipeFromMenu(rope or footballhat)` (`30t` `dolongaction`) |
| `23` | `CRAFT_ARMORWOOD` | `!busy && !attacking && allow_incombat_craft && can_craft_armorwood` | `MakeRecipeFromMenu(rope or armorwood)` (`30t` `dolongaction`) |
| `24..39` | **`ATTACK(slot_k)`** (`k = 0..15`) | `!busy && (attacking \|\| swing_cd <= 0) && mode != evade_and_escape && mob[k].valid && mob[k].can_attack && mob[k].can_see && (mode != defend_only \|\| mob[k].targeting_player \|\| mob[k].hostile \|\| mob[k].is_goal_target)` | **Pointer target GUID `mob[k].id`:** mid-swing in melee range → `AttackButton(target, force, nil, false, true)`; else → `LeftClick(ATTACK, tx, tz, target, true, controlmods, true)` |

**Entity-Attention + GRU Pointer Architecture (`sim/combat_train/model.py`):**
- `ego_enc = MLP(cat(self_state[56], goal_cond[12], conv1d_or_mlp(rays_16[16,4])))` → `d_model = 128`
- `mob_embs[16, d_model] = MLP(cat(mob_tokens[:, 2:32], Emb_species(species_id)))` (`30` continuous features excluding `valid` mask `[0]` and `species_id` `[1]`)
- `haz_embs[12, d_model] = MLP(cat(hazard_tokens[:, 2:16], Emb_kind(kind_id)))` (`14` continuous features excluding `valid` mask `[0]` and `kind_id` `[1]`)
- Cross/Self-Attention over `[ego_token, mob_embs[16], haz_embs[12]]` (2 layers, 4 heads, masked by `valid == 0`) → pooled `ego_ctx` + contextualized `mob_ctx[16, d_model]`.
- `h_t = GRU(cat(ego_enc, ego_ctx), h_{t-1})` (`H = 256`).
- **Move head:** `Linear(256, 17)` masked by `move_mask`.
- **Verb head:** `cat(Linear(256, 24), (W_q(h_t) @ W_k(mob_ctx)^T) / sqrt(d_k))` → `[40]` logits masked by `verb_mask[40]`.

### 3.3 Rust C-ABI (`sim/dst-combat-sim/src/ffi.rs`) & Loopback HTTP `/act` JSON Contract (`127.0.0.1:8769`)

**C-ABI Batch Vector Interface (Zero-Copy Python `ctypes` ↔ Rust):**
- `combat_pool_create(cfg_json_ptr, cfg_json_len, num_envs, num_threads) -> *mut Pool`
- `combat_pool_reset(pool, seeds_ptr, obs_out[N * 836], move_mask_out[N * 17], verb_mask_out[N * 40])`
- `combat_pool_step(pool, moves_in[N], verbs_in[N], obs_out[N * 836], move_mask_out[N * 17], verb_mask_out[N * 40], rew_out[N], done_out[N], info_out[N])`
- `combat_schema_hash() -> u64` (`COMBAT_OBS_SCHEMA_HASH`) and `combat_engine_fingerprint() -> u64` (`COMBAT_ENGINE_FINGERPRINT`)

**HTTP Endpoints (`127.0.0.1:8769`, `Host` strictly `127.0.0.1:8769`/`localhost:8769`, `Origin` rejected with `403`):**
- `GET /health`: returns `{ ok, ckpt, ckpt_sha256, arch, obs_dim: 836, move_actions: 17, verb_actions: 40, obs_schema_hash, engine_fingerprint, device, episode_id, episode_steps, last_latency_ms, verb_counts }`.
- `POST /reset`: clears `CombatObsTracker` + GRU hidden state cleanly.
- `POST /act` **Request JSON (from `mod/modmain.lua` at `10 Hz`):**
  ```json
  {
    "session": "dst-...", "sim_t": 124.50, "seq": 412, "lc": "in_game",
    "world": { "shard": "caves", "phase": "night", "full_moon": false, "nightmare_phase": "wild" },
    "goal": {
      "mode": "engage_target", "target_ids": ["104921"], "flee_bearing": null,
      "heal_allowed": true, "allow_panflute": true, "allow_incombat_craft": true,
      "preserve_backpack": true, "time_budget_rem": 162.0
    },
    "p": {
      "x": -12.4, "z": 44.1, "rot": -90.0, "hp": 142.0, "hun": 110.5, "san": 88.0,
      "mv": true, "busy": false, "atk": false, "lit": true, "lval": 0.85,
      "on_road": false, "on_web": false, "fire_dmg": false, "anim": "run_loop", "frame": 4,
      "hands": "hambat", "hands_pct": 0.72, "head": "footballhat", "head_pct": 0.84,
      "body": "backpack", "body_pct": 0.0, "slurper_head": false,
      "inv": {
        "free_slots": 6, "hambat_pct": 0.72, "has_spear": true, "has_axe": true, "has_pickaxe": true,
        "has_lantern": true, "lantern_pct": 0.65, "lantern_id": null, "torch_cnt": 1,
        "spare_hats": 1, "spare_armorwood": 1, "panflute_uses": 8,
        "quick_heal_cnt": 3, "slow_heal_cnt": 2, "glow_cnt": 2, "bulb_cnt": 12,
        "can_craft_torch": true, "can_craft_hat": true, "can_craft_armorwood": false, "torch_skill": true
      },
      "rays16": [[1.0,1.0,1.0,0], "... (16 x 4)"]
    },
    "mobs": [
      { "id": "104921", "prefab": "bishop_nightmare", "x": -6.2, "z": 45.0, "rot": 180.0,
        "phys_r": 0.5, "anim": "atk2_loop", "frame": 11, "atk": true, "targeting": true,
        "hostile": true, "can_hit": true, "can_see": true, "sleeping": false, "burning": false, "variant": true }
    ],
    "hazards": [
      { "id": "109882", "prefab": "bishop_targeting_fx", "x": -12.1, "z": 44.0, "r": 2.5, "can_see": true }
    ],
    "rpcs": []
  }
  ```
- `POST /act` **Response JSON (to `mod/modmain.lua`):**
  ```json
  {
    "ok": true, "active": true, "episode_id": 3, "step": 412,
    "move": 5, "move_dx": 0.0, "move_dz": 1.0,
    "verb": 24, "verb_name": "ATTACK_SLOT_0", "target_id": "104921",
    "legal_verbs": [0, 2, 3, 4, 5, 6, 10, 11, 12, 14, 16, 17, 18, 19, 20, 21, 22, 24],
    "latency_ms": 2.41
  }
  ```
  > **Zero-ambiguity pointer dispatch:** Whenever `verb >= 24`, the server includes `"target_id"` equal to the exact entity GUID that occupied `mob_tokens[verb - 24]`. `mod/modmain.lua` looks up `G.Ents[tonumber(resp.target_id)]` directly rather than re-searching by species!

---

## 4. Concrete Gaps & Required Changes in `mod/modmain.lua` and `src/`

### 4.1 Gaps in `mod/modmain.lua` (Current Adapter `0.19.69`)

| Area | Current State (`mod/modmain.lua`) | Missing / Required Additions |
|---|---|---|
| **Mob Scanner** (`build_arena_frame:4648-4712`) | Only scans 9 AG-arena prefabs (`shadow_prefabs`); omits `targeting_player`, `hostile`, `sleeping`, `burning`, `phys_r`, and variant flags (`werepig`, `frankenpig`, `nightmare`, `beardlord`, `mating`). | Add `build_combat_frame(lc, rpcs, step, goal_cfg)` scanning all 26+ roster prefabs within `32 u` (keeping `build_arena_frame` intact for AG `8767`!). Emit full mob record + expanded `combat_mob_anims` (`were_atk_pre`, `were_atk`, `halloween_atk_pst`, `atk2_pre/loop/pst`, `paw_loop`, `atk_skid`, `atk_collide`, `headslurp`, `headslurpmiss`, `hide/hide_pre/hide_loop`, `dirt_idle/dirt_move`, `lure_enter/loop/exit`, `taunt`, `bark`, `hit`, `sleep_pre/loop/pst`, `spit`, `lunge`, `throw`, `eat`). |
| **Hazard & Ground Item Scanner** (`:4648-4712`) | Scans only `pillar_ruins`, `ruins_cavein_obstacle`, AG `tentacles`, and `lantern`/`torch`/`flower_cave*`; skips all `"FX"` entities globally. | Explicitly whitelist projectile & AoE `"FX"` prefabs **before** skipping FX: `bishop_targeting_fx`, `bishop_charge2_fx`, `ruinsnightmare_horn_attack`, `spider_web_spit`, `spider_web_spit_acidinfused`, `monkeyprojectile`, `warningshadow`, `cavein_debris`, `cavein_boulder`, `houndfire`, `fire`, `nightmarefissure`, `nightmarelight`, `spiderden`, `dropperweb`, plus ground `footballhat`, parked `backpack`, `campfire`, `firepit`. |
| **16-Ray Multi-Channel Sensor** (`compute_clr8:4544-4590`) | Only 8 rays, single clearance channel, Ruins-only obstacle filter (misses surface trees, boulders, ponds, pig houses, dens, stalagmites). | Add `compute_rays16(px, pz, solid_obs)` using general `obstacle_clearance(player, ent)` (`blocker` + `COLLISION.CHARACTERS`) with the **`proj > 0`** escape-hemisphere invariant, plus per-ray `web_clearance` (`GroundCreep:OnCreep`), `light_coverage` (`TheSim:GetLightAtPoint > 0`), and `road_ahead` (`RoadManager:IsOnRoad`). |
| **Player & Kit Snapshot** (`p_rec:4619-4642`) | Tracks only `hambat`, `lantern`, `torch`, `footballhat`, `wormlight_lesser`, `blue_cap`, `lightbulb`, `cutgrass`, `rope`, `twigs`, `pigskin`. | Add `on_road`, `on_web`, `fire_dmg`, `body_pct`, `slurper_head`, `wearing_backpack`, `inv_free_slots`, `torch_skill`, weapon flags (`spear`, `axe`/`goldenaxe`, `pickaxe`/`goldenpickaxe`), `spare_armorwood`, `panflute_uses`, `quick_heal_cnt` / `slow_heal_cnt` (excluding `blue_cap_cooked`!), `can_craft_torch`/`hat`/`armorwood` (checking `builder:KnowsRecipe`), and `world` `{shard, phase, full_moon, nightmare_phase}`. |
| **Combat RL Executor** (`rl_policy:4825-5650`) | AG-only (`127.0.0.1:8767`, 18 verbs); bails whenever `active` or `combat.encounter` is set; has no ambush trigger or automatic handoff receipt. | Add `combat_rl` module (`127.0.0.1:8769/act`, `10 Hz`, separate from AG `rl_policy` and legacy `combat.lua`): (a) handles all 40 verbs including pointer `ATTACK(target_id)` with proper `controlmods=2` force-attack for neutral targets (`beefalo`, `pigman`, `bunnyman`, `butterfly`, `mole`, `frog`), instant `DETACH_HEAD` (`UNEQUIP` on `slurper`), `PLAY_PANFLUTE`, `EAT_HEAL_QUICK`/`EAT_HEAL_MEAT`, `EQUIP_ARMORWOOD` (tracking `displaced_backpack_id`), `CRAFT_ARMORWOOD`, and `move_hold_req_id` + `active_item` overflow clearing; (b) **thin client-side ambush trigger** activating `defend_only` locally if attacked/targeted within `10 u` while armed (even during MCP lag/disconnect!), suspending non-combat `active` work; (c) **automatic handoff** back to MCP with a structured `combat_rl` receipt (`outcome`, `end_reason`, `confirmed_kills`, `health_before/after`, `displaced_backpack_id`, `ground_lantern_id`, `ground_torch_ids`, `steps`); (d) hooked into `install_manual_takeover()` and `OnNetworkDisconnect`. |
| **Legacy Coexistence** (`modmain.lua:30-37`) | Always initializes `combat.lua` (`new_combat`). | Gate ambush/attack routing on `combat_backend` (`"legacy"` vs `"rl"` synced from bridge), keeping `combat.lua` 100% intact for side-by-side comparison until live RL acceptance passes. Add `"combat_rl"` to `adapter.capabilities` and expose `observation.combat_rl` status/receipt. |

### 4.2 Exact Changes Required in `src/` (`tools.mjs`, `bridge.mjs`, `survival.mjs`, `tasks.mjs`)

1. **`src/tools.mjs`:**
   - **Add `dst_combat_mode`:**
     - Schema: `{ active: boolean, mode?: 'engage_target'|'clear_hostiles'|'defend_only'|'evade_and_escape', target_ids?: entity[], flee_bearing?: {x,z}|number, heal_allowed?: boolean (default true), allow_panflute?: boolean (default true), allow_incombat_craft?: boolean (default true), preserve_backpack?: boolean (default true), timeout_seconds?: number (default 180), port?: number (default 8769), hz?: number (default 10), expected_session?: string }`.
     - Validates Lag Comp OFF (`movement_prediction !== true`), living `in_game` session, and valid `target_ids` (non-empty for `engage_target`, excluding `minotaur` which stays on `dst_rl_policy` port `8767`).
   - **Update `dst_attack`:**
     - Add optional `backend?: 'auto' | 'rl' | 'legacy'` (default `'auto'`). When `backend === 'rl'` (and target is not `minotaur`), routes through `combat_rl` (`engage_target`, `target_ids: [target_id]`) and returns a backward-compatible action receipt (`killed`, `confirmed_kills`, `health_before`, `health_after`, `outcome`, `steps`).
2. **`src/bridge.mjs`:**
   - Add `this.combatMode` state (`active`, `mode`, `target_ids`, `flee_bearing`, flags, `url: 'http://127.0.0.1:8769/act'`, `hz: 10`, `session`, `activation_id`, `backend: 'legacy'|'rl'`, `ambush_armed`) + `setCombatMode(...)` + `disarmCombatMode(reason)`.
   - Sync `combat_mode` on every `/exchange` response; disarm cleanly on `dst_stop`, session reset, ghost/death, or client manual-takeover revocation (`observation.combat_rl.revoked_activation_id`).
   - Update `localSuspended()` and `reconcileLocal()` to recognize `observation.combat_rl?.encounter?.active === true`: pause active task/work deadlines across RL combat encounters and temporary bridge disconnects so transport loss **never** abandons a client-owned encounter!
   - Expose `combat_rl` state and terminal handoff receipt on `bridge.snapshot()` and `bridge.trace()`.
3. **`src/survival.mjs` & `src/tasks.mjs`:**
   - **MCP Strategic → RL Tactical Handoff (`survival.mjs`):**
     - When `combat_backend === 'rl'`, expand `engage(target)` and blocking-mob clearance beyond the old narrow `manageableMobs` allowlist to cover the full 26+ mob roster (respecting `mob_policy` `ignore`/`safe`/`hostile` overrides and keeping `minotaur` separate).
     - Stop pre-micromanaging mid-fight lantern drops / torch tosses / slurper detachment / Pan Flute inside `survival.mjs` when handing off to `combat_rl`: instead emit goal-conditioned mode choices:
       - Hunting meat/silk/glands or clearing a named blocker → `engage_target` (`target_ids`).
       - Clearing a multi-mob ambush or hound wave / spider group → `clear_hostiles`.
       - Reactive local ambush during travel/work → `defend_only` (also armed automatically on the client!).
       - Strategic retreat / escaping an unfavored mob (`combatEscape`, `emergency_retreat`, `goal.type === 'retreat'`) → `evade_and_escape` with `flee_bearing` computed from `retreatExits()` / witnessed map graph.
   - **Post-Combat Handoff Reconciliation (`tasks.mjs`):**
     - Upon `observation.combat_rl.last_receipt` transitioning an encounter to finished, ingest `displaced_backpack_id` into `job.memory.parked_backpack`, `ground_lantern_id` / `ground_torch_ids` into `job.memory.placed_lights`, and `confirmed_kills` into survival memory so the very next `planSurvival()` step immediately recovers dropped gear/light and loots drops (`pigskin`, `meat`, `nightmarefuel`, `silk`) before resuming the interrupted task!

---

## 5. Clean-Room Verification & Acceptance Checklist

1. **Zero Klei Source Audit:** Zero verbatim Klei Lua code blocks in `docs/`, `sim/`, `src/`, or `mod/`; all constants cite internal `scripts.zip` `file:line` only.
2. **Schema Lock Parity:** Rust `COMBAT_OBS_SCHEMA_HASH` (`836` floats) and Python `CombatObsTracker` verified bit-for-bit identical in unit tests (including `proj > 0` obstacle-hug, `build_pre`/`build_loop` busy mask, `quickeat` vs `eat` timers, `slurper` instant `UNEQUIP`, multi-armor `50/50` split, and Pan Flute immunity mask).
3. **Live Side-by-Side Comparison Gate:** Run controlled trials (`scripts/combat-trial.mjs`) + ordinary survival runs with Lag Compensation OFF (`150–220 ms` RTT), `combat.lua` untouched for direct A/B comparison; delete `mod/scripts/dst_mcp/combat.lua` only after RL combat passes repeatable low-damage wins and clean MCP handoffs across the full roster.
