# DST Native RL v1 Specification (`dst_native_v1`)

**Status:** Locked **v1.2** contract (`TargetMobs` + per-entity `is_designated_target` + `has_torch_toss` Wilson skill input & native point-targeted `TOSS`, replacing v1.1 across simulators, trainers, and live Steam MCP clients)
**Target Game Build:** Don't Starve Together Build `768999` (30 Hz authoritative simulation)
**Schema Identifier:** `NATIVE_V1_SCHEMA_VERSION = "dst_native_v1.2"` (`DstPoolObsSpec.schema_version = 3`)

---

## 1. Design Principles & Core Invariants

`dst_native_v1` retires all scenario-specific hardcoded action vocabularies (`combat_v2` 44 verbs, `ag_v2` 18 verbs) and hardcoded item/food/mob whitelists (`COMBAT_QUICK_HEALS`, `COMBAT_MEAT_HEALS`, `COMBAT_GLOW_FOODS`, `SPECIES_NAME_TO_ID`, fixed per-item inventory counters). Every observation, hash identifier, legal action mask, and outgoing RPC maps directly onto native Don't Starve Together Build `768999` client semantics:

1. **Zero-Cheat Client Parity (`ZeroCheatView`)**:
   - Entities are strictly limited to client-replicated, visible (`entity:IsVisible()`), unparented (`entity:GetParent() == nil`), non-limbo, non-`CLASSIFIED`, non-`NOCLICK`, non-`FX`, non-`DECOR` world entities within a common **`34.0u` 3D Euclidean sphere evaluated in `f64`** (`DEFAULT_ENTITY_OBS_RANGE = 34.0`, promoting coordinates to `f64` before subtraction: `(ex - px)^2 + (ey - py)^2 + (ez - pz)^2 <= 1156.0`, matching native `TheSim:FindEntities(px, py, pz, 34.0, ...)` across live client, Rust bridge, and `SimPool`) that satisfy Build `768999`'s exact client visibility predicate (`CanEntitySeePoint` & `CanEntitySeeInDark` in `simutil.lua:502-549`, `EntityScript:GetDistanceSqToPoint` in `entityscript.lua:1443-1450`, `playervision.lua:135-145,229-244`, `tuning.lua:105` `DARK_CUTOFF = 0`, `NATIVE_V1_LIGHT_CUTOFF = 0.0`): returns `false` if `inked` (`inkable.inked`); returns `false` if in sandstorm/moonstorm without storm-vision goggles (`in_storm_without_vision`) and **horizontal XZ `f64`** `(ex - px)^2 + (ez - pz)^2 >= 25.0` (`>= 5.0u`, Build `768999` `tuning.lua:3341` `SANDSTORM_VISION_RANGE_SQ = 25`, matching `math2d.DistSq(x, z, x1, z1)` so e.g. elevated `(4, 3, 0)` has `XZ^2 = 16 < 25` and remains visible); otherwise visible iff `has_nightvision || light_at_point > 0.0` — **zero** unconditional `is_ghost` dark sight and **zero** unconditional dark proximity exception! `has_nightvision` follows `CanEntitySeeInDark`: `playervision:HasNightVision()` (capturing both `molehat` and forced nightvision buffs such as `ancienttree_fruits`) when `components.playervision` is present, falling back to `HasTag("canseeindark")` or `inventory:EquipHasTag("nightvision")` only when `playervision` is absent.
   - **Distinct `LightWatcher` darkness hysteresis & vision radius parity:** While `0.0` (`DARK_CUTOFF`) governs `CanEntitySeePoint` and `light8`, actor illumination (`self_obs[25]` `in_light`), continuous darkness (`self_obs[28]` `darkness_ticks`), and Charlie scheduling follow Build `768999` `LightWatcher` hysteresis (`<= 0.05` enter dark, `>= 0.075` enter light, `player_common.lua:2447-2449`). `self_obs[27]` (`vis_radius / 20`) uses one shared calculation across bridge, pool, and live client: `0.0` when `inked`, else `base = 34.0` if `has_nightvision` else `(light_val.clamp(0, 2) * 10.0).max(4.0)` if `in_light` else `0.0`, capped to `<= 5.0` (`SANDSTORM_VISION_RANGE_SQ.sqrt()`) when `in_storm_without_vision`.
   - **Replicated quantization parity:** Player vitals match Build `768999` `player_classified` integer buckets (`ceil` clamped `0..=65535` for hp/maxhp/hunger/maxhunger/sanity/maxsanity/moisture/maxmoisture; rounded integer degrees for temperature), carried-item condition `pct` matches `inventoryitem_classified` buckets (`percentused` quantized to 100 buckets `[0..=100]/100`; `perish` quantized to 62 buckets `[0..=62]/62`) **before** feature encoding and before `ADDFUEL`/`ADDWETFUEL` `pct < 1.0` mask evaluation, and perishable weapon damage (e.g. `hambat`) is computed from client-observable base damage and the quantized 62-bucket `slot.pct` (never exact server perish).
   - **Never exposed to the actor:** hidden mob HP, hidden mob max HP, mob attack cooldowns, server brain state, chase timers, PRNG state, unrevealed map tiles, hidden container contents, unquantized sub-bucket vitals/condition/damage, unresolved internal animation hashes (`ent_anim_hash` is `0` whenever no resolved animation name exists), or unreplicated ground-entity `fuel_pct` (`percentused` is only replicated on carried `inventoryitem_classified`, never on ground structures/items; ground `light_radius` and replicated `<FUELTYPE>_fueled` tags are the honest client signals).
   - `is_aggroed` (`replica.combat:GetTarget() == ThePlayer`) IS strictly client-legal on Build `768999` (backed by the replicated `net_entity "combat._target"` netvar in `combat_replica.lua`).
   - Map exploration and POI queries remain strictly fog-gated (`MapExplorer` / `CanSeePointOnMiniMap` + witnessed-POI memory).
2. **Engine-Native Item & Entity Properties (Zero Hardcoded Whitelists)**:
   - Inventory slots expose generic DST component properties (`edible`, `healer`, `equippable`, `weapon`, `armor`, `tool`, `fueled`, `fuel`, `light`, `stackable`, `finiteuses`/`perishable`, `nightvision` tag) plus their `u32` Klei hash (`_G.hash(prefab)` / `dst_core::klei_hash`).
   - Entity slot selection uses a 2-tier engine-native priority sort (never prefab name whitelists) so decorative clutter (e.g., 40+ Ruins ferns) can never evict threats, lights, hazards, or fuelable objects from the 32-entity attention pool.
3. **GUID-Addressed Native RPCs & Lag Compensation OFF**:
   - Every policy action translates strictly to native Wilson client RPCs (`DirectWalking`, `StopWalking`, `LeftClick`, `RightClick`, `UseItemFromInvTile`, `DropItemFromInvTile`, `ControllerUseItemOnItemFromInvTile`, `ControllerUseItemOnSceneFromInvTile`, `MakeRecipeFromMenu`).
   - Zero `EvalLua` or prefab-name-guessing hacks: slot pointers resolve to exact entity/item GUIDs (or recipe names).
   - Instant inventory swaps (`INV_EQUIP`, `INV_DROP`) and buffered actions (`INV_USE`, `WORLD_*`, `INV_APPLY_*`, `CRAFT`) are distinct verbs so PPO `move_active` gating is 100% exact by verb ID alone.
   - Simulation runs at **30 Hz** (`dt = 1/30 s`), default policy decision cadence is **15 Hz** (`ticks_per_step = 2`), and **Lag Compensation is OFF** (modeled in training via `RpcDelayQueue` + `ObsDelayRing` on real simulation ticks).
4. **Cross-Language Bit-Exact Hash IDs (`klei_hash`)**:
   - All `u32` IDs in `ids[120]` use Klei's 32-bit ASCII-lowercase SDBM hash:
     ```text
     h = 0 (uint32)
     for byte b in ascii_lowercase(s):
         h = (b + (h << 6) + (h << 16) - h) mod 2^32
     ```
   - Empty slots always emit `0`. Rust (`dst_core::klei_hash`), live DST Lua (`_G.hash`), and Python trainers compute identical `u32` values without any shared vocabulary table.

---

## 2. Action Space (`NativeAction`)

Every policy step emits a packed 4-byte `#[repr(C)]` struct:

```c
typedef struct NativeAction {
    uint8_t move_dir;  // 0..8  (NATIVE_V1_MOVE_ACTIONS = 9)
    uint8_t verb;      // 0..8  (NATIVE_V1_VERB_ACTIONS = 9)
    uint8_t arg1;      // slot index (verb-dependent; 0 when unused)
    uint8_t arg2;      // second slot index (verbs 6 & 7 only; 0 when unused)
} NativeAction;
```

### 2.1 Movement Direction (`move_dir`, `0..=8`)

| `move_dir` | Compass | Unit Vector `(dx, dz)` | Angle (rad) |
|---:|---|---|---|
| `0` | `STOP` | `(0.0, 0.0)` | — (`RPC.StopWalking`) |
| `1` | `E` | `(1.0, 0.0)` | `0` |
| `2` | `NE` | `(0.70710677, 0.70710677)` | `pi / 4` |
| `3` | `N` | `(0.0, 1.0)` | `pi / 2` |
| `4` | `NW` | `(-0.70710677, 0.70710677)` | `3 * pi / 4` |
| `5` | `W` | `(-1.0, 0.0)` | `pi` |
| `6` | `SW` | `(-0.70710677, -0.70710677)` | `5 * pi / 4` |
| `7` | `S` | `(0.0, -1.0)` | `3 * pi / 2` |
| `8` | `SE` | `(0.70710677, -0.70710677)` | `7 * pi / 4` |

Formula for `move_dir` in `1..=8`: `angle = (move_dir - 1) * (pi / 4)`, `dx = cos(angle)`, `dz = sin(angle)` (satisfies DST `DirectWalking` unit-circle check `dx^2 + dz^2 < 1.01`).

### 2.2 Verb Enum (`NativeVerb`, `0..=8`)

| `verb` | `NativeVerb` Variant | Execution Class | Arguments | Target Client RPC | Typical Native `ACTIONS.*` |
|---:|---|---|---|---|---|
| `0` | `None` | **Instant (move active)** | — | `DirectWalking` / `StopWalking` | — (locomotion only) |
| `1` | `WorldPrimary` | Buffered (move inactive) | `arg1 = ent_slot` (`0..32`) | `LeftClick { action, x, z, target: ent.guid }` | `ATTACK`, `PICKUP`, `PICK`, `HARVEST`, `CHOP`, `MINE`, `OPEN`, `RUMMAGE` |
| `2` | `WorldSecondary` | Buffered (move inactive) | `arg1 = ent_slot` (`0..32`) | `RightClick { action, x, z, target: ent.guid }` | `HAMMER`, `DIG`, `ACTIVATE`, `TURNON`, `TURNOFF` (masked `0` if none or identical to primary) |
| `3` | `InvEquip` | **Instant (move active)** | `arg1 = inv_slot` (`0..32`) | `UseItemFromInvTile { action, item_guid }` | `EQUIP`, `UNEQUIP` |
| `4` | `InvUse` | Buffered (move inactive) | `arg1 = inv_slot` (`0..32`) | `UseItemFromInvTile { action, item_guid }` *(or `RightClick { action: "TOSS", x, z, target: None }` for equipped torch `TOSS` on slot `0`)* | `EAT`, `HEAL`, `PLAY`, `READ`, `CASTSPELL`, `TURNON`, `TURNOFF`, `TOSS` (slot `0` equipped lit torch with `wilson_torch_7`) |
| `5` | `InvDrop` | **Instant (move active)** | `arg1 = inv_slot` (`0..32`) | `DropItemFromInvTile { item_guid, single: true }` | Drops 1 item from held or equipped slot |
| `6` | `InvApplyInv` | Buffered (move inactive) | `arg1 = src_inv_slot` (`0..32`), `arg2 = dst_inv_slot` (`0..32`) | `ControllerUseItemOnItemFromInvTile { action, dst_guid, src_guid }` | Strictly `ADDFUEL`, `ADDWETFUEL`, `REPAIR`, `SEW` (`src != dst`; held-to-held `COMBINESTACK` is omitted because DST's client action requires an unheld target) |
| `7` | `InvApplyWorld` | Buffered (move inactive) | `arg1 = src_inv_slot` (`0..32`), `arg2 = dst_ent_slot` (`0..32`) | `ControllerUseItemOnSceneFromInvTile { action, src_guid, target_guid }` | Strictly `ADDFUEL`, `ADDWETFUEL`, `COOK`, `GIVE`, `STORE`, `DEPLOY`, `REPAIR`, `SEW` |
| `8` | `Craft` | Buffered (move inactive) | `arg1 = rec_slot` (`0..24`) | `MakeRecipeFromMenu { recipe: rec.name }` | Any menu-craftable (`rec.placer == nil`) known or prototypeable buildable recipe in `rec_obs[0..24]` |

> **Argument ordering note for `ControllerUseItemOn*` (native DST `networkclientrpc.lua` parity):**
> - `ControllerUseItemOnItemFromInvTile(action_code, dst_item, src_active_item)` passes the **destination** item (`arg2`) first and the **source/consumable** item (`arg1`) second (e.g. `ADDFUEL(lantern, lightbulb)`).
> - `ControllerUseItemOnSceneFromInvTile(action_code, src_item, target_world_ent)` passes the **source** inventory item (`arg1`) first and the **world target** entity (`arg2`) second (e.g. `ADDFUEL(lightbulb, ground_lantern)` or `COOK(carrot, firepit)`).

> **Strict unused-byte rule:** Unused argument bytes MUST be `0`: `verb == 0 (NONE)` MUST have `arg1 == 0 && arg2 == 0`; 1-argument verbs (`1, 2, 3, 4, 5, 8`) MUST have `arg2 == 0`. Nonzero unused bytes are rejected atomically (`RlError::InvalidArg` / `-1` in `dst_pool_step`).

### 2.3 Move-vs-Verb Interaction Rule

DST's `DirectWalking` RPC immediately interrupts buffered locomotion/stategraph actions (`LeftClick`, `RightClick`, `EAT`, `ADDFUEL`, `CRAFT`, etc.). Separating `InvEquip` (`3`) from `InvUse` (`4`) makes move eligibility a pure function of `verb` with **zero ambiguity** in both `translate_native_action` and PPO policy training:

| Verb IDs | Move RPC Emitted? | Action RPC Emitted? | Notes |
|---|---|---|---|
| `0 = NONE` | **Yes** (`DirectWalking` or `StopWalking`) | No | Pure movement / stop |
| `3 = INV_EQUIP`, `5 = INV_DROP` | **Yes** (move emitted first) | **Yes** (`UseItemFromInvTile` / `DropItemFromInvTile`) | Instant inventory swap/drop; executes cleanly while walking |
| `1 = WORLD_PRIMARY`, `2 = WORLD_SECONDARY`, `4 = INV_USE`, `6 = INV_APPLY_INV`, `7 = INV_APPLY_WORLD`, `8 = CRAFT` | **No** (`move_dir` ignored on this tick; live client sends `StopWalking` only if previously walking) | **Yes** (buffered-action RPC only) | Prevents `DirectWalking` from canceling the buffered action |

Every submitted `NativeAction` MUST satisfy the legal action mask `masks` (Section 3.5). Illegal verbs, out-of-range slots, or masked-`0` pairs fail fast (`RlError::InvalidArg` in Rust; rejected with error in live server).

---

## 3. Exact Observation, Hash ID & Legal Mask Tensors

### 3.1 Top-Level Constants

| Constant | Value | Dtype | Meaning |
|---|---:|---|---|
| `NATIVE_V1_SCHEMA_VERSION` | `"dst_native_v1.2"` | `&str` | Canonical schema identifier (`DstPoolObsSpec.schema_version = 3`) |
| `NATIVE_V1_MOVE_ACTIONS` | `9` | `u8` | `0=STOP`, `1..=8` 8-way compass |
| `NATIVE_V1_VERB_ACTIONS` | `9` | `u8` | `NativeVerb` `0..=8` |
| `NATIVE_V1_SELF_DIM` | `75` | `f32` | Player + world + `task_mode[9]` (5 modes + waypoint) + `has_torch_toss` (`1`) + 20u `clr8`/`light8`/`web8` |
| `NATIVE_V1_RAY_RANGE` | `20.0` | `f32` | Directional ray horizon (`clr8`, `light8`, `web8`) |
| `NATIVE_V1_MAX_INV_SLOTS` | `32` | — | `3` equip + `15` main + `14` overflow |
| `NATIVE_V1_INV_FEAT_DIM` | `32` | `f32` | Engine-derived per-slot inventory features |
| `NATIVE_V1_MAX_ENT_SLOTS` | `32` | — | 2-tier priority-sorted client-visible replicated entities |
| `NATIVE_V1_ENT_FEAT_DIM` | `33` | `f32` | Engine-derived per-entity client features (`0..32`) + `is_designated_target` (`32`) |
| `NATIVE_V1_MAX_REC_SLOTS` | `24` | — | Buildable-first dynamic recipes |
| `NATIVE_V1_REC_FEAT_DIM` | `8` | `f32` | Per-recipe features |
| **`NATIVE_V1_FLAT_OBS_DIM`** | **`2347`** | `f32` | `75 + 32*32 + 32*33 + 24*8` |
| **`NATIVE_V1_FLAT_ID_DIM`** | **`120`** | `u32` | `32 + 32 + 32 + 24` Klei SDBM hash IDs |
| **`NATIVE_V1_FLAT_MASK_DIM`** | **`2250`** | `u8` | Strictly `0` or `1` across all hierarchical masks |

All `f32` values MUST be finite (no `NaN` or `±Inf`). Unused/empty slots MUST be zero-filled in both `obs` and `ids`.

### 3.2 Shared Enum Normalizations

| Enum | Encoding | Exact Values |
|---|---|---|
| `FuelTypeKind` | Scalar `f32` (`fuel_type_norm`, `accepts_fuel_type_norm`) — **feature encoding only** *(legality uses exact replicated `<FUELTYPE>_fueled` tags & wet-fuel rules)* | `0.00 = None`, `0.25 = Burnable`, `0.50 = Cave`, `0.75 = Nightmare`, `1.00 = Other` |
| `EquipSlotKind` | Scalar `f32` (`equip_slot_norm`) | `0.00 = None`, `0.25 = Hands`, `0.50 = Head`, `0.75 = Body`, `1.00 = Other` |
| `PrimaryActionKind` | Scalar `f32` (`primary_action_kind_norm`) | `0.0 = None`, `0.2 = Attack`, `0.4 = Pickup`, `0.6 = PickOrHarvest`, `0.8 = Work`, `1.0 = Other` |
| `FoodTypeKind` | 4-bit one-hot (`inv_obs[9..13]`) | `None` = `[0,0,0,0]`, `Veggie` = `[1,0,0,0]`, `Meat` = `[0,1,0,0]`, `Goodies` = `[0,0,1,0]`, `Other` = `[0,0,0,1]` |
| `InvSlotKind` | 5-bit one-hot (`inv_obs[1..6]`) | `Hands`, `Head`, `Body`, `Main`, `Overflow` |
| `TaskMode` | 5-bit one-hot (`self_obs[41..46]`) | `0 = FightClear`, `1 = DefendOnly` (StandGround), `2 = EvadeEscape` (Evade), `3 = ForageSurvive`, `4 = TargetMobs` (surgical target list via `ent_obs[..., 32]`) |
| `tool_mask_norm` | Normalized bitmask `f32` (`inv_obs[25]`) | `(tool_mask as f32) / 31.0` where bits are `CHOP=1`, `MINE=2`, `DIG=4`, `HAMMER=8`, `NET=16` |
| Season one-hot | 4-bit one-hot (`self_obs[36..40]`) | `season_index`: `0=autumn`, `1=winter`, `2=spring`, `3=summer` |

### 3.3 Flat Observation Tensor `obs[2347]` (`f32`)

#### Block A — `self_obs[75]` at `obs[0..75]`

| Local Idx | Count | Group | Exact Features & Formulas |
|---:|---:|---|---|
| `0..5` | 5 | Ego kinematics | `vx / 10`, `vz / 10`, `cos(rot_rad)`, `sin(rot_rad)`, `hypot(vx, vz) / 10` |
| `5..13` | 8 | Client-visible vitals | `hp / hp_max`, `hp_max / 300`, `hunger / hunger_max`, `sanity / sanity_max`, `wet_pct` (`0..1`), `(temperature - 25) / 50`, `alive` (`0/1`), `is_ghost` (`0/1`) |
| `13..25` | 12 | State & inventory capacity | `moving`, `busy` (`14`, stategraph/entity `busy` tag only — NOT pending classified inventory/builder ops, which gate crafting separately), `attacking`, `electrocuted`, `frozen`, `on_web`, `on_road`, `fire_dmg`, `has_active_item`, `free_main_slots / 15`, `free_overflow_slots / 14`, `has_overflow_container` |
| `25..30` | 5 | Lighting, Charlie & nightvision | `in_light` (`25`, `LightWatcher` hysteresis `<= 0.05` dark / `>= 0.075` light), `light_val.clamp(0, 2) / 2` (`26`), `vis_radius / 20` (`27`, `0.0` if `inked`, else `min(base, 5.0)` if `in_storm_without_vision` else `base`, where `base = 34.0` if `has_nightvision` else `(light_val.clamp(0, 2) * 10).max(4.0)` if `in_light` else `0.0`), `min(darkness_ticks, 30) / 30` (`28`, `LightWatcher`-gated continuous darkness counter, separate from Charlie strike reset), `has_nightvision` (`29`, Build `768999` `CanEntitySeeInDark`: `playervision:HasNightVision()` when present — including `molehat` and forced buffs like `ancienttree_fruits` — else fallback `HasTag("canseeindark")` or `inventory:EquipHasTag("nightvision")`; never unconditional `is_ghost`) |
| `30..41` | 11 | World clock, season & weather | `is_day` (`30`), `is_dusk` (`31`), `is_night` (`32`), `time_in_phase` (`33`, `0..1`), `min(cycles / 100, 2)` (`34`), `is_caves` (`35`), `season_autumn` (`36`), `season_winter` (`37`), `season_spring` (`38`), `season_summer` (`39`), `is_raining` (`40`) |
| `41..50` | 9 | `task_mode[9]` conditioning | `mode_fight_clear` (`41`), `mode_defend_only` (`42`, StandGround), `mode_evade_escape` (`43`, Evade), `mode_forage_survive` (`44`), `mode_target_mobs` (`45`, surgical kill list), `waypoint_active` (`46`), `((wx - px) / 32).clamp(-2, 2)` (`47`), `((wz - pz) / 32).clamp(-2, 2)` (`48`), `(wdist / 32).clamp(0, 2)` (`49`) *(last 3 are `0` when `waypoint_active == 0`)* |
| `50` | 1 | Skill capability | `has_torch_toss` (`50`, `1.0` iff `skilltreeupdater:IsActivated("wilson_torch_7")` is active on Wilson, else `0.0`) |
| `51..59` | 8 | `clr8[0..8]` (`20.0u`) | 8-ray passable/obstacle clearance along compass rays `E, NE, N, NW, W, SW, S, SE`: **40 samples** at `s = 0.5, 1.0, ..., 20.0u` (`step = 0.5u`), testing `IsPassableAtPoint` and visible obstacle circles with radius `max(phys_radius, 0.5)` (no `+0.5` inflation); returns `dist_clear / 20.0` (`[0, 1]`) |
| `59..67` | 8 | `light8[0..8]` (`20.0u`) | 8-ray distance-weighted lit fraction along each `20.0u` compass ray: **20 samples** at `s = 1.0, 2.0, ..., 20.0u` (`step = 1.0u`) with weights `w_s = 1 / (1 + 0.1 * s)` and unified predicate `is_lit(pt) = !inked && (has_nightvision || light_at_point(pt) > 0.0)` (no unconditional `is_ghost` override), strictly `[0, 1]` |
| `67..75` | 8 | `web8[0..8]` (`20.0u`) | 8-ray normalized clearance: returns `0.0` immediately if player stands on `GroundCreep` or within a visible `is_hazard_or_web` `effect_radius` at `s = 0.0`; otherwise **40 samples** at `s = 0.5, 1.0, ..., 20.0u` (`step = 0.5u`), returning `dist_clear / 20.0` (`[0, 1]`) |

#### Block B — `inv_obs[32, 32]` at `obs[75..1099]`

Fixed deterministic slot assignment (`slot_index = 0..32`, row offset `75 + slot * 32`):
- `slot 0`: `EQUIPSLOTS.HANDS`
- `slot 1`: `EQUIPSLOTS.HEAD`
- `slot 2`: `EQUIPSLOTS.BODY`
- `slots 3..18`: main inventory tiles `1..=15` (`inv:GetItems()[1..=15]`)
- `slots 18..32`: overflow container tiles `1..=14` (`inv:GetOverflowContainer():GetItems()[1..=14]`, e.g., backpack / piggyback / krampus sack)

| Local Idx | Count | Features | Formula / Domain |
|---:|---:|---|---|
| `0..6` | 6 | Slot occupancy & kind | `occupied`, `slot_is_hands`, `slot_is_head`, `slot_is_body`, `slot_is_main`, `slot_is_overflow` |
| `6..8` | 2 | Stack & condition | `stack_norm = (count / max(max_stack, 1)).clamp(0, 1)`, `pct` (`0..1`, durability/fuel/perish; `1.0` if non-degrading) |
| `8..19` | 11 | Edible & healer properties | `is_edible`, `food_is_veggie`, `food_is_meat`, `food_is_goodies`, `food_is_other`, `is_meat_aggro` (triggers Bunnyman aggro), `is_fast_eat` (`quickeat`), `(eat_hp / 50).clamp(-2, 2)`, `(eat_hunger / 100).clamp(-1, 2)`, `(eat_sanity / 50).clamp(-2, 2)`, `(healer_hp / 50).clamp(0, 2)` |
| `19..26` | 7 | Equipment, weapon, armor, tool | `is_equippable`, `equip_slot_norm`, `(weapon_dmg / 100).clamp(0, 2)`, `(weapon_range / 10).clamp(0, 2)`, `armor_absorb` (`0..1`), `(speed_mult - 1.0).clamp(-1, 1)`, `tool_mask_norm` |
| `26..32` | 6 | Light, fuel & nightvision | `light_active` (`26`), `(light_radius / 10).clamp(0, 2)` (`27`), `fuel_type_norm` (`28`), `(fuel_value / 180).clamp(0, 2)` (`29`), `accepts_fuel_type_norm` (`30`), `has_nightvision` (`31`, `1` if item carries `nightvision` tag, e.g. `molehat`) |

#### Block C — `ent_obs[32, 33]` at `obs[1099..2155]`

Contains up to 32 strictly client-visible replicated world entities within a common **`34.0u` 3D Euclidean sphere evaluated in `f64`** (`DEFAULT_ENTITY_OBS_RANGE = 34.0`, promoting coordinates to `f64` before subtraction: `(ex - px)^2 + (ey - py)^2 + (ez - pz)^2 <= 1156.0`, matching `TheSim:FindEntities(px, py, pz, 34.0, ...)` across live client, Rust bridge, and `SimPool`), excluding the local player, `!has_network`, `!entity:IsVisible()`, parented entities (`entity:GetParent() ~= nil`), tags `INLIMBO`, `CLASSIFIED`, `NOCLICK`, `FX`, `DECOR`, and any point failing Build `768999` `CanEntitySeePoint` (`!inked && (!in_storm_without_vision || dist_sq_xz_f64 < 25.0) && (has_nightvision || light_at_point > 0.0)` where `dist_sq_xz_f64 = (ex - px)^2 + (ez - pz)^2` in `f64` per `entityscript.lua:1443-1450` — **no** unconditional `is_ghost` dark sight and **no** 2u dark proximity exception). Row offset `1099 + slot * 33`.

**2-Tier Engine-Native Entity Priority Sort & Deterministic Overflow-Correction Selector (Zero Prefab Whitelists):**
1. **Tier 0 (tactical/interactive priority):** Any entity satisfying `is_designated_target || has_combat || is_hostile || is_aggroed || is_monster || is_epic || light_radius > 0.0 || is_hazard_or_web || is_inventoryitem || accepts_fuel_type != None || !accepts_fuel_tags.is_empty() || is_cooker_or_fire`, sorted by ascending 3D Euclidean distance (`f64`), tie-broken by ascending `GUID` (`u32`).
2. **Tier 1 (environmental/resource filler):** All remaining client-visible replicated entities (`is_pickable`, `is_workable`, `is_structure`, decorative clutter such as Ruins ferns, `charge_barrier` obstacles, etc.), sorted by ascending 3D Euclidean distance (`f64`), tie-broken by ascending `GUID` (`u32`).
3. **Deterministic Overflow-Correction Selector (`ZeroCheatView::select_entity_slots`, applied whenever `candidates.len() > 32`):**
   - **Legacy preservation fast path:** When `candidates.len() <= 32`, returns `0..len` untouched. When `candidates.len() > 32` and no eligible outsider at index `>= 32` needs rescue (or no legal victim exists in `0..32`), returns `0..32` bit-for-bit identically to legacy truncation.
   - **Strictly client-replicated inputs (NO prefab whitelists, NO server-only state):** Uses ONLY existing replicated `ClientEntitySnap` fields plus two Build `768999` client-replicated selection tags (`ent:HasTag("charge_barrier")` and `ent:HasTag("_inventoryitem")` — never appended to actor feature tensors).
   - **Exact 4-level precedence contract:**
     1. **Protected baseline (`is_non_barrier_protected`):** Live designated targets (`is_designated_target && !is_dead_or_corpse`), live epics (`is_epic && !is_dead_or_corpse`), live combatants/hostiles/aggroed/monsters (`!is_dead_or_corpse && (has_combat || is_hostile || is_aggroed || is_monster)`), active hazards/webs (`is_hazard_or_web`), and active lights (`light_radius > 0.0`) in `0..32` are NEVER evicted.
     2. **Higher-priority rescue (`out_designated`, then `out_epic`):** Rescues live designated targets, then live epics from indices `>= 32`, evicting baseline `0..32` victims farthest-first in strict order:
        - **Pass 1 (duplicate landed pickups):** Landed non-hazardous, non-light pickupables (`is_inventoryitem && !is_hazard_or_web && light_radius <= 0.0 && !is_designated_target && !has_combat && !is_charge_barrier && !is_protected`) grouped by `prefab_hash`, keeping each prefab's nearest representative and evicting duplicates farthest-first.
        - **Pass 2a (unique landed pickups):** Farthest remaining landed non-hazardous, non-light pickupables.
        - **Pass 2b (unprotected Tier-1 decorative filler):** Farthest Tier-1 entities that are not protected, NOT tagged `_inventoryitem` (protecting airborne falling debris where `is_inventoryitem == false` while `ent:HasTag("_inventoryitem") == true`), and not `is_inventoryitem`/`is_obstacle`/`is_structure`/`is_container`/combat/hostile/monster/epic/player.
        - **Pass 2c (excess `> 8` unprotected baseline barriers):** Rebalanceable baseline `charge_barrier`s (`is_charge_barrier && !is_non_barrier_protected`) ONLY while `cur_est + cur_trans > 8`, popping from whichever barrier category exceeds its target (or farthest overall if both exceed, falling back to the farthest rebalanceable barrier if the over-target category contains only protected barriers) so total barriers drop toward `8` rather than starving a live designated target or live epic.
     3. **Active hazards (`out_hazard_only`):** Non-barrier `is_hazard_or_web` outsiders rescue against **Pass 1 duplicate landed pickups only** (never evicting unique pickups, Tier-1 filler, or baseline barriers).
     4. **`charge_barrier` 4+4 rescue & rebalancing:** Partition `charge_barrier` entities into **established** (`phys_radius >= 1.5`) and **transient** (`phys_radius < 1.5`) with a transferable **`4 + 4 = 8`** budget (unused reservation in one category transfers to the other up to `8` total; hazard-tagged `charge_barrier` outsiders classify here rather than `out_hazard_only` so they never exceed the `8`-barrier budget):
        - **Net expansion ceiling (`8`):** Evicting Pass 1/Pass 2a/Pass 2b pickups or fillers to add net new `charge_barrier` slots happens ONLY while `cur_est + cur_trans < 8`.
        - **Legacy `>= 8` baseline preservation & 1-for-1 rebalancing:** Baseline `charge_barrier` entities above `8` are NEVER evicted merely to admit ordinary non-rescue outsiders (e.g., ferns). When baseline already has `>= 8` barriers and is imbalanced across established vs transient, deficit barrier outsiders swap 1-for-1 against farthest rebalanceable baseline barriers in the overrepresented category (without dropping the overrepresented category below its target `trans_target`/`est_target`, and never increasing total barriers above `max(8, initial_barriers_after_higher_priority_rescues)`).
   - **Ascending order invariant:** Final selected candidate indices are re-sorted strictly ascending (`selected.sort_unstable()`), preserving `(tier, dist_3d_f64, guid)` order and 1:1 alignment with auxiliary per-entity metadata (`ent_guids`, `ent_aux`).
   - **Compact deterministic overflow parity example (40 sorted candidates -> 32 selected indices):**
     - Sorted input indices `0..40`:
       - `0..25`: 25 duplicate landed `rocks` (`tier=0`, `is_inventoryitem=true`, `dist=1..25u`)
       - `25..32`: 7 unique landed pickups (`tier=0`, `is_inventoryitem=true`, distinct `prefab_hash`, `dist=26..32u`)
       - `32`: 1 live `epic` (`tier=0`, `is_epic=true`, `dist=33u`)
       - `33`: 1 airborne falling rock (`tier=1`, `is_inventoryitem=false`, `has_inventoryitem_tag=true`, `dist=2u`)
       - `34..37`: 3 transient `charge_barrier`s (`tier=1`, `phys_radius=1.0`, `dist=5, 6, 7u`)
       - `37..39`: 2 established `charge_barrier`s (`tier=1`, `phys_radius=2.35`, `dist=10, 14u`)
       - `39`: 1 ordinary Tier-1 fern (`tier=1`, `is_pickable=true`, `dist=15u`)
     - Execution: Pass 1 duplicates are `1..=24` (retaining nearest rock `0`). Step 2 rescues live `epic` `32` (evicting `24`); Step 4 rescues all 5 `charge_barrier`s `34..=38` within the `8`-barrier budget (evicting `23, 22, 21, 20, 19`); airborne rock `33`, fern `39`, nearest rock `0`, and all 7 unique pickups `25..=31` stay untouched.
     - Selected 32 indices (ascending): `[0..=18, 25..=31, 32, 34, 35, 36, 37, 38]`.

| Local Idx | Count | Features | Formula / Domain |
|---:|---:|---|---|
| `0..9` | 9 | Relative kinematics & size | `present` (`0`), `(dx / 32).clamp(-2, 2)` (`1`), `(dz / 32).clamp(-2, 2)` (`2`), `(dist / 32).clamp(0, 2)` (`3`), `(vx / 10).clamp(-2, 2)` (`4`), `(vz / 10).clamp(-2, 2)` (`5`), `cos(rot_rad)` (`6`), `sin(rot_rad)` (`7`), `(phys_radius / 4).clamp(0, 2)` (`8`) |
| `9..15` | 6 | Visible animation, hostility & aggro | `(anim_frame / 30).clamp(0, 2)` (`9`), `moving` (`10`), `attacking` (`11`), `is_dead_or_corpse` (`12`), `is_hostile` (`13`), `is_aggroed` (`14`, `1` iff `replica.combat:GetTarget() == ThePlayer` via Build 768999 `combat._target` netvar) |
| `15..26` | 11 | Native DST tags & replicas *(no unreplicated ground `fuel_pct`!)* | `has_combat` (`15`), `is_monster` (`16`), `is_epic` (`17`), `is_character_or_player` (`18`), `is_inventoryitem` (`19`), `is_pickable` (`20`), `is_workable` (`21`), `is_structure` (`22`), `is_container` (`23`), `is_cooker_or_fire` (`24`), `accepts_fuel_type_norm` (`25`, derived strictly from replicated `<FUELTYPE>_fueled` tags) |
| `26..33` | 7 | Lighting, effect AoE, hazards, actions & target flag | `(light_radius / 10).clamp(0, 2)` (`26`, honest visible light/fuel signal), `(effect_radius / 10).clamp(0, 2)` (`27`, e.g. `dropperweb`/`spiderden` `5.0u`, tier 2/3 `9.0u`, hazard AoE, else `phys_radius`), `is_obstacle` (`28`), `is_hazard_or_web` (`29`), `can_primary_or_secondary` (`30`), `primary_action_kind_norm` (`31`), `is_designated_target` (`32`, planner `TargetMobs` kill-list flag; qualifies entity for Tier 0 priority) |

#### Block D — `rec_obs[24, 8]` at `obs[2155..2347]`

Contains up to 24 dynamic menu-craftable recipes discovered from `AllRecipes` and `builder`, **pre-filtered BEFORE sorting/truncation** strictly to `rec.placer == nil && (builder:KnowsRecipe(rec) || (builder:CanLearn(rec.name) && CanPrototypeRecipe(rec.level, builder:GetTechTrees())))` (using Build `768999`'s global `CanPrototypeRecipe(level, techtrees)` per `builder_replica.lua:141,396-414` — `ThePlayer.replica.builder` has no `:CanPrototypeRecipe` method!). Category bits (`4..8`) derive strictly from Build `768999` `CRAFTING_FILTERS`: `LIGHT` | `FIRES` -> `is_light_or_fire` (`4`), `TOOLS` | `WEAPONS` -> `is_tool_or_weapon` (`5`), **`ARMOUR` ONLY** -> `is_armor` (`6`), **`STRUCTURES` | `SURVIVAL` | `RESTORATION` ONLY** -> `is_structure_or_survival` (`7`, never `CLOTHING`, `RAIN`, `WINTER`, or `SUMMER`).
**Deterministic 2-stage sort, truncation & pending-op overlay:**
1. **Rank & truncate to 24 on pre-overlay eligibility:** Compute `pre_overlay_can_build = menu_eligible && can_act && inv_open && has_ingredients` strictly **before** pending-op state (`replica.builder:IsBusy()` and client-local `has_pending_inv_rpc`), sort deterministically by `pre_overlay_can_build desc`, `knows_recipe desc`, `sortkey asc`, `name asc`, and truncate to the top 24 slots.
2. **Apply two gates after selection.** Stage 2a samples `builder_busy` at extraction time (`replica.builder:IsBusy()` and pending classified inventory or overflow operations per `builder_replica.lua:440-451`) before inserting the snapshot into `ObsDelayRing`. Stage 2b checks client-local `has_pending_inv_rpc` at decision time after delivery from the ring. Either gate clears `rec_obs[:, 1]`, `craft_mask`, and `verb_mask[8]`. Both preserve the selected 24 recipe identities and order. Row offset `2155 + slot * 8`.

| Local Idx | Feature | Formula / Domain |
|---:|---|---|
| `0` | `present` | `0` or `1` |
| `1` | `can_build` | `1` iff `pre_overlay_can_build && !builder_busy && !has_pending_inv_rpc` (computed via Stage 2 post-selection overlay identically for `rec_obs[:, 1]`, `craft_mask`, and `verb_mask[8]`) |
| `2` | `knows_recipe` | `1` if `builder:KnowsRecipe(name)` |
| `3` | `num_ingredients_norm` | `(num_ingredients / 4).clamp(0, 2)` |
| `4` | `is_light_or_fire` | `1` if recipe belongs to light/fire category |
| `5` | `is_tool_or_weapon` | `1` if recipe produces a tool or weapon |
| `6` | `is_armor` | `1` if recipe produces head/body armor |
| `7` | `is_structure_or_survival` | `1` if recipe produces a structure or survival item |

### 3.4 Flat Hash ID Tensor `ids[120]` (`u32`)

| Slice | Len | Field | Source |
|---|---:|---|---|
| `ids[0..32]` | 32 | `inv_prefab_hashes` | `klei_hash(inv[s].prefab)` (`0` if empty) |
| `ids[32..64]` | 32 | `ent_prefab_hashes` | `klei_hash(ent[s].prefab)` (`0` if empty) |
| `ids[64..96]` | 32 | `ent_anim_hashes` | `klei_hash(ent[s].anim)` iff a non-empty animation name resolves within the entity's current bank (`GetBankHash()`) across the shared `data/anim/*.zip` + `data/databundles/anim_dynamic.zip` catalog, else `0` (shared client & bridge rule — never emit unresolved internal or out-of-bank hashes) |
| `ids[96..120]` | 24 | `rec_name_hashes` | `klei_hash(rec[s].name)` (`0` if empty) |

### 3.5 Flat Legal Action Mask Tensor `masks[2250]` (`u8`, strictly `0`/`1`)

| Slice | Len | Shape | Meaning & Consistency Rule |
|---|---:|---|---|
| `masks[0..9]` | 9 | `[9]` | `move_mask`: `1` if player alive & able to move (`move_mask[0] = 1` when alive) |
| `masks[9..18]` | 9 | `[9]` | `verb_mask`: `verb_mask[0] = alive`; `verb_mask[v] = any(submask_v)` for `v = 1..8` |
| `masks[18..50]` | 32 | `[32]` | `world_primary_mask[ent_slot]` (`verb = 1`) |
| `masks[50..82]` | 32 | `[32]` | `world_secondary_mask[ent_slot]` (`verb = 2`; `0` if empty or same action as primary) |
| `masks[82..114]` | 32 | `[32]` | `inv_equip_mask[inv_slot]` (`verb = 3`, instant `EQUIP`/`UNEQUIP`) |
| `masks[114..146]` | 32 | `[32]` | `inv_use_mask[inv_slot]` (`verb = 4`, buffered `EAT`/`HEAL`/`PLAY`/`READ`/`CASTSPELL`/`TURNON`/`TURNOFF`/`TOSS`) |
| `masks[146..178]` | 32 | `[32]` | `inv_drop_mask[inv_slot]` (`verb = 5`, instant `DropItemFromInvTile`) |
| `masks[178..1202]` | 1024 | `[32, 32]` | `inv_apply_inv_mask[src * 32 + dst]` (`verb = 6`; diagonal `src == dst` is strictly `0`; `ADDFUEL`/`ADDWETFUEL`/`REPAIR`/`SEW` require finite `0.0 <= dst.pct < 1.0`, exact replicated fuel/repair/sewing tags; held-to-held `COMBINESTACK` omitted) |
| `masks[1202..2226]` | 1024 | `[32, 32]` | `inv_apply_world_mask[src * 32 + ent]` (`verb = 7`; `ADDFUEL`/`ADDWETFUEL` gated strictly on exact replicated `<FUELTYPE>_fueled` tag matching `src`'s exact fuel tag, never lossy `FuelTypeKind` or hidden ground `fuel_pct`!; `REPAIR`/`SEW` gated on exact replicated target material/mode/`needssewing` tags) |
| `masks[2226..2250]` | 24 | `[24]` | `craft_mask[rec_slot]` (`verb = 8`; menu-craftable `rec.placer == nil` recipes only) |

**Strict Mask Invariants (Unified Across Extraction, Encoding & Translation):**
1. Every element is strictly `0u8` or `1u8` (values `> 1` fail fast in both encoding and translation).
2. `verb_mask[v]` and its submask bits MUST agree 100%: `verb_mask[v] == 1` iff `any(submask_v == 1)` for `v = 1..8`, and every enabled slot/pair MUST have a non-empty native action string.
3. **Player-state & protected-item rules:**
   - **Dead (`!alive && !is_ghost`)**: ONLY `move_mask[0] = 1` (`STOP`) and `verb_mask[0] = 1` (`NONE`); all other move/verb/slot bits are `0`.
   - **Ghost (`is_ghost`)**: `move_mask[0..9] = 1` (or `move_mask[0] = 1` only if frozen/electrocuted), ONLY `verb_mask[0] = 1` (`NONE`); all item/world/craft verbs `1..8` are `0`.
   - **Busy / Frozen / Electrocuted**: all verbs `1..8` and their submasks are `0`; frozen or electrocuted also zeroes `move_mask[1..9]`.
   - **Protected & restricted items**: `item:HasTag("cannotdrop")` sets `inv_drop_mask[i] = 0`; an equipped item with `equippable:ShouldPreventUnequipping()` sets both `inv_equip_mask[i] = 0` and `inv_drop_mask[i] = 0` AND blocks stowed items targeting that same equip slot from advertising `EQUIP` (`inventory.lua:1279`); stowed equippables with `restrictedtag` require `player:HasTag(restrictedtag)`.
4. **Exact untrimmed verb-specific action-kind & capability enforcement**: Every dispatched action string (and craft recipe name) is validated verbatim with **zero trimming** (leading/trailing whitespace is rejected), and backing slot/entity capabilities must agree:
   - `1 = WORLD_PRIMARY` & `2 = WORLD_SECONDARY`: non-empty ASCII `[A-Z0-9_]+`, rejecting `WALKTO`, `LOOKAT`, inventory-only actions (`EQUIP`, `UNEQUIP`, `ADDFUEL`, `ADDWETFUEL`, `EAT`, `HEAL`, `PLAY`, `READ`, `COMBINESTACK`), and `ATTACK` on dead/corpse entities; `secondary` must be distinct from `primary`.
   - `3 = INV_EQUIP`: ONLY `UNEQUIP` on equipped slots (`0..3`, `!ShouldPreventUnequipping()`) or `EQUIP` on stowed slots (`3..32`, `is_equippable && !equip_restricted` && destination equipped slot `!ShouldPreventUnequipping()`).
   - `4 = INV_USE`: ONLY `EAT`, `HEAL`, `PLAY`, `READ`, `CASTSPELL`, `TURNON`, `TURNOFF`, `TOSS` (never `EQUIP`, `UNEQUIP`, `FEED`, `ACTIVATE`, or `USEITEM`); the resolved mask action `inv_use_actions[i]` MUST agree with `slot.use_action` (rejecting contradictory bindings such as `"PLAY"` on a food slot with `use_action == "EAT"`), and requires `is_edible` for `EAT`, `healer_hp > 0` for `HEAL`, equipped `slot < 3` for `TURNON`/`TURNOFF` on an equippable machine, and for `TOSS`: `slot == 0` (`slot_kind == Hands`), `has_torch_toss`, `!has_active_item`, `is_equippable`, `equip_slot == Hands`, `!prevent_unequipping`, `!equip_restricted`, `can_toss_torch`, finite `pct > 0.0`, and a finite client-resolved ground landing point `toss_target` (dispatched via `RightClick(ACTIONS.TOSS, tx, tz, nil)` rather than `UseItemFromInvTile`).
   - `6 = INV_APPLY_INV`: ONLY `ADDFUEL`, `ADDWETFUEL`, `REPAIR`, `SEW` (`src != dst`, rejecting `EQUIP`, `COMBINESTACK`, or arbitrary strings), each requiring a strictly finite depleted destination condition **`0.0 <= dst.pct < 1.0`** (`(0.0..1.0).contains(&dst.pct)` — rejecting `NaN`, `±inf`, negative, and `>= 1.0`):
     - `REPAIR`: exact Build `768999` `componentactions.lua:1688-1709` canonical 4-mode (`work`, `health`, `freshen`, `finiteuses`) × 18-material (`constants.lua:1939-1959`: `wood`, `stone`, `hay`, `thulecite`, `gem`, `gears`, `moonrock`, `ice`, `carrot`, `sculpture`, `fossil`, `moon_altar`, `kelp`, `shell`, `nightmare`, `dreadstone`, `salt`, `vitae`) tag agreement (`src.can_repair && dst.is_repairable` and a canonical `<mode>_<v>` tag present on both source and destination — non-canonical/fabricated matching strings are rejected!). Blocked when `!is_riding && is_heavy_lifting` (`componentactions.lua:1694-1696`), while permitted when `is_riding` on owned inventory items (`componentactions.lua:1690-1693`).
     - `SEW`: exact Build `768999` `componentactions.lua:1717-1723` (`src.can_sew` / `sewing` capability + `dst.is_sewable` / replicated `"needssewing"` tag; permitted when `is_riding` on owned inventory items).
   - `7 = INV_APPLY_WORLD`: ONLY `ADDFUEL`, `ADDWETFUEL`, `COOK`, `GIVE`, `STORE`, `DEPLOY`, `REPAIR`, `SEW` (rejecting `EQUIP`, `COMBINESTACK`, or arbitrary strings): `COOK` requires `src.can_cook_item && ent.is_cooker_or_fire`; `STORE` requires stowed `src >= 3 && ent.is_container`; `DEPLOY` requires stowed `src >= 3 && src.can_deploy`; `REPAIR` requires canonical 4-mode × 18-material Build `768999` `componentactions.lua:1688-1709` tag agreement between `src` and world entity `ent` AND is blocked when `is_riding` or `(!is_riding && is_heavy_lifting)`; `SEW` requires `src.can_sew && ent.is_sewable` (`"needssewing"` tag) AND is blocked when `is_riding` (`componentactions.lua:1719-1720`).
   - **Fuel & wetness parity:** For `ADDFUEL`/`ADDWETFUEL`, wetness follows Build `768999` `item:GetIsWet()` (`entityscript.lua:794-805`, where `wet` and `moistureimmunity` tags take precedence over `replica.inventoryitem:IsWet()`): wet source items require `ADDWETFUEL` and dry source items require `ADDFUEL`, matching exact replicated `<TYPE>_fuel`/`<TYPE>_fueled` tags (plus finite `0.0 <= dst.pct < 1.0` for `INV_APPLY_INV`).
5. For 2-argument verbs (`6 = INV_APPLY_INV`, `7 = INV_APPLY_WORLD`):
   - Legal `arg1` (`src`) mask is `row_any[src] = any_dst(matrix[src, dst])`.
   - Legal `arg2` (`dst`) mask conditioned on `arg1` is `matrix[arg1, :]` (guaranteed non-empty whenever `row_any[arg1] == 1`).

---

## 4. `libdst_rl` C-ABI Specification (`cdylib`)

Build the shared library via `cargo build --release -p dst-rl`:
- macOS: `target/release/libdst_rl.dylib`
- Linux: `target/release/libdst_rl.so`
- Windows: `target/release/dst_rl.dll`

### 4.1 `PoolScenario` (`u32`)

| Value | Variant | Description |
|---:|---|---|
| `0` | `OverworldSurvival` | Surface survival & resource/combat world |
| `1` | `SpiderCombat` | Surface combat arena with spiders / combat kit |
| `2` | `CavesSurvival` | Underground caves survival (darkness + lighting) |
| `3` | `AncientGuardian` | Ruins labyrinth arena with Ancient Guardian & darkness |

### 4.2 C Structs (`#[repr(C)]`)

```c
#include <stdint.h>

typedef struct DstPoolHandle DstPoolHandle;

typedef struct NativeAction {
    uint8_t move_dir;  // 0..8
    uint8_t verb;      // 0..8
    uint8_t arg1;      // 0..31 (or 0..23 for Craft)
    uint8_t arg2;      // 0..31 (verbs 6 & 7 only)
} NativeAction; // sizeof == 4, alignof == 1

typedef struct DstPoolObsSpec {
    uint32_t schema_version;  // 3 ("dst_native_v1.2")
    uint32_t move_actions;    // 9
    uint32_t verb_actions;    // 9
    uint32_t self_dim;        // 75
    uint32_t max_inv_slots;   // 32
    uint32_t inv_feat_dim;    // 32
    uint32_t max_ent_slots;   // 32
    uint32_t ent_feat_dim;    // 33
    uint32_t max_rec_slots;   // 24
    uint32_t rec_feat_dim;    // 8
    uint32_t flat_obs_dim;    // 2347
    uint32_t flat_id_dim;     // 120
    uint32_t flat_mask_dim;   // 2250
} DstPoolObsSpec; // sizeof == 52, alignof == 4
```

### 4.3 Exported Functions

```c
// Writes locked `dst_native_v1.2` layout constants into `*out`.
// Returns 0 on success, -1 if `out` is null or misaligned.
int32_t dst_pool_obs_spec(DstPoolObsSpec *out);

// Allocates a multi-threaded `SimPool` for `num_envs` workers (`1..=MAX_POOL_ENVS`),
// `scenario` in `0..=3`, and deterministic `seed`. Returns NULL on error.
DstPoolHandle *dst_pool_create(uint32_t num_envs, uint32_t scenario, uint64_t seed);

// Resets selected workers (`env_mask_ptr == NULL` resets all; `env_mask_ptr[i] != 0` resets worker `i`).
// `seeds_ptr == NULL` derives deterministic per-worker seeds; untouched workers retain their
// obs/id/mask rows bit-for-bit. Returns 0 on success, -1 on error.
int32_t dst_pool_reset(
    DstPoolHandle *handle,
    const uint8_t *env_mask_ptr,
    const uint64_t *seeds_ptr
);

// Steps all `num_envs` workers in parallel using `actions_ptr[0..num_envs]`.
// Atomically validates all actions (legal masks + zero unused bytes) before mutating any worker.
// Writes `rewards_out[0..num_envs]` and `dones_out[0..num_envs]` (0 or 1).
// Returns 0 on success, -1 on null/misaligned/overlapping pointers or illegal action.
int32_t dst_pool_step(
    DstPoolHandle *handle,
    const NativeAction *actions_ptr,
    float *rewards_out,
    uint8_t *dones_out
);

// Read-only pointers to contiguous pool-owned flat buffers:
//   obs        : [num_envs, 2347] float32
//   ids        : [num_envs, 120]  uint32
//   masks      : [num_envs, 2250] uint8
//   outcomes   : [num_envs]       uint8   (real-Lua only; 0=ongoing, 1=victory, 2=death, 3=survived, 4=timeout; preserved through auto-reset, zeroed on explicit reset)
//   step_damage: [num_envs]       float32 (authoritative non-negative HP loss during the last step, summed over negative health deltas; preserved through auto-reset, zeroed on explicit reset)
// Valid while `handle` is alive and not inside `dst_pool_reset` / `dst_pool_step`.
// All pool-owned buffers are protected against caller pointer overlap (`dst_pool_step`/`dst_pool_reset` return -1).
const float    *dst_pool_obs_ptr(const DstPoolHandle *handle);
const uint32_t *dst_pool_id_ptr(const DstPoolHandle *handle);
const uint8_t  *dst_pool_mask_ptr(const DstPoolHandle *handle);
const uint8_t  *dst_pool_outcomes_ptr(const DstPoolHandle *handle);
const float    *dst_pool_step_damage_ptr(const DstPoolHandle *handle);

// Frees `handle` and all pool buffers. Safe to call with NULL.
void dst_pool_destroy(DstPoolHandle *handle);
```

### 4.4 FFI Safety & Concurrency Guarantees

- **External synchronization:** `DstPoolHandle` is not internally locked; never invoke two `dst_pool_*` calls concurrently on the same handle.
- **No aliasing / overlap:** `actions_ptr`, `rewards_out`, `dones_out`, `env_mask_ptr`, and `seeds_ptr` must be properly aligned, mutually non-overlapping (for writable outputs), and disjoint from the pool's internal `obs`/`id`/`mask` buffers; violations return `-1` without mutating worker state.
- **Uninitialized outputs allowed:** `rewards_out`, `dones_out`, and `dst_pool_obs_spec`'s `out` may point to uninitialized `malloc` memory (written strictly via `MaybeUninit<T>`).
- **Panic containment:** Every `extern "C"` entrypoint wraps execution in `catch_unwind`; Rust panics never unwind across FFI.
- **Bounded allocation:** `num_envs` and total contiguous flat buffer bytes (`num_envs * (2347*4 + 120*4 + 2250) = num_envs * 12,118` bytes) are checked against `MAX_POOL_ENVS` (`4096`) and `MAX_POOL_BUFFER_BYTES` (`256 MiB`) using fallible `try_reserve_exact`.

---

## 5. Migration Guide for Legacy Simulators & Trainers

Applies to sibling legacy simulators and training pipelines in `dst-mcp/sim/`:
- `dst-mcp/sim/dst-combat-sim` (`combat_v2`, 965-float obs, 17-move / 44-verb)
- `dst-mcp/sim/dst-ag-sim` (`ag_v2`, 196-float obs, 17-move / 18-verb)
- `dst-mcp/sim/combat_train/` (`env.py`, `model.py`, `ppo.py`, `dataset.py`, `serve.py`)
- `dst-mcp/sim/train/` (`env.py`, `model.py`, `ppo.py`, `dataset.py`, `live_policy.py`)

### 5.1 Complete `combat_v2` (44 Verbs) -> `dst_native_v1` Retirement Table

| Legacy `combat_v2` Idx | Legacy Verb Name | `dst_native_v1` Replacement | Retired Hardcoded Baggage |
|---:|---|---|---|
| `0` | `NONE` | `verb = 0 (NONE)` | — |
| `1` | `EQUIP_BEST_WEAPON` | `verb = 3 (INV_EQUIP)`, `arg1 = weapon_inv_slot` | Deletes `WEAPON_STATS` ranking heuristic (`best_stowed_weapon_prefab`) |
| `2` | `EQUIP_SPEED_ITEM` | `verb = 3 (INV_EQUIP)`, `arg1 = cane/amulet_inv_slot` | Learned from `inv_obs[24]` (`speed_mult - 1`) |
| `3` | `EQUIP_BEST_HEAD_ARMOR` | `verb = 3 (INV_EQUIP)`, `arg1 = head_armor_inv_slot` | Learned from `inv_obs[20]` (`equip_slot == HEAD`), `inv_obs[23]` (`armor_absorb`), `inv_obs[31]` (`has_nightvision`) |
| `4` | `EQUIP_BEST_BODY_ARMOR` | `verb = 3 (INV_EQUIP)`, `arg1 = body_armor_inv_slot` | Learned from `inv_obs[20]` (`equip_slot == BODY`) + `inv_obs[23]` (`armor_absorb`) |
| `5` | `DETACH_HEAD` | `verb = 3 (INV_EQUIP)`, `arg1 = 1 (HEAD)` (`UNEQUIP`) or `verb = 5 (INV_DROP)`, `arg1 = 1` | Native `UNEQUIP` on slot `1` |
| `6` | `EQUIP_LANTERN` | `verb = 3 (INV_EQUIP)`, `arg1 = lantern_inv_slot` | Learned from `inv_obs[26..28]` (`light_active`, `light_radius`) + `ids[slot]` |
| `7` | `EQUIP_TORCH` | `verb = 3 (INV_EQUIP)`, `arg1 = torch_inv_slot` | Same generic light equipment representation |
| `8` | `DROP_LANTERN` | `verb = 5 (INV_DROP)`, `arg1 = lantern_inv_slot` | Works from slot `0` (equipped hands) or any stowed slot |
| `9` | `PICKUP_LANTERN` | `verb = 1 (WORLD_PRIMARY)`, `arg1 = lantern_ent_slot` | Native `PICKUP` primary action on world entity |
| `10` | `TOSS_TORCH` | `verb = 4 (INV_USE)`, `arg1 = 0` (`HANDS`) when `self_obs[50]` (`has_torch_toss`) `== 1` | Dispatches native point-targeted `RightClick(ACTIONS.TOSS, tx, tz, nil)` using the client-resolved passable landing point (`1.5u` ahead or feet fallback); masked `0` when `wilson_torch_7` is inactive. |
| `11` | `PICKUP_TORCH` | `verb = 1 (WORLD_PRIMARY)`, `arg1 = torch_ent_slot` | Native `PICKUP` primary action on world entity |
| `12` | `REFUEL_LANTERN` | **Carried:** `verb = 6 (INV_APPLY_INV)`, `arg1 = fuel_slot`, `arg2 = lantern_slot`<br>**Ground:** `verb = 7 (INV_APPLY_WORLD)`, `arg1 = fuel_slot`, `arg2 = lantern_ent_slot` | Retires `resolve_lantern_refuel_rpc`, hardcoded `"lightbulb"` / `"lantern"`, and `3.2u` special-case thresholds; generalizes to `minerhat`, `campfire`, `firepit`, nightmare fuel, etc., gated strictly on replicated `<FUELTYPE>_fueled` tags |
| `13` | `EAT_GLOWBERRY` | `verb = 4 (INV_USE)`, `arg1 = glowberry_inv_slot` | Retires `COMBAT_GLOW_FOODS` whitelist; identified by `is_edible` + `prefab_hash` |
| `14` | `EAT_HEAL_QUICK` | `verb = 4 (INV_USE)`, `arg1 = food_or_salve_inv_slot` | Retires `COMBAT_QUICK_HEALS` (`trailmix`, `butterflymuffin`, `blue_cap`, `butterflywings`); learned from `is_fast_eat`, `eat_hp`, `healer_hp` |
| `15` | `EAT_HEAL_MEAT` | `verb = 4 (INV_USE)`, `arg1 = meat_food_inv_slot` | Retires `COMBAT_MEAT_HEALS` (`perogies`, `meat_dried`, `smallmeat_dried`); learned from `food_is_meat`, `is_meat_aggro`, `eat_hp` |
| `16` | `PLAY_PANFLUTE` | `verb = 4 (INV_USE)`, `arg1 = panflute_inv_slot` | Native buffered `PLAY` action on inventory item |
| `17` | `CRAFT_TORCH` | `verb = 8 (CRAFT)`, `arg1 = torch_rec_slot` | Dynamic `rec_obs` (`is_light_or_fire`) + `rec_name_hashes` |
| `18` | `CRAFT_ARMOR` | `verb = 8 (CRAFT)`, `arg1 = armor_rec_slot` (or `rope` prerequisite slot) | Dynamic `rec_obs` (`is_armor`); removes multi-tier hardcoded fallback ladder |
| `19` | `CRAFT_WEAPON` | `verb = 8 (CRAFT)`, `arg1 = weapon_rec_slot` | Dynamic `rec_obs` (`is_tool_or_weapon`) |
| `20..=35` | `ATTACK_SLOT_0..15` | `verb = 1 (WORLD_PRIMARY)`, `arg1 = ent_slot` (`0..32`) | Unified entity pointer (`primary_action_kind == Attack`, up to 32 entities) |
| `36..=43` | `PICKUP_LOOT_0..7` | `verb = 1 (WORLD_PRIMARY)`, `arg1 = ent_slot` (`0..32`) | Unified entity pointer (`primary_action_kind == Pickup`) |

### 5.2 Complete `ag_v2` (18 Verbs) -> `dst_native_v1` Retirement Table

| Legacy `ag_v2` Idx | Legacy Verb Name | `dst_native_v1` Replacement | Retired Hardcoded Baggage |
|---:|---|---|---|
| `0` | `NONE` | `verb = 0 (NONE)` | — |
| `1` | `ATTACK_AG` | `verb = 1 (WORLD_PRIMARY)`, `arg1 = minotaur_ent_slot` | Retires dedicated boss verb & `resolve_ag_attack_target` |
| `2` | `ATTACK_NEAREST_BEAK` | `verb = 1 (WORLD_PRIMARY)`, `arg1 = terrorbeak_ent_slot` | Retires species-hardcoded selector |
| `3` | `ATTACK_NEAREST_CRAWLER` | `verb = 1 (WORLD_PRIMARY)`, `arg1 = crawler_ent_slot` | Retires species-hardcoded selector |
| `4` | `EQUIP_HAMBAT` | `verb = 3 (INV_EQUIP)`, `arg1 = hambat_inv_slot` | Instant `EQUIP` (move active) |
| `5` | `EQUIP_LANTERN` | `verb = 3 (INV_EQUIP)`, `arg1 = lantern_inv_slot` | Instant `EQUIP` (move active) |
| `6` | `EQUIP_TORCH` | `verb = 3 (INV_EQUIP)`, `arg1 = torch_inv_slot` | Instant `EQUIP` (move active) |
| `7` | `DROP_LANTERN` | `verb = 5 (INV_DROP)`, `arg1 = lantern_inv_slot` | Instant `DropItemFromInvTile` (move active) |
| `8` | `PICKUP_LANTERN` | `verb = 1 (WORLD_PRIMARY)`, `arg1 = lantern_ent_slot` | Generic `PICKUP` |
| `9` | `EAT_GLOWBERRY` | `verb = 4 (INV_USE)`, `arg1 = glowberry_inv_slot` | Buffered `EAT` (move inactive) |
| `10` | `EAT_BLUECAP` | `verb = 4 (INV_USE)`, `arg1 = blue_cap_inv_slot` | Buffered `EAT` (move inactive) |
| `11` | `CRAFT_FOOTBALLHAT` | `verb = 8 (CRAFT)`, `arg1 = footballhat_rec_slot` | Dynamic `rec_obs` |
| `12` | `CRAFT_TORCH` | `verb = 8 (CRAFT)`, `arg1 = torch_rec_slot` | Dynamic `rec_obs` |
| `13` | `REFUEL_LANTERN` | `verb = 6 (INV_APPLY_INV)` or `verb = 7 (INV_APPLY_WORLD)` | Retires dual carried/ground heuristic & `f32`/`f64` boundary special-cases |
| `14` | `TOSS_TORCH` | `verb = 4 (INV_USE)`, `arg1 = 0` (`HANDS`) when `has_torch_toss == 1` | Dispatches native point-targeted `RightClick(ACTIONS.TOSS, tx, tz, nil)` when `wilson_torch_7` is active; masked `0` otherwise. |
| `15` | `PICKUP_TORCH` | `verb = 1 (WORLD_PRIMARY)`, `arg1 = torch_ent_slot` | Generic `PICKUP` |
| `16` | `ATTACK_NEAREST_SPIDER` | `verb = 1 (WORLD_PRIMARY)`, `arg1 = spider_ent_slot` | Retires species-hardcoded selector |
| `17` | `OPEN_CHEST` | `verb = 1 (WORLD_PRIMARY)`, `arg1 = minotaurchest_ent_slot` | Native `OPEN`/`RUMMAGE` primary action on container entity |

### 5.3 Observation Block Migration (`combat_v2` & `ag_v2` -> `dst_native_v1`)

| Legacy Observation Block | Legacy Slice | `dst_native_v1` Slice | Key Structural Change |
|---|---|---|---|
| `combat_v2` `self[69]` | `0..69` | `self_obs[75]` (`0..75`) + `inv_obs[32, 32]` (`75..1099`) | Fixed per-item counters (`hambat_cnt`, `quick_heal_cnt`, `meat_heal_cnt`, `bulb_cnt`, etc.) move into uniform 32-slot `inv_obs`; adds `has_nightvision` (`29`), `has_torch_toss` (`50`), `light8` (`59..67`), `web8` (`67..75`) |
| `combat_v2` `goal[16]` | `69..85` | `self_obs[41..50]` (`task_mode[9]`) | Preserves all 5 tactical directives (`FightClear`, `DefendOnly`/StandGround, `EvadeEscape`/Evade, `ForageSurvive`, `TargetMobs`) + optional ego-relative waypoint `(dx, dz, dist)` cleanly inside `self_obs` |
| `combat_v2` `mobs[16, 33]` | `85..613` | `ent_obs[32, 33]` (`1099..2155`) + `ids[32..96]` | Replaces 43-species one-hot + 10-anim enum with open-vocabulary `klei_hash` IDs, client-replicated `is_aggroed`, `is_designated_target` (`32`), and 2-tier priority sorting |
| `combat_v2` `hazards[12, 16]` | `613..805` | Unified into `ent_obs[32, 33]` (`is_hazard_or_web`, `light_radius`, `effect_radius`, `is_obstacle`) | Ground lights, webs, pillars, fires, projectiles appear natively as Tier-0 visible entities with explicit `effect_radius` |
| `combat_v2` `loot[8, 12]` | `805..901` | Unified into `ent_obs[32, 33]` (`is_inventoryitem`, `can_primary_or_secondary`) | Dropped items share Tier-0 priority alongside combat/light/hazard entities |
| `combat_v2` `rays[16, 4]` | `901..965` | `self_obs[51..75]` (`clr8`, `light8`, `web8`, all `20.0u`) | 3-channel 8-compass `20.0u` spatial sensing (obstacle clearance + distance-weighted light + web/hazard clearance) aligned 1:1 with the 8 move directions |
| `ag_v2` `wilson[36]` | `0..36` | `self_obs[75]` + `inv_obs[32, 32]` + `rec_obs[24, 8]` | Full survival vitals + nightvision + `has_torch_toss` + dynamic inventory & crafting |
| `ag_v2` `ag[23]`, `pillars[36]`, `shadows[36]`, `tentacles[16]`, `lights[9]`, `torches[16]`, `spiders[18]`, `arena_obj[6]` | `36..196` | Unified into `ent_obs[32, 33]` (`1099..2155`) + `ids[32..96]` | Eliminates all 8 arena-specific fixed entity slots |
| Movement space `move_17` | 17 directions | `move_dir` `0..=8` (`9` directions) | 8-way compass + `STOP` halves move branching while keeping full 2D kiting control |

### 5.4 Checklist for Upgrading Legacy `dst-mcp/sim/*` Repos

1. **Rust simulators (`dst-combat-sim`, `dst-ag-sim`)**:
   - Either replace their bespoke Rust engines directly with `dst-rust-sim/crates/dst-rl` (`libdst_rl`), OR update `src/obs.rs` and `src/ffi.rs` to emit the exact `obs[2347]`, `ids[120]`, `masks[2250]` buffers and consume `NativeAction` via the `dst_pool_*` C-ABI in Section 4.
   - Delete `COMBAT_QUICK_HEALS`, `COMBAT_MEAT_HEALS`, `COMBAT_GLOW_FOODS`, `SPECIES_NAME_TO_ID`, `HAZARD_KINDS`, `LOOT_KINDS`, and `combat_verb` / `ag_v2` verb translators.
2. **Python trainers (`sim/combat_train/`, `sim/train/`)**:
   - Retire `combat_lua_runtime.lua` and `ag_lua_runtime.lua` shadow trackers; load `libdst_rl` using the `ctypes` wrapper in Section 7.1.
   - Replace flat MLP/fixed-head networks with the 9-verb autoregressive pointer-head PPO architecture in Section 7.2.
   - Update checkpoint metadata locks to check `schema_version == "dst_native_v1.2"` and `DstPoolObsSpec` tuple `(3, 9, 9, 75, 32, 32, 32, 33, 24, 8, 2347, 120, 2250)`.

---

## 6. Upgrade Specification for Live Steam MCP Client (`dst-mcp/mod/`)

The live Don't Starve Together Steam client runs **client-only Lua** inside the DST mod sandbox (`strict.lua` active, no server-only `components.*` on remote entities). This section specifies how `dst-mcp/mod/scripts/dst_mcp/` extracts `dst_native_v1` observations, computes legal masks, talks to the loopback policy server, and dispatches native `SendRPCToServer` calls with **Lag Compensation OFF**.

### 6.1 Offline-Generated Static Prefab Component Catalog

On a DST client connected to a dedicated server, remote entities and inventory items replicate `replica.*`, `player_classified`, `inventoryitem_classified`, tags, `Transform`, `Physics`, `Light`, and `AnimState`, **not** server-only Lua tables like `item.components.edible.healthvalue` or `item.components.weapon.damage`.

To keep **zero hardcoded whitelists** while staying 100% client-legal:
- Generate an offline static lookup module (e.g., `mod/scripts/dst_mcp/native_v1_catalog.lua`) directly from DST's installed prefab/tuning tables during mod build/sync (never committed with Klei source — only numeric component properties keyed by prefab name!).
- Each entry stores strictly static prefab base properties:
  - Edible: `edible`, `foodtype` (`veggie`/`meat`/`goodies`/`other`), `meat_aggro`, `fast_eat`, `hp`, `hunger`, `sanity`
  - Healer: `healer_hp`
  - Equipment: `equippable`, `equipslot` (`hands`/`head`/`body`/`other`), `weapon_dmg`, `weapon_range`, `armor_absorb`, `speed_mult`, `tool_mask`, `nightvision`
  - Fuel/Light/AoE: `fuel_type`, `fuel_value`, `accepts_fuel_type`, `base_light_radius`, `effect_radius` (e.g. `5.0` for `spiderden`/`dropperweb`, `9.0` for tier 2/3 dens)
  - Animation catalog parity (generated from **BOTH** installed archive sources loaded by Rust's `AnimCatalog` in `crates/dst-anim/src/catalog.rs`: `data/anim/*.zip` **AND** every nested `anim.bin` archive inside `data/databundles/anim_dynamic.zip`): exports bank-scoped `catalog.anim_names_by_bank_hash[bank_hash]` (sorted clip list per bank keyed by `klei_hash(bank_name) == ent.AnimState:GetBankHash()`, also indexable by bank name via `catalog.anim_names_by_bank[bank]`) and `catalog.anim_names_by_bank_set[bank_hash][clip] = true` for `O(1)` bank-scoped membership checks
- Live client code overlays **dynamic replicated state** on top of the static catalog at 15 Hz:
  - Stack count: `item.replica.stackable:StackSize()` and `:MaxSize()`
  - Carried item condition `pct`: `item.replica.inventoryitem.classified.percentused:value() / 100` (falling back to `perish:value() / 62` for perishable foods, or `1.0` if neither exists)
  - Item wetness (for `ADDFUEL` vs `ADDWETFUEL`): Build `768999` `item:GetIsWet()` (`entityscript.lua:794-805`, where `wet` and `moistureimmunity` tags take precedence over `item.replica.inventoryitem:IsWet()`)
  - Live light radius: `ent.Light and ent.Light:IsEnabled() and ent.Light:GetCalculatedRadius() or 0`
  - Replicated fuel-acceptance tags on world entities (`BURNABLE_fueled`, `CAVE_fueled`, `NIGHTMARE_fueled`, etc., set automatically by `fueled.lua:45-60` whenever a ground entity accepts fuel)

### 6.2 Client-Side Extraction Mapping (`ThePlayer`, Replicas & `WorldState`)

1. **`self_obs[75]`**:
   - Kinematics: `ThePlayer.Transform:GetWorldPosition()`, `GetRotation()`, `Physics:GetVelocity()` (or finite-difference `(x - prev_x) / dt` when client prediction is OFF).
   - Vitals: `ThePlayer.replica.health` (`GetPercent()`, `Max()`), `replica.hunger:GetPercent()`, `replica.sanity:GetPercent()`, verified Build `768999` moisture accessors `local max_m = (ThePlayer.GetMaxMoisture and ThePlayer:GetMaxMoisture()) or 0; local wet_pct = (max_m > 0 and ThePlayer.GetMoisture) and (ThePlayer:GetMoisture() / max_m) or 0` (`player_common.lua:234,244` — `replica.moisture:GetMoisturePercent()` does NOT exist!), `ThePlayer:GetTemperature()`, `not ThePlayer:HasTag("playerghost") and not ThePlayer:HasTag("corpse")`.
   - State tags: `moving`, `busy` (`ThePlayer:HasTag("busy") or (ThePlayer.sg ~= nil and ThePlayer.sg:HasStateTag("busy"))` — stategraph/entity busy ONLY, matching Rust bridge & `SimPool`; keep `replica.builder:IsBusy()` / pending classified inventory ops strictly on the craft gate below), `attacking` (`ThePlayer:HasTag("attack")`), `electrocuted` / `frozen` / `on_web` (`TheWorld.GroundCreep:OnCreep(px, 0, pz)`), `on_road` (`RoadManager:IsOnRoad(px, pz)`), `fire_dmg` (`ThePlayer:HasTag("fire")`), `has_active_item` (`inv:GetActiveItem() ~= nil`). Also sample client-visible `is_riding = ThePlayer.replica.rider ~= nil and ThePlayer.replica.rider:IsRiding() == true` and `is_heavy_lifting = inv ~= nil and inv:IsHeavyLifting() == true` for `REPAIR`/`SEW` mask gating (`componentactions.lua:1690-1696,1719-1720`).
   - Lighting, `LightWatcher` hysteresis & nightvision:
     - `in_light` (`25`): `ThePlayer.LightWatcher:IsInLight()` (follows Build `768999` `LightWatcher` hysteresis: `<= 0.05` enter dark, `>= 0.075` enter light, `player_common.lua:2447-2449`, distinct from `0.0` `DARK_CUTOFF` used by point visibility and `light8`).
     - `light_val` (`26`): `ThePlayer.LightWatcher:GetLightValue()`.
     - `darkness_ticks` (`28`): client counter incremented while `not in_light` (reset only when `in_light` becomes true, never cleared by nightvision or Charlie strikes).
     - `has_nightvision` (`29`): exact Build `768999` `CanEntitySeeInDark` (`simutil.lua:502-515`, `playervision.lua:135-145,229-244`):
       ```lua
       local pv = ThePlayer.components.playervision
       local has_nightvision = (pv ~= nil and pv:HasNightVision())
           or (pv == nil and (ThePlayer:HasTag("canseeindark")
               or (inv ~= nil and inv:EquipHasTag("nightvision"))))
       ```
       (Captures both `molehat` and forced nightvision buffs like `ancienttree_fruits`; ghosts without nightvision return `false`.)
     - `vis_radius` (`27`, encoded as `vis_radius / 20`): shared formula across live client, bridge, and pool — `0.0` when `inked`; else `base = 34.0` if `has_nightvision` else `(math.max(0.0, math.min(light_val, 2.0)) * 10.0)` clamped `>= 4.0` if `in_light` else `0.0`; capped to `math.min(base, 5.0)` when `in_storm_without_vision`.
   - World phase/season/weather: `TheWorld.state` (`isday`, `isdusk`, `isnight`, `timeinphase`, `cycles`, `season`, `israining`, `TheWorld:HasTag("cave")`).
   - `task_mode[9]` (`41..50`): supplied by the active MCP autonomy/encounter mode (`FightClear`, `DefendOnly`, `EvadeEscape`, `ForageSurvive`, `TargetMobs`) and optional target waypoint.
   - `has_torch_toss` (`50`): `ThePlayer.components.skilltreeupdater ~= nil and ThePlayer.components.skilltreeupdater:IsActivated("wilson_torch_7") and 1 or 0`.
   - `clr8[0..8]`, `light8[0..8]`, `web8[0..8]` (`51..75`, all **`20.0u`** — matching Rust geometry identically):
     - `clr8`: **40 samples** along each compass ray at `s = 0.5, 1.0, ..., 20.0u` (`step = 0.5u`), testing `TheWorld.Map:IsPassableAtPoint(x, 0, z)` and visible obstacle circles using radius `math.max(phys_radius, 0.5)` (no `+0.5` inflation!).
     - `light8`: **20 samples** along each compass ray at `s = 1.0, 2.0, ..., 20.0u` (`step = 1.0u`), distance weights `w_s = 1 / (1 + 0.1 * s)`, unified predicate `not inked and (has_nightvision or light_at_point > 0.0)` (no unconditional `is_ghost` override and no separate daylight override — daylight already yields `light_at_point > 0.0`, matching Rust bridge & pool identically!).
     - `web8`: returns `0.0` immediately if player is on `GroundCreep` or inside any visible `is_hazard_or_web` `effect_radius` at `s = 0.0`; otherwise **40 samples** at `s = 0.5, 1.0, ..., 20.0u` (`step = 0.5u`), returning `dist_clear / 20.0`.

2. **`inv_obs[32, 32]` & `ids[0..32]`**:
   - `inv = ThePlayer.replica.inventory`
   - Slot `0`: `inv:GetEquippedItem(EQUIPSLOTS.HANDS)`
   - Slot `1`: `inv:GetEquippedItem(EQUIPSLOTS.HEAD)`
   - Slot `2`: `inv:GetEquippedItem(EQUIPSLOTS.BODY)`
   - Slots `3..18`: `main_items = inv:GetItems()` indexed `1..=15` (tile `k` maps to `slot = 2 + k`)
   - Slots `18..32`: `ov = inv:GetOverflowContainer()`; if present, `ov:GetItems()` indexed `1..=14` (tile `k` maps to `slot = 17 + k`)
   - `inv_obs[slot, 31] = item:HasTag("nightvision") and 1 or 0`
   - `ids[slot] = item and G.hash(item.prefab) or 0`
   - Record `slot_ent[slot] = item` (Lua entity ref / `item.GUID`) and `slot_wet[slot] = item:GetIsWet()` (Build `768999` `entityscript.lua:794-805`) for mask evaluation & RPC dispatch.

3. **`ent_obs[32, 33]` & `ids[32..96]`**:
   - Query using the exact common **`34.0u` 3D Euclidean sphere evaluated in `f64`** around `(px, py, pz)`: `TheSim:FindEntities(px, py, pz, 34.0, nil, { "INLIMBO", "FX", "NOCLICK", "DECOR", "CLASSIFIED" })` (excluding `ThePlayer`), matching Rust bridge & `SimPool`'s exact `f64` `(ex - px)^2 + (ey - py)^2 + (ez - pz)^2 <= 1156.0` (`DEFAULT_ENTITY_OBS_RANGE = 34.0`, promoting coordinates to `f64` before subtraction) domain 1:1 with zero XZ-cylinder vs 3D-sphere or `f32`-rounding mismatch.
   - Filter strictly by `ent:IsValid()`, `ent.Network ~= nil`, `ent.Transform ~= nil`, `ent.entity:IsVisible()`, `ent.entity:GetParent() == nil`, `f64` 3D `(ex - px)^2 + (ey - py)^2 + (ez - pz)^2 <= 1156.0`, and Build `768999` `CanEntitySeePoint` visibility (`not inked`, **horizontal XZ `f64`** `(ex - px)^2 + (ez - pz)^2 < 25.0` when `in_storm_without_vision` per `simutil.lua:549` -> `entityscript.lua:1443-1450`, and `has_nightvision or light_at_ent > 0.0` — **no** unconditional `is_ghost` dark sight and **no** 2u dark proximity exception!).
   - Apply the **2-Tier Engine-Native Entity Priority Sort** followed by the **Deterministic Overflow-Correction Entity Slot Selector** (Section 3.3 Block C, matching `ZeroCheatView::select_entity_slots` 1:1 with ZERO prefab whitelists and ZERO server-only state):
     - Preserve `0..len` when `<= 32` and `0..32` bit-for-bit whenever no eligible outsider at index `>= 32` needs rescue or no legal victim exists.
     - Read strictly client-replicated selection metadata per candidate: `is_charge_barrier = ent:HasTag("charge_barrier")` and `has_inventoryitem_tag = ent:HasTag("_inventoryitem")` (Build `768999` replicated tags — never emitted as actor features), combined with the candidate's replicated `ClientEntitySnap` flags.
     - Enforce the exact 4-level precedence hierarchy (Section 3.3 Block C): never evict `is_non_barrier_protected` baseline entities; rescue live designated targets then live epics via Pass 1 duplicate landed pickups (`prefab_hash` keeping nearest) -> Pass 2 unique landed pickups -> unprotected Tier-1 decorative filler (excluding `_inventoryitem`-tagged airborne debris) -> excess `> 8` unprotected baseline `charge_barrier`s; rescue non-barrier active hazards via Pass 1 duplicates only; apply the transferable `4 established (phys_radius >= 1.5) + 4 transient (phys_radius < 1.5) = 8` `charge_barrier` net-expansion ceiling with legacy `>= 8` baseline preservation and 1-for-1 overrepresented-category rebalancing; then sort the chosen candidate indices strictly ascending (`selected.sort_unstable()`) before populating `ent_obs`, `ids[32..96]`, and `ent_ref`/`ent_guids`.
   - **Animation name & hash extraction (Build `768999` 100% equivalent bank-scoped catalog domain):** `AnimState:GetCurrentAnimationName()` **does NOT exist** on DST's client `AnimState` C++ proxy (and `AnimState:GetCurrentBankName()` is documented unreliable by Klei). Both Rust's `AnimCatalog::resolve_clip_name_in_bank(bank_hash, anim_hash)` and the live client resolve **strictly within the entity's current bank (`local bank_hash = ent.AnimState:GetBankHash()`)** over the exact same combined **`data/anim/*.zip` + `data/databundles/anim_dynamic.zip`** catalog (Section 6.1):
     1. Primary (O(1) fast path): parse `ent:GetDebugString()` for an `anim:` candidate token; accept `candidate` **iff** `catalog.anim_names_by_bank_set[bank_hash][candidate]` is true **AND** `ent.AnimState:IsCurrentAnimation(candidate)` confirms it is the exact playing clip (guarding against truncated tokens when a clip contains spaces, colons, or backslashes, e.g. the 8 real archive clips with interior punctuation/spaces).
     2. Fallback (**whenever** `GetDebugString()` is unavailable, yields no `anim:` token, **OR** the parsed candidate fails bank membership / `IsCurrentAnimation` confirmation): probe `ent.AnimState:IsCurrentAnimation(clip)` across `catalog.anim_names_by_bank_hash[bank_hash]` (resolving every catalog-known clip for that bank across both `data/anim/*.zip` and `data/databundles/anim_dynamic.zip`, including Ancient Guardian `jump_atk_loop`, dynamic-bundle clips, and clips containing spaces/colons/backslashes, in deterministic order).
     - **Shared bank-scoped domain & unknown-animation rule:** `ids[64 + slot] = (anim_name and anim_name ~= "" and G.hash(anim_name)) or 0`. Both the live client and the Rust bridge produce the identical hash iff the clip belongs to the entity's current bank in `data/anim/*.zip` + `data/databundles/anim_dynamic.zip`, and emit `0` identically for any out-of-bank, out-of-catalog, or unresolved clip.
   - Extract `is_aggroed` (`ent_obs[slot, 14]`): `ent.replica and ent.replica.combat and ent.replica.combat.GetTarget and (ent.replica.combat:GetTarget() == ThePlayer)`.
   - Extract `accepts_fuel_type` (`ent_obs[slot, 25]`): inspect replicated `<FUELTYPE>_fueled` tags (`BURNABLE_fueled`, `CAVE_fueled`, `NIGHTMARE_fueled`, etc.). **Never read or invent ground `fuel_pct`.**
   - Extract `effect_radius` (`ent_obs[slot, 27]`): static catalog AoE/web radius (`5.0` for `dropperweb`/`spiderden`, `9.0` for tier 2/3 dens) falling back to `Physics:GetRadius()`.
   - Record `ent_ref[slot] = ent` for RPC dispatch.

4. **`rec_obs[24, 8]` & `ids[96..120]`**:
   - Query `builder = ThePlayer.replica.builder`, `inv = ThePlayer.replica.inventory`, `tech_trees = builder:GetTechTrees()`, and `G.AllRecipes`.
   - **Pre-filter BEFORE sorting and truncation** strictly to menu-craftable eligible recipes using Build `768999`'s global `G.CanPrototypeRecipe(rec.level, tech_trees)` (`builder_replica.lua:141,396-414` — `ThePlayer.replica.builder` does NOT have `:CanPrototypeRecipe`):
     ```lua
     local menu_eligible = rec.placer == nil
         and (builder:KnowsRecipe(rec)
             or (builder:CanLearn(rec.name) and G.CanPrototypeRecipe(rec.level, tech_trees)))
     ```
     (Never admit placement-only or locked recipes into the 24 candidate slots!)
   - **Rank & truncate to top 24 strictly on pre-overlay eligibility, then apply pending-op overlay** (keeping recipe slot IDs & order 100% stable across pending inventory/craft states, matching Rust `sim_bridge.rs` 1:1):
     ```lua
     local can_act = alive and (not is_ghost) and (not player_busy) and (not frozen) and (not electrocuted)
     local inv_open = inv ~= nil and (inv.IsOpenedBy == nil or inv:IsOpenedBy(ThePlayer))
     local has_ing = (builder.HasIngredients and builder:HasIngredients(rec)) or builder:CanBuild(rec.name)
     -- Stage 1: rank & truncate to 24 strictly BEFORE pending-op state!
     local pre_overlay_can_build = menu_eligible and can_act and inv_open and has_ing
     -- Sort candidates by (pre_overlay_can_build desc, knows_recipe desc, sortkey asc, name asc); keep top 24.
     -- Stage 2a at extraction, before ObsDelayRing insertion. Keep the top 24 in order.
     local builder_busy = builder.IsBusy ~= nil and builder:IsBusy()
     local snapshot_can_build = pre_overlay_can_build and not builder_busy
     -- Stage 2b at decision time, after ObsDelayRing delivery. Use the delivered slot as is.
     local can_build = snapshot_can_build and not has_pending_inv_rpc
     -- Write `can_build` identically to `rec_obs[slot, 1]` and `craft_mask[slot]`, and sync `verb_mask[8]`.
     ```
   - Classify category bits (`4..8`) strictly from Build `768999` `CRAFTING_FILTERS`: `LIGHT` | `FIRES` (`4`), `TOOLS` | `WEAPONS` (`5`), `ARMOUR` ONLY (`6`), `STRUCTURES` | `SURVIVAL` | `RESTORATION` ONLY (`7`, never `CLOTHING`/`RAIN`/`WINTER`/`SUMMER`).
   - `ids[96 + slot] = G.hash(rec.name)` and record `rec_name[slot] = rec.name`, `rec_rpc_id[slot] = rec.rpc_id`.

### 6.3 Native Client `ActionPicker` Legal Mask Generation

Use `picker = ThePlayer.components.playeractionpicker` directly. For each inventory verb, take the first matching action in RMB-first order, as in `PlayerController:GetItemSelfAction`. Build `768999` advertises equipped lantern `TURNON` and `TURNOFF` only on RMB (`componentactions.lua:2768-2781`).

| Mask | Verb | Client Lua `ActionPicker` Source | Filtering Rule |
|---|---:|---|---|
| `world_primary_mask[e]` | `1` | `picker:GetLeftClickActions(ent_pos, ent)` (with `force_attack` check when hostile/combat) | First legal untrimmed ASCII world action (not `WALKTO`/`LOOKAT`, rejecting inventory-only actions `EQUIP`/`UNEQUIP`/`ADDFUEL`/`ADDWETFUEL`/`EAT`/`HEAL`/`PLAY`/`READ`/`COMBINESTACK` and `ATTACK` on dead/corpse entities); record `primary_act[e]` and map to `PrimaryActionKind` |
| `world_secondary_mask[e]` | `2` | `picker:GetRightClickActions(ent_pos, ent)` | First legal untrimmed ASCII world action distinct from `primary_act[e]` and not `LOOKAT`/`WALKTO`, inventory-only, or dead `ATTACK`; record `secondary_act[e]` |
| `inv_equip_mask[i]` | `3` | `picker:GetInventoryActions(item, true)` (RMB) then `picker:GetInventoryActions(item, false)` (LMB) | Legal when `can_act`, action is exact `UNEQUIP` (`i < 3`, `!ShouldPreventUnequipping()`) or exact `EQUIP` (`i >= 3`, equippable, `!equip_restricted`, destination equipped slot `!ShouldPreventUnequipping()`); record `inv_equip_act[i]` |
| `inv_use_mask[i]` | `4` | `picker:GetInventoryActions(item, true)` (RMB) then `picker:GetInventoryActions(item, false)` (LMB) *(plus `PointSpecialActions` `TOSS` on equipped hands slot `0` when `has_torch_toss` and `!has_active_item`)* | Legal when `can_act`, action is strictly in `{EAT, HEAL, PLAY, READ, CASTSPELL, TURNON, TURNOFF, TOSS}` and matches `slot.use_action` (`is_edible` for `EAT`, `healer_hp > 0` for `HEAL`, equipped `i < 3` for `TURNON`/`TURNOFF` on an equippable machine, equipped `i == 0` + `slot_kind == Hands` + `has_torch_toss` + `!has_active_item` + `can_toss_torch` + finite `pct > 0` + `!prevent_unequipping` + `!equip_restricted` + passable landing point `toss_target` for `TOSS`); record `inv_use_act[i]` |
| `inv_drop_mask[i]` | `5` | Any occupied slot `0..32` when `can_act`, not `cannotdrop`, and (if equipped) not `ShouldPreventUnequipping()` | Sets `inv_drop_mask[i] = 1` |
| `inv_apply_inv_mask[src, dst]` | `6` | `picker:GetUseItemActions(dst_item, src_item, false)` (and right-click `true`) for `src != dst` | Permit ONLY `{ADDFUEL, ADDWETFUEL, REPAIR, SEW}` (reject `COMBINESTACK`, `EQUIP`, `FEED`, etc.), all requiring finite `0.0 <= dst.pct < 1.0`; gate `ADDFUEL`/`ADDWETFUEL` on `src_item:GetIsWet()` + exact replicated fuel-tag compatibility, `REPAIR` on canonical Build `768999` 4-mode × 18-material `componentactions.lua:1688-1709` tag match AND `not ((not is_riding) and is_heavy_lifting)`, `SEW` on `can_sew && dst:HasTag("needssewing")` (both `REPAIR` and `SEW` remain allowed while `is_riding` on owned inventory items); record `apply_inv_act[src, dst]` |
| `inv_apply_world_mask[src, e]` | `7` | `picker:GetUseItemActions(ent, src_item, false)` (and right-click `true`) | Permit ONLY `{ADDFUEL, ADDWETFUEL, COOK, GIVE, STORE, DEPLOY, REPAIR, SEW}`; gate `ADDFUEL`/`ADDWETFUEL` strictly on `src_item:GetIsWet()` + exact replicated `<FUELTYPE>_fueled` tag matching `src`'s exact fuel tag (never hidden ground `fuel_pct`!), `COOK` on `can_cook_item && is_cooker_or_fire`, `STORE` on stowed `src >= 3 && is_container`, `DEPLOY` on stowed `src >= 3 && can_deploy`, `REPAIR` on canonical Build `768999` 4-mode × 18-material `componentactions.lua:1688-1709` tag match against `ent` AND `(not is_riding) and (not is_heavy_lifting)`, `SEW` on `can_sew && ent:HasTag("needssewing") && (not is_riding)`; record `apply_world_act[src, e]` |
| `craft_mask[r]` | `8` | Keep the top 24 in order. Apply `!builder_busy` at extraction before `ObsDelayRing` (2a), then `!has_pending_inv_rpc` at decision time after delivery (2b) | Sets `craft_mask[r] = 1` (identical to `rec_obs[r, 1]` and synchronized with `verb_mask[8]`) |

### 6.4 Exact `SendRPCToServer` Wire Dispatch (Lag Compensation OFF)

All 9 verbs dispatch using native DST `G.SendRPCToServer` signatures verified against `dst-mcp/mod/scripts/dst_mcp/combat_host.lua`:

```lua
-- Helper: cancel active DirectWalking before any buffered action
local function stop_walking_if_moving(state)
    if state.last_move ~= 0 then
        G.SendRPCToServer(G.RPC.StopWalking)
        state.last_move = 0
    end
end

-- Move helper (used ONLY by instant verbs: NONE=0, INV_EQUIP=3, INV_DROP=5)
local function dispatch_move(state, move_dir, dx, dz)
    if move_dir == 0 then
        if state.last_move ~= 0 then
            G.SendRPCToServer(G.RPC.StopWalking)
            state.last_move = 0
        end
    else
        G.SendRPCToServer(G.RPC.DirectWalking, dx, dz)
        state.last_move = move_dir
    end
end
```

| `verb` | Exact `G.SendRPCToServer(...)` Call |
|---:|---|
| `0` (`NONE`) | `dispatch_move(state, move_dir, dx, dz)` |
| `1` (`WORLD_PRIMARY`) | `stop_walking_if_moving(state)`; `G.SendRPCToServer(G.RPC.LeftClick, act.code, ex, ez, ent, true, force_mod, nil, nil, nil, false)` *(clamping `(ex, ez)` within `64u` of player)* |
| `2` (`WORLD_SECONDARY`) | `stop_walking_if_moving(state)`; `G.SendRPCToServer(G.RPC.RightClick, act.code, ex, ez, ent, nil, true, 0, nil, nil, nil, false)` |
| `3` (`INV_EQUIP`) | `dispatch_move(state, move_dir, dx, dz)`; `G.SendRPCToServer(G.RPC.UseItemFromInvTile, act.code, item)` *(`EQUIP` or `UNEQUIP`)* |
| `4` (`INV_USE`) | `stop_walking_if_moving(state)`; if `act == ACTIONS.TOSS` (slot `0`), `G.SendRPCToServer(G.RPC.RightClick, G.ACTIONS.TOSS.code, tx, tz, nil, nil, true, 0, nil, nil, nil, false)` using the observed client-resolved landing point `(tx, tz)`; else `G.SendRPCToServer(G.RPC.UseItemFromInvTile, act.code, item)` *(`EAT`, `HEAL`, `PLAY`, `READ`, `CASTSPELL`, `TURNON`, `TURNOFF`)* |
| `5` (`INV_DROP`) | `dispatch_move(state, move_dir, dx, dz)`; `G.SendRPCToServer(G.RPC.DropItemFromInvTile, item, true)` *(third arg `true` = `single` item drop)* |
| `6` (`INV_APPLY_INV`) | `stop_walking_if_moving(state)`; `G.SendRPCToServer(G.RPC.ControllerUseItemOnItemFromInvTile, act.code, dst_item, src_item)` |
| `7` (`INV_APPLY_WORLD`) | `stop_walking_if_moving(state)`; `G.SendRPCToServer(G.RPC.ControllerUseItemOnSceneFromInvTile, act.code, src_item, ent)` |
| `8` (`CRAFT`) | `stop_walking_if_moving(state)`; `G.SendRPCToServer(G.RPC.MakeRecipeFromMenu, rec.rpc_id)` |

**Lag Compensation OFF Rules for Live Steam Client:**
- Never automatically toggle movement prediction ON (`Profile:SetMovementPredictionEnabled`).
- Track `req_id` monotonically and enforce a brief per-buffered-action hold window (`~0.25–0.35 s`) or confirm state transition before re-issuing non-idempotent consumes (`EAT`, `ADDFUEL`, `CRAFT`) to avoid double-consumption under 50–150 ms RTT.
- Preserve explicit manual-takeover revocation, disconnect/world-change disarm, and UI pause handling via `control.lua`.

### 6.5 Loopback HTTP JSON Policy Wire Protocol (`127.0.0.1`)

Keep the same loopback security posture as `combat_train/serve.py` (`127.0.0.1` bind only, `Host` allowlist `127.0.0.1:<port>`/`localhost:<port>`, reject browser `Origin` with `403`, cap body `<= 512 KiB`):

- `GET /health` -> returns `{"schema_version": "dst_native_v1.2", "obs_dim": 2347, "id_dim": 120, "mask_dim": 2250, "move_actions": 9, "verb_actions": 9, "ckpt_sha256": "...", "steps": 1234}`
- `POST /reset` -> clears recurrent policy hidden state (`h_actor = None`) and frame trackers.
- `POST /act` -> **Request JSON:**
  ```json
  {
    "schema_version": "dst_native_v1.2",
    "req_id": 42,
    "sim_t": 12.667,
    "obs": [/* 2347 finite floats */],
    "ids": [/* 120 uint32 Klei hashes */],
    "masks": [/* 2250 ints strictly 0 or 1 */],
    "ent_guids": [/* 32 uint32 GUIDs (0 if empty), aligned 1:1 with ent_obs[0..32] */],
    "inv_guids": [/* 32 uint32 GUIDs (0 if empty), aligned 1:1 with inv_obs[0..32] */],
    "rec_names": [/* 24 strings ("" if empty), aligned 1:1 with rec_obs[0..24] */]
  }
  ```
- `POST /act` -> **Response JSON:**
  ```json
  {
    "schema_version": "dst_native_v1.2",
    "req_id": 42,
    "move_dir": 1,
    "move_dx": 1.0,
    "move_dz": 0.0,
    "verb": 7,
    "arg1": 4,
    "arg2": 2,
    "resolved": {
      "src_inv_guid": 10042,
      "dst_ent_guid": 10188,
      "recipe_name": null
    },
    "value": 1.42,
    "latency_ms": 1.8
  }
  ```
  The client verifies `resp.req_id` freshness, checks that `inv_guids[arg1]` / `ent_guids[arg2]` still match live valid entities, and dispatches the single native RPC from Section 6.4.

---

## 7. Ready-to-Train PyTorch Reference Implementation

Drop-in code to start training immediately against `libdst_rl` (zero dependencies beyond `numpy` and `torch`; 100% safe under both `python3` and optimized `python3 -O`).

### 7.1 `ctypes` `libdst_rl` Vectorized Environment Wrapper

```python
from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Optional

import numpy as np

MAX_POOL_ENVS = 4096
EXPECTED_OBS_SPEC_SIZE = 52
EXPECTED_ACTION_SIZE = 4


class NativeAction(ctypes.Structure):
    _fields_ = [
        ("move_dir", ctypes.c_uint8),
        ("verb", ctypes.c_uint8),
        ("arg1", ctypes.c_uint8),
        ("arg2", ctypes.c_uint8),
    ]


class DstPoolObsSpec(ctypes.Structure):
    _fields_ = [
        ("schema_version", ctypes.c_uint32),
        ("move_actions", ctypes.c_uint32),
        ("verb_actions", ctypes.c_uint32),
        ("self_dim", ctypes.c_uint32),
        ("max_inv_slots", ctypes.c_uint32),
        ("inv_feat_dim", ctypes.c_uint32),
        ("max_ent_slots", ctypes.c_uint32),
        ("ent_feat_dim", ctypes.c_uint32),
        ("max_rec_slots", ctypes.c_uint32),
        ("rec_feat_dim", ctypes.c_uint32),
        ("flat_obs_dim", ctypes.c_uint32),
        ("flat_id_dim", ctypes.c_uint32),
        ("flat_mask_dim", ctypes.c_uint32),
    ]


def _require_int_in_range(name: str, value: object, lo: int, hi: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < lo or value > hi:
        raise ValueError(f"{name}={value} out of valid range [{lo}, {hi}]")
    return value


class DstNativePool:
    """Zero-copy `python -O`-safe, non-copyable ctypes wrapper over `libdst_rl` (`dst_native_v1.2`)."""

    __slots__ = (
        "_lib",
        "_spec",
        "_num_envs",
        "_scenario",
        "_handle",
        "_obs_view",
        "_id_view",
        "_mask_view",
        "_rewards",
        "_dones",
    )

    # PoolScenario enum values
    OVERWORLD_SURVIVAL = 0
    SPIDER_COMBAT = 1
    CAVES_SURVIVAL = 2
    ANCIENT_GUARDIAN = 3

    def __init__(
        self,
        lib_path: str | Path,
        num_envs: int,
        scenario: int = SPIDER_COMBAT,
        seed: int = 42,
    ) -> None:
        object.__setattr__(self, "_handle", None)
        if ctypes.sizeof(DstPoolObsSpec) != EXPECTED_OBS_SPEC_SIZE:
            raise RuntimeError(
                f"DstPoolObsSpec ABI size mismatch: {ctypes.sizeof(DstPoolObsSpec)} != {EXPECTED_OBS_SPEC_SIZE}"
            )
        if ctypes.sizeof(NativeAction) != EXPECTED_ACTION_SIZE:
            raise RuntimeError(
                f"NativeAction ABI size mismatch: {ctypes.sizeof(NativeAction)} != {EXPECTED_ACTION_SIZE}"
            )

        num_envs = _require_int_in_range("num_envs", num_envs, 1, MAX_POOL_ENVS)
        scenario = _require_int_in_range("scenario", scenario, 0, 3)
        seed = _require_int_in_range("seed", seed, 0, (1 << 64) - 1)

        lib = ctypes.CDLL(str(lib_path))
        object.__setattr__(self, "_lib", lib)
        self._bind_signatures()

        spec = DstPoolObsSpec()
        rc = lib.dst_pool_obs_spec(ctypes.byref(spec))
        if rc != 0:
            raise RuntimeError(f"dst_pool_obs_spec failed with code {rc}")

        expected_spec = {
            "schema_version": 3,
            "move_actions": 9,
            "verb_actions": 9,
            "self_dim": 75,
            "max_inv_slots": 32,
            "inv_feat_dim": 32,
            "max_ent_slots": 32,
            "ent_feat_dim": 33,
            "max_rec_slots": 24,
            "rec_feat_dim": 8,
            "flat_obs_dim": 2347,
            "flat_id_dim": 120,
            "flat_mask_dim": 2250,
        }
        for field_name, expected_val in expected_spec.items():
            actual_val = getattr(spec, field_name)
            if actual_val != expected_val:
                raise RuntimeError(
                    f"dst_native_v1.2 ABI mismatch on {field_name}: got {actual_val}, expected {expected_val}"
                )

        handle = lib.dst_pool_create(
            ctypes.c_uint32(num_envs),
            ctypes.c_uint32(scenario),
            ctypes.c_uint64(seed),
        )
        if not handle:
            raise RuntimeError(
                f"dst_pool_create(num_envs={num_envs}, scenario={scenario}) returned NULL"
            )

        object.__setattr__(self, "_spec", spec)
        object.__setattr__(self, "_num_envs", num_envs)
        object.__setattr__(self, "_scenario", scenario)
        object.__setattr__(self, "_handle", handle)

        # Zero-copy read-only NumPy views over pool-owned contiguous buffers
        obs_ptr = lib.dst_pool_obs_ptr(handle)
        id_ptr = lib.dst_pool_id_ptr(handle)
        mask_ptr = lib.dst_pool_mask_ptr(handle)
        if not (obs_ptr and id_ptr and mask_ptr):
            self.close()
            raise RuntimeError("pool buffer pointer returned NULL")
        if (ctypes.cast(obs_ptr, ctypes.c_void_p).value % 4) != 0 or (
            ctypes.cast(id_ptr, ctypes.c_void_p).value % 4
        ) != 0:
            self.close()
            raise RuntimeError("pool buffer pointer misaligned")

        obs_view = np.ctypeslib.as_array(obs_ptr, shape=(num_envs, spec.flat_obs_dim))
        id_view = np.ctypeslib.as_array(id_ptr, shape=(num_envs, spec.flat_id_dim))
        mask_view = np.ctypeslib.as_array(mask_ptr, shape=(num_envs, spec.flat_mask_dim))
        obs_view.setflags(write=False)
        id_view.setflags(write=False)
        mask_view.setflags(write=False)

        object.__setattr__(self, "_obs_view", obs_view)
        object.__setattr__(self, "_id_view", id_view)
        object.__setattr__(self, "_mask_view", mask_view)
        object.__setattr__(self, "_rewards", np.empty(num_envs, dtype=np.float32))
        object.__setattr__(self, "_dones", np.empty(num_envs, dtype=np.uint8))

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError(f"DstNativePool attributes are immutable (cannot set {name!r})")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"DstNativePool attributes are immutable (cannot delete {name!r})")

    def __copy__(self) -> DstNativePool:
        raise TypeError("DstNativePool owns a native handle and cannot be copied or pickled")

    def __deepcopy__(self, memo: object) -> DstNativePool:
        raise TypeError("DstNativePool owns a native handle and cannot be copied or pickled")

    def __reduce__(self) -> object:
        raise TypeError("DstNativePool owns a native handle and cannot be copied or pickled")

    def __reduce_ex__(self, protocol: object) -> object:
        raise TypeError("DstNativePool owns a native handle and cannot be copied or pickled")

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def scenario(self) -> int:
        return self._scenario

    @property
    def spec(self) -> DstPoolObsSpec:
        return self._spec

    def _bind_signatures(self) -> None:
        c_void_p = ctypes.c_void_p
        self._lib.dst_pool_obs_spec.argtypes = [ctypes.POINTER(DstPoolObsSpec)]
        self._lib.dst_pool_obs_spec.restype = ctypes.c_int32

        self._lib.dst_pool_create.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint64,
        ]
        self._lib.dst_pool_create.restype = c_void_p

        self._lib.dst_pool_reset.argtypes = [
            c_void_p,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        self._lib.dst_pool_reset.restype = ctypes.c_int32

        self._lib.dst_pool_step.argtypes = [
            c_void_p,
            ctypes.POINTER(NativeAction),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint8),
        ]
        self._lib.dst_pool_step.restype = ctypes.c_int32

        self._lib.dst_pool_obs_ptr.argtypes = [c_void_p]
        self._lib.dst_pool_obs_ptr.restype = ctypes.POINTER(ctypes.c_float)

        self._lib.dst_pool_id_ptr.argtypes = [c_void_p]
        self._lib.dst_pool_id_ptr.restype = ctypes.POINTER(ctypes.c_uint32)

        self._lib.dst_pool_mask_ptr.argtypes = [c_void_p]
        self._lib.dst_pool_mask_ptr.restype = ctypes.POINTER(ctypes.c_uint8)

        self._lib.dst_pool_destroy.argtypes = [c_void_p]
        self._lib.dst_pool_destroy.restype = None

    def _require_open(self) -> int:
        handle = self._handle
        if not handle:
            raise RuntimeError("DstNativePool handle is closed")
        return handle

    def reset(
        self,
        env_mask: Optional[np.ndarray] = None,
        seeds: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        handle = self._require_open()
        n = self._num_envs
        m_ptr = None
        m_arr = None
        if env_mask is not None:
            if not isinstance(env_mask, np.ndarray) or env_mask.dtype != np.uint8:
                raise TypeError("env_mask must be a numpy.ndarray with dtype=np.uint8")
            if env_mask.shape != (n,):
                raise ValueError(f"env_mask shape must be {(n,)}, got {env_mask.shape}")
            m_arr = np.ascontiguousarray(env_mask, dtype=np.uint8)
            if not m_arr.flags.c_contiguous or m_arr.nbytes != n:
                raise ValueError("env_mask must be C-contiguous with num_envs bytes")
            m_ptr = m_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        s_ptr = None
        s_arr = None
        if seeds is not None:
            if not isinstance(seeds, np.ndarray) or seeds.dtype != np.uint64:
                raise TypeError("seeds must be a numpy.ndarray with dtype=np.uint64")
            if seeds.shape != (n,):
                raise ValueError(f"seeds shape must be {(n,)}, got {seeds.shape}")
            s_arr = np.ascontiguousarray(seeds, dtype=np.uint64)
            if not s_arr.flags.c_contiguous or s_arr.nbytes != n * 8:
                raise ValueError("seeds must be C-contiguous with num_envs * 8 bytes")
            if (s_arr.ctypes.data % 8) != 0:
                raise ValueError("seeds buffer must be 8-byte aligned")
            s_ptr = s_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))

        rc = self._lib.dst_pool_reset(handle, m_ptr, s_ptr)
        if rc != 0:
            raise RuntimeError(f"dst_pool_reset failed with code {rc}")
        return self._obs_view.copy(), self._id_view.copy(), self._mask_view.copy()

    def step(
        self, actions_u8: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Step with `actions_u8`: `np.ndarray` of dtype `np.uint8` and shape `(num_envs, 4)`."""
        handle = self._require_open()
        n = self._num_envs
        if not isinstance(actions_u8, np.ndarray) or actions_u8.dtype != np.uint8:
            raise TypeError("actions_u8 must be a numpy.ndarray with dtype=np.uint8")
        if actions_u8.shape != (n, 4):
            raise ValueError(f"actions_u8 shape must be {(n, 4)}, got {actions_u8.shape}")
        act = np.ascontiguousarray(actions_u8, dtype=np.uint8)
        if not act.flags.c_contiguous or act.nbytes != n * 4:
            raise ValueError("actions_u8 must be C-contiguous with num_envs * 4 bytes")
        if (self._rewards.ctypes.data % 4) != 0:
            raise RuntimeError("internal rewards buffer misaligned")

        rc = self._lib.dst_pool_step(
            handle,
            act.ctypes.data_as(ctypes.POINTER(NativeAction)),
            self._rewards.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._dones.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        if rc != 0:
            raise RuntimeError(
                f"dst_pool_step failed with code {rc} (check legal action masks & unused zero bytes)"
            )
        return (
            self._obs_view.copy(),
            self._id_view.copy(),
            self._mask_view.copy(),
            self._rewards.copy(),
            self._dones.copy(),
        )

    def close(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle:
            object.__setattr__(self, "_handle", None)
            self._lib.dst_pool_destroy(handle)

    def __del__(self) -> None:
        self.close()
```

### 7.2 9-Verb Autoregressive Pointer-Head PPO Policy & Exact Masked Joint `log_prob` / `entropy`

```python
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

# Locked `dst_native_v1.2` slice offsets
SELF_END = 75
INV_END = 75 + 32 * 32           # 1099
ENT_END = 1099 + 32 * 33         # 2155
REC_END = 2155 + 24 * 8          # 2347

MASK_MOVE_SL = slice(0, 9)       # [9]
MASK_VERB_SL = slice(9, 18)      # [9]
MASK_WPRI_SL = slice(18, 50)     # [32]
MASK_WSEC_SL = slice(50, 82)     # [32]
MASK_IEQP_SL = slice(82, 114)    # [32]  INV_EQUIP (instant, move active)
MASK_IUSE_SL = slice(114, 146)   # [32]  INV_USE   (buffered, move inactive)
MASK_IDRP_SL = slice(146, 178)   # [32]  INV_DROP  (instant, move active)
MASK_IAI_SL = slice(178, 1202)   # [32, 32]
MASK_IAW_SL = slice(1202, 2226)  # [32, 32]
MASK_CRFT_SL = slice(2226, 2250) # [24]


def klei_hash(s: str) -> int:
    """Bit-exact Klei 32-bit ASCII-lowercase SDBM hash matching DST `_G.hash` and `dst_core::klei_hash`."""
    h = 0
    for b in s.encode("utf-8"):
        c = b + 32 if 65 <= b <= 90 else b
        h = (c + ((h << 6) & 0xFFFF_FFFF) + ((h << 16) & 0xFFFF_FFFF) - h) & 0xFFFF_FFFF
    return h


def klei_hash_to_bucket(ids_u32: torch.Tensor, num_buckets: int) -> torch.Tensor:
    """Map uint32 Klei hashes into `0..num_buckets-1`, keeping `0` strictly for empty slots."""
    ids_i64 = ids_u32.to(torch.int64) & 0xFFFF_FFFF
    nonzero = ids_i64 != 0
    mixed = ((ids_i64 * 2654435761) & 0xFFFF_FFFF) % (num_buckets - 1) + 1
    return torch.where(nonzero, mixed, torch.zeros_like(mixed))


_ACCEPTED_ACTION_INT_DTYPES = (
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)


def masked_log_probs_and_entropy(
    logits: torch.Tensor,
    mask_bool: torch.Tensor,
    active_rows: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Float64 `-inf`-masked log-probs, float32 probs, and float32 exact Shannon entropy (`F-015`).

    - Promotes logits to `torch.float64` before `log_softmax` so opposite-sign extreme finite
      `float32`/`bf16`/`fp16` logits (e.g. `[3e38, -3e38]`) never overflow normalization to `-inf`.
    - Rejects non-finite input logits OR non-finite normalized log-probabilities on legal active
      entries with `ValueError`.
    - Returns `safe_lp` in `torch.float64` (preserving finite `-6e38` log-probs without float32
      cast overflow) and `probs`/`entropy` in `torch.float32` (always bounded in `[0, 1]` / `[0, ln K]`),
      zeroing `-inf` entries before `probs * safe_lp` so `MulBackward` never forms `0 * (-inf) = NaN`.
    """
    logits_f64 = logits.to(torch.float64)
    mask_b = mask_bool.to(torch.bool)
    has_any = mask_b.any(dim=-1)

    if active_rows is not None:
        active_b = active_rows.to(torch.bool)
        if bool((active_b & ~has_any).any().item()):
            raise ValueError("active row has an all-False legal action mask")
        effective_valid = has_any & active_b
    else:
        if not bool(has_any.all().item()):
            raise ValueError("row has an all-False legal action mask")
        effective_valid = has_any

    check_mask = mask_b & effective_valid.unsqueeze(-1)
    if bool(check_mask.any().item()) and not bool(
        torch.isfinite(logits_f64[check_mask]).all().item()
    ):
        raise ValueError("non-finite logit on legal action entry")

    row_valid = effective_valid.unsqueeze(-1)
    fallback_mask = F.one_hot(
        torch.zeros_like(effective_valid, dtype=torch.long), logits_f64.shape[-1]
    ).bool()
    safe_mask = torch.where(row_valid, mask_b, fallback_mask)
    safe_logits = torch.where(check_mask, logits_f64, torch.zeros_like(logits_f64))
    masked_logits = safe_logits.masked_fill(~safe_mask, float("-inf"))

    log_probs = F.log_softmax(masked_logits, dim=-1)
    if bool(check_mask.any().item()) and not bool(
        torch.isfinite(log_probs[check_mask]).all().item()
    ):
        raise ValueError("non-finite normalized log-probability on legal action entry")

    probs = log_probs.exp()
    # Zero out -inf entries BEFORE multiplying by probs so MulBackward never forms 0 * (-inf) = NaN
    safe_lp = torch.where(safe_mask, log_probs, torch.zeros_like(log_probs))
    entropy = torch.where(
        effective_valid,
        -(probs * safe_lp).sum(dim=-1),
        torch.zeros_like(effective_valid, dtype=torch.float64),
    )
    return safe_lp, probs.to(torch.float32), entropy.to(torch.float32)


class DstNativeV1Policy(nn.Module):
    """9-verb autoregressive pointer-head Actor-Critic for `dst_native_v1.2`."""

    def __init__(
        self,
        d_model: int = 128,
        prefab_buckets: int = 4096,
        anim_buckets: int = 2048,
        recipe_buckets: int = 1024,
        emb_dim: int = 24,
        n_heads: int = 4,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.prefab_buckets = prefab_buckets
        self.anim_buckets = anim_buckets
        self.recipe_buckets = recipe_buckets

        self.prefab_emb = nn.Embedding(prefab_buckets, emb_dim, padding_idx=0)
        self.anim_emb = nn.Embedding(anim_buckets, emb_dim, padding_idx=0)
        self.recipe_emb = nn.Embedding(recipe_buckets, emb_dim, padding_idx=0)

        self.self_enc = nn.Sequential(nn.Linear(75, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.inv_enc = nn.Sequential(nn.Linear(32 + emb_dim, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.ent_enc = nn.Sequential(nn.Linear(33 + 2 * emb_dim, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.rec_enc = nn.Sequential(nn.Linear(8 + emb_dim, d_model), nn.LayerNorm(d_model), nn.SiLU())

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.trunk = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.gru = nn.GRUCell(d_model, d_model)

        # Heads: 9 verbs, 9 moves, dedicated pointer arg1 keys (incl. distinct inv_equip vs inv_use), pointer arg2
        self.verb_head = nn.Linear(d_model, 9)
        self.verb_emb = nn.Embedding(9, d_model)
        self.move_head = nn.Linear(d_model * 2, 9)

        self.arg1_q = nn.Linear(d_model * 2, d_model)
        self.arg1_ent_k = nn.Linear(d_model, d_model)
        self.inv_equip_head = nn.Linear(d_model, d_model)
        self.inv_use_head = nn.Linear(d_model, d_model)
        self.arg1_inv_k = nn.Linear(d_model, d_model)
        self.arg1_rec_k = nn.Linear(d_model, d_model)

        self.arg2_q = nn.Linear(d_model * 3, d_model)
        self.arg2_inv_k = nn.Linear(d_model, d_model)
        self.arg2_ent_k = nn.Linear(d_model, d_model)

        self.value_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )

    def encode(
        self,
        obs: torch.Tensor,
        ids: torch.Tensor,
        hx: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = obs.shape[0]
        self_x = obs[:, :SELF_END]
        inv_x = obs[:, SELF_END:INV_END].view(B, 32, 32)
        ent_x = obs[:, INV_END:ENT_END].view(B, 32, 33)
        rec_x = obs[:, ENT_END:REC_END].view(B, 24, 8)

        inv_pid = klei_hash_to_bucket(ids[:, 0:32], self.prefab_buckets)
        ent_pid = klei_hash_to_bucket(ids[:, 32:64], self.prefab_buckets)
        ent_aid = klei_hash_to_bucket(ids[:, 64:96], self.anim_buckets)
        rec_nid = klei_hash_to_bucket(ids[:, 96:120], self.recipe_buckets)

        self_t = self.self_enc(self_x).unsqueeze(1)  # (B, 1, D)
        inv_t = self.inv_enc(torch.cat([inv_x, self.prefab_emb(inv_pid)], dim=-1))
        ent_t = self.ent_enc(torch.cat([ent_x, self.prefab_emb(ent_pid), self.anim_emb(ent_aid)], dim=-1))
        rec_t = self.rec_enc(torch.cat([rec_x, self.recipe_emb(rec_nid)], dim=-1))

        tokens = torch.cat([self_t, inv_t, ent_t, rec_t], dim=1)  # (B, 89, D)
        pad_mask = torch.cat(
            [
                torch.zeros(B, 1, dtype=torch.bool, device=obs.device),
                inv_x[..., 0] < 0.5,
                ent_x[..., 0] < 0.5,
                rec_x[..., 0] < 0.5,
            ],
            dim=1,
        )
        out = self.trunk(tokens, src_key_padding_mask=pad_mask)
        ctx_in = out[:, 0]
        if hx is None:
            hx = torch.zeros_like(ctx_in)
        ctx = self.gru(ctx_in, hx)
        return ctx, out[:, 1:33], out[:, 33:65], out[:, 65:89], ctx

    def act_and_evaluate(
        self,
        obs: torch.Tensor,
        ids: torch.Tensor,
        masks: torch.Tensor,
        hx: Optional[torch.Tensor] = None,
        actions: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Samples (when `actions is None`) or evaluates exact PPO joint `log_prob` & exact chain-rule `entropy`.

        Exact autoregressive joint entropy (independent of sampled rollout actions, full gradient flow):
            H_joint = H(V)
                    + sum_{v in {0,3,5}} P(V=v) * H(M | V=v)
                    + sum_{v=1..8}       P(V=v) * H(A1 | V=v)
                    + sum_{v in {6,7}}   P(V=v) * sum_{s=0..31} P(A1=s | V=v) * H(A2 | V=v, A1=s)
        """
        B = obs.shape[0]
        D = self.d_model
        dev = obs.device
        b_idx = torch.arange(B, device=dev)

        m = masks > 0
        move_m = m[:, MASK_MOVE_SL]                  # (B, 9)
        verb_m = m[:, MASK_VERB_SL]                  # (B, 9)
        wpri_m = m[:, MASK_WPRI_SL]                  # (B, 32)
        wsec_m = m[:, MASK_WSEC_SL]                  # (B, 32)
        ieqp_m = m[:, MASK_IEQP_SL]                  # (B, 32)
        iuse_m = m[:, MASK_IUSE_SL]                  # (B, 32)
        idrp_m = m[:, MASK_IDRP_SL]                  # (B, 32)
        iai_m = m[:, MASK_IAI_SL].view(B, 32, 32)    # (B, 32, 32)
        iaw_m = m[:, MASK_IAW_SL].view(B, 32, 32)    # (B, 32, 32)
        crft_m = m[:, MASK_CRFT_SL]                  # (B, 24)
        iai_src_m = iai_m.any(dim=-1)                # (B, 32)
        iaw_src_m = iaw_m.any(dim=-1)                # (B, 32)

        ctx, inv_tok, ent_tok, rec_tok, next_hx = self.encode(obs, ids, hx)
        scale = D ** -0.5

        # Validate supplied actions strictly BEFORE integer conversion (`F-046`)
        act_i64: Optional[torch.Tensor] = None
        if actions is not None:
            if not isinstance(actions, torch.Tensor):
                raise TypeError(f"actions must be a torch.Tensor, got {type(actions).__name__}")
            if actions.dtype not in _ACCEPTED_ACTION_INT_DTYPES:
                raise TypeError(
                    f"actions must have an integer dtype (not bool/float), got {actions.dtype}"
                )
            if actions.ndim != 2 or actions.shape != (B, 4):
                raise ValueError(f"actions shape must be {(B, 4)}, got {tuple(actions.shape)}")
            act_i64 = actions.to(torch.int64)

        # 1. Verb distribution over all 9 verbs (0..=8)
        verb_lp, verb_p, ent_verb = masked_log_probs_and_entropy(self.verb_head(ctx), verb_m)
        if act_i64 is None:
            verb = verb_p.argmax(dim=-1) if deterministic else Categorical(probs=verb_p).sample()
        else:
            verb = act_i64[:, 1]
            if bool(((verb < 0) | (verb >= 9)).any().item()) or not bool(
                verb_m[b_idx, verb.clamp(0, 8)].all().item()
            ):
                raise ValueError("supplied verb violates verb_mask")
        lp_verb = verb_lp[b_idx, verb]

        # 2. Move distributions for ALL 3 move-active verbs: NONE=0, INV_EQUIP=3, INV_DROP=5
        move_verbs = torch.tensor([0, 3, 5], dtype=torch.long, device=dev)
        mv_v_emb = self.verb_emb(move_verbs).unsqueeze(0).expand(B, 3, D)
        mv_ctx = ctx.unsqueeze(1).expand(B, 3, D)
        mv_logits_all = self.move_head(torch.cat([mv_ctx, mv_v_emb], dim=-1))  # (B, 3, 9)
        mv_mask_all = move_m.unsqueeze(1).expand(B, 3, 9)
        mv_active_all = verb_m[:, move_verbs]                                  # (B, 3)
        mv_lp_all, mv_p_all, mv_ent_all = masked_log_probs_and_entropy(
            mv_logits_all, mv_mask_all, active_rows=mv_active_all
        )
        expected_ent_move = (verb_p[:, move_verbs] * mv_ent_all).sum(dim=-1)

        move_active = (verb == 0) | (verb == 3) | (verb == 5)
        mv_slot = torch.where(verb == 0, 0, torch.where(verb == 3, 1, 2))
        sel_mv_p = mv_p_all[b_idx, mv_slot]
        sel_mv_lp = mv_lp_all[b_idx, mv_slot]
        if act_i64 is None:
            move_raw = sel_mv_p.argmax(dim=-1) if deterministic else Categorical(probs=sel_mv_p).sample()
            move_dir = torch.where(move_active, move_raw, torch.zeros_like(move_raw))
        else:
            move_dir = act_i64[:, 0]
            if bool(((move_dir < 0) | (move_dir >= 9)).any().item()) or bool(
                (move_active & ~move_m[b_idx, move_dir.clamp(0, 8)]).any().item()
            ):
                raise ValueError("supplied move_dir violates move_mask")
        lp_move = torch.where(
            move_active,
            sel_mv_lp[b_idx, move_dir.clamp(0, 8)],
            torch.zeros_like(lp_verb),
        )

        # 3. Pointer arg1 distributions for ALL 8 non-zero verbs (1..=8)
        arg1_verbs = torch.arange(1, 9, dtype=torch.long, device=dev)
        a1_v_emb = self.verb_emb(arg1_verbs).unsqueeze(0).expand(B, 8, D)
        a1_ctx = ctx.unsqueeze(1).expand(B, 8, D)
        q1_all = self.arg1_q(torch.cat([a1_ctx, a1_v_emb], dim=-1))  # (B, 8, D)

        ent_k = self.arg1_ent_k(ent_tok)           # (B, 32, D)
        ieqp_k = self.inv_equip_head(inv_tok)      # (B, 32, D)
        iuse_k = self.inv_use_head(inv_tok)        # (B, 32, D)
        inv_k = self.arg1_inv_k(inv_tok)           # (B, 32, D)
        rec_k = self.arg1_rec_k(rec_tok)           # (B, 24, D)

        l_wpri = torch.bmm(q1_all[:, 0:1], ent_k.transpose(1, 2)).squeeze(1) * scale
        l_wsec = torch.bmm(q1_all[:, 1:2], ent_k.transpose(1, 2)).squeeze(1) * scale
        l_ieqp = torch.bmm(q1_all[:, 2:3], ieqp_k.transpose(1, 2)).squeeze(1) * scale
        l_iuse = torch.bmm(q1_all[:, 3:4], iuse_k.transpose(1, 2)).squeeze(1) * scale
        l_idrp = torch.bmm(q1_all[:, 4:5], inv_k.transpose(1, 2)).squeeze(1) * scale
        l_iai1 = torch.bmm(q1_all[:, 5:6], inv_k.transpose(1, 2)).squeeze(1) * scale
        l_iaw1 = torch.bmm(q1_all[:, 6:7], inv_k.transpose(1, 2)).squeeze(1) * scale
        l_crft = F.pad(torch.bmm(q1_all[:, 7:8], rec_k.transpose(1, 2)).squeeze(1) * scale, (0, 8), value=0.0)

        a1_logits_all = torch.stack(
            [l_wpri, l_wsec, l_ieqp, l_iuse, l_idrp, l_iai1, l_iaw1, l_crft], dim=1
        )  # (B, 8, 32)
        a1_mask_all = torch.stack(
            [wpri_m, wsec_m, ieqp_m, iuse_m, idrp_m, iai_src_m, iaw_src_m, F.pad(crft_m, (0, 8), value=False)],
            dim=1,
        )  # (B, 8, 32)
        a1_lp_all, a1_p_all, a1_ent_all = masked_log_probs_and_entropy(
            a1_logits_all, a1_mask_all, active_rows=verb_m[:, 1:9]
        )
        expected_ent_arg1 = (verb_p[:, 1:9] * a1_ent_all).sum(dim=-1)

        has_arg1 = verb != 0
        a1_slot = (verb - 1).clamp(0, 7)
        sel_a1_p = a1_p_all[b_idx, a1_slot]
        sel_a1_lp = a1_lp_all[b_idx, a1_slot]
        sel_a1_m = a1_mask_all[b_idx, a1_slot]
        if act_i64 is None:
            a1_raw = sel_a1_p.argmax(dim=-1) if deterministic else Categorical(probs=sel_a1_p).sample()
            arg1 = torch.where(has_arg1, a1_raw, torch.zeros_like(a1_raw))
        else:
            arg1 = act_i64[:, 2]
            if bool(((arg1 < 0) | (arg1 >= 32)).any().item()) or bool(
                (has_arg1 & ~sel_a1_m[b_idx, arg1.clamp(0, 31)]).any().item()
            ) or bool((~has_arg1 & (arg1 != 0)).any().item()):
                raise ValueError("supplied arg1 violates legal mask or nonzero-unused rule")
        lp_arg1 = torch.where(
            has_arg1,
            sel_a1_lp[b_idx, arg1.clamp(0, 31)],
            torch.zeros_like(lp_verb),
        )

        # 4. Pointer arg2 distributions for ALL (v in {6,7}, src in 0..31)
        a2_verbs = torch.tensor([6, 7], dtype=torch.long, device=dev)
        a2_v_emb = self.verb_emb(a2_verbs).view(1, 2, 1, D).expand(B, 2, 32, D)
        a2_ctx = ctx.view(B, 1, 1, D).expand(B, 2, 32, D)
        a2_src = inv_tok.unsqueeze(1).expand(B, 2, 32, D)
        q2_all = self.arg2_q(torch.cat([a2_ctx, a2_v_emb, a2_src], dim=-1))  # (B, 2, 32, D)

        inv2_k = self.arg2_inv_k(inv_tok)  # (B, 32, D)
        ent2_k = self.arg2_ent_k(ent_tok)  # (B, 32, D)
        l_a2_v6 = torch.bmm(q2_all[:, 0], inv2_k.transpose(1, 2)) * scale    # (B, 32, 32)
        l_a2_v7 = torch.bmm(q2_all[:, 1], ent2_k.transpose(1, 2)) * scale    # (B, 32, 32)
        a2_logits_all = torch.stack([l_a2_v6, l_a2_v7], dim=1)               # (B, 2, 32, 32)
        a2_mask_all = torch.stack([iai_m, iaw_m], dim=1)                     # (B, 2, 32, 32)
        a2_active_all = torch.stack(
            [verb_m[:, 6:7] & iai_src_m, verb_m[:, 7:8] & iaw_src_m], dim=1
        )  # (B, 2, 32)
        a2_lp_all, a2_p_all, a2_ent_all = masked_log_probs_and_entropy(
            a2_logits_all, a2_mask_all, active_rows=a2_active_all
        )
        # Weight H(A2 | V=v, A1=s) by P(A1=s | V=v) and P(V=v)
        expected_ent_arg2_given_v = (a1_p_all[:, 5:7, :] * a2_ent_all).sum(dim=-1)  # (B, 2)
        expected_ent_arg2 = (verb_p[:, 6:8] * expected_ent_arg2_given_v).sum(dim=-1)

        has_arg2 = (verb == 6) | (verb == 7)
        a2_slot = (verb - 6).clamp(0, 1)
        sel_a2_p = a2_p_all[b_idx, a2_slot, arg1.clamp(0, 31)]
        sel_a2_lp = a2_lp_all[b_idx, a2_slot, arg1.clamp(0, 31)]
        sel_a2_m = a2_mask_all[b_idx, a2_slot, arg1.clamp(0, 31)]
        if act_i64 is None:
            a2_raw = sel_a2_p.argmax(dim=-1) if deterministic else Categorical(probs=sel_a2_p).sample()
            arg2 = torch.where(has_arg2, a2_raw, torch.zeros_like(a2_raw))
        else:
            arg2 = act_i64[:, 3]
            if bool(((arg2 < 0) | (arg2 >= 32)).any().item()) or bool(
                (has_arg2 & ~sel_a2_m[b_idx, arg2.clamp(0, 31)]).any().item()
            ) or bool((~has_arg2 & (arg2 != 0)).any().item()):
                raise ValueError("supplied arg2 violates legal mask or nonzero-unused rule")
        lp_arg2 = torch.where(
            has_arg2,
            sel_a2_lp[b_idx, arg2.clamp(0, 31)],
            torch.zeros_like(lp_verb),
        )

        # Exact masked autoregressive joint log-probability & exact action-independent joint entropy
        joint_log_prob = lp_verb + lp_move + lp_arg1 + lp_arg2
        joint_entropy = ent_verb + expected_ent_move + expected_ent_arg1 + expected_ent_arg2
        out_actions = torch.stack([move_dir, verb, arg1, arg2], dim=-1).to(torch.uint8)
        value = self.value_head(ctx).to(torch.float32).squeeze(-1)

        return {
            "actions": out_actions,
            "log_prob": joint_log_prob,
            "entropy": joint_entropy,
            "value": value,
            "next_hx": next_hx,
        }
```

### 7.3 Minimal Rollout Collection Skeleton

The snippet below is a **minimal inference/rollout collection skeleton** for `SpiderCombat` under `torch.no_grad()` (it omits GAE advantage computation, PPO importance-sampling ratio / clipping, value-loss scaling, optimizer updates, and multi-scenario evaluation harnesses, which belong in the trainer script):

```python
# Minimal rollout collection skeleton (reset hidden state on done == 1)
pool = DstNativePool("target/release/libdst_rl.dylib", num_envs=64, scenario=DstNativePool.SPIDER_COMBAT, seed=42)
policy = DstNativeV1Policy()
obs_np, ids_np, mask_np = pool.reset()
hx = torch.zeros(pool.num_envs, policy.d_model)

for step in range(128):
    with torch.no_grad():
        out = policy.act_and_evaluate(
            torch.from_numpy(obs_np),
            torch.from_numpy(ids_np.astype(np.int64)),
            torch.from_numpy(mask_np),
            hx=hx,
        )
    obs_np, ids_np, mask_np, rewards_np, dones_np = pool.step(out["actions"].numpy())
    done_mask = torch.from_numpy(dones_np > 0).unsqueeze(-1)
    hx = torch.where(done_mask, torch.zeros_like(out["next_hx"]), out["next_hx"])

pool.close()
```
