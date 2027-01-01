# Training Inventory Tiers (`T0`–`T5`) — Operator Review Proposal

> **Status:** Draft for operator review (docs only). Once approved, this spec becomes the single source of truth loaded by `sim/dst-rust-sim/crates/dst-rl` via `config/training-inventories.json`.
> **Why this exists:** Live Steam trials (`ag_live_03`) showed that sparse 4–8 item fixed-order training kits cause out-of-distribution slot memorization (e.g., reaching for a `shovel` sitting in slot `16`). Every tier below combines core combat/light gear with realistic survival clutter and **full random slot-order shuffling** across main (`1..15`) and backpack overflow (`1..14`) slots.

---

## 1. Global Randomization & Slot-Shuffling Rules

Applied on every episode reset across all tiers (knobs editable before Phase 1 coding):

| Rule | Proposed Default | Purpose |
| --- | --- | --- |
| **Slot-order shuffle** | **100% of episodes** (Fisher–Yates across all occupied + empty slots in main `1..15` and overflow `1..14`) | Forces the actor to read item features (`weapon_dmg`, `armor_absorb`, `eat_hp`, `light_radius`, `fuel_type`, `tool_mask`, `pct`) instead of memorizing slot indices. |
| **Backpack / main split** | When wearing `backpack` (or `piggyback`), randomly place `25%–55%` of stowed items—including backup armor, weapons, fuels, heals, and tools—inside overflow slots | Prevents assuming combat/light items only live in main slots `1..5`. |
| **Inventory fullness** | Tier-specific `fill_fraction` (`35%–100%` of total slots), with **`15%–25%` full-inventory (0 free main slots)** episodes in `T2–T5` | Trains realistic full-pack looting, swapping, and crafting under slot pressure. |
| **Condition / freshness jitter** | Randomized per item (`pct` in tier bounds); stressed drills sample low armor/light (`12%–25%`) and stale foods (`20%–55%`) | Matches real mid-expedition durability, Ham Bat perish scaling, and stale/fresh food triage. |
| **Night / Caves starting light** | **No free ground lantern.** Wilson starts holding or wearing his own light (`torch`, `lantern`, `minerhat`, or `molehat`), except deliberate dark-pocket drills; when carrying `wormlight`/`wormlight_lesser` or `yellowstaff*`/`opalstaff*`, he may eat glow berries or cast a star/cold light natively | Forces real light-drop, hat-swap, refuel, glow-berry, staff-light, and post-fight recovery discipline. |
| **Low-HP Fight starts** | `20%` of `FightClear`/`TargetMobs` draws start at `35–75 HP` (normal draws `85–150 HP`) | Trains disciplined dodging, armor swaps, and heal timing under pressure without fleeing. |
| **Prefab hydration tag** | Items marked **`*`** are not yet in `dst-sim`'s 122-prefab save-hydration allowlist / offline fixture set and will be verified & added in Phase 1 (`wormlight`, `wormlight_lesser`, `cave_banana`, `cave_banana_cooked`, and `livinglog` already have Lua aliases/anim fixtures in `dst-sim`; `yellowstaff*`/`opalstaff*` need `staffs`/`stafflight` aliases + fixtures) | Keeps Phase 1 hydration scope transparent during review. |

---

## 2. Tier Definitions (`T0`–`T5`)

### `T0` — Day 1–2 Bare Opening
*Use: Early Surface foraging and zero-hit bare-handed / axe / spear skirmishes (`ow_s1_spider_zero_hit`, `ow_s1_catcoon_frog_bee`, `overworld_survival`, undergeared `ow_s2_evade_overwhelmed`).*

- **Target fullness:** `35%–65%` of main slots (`5–10` of `15` slots filled; **no backpack**).
- **Equipped start:**
  - **Hands:** `axe` (`60%`) or `spear` (`40%`), durability `45%–100%` *(swapped with `torch` when dark)*.
  - **Head / Body:** **None** (no armor in `T0`).
- **Core bag items:**
  - Light (always at dusk/night, `50%` during day): `torch` (`25%–100%`) + `twigs` (`2–10`) + `cutgrass` (`2–10`).
  - Food (`1–2` stacks): `carrot` (`1–4`), `berries` (`2–6`), `butterflywings` (`1–3`).
- **Clutter pool** *(sample `2–5` distinct stacks to reach target fullness)*:
  - Tools: `pickaxe` (`35%–100%`), spare `axe` (`20%–80%`).
  - Raw mats: `flint` (`1–8`), `rocks` (`1–10`), `log` (`1–8`), `pinecone` (`1–4`), `seeds`* (`1–6`), `petals`* (`2–8`), `goldnugget` (`1–4`), `silk` (`1–3`).

---

### `T1` — Early Surface (Days 3–10)
*Use: Standard early Surface fights, T1/T2 dens, tallbirds, beefalo, hounds, pigs, merms, marotters, stand-ground & forage (`ow_s1_*`, early `ow_s2_*`).*

- **Target fullness:** `55%–85%` of available slots (`9–13` main, or `13–20` with `backpack`).
- **Equipped start:**
  - **Hands:** `spear` (`60%`) or `axe` (`40%`), durability `35%–100%`.
  - **Head / Body:** `50%` `footballhat` (`25%–100%`) + (`50%` `backpack`, `50%` empty body); `50%` `armorwood` (`25%–100%`) + empty head. *(Stressed/double-armor scenarios equip both or stow a spare.)*
- **Core bag items:**
  - Light: `torch` (`20%–100%`) + `twigs` (`4–20`) + `cutgrass` (`4–20`) *(or `lantern` `30%–100%` + `lightbulb` `2–4` when `force_lantern`)*.
  - Heals/food (`2–3` stacks): `carrot` (`1–6`), `berries` (`2–8`), `butterflywings` (`1–4`), `cookedmeat`* (`1–3`), `healingsalve` (`1–2`), `smallmeat` (`1–3`).
- **Clutter pool** *(sample `4–9` items to reach target fullness)*:
  - Tools (`1–3`): `pickaxe`, `axe` (if holding `spear`), `shovel`*, `hammer`*, `razor`*.
  - Mats (`3–6`): `flint` (`2–15`), `rocks` (`2–20`), `log` (`2–15`), `livinglog` (`1–3`, rare treeguard drop), `goldnugget` (`1–10`), `nitre`* (`1–8`), `charcoal`* (`2–10`), `rope`* (`1–4`), `boards`* (`1–4`), `cutstone`* (`1–3`), `silk` (`1–8`), `spidergland` (`1–4`), `pigskin` (`1–4`), `pinecone` (`1–6`), `beefalowool`* (`1–6`), `stinger`* (`1–4`), `houndstooth`* (`1–4`).
  - Extra food/junk (`0–2`): `monstermeat` (`1–3`), `cookedmonstermeat`* (`1–3`), `red_cap` (`1–3`), `green_cap` (`1–3`), `berries_cooked`* (`2–6`), `carrot_cooked`* (`1–4`), `ash`* (`1–5`), `poop`* (`1–4`).

---

### `T2` — Mid Surface (Days 10–25)
*Use: Clockworks, spider den T2/T3, swamp tentacles, beefalo herd splits, dual shadows, voltgoats, midfight gear/light stress (`ow_s1_tentacle_solo`, `ow_s1_clockwork_single`, `ow_s1_voltgoat`, `ow_s2_*`).*

- **Target fullness:** `65%–100%` of available slots (`15%` full-inventory stress draws).
- **Equipped start:**
  - **Hands:** `hambat` (`65%`, freshness `38%–100%`) or `spear` (`35%`, `35%–100%`).
  - **Head:** `footballhat` (`25%–100%`) *(or `eyebrellahat` for charged voltgoat)*.
  - **Body:** `55%` `backpack`, `45%` `armorwood` (`25%–100%`).
- **Core bag items:**
  - Backup armor (`35%` or `100%` in stressed/trio draws): spare `footballhat` (`50%–100%`) or `armorwood` (`50%–100%`), plus `20%` chance of craft mats (`pigskin` `1–2` + `rope`* `1–2`).
  - Speed swap (`25%`): `cane`.
  - Light: `65%` `lantern` (`20%–100%`) + `lightbulb` (`2–8`); `35%` `torch` (`25%–100%`); plus `twigs` (`4–25`) + `cutgrass` (`4–25`); rare caller staff (`5%` `yellowstaff`* Star Caller's Staff, `2%` `opalstaff`* Moon Caller's Staff, `20%–100%` uses).
  - Heals/food (`2–4` stacks): `perogies` (`2–6`, freshness `30%–100%`), `meat_dried`* (`1–5`, jerky), `smallmeat_dried`* (`1–4`), `honeyham`* (`1–4`), `bonestew`* (`1–2`), `trailmix` (`1–4`), `butterflymuffin` (`1–4`), `meatballs`* (`1–4`), `healingsalve` (`1–3`), `green_cap_cooked`* (`1–4`), `blue_cap_cooked`* (`1–4`).
- **Clutter pool** *(sample `5–11` items to reach target fullness)*:
  - Tools (`2–4`): `axe`, `pickaxe`, `shovel`*, `hammer`*, `razor`*.
  - Seasonal/utility (`0–2`): `thermalstone`*, `umbrella`*, `strawhat`* / `tophat`* / `winterhat`*, `sewing_kit`*.
  - Mats & drops (`4–8`): `flint` (`2–20`), `rocks` (`4–25`), `log` (`4–20`), `goldnugget` (`2–15`), `nitre`* (`2–12`), `charcoal`* (`2–12`), `rope`* (`1–6`), `boards`* (`1–6`), `cutstone`* (`1–4`), `silk` (`2–12`), `spidergland` (`1–6`), `pigskin` (`1–6`), `gears`* (`1–4`), `houndstooth`* (`1–8`), `meat` (`1–4`), `monstermeat` (`1–4`), `cookedmonstermeat`* (`1–3`), `livinglog` (`1–4`), `nightmarefuel`* (`1–6`), `spidereggsack` (`0–1`).

---

### `T3` — Caves Exploration
*Use: Cave spiders, bats, slurtles, bunnymen, mushgnomes, molebats, single/wave depthworms, slurpers, dark light stress, caves stand-ground & forage (`cv_s1_*`, `cv_s2_*` non-Ruins).*

- **Target fullness:** `70%–100%` of available slots (`20%` full-inventory stress draws).
- **Equipped start:**
  - **Hands:** `hambat` (`55%`, `40%–100%`), `tentaclespike` (`25%`, `35%–100%`), or `spear` (`20%`, `40%–100%`). *(Swapped with `lantern` at start if not wearing a light hat.)*
  - **Head:** `footballhat` (`25%–100%`) *(or `minerhat` at start, with `footballhat` stowed in bag)*.
  - **Body:** `60%` `backpack`, `40%` `armorwood` (`25%–100%`).
- **Core bag items:**
  - Backup weapon (`35%`): `spear` or `tentaclespike` or `axe`.
  - Backup armor (`40%`): spare `footballhat` (`50%–100%`) or `armorwood` (`50%–100%`) or `slurtlehat` (`15%`).
  - Speed swap (`25%`): `cane`.
  - Light: `lantern` (`15%–100%`) + `lightbulb` (`3–12`) + `55%` `minerhat` (`20%–100%`) + emergency `torch` (`25%–100%`) + `twigs` (`4–25`) + `cutgrass` (`4–25`); small chance of edible glow light (`10%` `wormlight` `1–2`, `12%` `wormlight_lesser` `1–3`) or caller staff (`8%` `yellowstaff`* Star Caller's Staff, `3%` `opalstaff`* Moon Caller's Staff, `20%–100%` uses).
  - Heals/food (`3–4` stacks): `perogies` (`2–6`), `meat_dried`* (`1–5`, jerky), `honeyham`* (`1–4`), `bonestew`* (`1–2`), `blue_cap` (`2–6`), `blue_cap_cooked`* (`1–5`), `green_cap_cooked`* (`1–4`), `meatballs`* (`1–4`), `cave_banana` (`1–5`), `cave_banana_cooked` (`1–4`), `healingsalve` (`1–3`).
- **Clutter pool** *(sample `6–12` items to reach target fullness)*:
  - Tools (`2–4`): `pickaxe`, `axe`, `shovel`*, `hammer`*.
  - Cave mats & drops (`5–9`): `rocks` (`4–30`), `flint` (`2–20`), `goldnugget` (`2–15`), `nitre`* (`2–12`), `log` (`2–15`), `livinglog` (`1–4`, Mushgnome/forest haul), `rope`* (`1–6`), `silk` (`2–12`), `pigskin` (`1–5`), `guano`* (`1–6`), `foliage`* (`1–6`), `batwing`* (`1–4`), `slurtleslime`* (`1–6`), `green_cap` (`1–4`), `red_cap` (`1–3`), `monstermeat` (`1–4`), `cookedmonstermeat`* (`1–3`), `nightmarefuel`* (`1–8`), `cutstone`* (`1–4`), `boards`* (`1–4`).

---

### `T4` — Deep Ruins Combat
*Use: Ruins clockworks, shadow monkeys, slurper+shadow, dual nightmare shadows, Ruins disaster escapes (`cv_s1_shadow_monkey_single`, `cv_s1_ruins_clockwork_single`, `cv_s2_ruins_clockwork_pair`, `cv_s2_slurper_shadow`, `cv_s2_shadow_pair`, `cv_s2_evade_ruins_disaster`).*

- **Target fullness:** `75%–100%` of available slots (`25%` full-inventory stress draws).
- **Equipped start:**
  - **Hands:** `hambat` (`45%`, `45%–100%`), `ruins_bat` (`40%`, `35%–100%`), or `tentaclespike` (`15%`, `40%–100%`).
  - **Head:** `footballhat` (`65%`, `25%–100%`) or `ruinshat` (`35%`, `25%–100%`). *(May start wearing `minerhat`/`molehat` with combat helm stowed.)*
  - **Body:** `50%` `backpack` (or `piggyback`* `10%`), `30%` `armorwood`, `20%` `armormarble`.
- **Core bag items:**
  - Backup armor (`55%`): spare `footballhat` / `ruinshat` / `armorwood` (`45%–100%`), plus `25%` helmet craft mats (`pigskin` `1–3` + `rope`* `1–3`).
  - Speed / utility swaps: `cane` (`30%`), `yellowamulet` (`25%`, `30%–100%`), `panflute` (only on scenarios allowing Pan Flute drills).
  - Light: `lantern` (`15%–100%`) + `lightbulb` (`3–14`) + (`50%` `minerhat`, `50%` `molehat`, `25%–100%`) + `torch` + `twigs`/`cutgrass`; small chance of glow berries (`12%` `wormlight` `1–2`, `12%` `wormlight_lesser` `1–3`) or caller staff (`12%` `yellowstaff`* Star Caller's Staff, `5%` `opalstaff`* Moon Caller's Staff, `20%–100%` uses).
  - Heals/food (`3–5` stacks): `perogies` (`2–8`), `meat_dried`* (`2–6`, jerky), `honeyham`* (`1–4`), `bonestew`* (`1–2`), `blue_cap` (`2–6`), `blue_cap_cooked`* (`1–5`), `green_cap_cooked`* (`1–5`), `meatballs`* (`1–4`), `cave_banana` (`1–5`), `cave_banana_cooked` (`1–4`), `cutlichen`* (`1–5`), `bandage`* / `healingsalve` (`1–3`).
- **Clutter pool** *(sample `6–13` items to reach target fullness)*:
  - Tools (`2–4`): `pickaxe`, `axe`, `shovel`*, `hammer`*.
  - Ruins loot & mats (`6–10`): `thulecite`* (`2–14`), `thulecite_pieces`* (`2–16`), `nightmarefuel`* (`3–20`), `gears`* (`1–8`), `redgem`* / `bluegem`* / `purplegem`* / `orangegem`* / `yellowgem`* / `greengem`* (`1–4` each), `rocks` (`4–30`), `flint` (`2–20`), `goldnugget` (`2–15`), `cutstone`* (`1–6`), `rope`* (`1–6`), `silk` (`2–10`), `slurper_pelt`* (`1–4`), `livinglog` (`1–6`), `monstermeat` (`1–4`), `cookedmonstermeat`* (`1–3`).

---

### `T5` — Endgame / Ancient Guardian Arrival
*Use: `ancient_guardian` (`dst_guardian_rooms_v2` quake+spawner rooms) and future boss encounters.*

Modeled directly on what Wilson actually carries after a Ruins rush into the Labyrinth (fixing the `ag_live_03` packed-bag OOD gap):

- **Target fullness:** `80%–100%` of available slots (`30%` full-inventory stress draws, across `15` main + `8` backpack = `23` slots, or `15` main when wearing body armor).
- **Equipped start:**
  - **Hands:** `hambat` (`65%`, `50%–100%`) or `ruins_bat` (`35%`, `40%–100%`) *(swapped with `lantern` at start when not wearing `minerhat`/`molehat`)*.
  - **Head:** `footballhat` (`70%`, `40%–100%`) or `ruinshat` (`30%`, `40%–100%`).
  - **Body:** `50%` `backpack` (with `armorwood` or `armormarble` stowed inside main/overflow for boss swap), `35%` `armorwood` (`40%–100%`), `15%` `armormarble` (`40%–100%`).
- **Core bag items:**
  - Backup armor (`1–2` pieces): spare `footballhat` (`60%–100%`), `armorwood` (`60%–100%`), plus `40%` chance of mid-fight helmet craft mats (`pigskin` `1–4` + `rope`* `1–4`).
  - Backup weapon (`35%`): `tentaclespike` or `spear` or second `hambat` (`60%–100%`).
  - Mobility (`35%` `cane`, `25%` `yellowamulet` `35%–100%`).
  - Light: `lantern` (`20%–100%`) + `lightbulb` (`4–16`) + `minerhat` or `molehat` (`25%–100%`) + `torch` (`30%–100%`) + `twigs` (`4–20`) + `cutgrass` (`4–20`); small chance of glow berries (`12%` `wormlight` `1–2`, `10%` `wormlight_lesser` `1–3`) or caller staff (`15%` `yellowstaff`* Star Caller's Staff, `6%` `opalstaff`* Moon Caller's Staff, `20%–100%` uses).
  - Heals/food (`3–5` stacks): `perogies` (`3–8`), `meat_dried`* (`2–6`, jerky), `honeyham`* (`1–4`), `bonestew`* (`1–2`), `blue_cap` (`2–8`), `blue_cap_cooked`* (`1–5`), `green_cap_cooked`* (`0–5`), `meatballs`* (`1–4`), `cave_banana` (`1–5`), `cave_banana_cooked` (`1–4`), `cutlichen`* (`0–5`), `healingsalve` / `bandage`* (`1–4`).
- **Clutter pool** *(sample `6–14` items to reach `80%–100%` fullness; randomly shuffled across main + backpack)*:
  - Expedition tools (`2–4`): `pickaxe`, `axe`, `shovel`*, `hammer`*, `razor`*.
  - Labyrinth / Ruins haul (`6–11`): `flint` (`2–20`), `rocks` (`4–30`), `goldnugget` (`2–20`), `nitre`* (`1–10`), `log` (`2–15`), `livinglog` (`1–6`), `rope`* (`1–6`), `boards`* (`1–4`), `cutstone`* (`1–6`), `silk` (`2–12`), `pigskin` (`1–4`), `thulecite`* (`2–16`), `thulecite_pieces`* (`2–16`), `nightmarefuel`* (`4–20`), `gears`* (`1–8`), random gems (`redgem`* / `bluegem`* / `purplegem`* / `orangegem`* / `yellowgem`* / `greengem`*, `1–4`), `monstermeat` / `cookedmonstermeat`* / `smallmeat` / `meat` (`1–4`, mixed freshness).
- **Realistic Arrival Sanity & Shadow Co-Spawn Mix (`ancient_guardian`):**
  - **`65%` Low-Sanity Ruins Arrival (`sanity` sampled uniformly in `20–95` / `10%–47.5%`):** Matches realistic Labyrinth arrival after darkness + nightmare/sanity auras. Natural or co-spawned `crawlinghorror` / `terrorbeak` (1 active shadow at a time, staggered) engages alongside Ancient Guardian; Wilson must juggle pillar stuns, shadow kiting, and sanity food (`green_cap_cooked`*, `blue_cap` tradeoffs) without wasting light or getting corner-pinned.
  - **`35%` Moderate/High Sanity Arrival (`sanity` `110–190` / `55%–95%`):** Preserves clean boss-mechanics evaluation and direct apples-to-apples comparison against prior AG baselines.

---

## 3. Scenario → Tier Mapping Summary

| Tier | Default Scenarios |
| --- | --- |
| **`T0`** | `overworld_survival`, `spider_combat`, `ow_s1_spider_zero_hit`, `ow_s1_catcoon_frog_bee` (50%), `ow_s2_evade_overwhelmed` (undergeared draws) |
| **`T1`** | `ow_s1_spider_warrior`, `ow_s1_spider_den_t1`, `ow_s1_tallbird` (50%), `ow_s1_beefalo` (50%), `ow_s1_hound_types` (50%), `ow_s1_pig_werepig` (50%), `ow_s1_merm_swamp` (50%), `ow_s1_marotter` (50%), `ow_s1_catcoon_frog_bee` (50%), `ow_s2_hounds_with_pigs` (50%), `ow_s2_forage_scavenge`, `ow_s2_stand_ground` (50%) |
| **`T2`** | `ow_s1_tentacle_solo`, `ow_s1_clockwork_single`, `ow_s1_shadow_surface`, `ow_s1_voltgoat`, `ow_s1_{tallbird,beefalo,hound_types,pig_werepig,merm_swamp,marotter}` (50%), `ow_s2_spider_pack_den`, `ow_s2_spider_den_t2`, `ow_s2_spider_den_t3`, `ow_s2_beefalo_herd_split`, `ow_s2_clockwork_pair`, `ow_s2_clockwork_trio_hambat`, `ow_s2_swamp_tentacle_hazard`, `ow_s2_marotter_coast_pair`, `ow_s2_killerbee_frog_group`, `ow_s2_shadow_pair`, `ow_s2_midfight_gear_light`, `ow_s2_stand_ground` (50%) |
| **`T3`** | `caves_survival`, `cv_s1_{cave_spiders,bat_group,slurtle_snurtle,bunnyman_solo,mushgnome,molebat,worm_single,shadow_nightmare}`, `cv_s2_{cave_spider_corridor,dropperweb_avoid,bunnyman_meat_avoid,depthworm_wave (50%),dark_light_stress (50%),stand_ground_caves,forage_caves}` |
| **`T4`** | `cv_s1_{slurper (50%),shadow_monkey_single,ruins_clockwork_single}`, `cv_s2_{depthworm_wave (50%),ruins_clockwork_pair,slurper_shadow,shadow_pair,dark_light_stress (50%),evade_ruins_disaster}` |
| **`T5`** | `ancient_guardian` (plus future seasonal/raid bosses) |

---

## 4. Operator Review Checklist (Edit Directly Before Phase 1)

Before we encode this into `config/training-inventories.json` and hydrate the `*` clutter prefabs in Phase 1:
1. **Weapon / armor mix:** Any weapons, armor, or hats missing or over-represented in `T0`–`T5` (e.g., `darksword`*, `glasscutter`*, `batbat`*, `armorsnurtleshell`*, `krampus_sack`*, `footballhat` vs `ruinshat` ratios)?
2. **Clutter fullness:** Are `35–65%` (`T0`), `55–85%` (`T1`), `65–100%` (`T2`), `70–100%` (`T3`), `75–100%` (`T4`), and `80–100%` (`T5`) realistic for how full your bags are at each stage?
3. **AG sanity split:** Is **`65%` low-sanity (`10%–47.5%`, shadow co-spawns) / `35%` moderate-high sanity** the right mix for `T5` Ancient Guardian?
4. **Food / heal mix:** `meat_dried`* / `smallmeat_dried`*, `honeyham`*, `bonestew`*, `cookedmonstermeat`*, `blue_cap_cooked`*, `cave_banana` / `cave_banana_cooked`, and `wormlight` / `wormlight_lesser` are now included — any other foods or heals to add or adjust?
