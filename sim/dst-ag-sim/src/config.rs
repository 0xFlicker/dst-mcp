//! Clean-room DST build 768736 tuning constants, Day 9.74 World 7 kit,
//! domain randomization config, and immutable schema/engine fingerprinting.
//!
//! Provenance note: Constants below were verified in memory against the local
//! DST build 768736 `scripts.zip` (`tuning.lua`, `prefabs/minotaur.lua`,
//! `stategraphs/SGminotaur.lua`, `brains/minotaurbrain.lua`,
//! `prefabs/bigshadowtentacle.lua`, `stategraphs/SGbigshadowtentacle.lua`,
//! `prefabs/ruins_cavein_obstacle.lua`, `prefabs/mininglantern.lua`,
//! `prefabs/flower_cave.lua`, `prefabs/torch.lua`, `prefabs/torchfire_common.lua`,
//! `prefabs/fire.lua`, `standardcomponents.lua`, `components/grue.lua`,
//! `components/shadowcreaturespawner.lua`, `stategraphs/SGshadowcreature.lua`,
//! `prefabs/shadowcreature.lua`, `components/health.lua`, `prefabs/spider.lua`,
//! `stategraphs/SGspider.lua`, `prefabs/dropperweb.lua`, `prefabs/lightbulb.lua`,
//! `stategraphs/SGwilson.lua`, `actions.lua`) plus empirical
//! `.local/human-demos/run-01..10.jsonl` (~67.7k frames) and `mod/modmain.lua`.
//! No Klei source code is copied into this repository.

pub const ENGINE_NAME: &str = "dst-ag-sim";
pub const ENGINE_VERSION: &str = "0.2.0";
pub const DST_TARGET_BUILD: &str = "768736";
/// Monotonic simulator transition-semantics revision mixed into `engine_fingerprint()`.
/// Bump whenever transition logic changes even if numeric constants in `config.rs` do not:
/// - rev 2: build 768736 AttackAg pursuit, flinch retreat cancel, pure-STOP chain cancel,
///   zero-direction verb stop, and Condvar worker-pool panic recovery.
/// - rev 3: build 768736 minotaurbrain (`ChaseAndRam`, `rammed` 3s cooldown, `hasrammed` close-bite,
///   `closetopillar`, `shouldjumpattack` 0..15u + pillar-between + cooldown rule, `gore` finisher,
///   stutter-step walk, mid-air leap interpolation) + `ruins_cavein_obstacle` settle passthrough.
/// - rev 4: exact 15-tick `ruins_cavein_obstacle` settle & periodic `OnUpdateObstacleSize`
///   cadence plus tick-exact AG cooldown expiration (`atk_cd`, `rammed_cd`, `leap_cd`).
/// - rev 5: solid cooldown-pillar tangential sliding during `AgState::Charge` (plus surface
///   projection on ready permanent pillar slams), `atk_cd`-gated 4.10u running `Gore`
///   (`minotaur.lua` `SetRange(3.6, 4.6)` + `chaseandram.lua` `combat:TryAttack()`), and
///   105-tick (3.5s) max `Charge` run duration (`5.0s MAX_CHASE_TIME - 1.5s paw_loop`).
/// - rev 6: resolve solid cooldown-pillar contact before testing ready cave-in/pillar hits
///   so simultaneous contact never leaves AG embedded in a solid cooldown pillar.
/// - rev 7: model burning-AG `MakeLargePropagator` fire proximity damage on Wilson
///   (`damagerange=3.0u`, `heatoutput * pvp_damagemod = 3.875` unarmored HP/s after
///   `1.0s` `fire_timestart`, `1.5s` out-of-range decay), verified against `propagator.lua`,
///   `health.lua`, and Live Trial #4 (`rl-r5mps-trial-04.jsonl`).
/// - rev 8: enforce Klei `SGwilson.lua` / `inventory.lua` attack-cancellation & busy rules:
///   non-attack movement, `Equip*` hand swaps (`equip`/`unequip` events), and `DropLantern` /
///   `PickupLantern` (`doshortaction`, 6 ticks busy) all interrupt an active swing via
///   `exit_swing()` (`CancelAttack()` before Frame 8) and require `!player.is_busy()`.
/// - rev 9: model Klei `flower_cave.lua` `MakeMediumBurnable` + `MakeSmallPropagator` fire
///   ignition/spread/permanent burnout from burning AG (`minotaur.lua` `MakeLargePropagator`),
///   plus vanilla empty-hand `CraftTorch` auto-equip, verified against Live Trial #8
///   (`rl-gru256-v8-trial-01.jsonl`).
/// - rev 10: mirror Klei `minotaur.lua:209,481-484` + `minotaurbrain.lua:70-102` + `quaker.lua`:
///   (a) `ChaseAndRam` arms during `stun_pst` and preempts `shouldjumpattack` on `stun_pst` exit
///   when ram-eligible (`0/204` leaps straight out of `stun_pst` in `run-01..10.jsonl`, `0/13` in
///   Trial #11); (b) permanent pillar slams trigger `ms_miniquake` (`20` falling debris over `2.5s`
///   within `20u` linear radius, `1.40s` fall, `2.0u` impact radius, `20` raw dmg + flinch).
/// - rev 11: replace flat `48x47.6u` arena box with exact empirical Day 9.74 World 7 tapered
///   passable footprint (including the `z in [538.5, 541.5)` south notch at `x=-638.5`), plus
///   procedural Ruins island randomization under `randomize=true` (tapered/notched void edges,
///   tight cliffs behind 1-2 pillars, variable flower_cave counts/placements, randomized entry
///   connector side, and solid perimeter blockers reflected in collision & `clearance_8dir`).
/// - rev 12: exact Klei `SGbigshadowtentacle.lua` bait-despawn timing (`atk_pre` 0.95s,
///   `atk_loop + atk_idle` 120 ticks / 4.00s with hits at Frame 7 & Frame 17 and attack tag
///   removed at Frame 18, transitioning to `attack_post` `atk_pst` 2.10s -> `Remove()` when
///   Wilson steps outside `6.0u` instead of returning to 30s `Active`), enabling safe tentacle
///   baiting to clear Phase 2 tentacles ~4x faster (`~7.1s` vs `31.2s`).
/// - rev 13: configurable proper-kit starting supplies (`start_hambat_freshness`, `start_bluecaps`),
///   native-Lua `15 Hz` cadence (`ticks_per_step` in `1..=6`, default `3`), and optional live-exact
///   AG spawn wake-up (`idle -> taunt` ~3.0s / approach <= 14.0u, eliminating opening-charge parity gap).
/// - rev 14: Greater Glowberries (`wormlight` 240s/+11 HP/+25 hun/-10 san, 84s clear vision) +
///   Lesser Glowberries (+3 HP), diverse Ruins-rush loadouts (`ruins_bat` 59.5/200/1.10x speed,
///   `nightsword` 68/100/-20 san/min, `glasscutter` 68/75/0.5x shadow wear; `ruinshat` 90%/840,
///   `armorruins` 90%/1260/+3.33 san/min, `ruinshat+armorruins` 90%/2100, `armorwood` 80%/315;
///   `pierogi` +40 HP/+5 san/+37.5 hun), authentic `WalledGarden` perimeter `wall_ruins` clusters,
///   10% tight-cliff rate, and `charges_started` telemetry for exact charge->stun conversion tracking.
pub const SIM_SEMANTICS_REV: u32 = 14;

/// Simulation tick rate: 30 Hz (dt = 1/30 s).
pub const TICK_RATE_HZ: u32 = 30;
pub const DT: f32 = 1.0 / 30.0;

/// Policy decision rate: 10 Hz (3 simulation ticks per policy step).
pub const TICKS_PER_ACTION: u32 = 3;
pub const ACTION_DT: f32 = (TICKS_PER_ACTION as f32) * DT;

/// Fixed ego-centric camera-invariant observation vector size.
pub const OBS_DIM: usize = 196;
pub const MOVE_ACTIONS: usize = 17; // 0 = STOP/HOLD, 1..16 = 16 compass directions
pub const VERB_ACTIONS: usize = 18; // 0..17 discrete action head

/// Default episode timeout (900 simulated seconds = 27,000 ticks = 9,000 policy steps).
pub const MAX_EPISODE_SECS: f32 = 900.0;
pub const MAX_EPISODE_TICKS: u32 = 900 * TICK_RATE_HZ;

// ---------------------------------------------------------------------------
// Wilson vitals, movement, combat & kit (Day 9.74 World 7 checkpoint)
// ---------------------------------------------------------------------------
pub const WILSON_MAX_HP: f32 = 150.0;
pub const WILSON_MAX_HUNGER: f32 = 150.0;
pub const WILSON_MAX_SANITY: f32 = 200.0;
pub const WILSON_MOVE_SPEED: f32 = 6.0;
pub const WILSON_PHYSICS_RADIUS: f32 = 0.5;
pub const WILSON_BASE_ATTACK_RANGE: f32 = 2.0; // TUNING.DEFAULT_ATTACK_RANGE = 2 (tuning.lua + player_common.lua; AG 2.2 -> 4.20u)
pub const WILSON_MIN_ATTACK_PERIOD: f32 = 14.0 / 30.0; // Empirical p50=0.47s (n=753, run-01..06)
pub const WILSON_HIT_FRAME_SECS: f32 = 8.0 / 30.0; // Frame 8 impact (~0.267 s)
pub const WILSON_CHAIN_FRAME_SECS: f32 = 14.0 / 30.0; // Frame 14 chain window (~0.467 s, empirical p50=0.47s)
pub const WILSON_FLINCH_SECS: f32 = 7.0 / 30.0; // ~0.233 s hit-flinch window
pub const WILSON_HUNGER_DRAIN_PER_SEC: f32 = 75.0 / 480.0; // 75 hunger / 480 s day
pub const WILSON_CAVE_SANITY_DRAIN_PER_SEC: f32 = 100.0 / (60.0 * 20.0); // SANITY_NIGHT_LIGHT = -5.0/min (tuning.lua)
pub const WILSON_NIGHT_SANITY_DRAIN_PER_SEC: f32 = 100.0 / (60.0 * 2.0); // SANITY_NIGHT_DARK = -50.0/min (tuning.lua)
pub const SANITYAURA_MED_PER_SEC: f32 = 100.0 / (30.0 * 5.0); // -40/min (bigshadowtentacle.lua)
pub const SANITYAURA_LARGE_PER_SEC: f32 = 100.0 / (30.0 * 2.0); // -100/min (shadowcreature.lua when crazy)

pub const HAMBAT_BASE_DAMAGE: f32 = 59.5;
pub const HAMBAT_SPOIL_SECS: f32 = 10.0 * 480.0; // 10 days = 4800 s
pub const HAMBAT_MIN_MULT: f32 = 0.5; // 59.5 * (0.5 + 0.5 * freshness)
pub const RUINS_BAT_DAMAGE: f32 = 59.5; // TUNING.RUINS_BAT.DAMAGE = 34 * 1.75 (tuning.lua)
pub const RUINS_BAT_USES: f32 = 200.0; // TUNING.RUINS_BAT.USES = 200
pub const RUINS_BAT_SPEED_MULT: f32 = 1.10; // TUNING.RUINS_BAT.SPEED_MULT = 1.1
pub const NIGHTSWORD_DAMAGE: f32 = 68.0; // TUNING.NIGHTSWORD_DAMAGE = 34 * 2
pub const NIGHTSWORD_USES: f32 = 100.0; // TUNING.NIGHTSWORD_USES = 100
pub const NIGHTSWORD_SANITY_DRAIN_PER_SEC: f32 = 100.0 / 300.0; // -CRAZINESS_MED (-20/min)
pub const GLASSCUTTER_DAMAGE: f32 = 68.0; // TUNING.GLASSCUTTER.DAMAGE = 68
pub const GLASSCUTTER_USES: f32 = 75.0; // TUNING.GLASSCUTTER.USES = 75
pub const GLASSCUTTER_SHADOW_WEAR: f32 = 0.5; // glasscutter.lua shadow_aligned wear = 0.5
pub const UNARMED_DAMAGE: f32 = 10.0;
pub const LANTERN_DAMAGE: f32 = 10.0;
pub const TORCH_DAMAGE: f32 = 17.0;

pub const FOOTBALLHAT_ABSORB: f32 = 0.80; // 80% absorption -> 20% HP damage taken
pub const FOOTBALLHAT_DURABILITY: f32 = 315.0; // Absorbed dmg capacity (matches live trace wear)
pub const ARMORWOOD_ABSORB: f32 = 0.80; // 80% absorption, 315 MP durability
pub const ARMORWOOD_DURABILITY: f32 = 315.0;
pub const RUINSHAT_ABSORB: f32 = 0.90; // ARMOR_RUINSHAT_ABSORPTION = 0.9
pub const RUINSHAT_DURABILITY: f32 = 840.0; // 1200 * 0.7 MP durability modifier
pub const ARMORRUINS_ABSORB: f32 = 0.90; // ARMORRUINS_ABSORPTION = 0.9
pub const ARMORRUINS_DURABILITY: f32 = 1260.0; // 1800 * 0.7 MP durability modifier
pub const ARMORRUINS_SANITY_REGEN_PER_SEC: f32 = 100.0 / (60.0 * 30.0); // DAPPERNESS_MED (+3.33/min)
pub const THULECITE_FULL_DURABILITY: f32 = RUINSHAT_DURABILITY + ARMORRUINS_DURABILITY; // 2100.0 combined 90% pool
pub const FOOTBALLHAT_CRAFT_SECS: f32 = 1.10;
pub const FOOTBALLHAT_RECIPE_PIGSKIN: u32 = 1;
pub const FOOTBALLHAT_RECIPE_GRASS: u32 = 3; // Actually 1 rope = 3 cutgrass

pub const TORCH_CRAFT_SECS: f32 = 1.25;
pub const TORCH_RECIPE_GRASS: u32 = 2;
pub const TORCH_RECIPE_TWIGS: u32 = 2;
pub const TORCH_FULL_SECS: f32 = 75.0; // TORCH_FUEL = night_time * 1.25 (tuning.lua)
pub const TORCH_LIGHT_RADIUS: f32 = 2.0; // TORCH_RADIUS[1] base un-skilled Wilson (tuning.lua)
pub const WILSON_TORCH_FUEL_MULT: f32 = 0.50; // SKILLS.WILSON_TORCH_3 -> 150 s effective torch life
pub const TORCH_SKILL_LIGHT_RADIUS: f32 = 5.0; // TORCH_RADIUS[4] = WILSON_TORCH_6 (tuning.lua)
pub const TORCH_TOSS_CAST_TICKS: u32 = 7; // SGwilson throw_keep_equip Frame 7 release
pub const TORCH_TOSS_TOTAL_TICKS: u32 = 14; // SGwilson throw_keep_equip Frame 14 idle
pub const TORCH_TOSS_RECOVERY_TICKS: u32 = TORCH_TOSS_TOTAL_TICKS - TORCH_TOSS_CAST_TICKS;
pub const TORCH_TOSS_CAST_SECS: f32 = (TORCH_TOSS_CAST_TICKS as f32) / 30.0;
pub const TORCH_TOSS_MOVE_DIST: f32 = 4.0; // Empirical p50=4.01u in run-01..10 (max 8.0u)
pub const TORCH_TOSS_STAND_DIST: f32 = 1.5; // Feet toss when standing still
pub const TORCH_TOSS_SPEED: f32 = 15.0; // torch.lua complexprojectile horizontal speed
pub const TORCH_TOSS_GRAVITY: f32 = -35.0; // torch.lua:481 SetGravity(-35)
pub const TORCH_TOSS_LAUNCH_OFFSET_X: f32 = 0.25; // torch.lua:325 LAUNCH_OFFSET
pub const TORCH_TOSS_LAUNCH_OFFSET_Y: f32 = 1.0; // torch.lua:325 LAUNCH_OFFSET
pub const TORCH_TOSS_LAND_Y: f32 = 0.05; // complexprojectile.lua:207
pub const MAX_GROUND_TORCHES: usize = 4; // Obs serialization slot cap (sim allows arbitrary active torches)
pub const ENTITY_OBS_RANGE: f32 = 30.0; // Shared observation & targeting radius for shadows/spiders
pub const AG_OBS_RANGE: f32 = 48.0; // Shared observation, action-mask & targeting radius for AG
pub const WILSON_SHORT_ACTION_TICKS: u32 = 6; // SGwilson doshortaction Frame 6 (ADDFUEL, PickupTorch, OpenChest)
pub const WILSON_SHORT_ACTION_SECS: f32 = (WILSON_SHORT_ACTION_TICKS as f32) / 30.0;

pub const LANTERN_FULL_SECS: f32 = 468.0; // LANTERN_LIGHTTIME = (night + dusk) * 2.6 = 468 s
pub const LANTERN_GROUND_REFUEL_MIN_SECS: f32 = 0.015 * LANTERN_FULL_SECS; // 7.02 s (> max 2.5s approach + 0.2s short action)
pub const LANTERN_BULB_REFUEL_SECS: f32 = 90.0; // Each lightbulb adds up to 90 s
pub const LANTERN_MAX_RADIUS: f32 = 5.0; // Lerp(3, 5, fuel_pct) (mininglantern.lua)
pub const LANTERN_MIN_RADIUS: f32 = 3.0;
pub const LANTERN_HALF_COMBAT_RADIUS: f32 = 4.0;

pub const GLOWBERRY_DURATION_SECS: f32 = 60.0;
pub const GLOWBERRY_MAX_RADIUS: f32 = 3.0;
pub const GLOWBERRY_CLEAR_VIS_SECS: f32 = 21.0; // Drops <1.95u at ~21.0 s -> CanEntitySeeTarget blinds
pub const GLOWBERRY_LESSER_HP_DELTA: f32 = 3.0; // HEALING_TINY (prefabs/wormlight.lua)
pub const GLOWBERRY_SANITY_DELTA: f32 = -10.0;
pub const GLOWBERRY_HUNGER_DELTA: f32 = 12.5;
pub const GLOWBERRY_EAT_SECS: f32 = 0.75;

pub const WORMLIGHT_GREATER_DURATION_SECS: f32 = 240.0; // seg_time * 8 (tuning.lua:1180)
pub const WORMLIGHT_GREATER_HP_DELTA: f32 = 11.0; // HEALING_MEDSMALL (prefabs/wormlight.lua)
pub const WORMLIGHT_GREATER_HUNGER_DELTA: f32 = 25.0; // CALORIES_MED
pub const WORMLIGHT_GREATER_SANITY_DELTA: f32 = -10.0; // -SANITY_SMALL

pub const BLUECAP_HP_DELTA: f32 = 20.0;
pub const BLUECAP_SANITY_DELTA: f32 = -15.0;
pub const BLUECAP_HUNGER_DELTA: f32 = 12.5;
pub const BLUECAP_EAT_SECS: f32 = 0.85;

pub const PIEROGI_HP_DELTA: f32 = 40.0; // HEALING_LARGE (preparedfoods.lua:perogies)
pub const PIEROGI_SANITY_DELTA: f32 = 5.0; // SANITY_TINY
pub const PIEROGI_HUNGER_DELTA: f32 = 37.5; // CALORIES_LARGE

/// Procedural `WalledGarden` fidelity tuning (`rev 14`, matching `static_layouts/walledgarden.lua`).
pub const PROCEDURAL_TIGHT_CLIFF_PROB: f32 = 0.10; // Reduced from 0.45 -> keeps 3-4 hideable pillars in 90% of eps
pub const PROCEDURAL_WALLEDGARDEN_PROB: f32 = 0.70; // Authentic perimeter `wall_ruins` segments
pub const WALLEDGARDEN_WALL_HALF: f32 = 17.5; // Outside +-12u pillar ring so pillars remain cleanly kiteable
pub const WALLEDGARDEN_WALL_RADIUS: f32 = 0.5;

/// Charlie (grue) darkness attack timing & damage (components/grue.lua + tuning.lua).
/// First strike: 5..10s, repeat: 5..11s; warning at 0.4..0.8 * nextHitTime.
pub const CHARLIE_FIRST_MIN_SECS: f32 = 5.0;
pub const CHARLIE_FIRST_MAX_SECS: f32 = 10.0;
pub const CHARLIE_REPEAT_MIN_SECS: f32 = 5.0;
pub const CHARLIE_REPEAT_MAX_SECS: f32 = 11.0;
pub const CHARLIE_RAW_DAMAGE: f32 = 100.05; // GRUEDAMAGE = 150 * 0.667 (tuning.lua)
pub const CHARLIE_SANITY_DELTA: f32 = -20.0; // -SANITY_MEDLARGE

// ---------------------------------------------------------------------------
// Nominal Day 9.74 World 7 Arena & Starting Kit (empirical run-01..06 extrema)
// ---------------------------------------------------------------------------
pub const ARENA_CENTER_X: f32 = -632.6;
pub const ARENA_CENTER_Z: f32 = 562.7;
pub const ARENA_HALF_X: f32 = 24.0; // Legacy nominal half-extent for replay framing
pub const ARENA_HALF_Z: f32 = 23.8;
/// 64x64 1.0u passability bitgrid covering `[origin, origin + 64)` in X and Z (512 bytes/env).
pub const PASSABLE_GRID_DIM: usize = 64;
pub const WORLD7_GRID_ORIGIN_X: f32 = -666.0;
pub const WORLD7_GRID_ORIGIN_Z: f32 = 534.0;

/// Exact empirical Day 9.74 World 7 X-bounds `[min_x, max_x]` for a given `z` (285k real frames).
#[inline]
pub fn world7_x_bounds(z: f32) -> Option<(f32, f32)> {
    if !(538.5..=595.5).contains(&z) {
        return None;
    }
    if z < 541.5 {
        Some((-638.5, -621.2))
    } else if z < 552.0 {
        Some((-654.5, -613.5))
    } else if z < 556.0 {
        Some((-658.0, -609.5))
    } else if z < 580.0 {
        Some((-662.5, -607.6))
    } else if z < 586.0 {
        Some((-654.5, -609.5))
    } else if z < 591.0 {
        Some((-653.5, -614.5))
    } else {
        Some((-644.5, -621.2))
    }
}

#[inline]
pub fn world7_point_passable(x: f32, z: f32) -> bool {
    match world7_x_bounds(z) {
        Some((min_x, max_x)) => x >= min_x && x <= max_x,
        None => false,
    }
}
/// Center & radius of the pillar/AG fight floor where ceiling cave-ins fall
/// (observed x=[-653.61, -614.26], z=[542.62, 581.88], r max=19.94u around (-634, 562.1)).
pub const CAVEIN_CENTER_X: f32 = -634.0;
pub const CAVEIN_CENTER_Z: f32 = 562.1;
pub const CAVEIN_SPAWN_RADIUS: f32 = 20.0;

/// 4 permanent `pillar_ruins` extracted from World 7 human demos (run-01..06).
pub const WORLD7_PILLARS: [(f32, f32); 4] = [
    (-646.07, 550.06), // SW
    (-622.00, 550.06), // SE
    (-646.07, 574.06), // NW
    (-622.07, 574.06), // NE
];

/// 10 arena-interior `flower_cave*` lights from World 7 human demos (run-01..06).
/// Radii use `mod/modmain.lua:627` visible-radius conversion: `max(0, raw_r * 0.75 - 0.5)`
/// (`raw=11.58` single -> `8.19u`; `raw=17.38` double/triple -> `12.54u`).
pub const WORLD7_FLOWERS: [(f32, f32, f32); 10] = [
    (-635.43, 549.81, 8.19),  // flower_cave
    (-635.85, 550.02, 8.19),  // flower_cave
    (-634.79, 549.99, 8.19),  // flower_cave
    (-643.96, 553.98, 8.19),  // flower_cave
    (-643.50, 555.52, 8.19),  // flower_cave
    (-640.05, 569.37, 8.19),  // flower_cave
    (-647.50, 573.62, 8.19),  // flower_cave
    (-625.80, 566.34, 12.54), // flower_cave_double
    (-631.27, 573.79, 12.54), // flower_cave_triple
    (-623.82, 575.33, 12.54), // flower_cave_triple
];

/// `flower_cave.lua` + `tuning.lua`: 90s (+ 4..8s tween + 0..10s jitter) ON,
/// then 110s (+ 4..8s tween) RECHARGING dark, then CHARGED waiting for light.
pub const FLOWER_CAVE_LIGHT_TIME: f32 = 90.0;
pub const FLOWER_CAVE_LIGHT_JITTER: f32 = 10.0;
pub const FLOWER_CAVE_RECHARGE_TIME: f32 = 110.0;
pub const FLOWER_CAVE_TWEEN_MIN: f32 = 4.0;
pub const FLOWER_CAVE_TWEEN_MAX: f32 = 8.0;
pub const FLOWER_CAVE_FLARE_MULT: f32 = 1.33;
pub const FLOWER_CAVE_FLARE_PEAK_FRAC: f32 = 0.33; // flower_cave.lua:65 k < .33 rise, .67 decay
/// Klei `flower_cave.lua:336-337` (`MakeMediumBurnable` + `MakeSmallPropagator`),
/// `standardcomponents.lua:178-245`, `propagator.lua:3,35,92-102,155-233`, `burnable.lua:212-288`,
/// & `prefabs/fire.lua:22`: burning AG (`MakeLargePropagator`: range 6..8, heat 6..9.5) and
/// burning flowers (range 3..5, heat 3..5, decay 0.5, damagerange 2.0) emit `PROPAGATOR_DT = 0.5s`
/// pulses that heat unburnt `flower_cave` plants (capped per 0.5s update via Klei's cubic
/// `Propagator:CalculateHeatCap`) past `flashpoint` (5..10 -> 7.5) into a `7.5s` smolder
/// (`StartWildfire`), then ignite for `20.0s` (`MakeMediumBurnable`, FXLevel 3 flame radius `4.0u`
/// separate from the flower's own light cycle) before turning permanently into `Burnt` ashes.
pub const PROPAGATOR_PULSE_TICKS: u32 = 15; // Exact 0.5s @ 30 Hz (propagator.lua:3 PROPAGATOR_DT = 0.5)
pub const PROPAGATOR_DT_SECS: f32 = (PROPAGATOR_PULSE_TICKS as f32) / 30.0;
pub const PROPAGATOR_INIT_JITTER_SECS: f32 = 0.67; // propagator.lua:94 PROPAGATOR_DT + math.random() * 0.67
pub const AG_FIRE_PROP_RANGE: f32 = 7.0; // MakeLargePropagator midpoint (6..8)
pub const AG_FIRE_HEAT_OUTPUT: f32 = AG_BURN_DPS; // 7.75/s (6..9.5 midpoint)
pub const FLOWER_CAVE_DEFAULT_INIT_FLASHPOINT: f32 = 100.0; // propagator.lua:10,27 initial cap rolled before MakeSmallPropagator
pub const FLOWER_CAVE_FLASHPOINT: f32 = 7.5; // MakeSmallPropagator midpoint (5..10)
pub const FLOWER_CAVE_SMOLDER_SECS: f32 = FLOWER_CAVE_FLASHPOINT; // burnable.lua:281 smoldertimeremaining = flashpoint
pub const FLOWER_CAVE_SMOLDER_TICK_SECS: f32 = 2.0; // burnable.lua:1 SMOLDER_TICK_TIME = 2
pub const FLOWER_CAVE_SMOLDER_HEAT_RADIUS: f32 = 12.0; // burnable.lua:216 FindEntities(x, y, z, 12)
pub const FLOWER_CAVE_SMOLDER_HEAT_MIN: f32 = 20.0; // burnable.lua:236 Remap(nearbyheat, 20, 90, 1, 2.2)
pub const FLOWER_CAVE_SMOLDER_HEAT_MAX: f32 = 90.0;
pub const FLOWER_CAVE_SMOLDER_HEAT_MAX_MULT: f32 = 2.2;
pub const FLOWER_CAVE_BURN_SECS: f32 = 20.0; // MakeMediumBurnable default time (standardcomponents.lua:181)
pub const FLOWER_CAVE_PROP_RANGE: f32 = 4.0; // MakeSmallPropagator midpoint (3..5)
pub const FLOWER_CAVE_HEAT_OUTPUT: f32 = 4.0; // MakeSmallPropagator midpoint (3..5)
pub const FLOWER_CAVE_HEAT_DECAY: f32 = 0.5; // MakeSmallPropagator decayrate = 0.5 (standardcomponents.lua:207)
pub const FLOWER_CAVE_FIRE_DAMAGE_RANGE: f32 = 2.0; // MakeSmallPropagator damagerange = 2 (standardcomponents.lua:211)
pub const FLOWER_CAVE_FIRE_LIGHT_RADIUS: f32 = AG_BURN_LIGHT_RADIUS; // MakeMediumBurnable FXLevel 3 (fire.lua:22 radius = 4)

/// World 7 SE ceiling `dropperweb` + `spider_dropper` (prefabs/dropperweb.lua, spider.lua, SGspider.lua).
pub const DROPPERWEB_X: f32 = -619.5;
pub const DROPPERWEB_Z: f32 = 541.5;
pub const DROPPERWEB_CREEP_RADIUS: f32 = 5.0; // dropperweb.lua GroundCreepEntity:SetRadius(5)
pub const DROPPERWEB_MIN_CHILDREN: u8 = 2;
pub const DROPPERWEB_MAX_CHILDREN: u8 = 3;
pub const DROPPERWEB_REGEN_SECS: f32 = 120.0; // total_day_time / 4
pub const DROPPERWEB_TRIGGER_COOLDOWN: f32 = 10.0;
pub const SPIDER_DROPPER_MAX_HP: f32 = 400.0;
pub const SPIDER_DROPPER_DAMAGE: f32 = 20.0;
pub const SPIDER_DROPPER_WALK_SPEED: f32 = 4.0;
pub const SPIDER_DROPPER_RUN_SPEED: f32 = 5.0;
pub const SPIDER_DROPPER_ATK_PERIOD_MIN: f32 = 4.0;
pub const SPIDER_DROPPER_ATK_PERIOD_MAX: f32 = 6.0;
pub const SPIDER_DROPPER_ATK_RANGE: f32 = 6.0;
pub const SPIDER_DROPPER_HIT_RANGE: f32 = 3.0;
pub const SPIDER_DROPPER_MELEE_RANGE: f32 = 3.0; // TUNING.SPIDER_WARRIOR_MELEE_RANGE (SGspider IsNear)
pub const SPIDER_DROPPER_PHYSICS_RADIUS: f32 = 0.5; // MakeCharacterPhysics(inst, 10, .5)
pub const SPIDER_DROPPER_TARGET_DIST: f32 = 10.0;
pub const SPIDER_DROPPER_LEAP_SPEED: f32 = 20.0; // SGspider warrior_attack Frame 8..20
pub const SPIDER_DROPPER_LEAP_START_TICK: u32 = 8;
pub const SPIDER_DROPPER_IMPACT_TICK: u32 = 19;
pub const SPIDER_DROPPER_LEAP_END_TICK: u32 = 20;
pub const SPIDER_DROPPER_ATK_DUR_TICKS: u32 = 40; // leap + taunt recovery
pub const SPIDER_DROPPER_MELEE_IMPACT_TICK: u32 = 25; // SGspider attack TimeEvent(25*FRAMES)
pub const SPIDER_DROPPER_MELEE_DUR_TICKS: u32 = 35; // SGspider attack animover
pub const SPIDER_DROPPER_DROP_SECS: f32 = 0.60; // dropper_enter
pub const SPIDER_SHARE_TARGET_DIST: f32 = 30.0;
pub const MAX_SPIDERS: usize = 3;

/// Post-AG-kill `minotaurchest` objective (minotaur.lua: DoTaskInTime(3, dospawnchest)).
pub const CHEST_SPAWN_DELAY_TICKS: u32 = 90; // Exact 3.0s @ 30 Hz
pub const CHEST_SPAWN_DELAY_SECS: f32 = (CHEST_SPAWN_DELAY_TICKS as f32) / 30.0;
pub const CHEST_INTERACT_RANGE: f32 = 2.8;
pub const CHEST_TENTACLE_CLEAR_RADIUS: f32 = 4.0;

pub const WILSON_WORLD7_START_X: f32 = -636.00;
pub const WILSON_WORLD7_START_Z: f32 = 543.95;
pub const AG_WORLD7_START_X: f32 = -634.0;
pub const AG_WORLD7_START_Z: f32 = 562.0;

// ---------------------------------------------------------------------------
// Ancient Guardian (`minotaur`) tuning constants
// ---------------------------------------------------------------------------
pub const AG_MAX_HP: f32 = 10_000.0;
pub const AG_PHASE2_HP: f32 = 6_000.0; // <= 60% transitions to shadow_aligned Phase 2
pub const AG_WALK_SPEED: f32 = 5.0;
pub const AG_CHARGE_SPEED: f32 = 17.0;
pub const AG_PHYSICS_RADIUS: f32 = 2.2;
pub const AG_TARGET_DIST: f32 = 25.0; // MINOTAUR_TARGET_DIST = 25 (tuning.lua)
pub const AG_WAKE_AGGRO_DIST: f32 = 14.0; // minotaurbrain.lua START_FACE_DIST = 14 (empirical live wake 12.95..14.44u)
pub const AG_WAKE_IDLE_MIN_TICKS: u32 = 24; // 0.80s min opening idle under randomization
pub const AG_WAKE_IDLE_DEFAULT_TICKS: u32 = 50; // 1.67s idle + 40t (1.33s) taunt = 3.00s deterministic wake-up
pub const AG_WAKE_IDLE_MAX_TICKS: u32 = 90; // 3.00s max opening idle under randomization
pub const AG_RETARGET_TICKS: u32 = 90; // Exact 3.0s @ 30 Hz (minotaur.lua SetRetargetFunction(3, Retarget))
pub const AG_RETARGET_SECS: f32 = (AG_RETARGET_TICKS as f32) / 30.0;
pub const AG_MELEE_TRIGGER_DIST: f32 = 4.10; // CalcAttackRange = target(0.5) + attackrange(3.6) (minotaur.lua SetRange(3.6, 4.6))
pub const AG_MELEE_HIT_RADIUS: f32 = 5.10; // CalcHitRange = target(0.5) + hitrange(4.6)
pub const AG_HASRAMMED_MELEE_DIST: f32 = 5.80; // physicsradius(2.2) + attackrange(3.6) (minotaurbrain.lua shouldramattack)
pub const AG_RAMMED_COOLDOWN_SECS: f32 = 3.00; // SGminotaur.lua run StartTimer("rammed", 3)
pub const AG_CLOSE_TO_PILLAR_RADIUS: f32 = 4.00; // minotaurbrain.lua closetopillar FindEntities(..., 4, {"quake_on_charge"})
pub const AG_WALK_CYCLE_TICKS: u32 = 26; // SGminotaur.lua AddWalkStates stutter-step cycle
pub const AG_WALK_MOVE_START_TICK: u32 = 7; // Frame 7 WalkForward()
pub const AG_WALK_MOVE_END_TICK: u32 = 20; // Frame 20 Physics:Stop()
pub const AG_MELEE_HIT_TICKS: u32 = 16; // Frame 16 @ 30 Hz (0.533 s)
pub const AG_MELEE_DUR_TICKS: u32 = 32; // Empirical p50=1.06s, p90=1.07s (n=69)
pub const AG_MELEE_RAW_DAMAGE: f32 = 100.0; // 20 HP armored
pub const AG_MELEE_COOLDOWN_SECS: f32 = 2.0; // MINOTAUR_ATTACK_PERIOD = 2 (tuning.lua)
pub const AG_BURN_SECS: f32 = 10.0; // MakeLargeBurnableCharacter burntime = 10 (standardcomponents.lua)
pub const AG_BURN_DELAY_SECS: f32 = 1.0; // health.fire_timestart = 1 (components/health.lua)
pub const AG_BURN_DPS: f32 = 7.75; // MakeLargePropagator heatoutput = 6..9.5 midpoint
pub const AG_BURN_LIGHT_RADIUS: f32 = 4.0; // FXLevel 3 fire radius = 4 (prefabs/fire.lua)
pub const AG_FIRE_DAMAGE_RANGE: f32 = 3.0; // MakeLargePropagator damagerange = 3 (standardcomponents.lua)
pub const AG_FIRE_PLAYER_DPS: f32 = AG_BURN_DPS * 0.5; // heatoutput * PVP_DAMAGE_MOD(0.5) = 3.875 unarmored HP/s (propagator.lua)
pub const PLAYER_FIRE_TIMESTART_SECS: f32 = 1.0; // Health.fire_timestart = 1 (components/health.lua:81)
pub const PLAYER_FIRE_DECAY_SECS: f32 = 0.5; // FIRE_TIMEOUT = .5 (components/health.lua:189,245)

pub const AG_PAW_LOOP_TICKS: u32 = 45; // SGminotaur run_start SetTimeout(1.5) = 45t
pub const AG_CHARGE_MAX_DIST: f32 = 25.0; // minotaurbrain.lua MAX_CHARGE_DIST = 25
pub const AG_CHARGE_MAX_TICKS: u32 = 105; // minotaurbrain.lua MAX_CHASE_TIME (5.0s) - paw_loop (1.5s) = 3.5s @ 30 Hz
pub const AG_CHARGE_GIVEUP_DIST: f32 = 10.0; // minotaurbrain.lua CHASE_GIVEUP_DIST = 10
pub const AG_CHARGE_GIVEUP_COS: f32 = 0.5; // cos(60 deg) (chaseandram.lua offset_angle > 60)
pub const AG_GORE_DUR_TICKS: u32 = 18; // Empirical p50=p90=0.60s (n=51, SGminotaur runningattack/run_stop)
pub const AG_GORE_RUN_HIT_TICK: u32 = 1; // SGminotaur runningattack TimeEvent(FRAMES)
pub const AG_GORE_STOP_HIT_TICK: u32 = 5; // SGminotaur run_stop TimeEvent(5*FRAMES)
pub const AG_CHARGE_HIT_RADIUS: f32 = 4.10; // CalcAttackRange = target(0.5) + attackrange(3.6) (minotaur.lua SetRange(3.6, 4.6))
pub const AG_CHARGE_RAW_DAMAGE: f32 = 100.0; // 20 HP armored
pub const AG_CHARGE_KNOCKBACK: f32 = 2.5;
pub const AG_CHARGE_STUN_MIN_TICKS: u32 = 9; // 0.30 s @ 30 Hz -> <9t gives hit recoil instead of full stun
pub const AG_STUN_MULT_TICKS: u32 = 6; // charge_ticks * 6 = linear total stun ticks (uncapped)
pub const AG_STUN_MIN_TICKS: u32 = 45; // 1.50 s @ 30 Hz
pub const AG_STUN_PRE_TICKS: u32 = 16; // Empirical p50=0.54s (n=198)
pub const AG_STUN_JUMP_PRE_TICKS: u32 = 14; // Empirical p50=0.46s, p90=0.47s (n=26)
pub const AG_STUN_PST_TICKS: u32 = 74; // Empirical p50=2.47s, p90=2.47s (n=220)
pub const AG_HIT_RECOIL_SECS: f32 = 0.40; // Empirical p50=0.40s (n=74)

pub const AG_PILLAR_PERM_COOLDOWN: f32 = 20.0; // quake_on_charge recentlycharged
pub const AG_PILLAR_FALLEN_COOLDOWN: f32 = 3.0; // fallen obstacle shatters on hit
pub const PILLAR_PERM_PHYS_RADIUS: f32 = 2.35;
pub const PILLAR_PERM_PLAYER_CLEAR: f32 = PILLAR_PERM_PHYS_RADIUS + WILSON_PHYSICS_RADIUS; // 2.85 u
pub const PILLAR_PERM_AG_COLLIDE: f32 = 4.15; // Empirical n=92 min=4.08, p10=4.13, p50=4.31
pub const PILLAR_PERM_AG_WALK_CLEAR: f32 = 4.15;
pub const PILLAR_FALLEN_PHYS_RADIUS: f32 = 1.00;
pub const PILLAR_FALLEN_PLAYER_CLEAR: f32 = PILLAR_FALLEN_PHYS_RADIUS + WILSON_PHYSICS_RADIUS; // 1.50 u
pub const PILLAR_FALLEN_AG_COLLIDE: f32 = 2.80; // Empirical n=151 min=2.69, p10=2.76, p50=2.94
pub const PILLAR_FALLING_SECS: f32 = 1.40; // Empirical n=360 p50=1.40s (p10=1.33s)
pub const PILLAR_FALLING_HIT_RADIUS: f32 = 3.00; // ruins_cavein_obstacle impact radius (observed hits 1.45..2.42u)
pub const PILLAR_FALLING_RAW_DAMAGE: f32 = 40.0; // Empirical 8 HP armored through football helmet (n=3)
pub const PILLAR_SETTLE_TICKS: u32 = 15; // Exact 0.50 s @ 30 Hz (OnChangeToObstacle delay after _endfall)
pub const PILLAR_OBSTACLE_UPDATE_TICKS: u32 = 15; // Exact 0.50 s @ 30 Hz (DoPeriodicTask(.5, OnUpdateObstacleSize))
pub const MAX_FALLEN_PILLARS: usize = 8;

/// Phase 2 leap + 2-ring GroundPound (authoritative 30 Hz tick deadlines).
pub const AG_LEAP_MAX_RANGE: f32 = 15.0; // minotaurbrain.lua MAX_JUMP_ATTACK_RANGE = 15
pub const AG_LEAP_LOCK_TICKS: u32 = 30; // Exact 1.00 s SGminotaur target lock tick
pub const AG_LEAP_LAUNCH_TICKS: u32 = 45; // Exact 1.50 s launch tick
pub const AG_LEAP_AIR_TICKS: u32 = 16; // Empirical p50=0.53s, p90=0.54s (n=39)
pub const AG_JUMP_ATK_PST_TICKS: u32 = 22; // Empirical p50=0.74s, p90=0.74s (n=13)
pub const AG_TAUNT_TICKS: u32 = 40; // SGminotaur leap_attack_pst -> taunt (empirical p50=1.33s, n=87)
pub const AG_LEAP_OVERSHOOT: f32 = 2.00; // +2.0 u past locked target position
pub const AG_LEAP_RING1_RADIUS: f32 = 4.00;
pub const AG_LEAP_RING2_RADIUS: f32 = 5.35; // r=3.0 + ringWidth=1.65 + player=0.5 (plus margin)
pub const AG_LEAP_RING2_START_TICK: u32 = 8; // ceil(0.25 * 30) = 8 ticks after landing
pub const AG_LEAP_RING2_END_TICK: u32 = 12; // round(0.40 * 30) = 12 ticks after landing
pub const AG_LEAP_LAND_STUN_TICKS: u32 = 108; // Exact 3.60 s total stun (14t stun_jump_pre + 94t stun_loop; n=26 min=3.60 p50=3.60)
pub const AG_LEAP_COOLDOWN_SECS: f32 = 10.0;
pub const AG_LEAP_RAW_DAMAGE: f32 = 100.0; // 20 HP armored

pub const CAVEIN_MIN_PER_SLAM: u32 = 3; // minotaur.lua startobstacledrop math.random(3, 4)
pub const CAVEIN_MAX_PER_SLAM: u32 = 4;
pub const MINIQUAKE_DEBRIS_COUNT: u32 = 20; // minotaur.lua:209 ms_miniquake num = 20
pub const MINIQUAKE_DURATION_SECS: f32 = 2.5; // minotaur.lua:209 duration = 2.5
pub const MINIQUAKE_RADIUS: f32 = 20.0; // minotaur.lua:209 rad = 20 (quaker.lua:386 linear math.random()*rad)
pub const MINIQUAKE_FALL_SECS: f32 = 1.40; // quaker.lua:364 y=35->0.2 (empirical Trial #11: 1.33..1.47s)
pub const MINIQUAKE_HIT_RADIUS: f32 = 2.0; // quaker.lua:230 FindEntities(x, 0, z, 2)
pub const MINIQUAKE_RAW_DAMAGE: f32 = 20.0; // quaker.lua:240 GetAttacked(debris, 20) -> 4 HP armored
pub const CAVEIN_DELAY_MIN_SECS: f32 = 0.3; // DoTaskInTime(0.3 + math.random() * 2)
pub const CAVEIN_DELAY_MAX_SECS: f32 = 2.3;
pub const CAVEIN_SAMPLE_RETRIES: u32 = 8;
pub const CAVEIN_PILLAR_CLEARANCE: f32 = 4.0; // Shared exclusion radius (minotaur.lua FindEntities(..., 4, PILLAR_MUST_TAGS))

/// Phase 2 bigshadowtentacle hazard (prefabs/bigshadowtentacle.lua + SGbigshadowtentacle.lua + minotaur.lua).
pub const TENTACLE_BLOOD_DELAY_SECS: f32 = 21.0 / 30.0; // minotaur_blood_big DoTaskInTime(21*FRAMES) = 0.70s
pub const TENTACLE_BREACH_PRE_SECS: f32 = 0.67; // Empirical n=166 p50=0.67s
pub const TENTACLE_HIT_RANGE: f32 = 4.50; // TENTACLE_ATTACK_DIST=4.0 + target radius 0.5 (empirical max=4.36u)
pub const TENTACLE_RETARGET_RANGE: f32 = 4.00; // TENTACLE_ATTACK_DIST = 4
pub const TENTACLE_STOPATTACK_RANGE: f32 = 6.00; // TENTACLE_STOPATTACK_DIST = 6 (loops attack while inside)
pub const TENTACLE_ATK_WINDUP_SECS: f32 = 0.95; // SGbigshadowtentacle atk_pre (~0.93-1.00s empirical; 20*FRAMES cue)
pub const TENTACLE_HIT1_TICK: u32 = 7; // SGbigshadowtentacle Frame 7
pub const TENTACLE_HIT2_TICK: u32 = 17; // SGbigshadowtentacle Frame 17 (+10t = 0.333s)
pub const TENTACLE_ATK_LOOP_TICKS: u32 = 120; // SGbigshadowtentacle atk_loop + atk_idle animqueueover (4.00s empirical)
pub const TENTACLE_ATK_PST_SECS: f32 = 2.10; // SGbigshadowtentacle attack_post atk_pst -> Remove() (2.08-2.13s empirical)
pub const TENTACLE_RAW_DAMAGE: f32 = 60.0; // BIG_TENTACLE_DAMAGE = 60 (12 HP armored)
pub const TENTACLE_LIFETIME_SECS: f32 = 30.0; // DoTaskInTime(30, testremove) after emerging
pub const TENTACLE_CHECK_TICKS: u32 = 6; // minotaur.lua DoPeriodicTask(0.2, checkfortentacledrop)
pub const TENTACLE_SPAWN_CHANCE_MAX: f32 = 0.05; // Remap(hp_pct, 0, 0.6, 0.05, 0.01)
pub const TENTACLE_SPAWN_CHANCE_MIN: f32 = 0.01;
pub const TENTACLE_LOCAL_CAP: usize = 5; // SpawnBigBloodDrop: < 5 within 5u of AG
pub const TENTACLE_LOCAL_CAP_RADIUS: f32 = 5.0;
pub const TENTACLE_SPAWN_R: f32 = 4.0; // Exact radius = 4 from AG
pub const MAX_TENTACLES: usize = 6;

// ---------------------------------------------------------------------------
// Sanity Nightmare Creatures (`shadowcreaturespawner.lua` + `SGshadowcreature.lua` + `sanity.lua`)
// ---------------------------------------------------------------------------
pub const SANITY_BECOME_INSANE_PCT: f32 = 30.0 / 200.0; // SANITY_BECOME_INSANE_THRESH = 0.15
pub const SANITY_BECOME_SANE_PCT: f32 = 35.0 / 200.0; // SANITY_BECOME_SANE_THRESH = 0.175
pub const SHADOW_SPAWN_PCT_LOW: f32 = 0.50; // <= 100 / 200 sanity -> MAXPOP = 1
pub const SHADOW_SPAWN_PCT_HIGH: f32 = 0.10; // <= 20 / 200 sanity -> MAXPOP = 2 (50% Terrorbeak < 0.10)
pub const SHADOW_POP_CHANGE_MIN: f32 = 10.0; // SANITYMONSTERS_POP_CHANGE_INTERVAL = 10
pub const SHADOW_POP_CHANGE_MAX: f32 = 20.0; // + SANITYMONSTERS_POP_CHANGE_VARIANCE = 10
pub const SHADOW_POP_INC_LOW: f32 = 0.1; // SANITYMONSTERS_CHANCES[1]
pub const SHADOW_POP_DEC_LOW: f32 = 0.3;
pub const SHADOW_POP_INC_HIGH: f32 = 0.3; // SANITYMONSTERS_CHANCES[2]
pub const SHADOW_POP_DEC_HIGH: f32 = 0.2;
pub const SHADOW_SPAWN_INTERVAL_MIN: f32 = 5.0; // SANITYMONSTERS_SPAWN_INTERVAL = 5
pub const SHADOW_SPAWN_INTERVAL_MAX: f32 = 15.0; // + SANITYMONSTERS_SPAWN_VARIANCE = 10
pub const SHADOW_DEAGGRO_SECS: f32 = 2.5; // shadowcreature.lua _deaggrotime + 2.5
pub const SHADOW_PROVOKED_SECS: f32 = 6.0; // shadowcreature.lua lastwasattackedbytargettime + 6
pub const SHADOW_RECENT_ATTACK_SECS: f32 = 5.0; // shadowcreature.lua laststartattacktime + 5
pub const CRAWLER_MAX_HP: f32 = 300.0;
pub const CRAWLER_SPEED: f32 = 3.0;
pub const CRAWLER_RAW_DAMAGE: f32 = 20.0; // 4 HP armored
pub const CRAWLER_SANITY_GAIN: f32 = 15.0;
pub const CRAWLER_ATK_COOLDOWN: f32 = 2.50;

pub const BEAK_MAX_HP: f32 = 400.0;
pub const BEAK_SPEED: f32 = 7.0;
pub const BEAK_RAW_DAMAGE: f32 = 50.0; // 10 HP armored
pub const BEAK_SANITY_GAIN: f32 = 33.0;
pub const BEAK_ATK_COOLDOWN: f32 = 1.50;

pub const RUINS_NIGHTMARE_MAX_HP: f32 = 850.0; // RUINSNIGHTMARE_HEALTH = 850 (tuning.lua)
pub const RUINS_NIGHTMARE_SPEED: f32 = 5.0; // RUINSNIGHTMARE_SPEED = 5 (tuning.lua)
pub const RUINS_NIGHTMARE_RAW_DAMAGE: f32 = 50.0; // 10 HP armored
pub const RUINS_NIGHTMARE_SANITY_GAIN: f32 = 33.0;
pub const RUINS_NIGHTMARE_HORN_TRIGGER_SECS: f32 = 20.0 / 30.0; // atk_walk_pre Frame 20 (~0.667-0.86s)
pub const RUINS_NIGHTMARE_DASH_SPEED: f32 = 20.0;

pub const SHADOW_ATK_RANGE: f32 = 3.0; // trigger reach (Crawler 3.0u vs player +0.5u reach advantage)
pub const SHADOW_ATK_HIT_REACH: f32 = 3.5;
pub const SHADOW_ATK_IMPACT_SECS: f32 = 16.0 / 30.0; // Frame 16 (0.533 s)
/// `SGshadowcreature`: State "attack" keeps `StateTag("attack")` until `animqueueover`,
/// suppressing hit-teleport! Hits landing outside that tag (pre-hit or post-`animqueueover`)
/// teleport the shadow away (8–14 u). Empirical run-01..06 durations:
/// Crawler p50=0.87s (26t, n=158), Terrorbeak p50=0.73s (22t, n=127).
pub const CRAWLER_ATK_DUR_SECS: f32 = 26.0 / 30.0;
pub const BEAK_ATK_DUR_SECS: f32 = 22.0 / 30.0;
pub const SHADOW_ANIMQUEUEOVER_SECS: f32 = 1.10; // RuinsNightmare / fallback (pending live/scripts.zip)
pub const SHADOW_TELEPORT_MIN_DIST: f32 = 8.0;
pub const SHADOW_TELEPORT_MAX_DIST: f32 = 14.0;
pub const MAX_SHADOWS: usize = 6;

// ---------------------------------------------------------------------------
// Lag-Compensation-OFF RTT queue defaults
// ---------------------------------------------------------------------------
pub const DEFAULT_RTT_MEAN_MS: f32 = 180.0;
pub const DEFAULT_RTT_JITTER_MS: f32 = 30.0;
pub const DEFAULT_RTT_MIN_MS: f32 = 150.0;
pub const DEFAULT_RTT_MAX_MS: f32 = 250.0;

// ---------------------------------------------------------------------------
// Scenario & Domain Randomization configuration
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum MeleeKind {
    Hambat = 0,
    RuinsBat = 1,
    Nightsword = 2,
    Glasscutter = 3,
}

impl MeleeKind {
    #[inline]
    pub fn max_uses(self) -> f32 {
        match self {
            Self::Hambat => 0.0,
            Self::RuinsBat => RUINS_BAT_USES,
            Self::Nightsword => NIGHTSWORD_USES,
            Self::Glasscutter => GLASSCUTTER_USES,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ArmorTier {
    Footballhat = 0,
    Armorwood = 1,
    Ruinshat = 2,
    Armorruins = 3,
    ThuleciteFull = 4,
}

impl ArmorTier {
    #[inline]
    pub fn absorb(self) -> f32 {
        match self {
            Self::Footballhat => FOOTBALLHAT_ABSORB,
            Self::Armorwood => ARMORWOOD_ABSORB,
            Self::Ruinshat => RUINSHAT_ABSORB,
            Self::Armorruins | Self::ThuleciteFull => ARMORRUINS_ABSORB,
        }
    }

    #[inline]
    pub fn max_durability(self) -> f32 {
        match self {
            Self::Footballhat => FOOTBALLHAT_DURABILITY,
            Self::Armorwood => ARMORWOOD_DURABILITY,
            Self::Ruinshat => RUINSHAT_DURABILITY,
            Self::Armorruins => ARMORRUINS_DURABILITY,
            Self::ThuleciteFull => THULECITE_FULL_DURABILITY,
        }
    }

    #[inline]
    pub fn sanity_regen_per_sec(self) -> f32 {
        match self {
            Self::Armorruins | Self::ThuleciteFull => ARMORRUINS_SANITY_REGEN_PER_SEC,
            Self::Footballhat | Self::Armorwood | Self::Ruinshat => 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum HealKind {
    Bluecap = 0,
    Pierogi = 1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum GlowKind {
    Lesser = 0,
    Greater = 1,
}

#[derive(Clone, Debug)]
pub struct StartingKit {
    pub hp: f32,
    pub hunger: f32,
    pub sanity: f32,
    pub melee_kind: MeleeKind,
    pub melee_spares: u32,
    pub hambat_freshness: f32,
    pub armor_tier: ArmorTier,
    pub lantern_pct: f32,
    pub head_pct: f32,
    pub spare_hats: u32,
    pub torch_cnt: u32,
    pub torch_pct: f32,
    pub glow_kind: GlowKind,
    pub glow_cnt: u32,
    pub heal_kind: HealKind,
    pub blue_cnt: u32,
    pub bulb_cnt: u32,
    pub grass_cnt: u32,
    pub twigs_cnt: u32,
    pub skin_cnt: u32,
    pub start_x: f32,
    pub start_z: f32,
    pub ag_x: f32,
    pub ag_z: f32,
    pub start_with_lantern_equipped: bool,
}

impl StartingKit {
    /// Exact immutable Day 9.74 World 7 arrival checkpoint.
    pub fn world7_day974() -> Self {
        Self {
            hp: 150.0,
            hunger: 148.0,
            sanity: 36.0,
            melee_kind: MeleeKind::Hambat,
            melee_spares: 0,
            hambat_freshness: 0.387, // 38.7% -> ~41.27 dmg
            armor_tier: ArmorTier::Footballhat,
            lantern_pct: 0.79,
            head_pct: 0.80, // Matches live trace sample 0 (`head_pct: 0.8, hats: 2`)
            spare_hats: 1, // 2 total football helmets
            torch_cnt: 1,
            torch_pct: 0.23,
            glow_kind: GlowKind::Lesser,
            glow_cnt: 2,
            heal_kind: HealKind::Bluecap,
            blue_cnt: 3,
            bulb_cnt: 18,
            grass_cnt: 36, // run-06 frame-0 kit (matches 19 torches + 6 helmets crafted)
            twigs_cnt: 19,
            skin_cnt: 7,
            start_x: WILSON_WORLD7_START_X,
            start_z: WILSON_WORLD7_START_Z,
            ag_x: AG_WORLD7_START_X,
            ag_z: AG_WORLD7_START_Z,
            start_with_lantern_equipped: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct LatencyConfig {
    pub mean_ms: f32,
    pub jitter_ms: f32,
    pub min_ms: f32,
    pub max_ms: f32,
}

impl Default for LatencyConfig {
    fn default() -> Self {
        Self {
            mean_ms: DEFAULT_RTT_MEAN_MS,
            jitter_ms: DEFAULT_RTT_JITTER_MS,
            min_ms: DEFAULT_RTT_MIN_MS,
            max_ms: DEFAULT_RTT_MAX_MS,
        }
    }
}

impl LatencyConfig {
    pub fn zero() -> Self {
        Self {
            mean_ms: 0.0,
            jitter_ms: 0.0,
            min_ms: 0.0,
            max_ms: 0.0,
        }
    }
    pub fn fixed_ms(ms: f32) -> Self {
        Self {
            mean_ms: ms,
            jitter_ms: 0.0,
            min_ms: ms,
            max_ms: ms,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SimConfig {
    pub kit: StartingKit,
    pub latency: LatencyConfig,
    pub randomize: bool,
    pub pillar_jitter: f32,
    pub spawn_ruins_nightmare: bool,
    /// Enable Wilson's Torch skill tree (wilson_torch_3 0.5x fuel, wilson_torch_6 radius 5, wilson_torch_7 TOSS).
    pub torch_skill: bool,
    /// Enable World 7 SE ceiling `dropperweb` (`spider_dropper` distraction mobs).
    /// Under `randomize == true`, sampled 50% on/off per episode so policies handle both.
    pub spawn_spiders: bool,
    /// Require surviving the 3s chest spawn and opening `minotaurchest` with tentacles cleared after AG kill.
    pub require_chest_open: bool,
    pub max_ticks: u32,
    /// Number of 30 Hz simulation ticks per policy step (`3` = 10 Hz legacy default, `2` = 15 Hz native Lua; `1..=6`).
    pub ticks_per_step: u32,
    /// Model real World 7 AG spawn wake-up (`Idle` -> `Taunt` ~3.0s or on approach <= `14.0u`)
    /// instead of instant tick-0 `Walk`/`PawLoop`. Defaults to `false` for backward compatibility.
    pub spawn_idle_wakeup: bool,
    /// Optional Ham Bat freshness override (`< 0.0` = legacy `0.387` / rand `0.25..0.90`;
    /// `0.01..=1.0` = exact when `!randomize`, or `[max(0.01, v-0.15), v]` when `randomize`, e.g. `1.0` -> `0.85..1.0`).
    pub start_hambat_freshness: f32,
    /// Optional raw blue_cap count override (`< 0` = legacy `3`;
    /// `>= 0` = exact when `!randomize`, or `[v.saturating_sub(4)..=v+4]` when `randomize`, e.g. `10` -> `6..=14`).
    pub start_bluecaps: i32,
    /// `rev 14` Diverse Ruins-rush loadout randomization (`ruins_bat`, `nightsword`, `glasscutter`,
    /// fresh/stale `hambat`; `ruinshat`, `armorruins`, `ThuleciteFull`, `footballhat`, `armorwood`;
    /// `blue_cap` or `pierogi`; greater `wormlight` or `wormlight_lesser`). Defaults to `false`.
    pub diverse_loadouts: bool,
    /// Deterministic Ruins-rush loadout preset (`0` = legacy/proper-kit/diverse-rand,
    /// `1` = Fresh Ham Bat + Footballhat + Bluecaps + Lesser Glow,
    /// `2` = Stale Ham Bat + Armorwood + Bluecaps + Lesser Glow,
    /// `3` = Thulecite Club + Full Thulecite + Pierogi + Greater Glow,
    /// `4` = Dark Sword + Thulecite Suit + Pierogi + Greater Glow,
    /// `5` = Glass Cutter + Thulecite Crown + Bluecaps + Greater Glow).
    pub loadout_preset: u8,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            kit: StartingKit::world7_day974(),
            latency: LatencyConfig::default(),
            randomize: false,
            pillar_jitter: 0.0,
            spawn_ruins_nightmare: false,
            torch_skill: true,
            spawn_spiders: true,
            require_chest_open: true,
            max_ticks: MAX_EPISODE_TICKS,
            ticks_per_step: TICKS_PER_ACTION,
            spawn_idle_wakeup: false,
            start_hambat_freshness: -1.0,
            start_bluecaps: -1,
            diverse_loadouts: false,
            loadout_preset: 0,
        }
    }
}

impl SimConfig {
    /// Clamped 30 Hz ticks per policy step (`1..=6`, default `3`).
    #[inline]
    pub fn effective_ticks_per_step(&self) -> u32 {
        self.ticks_per_step.clamp(1, 6)
    }

    pub fn randomized_training() -> Self {
        Self {
            randomize: true,
            pillar_jitter: 1.5,
            latency: LatencyConfig {
                mean_ms: 190.0,
                jitter_ms: 40.0,
                min_ms: 120.0,
                max_ms: 260.0,
            },
            ..Self::default()
        }
    }

    /// Proper-kit `15 Hz` native-Lua configuration (fresh Ham Bat `1.0` / `0.85..1.0`,
    /// `10` / `6..14` blue caps, `rev 13` `idle -> taunt` spawn wake-up, live-calibrated RTT).
    pub fn proper_kit_15hz(randomize: bool) -> Self {
        let mut cfg = if randomize {
            Self {
                randomize: true,
                pillar_jitter: 1.5,
                latency: LatencyConfig {
                    mean_ms: 105.0,
                    jitter_ms: 35.0,
                    min_ms: 50.0,
                    max_ms: 165.0,
                },
                ..Self::default()
            }
        } else {
            Self {
                latency: LatencyConfig {
                    mean_ms: 100.0,
                    jitter_ms: 25.0,
                    min_ms: 60.0,
                    max_ms: 145.0,
                },
                ..Self::default()
            }
        };
        cfg.ticks_per_step = 2;
        cfg.spawn_idle_wakeup = true;
        cfg.start_hambat_freshness = 1.0;
        cfg.start_bluecaps = 10;
        cfg
    }

    /// `rev 14` Diverse Ruins-rush `15 Hz` native-Lua preset (`35..135 ms` train RTT / `40..115 ms` eval RTT,
    /// diverse weapons/armors/heals/glowberries, authentic `WalledGarden` wall clusters, 10% cliff rate).
    pub fn ruins_rush_15hz(randomize: bool) -> Self {
        let mut cfg = if randomize {
            Self {
                randomize: true,
                pillar_jitter: 1.5,
                latency: LatencyConfig {
                    mean_ms: 85.0,
                    jitter_ms: 35.0,
                    min_ms: 35.0,
                    max_ms: 135.0,
                },
                ..Self::default()
            }
        } else {
            Self {
                latency: LatencyConfig {
                    mean_ms: 75.0,
                    jitter_ms: 25.0,
                    min_ms: 40.0,
                    max_ms: 115.0,
                },
                ..Self::default()
            }
        };
        cfg.ticks_per_step = 2;
        cfg.spawn_idle_wakeup = true;
        cfg.diverse_loadouts = true;
        cfg
    }
}

/// Deterministic FNV-1a 64-bit hash of the observation schema & critical tuning constants.
/// Used for Truth Gate #6 (train/eval schema lock).
pub const OBS_SCHEMA_SPEC: &str = concat!(
    "obs_v2:196:",
    "wilson[36]=hp,hun,san,vx,vz,mv,busy,atk,in_light,lval,glow_rem,h_bat,h_lan,h_tor,bat_pct,lan_pct,head_pct,hats,torches,glows,blues,bulbs,grass,twigs,skins,swing_cd,flinch_rem,craft_rem,clear8;",
    "ag[23]=vis,rx,rz,dist,fcos,fsin,vx,vz,p2,anim11,aelap,lrx,lrz;",
    "pillars[6x6]=ex,rx,rz,perm,fall,bar;",
    "shadows[4x9]=ex,rx,rz,beak,ruins,atk,aelap,can_hit,dist;",
    "tentacles[4x4]=ex,rx,rz,atk;",
    "lights[9]=lex,lrx,lrz,f1rx,f1rz,f1r,f2rx,f2rz,f2r;",
    "torches[4x4]=ex,rx,rz,landed;",
    "spiders[3x6]=ex,rx,rz,atk,fdot,can_hit;",
    "arena_obj[6]=chest_ex,chest_rx,chest_rz,chest_clear,web_ex,web_dist;"
);

pub fn obs_schema_hash() -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in OBS_SCHEMA_SPEC.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

pub fn engine_fingerprint() -> u64 {
    let mut h = obs_schema_hash();
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0100_0000_01b3);
    };
    mix(&mut h, SIM_SEMANTICS_REV as u64);
    mix(&mut h, TICK_RATE_HZ as u64);
    mix(&mut h, TICKS_PER_ACTION as u64);
    mix(&mut h, OBS_DIM as u64);
    mix(&mut h, MOVE_ACTIONS as u64);
    mix(&mut h, VERB_ACTIONS as u64);
    mix(&mut h, AG_MAX_HP.to_bits() as u64);
    mix(&mut h, AG_PHASE2_HP.to_bits() as u64);
    mix(&mut h, AG_WALK_SPEED.to_bits() as u64);
    mix(&mut h, AG_CHARGE_SPEED.to_bits() as u64);
    mix(&mut h, AG_CHARGE_MAX_DIST.to_bits() as u64);
    mix(&mut h, AG_CHARGE_MAX_TICKS as u64);
    mix(&mut h, AG_CHARGE_GIVEUP_DIST.to_bits() as u64);
    mix(&mut h, AG_CHARGE_GIVEUP_COS.to_bits() as u64);
    mix(&mut h, AG_GORE_DUR_TICKS as u64);
    mix(&mut h, AG_GORE_RUN_HIT_TICK as u64);
    mix(&mut h, AG_GORE_STOP_HIT_TICK as u64);
    mix(&mut h, AG_CHARGE_HIT_RADIUS.to_bits() as u64);
    mix(&mut h, AG_CHARGE_STUN_MIN_TICKS as u64);
    mix(&mut h, AG_STUN_MULT_TICKS as u64);
    mix(&mut h, AG_STUN_MIN_TICKS as u64);
    mix(&mut h, AG_MELEE_TRIGGER_DIST.to_bits() as u64);
    mix(&mut h, AG_MELEE_HIT_RADIUS.to_bits() as u64);
    mix(&mut h, AG_HASRAMMED_MELEE_DIST.to_bits() as u64);
    mix(&mut h, AG_RAMMED_COOLDOWN_SECS.to_bits() as u64);
    mix(&mut h, AG_CLOSE_TO_PILLAR_RADIUS.to_bits() as u64);
    mix(&mut h, AG_WALK_CYCLE_TICKS as u64);
    mix(&mut h, AG_WALK_MOVE_START_TICK as u64);
    mix(&mut h, AG_WALK_MOVE_END_TICK as u64);
    mix(&mut h, AG_LEAP_MAX_RANGE.to_bits() as u64);
    mix(&mut h, AG_LEAP_COOLDOWN_SECS.to_bits() as u64);
    mix(&mut h, AG_LEAP_OVERSHOOT.to_bits() as u64);
    mix(&mut h, AG_MELEE_RAW_DAMAGE.to_bits() as u64);
    mix(&mut h, AG_CHARGE_RAW_DAMAGE.to_bits() as u64);
    mix(&mut h, AG_LEAP_RAW_DAMAGE.to_bits() as u64);
    mix(&mut h, HAMBAT_BASE_DAMAGE.to_bits() as u64);
    mix(&mut h, RUINS_BAT_DAMAGE.to_bits() as u64);
    mix(&mut h, RUINS_BAT_USES.to_bits() as u64);
    mix(&mut h, RUINS_BAT_SPEED_MULT.to_bits() as u64);
    mix(&mut h, NIGHTSWORD_DAMAGE.to_bits() as u64);
    mix(&mut h, NIGHTSWORD_USES.to_bits() as u64);
    mix(&mut h, NIGHTSWORD_SANITY_DRAIN_PER_SEC.to_bits() as u64);
    mix(&mut h, GLASSCUTTER_DAMAGE.to_bits() as u64);
    mix(&mut h, GLASSCUTTER_USES.to_bits() as u64);
    mix(&mut h, GLASSCUTTER_SHADOW_WEAR.to_bits() as u64);
    mix(&mut h, FOOTBALLHAT_ABSORB.to_bits() as u64);
    mix(&mut h, FOOTBALLHAT_DURABILITY.to_bits() as u64);
    mix(&mut h, ARMORWOOD_ABSORB.to_bits() as u64);
    mix(&mut h, ARMORWOOD_DURABILITY.to_bits() as u64);
    mix(&mut h, RUINSHAT_ABSORB.to_bits() as u64);
    mix(&mut h, RUINSHAT_DURABILITY.to_bits() as u64);
    mix(&mut h, ARMORRUINS_ABSORB.to_bits() as u64);
    mix(&mut h, ARMORRUINS_DURABILITY.to_bits() as u64);
    mix(&mut h, ARMORRUINS_SANITY_REGEN_PER_SEC.to_bits() as u64);
    mix(&mut h, GLOWBERRY_LESSER_HP_DELTA.to_bits() as u64);
    mix(&mut h, WORMLIGHT_GREATER_DURATION_SECS.to_bits() as u64);
    mix(&mut h, WORMLIGHT_GREATER_HP_DELTA.to_bits() as u64);
    mix(&mut h, WORMLIGHT_GREATER_HUNGER_DELTA.to_bits() as u64);
    mix(&mut h, WORMLIGHT_GREATER_SANITY_DELTA.to_bits() as u64);
    mix(&mut h, PIEROGI_HP_DELTA.to_bits() as u64);
    mix(&mut h, PIEROGI_SANITY_DELTA.to_bits() as u64);
    mix(&mut h, PIEROGI_HUNGER_DELTA.to_bits() as u64);
    mix(&mut h, PROCEDURAL_TIGHT_CLIFF_PROB.to_bits() as u64);
    mix(&mut h, PROCEDURAL_WALLEDGARDEN_PROB.to_bits() as u64);
    mix(&mut h, WALLEDGARDEN_WALL_HALF.to_bits() as u64);
    mix(&mut h, WALLEDGARDEN_WALL_RADIUS.to_bits() as u64);
    mix(&mut h, AG_BURN_SECS.to_bits() as u64);
    mix(&mut h, AG_BURN_DELAY_SECS.to_bits() as u64);
    mix(&mut h, AG_BURN_DPS.to_bits() as u64);
    mix(&mut h, AG_BURN_LIGHT_RADIUS.to_bits() as u64);
    mix(&mut h, AG_FIRE_DAMAGE_RANGE.to_bits() as u64);
    mix(&mut h, AG_FIRE_PLAYER_DPS.to_bits() as u64);
    mix(&mut h, PLAYER_FIRE_TIMESTART_SECS.to_bits() as u64);
    mix(&mut h, PLAYER_FIRE_DECAY_SECS.to_bits() as u64);
    mix(&mut h, AG_PAW_LOOP_TICKS as u64);
    mix(&mut h, AG_MELEE_HIT_TICKS as u64);
    mix(&mut h, AG_MELEE_DUR_TICKS as u64);
    mix(&mut h, AG_MELEE_COOLDOWN_SECS.to_bits() as u64);
    mix(&mut h, AG_STUN_PRE_TICKS as u64);
    mix(&mut h, AG_STUN_JUMP_PRE_TICKS as u64);
    mix(&mut h, AG_STUN_PST_TICKS as u64);
    mix(&mut h, AG_HIT_RECOIL_SECS.to_bits() as u64);
    mix(&mut h, AG_LEAP_LOCK_TICKS as u64);
    mix(&mut h, AG_LEAP_LAUNCH_TICKS as u64);
    mix(&mut h, AG_LEAP_AIR_TICKS as u64);
    mix(&mut h, AG_JUMP_ATK_PST_TICKS as u64);
    mix(&mut h, AG_TAUNT_TICKS as u64);
    mix(&mut h, AG_LEAP_LAND_STUN_TICKS as u64);
    mix(&mut h, AG_LEAP_RING2_START_TICK as u64);
    mix(&mut h, AG_LEAP_RING2_END_TICK as u64);
    mix(&mut h, AG_LEAP_RING1_RADIUS.to_bits() as u64);
    mix(&mut h, AG_LEAP_RING2_RADIUS.to_bits() as u64);
    mix(&mut h, PILLAR_PERM_AG_COLLIDE.to_bits() as u64);
    mix(&mut h, PILLAR_PERM_PHYS_RADIUS.to_bits() as u64);
    mix(&mut h, PILLAR_PERM_PLAYER_CLEAR.to_bits() as u64);
    mix(&mut h, PILLAR_FALLEN_PHYS_RADIUS.to_bits() as u64);
    mix(&mut h, PILLAR_FALLEN_PLAYER_CLEAR.to_bits() as u64);
    mix(&mut h, PILLAR_SETTLE_TICKS as u64);
    mix(&mut h, PILLAR_OBSTACLE_UPDATE_TICKS as u64);
    mix(&mut h, WILSON_PHYSICS_RADIUS.to_bits() as u64);
    mix(&mut h, PILLAR_PERM_AG_WALK_CLEAR.to_bits() as u64);
    mix(&mut h, PILLAR_FALLEN_AG_COLLIDE.to_bits() as u64);
    mix(&mut h, PILLAR_FALLING_SECS.to_bits() as u64);
    mix(&mut h, PILLAR_FALLING_HIT_RADIUS.to_bits() as u64);
    mix(&mut h, PILLAR_FALLING_RAW_DAMAGE.to_bits() as u64);
    mix(&mut h, CAVEIN_CENTER_X.to_bits() as u64);
    mix(&mut h, CAVEIN_CENTER_Z.to_bits() as u64);
    mix(&mut h, CAVEIN_SPAWN_RADIUS.to_bits() as u64);
    mix(&mut h, CAVEIN_MIN_PER_SLAM as u64);
    mix(&mut h, CAVEIN_MAX_PER_SLAM as u64);
    mix(&mut h, CAVEIN_DELAY_MIN_SECS.to_bits() as u64);
    mix(&mut h, CAVEIN_DELAY_MAX_SECS.to_bits() as u64);
    mix(&mut h, CAVEIN_SAMPLE_RETRIES as u64);
    mix(&mut h, CAVEIN_PILLAR_CLEARANCE.to_bits() as u64);
    mix(&mut h, MAX_FALLEN_PILLARS as u64);
    mix(&mut h, TENTACLE_BLOOD_DELAY_SECS.to_bits() as u64);
    mix(&mut h, TENTACLE_BREACH_PRE_SECS.to_bits() as u64);
    mix(&mut h, TENTACLE_HIT_RANGE.to_bits() as u64);
    mix(&mut h, TENTACLE_RETARGET_RANGE.to_bits() as u64);
    mix(&mut h, TENTACLE_STOPATTACK_RANGE.to_bits() as u64);
    mix(&mut h, TENTACLE_ATK_WINDUP_SECS.to_bits() as u64);
    mix(&mut h, TENTACLE_HIT1_TICK as u64);
    mix(&mut h, TENTACLE_HIT2_TICK as u64);
    mix(&mut h, TENTACLE_ATK_LOOP_TICKS as u64);
    mix(&mut h, TENTACLE_ATK_PST_SECS.to_bits() as u64);
    mix(&mut h, TENTACLE_RAW_DAMAGE.to_bits() as u64);
    mix(&mut h, TENTACLE_LIFETIME_SECS.to_bits() as u64);
    mix(&mut h, TENTACLE_CHECK_TICKS as u64);
    mix(&mut h, TENTACLE_SPAWN_CHANCE_MAX.to_bits() as u64);
    mix(&mut h, TENTACLE_SPAWN_CHANCE_MIN.to_bits() as u64);
    mix(&mut h, TENTACLE_LOCAL_CAP as u64);
    mix(&mut h, TENTACLE_LOCAL_CAP_RADIUS.to_bits() as u64);
    mix(&mut h, TENTACLE_SPAWN_R.to_bits() as u64);
    mix(&mut h, MAX_TENTACLES as u64);
    mix(&mut h, SANITY_BECOME_INSANE_PCT.to_bits() as u64);
    mix(&mut h, SANITY_BECOME_SANE_PCT.to_bits() as u64);
    mix(&mut h, SHADOW_SPAWN_PCT_LOW.to_bits() as u64);
    mix(&mut h, SHADOW_SPAWN_PCT_HIGH.to_bits() as u64);
    mix(&mut h, SHADOW_POP_CHANGE_MIN.to_bits() as u64);
    mix(&mut h, SHADOW_POP_CHANGE_MAX.to_bits() as u64);
    mix(&mut h, SHADOW_POP_INC_LOW.to_bits() as u64);
    mix(&mut h, SHADOW_POP_DEC_LOW.to_bits() as u64);
    mix(&mut h, SHADOW_POP_INC_HIGH.to_bits() as u64);
    mix(&mut h, SHADOW_POP_DEC_HIGH.to_bits() as u64);
    mix(&mut h, SHADOW_SPAWN_INTERVAL_MIN.to_bits() as u64);
    mix(&mut h, SHADOW_SPAWN_INTERVAL_MAX.to_bits() as u64);
    mix(&mut h, SHADOW_DEAGGRO_SECS.to_bits() as u64);
    mix(&mut h, SHADOW_PROVOKED_SECS.to_bits() as u64);
    mix(&mut h, SHADOW_RECENT_ATTACK_SECS.to_bits() as u64);
    mix(&mut h, SHADOW_ATK_RANGE.to_bits() as u64);
    mix(&mut h, SHADOW_ATK_HIT_REACH.to_bits() as u64);
    mix(&mut h, SHADOW_ATK_IMPACT_SECS.to_bits() as u64);
    mix(&mut h, SHADOW_TELEPORT_MIN_DIST.to_bits() as u64);
    mix(&mut h, SHADOW_TELEPORT_MAX_DIST.to_bits() as u64);
    mix(&mut h, CRAWLER_MAX_HP.to_bits() as u64);
    mix(&mut h, CRAWLER_SPEED.to_bits() as u64);
    mix(&mut h, CRAWLER_RAW_DAMAGE.to_bits() as u64);
    mix(&mut h, CRAWLER_SANITY_GAIN.to_bits() as u64);
    mix(&mut h, CRAWLER_ATK_COOLDOWN.to_bits() as u64);
    mix(&mut h, BEAK_MAX_HP.to_bits() as u64);
    mix(&mut h, BEAK_SPEED.to_bits() as u64);
    mix(&mut h, BEAK_RAW_DAMAGE.to_bits() as u64);
    mix(&mut h, BEAK_SANITY_GAIN.to_bits() as u64);
    mix(&mut h, BEAK_ATK_COOLDOWN.to_bits() as u64);
    mix(&mut h, RUINS_NIGHTMARE_MAX_HP.to_bits() as u64);
    mix(&mut h, RUINS_NIGHTMARE_SPEED.to_bits() as u64);
    mix(&mut h, RUINS_NIGHTMARE_RAW_DAMAGE.to_bits() as u64);
    mix(&mut h, RUINS_NIGHTMARE_SANITY_GAIN.to_bits() as u64);
    mix(&mut h, RUINS_NIGHTMARE_HORN_TRIGGER_SECS.to_bits() as u64);
    mix(&mut h, RUINS_NIGHTMARE_DASH_SPEED.to_bits() as u64);
    mix(&mut h, MAX_SHADOWS as u64);
    mix(&mut h, CRAWLER_ATK_DUR_SECS.to_bits() as u64);
    mix(&mut h, BEAK_ATK_DUR_SECS.to_bits() as u64);
    mix(&mut h, SHADOW_ANIMQUEUEOVER_SECS.to_bits() as u64);
    mix(&mut h, WILSON_MOVE_SPEED.to_bits() as u64);
    mix(&mut h, WILSON_BASE_ATTACK_RANGE.to_bits() as u64);
    mix(&mut h, WILSON_CHAIN_FRAME_SECS.to_bits() as u64);
    mix(&mut h, WILSON_CAVE_SANITY_DRAIN_PER_SEC.to_bits() as u64);
    mix(&mut h, WILSON_NIGHT_SANITY_DRAIN_PER_SEC.to_bits() as u64);
    mix(&mut h, SANITYAURA_MED_PER_SEC.to_bits() as u64);
    mix(&mut h, SANITYAURA_LARGE_PER_SEC.to_bits() as u64);
    mix(&mut h, LANTERN_MIN_RADIUS.to_bits() as u64);
    mix(&mut h, LANTERN_MAX_RADIUS.to_bits() as u64);
    mix(&mut h, TORCH_LIGHT_RADIUS.to_bits() as u64);
    mix(&mut h, WILSON_TORCH_FUEL_MULT.to_bits() as u64);
    mix(&mut h, TORCH_SKILL_LIGHT_RADIUS.to_bits() as u64);
    mix(&mut h, TORCH_TOSS_CAST_TICKS as u64);
    mix(&mut h, TORCH_TOSS_TOTAL_TICKS as u64);
    mix(&mut h, TORCH_TOSS_CAST_SECS.to_bits() as u64);
    mix(&mut h, TORCH_TOSS_MOVE_DIST.to_bits() as u64);
    mix(&mut h, TORCH_TOSS_STAND_DIST.to_bits() as u64);
    mix(&mut h, TORCH_TOSS_SPEED.to_bits() as u64);
    mix(&mut h, TORCH_TOSS_GRAVITY.to_bits() as u64);
    mix(&mut h, TORCH_TOSS_LAUNCH_OFFSET_X.to_bits() as u64);
    mix(&mut h, TORCH_TOSS_LAUNCH_OFFSET_Y.to_bits() as u64);
    mix(&mut h, TORCH_TOSS_LAND_Y.to_bits() as u64);
    mix(&mut h, MAX_GROUND_TORCHES as u64);
    mix(&mut h, ENTITY_OBS_RANGE.to_bits() as u64);
    mix(&mut h, AG_OBS_RANGE.to_bits() as u64);
    mix(&mut h, WILSON_SHORT_ACTION_TICKS as u64);
    mix(&mut h, WILSON_SHORT_ACTION_SECS.to_bits() as u64);
    mix(&mut h, FLOWER_CAVE_LIGHT_TIME.to_bits() as u64);
    mix(&mut h, FLOWER_CAVE_LIGHT_JITTER.to_bits() as u64);
    mix(&mut h, FLOWER_CAVE_RECHARGE_TIME.to_bits() as u64);
    mix(&mut h, FLOWER_CAVE_TWEEN_MIN.to_bits() as u64);
    mix(&mut h, FLOWER_CAVE_TWEEN_MAX.to_bits() as u64);
    mix(&mut h, FLOWER_CAVE_FLARE_MULT.to_bits() as u64);
    mix(&mut h, FLOWER_CAVE_FLARE_PEAK_FRAC.to_bits() as u64);
    mix(&mut h, PROPAGATOR_PULSE_TICKS as u64);
    mix(&mut h, PROPAGATOR_DT_SECS.to_bits() as u64);
    mix(&mut h, PROPAGATOR_INIT_JITTER_SECS.to_bits() as u64);
    mix(&mut h, AG_FIRE_PROP_RANGE.to_bits() as u64);
    mix(&mut h, AG_FIRE_HEAT_OUTPUT.to_bits() as u64);
    mix(&mut h, FLOWER_CAVE_DEFAULT_INIT_FLASHPOINT.to_bits() as u64);
    mix(&mut h, FLOWER_CAVE_FLASHPOINT.to_bits() as u64);
    mix(&mut h, FLOWER_CAVE_SMOLDER_SECS.to_bits() as u64);
    mix(&mut h, FLOWER_CAVE_SMOLDER_TICK_SECS.to_bits() as u64);
    mix(&mut h, FLOWER_CAVE_SMOLDER_HEAT_RADIUS.to_bits() as u64);
    mix(&mut h, FLOWER_CAVE_SMOLDER_HEAT_MIN.to_bits() as u64);
    mix(&mut h, FLOWER_CAVE_SMOLDER_HEAT_MAX.to_bits() as u64);
    mix(&mut h, FLOWER_CAVE_SMOLDER_HEAT_MAX_MULT.to_bits() as u64);
    mix(&mut h, FLOWER_CAVE_BURN_SECS.to_bits() as u64);
    mix(&mut h, FLOWER_CAVE_PROP_RANGE.to_bits() as u64);
    mix(&mut h, FLOWER_CAVE_HEAT_OUTPUT.to_bits() as u64);
    mix(&mut h, FLOWER_CAVE_HEAT_DECAY.to_bits() as u64);
    mix(&mut h, FLOWER_CAVE_FIRE_DAMAGE_RANGE.to_bits() as u64);
    mix(&mut h, FLOWER_CAVE_FIRE_LIGHT_RADIUS.to_bits() as u64);
    mix(&mut h, DROPPERWEB_X.to_bits() as u64);
    mix(&mut h, DROPPERWEB_Z.to_bits() as u64);
    mix(&mut h, DROPPERWEB_CREEP_RADIUS.to_bits() as u64);
    mix(&mut h, DROPPERWEB_MIN_CHILDREN as u64);
    mix(&mut h, DROPPERWEB_MAX_CHILDREN as u64);
    mix(&mut h, DROPPERWEB_REGEN_SECS.to_bits() as u64);
    mix(&mut h, DROPPERWEB_TRIGGER_COOLDOWN.to_bits() as u64);
    mix(&mut h, SPIDER_DROPPER_MAX_HP.to_bits() as u64);
    mix(&mut h, SPIDER_DROPPER_DAMAGE.to_bits() as u64);
    mix(&mut h, SPIDER_DROPPER_WALK_SPEED.to_bits() as u64);
    mix(&mut h, SPIDER_DROPPER_RUN_SPEED.to_bits() as u64);
    mix(&mut h, SPIDER_DROPPER_ATK_PERIOD_MIN.to_bits() as u64);
    mix(&mut h, SPIDER_DROPPER_ATK_PERIOD_MAX.to_bits() as u64);
    mix(&mut h, SPIDER_DROPPER_ATK_RANGE.to_bits() as u64);
    mix(&mut h, SPIDER_DROPPER_HIT_RANGE.to_bits() as u64);
    mix(&mut h, SPIDER_DROPPER_MELEE_RANGE.to_bits() as u64);
    mix(&mut h, SPIDER_DROPPER_PHYSICS_RADIUS.to_bits() as u64);
    mix(&mut h, SPIDER_DROPPER_TARGET_DIST.to_bits() as u64);
    mix(&mut h, SPIDER_DROPPER_LEAP_SPEED.to_bits() as u64);
    mix(&mut h, SPIDER_DROPPER_LEAP_START_TICK as u64);
    mix(&mut h, SPIDER_DROPPER_IMPACT_TICK as u64);
    mix(&mut h, SPIDER_DROPPER_LEAP_END_TICK as u64);
    mix(&mut h, SPIDER_DROPPER_ATK_DUR_TICKS as u64);
    mix(&mut h, SPIDER_DROPPER_MELEE_IMPACT_TICK as u64);
    mix(&mut h, SPIDER_DROPPER_MELEE_DUR_TICKS as u64);
    mix(&mut h, SPIDER_DROPPER_DROP_SECS.to_bits() as u64);
    mix(&mut h, SPIDER_SHARE_TARGET_DIST.to_bits() as u64);
    mix(&mut h, MAX_SPIDERS as u64);
    mix(&mut h, AG_TARGET_DIST.to_bits() as u64);
    mix(&mut h, AG_WAKE_AGGRO_DIST.to_bits() as u64);
    mix(&mut h, AG_WAKE_IDLE_MIN_TICKS as u64);
    mix(&mut h, AG_WAKE_IDLE_DEFAULT_TICKS as u64);
    mix(&mut h, AG_WAKE_IDLE_MAX_TICKS as u64);
    mix(&mut h, AG_RETARGET_TICKS as u64);
    mix(&mut h, AG_RETARGET_SECS.to_bits() as u64);
    mix(&mut h, CHEST_SPAWN_DELAY_TICKS as u64);
    mix(&mut h, CHEST_SPAWN_DELAY_SECS.to_bits() as u64);
    mix(&mut h, CHEST_INTERACT_RANGE.to_bits() as u64);
    mix(&mut h, CHEST_TENTACLE_CLEAR_RADIUS.to_bits() as u64);
    mix(&mut h, CHARLIE_FIRST_MIN_SECS.to_bits() as u64);
    mix(&mut h, CHARLIE_FIRST_MAX_SECS.to_bits() as u64);
    mix(&mut h, CHARLIE_REPEAT_MIN_SECS.to_bits() as u64);
    mix(&mut h, CHARLIE_REPEAT_MAX_SECS.to_bits() as u64);
    mix(&mut h, CHARLIE_RAW_DAMAGE.to_bits() as u64);
    mix(&mut h, CHARLIE_SANITY_DELTA.to_bits() as u64);
    mix(&mut h, ARENA_CENTER_X.to_bits() as u64);
    mix(&mut h, ARENA_CENTER_Z.to_bits() as u64);
    mix(&mut h, ARENA_HALF_X.to_bits() as u64);
    mix(&mut h, ARENA_HALF_Z.to_bits() as u64);
    mix(&mut h, WORLD7_PILLARS.len() as u64);
    for &(px, pz) in &WORLD7_PILLARS {
        mix(&mut h, px.to_bits() as u64);
        mix(&mut h, pz.to_bits() as u64);
    }
    mix(&mut h, WORLD7_FLOWERS.len() as u64);
    for &(fx, fz, fr) in &WORLD7_FLOWERS {
        mix(&mut h, fx.to_bits() as u64);
        mix(&mut h, fz.to_bits() as u64);
        mix(&mut h, fr.to_bits() as u64);
    }
    let kit = StartingKit::world7_day974();
    mix(&mut h, kit.hp.to_bits() as u64);
    mix(&mut h, kit.hunger.to_bits() as u64);
    mix(&mut h, kit.sanity.to_bits() as u64);
    mix(&mut h, kit.hambat_freshness.to_bits() as u64);
    mix(&mut h, kit.lantern_pct.to_bits() as u64);
    mix(&mut h, kit.head_pct.to_bits() as u64);
    mix(&mut h, kit.spare_hats as u64);
    mix(&mut h, kit.torch_cnt as u64);
    mix(&mut h, kit.torch_pct.to_bits() as u64);
    mix(&mut h, kit.glow_cnt as u64);
    mix(&mut h, kit.blue_cnt as u64);
    mix(&mut h, kit.bulb_cnt as u64);
    mix(&mut h, kit.grass_cnt as u64);
    mix(&mut h, kit.twigs_cnt as u64);
    mix(&mut h, kit.skin_cnt as u64);
    mix(&mut h, kit.start_x.to_bits() as u64);
    mix(&mut h, kit.start_z.to_bits() as u64);
    mix(&mut h, kit.ag_x.to_bits() as u64);
    mix(&mut h, kit.ag_z.to_bits() as u64);
    mix(&mut h, kit.start_with_lantern_equipped as u64);
    h
}
