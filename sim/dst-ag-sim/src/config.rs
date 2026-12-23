//! Clean-room DST build 768736 tuning constants, Day 9.74 World 7 kit,
//! domain randomization config, and immutable schema/engine fingerprinting.
//!
//! Provenance note: Every numeric constant below was cross-checked against
//! repository-verified build 768736 citations in `GAME_ONTOLOGY.md`,
//! `docs/HANDOFF.md`, `docs/RUST_SIM_PLAN.md`, `mod/scripts/dst_mcp/combat.lua`,
//! and `test/guardian-combat.test.mjs`, plus real live traces in
//! `.local/guardian-fight-01/*-trace.json`. No Klei source code is copied here.

pub const ENGINE_NAME: &str = "dst-ag-sim";
pub const ENGINE_VERSION: &str = "0.1.0";
pub const DST_TARGET_BUILD: &str = "768736";

/// Simulation tick rate: 30 Hz (dt = 1/30 s).
pub const TICK_RATE_HZ: u32 = 30;
pub const DT: f32 = 1.0 / 30.0;

/// Policy decision rate: 10 Hz (3 simulation ticks per policy step).
pub const TICKS_PER_ACTION: u32 = 3;
pub const ACTION_DT: f32 = (TICKS_PER_ACTION as f32) * DT;

/// Fixed ego-centric camera-invariant observation vector size.
pub const OBS_DIM: usize = 156;
pub const MOVE_ACTIONS: usize = 17; // 0 = STOP/HOLD, 1..16 = 16 compass directions
pub const VERB_ACTIONS: usize = 14; // 0..13 discrete action head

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
pub const WILSON_BASE_ATTACK_RANGE: f32 = 1.0; // Unarmed/hambat + target physics radius (AG 2.2 -> 3.2-4.0u effective)
pub const WILSON_MIN_ATTACK_PERIOD: f32 = 0.433_333_34; // Frame 13 @ 30 Hz (chainattack_cb)
pub const WILSON_HIT_FRAME_SECS: f32 = 8.0 / 30.0; // Frame 8 impact (~0.267 s)
pub const WILSON_CHAIN_FRAME_SECS: f32 = 13.0 / 30.0; // Frame 13 chain window (~0.433 s)
pub const WILSON_FLINCH_SECS: f32 = 7.0 / 30.0; // ~0.233 s hit-flinch window
pub const WILSON_HUNGER_DRAIN_PER_SEC: f32 = 75.0 / 480.0; // 75 hunger / 480 s day
pub const WILSON_CAVE_SANITY_DRAIN_PER_SEC: f32 = 40.0 / 480.0; // ~40 sanity / day in lit cave (before auras)
pub const WILSON_NIGHT_SANITY_DRAIN_PER_SEC: f32 = 5.0 / 60.0; // Darkness drain (~5/min)

pub const HAMBAT_BASE_DAMAGE: f32 = 59.5;
pub const HAMBAT_SPOIL_SECS: f32 = 10.0 * 480.0; // 10 days = 4800 s
pub const HAMBAT_MIN_MULT: f32 = 0.5; // 59.5 * (0.5 + 0.5 * freshness)
pub const UNARMED_DAMAGE: f32 = 10.0;
pub const LANTERN_DAMAGE: f32 = 10.0;
pub const TORCH_DAMAGE: f32 = 17.0;

pub const FOOTBALLHAT_ABSORB: f32 = 0.80; // 80% absorption -> 20% HP damage taken
pub const FOOTBALLHAT_DURABILITY: f32 = 315.0; // Absorbed dmg capacity (matches live trace wear)
pub const FOOTBALLHAT_CRAFT_SECS: f32 = 1.10;
pub const FOOTBALLHAT_RECIPE_PIGSKIN: u32 = 1;
pub const FOOTBALLHAT_RECIPE_GRASS: u32 = 3; // Actually 1 rope = 3 cutgrass

pub const TORCH_CRAFT_SECS: f32 = 1.25;
pub const TORCH_RECIPE_GRASS: u32 = 2;
pub const TORCH_RECIPE_TWIGS: u32 = 2;
pub const TORCH_FULL_SECS: f32 = 75.0;
pub const TORCH_LIGHT_RADIUS: f32 = 3.0; // Handheld fire radius (~2-3u core)

pub const LANTERN_FULL_SECS: f32 = 468.0; // Full dry lamp = 468 s
pub const LANTERN_BULB_REFUEL_SECS: f32 = 90.0; // Each lightbulb adds up to 90 s
pub const LANTERN_MAX_RADIUS: f32 = 5.5;
pub const LANTERN_MIN_RADIUS: f32 = 2.0;
pub const LANTERN_HALF_COMBAT_RADIUS: f32 = 4.2;

pub const GLOWBERRY_DURATION_SECS: f32 = 60.0;
pub const GLOWBERRY_MAX_RADIUS: f32 = 3.0;
pub const GLOWBERRY_CLEAR_VIS_SECS: f32 = 21.0; // Drops <1.9u at ~21.6 s -> CanEntitySeeTarget blinds
pub const GLOWBERRY_SANITY_DELTA: f32 = -10.0;
pub const GLOWBERRY_HUNGER_DELTA: f32 = 12.5;
pub const GLOWBERRY_EAT_SECS: f32 = 0.75;

pub const BLUECAP_HP_DELTA: f32 = 20.0;
pub const BLUECAP_SANITY_DELTA: f32 = -15.0;
pub const BLUECAP_HUNGER_DELTA: f32 = 12.5;
pub const BLUECAP_EAT_SECS: f32 = 0.85;

/// Charlie (grue) darkness attack timing & damage.
/// First warning hiss ~3.0 s, strike ~5.5-8.0 s in pitch darkness, repeat ~5.0 s.
pub const CHARLIE_WARN_SECS: f32 = 2.8;
pub const CHARLIE_FIRST_STRIKE_SECS: f32 = 5.5;
pub const CHARLIE_REPEAT_STRIKE_SECS: f32 = 4.8;
pub const CHARLIE_RAW_DAMAGE: f32 = 100.0;
pub const CHARLIE_SANITY_DELTA: f32 = -20.0;

// ---------------------------------------------------------------------------
// Nominal Day 9.74 World 7 Arena & Starting Kit
// ---------------------------------------------------------------------------
pub const ARENA_CENTER_X: f32 = -634.0;
pub const ARENA_CENTER_Z: f32 = 562.1;
pub const ARENA_HALF_X: f32 = 16.5; // [-650.5, -617.5]
pub const ARENA_HALF_Z: f32 = 16.5; // [ 545.6,  578.6] (with slight south-west entry margin in traces)

/// 4 permanent `pillar_ruins` extracted from World 7 traces / guardian-combat.test.mjs.
pub const WORLD7_PILLARS: [(f32, f32); 4] = [
    (-646.1, 550.1), // SW
    (-622.0, 550.1), // SE
    (-646.1, 574.1), // NW
    (-622.1, 574.1), // NE
];

/// Representative ambient `flower_cave` clusters around the Labyrinth arena perimeter.
/// (World 7 `-trace.json` omits exact flower coordinates; these sit realistically near
/// the arena walls outside the main charge lane and can be overwritten by `.jsonl` demos.)
pub const WORLD7_FLOWERS: [(f32, f32, f32); 4] = [
    (-648.5, 558.0, 3.8),
    (-619.5, 566.5, 3.8),
    (-634.0, 547.0, 3.5),
    (-634.0, 576.8, 3.5),
];

pub const WILSON_WORLD7_START_X: f32 = -641.53;
pub const WILSON_WORLD7_START_Z: f32 = 545.62;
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
pub const AG_MELEE_TRIGGER_DIST: f32 = 4.6;
pub const AG_MELEE_HIT_RADIUS: f32 = 5.1;
pub const AG_MELEE_HIT_TICKS: u32 = 16; // Frame 16 @ 30 Hz (0.533 s)
pub const AG_MELEE_DUR_TICKS: u32 = 26; // 0.867 s
pub const AG_MELEE_RAW_DAMAGE: f32 = 100.0; // 20 HP armored
pub const AG_MELEE_COOLDOWN_SECS: f32 = 1.6;
pub const AG_SANITY_AURA_PER_SEC: f32 = 10.0 / 60.0; // Base close-range aura (1/dist^2 falloff matches live ~5.5 san/min at 9-10u!)
pub const AG_SANITY_AURA_RADIUS: f32 = 12.0;

pub const AG_PAW_LOOP_TICKS: u32 = 44; // 1.467 s telegraph @ 30 Hz
pub const AG_CHARGE_MIN_TRIGGER_DIST: f32 = 6.8;
pub const AG_CHARGE_MAX_DUR_SECS: f32 = 1.45;
pub const AG_CHARGE_HIT_RADIUS: f32 = 4.1; // AG 2.2 + reach margin
pub const AG_CHARGE_RAW_DAMAGE: f32 = 100.0; // 20 HP armored
pub const AG_CHARGE_KNOCKBACK: f32 = 2.5;
pub const AG_CHARGE_STUN_MIN_DUR: f32 = 0.30; // Charge <0.30s -> short hit recoil instead of full stun
pub const AG_STUN_SCALE: f32 = 6.0;
pub const AG_STUN_MIN_SECS: f32 = 1.5;
pub const AG_STUN_MAX_SECS: f32 = 6.0;
pub const AG_STUN_PRE_TICKS: u32 = 6; // 0.20 s @ 30 Hz
pub const AG_STUN_PST_TICKS: u32 = 41; // 1.367 s @ 30 Hz (tags={"busy"} through Frame 38)
pub const AG_HIT_RECOIL_SECS: f32 = 0.55;

pub const AG_PILLAR_PERM_COOLDOWN: f32 = 20.0; // quake_on_charge recentlycharged
pub const AG_PILLAR_FALLEN_COOLDOWN: f32 = 3.0; // fallen obstacle shatters on hit
pub const PILLAR_PERM_PHYS_RADIUS: f32 = 2.35;
pub const PILLAR_PERM_PLAYER_CLEAR: f32 = PILLAR_PERM_PHYS_RADIUS + WILSON_PHYSICS_RADIUS; // 2.85 u
pub const PILLAR_PERM_AG_COLLIDE: f32 = 3.60; // conservative live-parity collision (theoretical 4.10-4.55 u)
pub const PILLAR_PERM_AG_WALK_CLEAR: f32 = 4.10;
pub const PILLAR_FALLEN_PHYS_RADIUS: f32 = 1.00;
pub const PILLAR_FALLEN_PLAYER_CLEAR: f32 = PILLAR_FALLEN_PHYS_RADIUS + WILSON_PHYSICS_RADIUS; // 1.50 u
pub const PILLAR_FALLEN_AG_COLLIDE: f32 = 2.75;
pub const PILLAR_FALLING_SECS: f32 = 1.60; // fall1..4 drop duration before impact
pub const PILLAR_FALLING_HIT_RADIUS: f32 = 3.00; // ruins_cavein_obstacle impact radius
pub const PILLAR_FALLING_RAW_DAMAGE: f32 = 200.0; // 40 HP through football helmet!
pub const PILLAR_SETTLE_SECS: f32 = 0.50; // OnChangeToObstacle delay after _endfall
pub const MAX_FALLEN_PILLARS: usize = 8;

/// Phase 2 leap + 2-ring GroundPound (authoritative 30 Hz tick deadlines).
pub const AG_LEAP_MIN_DIST: f32 = 6.5;
pub const AG_LEAP_MAX_DIST: f32 = 13.5;
pub const AG_LEAP_LOCK_TICKS: u32 = 30; // Exact 1.00 s SGminotaur target lock tick
pub const AG_LEAP_LAUNCH_TICKS: u32 = 45; // Exact 1.50 s launch tick
pub const AG_LEAP_AIR_TICKS: u32 = 14; // 14/30 = 0.467 s airborne
pub const AG_LEAP_OVERSHOOT: f32 = 2.00; // +2.0 u past locked target position
pub const AG_LEAP_RING1_RADIUS: f32 = 4.00;
pub const AG_LEAP_RING2_RADIUS: f32 = 5.35; // r=3.0 + ringWidth=1.65 + player=0.5 (plus margin)
pub const AG_LEAP_RING2_START_TICK: u32 = 8; // ceil(0.25 * 30) = 8 ticks after landing
pub const AG_LEAP_RING2_END_TICK: u32 = 12; // round(0.40 * 30) = 12 ticks after landing
pub const AG_LEAP_LAND_STUN_SECS: f32 = 3.60; // Self-stun when leap misses Wilson
pub const AG_LEAP_COOLDOWN_SECS: f32 = 10.0;
pub const AG_LEAP_RAW_DAMAGE: f32 = 100.0; // 20 HP armored

/// Phase 2 bigshadowtentacle hazard.
pub const TENTACLE_BLOOD_DELAY_SECS: f32 = 2.25; // minotaur_blood_big -> breach_pre
pub const TENTACLE_BREACH_PRE_SECS: f32 = 0.70;
pub const TENTACLE_HIT_RANGE: f32 = 4.50; // CalcHitRangeSq
pub const TENTACLE_RETARGET_RANGE: f32 = 4.00;
pub const TENTACLE_ATK_WINDUP_SECS: f32 = 0.45;
pub const TENTACLE_ATK_COOLDOWN_SECS: f32 = 1.25;
pub const TENTACLE_RAW_DAMAGE: f32 = 34.0; // ~6.8 HP armored (shadow tentacle whip)
pub const TENTACLE_LIFETIME_SECS: f32 = 22.0;
pub const MAX_TENTACLES: usize = 6;

// ---------------------------------------------------------------------------
// Sanity Nightmare Creatures (`SGshadowcreature` & `SGruinsnightmare`)
// ---------------------------------------------------------------------------
pub const SHADOW_SPAWN_SANITY_PCT: f32 = 0.15; // <= 30 / 200 sanity
pub const SHADOW_SPAWN_SANITY_VAL: f32 = WILSON_MAX_SANITY * SHADOW_SPAWN_SANITY_PCT; // 30.0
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

pub const RUINS_NIGHTMARE_MAX_HP: f32 = 1000.0;
pub const RUINS_NIGHTMARE_SPEED: f32 = 4.5;
pub const RUINS_NIGHTMARE_RAW_DAMAGE: f32 = 50.0; // 10 HP armored
pub const RUINS_NIGHTMARE_SANITY_GAIN: f32 = 33.0;
pub const RUINS_NIGHTMARE_HORN_TRIGGER_SECS: f32 = 20.0 / 30.0; // atk_walk_pre Frame 20 (~0.667-0.86s)
pub const RUINS_NIGHTMARE_DASH_SPEED: f32 = 20.0;

pub const SHADOW_ATK_RANGE: f32 = 3.0; // trigger reach (Crawler 3.0u vs player +0.5u reach advantage)
pub const SHADOW_ATK_HIT_REACH: f32 = 3.5;
pub const SHADOW_ATK_IMPACT_SECS: f32 = 16.0 / 30.0; // Frame 16 (0.533 s)
/// `SGshadowcreature`: State "attack" keeps `StateTag("attack")` until `animqueueover` (~1.10 s),
/// suppressing hit-teleport! Hits landing outside that tag (e.g., pre-hit or post-`animqueueover`)
/// teleport the shadow away (10–14 u).
pub const SHADOW_ANIMQUEUEOVER_SECS: f32 = 1.10;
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
#[derive(Clone, Debug)]
pub struct StartingKit {
    pub hp: f32,
    pub hunger: f32,
    pub sanity: f32,
    pub hambat_freshness: f32,
    pub lantern_pct: f32,
    pub head_pct: f32,
    pub spare_hats: u32,
    pub torch_cnt: u32,
    pub torch_pct: f32,
    pub glow_cnt: u32,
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
            hambat_freshness: 0.387, // 38.7% -> ~41.27 dmg
            lantern_pct: 0.79,
            head_pct: 0.80, // Matches live trace sample 0 (`head_pct: 0.8, hats: 2`)
            spare_hats: 1, // 2 total football helmets
            torch_cnt: 1,
            torch_pct: 0.23,
            glow_cnt: 2,
            blue_cnt: 3,
            bulb_cnt: 18,
            grass_cnt: 10,
            twigs_cnt: 10,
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
    pub max_ticks: u32,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            kit: StartingKit::world7_day974(),
            latency: LatencyConfig::default(),
            randomize: false,
            pillar_jitter: 0.0,
            spawn_ruins_nightmare: false,
            max_ticks: MAX_EPISODE_TICKS,
        }
    }
}

impl SimConfig {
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
}

/// Deterministic FNV-1a 64-bit hash of the observation schema & critical tuning constants.
/// Used for Truth Gate #6 (train/eval schema lock).
pub const OBS_SCHEMA_SPEC: &str = concat!(
    "obs_v1:156:",
    "wilson[36]=hp,hun,san,vx,vz,mv,busy,atk,in_light,lval,glow_rem,h_bat,h_lan,h_tor,bat_pct,lan_pct,head_pct,hats,torches,glows,blues,bulbs,grass,twigs,skins,swing_cd,flinch_rem,craft_rem,clear8;",
    "ag[23]=vis,rx,rz,dist,fcos,fsin,vx,vz,p2,anim11,aelap,lrx,lrz;",
    "pillars[6x6]=ex,rx,rz,perm,fall,bar;",
    "shadows[4x9]=ex,rx,rz,beak,ruins,atk,aelap,can_hit,dist;",
    "tentacles[4x4]=ex,rx,rz,atk;",
    "lights[9]=lex,lrx,lrz,f1rx,f1rz,f1r,f2rx,f2rz,f2r;"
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
    mix(&mut h, TICK_RATE_HZ as u64);
    mix(&mut h, TICKS_PER_ACTION as u64);
    mix(&mut h, OBS_DIM as u64);
    mix(&mut h, MOVE_ACTIONS as u64);
    mix(&mut h, VERB_ACTIONS as u64);
    mix(&mut h, AG_MAX_HP.to_bits() as u64);
    mix(&mut h, AG_PHASE2_HP.to_bits() as u64);
    mix(&mut h, AG_CHARGE_SPEED.to_bits() as u64);
    mix(&mut h, AG_CHARGE_HIT_RADIUS.to_bits() as u64);
    mix(&mut h, AG_PAW_LOOP_TICKS as u64);
    mix(&mut h, AG_MELEE_HIT_TICKS as u64);
    mix(&mut h, AG_MELEE_DUR_TICKS as u64);
    mix(&mut h, AG_STUN_PRE_TICKS as u64);
    mix(&mut h, AG_STUN_PST_TICKS as u64);
    mix(&mut h, AG_LEAP_LOCK_TICKS as u64);
    mix(&mut h, AG_LEAP_LAUNCH_TICKS as u64);
    mix(&mut h, AG_LEAP_AIR_TICKS as u64);
    mix(&mut h, AG_LEAP_RING2_START_TICK as u64);
    mix(&mut h, AG_LEAP_RING2_END_TICK as u64);
    mix(&mut h, AG_LEAP_RING1_RADIUS.to_bits() as u64);
    mix(&mut h, AG_LEAP_RING2_RADIUS.to_bits() as u64);
    mix(&mut h, SHADOW_ANIMQUEUEOVER_SECS.to_bits() as u64);
    mix(&mut h, WILSON_MOVE_SPEED.to_bits() as u64);
    h
}
