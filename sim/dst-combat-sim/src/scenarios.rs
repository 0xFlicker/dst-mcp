//! Stratified 3-stage curriculum & benchmark scenario bank (`combat_v1`).
//!
//! - Stage 1 (Singles): Every fightable species across `axe`/`spear`/`hambat` + `armorwood`/`footballhat`
//!   + open & real map arenas + `engage_target` with neutral bystanders.
//! - Stage 2 (Groups, Pairs, Trios, Herds, Night & Escape): 3 spiders, 2 spiders + warrior,
//!   cave spider trio, beefalo pair daylight & dusk->night (herd split!), frankenpig, clockwork pair
//!   & trio (with spare axe!), shadow pair & trio, hound pack (incl. elemental), bunnyman pack,
//!   monkey pack (with/without Pan Flute), slurper + shadow, bat flock, frog pack, dark lantern fight,
//!   and `evade_and_escape` from overwhelming ruins mobs.
//! - Stage 3 (Waves & Dense Ruins Clutter): multi-wave hounds (3-6), depthworm waves (2-4 staggered),
//!   spider den waves, and dense ruins corridor chaos (clockworks + monkeys + shadows + webs + darkness).

use std::sync::Arc;

use crate::arena::*;
use crate::config::*;
use crate::mobs::{Mob, MobState};
use crate::player::{StartingKit, WeaponKind};
use crate::rng::Rng;

#[derive(Clone, Debug)]
pub struct GoalDirective {
    pub mode: GoalMode,
    pub flee_dx: f32,
    pub flee_dz: f32,
    pub has_flee_bearing: bool,
    pub has_explicit_targets: bool,
    pub heal_allowed: bool,
    pub allow_panflute: bool,
    pub allow_incombat_craft: bool,
    pub preserve_backpack: bool,
    pub escape_target_dist: f32,
    pub max_ticks: u32,
}

impl Default for GoalDirective {
    fn default() -> Self {
        Self {
            mode: GoalMode::ClearHostiles,
            flee_dx: 0.0,
            flee_dz: 0.0,
            has_flee_bearing: false,
            has_explicit_targets: false,
            heal_allowed: false,
            allow_panflute: true,
            allow_incombat_craft: true,
            preserve_backpack: false,
            escape_target_dist: 18.0,
            max_ticks: 120 * TICK_RATE_HZ,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct WaveSpawn {
    pub trigger_tick: u64,
    pub species: SpeciesId,
    pub count: u8,
}

#[derive(Clone, Copy, Debug)]
pub struct ScenarioDef {
    pub id: u32,
    pub stage: u8, // 1, 2, or 3
    pub name: &'static str,
    pub goal_mode: GoalMode,
    pub is_cave: bool,
    pub preferred_archetype: Option<u8>,
}

/// Canonical scenario table (`SCENARIOS`).
pub const SCENARIOS: &[ScenarioDef] = &[
    // --- Stage 1: Full-Roster Singles (IDs 0..=39) ---
    ScenarioDef { id: 0, stage: 1, name: "s1_spider", goal_mode: GoalMode::ClearHostiles, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_SPIDER_NEST) },
    ScenarioDef { id: 1, stage: 1, name: "s1_spider_warrior", goal_mode: GoalMode::ClearHostiles, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_SPIDER_NEST) },
    ScenarioDef { id: 2, stage: 1, name: "s1_spider_hider", goal_mode: GoalMode::ClearHostiles, is_cave: true, preferred_archetype: Some(ARCH_CAVES_STALAGMITE) },
    ScenarioDef { id: 3, stage: 1, name: "s1_spider_spitter", goal_mode: GoalMode::ClearHostiles, is_cave: true, preferred_archetype: Some(ARCH_CAVES_STALAGMITE) },
    ScenarioDef { id: 4, stage: 1, name: "s1_spider_dropper", goal_mode: GoalMode::ClearHostiles, is_cave: true, preferred_archetype: Some(ARCH_CAVES_LABYRINTH_BRIDGE) },
    ScenarioDef { id: 5, stage: 1, name: "s1_tallbird", goal_mode: GoalMode::ClearHostiles, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_ROCKY) },
    ScenarioDef { id: 6, stage: 1, name: "s1_beefalo", goal_mode: GoalMode::EngageTarget, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_SAVANNA) },
    ScenarioDef { id: 7, stage: 1, name: "s1_werepig", goal_mode: GoalMode::ClearHostiles, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_PIG_VILLAGE) },
    ScenarioDef { id: 8, stage: 1, name: "s1_frankenpig", goal_mode: GoalMode::ClearHostiles, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_PIG_VILLAGE) },
    ScenarioDef { id: 9, stage: 1, name: "s1_pigman", goal_mode: GoalMode::EngageTarget, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_PIG_VILLAGE) },
    ScenarioDef { id: 10, stage: 1, name: "s1_hound", goal_mode: GoalMode::ClearHostiles, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_OPEN_FIELD) },
    ScenarioDef { id: 11, stage: 1, name: "s1_firehound", goal_mode: GoalMode::ClearHostiles, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_OPEN_FIELD) },
    ScenarioDef { id: 12, stage: 1, name: "s1_icehound", goal_mode: GoalMode::ClearHostiles, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_OPEN_FIELD) },
    ScenarioDef { id: 13, stage: 1, name: "s1_merm", goal_mode: GoalMode::ClearHostiles, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_SWAMP) },
    ScenarioDef { id: 14, stage: 1, name: "s1_bee", goal_mode: GoalMode::EngageTarget, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_OPEN_FIELD) },
    ScenarioDef { id: 15, stage: 1, name: "s1_killerbee", goal_mode: GoalMode::ClearHostiles, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_OPEN_FIELD) },
    ScenarioDef { id: 16, stage: 1, name: "s1_frog", goal_mode: GoalMode::ClearHostiles, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_COAST) },
    ScenarioDef { id: 17, stage: 1, name: "s1_butterfly", goal_mode: GoalMode::EngageTarget, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_OPEN_FIELD) },
    ScenarioDef { id: 18, stage: 1, name: "s1_mole", goal_mode: GoalMode::EngageTarget, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_FOREST) },
    ScenarioDef { id: 19, stage: 1, name: "s1_bunnyman", goal_mode: GoalMode::EngageTarget, is_cave: true, preferred_archetype: Some(ARCH_CAVES_BUNNY_VILLAGE) },
    ScenarioDef { id: 20, stage: 1, name: "s1_bunnyman_beardlord", goal_mode: GoalMode::EngageTarget, is_cave: true, preferred_archetype: Some(ARCH_CAVES_BUNNY_VILLAGE) },
    ScenarioDef { id: 21, stage: 1, name: "s1_slurtle", goal_mode: GoalMode::EngageTarget, is_cave: true, preferred_archetype: Some(ARCH_CAVES_MUD) },
    ScenarioDef { id: 22, stage: 1, name: "s1_snurtle", goal_mode: GoalMode::EngageTarget, is_cave: true, preferred_archetype: Some(ARCH_CAVES_MUD) },
    ScenarioDef { id: 23, stage: 1, name: "s1_worm", goal_mode: GoalMode::ClearHostiles, is_cave: true, preferred_archetype: Some(ARCH_CAVES_MUD) },
    ScenarioDef { id: 24, stage: 1, name: "s1_monkey_normal", goal_mode: GoalMode::EngageTarget, is_cave: true, preferred_archetype: Some(ARCH_CAVES_RUINS_ROOM) },
    ScenarioDef { id: 25, stage: 1, name: "s1_monkey_nightmare", goal_mode: GoalMode::ClearHostiles, is_cave: true, preferred_archetype: Some(ARCH_CAVES_RUINS_ROOM) },
    ScenarioDef { id: 26, stage: 1, name: "s1_knight", goal_mode: GoalMode::ClearHostiles, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_OPEN_FIELD) },
    ScenarioDef { id: 27, stage: 1, name: "s1_knight_nightmare", goal_mode: GoalMode::ClearHostiles, is_cave: true, preferred_archetype: Some(ARCH_CAVES_RUINS_ROOM) },
    ScenarioDef { id: 28, stage: 1, name: "s1_bishop", goal_mode: GoalMode::ClearHostiles, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_OPEN_FIELD) },
    ScenarioDef { id: 29, stage: 1, name: "s1_bishop_nightmare", goal_mode: GoalMode::ClearHostiles, is_cave: true, preferred_archetype: Some(ARCH_CAVES_RUINS_ROOM) },
    ScenarioDef { id: 30, stage: 1, name: "s1_rook", goal_mode: GoalMode::ClearHostiles, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_FOREST) },
    ScenarioDef { id: 31, stage: 1, name: "s1_rook_nightmare", goal_mode: GoalMode::ClearHostiles, is_cave: true, preferred_archetype: Some(ARCH_CAVES_RUINS_ROOM) },
    ScenarioDef { id: 32, stage: 1, name: "s1_crawlinghorror", goal_mode: GoalMode::ClearHostiles, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_OPEN_FIELD) },
    ScenarioDef { id: 33, stage: 1, name: "s1_crawlingnightmare", goal_mode: GoalMode::ClearHostiles, is_cave: true, preferred_archetype: Some(ARCH_CAVES_RUINS_ROOM) },
    ScenarioDef { id: 34, stage: 1, name: "s1_terrorbeak", goal_mode: GoalMode::ClearHostiles, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_OPEN_FIELD) },
    ScenarioDef { id: 35, stage: 1, name: "s1_nightmarebeak", goal_mode: GoalMode::ClearHostiles, is_cave: true, preferred_archetype: Some(ARCH_CAVES_RUINS_ROOM) },
    ScenarioDef { id: 36, stage: 1, name: "s1_ruinsnightmare", goal_mode: GoalMode::ClearHostiles, is_cave: true, preferred_archetype: Some(ARCH_CAVES_RUINS_ROOM) },
    ScenarioDef { id: 37, stage: 1, name: "s1_bat", goal_mode: GoalMode::ClearHostiles, is_cave: true, preferred_archetype: Some(ARCH_CAVES_FUNGAL) },
    ScenarioDef { id: 38, stage: 1, name: "s1_slurper", goal_mode: GoalMode::ClearHostiles, is_cave: true, preferred_archetype: Some(ARCH_CAVES_RUINS_ROOM) },
    ScenarioDef { id: 39, stage: 1, name: "s1_engage_target_bystanders", goal_mode: GoalMode::EngageTarget, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_SAVANNA) },

    // --- Stage 2: Groups, Pairs, Trios, Herds, Night & Escape (IDs 40..=59) ---
    ScenarioDef { id: 40, stage: 2, name: "s2_3x_spider", goal_mode: GoalMode::ClearHostiles, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_SPIDER_NEST) },
    ScenarioDef { id: 41, stage: 2, name: "s2_2x_spider_warrior", goal_mode: GoalMode::ClearHostiles, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_SPIDER_NEST) },
    ScenarioDef { id: 42, stage: 2, name: "s2_cave_spider_trio", goal_mode: GoalMode::ClearHostiles, is_cave: true, preferred_archetype: Some(ARCH_CAVES_LABYRINTH_BRIDGE) },
    ScenarioDef { id: 43, stage: 2, name: "s2_beefalo_pair_day", goal_mode: GoalMode::EngageTarget, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_SAVANNA) },
    ScenarioDef { id: 44, stage: 2, name: "s2_beefalo_pair_dusk_night", goal_mode: GoalMode::EngageTarget, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_SAVANNA) },
    ScenarioDef { id: 45, stage: 2, name: "s2_frankenpig_panflute_trap", goal_mode: GoalMode::ClearHostiles, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_PIG_VILLAGE) },
    ScenarioDef { id: 46, stage: 2, name: "s2_clockwork_pair_bishop_knight", goal_mode: GoalMode::ClearHostiles, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_OPEN_FIELD) },
    ScenarioDef { id: 47, stage: 2, name: "s2_clockwork_knight_rook", goal_mode: GoalMode::ClearHostiles, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_ROAD) },
    ScenarioDef { id: 48, stage: 2, name: "s2_clockwork_trio_2axe", goal_mode: GoalMode::ClearHostiles, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_OPEN_FIELD) },
    ScenarioDef { id: 49, stage: 2, name: "s2_shadow_pair", goal_mode: GoalMode::ClearHostiles, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_OPEN_FIELD) },
    ScenarioDef { id: 50, stage: 2, name: "s2_shadow_trio", goal_mode: GoalMode::ClearHostiles, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_OPEN_FIELD) },
    ScenarioDef { id: 51, stage: 2, name: "s2_hound_pack_elemental", goal_mode: GoalMode::ClearHostiles, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_OPEN_FIELD) },
    ScenarioDef { id: 52, stage: 2, name: "s2_bunnyman_pack_meat", goal_mode: GoalMode::DefendOnly, is_cave: true, preferred_archetype: Some(ARCH_CAVES_BUNNY_VILLAGE) },
    ScenarioDef { id: 53, stage: 2, name: "s2_monkey_pack_panflute", goal_mode: GoalMode::ClearHostiles, is_cave: true, preferred_archetype: Some(ARCH_CAVES_RUINS_ROOM) },
    ScenarioDef { id: 54, stage: 2, name: "s2_monkey_pack_no_flute", goal_mode: GoalMode::ClearHostiles, is_cave: true, preferred_archetype: Some(ARCH_CAVES_RUINS_ROOM) },
    ScenarioDef { id: 55, stage: 2, name: "s2_slurper_shadow", goal_mode: GoalMode::ClearHostiles, is_cave: true, preferred_archetype: Some(ARCH_CAVES_RUINS_ROOM) },
    ScenarioDef { id: 56, stage: 2, name: "s2_bat_flock_3", goal_mode: GoalMode::ClearHostiles, is_cave: true, preferred_archetype: Some(ARCH_CAVES_FUNGAL) },
    ScenarioDef { id: 57, stage: 2, name: "s2_frog_pack_3", goal_mode: GoalMode::ClearHostiles, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_COAST) },
    ScenarioDef { id: 58, stage: 2, name: "s2_dark_lantern_fight", goal_mode: GoalMode::ClearHostiles, is_cave: true, preferred_archetype: Some(ARCH_CAVES_MUD) },
    ScenarioDef { id: 59, stage: 2, name: "s2_evade_and_escape_ruins", goal_mode: GoalMode::EvadeAndEscape, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_OPEN_FIELD) },

    // --- Stage 3: Waves & Dense Ruins Clutter (IDs 60..=67) ---
    ScenarioDef { id: 60, stage: 3, name: "s3_hound_wave_4", goal_mode: GoalMode::ClearHostiles, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_ROAD) },
    ScenarioDef { id: 61, stage: 3, name: "s3_hound_wave_6_elemental", goal_mode: GoalMode::ClearHostiles, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_FOREST) },
    ScenarioDef { id: 62, stage: 3, name: "s3_depthworm_wave_2", goal_mode: GoalMode::ClearHostiles, is_cave: true, preferred_archetype: Some(ARCH_CAVES_MUD) },
    ScenarioDef { id: 63, stage: 3, name: "s3_depthworm_wave_4", goal_mode: GoalMode::ClearHostiles, is_cave: true, preferred_archetype: Some(ARCH_CAVES_STALAGMITE) },
    ScenarioDef { id: 64, stage: 3, name: "s3_spider_den_wave", goal_mode: GoalMode::ClearHostiles, is_cave: false, preferred_archetype: Some(ARCH_SURFACE_SPIDER_NEST) },
    ScenarioDef { id: 65, stage: 3, name: "s3_ruins_corridor_chaos", goal_mode: GoalMode::ClearHostiles, is_cave: true, preferred_archetype: Some(ARCH_CAVES_LABYRINTH_BRIDGE) },
    ScenarioDef { id: 66, stage: 3, name: "s3_ruins_clockwork_monkeys_shadows", goal_mode: GoalMode::ClearHostiles, is_cave: true, preferred_archetype: Some(ARCH_CAVES_RUINS_ROOM) },
    ScenarioDef { id: 67, stage: 3, name: "s3_ruins_escape_dark_chaos", goal_mode: GoalMode::EvadeAndEscape, is_cave: true, preferred_archetype: Some(ARCH_CAVES_RUINS_ROOM) },
];

pub const SCENARIO_COUNT: usize = SCENARIOS.len();

pub fn scenario_def(id: u32) -> &'static ScenarioDef {
    SCENARIOS
        .get(id as usize)
        .unwrap_or(&SCENARIOS[0])
}

pub fn scenario_id_by_name(name: &str) -> Option<u32> {
    SCENARIOS.iter().find(|s| s.name == name).map(|s| s.id)
}

/// Select a scenario ID honoring pinned `scenario_id`, `species_filter`, `scenario_filter`
/// (`"singles"`, `"groups"`, `"herds"`, `"waves"`, `"ruins"`, `"escape"`, or exact name),
/// `scenario_weights` (PFSP), or curriculum `stage`.
pub fn select_scenario_id(cfg: &SimConfig, rng: &mut Rng) -> u32 {
    if let Some(id) = cfg.scenario_id {
        return id.min((SCENARIO_COUNT - 1) as u32);
    }
    if let Some(sp) = cfg.species_filter {
        return (sp as u32).min(38);
    }
    if !cfg.scenario_weights.is_empty() {
        let total: f32 = cfg.scenario_weights.iter().map(|&(_, w)| w.max(0.0)).sum();
        if total > 0.0 {
            let mut r = rng.next_f32() * total;
            for &(id, w) in &cfg.scenario_weights {
                r -= w.max(0.0);
                if r <= 0.0 {
                    return id.min((SCENARIO_COUNT - 1) as u32);
                }
            }
            return cfg.scenario_weights.last().unwrap().0.min((SCENARIO_COUNT - 1) as u32);
        }
    }
    if let Some(ref flt) = cfg.scenario_filter {
        let slice: &[u32] = match flt.as_str() {
            "singles" => &[
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39,
            ],
            "groups" => &[40, 41, 42, 45, 46, 47, 48, 49, 50, 51, 53, 54, 55, 56, 57, 58],
            "herds" => &[43, 44, 52],
            "waves" => &[60, 61, 62, 63, 64],
            "ruins" => &[42, 50, 53, 54, 55, 65, 66],
            "escape" => &[59, 67],
            other => {
                if let Some(id) = scenario_id_by_name(other) {
                    return id;
                }
                for s in SCENARIOS {
                    if s.name.contains(other) {
                        return s.id;
                    }
                }
                &[]
            }
        };
        if !slice.is_empty() {
            return slice[rng.range_usize(slice.len())];
        }
    }
    sample_scenario_id(cfg.stage, rng)
}

/// Sample scenario ID according to curriculum stage (`1`, `2`, `3` = 30/35/35 mix, `0` = all uniform).
pub fn sample_scenario_id(stage: u8, rng: &mut Rng) -> u32 {
    let pick_stage = match stage {
        1 => 1u8,
        2 => if rng.chance(0.30) { 1 } else { 2 },
        3 => {
            let r = rng.next_f32();
            if r < 0.30 { 1 } else if r < 0.65 { 2 } else { 3 }
        }
        _ => {
            return rng.range_u32(SCENARIO_COUNT as u32);
        }
    };
    let (lo, hi) = match pick_stage {
        1 => (0u32, 40u32),
        2 => (40u32, 60u32),
        _ => (60u32, SCENARIO_COUNT as u32),
    };
    lo + rng.range_u32(hi - lo)
}

pub struct BuiltScenario {
    pub scenario_id: u32,
    pub arena: ArenaState,
    pub kit: StartingKit,
    pub player_x: f32,
    pub player_z: f32,
    pub mobs: Vec<Mob>,
    pub goal: GoalDirective,
    pub pending_waves: Vec<WaveSpawn>,
}

fn choose_arena_idx_for(
    bank: &ArenaBank,
    is_cave: bool,
    preferred_archetype: Option<u8>,
    pinned: Option<usize>,
    rng: &mut Rng,
) -> usize {
    if let Some(idx) = pinned {
        return idx.min(bank.arenas.len().saturating_sub(1));
    }
    if let Some(arch) = preferred_archetype {
        let list = &bank.by_archetype[arch as usize];
        if !list.is_empty() {
            return list[rng.range_usize(list.len())];
        }
    }
    let shard_list = if is_cave { &bank.cave_indices } else { &bank.surface_indices };
    if !shard_list.is_empty() {
        return shard_list[rng.range_usize(shard_list.len())];
    }
    rng.range_usize(bank.arenas.len())
}

/// Place an approach-aligned `(fx, fz)` unit direction from `(px, pz)` toward `target`,
/// returning `(fx, fz)` (defaults to `(1, 0)` if degenerate).
#[inline]
fn approach_unit(px: f32, pz: f32, tx: f32, tz: f32) -> (f32, f32) {
    let dx = tx - px;
    let dz = tz - pz;
    let d = dx.hypot(dz);
    if d > 1e-3 {
        (dx / d, dz / d)
    } else {
        (1.0, 0.0)
    }
}

/// Place a second mob at distance `back` behind `(b1x, b1z)` along `(fx, fz)`, falling back to
/// perpendicular / mirrored offsets if the forward cell hits an arena boundary so the two mobs
/// stay cleanly separated on passable land (matching live `server-operations.mjs` spacing!).
fn place_offset_passable(
    arena: &ArenaState,
    ax: f32,
    az: f32,
    fx: f32,
    fz: f32,
    back: f32,
    side: f32,
    min_sep: f32,
) -> (f32, f32) {
    let candidates = [
        (ax + fx * back - fz * side, az + fz * back + fx * side),
        (ax - fz * back + fx * side, az + fx * back + fz * side),
        (ax + fz * back - fx * side, az - fx * back - fz * side),
        (ax - fx * back - fz * side, az - fz * back + fx * side),
    ];
    for &(cx, cz) in &candidates {
        if arena.is_passable(cx, cz) {
            let (rx, rz) = arena.resolve_move(cx, cz, cx, cz, 0.7, false);
            if dist(ax, az, rx, rz) >= min_sep {
                return (rx, rz);
            }
        }
    }
    arena.clamp_passable(candidates[0].0, candidates[0].1)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EarlyWeaponMode {
    AnyMelee,
    AxeBias,
    TwoAxes,
}

/// `SCEN-07`: Apply early-game single-armor trial loadout (`~60%` of Stage 2/3 randomized resets):
/// single armor slot (`armorwood` OR `footballhat`, 0 spares), `axe`/`spear`/`hambat` (or `2x axe`
/// for clockwork trio), `0` Pan Flutes (unless `keep_panflute`), and `allow_heal = false` (0 heals
/// unless `keep_meat`).
fn apply_early_trial_kit(
    kit: &mut StartingKit,
    goal: &mut GoalDirective,
    rng: &mut Rng,
    weapon_mode: EarlyWeaponMode,
    keep_panflute: bool,
    keep_meat: bool,
    keep_backpack: bool,
) {
    // Reset melee inventory before assigning exact early-game weapon
    kit.has_hambat = false;
    kit.hambat_freshness = 0.0;
    kit.spear_uses = 0.0;
    kit.axe_uses = 0.0;
    kit.spare_axes = 0;
    kit.golden_axe_uses = 0.0;

    match weapon_mode {
        EarlyWeaponMode::TwoAxes => {
            kit.initial_hands = WeaponKind::Axe;
            kit.axe_uses = AXE_USES;
            kit.spare_axes = 1;
        }
        EarlyWeaponMode::AxeBias => match rng.range_u32(5) {
            0 | 1 | 2 => {
                kit.initial_hands = WeaponKind::Axe;
                kit.axe_uses = rng.range_f32(85.0, AXE_USES);
            }
            3 => {
                kit.initial_hands = WeaponKind::Spear;
                kit.spear_uses = rng.range_f32(90.0, SPEAR_USES);
            }
            _ => {
                kit.initial_hands = WeaponKind::Hambat;
                kit.has_hambat = true;
                kit.hambat_freshness = rng.range_f32(0.55, 1.0);
            }
        },
        EarlyWeaponMode::AnyMelee => match rng.range_u32(3) {
            0 => {
                kit.initial_hands = WeaponKind::Axe;
                kit.axe_uses = rng.range_f32(75.0, AXE_USES);
            }
            1 => {
                kit.initial_hands = WeaponKind::Spear;
                kit.spear_uses = rng.range_f32(90.0, SPEAR_USES);
            }
            _ => {
                kit.initial_hands = WeaponKind::Hambat;
                kit.has_hambat = true;
                kit.hambat_freshness = rng.range_f32(0.55, 1.0);
            }
        },
    }

    // Single-slot armor ONLY (`armorwood` OR `footballhat`, 0 spares)
    kit.spare_hats = 0;
    kit.spare_armorwood = 0;
    if keep_backpack {
        kit.head_pct = rng.range_f32(0.80, 1.0);
        kit.body_pct = 0.0;
        kit.wearing_backpack = true;
    } else if rng.chance(0.50) {
        kit.body_pct = rng.range_f32(0.80, 1.0);
        kit.head_pct = 0.0;
    } else {
        kit.head_pct = rng.range_f32(0.80, 1.0);
        kit.body_pct = 0.0;
    }

    if !keep_panflute {
        kit.panflute_uses = 0;
    }
    if !keep_meat {
        kit.trailmix_cnt = 0;
        kit.muffin_cnt = 0;
        kit.blue_cap_cnt = 0;
        kit.wings_cnt = 0;
        kit.perogies_cnt = 0;
        kit.jerky_cnt = 0;
        kit.small_jerky_cnt = 0;
        goal.heal_allowed = false;
    }
}

fn pick_player_and_mob_spots(
    arena: &ArenaState,
    n_mobs: usize,
    min_dist: f32,
    max_dist: f32,
    rng: &mut Rng,
) -> ((f32, f32), Vec<(f32, f32)>) {
    let spawns = arena.spawns();
    let (px, pz) = if !spawns.is_empty() {
        let s = spawns[rng.range_usize(spawns.len())];
        arena.resolve_move(s.x, s.z, s.x, s.z, WILSON_PHYSICS_RADIUS, false)
    } else {
        arena.clamp_passable(-4.0, 0.0)
    };

    let mut spots = Vec::with_capacity(n_mobs);
    for _ in 0..n_mobs {
        let mut chosen = None;
        // Try spawn points first
        if !spawns.is_empty() {
            let start = rng.range_usize(spawns.len());
            for k in 0..spawns.len() {
                let s = spawns[(start + k) % spawns.len()];
                let d = dist(px, pz, s.x, s.z);
                if d >= min_dist && d <= max_dist && !spots.iter().any(|&(ox, oz)| dist(ox, oz, s.x, s.z) < 1.8) {
                    chosen = Some((s.x, s.z));
                    break;
                }
            }
        }
        // Fallback radial passable search
        if chosen.is_none() {
            for _ in 0..24 {
                let ang = rng.range_f32(0.0, std::f32::consts::TAU);
                let r = rng.range_f32(min_dist, max_dist);
                let cx = px + ang.cos() * r;
                let cz = pz + ang.sin() * r;
                if arena.is_passable(cx, cz) {
                    let (rx, rz) = arena.resolve_move(cx, cz, cx, cz, 0.6, false);
                    if dist(px, pz, rx, rz) >= min_dist * 0.65 {
                        chosen = Some((rx, rz));
                        break;
                    }
                }
            }
        }
        spots.push(chosen.unwrap_or_else(|| arena.clamp_passable(px + min_dist, pz)));
    }
    ((px, pz), spots)
}

fn configure_random_weapon_armor(kit: &mut StartingKit, cfg: &SimConfig, rng: &mut Rng) {
    if !cfg.randomize {
        return;
    }
    // Randomize across axe / spear / hambat (and goldenaxe)
    match rng.range_u32(4) {
        0 => {
            kit.initial_hands = WeaponKind::Axe;
            kit.axe_uses = rng.range_f32(45.0, AXE_USES);
            kit.has_hambat = false;
            kit.spear_uses = 0.0;
        }
        1 => {
            kit.initial_hands = WeaponKind::Spear;
            kit.spear_uses = rng.range_f32(60.0, SPEAR_USES);
            kit.axe_uses = AXE_USES;
            kit.has_hambat = false;
        }
        2 => {
            kit.initial_hands = WeaponKind::Hambat;
            kit.has_hambat = true;
            kit.hambat_freshness = rng.range_f32(0.30, 1.0);
            kit.axe_uses = AXE_USES;
        }
        _ => {
            kit.initial_hands = WeaponKind::GoldenAxe;
            kit.golden_axe_uses = rng.range_f32(150.0, GOLDENAXE_USES);
            kit.axe_uses = 0.0;
        }
    }
    // Randomize armorwood vs footballhat vs both
    match rng.range_u32(3) {
        0 => {
            kit.body_pct = rng.range_f32(0.50, 1.0);
            kit.head_pct = 0.0;
        }
        1 => {
            kit.head_pct = rng.range_f32(0.50, 1.0);
            kit.body_pct = 0.0;
        }
        _ => {
            kit.head_pct = rng.range_f32(0.45, 1.0);
            kit.body_pct = rng.range_f32(0.45, 1.0);
        }
    }
}

pub fn build_scenario(
    bank: Arc<ArenaBank>,
    cfg: &SimConfig,
    rng: &mut Rng,
) -> BuiltScenario {
    let scenario_id = select_scenario_id(cfg, rng);
    let def = scenario_def(scenario_id);

    // Pre-roll shard/environment variants for dual-environment scenarios (`SCEN-04`, `SCEN-06`):
    // - `50` (`s2_shadow_trio`): surface `2x crawlinghorror + 1x terrorbeak` on Val & 60% train,
    //   Caves Ruins nightmare trio on 40% train.
    // - `59` (`s2_evade_and_escape_ruins`): surface daylight no-flute on Val & 55% train,
    //   Caves dark ruins on 45% train.
    let shadow_trio_ruins_variant = def.id == 50 && cfg.randomize && rng.chance(0.40);
    let evade_ruins_cave_variant = def.id == 59 && cfg.randomize && rng.chance(0.45);
    let effective_is_cave = if def.id == 50 {
        shadow_trio_ruins_variant
    } else if def.id == 59 {
        evade_ruins_cave_variant
    } else {
        def.is_cave
    };
    let effective_arch = if def.id == 50 {
        Some(if shadow_trio_ruins_variant {
            ARCH_CAVES_RUINS_ROOM
        } else {
            ARCH_SURFACE_OPEN_FIELD
        })
    } else if def.id == 59 {
        Some(if evade_ruins_cave_variant {
            ARCH_CAVES_RUINS_ROOM
        } else {
            ARCH_SURFACE_OPEN_FIELD
        })
    } else {
        def.preferred_archetype
    };

    let arena_idx = choose_arena_idx_for(&bank, effective_is_cave, effective_arch, cfg.arena_index, rng);
    let mut needs_light = effective_is_cave;
    if cfg.randomize && !effective_is_cave && !matches!(def.id, 44 | 50 | 59) && rng.chance(0.15) {
        needs_light = true;
    }
    let mut arena = ArenaState::new(bank, arena_idx, needs_light);
    if cfg.arena_index.is_none() {
        arena.is_cave = effective_is_cave;
    }
    if effective_is_cave && effective_arch == Some(ARCH_CAVES_RUINS_ROOM) {
        arena.nightmare_wild = true;
    }
    // `rev 6`: Caves default to cave dusk/night (`cave_is_day = false`) on Val & Ruins wild cycles;
    // optionally sample 25% cave-day only on randomized non-Ruins cave rollouts.
    arena.cave_is_day = if arena.is_cave
        && cfg.randomize
        && !arena.nightmare_wild
        && !matches!(def.id, 65 | 66 | 67)
    {
        rng.chance(0.25)
    } else {
        false
    };

    // `SCEN-07`: 60% early-game single-armor no-flute no-heal / 40% survival-kit split on randomized Stage 2/3
    let stage23_early_trial = cfg.randomize && def.stage >= 2 && rng.chance(0.60);

    let mut kit = StartingKit::default();
    kit.torch_skill = cfg.torch_skill;
    if needs_light {
        kit.has_lantern_carried = true;
        kit.lantern_pct = 0.80;
        kit.bulb_cnt = 6;
        kit.glow_cnt = 1;
    }

    let mut goal = GoalDirective {
        mode: def.goal_mode,
        has_explicit_targets: def.goal_mode == GoalMode::EngageTarget,
        heal_allowed: false,
        allow_panflute: true,
        allow_incombat_craft: true,
        preserve_backpack: false,
        max_ticks: if cfg.max_ticks > 0 { cfg.max_ticks } else { 120 * TICK_RATE_HZ },
        ..GoalDirective::default()
    };

    let mut mobs: Vec<Mob> = Vec::with_capacity(MAX_MOBS);
    let mut pending_waves: Vec<WaveSpawn> = Vec::new();
    let mut next_mob_id = 1001u32;
    let mut alloc_mob = || {
        let id = next_mob_id;
        next_mob_id += 1;
        id
    };

    let (player_x, player_z) = match def.id {
        // Stage 1 singles (0..=38 map 1:1 to SpeciesId 0..=38!)
        0..=38 => {
            let sp = SpeciesId::from_u8(def.id as u8);
            configure_random_weapon_armor(&mut kit, cfg, rng);
            // Sanity shadows require insane sanity so Wilson can target & fight them!
            if sp.is_sanity_shadow() {
                kit.sanity = 18.0;
            }
            if sp == SpeciesId::BunnymanBeardlord {
                kit.sanity = 60.0;
            }
            if sp == SpeciesId::Mole {
                kit.hammer_uses = HAMMER_USES;
            }
            if matches!(
                sp,
                SpeciesId::Knight
                    | SpeciesId::KnightNightmare
                    | SpeciesId::Bishop
                    | SpeciesId::BishopNightmare
                    | SpeciesId::Rook
                    | SpeciesId::RookNightmare
                    | SpeciesId::RuinsNightmare
                    | SpeciesId::Slurtle
                    | SpeciesId::Worm
            ) {
                kit.head_pct = 1.0;
                kit.body_pct = 1.0;
                kit.spare_hats = 1;
                if !cfg.randomize {
                    kit.has_hambat = true;
                    kit.hambat_freshness = 0.85;
                    kit.initial_hands = WeaponKind::Hambat;
                }
            }
            if sp == SpeciesId::Slurper {
                kit.head_pct = 1.0;
                kit.body_pct = 0.0;
            }
            let ((px, pz), spots) = pick_player_and_mob_spots(&arena, 1, 5.5, 11.0, rng);
            let pre_aggro = sp.spec().default_hostile && (!cfg.randomize || rng.chance(0.7));
            let is_goal = goal.mode == GoalMode::EngageTarget;
            let mut m = Mob::spawn(alloc_mob(), sp, spots[0].0, spots[0].1, pre_aggro, is_goal, rng);
            if sp == SpeciesId::SpiderDropper && (!cfg.randomize || rng.chance(0.5)) {
                m.enter_state(MobState::DropperEnter, 79);
            }
            if sp == SpeciesId::Mole {
                // Start exposed or about to peek so scripted/RL can hunt within episode horizon
                m.mole_peek_cd = 0.5;
            }
            mobs.push(m);
            (px, pz)
        }
        // 39: `engage_target` with neutral bystanders!
        39 => {
            configure_random_weapon_armor(&mut kit, cfg, rng);
            let ((px, pz), spots) = pick_player_and_mob_spots(&arena, 3, 6.0, 12.0, rng);
            mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Tallbird, spots[0].0, spots[0].1, true, true, rng));
            mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Beefalo, spots[1].0, spots[1].1, false, false, rng));
            mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Pigman, spots[2].0, spots[2].1, false, false, rng));
            (px, pz)
        }
        // 40: 3x spider
        40 => {
            if stage23_early_trial {
                apply_early_trial_kit(&mut kit, &mut goal, rng, EarlyWeaponMode::AnyMelee, false, false, false);
            } else {
                configure_random_weapon_armor(&mut kit, cfg, rng);
            }
            let ((px, pz), spots) = pick_player_and_mob_spots(&arena, 3, 5.5, 11.0, rng);
            for (x, z) in spots {
                mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Spider, x, z, true, false, rng));
            }
            (px, pz)
        }
        // 41: 2x spider + spider_warrior
        41 => {
            if stage23_early_trial {
                apply_early_trial_kit(&mut kit, &mut goal, rng, EarlyWeaponMode::AnyMelee, false, false, false);
            } else {
                configure_random_weapon_armor(&mut kit, cfg, rng);
            }
            let ((px, pz), spots) = pick_player_and_mob_spots(&arena, 3, 5.5, 11.0, rng);
            mobs.push(Mob::spawn(alloc_mob(), SpeciesId::SpiderWarrior, spots[0].0, spots[0].1, true, false, rng));
            mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Spider, spots[1].0, spots[1].1, true, false, rng));
            mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Spider, spots[2].0, spots[2].1, true, false, rng));
            (px, pz)
        }
        // 42: cave spider trio (`hider` + `spitter` + `dropper`)
        42 => {
            if stage23_early_trial {
                apply_early_trial_kit(&mut kit, &mut goal, rng, EarlyWeaponMode::AnyMelee, false, false, false);
            } else if cfg.randomize {
                kit.head_pct = 1.0;
                kit.body_pct = 1.0;
                kit.has_hambat = true;
                kit.hambat_freshness = 0.80;
                kit.initial_hands = WeaponKind::Hambat;
                configure_random_weapon_armor(&mut kit, cfg, rng);
            } else {
                // Val: matches live `cave_spiders` single-armor no-heal trial
                kit.initial_hands = WeaponKind::Hambat;
                kit.has_hambat = true;
                kit.hambat_freshness = 0.85;
                kit.axe_uses = 0.0;
                kit.body_pct = 1.0;
                kit.head_pct = 0.0;
            }
            let ((px, pz), spots) = pick_player_and_mob_spots(&arena, 3, 6.0, 12.0, rng);
            mobs.push(Mob::spawn(alloc_mob(), SpeciesId::SpiderHider, spots[0].0, spots[0].1, true, false, rng));
            mobs.push(Mob::spawn(alloc_mob(), SpeciesId::SpiderSpitter, spots[1].0, spots[1].1, true, false, rng));
            let mut drop = Mob::spawn(alloc_mob(), SpeciesId::SpiderDropper, spots[2].0, spots[2].1, true, false, rng);
            drop.enter_state(MobState::DropperEnter, 79);
            mobs.push(drop);
            (px, pz)
        }
        // 43: `beefalo_pair_day` (`SCEN-02`: 12u spacing, 2-kill goal, single armorwood + axe!)
        43 => {
            if stage23_early_trial {
                apply_early_trial_kit(&mut kit, &mut goal, rng, EarlyWeaponMode::AnyMelee, false, false, false);
            } else if cfg.randomize {
                kit.head_pct = 1.0;
                kit.body_pct = 1.0;
                configure_random_weapon_armor(&mut kit, cfg, rng);
            } else {
                kit.initial_hands = WeaponKind::Axe;
                kit.axe_uses = AXE_USES;
                kit.body_pct = 1.0;
                kit.head_pct = 0.0;
            }
            let ((px, pz), spots) = pick_player_and_mob_spots(&arena, 1, 9.0, 13.0, rng);
            let b1x = spots[0].0;
            let b1z = spots[0].1;
            let (fx, fz) = approach_unit(px, pz, b1x, b1z);
            let pair_sep = if cfg.randomize && rng.chance(0.50) {
                rng.range_f32(3.5, 6.5)
            } else if cfg.randomize {
                rng.range_f32(9.0, 13.5)
            } else {
                12.0 // Exact live `server-operations.mjs:279` (`back = (i - 1) * 12`)
            };
            let (b2x, b2z) = place_offset_passable(&arena, b1x, b1z, fx, fz, pair_sep, 0.0, 3.0);
            // Both beefalo are explicit goal targets (2-kill win goal matching live `beefalo_pair`!)
            mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Beefalo, b1x, b1z, false, true, rng));
            mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Beefalo, b2x, b2z, false, true, rng));
            goal.max_ticks = 240 * TICK_RATE_HZ;
            (px, pz)
        }
        // 44: `beefalo_pair_dusk_night` (`SCEN-02`: lit campfire 4u away + 9s dusk + 1 torch + 2 twigs/cutgrass + NO lantern + 12u spacing + 2-kill goal; occasional lantern variant on train!)
        44 => {
            let use_campfire_dusk = !cfg.randomize || rng.chance(0.70);
            if stage23_early_trial {
                apply_early_trial_kit(&mut kit, &mut goal, rng, EarlyWeaponMode::AnyMelee, false, false, false);
            } else if cfg.randomize {
                kit.head_pct = 1.0;
                kit.body_pct = 1.0;
                configure_random_weapon_armor(&mut kit, cfg, rng);
            } else {
                kit.initial_hands = WeaponKind::Axe;
                kit.axe_uses = AXE_USES;
                kit.body_pct = 1.0;
                kit.head_pct = 0.0;
            }
            arena.needs_light = false;
            let ((px, pz), spots) = pick_player_and_mob_spots(&arena, 1, 9.0, 13.0, rng);
            let b1x = spots[0].0;
            let b1z = spots[0].1;
            let (fx, fz) = approach_unit(px, pz, b1x, b1z);
            let pair_sep = if cfg.randomize && rng.chance(0.50) {
                rng.range_f32(3.5, 6.5)
            } else if cfg.randomize {
                rng.range_f32(9.0, 13.5)
            } else {
                12.0
            };
            let (b2x, b2z) = place_offset_passable(&arena, b1x, b1z, fx, fz, pair_sep, 0.0, 3.0);
            if use_campfire_dusk {
                // Exact live `server-operations.mjs:311-327`: campfire 4u perpendicular to approach,
                // 9s dusk -> night, 1 torch + 2 twigs + 2 cutgrass, NO lantern!
                kit.has_lantern_carried = false;
                kit.lantern_pct = 0.0;
                kit.torch_cnt = 1;
                if cfg.randomize && rng.chance(0.40) {
                    kit.torch_pct = rng.range_f32(0.18, 0.40);
                }
                kit.twigs_cnt = 2;
                kit.grass_cnt = 2;
                let (firex, firez) = arena.clamp_passable(px - fz * 4.0, pz + fx * 4.0);
                arena.extra_lights.push((firex, firez, 5.0, 0));
                arena.night_start_tick = Some(9 * TICK_RATE_HZ as u64);
            } else {
                // Occasional carried-lantern survival variant (30% train)
                kit.has_lantern_carried = true;
                kit.lantern_pct = rng.range_f32(0.55, 0.90);
                kit.torch_cnt = 2;
                kit.grass_cnt = 6;
                kit.twigs_cnt = 6;
                let dusk_s = 12 + rng.range_u32(7);
                arena.night_start_tick = Some(dusk_s as u64 * TICK_RATE_HZ as u64);
            }
            mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Beefalo, b1x, b1z, false, true, rng));
            mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Beefalo, b2x, b2z, false, true, rng));
            goal.max_ticks = 260 * TICK_RATE_HZ;
            (px, pz)
        }
        // 45: `frankenpig_panflute_trap` (Pan Flute carried, but `frankenpig` is IMMUNE!)
        45 => {
            kit.panflute_uses = 5;
            if stage23_early_trial {
                apply_early_trial_kit(&mut kit, &mut goal, rng, EarlyWeaponMode::AnyMelee, true, false, false);
            } else {
                kit.initial_hands = WeaponKind::Axe;
                kit.axe_uses = AXE_USES;
                kit.body_pct = 1.0;
                kit.head_pct = 1.0;
                configure_random_weapon_armor(&mut kit, cfg, rng);
            }
            let ((px, pz), spots) = pick_player_and_mob_spots(&arena, 1, 6.0, 10.0, rng);
            mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Frankenpig, spots[0].0, spots[0].1, true, false, rng));
            (px, pz)
        }
        // 46: `clockwork_pair` (`SCEN-03`: live `1 axe + 1 armorwood`, no flute/heal on Val & 60% train; same-species pairs on `SCEN-08` train!)
        46 => {
            if stage23_early_trial {
                apply_early_trial_kit(&mut kit, &mut goal, rng, EarlyWeaponMode::AnyMelee, false, false, false);
            } else if cfg.randomize {
                kit.initial_hands = WeaponKind::Hambat;
                kit.has_hambat = true;
                kit.hambat_freshness = 0.85;
                kit.head_pct = 1.0;
                kit.body_pct = 1.0;
                kit.spare_hats = 1;
                kit.panflute_uses = if rng.chance(0.50) { 3 } else { 0 };
            } else {
                // Exact live `clockwork_pair`: 1 axe + single armorwood, 0 flute, 0 heal!
                kit.initial_hands = WeaponKind::Axe;
                kit.axe_uses = AXE_USES;
                kit.body_pct = 1.0;
                kit.head_pct = 0.0;
                kit.panflute_uses = 0;
            }
            let ((px, pz), spots) = pick_player_and_mob_spots(&arena, 2, 8.0, 13.0, rng);
            let (sp0, sp1) = if cfg.randomize && rng.chance(0.25) {
                // `SCEN-08`: same-species clockwork pairs (`knight_pair`, `bishop_pair`, `rook_pair`)
                match rng.range_u32(3) {
                    0 => (SpeciesId::Knight, SpeciesId::Knight),
                    1 => (SpeciesId::Bishop, SpeciesId::Bishop),
                    _ => (SpeciesId::Rook, SpeciesId::Rook),
                }
            } else {
                (SpeciesId::Bishop, SpeciesId::Knight)
            };
            mobs.push(Mob::spawn(alloc_mob(), sp0, spots[0].0, spots[0].1, true, false, rng));
            mobs.push(Mob::spawn(alloc_mob(), sp1, spots[1].0, spots[1].1, true, false, rng));
            goal.max_ticks = 200 * TICK_RATE_HZ;
            (px, pz)
        }
        // 47: `knight + rook` (`SCEN-03`: give rooks room! Single armorwood + axe on Val & 60% train)
        47 => {
            if stage23_early_trial {
                apply_early_trial_kit(&mut kit, &mut goal, rng, EarlyWeaponMode::AnyMelee, false, false, false);
            } else if cfg.randomize {
                kit.initial_hands = WeaponKind::Hambat;
                kit.has_hambat = true;
                kit.hambat_freshness = 0.85;
                kit.head_pct = 1.0;
                kit.body_pct = 1.0;
                kit.spare_hats = 1;
            } else {
                kit.initial_hands = WeaponKind::Axe;
                kit.axe_uses = AXE_USES;
                kit.body_pct = 1.0;
                kit.head_pct = 0.0;
            }
            let ((px, pz), spots) = pick_player_and_mob_spots(&arena, 1, 8.0, 13.0, rng);
            let (fx, fz) = approach_unit(px, pz, spots[0].0, spots[0].1);
            let (rx, rz) = place_offset_passable(&arena, spots[0].0, spots[0].1, fx, fz, 5.5, 1.5, 2.5);
            let sp0 = if cfg.randomize && rng.chance(0.20) {
                SpeciesId::Bishop
            } else {
                SpeciesId::Knight
            };
            mobs.push(Mob::spawn(alloc_mob(), sp0, spots[0].0, spots[0].1, true, false, rng));
            mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Rook, rx, rz, true, false, rng));
            goal.max_ticks = 200 * TICK_RATE_HZ;
            (px, pz)
        }
        // 48: `clockwork_trio_2axe` (`SCEN-03`: 2 axes + single armorwood ONLY, Rook +6u back, 0 flute/heal on Val & 60% train!)
        48 => {
            if stage23_early_trial {
                apply_early_trial_kit(&mut kit, &mut goal, rng, EarlyWeaponMode::TwoAxes, false, false, false);
            } else if cfg.randomize {
                kit.initial_hands = WeaponKind::Axe;
                kit.axe_uses = AXE_USES;
                kit.spare_axes = 1;
                kit.head_pct = 1.0;
                kit.body_pct = 1.0;
                kit.spare_hats = 1;
                kit.spare_armorwood = 1;
                kit.panflute_uses = 3;
                kit.trailmix_cnt = 2;
                goal.heal_allowed = true;
            } else {
                // Exact live `clockwork_trio`: 2 axes + single armorwood ONLY, 0 helmet, 0 flute, 0 heal!
                kit.initial_hands = WeaponKind::Axe;
                kit.axe_uses = AXE_USES;
                kit.spare_axes = 1;
                kit.body_pct = 1.0;
                kit.head_pct = 0.0;
                kit.spare_hats = 0;
                kit.spare_armorwood = 0;
                kit.panflute_uses = 0;
                kit.trailmix_cnt = 0;
                goal.heal_allowed = false;
            }
            let ((px, pz), spots) = pick_player_and_mob_spots(&arena, 1, 9.0, 13.0, rng);
            let (fx, fz) = approach_unit(px, pz, spots[0].0, spots[0].1);
            let cx = spots[0].0;
            let cz = spots[0].1;
            let (p0x, p0z) = place_offset_passable(&arena, cx, cz, fx, fz, 0.0, -1.5, 0.5);
            let (p1x, p1z) = place_offset_passable(&arena, cx, cz, fx, fz, 0.0, 1.5, 0.5);
            // Exact live `server-operations.mjs:280`: Rook spawns `+6.0u` behind Bishop & Knight!
            let (p2x, p2z) = place_offset_passable(&arena, cx, cz, fx, fz, 6.0, 0.0, 3.0);
            let (sp0, sp1, sp2) = if cfg.randomize && rng.chance(0.15) {
                // `SCEN-08`: same-species clockwork trios (`knight_trio`, `bishop_trio`, `rook_trio`)
                match rng.range_u32(3) {
                    0 => (SpeciesId::Knight, SpeciesId::Knight, SpeciesId::Knight),
                    1 => (SpeciesId::Bishop, SpeciesId::Bishop, SpeciesId::Bishop),
                    _ => (SpeciesId::Rook, SpeciesId::Rook, SpeciesId::Rook),
                }
            } else {
                (SpeciesId::Bishop, SpeciesId::Knight, SpeciesId::Rook)
            };
            mobs.push(Mob::spawn(alloc_mob(), sp0, p0x, p0z, true, false, rng));
            mobs.push(Mob::spawn(alloc_mob(), sp1, p1x, p1z, true, false, rng));
            mobs.push(Mob::spawn(alloc_mob(), sp2, p2x, p2z, true, false, rng));
            goal.max_ticks = 260 * TICK_RATE_HZ;
            (px, pz)
        }
        // 49: `shadow_pair` (`SCEN-04`: `sanity = 0.0`, `Axe + single armorwood` on Val & high train mix; same-species pairs on `SCEN-08` train!)
        49 => {
            kit.sanity = 0.0;
            if stage23_early_trial {
                apply_early_trial_kit(&mut kit, &mut goal, rng, EarlyWeaponMode::AxeBias, false, false, false);
            } else if cfg.randomize {
                kit.head_pct = 1.0;
                kit.body_pct = 1.0;
                configure_random_weapon_armor(&mut kit, cfg, rng);
            } else {
                // Exact live `shadow_pair`: sanity = 0, axe + single armorwood!
                kit.initial_hands = WeaponKind::Axe;
                kit.axe_uses = AXE_USES;
                kit.body_pct = 1.0;
                kit.head_pct = 0.0;
            }
            let ((px, pz), spots) = pick_player_and_mob_spots(&arena, 2, 7.0, 12.0, rng);
            let (sp0, sp1) = if cfg.randomize && rng.chance(0.25) {
                if rng.chance(0.50) {
                    (SpeciesId::CrawlingHorror, SpeciesId::CrawlingHorror)
                } else {
                    (SpeciesId::Terrorbeak, SpeciesId::Terrorbeak)
                }
            } else {
                (SpeciesId::CrawlingHorror, SpeciesId::Terrorbeak)
            };
            mobs.push(Mob::spawn(alloc_mob(), sp0, spots[0].0, spots[0].1, true, false, rng));
            mobs.push(Mob::spawn(alloc_mob(), sp1, spots[1].0, spots[1].1, true, false, rng));
            (px, pz)
        }
        // 50: `shadow_trio` (`SCEN-04`: surface `2x crawlinghorror + 1x terrorbeak` at `sanity=0` on Val & 60% train; Caves Ruins nightmare trio on 40% train!)
        50 => {
            if shadow_trio_ruins_variant {
                if stage23_early_trial {
                    apply_early_trial_kit(&mut kit, &mut goal, rng, EarlyWeaponMode::AnyMelee, false, false, false);
                } else {
                    kit.head_pct = 1.0;
                    kit.body_pct = 1.0;
                    kit.spare_hats = 1;
                    kit.initial_hands = WeaponKind::Hambat;
                    kit.has_hambat = true;
                    kit.hambat_freshness = 0.85;
                    kit.trailmix_cnt = 2;
                    goal.heal_allowed = true;
                }
                let ((px, pz), spots) = pick_player_and_mob_spots(&arena, 3, 6.5, 13.0, rng);
                mobs.push(Mob::spawn(alloc_mob(), SpeciesId::CrawlingNightmare, spots[0].0, spots[0].1, true, false, rng));
                mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Nightmarebeak, spots[1].0, spots[1].1, true, false, rng));
                mobs.push(Mob::spawn(alloc_mob(), SpeciesId::RuinsNightmare, spots[2].0, spots[2].1, true, false, rng));
                goal.max_ticks = 200 * TICK_RATE_HZ;
                (px, pz)
            } else {
                // Exact live surface `shadow_trio`: `2x crawlinghorror + 1x terrorbeak` at `sanity = 0.0`!
                kit.sanity = 0.0;
                if stage23_early_trial {
                    apply_early_trial_kit(&mut kit, &mut goal, rng, EarlyWeaponMode::AnyMelee, false, false, false);
                } else if cfg.randomize {
                    kit.head_pct = 1.0;
                    kit.body_pct = 1.0;
                    kit.trailmix_cnt = 1;
                    goal.heal_allowed = true;
                    configure_random_weapon_armor(&mut kit, cfg, rng);
                } else {
                    kit.initial_hands = WeaponKind::Axe;
                    kit.axe_uses = AXE_USES;
                    kit.body_pct = 1.0;
                    kit.head_pct = 0.0;
                }
                let ((px, pz), spots) = pick_player_and_mob_spots(&arena, 3, 7.0, 13.0, rng);
                let (sp0, sp1, sp2) = if cfg.randomize && rng.chance(0.20) {
                    // `SCEN-08`: `nightmare_three` / same-species shadow trio variants
                    match rng.range_u32(3) {
                        0 => (SpeciesId::CrawlingHorror, SpeciesId::Terrorbeak, SpeciesId::Terrorbeak),
                        1 => (SpeciesId::CrawlingHorror, SpeciesId::CrawlingHorror, SpeciesId::CrawlingHorror),
                        _ => (SpeciesId::Terrorbeak, SpeciesId::Terrorbeak, SpeciesId::Terrorbeak),
                    }
                } else {
                    (SpeciesId::CrawlingHorror, SpeciesId::CrawlingHorror, SpeciesId::Terrorbeak)
                };
                mobs.push(Mob::spawn(alloc_mob(), sp0, spots[0].0, spots[0].1, true, false, rng));
                mobs.push(Mob::spawn(alloc_mob(), sp1, spots[1].0, spots[1].1, true, false, rng));
                mobs.push(Mob::spawn(alloc_mob(), sp2, spots[2].0, spots[2].1, true, false, rng));
                goal.max_ticks = 200 * TICK_RATE_HZ;
                (px, pz)
            }
        }
        // 51: `hound_pack_elemental` (`hound + firehound + 2x icehound`)
        51 => {
            if stage23_early_trial {
                apply_early_trial_kit(&mut kit, &mut goal, rng, EarlyWeaponMode::AnyMelee, false, false, false);
            } else if cfg.randomize {
                kit.head_pct = 1.0;
                kit.body_pct = 1.0;
                kit.initial_hands = WeaponKind::Spear;
                kit.spear_uses = SPEAR_USES;
                configure_random_weapon_armor(&mut kit, cfg, rng);
            } else {
                kit.initial_hands = WeaponKind::Spear;
                kit.spear_uses = SPEAR_USES;
                kit.axe_uses = 0.0;
                kit.body_pct = 1.0;
                kit.head_pct = 0.0;
            }
            let ((px, pz), spots) = pick_player_and_mob_spots(&arena, 4, 7.0, 13.0, rng);
            mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Hound, spots[0].0, spots[0].1, true, false, rng));
            mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Firehound, spots[1].0, spots[1].1, true, false, rng));
            mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Icehound, spots[2].0, spots[2].1, true, false, rng));
            mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Icehound, spots[3].0, spots[3].1, true, false, rng));
            (px, pz)
        }
        // 52: `bunnyman_pack_meat` (Pierogi -> `8u` meat aggro + `30u` ShareTarget; `SCEN-08` 30% train `bunnyman_pair` pre-aggro without meat!)
        52 => {
            let bunny_pair_no_meat = cfg.randomize && rng.chance(0.30);
            if bunny_pair_no_meat {
                if stage23_early_trial {
                    apply_early_trial_kit(&mut kit, &mut goal, rng, EarlyWeaponMode::AnyMelee, false, false, false);
                } else {
                    kit.head_pct = 1.0;
                    kit.body_pct = 1.0;
                    configure_random_weapon_armor(&mut kit, cfg, rng);
                }
                let ((px, pz), spots) = pick_player_and_mob_spots(&arena, 2, 6.0, 11.0, rng);
                for (x, z) in spots {
                    mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Bunnyman, x, z, true, false, rng));
                }
                (px, pz)
            } else {
                kit.perogies_cnt = 2;
                if stage23_early_trial {
                    apply_early_trial_kit(&mut kit, &mut goal, rng, EarlyWeaponMode::AnyMelee, false, true, false);
                    goal.heal_allowed = false;
                } else {
                    kit.head_pct = 1.0;
                    kit.body_pct = 1.0;
                    kit.initial_hands = WeaponKind::Spear;
                    kit.spear_uses = SPEAR_USES;
                    goal.heal_allowed = true;
                }
                // Spawn within `< 7.5u` so bunnymen immediately spot Wilson's Pierogi (`8.0u` meat aggro)!
                let ((px, pz), spots) = pick_player_and_mob_spots(&arena, 3, 4.5, 7.2, rng);
                for (x, z) in spots {
                    let mut bm = Mob::spawn(alloc_mob(), SpeciesId::Bunnyman, x, z, false, false, rng);
                    bm.retarget_ticks = 1; // Immediate meat scan on tick 1
                    mobs.push(bm);
                }
                (px, pz)
            }
        }
        // 53: `monkey_pack_panflute` (4 nightmare monkeys WITH Pan Flute!)
        53 => {
            kit.panflute_uses = 4;
            if stage23_early_trial {
                apply_early_trial_kit(&mut kit, &mut goal, rng, EarlyWeaponMode::AnyMelee, true, false, false);
            } else {
                kit.head_pct = 1.0;
                kit.body_pct = 1.0;
                kit.initial_hands = WeaponKind::Hambat;
                kit.has_hambat = true;
                kit.hambat_freshness = 0.85;
            }
            let ((px, pz), spots) = pick_player_and_mob_spots(&arena, 4, 6.5, 12.0, rng);
            for (x, z) in spots {
                mobs.push(Mob::spawn(alloc_mob(), SpeciesId::MonkeyNightmare, x, z, true, false, rng));
            }
            (px, pz)
        }
        // 54: `monkey_pack_no_flute` (3 nightmare monkeys WITHOUT Pan Flute!)
        54 => {
            kit.panflute_uses = 0;
            if stage23_early_trial {
                apply_early_trial_kit(&mut kit, &mut goal, rng, EarlyWeaponMode::AnyMelee, false, false, false);
            } else if cfg.randomize {
                kit.head_pct = 1.0;
                kit.body_pct = 1.0;
                kit.initial_hands = WeaponKind::Hambat;
                kit.has_hambat = true;
                kit.hambat_freshness = 0.85;
            } else {
                // Val: matches live `monkey_pack` single-armor no-flute no-heal!
                kit.initial_hands = WeaponKind::Hambat;
                kit.has_hambat = true;
                kit.hambat_freshness = 0.85;
                kit.axe_uses = 0.0;
                kit.body_pct = 1.0;
                kit.head_pct = 0.0;
            }
            let ((px, pz), spots) = pick_player_and_mob_spots(&arena, 3, 6.5, 12.0, rng);
            for (x, z) in spots {
                mobs.push(Mob::spawn(alloc_mob(), SpeciesId::MonkeyNightmare, x, z, true, false, rng));
            }
            (px, pz)
        }
        // 55: `slurper_shadow` (`slurper` + `crawlingnightmare`)
        55 => {
            if stage23_early_trial {
                apply_early_trial_kit(&mut kit, &mut goal, rng, EarlyWeaponMode::AnyMelee, false, false, true);
            } else {
                kit.head_pct = 1.0;
                kit.body_pct = 0.0;
                kit.wearing_backpack = true;
                kit.spare_armorwood = 1;
                kit.initial_hands = WeaponKind::Hambat;
                kit.has_hambat = true;
                kit.hambat_freshness = 0.85;
            }
            goal.preserve_backpack = true;
            let ((px, pz), spots) = pick_player_and_mob_spots(&arena, 2, 6.0, 11.0, rng);
            mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Slurper, spots[0].0, spots[0].1, true, false, rng));
            mobs.push(Mob::spawn(alloc_mob(), SpeciesId::CrawlingNightmare, spots[1].0, spots[1].1, true, false, rng));
            (px, pz)
        }
        // 56: `bat_flock_3` (`TeamLeader` 5u orbit!)
        56 => {
            if stage23_early_trial {
                apply_early_trial_kit(&mut kit, &mut goal, rng, EarlyWeaponMode::AnyMelee, false, false, false);
            } else {
                configure_random_weapon_armor(&mut kit, cfg, rng);
            }
            let ((px, pz), spots) = pick_player_and_mob_spots(&arena, 3, 5.0, 10.0, rng);
            for (x, z) in spots {
                mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Bat, x, z, true, false, rng));
            }
            (px, pz)
        }
        // 57: `frog_pack_3` (item steal + recovery; `SCEN-08` 25% train `bee_group`: `bee + 2x killerbee`!)
        57 => {
            let bee_group_variant = cfg.randomize && rng.chance(0.25);
            if stage23_early_trial {
                apply_early_trial_kit(&mut kit, &mut goal, rng, EarlyWeaponMode::AnyMelee, false, false, false);
            } else {
                kit.trailmix_cnt = 2;
                kit.spare_hats = 1;
                configure_random_weapon_armor(&mut kit, cfg, rng);
            }
            let ((px, pz), spots) = pick_player_and_mob_spots(&arena, 3, 5.0, 10.0, rng);
            if bee_group_variant {
                mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Bee, spots[0].0, spots[0].1, true, false, rng));
                mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Killerbee, spots[1].0, spots[1].1, true, false, rng));
                mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Killerbee, spots[2].0, spots[2].1, true, false, rng));
            } else {
                for (x, z) in spots {
                    mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Frog, x, z, true, false, rng));
                }
            }
            (px, pz)
        }
        // 58: `dark_lantern_fight` (pitch black cave -> drop lantern / toss torch / eat glowberry!)
        58 => {
            arena.needs_light = true;
            arena.extra_lights.clear();
            if stage23_early_trial {
                apply_early_trial_kit(&mut kit, &mut goal, rng, EarlyWeaponMode::AnyMelee, false, false, false);
                kit.initial_hands = WeaponKind::Lantern;
                kit.has_lantern_carried = true;
                kit.lantern_pct = rng.range_f32(0.40, 0.70);
                kit.torch_cnt = 2;
                kit.bulb_cnt = 5;
            } else {
                kit.initial_hands = WeaponKind::Lantern;
                kit.has_lantern_carried = true;
                kit.lantern_pct = 0.50;
                kit.has_hambat = true;
                kit.hambat_freshness = 0.80;
                kit.torch_cnt = 2;
                kit.glow_cnt = 1;
                kit.bulb_cnt = 5;
                kit.head_pct = 1.0;
                kit.body_pct = 1.0;
            }
            let ((px, pz), spots) = pick_player_and_mob_spots(&arena, 2, 6.0, 10.0, rng);
            mobs.push(Mob::spawn(alloc_mob(), SpeciesId::SpiderHider, spots[0].0, spots[0].1, true, false, rng));
            mobs.push(Mob::spawn(alloc_mob(), SpeciesId::SpiderSpitter, spots[1].0, spots[1].1, true, false, rng));
            (px, pz)
        }
        // 59: `evade_and_escape_ruins` (`SCEN-06`: surface daylight single-armor NO flute/heal on Val & 55% train; Caves dark ruins on 45% train!)
        59 => {
            if evade_ruins_cave_variant {
                if stage23_early_trial {
                    apply_early_trial_kit(&mut kit, &mut goal, rng, EarlyWeaponMode::AnyMelee, false, false, false);
                } else {
                    kit.head_pct = 1.0;
                    kit.body_pct = 1.0;
                    kit.panflute_uses = 2;
                    kit.trailmix_cnt = 2;
                    goal.heal_allowed = true;
                }
            } else {
                // Exact live `evade_ruins`: surface daylight, single armorwood, NO Pan Flute, NO heal!
                arena.needs_light = false;
                arena.nightmare_wild = false;
                kit.has_lantern_carried = false;
                kit.lantern_pct = 0.0;
                if stage23_early_trial {
                    apply_early_trial_kit(&mut kit, &mut goal, rng, EarlyWeaponMode::AnyMelee, false, false, false);
                } else if cfg.randomize {
                    kit.head_pct = 1.0;
                    kit.body_pct = 1.0;
                    kit.panflute_uses = 0;
                    kit.trailmix_cnt = 0;
                    goal.heal_allowed = false;
                } else {
                    kit.initial_hands = WeaponKind::Axe;
                    kit.axe_uses = AXE_USES;
                    kit.body_pct = 1.0;
                    kit.head_pct = 0.0;
                    kit.panflute_uses = 0;
                    kit.trailmix_cnt = 0;
                    goal.heal_allowed = false;
                }
            }
            goal.has_flee_bearing = true;
            goal.escape_target_dist = 16.0;
            goal.max_ticks = 45 * TICK_RATE_HZ;
            let ((px, pz), _) = pick_player_and_mob_spots(&arena, 1, 5.0, 10.0, rng);
            // `rev 7` (P0-E1): sample UNIFORMLY among all compass rays within `0.05` of `best_clr`
            // (fixes `+x`-only collapse on open fields where all 16 rays tie at `1.0`!).
            let rays = arena.compute_rays16(px, pz, 12.0, true, &[]);
            let mut best_clr = -1.0f32;
            for r in rays.iter() {
                if r[0] > best_clr {
                    best_clr = r[0];
                }
            }
            let mut cands = [0usize; 16];
            let mut cand_n = 0usize;
            for (i, r) in rays.iter().enumerate() {
                if r[0] >= best_clr - 0.05 {
                    cands[cand_n] = i;
                    cand_n += 1;
                }
            }
            let best_i = if cand_n > 0 { cands[rng.range_usize(cand_n)] } else { 0 };
            let (fdx, fdz) = crate::latency::COMPASS_16[best_i];
            goal.flee_dx = fdx;
            goal.flee_dz = fdz;
            goal.escape_target_dist = (rays[best_i][0] * RAY_MAX_DIST - 2.5).clamp(11.0, 17.0);
            // Pursuing pack behind/flanking Wilson (opposite flee bearing, `6.5..10u`):
            // Surface live variant matches `server-operations.mjs:46` (`bishop_nightmare + rook_nightmare + 2x monkey_nightmare`).
            let sp_slice: &[SpeciesId] = if evade_ruins_cave_variant {
                &[
                    SpeciesId::BishopNightmare,
                    SpeciesId::RookNightmare,
                    SpeciesId::MonkeyNightmare,
                    SpeciesId::MonkeyNightmare,
                    SpeciesId::RuinsNightmare,
                ]
            } else {
                &[
                    SpeciesId::BishopNightmare,
                    SpeciesId::RookNightmare,
                    SpeciesId::MonkeyNightmare,
                    SpeciesId::MonkeyNightmare,
                ]
            };
            let half = (sp_slice.len() as f32 - 1.0) * 0.5;
            for (k, &sp) in sp_slice.iter().enumerate() {
                let offset_ang = ((k as f32) - half) * 0.45;
                let base_ang = (-fdz).atan2(-fdx) + offset_ang;
                let r = rng.range_f32(6.5, 10.0);
                let (mx, mz) = arena.clamp_passable(px + base_ang.cos() * r, pz + base_ang.sin() * r);
                mobs.push(Mob::spawn(alloc_mob(), sp, mx, mz, true, false, rng));
            }
            (px, pz)
        }
        // --- Stage 3: Waves & Dense Ruins Clutter ---
        // 60: Hound wave (4 total: `rev 7` / `SCEN-05` live-exact `Axe + single armorwood` simultaneous
        //     `2x hound + fire + ice` on Val & ~70% train; staggered survival on ~30% train!)
        60 => {
            let simultaneous = !cfg.randomize || stage23_early_trial || rng.chance(0.25);
            if !cfg.randomize {
                // Exact live `hound_wave`: simultaneous `2x hound + firehound + icehound`, Axe + single armorwood, no heal!
                kit.initial_hands = WeaponKind::Axe;
                kit.axe_uses = AXE_USES;
                kit.spear_uses = 0.0;
                kit.body_pct = 1.0;
                kit.head_pct = 0.0;
                kit.trailmix_cnt = 0;
                goal.heal_allowed = false;
                goal.max_ticks = 200 * TICK_RATE_HZ;
            } else if simultaneous {
                apply_early_trial_kit(&mut kit, &mut goal, rng, EarlyWeaponMode::AxeBias, false, false, false);
                goal.max_ticks = 200 * TICK_RATE_HZ;
            } else {
                kit.head_pct = 1.0;
                kit.body_pct = 1.0;
                kit.initial_hands = WeaponKind::Spear;
                kit.spear_uses = SPEAR_USES;
                kit.trailmix_cnt = 2;
                goal.heal_allowed = true;
            }
            if simultaneous {
                let ((px, pz), spots) = pick_player_and_mob_spots(&arena, 4, 8.0, 14.0, rng);
                mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Hound, spots[0].0, spots[0].1, true, false, rng));
                mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Hound, spots[1].0, spots[1].1, true, false, rng));
                mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Firehound, spots[2].0, spots[2].1, true, false, rng));
                mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Icehound, spots[3].0, spots[3].1, true, false, rng));
                (px, pz)
            } else {
                let ((px, pz), spots) = pick_player_and_mob_spots(&arena, 2, 8.0, 14.0, rng);
                mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Hound, spots[0].0, spots[0].1, true, false, rng));
                mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Firehound, spots[1].0, spots[1].1, true, false, rng));
                pending_waves.push(WaveSpawn { trigger_tick: 6 * TICK_RATE_HZ as u64, species: SpeciesId::Hound, count: 1 });
                pending_waves.push(WaveSpawn { trigger_tick: 11 * TICK_RATE_HZ as u64, species: SpeciesId::Icehound, count: 1 });
                (px, pz)
            }
        }
        // 61: Heavy elemental hound wave (6 total; `SCEN-05`/`SCEN-07` mix early-game single-armor + survival)
        61 => {
            if stage23_early_trial {
                apply_early_trial_kit(&mut kit, &mut goal, rng, EarlyWeaponMode::AnyMelee, false, false, false);
            } else {
                kit.head_pct = 1.0;
                kit.body_pct = 1.0;
                kit.spare_hats = 1;
                kit.initial_hands = WeaponKind::Hambat;
                kit.has_hambat = true;
                kit.hambat_freshness = 0.85;
                kit.panflute_uses = 2;
                kit.trailmix_cnt = 2;
                kit.perogies_cnt = 1;
                goal.heal_allowed = true;
            }
            let ((px, pz), spots) = pick_player_and_mob_spots(&arena, 3, 8.0, 15.0, rng);
            mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Hound, spots[0].0, spots[0].1, true, false, rng));
            mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Firehound, spots[1].0, spots[1].1, true, false, rng));
            mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Icehound, spots[2].0, spots[2].1, true, false, rng));
            pending_waves.push(WaveSpawn { trigger_tick: 5 * TICK_RATE_HZ as u64, species: SpeciesId::Icehound, count: 1 });
            pending_waves.push(WaveSpawn { trigger_tick: 10 * TICK_RATE_HZ as u64, species: SpeciesId::Firehound, count: 1 });
            pending_waves.push(WaveSpawn { trigger_tick: 15 * TICK_RATE_HZ as u64, species: SpeciesId::Hound, count: 1 });
            goal.max_ticks = 180 * TICK_RATE_HZ;
            (px, pz)
        }
        // 62: Depthworm wave (`rev 7` / `SCEN-05`: live-exact `Axe + single armorwood` simultaneous `3x worm`
        //     on Val & ~70% train so GRU learns strict focus-fire; staggered `2x worm` survival on ~30% train!)
        62 => {
            let simultaneous_3 = !cfg.randomize || stage23_early_trial || rng.chance(0.25);
            if !cfg.randomize {
                // Exact live `worm_wave`: simultaneous `3x worm`, Axe (100 uses + spare if needed in train) + single armorwood, no heal!
                kit.initial_hands = WeaponKind::Axe;
                kit.axe_uses = AXE_USES;
                kit.has_hambat = false;
                kit.hambat_freshness = 0.0;
                kit.body_pct = 1.0;
                kit.head_pct = 0.0;
                kit.spare_hats = 0;
                kit.trailmix_cnt = 0;
                goal.heal_allowed = false;
            } else if simultaneous_3 {
                apply_early_trial_kit(&mut kit, &mut goal, rng, EarlyWeaponMode::AxeBias, false, false, false);
            } else {
                kit.head_pct = 1.0;
                kit.body_pct = 1.0;
                kit.spare_hats = 1;
                kit.initial_hands = WeaponKind::Hambat;
                kit.has_hambat = true;
                kit.hambat_freshness = 0.90;
                kit.trailmix_cnt = 2;
                goal.heal_allowed = true;
            }
            if simultaneous_3 {
                let ((px, pz), spots) = pick_player_and_mob_spots(&arena, 3, 8.0, 14.0, rng);
                for (x, z) in spots {
                    mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Worm, x, z, true, false, rng));
                }
                goal.max_ticks = 240 * TICK_RATE_HZ;
                (px, pz)
            } else {
                let ((px, pz), spots) = pick_player_and_mob_spots(&arena, 1, 8.0, 14.0, rng);
                mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Worm, spots[0].0, spots[0].1, true, false, rng));
                pending_waves.push(WaveSpawn { trigger_tick: 5 * TICK_RATE_HZ as u64, species: SpeciesId::Worm, count: 1 });
                goal.max_ticks = 200 * TICK_RATE_HZ;
                (px, pz)
            }
        }
        // 63: Heavy depthworm wave (4 total; `SCEN-05`/`SCEN-07` mix early-game single-armor + survival)
        63 => {
            if stage23_early_trial {
                apply_early_trial_kit(&mut kit, &mut goal, rng, EarlyWeaponMode::AnyMelee, false, false, false);
            } else {
                kit.head_pct = 1.0;
                kit.body_pct = 1.0;
                kit.spare_hats = 1;
                kit.spare_armorwood = 1;
                kit.initial_hands = WeaponKind::Hambat;
                kit.has_hambat = true;
                kit.hambat_freshness = 0.95;
                kit.trailmix_cnt = 3;
                kit.perogies_cnt = 2;
                goal.heal_allowed = true;
            }
            let ((px, pz), spots) = pick_player_and_mob_spots(&arena, 2, 8.0, 15.0, rng);
            mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Worm, spots[0].0, spots[0].1, true, false, rng));
            mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Worm, spots[1].0, spots[1].1, true, false, rng));
            pending_waves.push(WaveSpawn { trigger_tick: 6 * TICK_RATE_HZ as u64, species: SpeciesId::Worm, count: 1 });
            pending_waves.push(WaveSpawn { trigger_tick: 12 * TICK_RATE_HZ as u64, species: SpeciesId::Worm, count: 1 });
            goal.max_ticks = 260 * TICK_RATE_HZ;
            (px, pz)
        }
        // 64: Spider den wave (3 spiders + 2 warriors staggered)
        64 => {
            if stage23_early_trial {
                apply_early_trial_kit(&mut kit, &mut goal, rng, EarlyWeaponMode::AnyMelee, false, false, false);
            } else {
                kit.head_pct = 1.0;
                kit.body_pct = 1.0;
                kit.initial_hands = WeaponKind::Spear;
                kit.spear_uses = SPEAR_USES;
                kit.trailmix_cnt = 2;
                goal.heal_allowed = true;
            }
            let ((px, pz), spots) = pick_player_and_mob_spots(&arena, 3, 6.0, 12.0, rng);
            for (x, z) in spots {
                mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Spider, x, z, true, false, rng));
            }
            pending_waves.push(WaveSpawn { trigger_tick: 4 * TICK_RATE_HZ as u64, species: SpeciesId::SpiderWarrior, count: 2 });
            (px, pz)
        }
        // 65: Ruins corridor chaos (clockworks + monkeys + webs + darkness)
        65 => {
            arena.needs_light = true;
            arena.nightmare_wild = true;
            if stage23_early_trial {
                apply_early_trial_kit(&mut kit, &mut goal, rng, EarlyWeaponMode::AnyMelee, false, false, false);
                kit.glow_cnt = 1;
                kit.bulb_cnt = 6;
            } else {
                kit.head_pct = 1.0;
                kit.body_pct = 1.0;
                kit.spare_hats = 1;
                kit.initial_hands = WeaponKind::Hambat;
                kit.has_hambat = true;
                kit.hambat_freshness = 0.90;
                kit.panflute_uses = 3;
                kit.trailmix_cnt = 3;
                kit.glow_cnt = 2;
                kit.bulb_cnt = 8;
                goal.heal_allowed = true;
            }
            let ((px, pz), spots) = pick_player_and_mob_spots(&arena, 4, 6.5, 13.0, rng);
            mobs.push(Mob::spawn(alloc_mob(), SpeciesId::KnightNightmare, spots[0].0, spots[0].1, true, false, rng));
            mobs.push(Mob::spawn(alloc_mob(), SpeciesId::BishopNightmare, spots[1].0, spots[1].1, true, false, rng));
            mobs.push(Mob::spawn(alloc_mob(), SpeciesId::MonkeyNightmare, spots[2].0, spots[2].1, true, false, rng));
            mobs.push(Mob::spawn(alloc_mob(), SpeciesId::SpiderDropper, spots[3].0, spots[3].1, true, false, rng));
            goal.max_ticks = 240 * TICK_RATE_HZ;
            (px, pz)
        }
        // 66: Ruins room clockworks + monkeys + ruinsnightmare + slurper
        66 => {
            arena.needs_light = true;
            arena.nightmare_wild = true;
            if stage23_early_trial {
                apply_early_trial_kit(&mut kit, &mut goal, rng, EarlyWeaponMode::AnyMelee, false, false, false);
                kit.glow_cnt = 1;
                kit.bulb_cnt = 6;
            } else {
                kit.head_pct = 1.0;
                kit.body_pct = 1.0;
                kit.spare_hats = 1;
                kit.spare_armorwood = 1;
                kit.initial_hands = WeaponKind::Hambat;
                kit.has_hambat = true;
                kit.hambat_freshness = 0.95;
                kit.panflute_uses = 4;
                kit.trailmix_cnt = 3;
                kit.perogies_cnt = 2;
                kit.glow_cnt = 2;
                kit.pigskin_cnt = 2;
                kit.grass_cnt = 8;
                kit.twigs_cnt = 6;
                goal.heal_allowed = true;
            }
            let ((px, pz), spots) = pick_player_and_mob_spots(&arena, 5, 7.0, 14.0, rng);
            mobs.push(Mob::spawn(alloc_mob(), SpeciesId::BishopNightmare, spots[0].0, spots[0].1, true, false, rng));
            mobs.push(Mob::spawn(alloc_mob(), SpeciesId::RookNightmare, spots[1].0, spots[1].1, true, false, rng));
            mobs.push(Mob::spawn(alloc_mob(), SpeciesId::MonkeyNightmare, spots[2].0, spots[2].1, true, false, rng));
            mobs.push(Mob::spawn(alloc_mob(), SpeciesId::RuinsNightmare, spots[3].0, spots[3].1, true, false, rng));
            mobs.push(Mob::spawn(alloc_mob(), SpeciesId::Slurper, spots[4].0, spots[4].1, true, false, rng));
            goal.max_ticks = 260 * TICK_RATE_HZ;
            (px, pz)
        }
        // 67: Ruins escape dark chaos (`EVADE_AND_ESCAPE` in pitch darkness with overwhelming mobs!)
        _ => {
            arena.needs_light = true;
            arena.nightmare_wild = true;
            if stage23_early_trial {
                apply_early_trial_kit(&mut kit, &mut goal, rng, EarlyWeaponMode::AnyMelee, false, false, false);
                kit.initial_hands = WeaponKind::Lantern;
                kit.has_lantern_carried = true;
                kit.lantern_pct = rng.range_f32(0.45, 0.75);
            } else {
                kit.head_pct = 1.0;
                kit.body_pct = 1.0;
                kit.initial_hands = WeaponKind::Lantern;
                kit.has_lantern_carried = true;
                kit.lantern_pct = 0.60;
                kit.panflute_uses = 2;
                kit.trailmix_cnt = 2;
                goal.heal_allowed = true;
            }
            goal.has_flee_bearing = true;
            goal.max_ticks = 45 * TICK_RATE_HZ;
            let ((px, pz), _) = pick_player_and_mob_spots(&arena, 1, 5.0, 10.0, rng);
            let rays = arena.compute_rays16(px, pz, 12.0, true, &[]);
            let mut best_clr = -1.0f32;
            for r in rays.iter() {
                if r[0] > best_clr {
                    best_clr = r[0];
                }
            }
            let mut cands = [0usize; 16];
            let mut cand_n = 0usize;
            for (i, r) in rays.iter().enumerate() {
                if r[0] >= best_clr - 0.05 {
                    cands[cand_n] = i;
                    cand_n += 1;
                }
            }
            let best_i = if cand_n > 0 { cands[rng.range_usize(cand_n)] } else { 0 };
            let (fdx, fdz) = crate::latency::COMPASS_16[best_i];
            goal.flee_dx = fdx;
            goal.flee_dz = fdz;
            goal.escape_target_dist = (rays[best_i][0] * RAY_MAX_DIST - 2.5).clamp(11.0, 17.0);
            let sp_list = [
                SpeciesId::BishopNightmare,
                SpeciesId::RookNightmare,
                SpeciesId::MonkeyNightmare,
                SpeciesId::MonkeyNightmare,
                SpeciesId::CrawlingNightmare,
                SpeciesId::Slurper,
            ];
            for (k, &sp) in sp_list.iter().enumerate() {
                let offset_ang = ((k as f32) - 2.5) * 0.40;
                let base_ang = (-fdz).atan2(-fdx) + offset_ang;
                let r = rng.range_f32(6.5, 10.5);
                let (mx, mz) = arena.clamp_passable(px + base_ang.cos() * r, pz + base_ang.sin() * r);
                mobs.push(Mob::spawn(alloc_mob(), sp, mx, mz, true, false, rng));
            }
            (px, pz)
        }
    };

    // `rev 6`: Realistic verb-exercising early-game kit randomization (`cfg.randomize == true` ONLY,
    // leaving Val `randomize == false` 100% pure live-trial aligned!).
    if cfg.randomize && def.goal_mode != GoalMode::EvadeAndEscape {
        // (1) `EQUIP_AXE`: 20% low-durability starter weapon + backup Axe (never break Mole hammer!)
        if def.id != SpeciesId::Mole as u32 && kit.spare_axes == 0 && rng.chance(0.20) {
            match kit.initial_hands {
                WeaponKind::Axe => {
                    kit.axe_uses = rng.range_f32(5.0, 12.0);
                    kit.spare_axes = 1;
                }
                WeaponKind::Spear => {
                    kit.spear_uses = rng.range_f32(5.0, 12.0);
                    if kit.axe_uses <= 0.0 {
                        kit.axe_uses = AXE_USES;
                    }
                }
                WeaponKind::Hambat if def.stage <= 2 => {
                    kit.initial_hands = WeaponKind::Axe;
                    kit.axe_uses = rng.range_f32(5.0, 12.0);
                    kit.spare_axes = 1;
                }
                _ => {}
            }
        }
        // (2) `EQUIP_FOOTBALLHAT` / `EQUIP_ARMORWOOD`: 25% damaged worn armor + spare replacement
        if rng.chance(0.25) {
            if kit.head_pct > 0.25 && kit.spare_hats == 0 {
                kit.head_pct = rng.range_f32(0.08, 0.22);
                kit.spare_hats = 1;
            } else if kit.body_pct > 0.25 && kit.spare_armorwood == 0 && !kit.wearing_backpack {
                kit.body_pct = rng.range_f32(0.08, 0.22);
                kit.spare_armorwood = 1;
            }
        }
        // (3) `CRAFT_FOOTBALLHAT`: 20% survival materials when Wilson has no helmet & no spare hat
        if kit.head_pct <= 0.0 && kit.spare_hats == 0 && rng.chance(0.20) {
            kit.pigskin_cnt = kit.pigskin_cnt.max(1);
            kit.rope_cnt = kit.rope_cnt.max(1);
            kit.knows_footballhat = true;
        }
        // (4) `EQUIP_TORCH` / `CRAFT_TORCH` on dark Stage 2/3 fights (18% swap lantern -> torch/craft materials)
        if arena.needs_light && def.stage >= 2 && !matches!(def.id, 44 | 58 | 67) && rng.chance(0.18) {
            kit.has_lantern_carried = false;
            kit.lantern_pct = 0.0;
            if kit.initial_hands == WeaponKind::Lantern {
                kit.initial_hands = if kit.has_hambat {
                    WeaponKind::Hambat
                } else if kit.spear_uses > 0.0 {
                    WeaponKind::Spear
                } else {
                    if kit.axe_uses <= 0.0 {
                        kit.axe_uses = AXE_USES;
                    }
                    WeaponKind::Axe
                };
            }
            kit.torch_cnt = if rng.chance(0.55) { 1 } else { 0 };
            kit.torch_pct = rng.range_f32(0.20, 0.45);
            kit.twigs_cnt = kit.twigs_cnt.max(4);
            kit.grass_cnt = kit.grass_cnt.max(4);
        }
        // (5) `EQUIP_LANTERN` / `PICKUP_LANTERN`: 20% of dark cave fights start with carried lantern equipped
        if arena.needs_light
            && kit.has_lantern_carried
            && kit.initial_hands != WeaponKind::Lantern
            && def.id != SpeciesId::Mole as u32
            && rng.chance(0.20)
        {
            kit.initial_hands = WeaponKind::Lantern;
        }
        // (6) `EAT_HEAL_MEAT`: 50% of heal-allowed survival rollouts (non-bunnyman!) include pierogi/jerky
        let is_bunnyman_scen = matches!(
            def.id,
            x if x == SpeciesId::Bunnyman as u32
                || x == SpeciesId::BunnymanBeardlord as u32
                || x == 52
        );
        if goal.heal_allowed && !is_bunnyman_scen && rng.chance(0.50) {
            kit.perogies_cnt = kit.perogies_cnt.max(1 + rng.range_u32(2));
            if rng.chance(0.45) {
                kit.trailmix_cnt = 0;
            }
        }
    }

    // Apply explicit config overrides (`SimConfig` from `CombatSimConfig` JSON)
    if let Some(h) = cfg.heal_allowed_override {
        goal.heal_allowed = h;
    }
    if let Some(p) = cfg.allow_panflute_override {
        goal.allow_panflute = p;
    }
    if let Some(c) = cfg.allow_incombat_craft_override {
        goal.allow_incombat_craft = c;
    }
    if let Some(gm) = cfg.goal_mode_override {
        goal.mode = GoalMode::from_u8(gm);
    }
    if cfg.max_ticks > 0 {
        goal.max_ticks = cfg.max_ticks;
    }

    BuiltScenario {
        scenario_id,
        arena,
        kit,
        player_x,
        player_z,
        mobs,
        goal,
        pending_waves,
    }
}
