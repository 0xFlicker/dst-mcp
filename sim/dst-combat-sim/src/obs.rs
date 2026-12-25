//! Exact 840-float `combat_v1` client-visible observation builder & 17-move / 40-verb legal mask.
//!
//! **ZERO HIDDEN STATE INVARIANT (Truth Gate #4):**
//! NEVER reads hidden mob HP, max HP, attack cooldowns, hit-recovery counters, shell damage
//! accumulators, rook `runcancels`, chase timers, or PRNG state!
//!
//! **ZERO HEAP ALLOCATION HOT PATH:**
//! All sorting & light collection uses fixed-size stack arrays.

use crate::arena::{dist, ArenaState, LIGHT_FLAG_NIGHTMARE_CYCLE, OBS_FLAG_DESTRUCTIBLE, OBS_FLAG_NON_SOLID, OBS_FLAG_WATER_HAZARD};
use crate::config::*;
use crate::hazards::{HazardWorld, ProjectileKind};
use crate::mobs::{Mob, MobState};
use crate::player::{Player, WeaponKind};
use crate::scenarios::GoalDirective;

#[derive(Clone, Debug)]
pub struct ActionMask {
    pub alive: bool,
    pub move_ok: [bool; MOVE_ACTIONS],
    pub verb_ok: [bool; VERB_ACTIONS],
}

impl ActionMask {
    pub fn dead() -> Self {
        Self {
            alive: false,
            move_ok: [false; MOVE_ACTIONS],
            verb_ok: [false; VERB_ACTIONS],
        }
    }
}

/// Output of observation construction: sorted `slot_guids[16]` aligns 1:1 with `mob_tokens[0..16]`
/// and pointer `ATTACK(slot_k)` (`verb = 24 + k`).
#[derive(Clone, Copy, Debug)]
pub struct ObsBuildMeta {
    pub slot_guids: [u32; MAX_MOBS],
    pub slot_mob_idx: [u16; MAX_MOBS],
    pub slot_count: usize,
    pub rays16: [[f32; RAY_FEAT_DIM]; NUM_RAYS],
}

impl Default for ObsBuildMeta {
    fn default() -> Self {
        Self {
            slot_guids: [0; MAX_MOBS],
            slot_mob_idx: [u16::MAX; MAX_MOBS],
            slot_count: 0,
            rays16: [[0.0; RAY_FEAT_DIM]; NUM_RAYS],
        }
    }
}

#[derive(Clone, Copy)]
struct MobSortEntry {
    goal_prio: u8,
    threat_prio: u8,
    hostile_prio: u8,
    dist: f32,
    guid: u32,
    idx: u16,
}

#[derive(Clone, Copy)]
struct HazardCandidate {
    tier: u8,
    dist: f32,
    guid: u32,
    kind: HazardKind,
    x: f32,
    z: f32,
    vx: f32,
    vz: f32,
    radius: f32,
    is_damaging: bool,
    is_light_source: bool,
    is_interactable: bool,
    is_active_or_landed: bool,
    age_secs: f32,
    can_see: bool,
    is_destructible: bool,
}

/// Collect stack-allocated dynamic light sources for `can_see_point` and `rays_16`.
pub fn collect_burning_mob_lights(mobs: &[Mob], out: &mut [(f32, f32, f32); 16]) -> usize {
    let mut n = 0usize;
    for m in mobs {
        if m.alive() && m.is_burning_tag && n < out.len() {
            out[n] = (m.x, m.z, 4.0);
            n += 1;
        }
    }
    n
}

fn collect_dynamic_lights(
    player: &Player,
    hazards: &HazardWorld,
    burning_mob_lights: &[(f32, f32, f32)],
    out: &mut [(f32, f32, f32); 32],
) -> usize {
    let mut n = 0usize;
    let pr = player.personal_light_radius();
    if pr > 0.05 && n < out.len() {
        out[n] = (player.x, player.z, pr);
        n += 1;
    }
    if let Some(gl) = &player.ground_lantern {
        if gl.lit && player.lantern_fuel > 0.0 && n < out.len() {
            out[n] = (gl.x, gl.z, player.lantern_radius());
            n += 1;
        }
    }
    for gt in &hazards.ground_torches {
        if gt.fuel > 0.0 && n < out.len() {
            out[n] = (gt.x, gt.z, gt.radius);
            n += 1;
        }
    }
    for f in &hazards.fires {
        if f.alive && n < out.len() {
            out[n] = (f.x, f.z, 4.0);
            n += 1;
        }
    }
    for &bl in burning_mob_lights {
        if n < out.len() {
            out[n] = bl;
            n += 1;
        }
    }
    n
}

/// Build the exact 840-float `combat_v1` flat observation tensor (zero heap allocations!).
#[allow(clippy::too_many_arguments)]
pub fn build_obs(
    player: &Player,
    goal: &GoalDirective,
    arena: &ArenaState,
    mobs: &[Mob],
    hazards: &HazardWorld,
    sim_tick: u64,
    out: &mut [f32; OBS_DIM],
) -> ObsBuildMeta {
    out.fill(0.0);
    let px = player.x;
    let pz = player.z;

    let mut burn_buf = [(0.0f32, 0.0f32, 0.0f32); 16];
    let burn_n = collect_burning_mob_lights(mobs, &mut burn_buf);
    let burning_lights = &burn_buf[..burn_n];

    let mut dyn_buf = [(0.0f32, 0.0f32, 0.0f32); 32];
    let dyn_n = collect_dynamic_lights(player, hazards, burning_lights, &mut dyn_buf);
    let dyn_lights = &dyn_buf[..dyn_n];

    // =========================================================================
    // Block 1: `self_state[60]` (Offsets `0..60`)
    // =========================================================================
    out[0] = (player.hp / WILSON_MAX_HP).clamp(0.0, 1.0);
    out[1] = (player.hunger / WILSON_MAX_HUNGER).clamp(0.0, 1.0);
    out[2] = (player.sanity / WILSON_MAX_SANITY).clamp(0.0, 1.0);
    out[3] = (player.vx / 8.0).clamp(-1.0, 1.0);
    out[4] = (player.vz / 8.0).clamp(-1.0, 1.0);
    out[5] = player.rot_rad.cos();
    out[6] = player.rot_rad.sin();
    out[7] = if player.moving { 1.0 } else { 0.0 };
    out[8] = if player.is_busy() { 1.0 } else { 0.0 };
    out[9] = if player.swing_active { 1.0 } else { 0.0 };
    out[10] = if player.is_flinching() { 1.0 } else { 0.0 };
    out[11] = if player.craft_kind.is_some() { 1.0 } else { 0.0 };
    out[12] = if player.on_road { 1.0 } else { 0.0 };
    out[13] = if player.on_web { 1.0 } else { 0.0 };
    out[14] = if player.in_light { 1.0 } else { 0.0 };
    out[15] = player.light_val.clamp(0.0, 1.0);
    out[16] = (player.glow_rem / 60.0).clamp(0.0, 4.0);
    out[17] = if arena.needs_light { 1.0 } else { 0.0 };
    out[18] = (player.dark_timer / 10.0).clamp(0.0, 1.0);
    out[19] = if player.taking_fire_dmg { 1.0 } else { 0.0 };
    out[20 + player.hands.hands_onehot_idx()] = 1.0;
    out[28] = (player.eq_weapon_damage() / 60.0).clamp(0.0, 2.0);
    out[29] = player.eq_weapon_pct().clamp(0.0, 1.0);
    out[30] = player.head_pct();
    out[31] = player.body_pct();
    out[32] = if player.slurper_on_head { 1.0 } else { 0.0 };
    out[33] = if player.wearing_backpack { 1.0 } else { 0.0 };
    out[34] = (player.best_melee_damage() / 60.0).clamp(0.0, 2.0);
    out[35] = if player.has_hambat { player.hambat_freshness.clamp(0.0, 1.0) } else { 0.0 };
    out[36] = if player.has_spear() { 1.0 } else { 0.0 };
    out[37] = if player.has_axe_any() { 1.0 } else { 0.0 };
    out[38] = if player.has_pickaxe_any() { 1.0 } else { 0.0 };
    out[39] = if player.has_lantern_carried { 1.0 } else { 0.0 };
    out[40] = player.lantern_pct();
    out[41] = (player.torch_cnt() as f32 / 4.0).clamp(0.0, 2.0);
    out[42] = (player.spare_hats as f32 / 4.0).clamp(0.0, 2.0);
    out[43] = (player.spare_armorwood as f32 / 4.0).clamp(0.0, 2.0);
    out[44] = (player.panflute_uses as f32 / 10.0).clamp(0.0, 1.0);
    out[45] = (player.quick_heal_cnt() as f32 / 10.0).clamp(0.0, 2.0);
    out[46] = (player.slow_heal_cnt() as f32 / 10.0).clamp(0.0, 2.0);
    out[47] = (player.glow_cnt as f32 / 4.0).clamp(0.0, 2.0);
    out[48] = (player.bulb_cnt as f32 / 20.0).clamp(0.0, 2.0);
    out[49] = if player.can_craft_torch() { 1.0 } else { 0.0 };
    out[50] = if player.can_craft_hat() { 1.0 } else { 0.0 };
    out[51] = if player.can_craft_armorwood() { 1.0 } else { 0.0 };
    out[52] = if player.torch_skill { 1.0 } else { 0.0 };
    out[53] = (player.inv_free_slots as f32 / 15.0).clamp(0.0, 1.0);
    let swing_el = if player.swing_active {
        (player.swing_ticks as f32) * DT
    } else {
        0.0
    };
    out[54] = (swing_el / 0.5).clamp(0.0, 1.0);
    out[55] = if goal.heal_allowed { 1.0 } else { 0.0 };
    out[56] = player.wetness.clamp(0.0, 1.0);
    out[57] = if player.is_electrocuted_or_frozen() { 1.0 } else { 0.0 };
    out[58] = if player.carrying_meat() { 1.0 } else { 0.0 };
    out[59] = if player.chill_rem > 0.0 || player.frozen_ticks > 0 { 1.0 } else { 0.0 };

    // =========================================================================
    // Block 2: `goal_cond[12]` (Offsets `60..72`)
    // =========================================================================
    out[OFF_GOAL + (goal.mode as usize)] = 1.0;
    out[OFF_GOAL + 4] = goal.flee_dx;
    out[OFF_GOAL + 5] = goal.flee_dz;
    out[OFF_GOAL + 6] = if goal.has_flee_bearing { 1.0 } else { 0.0 };
    out[OFF_GOAL + 7] = if goal.has_explicit_targets { 1.0 } else { 0.0 };
    out[OFF_GOAL + 8] = if goal.allow_panflute { 1.0 } else { 0.0 };
    out[OFF_GOAL + 9] = if goal.allow_incombat_craft { 1.0 } else { 0.0 };
    out[OFF_GOAL + 10] = if goal.preserve_backpack { 1.0 } else { 0.0 };
    let rem_s = if goal.max_ticks > 0 {
        (goal.max_ticks.saturating_sub(sim_tick as u32) as f32) * DT
    } else {
        60.0
    };
    out[OFF_GOAL + 11] = (rem_s / 60.0).clamp(0.0, 1.0);

    // =========================================================================
    // Block 3: `mob_tokens[16][32]` (Offsets `72..584`, range <= `32.0 u`)
    // Deterministic Sort Key: `(goal_target, targeting||attack_tag, hostile, dist, guid)`
    // =========================================================================
    let mut mob_entries = [MobSortEntry {
        goal_prio: 1,
        threat_prio: 1,
        hostile_prio: 1,
        dist: f32::MAX,
        guid: u32::MAX,
        idx: u16::MAX,
    }; 64];
    let mut mob_n = 0usize;
    for (idx, m) in mobs.iter().enumerate() {
        if !m.alive() || mob_n >= mob_entries.len() {
            continue;
        }
        let d = dist(px, pz, m.x, m.z);
        if d > ENTITY_OBS_RANGE {
            continue;
        }
        let hostile = m.is_hostile_to_player(player);
        mob_entries[mob_n] = MobSortEntry {
            goal_prio: if m.is_goal_target { 0 } else { 1 },
            threat_prio: if m.targeting_player() || m.is_attack_tag { 0 } else { 1 },
            hostile_prio: if hostile { 0 } else { 1 },
            dist: d,
            guid: m.id,
            idx: idx as u16,
        };
        mob_n += 1;
    }
    mob_entries[..mob_n].sort_unstable_by(|a, b| {
        a.goal_prio
            .cmp(&b.goal_prio)
            .then_with(|| a.threat_prio.cmp(&b.threat_prio))
            .then_with(|| a.hostile_prio.cmp(&b.hostile_prio))
            .then_with(|| a.dist.total_cmp(&b.dist))
            .then_with(|| a.guid.cmp(&b.guid))
    });

    let mut meta = ObsBuildMeta::default();
    let keep_mobs = mob_n.min(MAX_MOBS);
    meta.slot_count = keep_mobs;
    for slot in 0..keep_mobs {
        let e = mob_entries[slot];
        let m = &mobs[e.idx as usize];
        meta.slot_guids[slot] = m.id;
        meta.slot_mob_idx[slot] = e.idx;

        let base = OFF_MOBS + slot * MOB_FEAT_DIM;
        let dx = m.x - px;
        let dz = m.z - pz;
        let fcos = m.rot_rad.cos();
        let fsin = m.rot_rad.sin();
        let fdot = if e.dist > 1e-4 {
            (((-dx) * fcos + (-dz) * fsin) / e.dist).clamp(-1.0, 1.0)
        } else {
            1.0
        };
        let can_see = player.can_see_point(arena, hazards, burning_lights, m.x, m.z);
        let can_attack = can_see && m.can_be_targeted(player);
        let hostile = m.is_hostile_to_player(player);
        let phys_r = m.phys_radius();

        out[base] = 1.0; // valid
        out[base + 1] = (m.species as u8) as f32;
        out[base + 2] = dx / 25.0;
        out[base + 3] = dz / 25.0;
        out[base + 4] = e.dist / 25.0;
        out[base + 5] = (m.vx / 18.0).clamp(-1.0, 1.0);
        out[base + 6] = (m.vz / 18.0).clamp(-1.0, 1.0);
        out[base + 7] = fcos;
        out[base + 8] = fsin;
        out[base + 9] = fdot;
        out[base + 10] = phys_r / 2.5;
        out[base + 11] = if m.is_goal_target { 1.0 } else { 0.0 };
        out[base + 12] = if m.targeting_player() { 1.0 } else { 0.0 };
        out[base + 13] = if hostile { 1.0 } else { 0.0 };
        out[base + 14] = if can_attack { 1.0 } else { 0.0 };
        out[base + 15] = if can_see { 1.0 } else { 0.0 };
        out[base + 16 + (m.unified_anim as usize)] = 1.0;
        out[base + 26] = (m.state_elapsed / 4.0).clamp(0.0, 2.0);
        out[base + 27] = if m.is_attack_tag { 1.0 } else { 0.0 };
        out[base + 28] = if m.is_burning_tag { 1.0 } else { 0.0 };
        out[base + 29] = if m.is_sleeping_tag { 1.0 } else { 0.0 };
        out[base + 30] = if m.is_variant_special { 1.0 } else { 0.0 };
        out[base + 31] = if e.dist <= WILSON_BASE_ATTACK_RANGE + phys_r + 0.1 { 1.0 } else { 0.0 };
    }

    // =========================================================================
    // Block 4: `hazard_tokens[12][16]` (Offsets `584..776`)
    // Deterministic Sort Key: `(priority_tier [0..4], dist, entity_guid)`
    // =========================================================================
    let mut haz_buf = [HazardCandidate {
        tier: 4,
        dist: f32::MAX,
        guid: u32::MAX,
        kind: HazardKind::OtherHazard,
        x: 0.0,
        z: 0.0,
        vx: 0.0,
        vz: 0.0,
        radius: 0.0,
        is_damaging: false,
        is_light_source: false,
        is_interactable: false,
        is_active_or_landed: false,
        age_secs: 0.0,
        can_see: false,
        is_destructible: false,
    }; 96];
    let mut haz_n = 0usize;
    let mut push_haz = |c: HazardCandidate| {
        if haz_n < haz_buf.len() {
            haz_buf[haz_n] = c;
            haz_n += 1;
        }
    };

    // Tier 0: Projectiles (visible only after `hidden_rem <= 0.0`)
    for pr in &hazards.projectiles {
        if !pr.alive || pr.hidden_rem > 0.0 {
            continue;
        }
        let d = dist(px, pz, pr.x, pr.z);
        if d > ENTITY_OBS_RANGE {
            continue;
        }
        let kind = match pr.kind {
            ProjectileKind::SpitterSpit => HazardKind::SpitterSpit,
            ProjectileKind::MonkeyPoop => HazardKind::MonkeyPoop,
        };
        // CX-26: spitter spit visible age starts at 0.0 on reveal (never leaks 2.5f hidden flight!)
        let vis_age = match pr.kind {
            ProjectileKind::SpitterSpit => (pr.age_secs - 2.5 * DT).max(0.0),
            ProjectileKind::MonkeyPoop => pr.age_secs,
        };
        push_haz(HazardCandidate {
            tier: kind.priority_tier(),
            dist: d,
            guid: pr.id,
            kind,
            x: pr.x,
            z: pr.z,
            vx: pr.vx,
            vz: pr.vz,
            radius: pr.hitdist + WILSON_PHYSICS_RADIUS,
            is_damaging: true,
            is_light_source: false,
            is_interactable: false,
            is_active_or_landed: true,
            age_secs: vis_age,
            can_see: true,
            is_destructible: false,
        });
    }
    // Tier 0: Ruinsnightmare Horn Pincers
    for hp in &hazards.horn_pincers {
        if !hp.alive || hp.clashing {
            continue;
        }
        let d = dist(px, pz, hp.x, hp.z);
        if d > ENTITY_OBS_RANGE {
            continue;
        }
        push_haz(HazardCandidate {
            tier: 0,
            dist: d,
            guid: hp.id,
            kind: HazardKind::RuinsNightmareHorn,
            x: hp.x,
            z: hp.z,
            vx: hp.dir_x * hp.speed,
            vz: hp.dir_z * hp.speed,
            radius: HORN_PINCER_HITDIST + WILSON_PHYSICS_RADIUS,
            is_damaging: true,
            is_light_source: false,
            is_interactable: false,
            is_active_or_landed: true,
            age_secs: hp.age_secs,
            can_see: true,
            is_destructible: false,
        });
    }
    // Tier 0: Bishop Target Reticles & Lingering Blasts
    for br in &hazards.bishop_reticles {
        if !br.alive {
            continue;
        }
        let d = dist(px, pz, br.x, br.z);
        if d > ENTITY_OBS_RANGE {
            continue;
        }
        push_haz(HazardCandidate {
            tier: 0,
            dist: d,
            guid: br.id,
            kind: HazardKind::BishopTargetFx,
            x: br.x,
            z: br.z,
            vx: 0.0,
            vz: 0.0,
            radius: BISHOP_BLAST_BASE_RADIUS + WILSON_PHYSICS_RADIUS,
            is_damaging: true,
            is_light_source: false,
            is_interactable: false,
            is_active_or_landed: false, // P0-3: telegraph (`0.0`), matching `modmain.lua:5792` & `dataset.py:1393`!
            age_secs: br.age_secs,
            can_see: true,
            is_destructible: false,
        });
    }
    for bb in &hazards.bishop_blasts {
        if !bb.alive {
            continue;
        }
        let d = dist(px, pz, bb.x, bb.z);
        if d > ENTITY_OBS_RANGE {
            continue;
        }
        push_haz(HazardCandidate {
            tier: 0,
            dist: d,
            guid: bb.id,
            kind: HazardKind::BishopBlastFx,
            x: bb.x,
            z: bb.z,
            vx: 0.0,
            vz: 0.0,
            radius: BISHOP_BLAST_BASE_RADIUS + WILSON_PHYSICS_RADIUS,
            is_damaging: bb.active_ticks > 0,
            is_light_source: true,
            is_interactable: false,
            is_active_or_landed: bb.active_ticks > 0,
            age_secs: bb.age_secs,
            can_see: true,
            is_destructible: false,
        });
    }
    // Tier 0: Client-derived `ROOK_CHARGE_LANE` strictly from ADMITTED visible rooks (`CX-26`!)
    for slot in 0..meta.slot_count {
        let m = &mobs[meta.slot_mob_idx[slot] as usize];
        if !m.alive() || !matches!(m.species, SpeciesId::Rook | SpeciesId::RookNightmare) {
            continue;
        }
        if matches!(m.state, MobState::RookPawLoop | MobState::RookCharge) {
            let fcos = m.rot_rad.cos();
            let fsin = m.rot_rad.sin();
            let lx = m.x + 6.0 * fcos;
            let lz = m.z + 6.0 * fsin;
            let d = dist(px, pz, lx, lz);
            if d <= ENTITY_OBS_RANGE {
                push_haz(HazardCandidate {
                    tier: 0,
                    dist: d,
                    guid: m.id.wrapping_add(1_000_000),
                    kind: HazardKind::RookChargeLane,
                    x: lx,
                    z: lz,
                    vx: ROOK_RAM_SPEED * fcos,
                    vz: ROOK_RAM_SPEED * fsin,
                    radius: 2.5,
                    is_damaging: true,
                    is_light_source: false,
                    is_interactable: false,
                    is_active_or_landed: m.state == MobState::RookCharge,
                    age_secs: m.state_elapsed,
                    can_see: true,
                    is_destructible: false,
                });
            }
        }
    }
    // Tier 0: Falling debris
    for fd in &hazards.debris {
        if !fd.alive {
            continue;
        }
        let d = dist(px, pz, fd.x, fd.z);
        if d <= ENTITY_OBS_RANGE {
            push_haz(HazardCandidate {
                tier: 0,
                dist: d,
                guid: fd.id,
                kind: HazardKind::FallingDebris,
                x: fd.x,
                z: fd.z,
                vx: 0.0,
                vz: 0.0,
                radius: fd.radius,
                is_damaging: true,
                is_light_source: false,
                is_interactable: false,
                is_active_or_landed: false, // P0-3: unlanded warning shadow (`0.0`), matching `modmain.lua:5800`!
                age_secs: fd.age_secs,
                can_see: true,
                is_destructible: false,
            });
        }
    }
    // Tier 1: Houndfire & burning slurtles/snurtles (8s fuse warning!)
    for f in &hazards.fires {
        if !f.alive {
            continue;
        }
        let d = dist(px, pz, f.x, f.z);
        if d <= ENTITY_OBS_RANGE {
            push_haz(HazardCandidate {
                tier: 1,
                dist: d,
                guid: f.id,
                kind: HazardKind::HoundfireOrFire,
                x: f.x,
                z: f.z,
                vx: 0.0,
                vz: 0.0,
                radius: FIREHOUND_FIRE_RADIUS,
                is_damaging: true,
                is_light_source: true,
                is_interactable: false,
                is_active_or_landed: true,
                age_secs: f.age_secs,
                can_see: true,
                is_destructible: false,
            });
        }
    }
    for m in mobs {
        if m.alive() && m.is_burning_tag && matches!(m.species, SpeciesId::Slurtle | SpeciesId::Snurtle) {
            let d = dist(px, pz, m.x, m.z);
            if d <= ENTITY_OBS_RANGE {
                push_haz(HazardCandidate {
                    tier: 1,
                    dist: d,
                    guid: m.id.wrapping_add(2_000_000),
                    kind: HazardKind::HoundfireOrFire,
                    x: m.x,
                    z: m.z,
                    vx: 0.0,
                    vz: 0.0,
                    radius: SLURTLE_EXPLODE_RADIUS,
                    is_damaging: true,
                    is_light_source: true,
                    is_interactable: false,
                    is_active_or_landed: true,
                    age_secs: 0.0,
                    can_see: true,
                    is_destructible: false,
                });
            }
        }
    }
    // Tier 2: Dropped lantern, ground torches, dropped gear
    if let Some(gl) = &player.ground_lantern {
        let d = dist(px, pz, gl.x, gl.z);
        if d <= ENTITY_OBS_RANGE {
            let see = player.can_see_point(arena, hazards, burning_lights, gl.x, gl.z);
            let lit = gl.lit && player.lantern_fuel > 0.0;
            push_haz(HazardCandidate {
                tier: 2,
                dist: d,
                guid: gl.id,
                kind: HazardKind::DroppedLantern,
                x: gl.x,
                z: gl.z,
                vx: 0.0,
                vz: 0.0,
                radius: if lit { player.lantern_radius() } else { 0.0 },
                is_damaging: false,
                is_light_source: lit,
                is_interactable: d <= INTERACT_RANGE && see,
                is_active_or_landed: lit,
                age_secs: gl.age_secs,
                can_see: see,
                is_destructible: false,
            });
        }
    }
    for gt in &hazards.ground_torches {
        if gt.fuel <= 0.0 {
            continue;
        }
        let d = dist(px, pz, gt.x, gt.z);
        if d <= ENTITY_OBS_RANGE {
            let see = player.can_see_point(arena, hazards, burning_lights, gt.x, gt.z);
            push_haz(HazardCandidate {
                tier: 2,
                dist: d,
                guid: gt.id,
                kind: HazardKind::GroundTorch,
                x: gt.x,
                z: gt.z,
                vx: gt.vx,
                vz: gt.vz,
                radius: gt.radius,
                is_damaging: false,
                is_light_source: true,
                is_interactable: gt.landed && d <= INTERACT_RANGE && see,
                is_active_or_landed: gt.landed,
                age_secs: gt.age_secs,
                can_see: see,
                is_destructible: false,
            });
        }
    }
    for g in &hazards.dropped_gear {
        let d = dist(px, pz, g.x, g.z);
        if d <= ENTITY_OBS_RANGE {
            let see = player.can_see_point(arena, hazards, burning_lights, g.x, g.z);
            push_haz(HazardCandidate {
                tier: 2,
                dist: d,
                guid: g.id,
                kind: HazardKind::DroppedGear,
                x: g.x,
                z: g.z,
                vx: 0.0,
                vz: 0.0,
                radius: 0.5,
                is_damaging: false,
                is_light_source: false,
                is_interactable: d <= INTERACT_RANGE && see,
                is_active_or_landed: true,
                age_secs: g.age_secs,
                can_see: see,
                is_destructible: false,
            });
        }
    }
    // Tier 1/3: Arena lights (capped `<= 18.0u` OOD rule!) & spiderweb zones
    for (li, l) in arena.lights().iter().enumerate() {
        let d = dist(px, pz, l.x, l.z);
        if d > AMBIENT_LIGHT_TOKEN_MAX_DIST {
            continue;
        }
        let is_fissure = l.kind == 2 || l.kind == 3;
        let lit = if (l.flags & LIGHT_FLAG_NIGHTMARE_CYCLE) != 0 {
            arena.nightmare_wild
        } else {
            true
        };
        let kind = if is_fissure {
            HazardKind::NightmareFissure
        } else {
            HazardKind::CampfireOrAmbientLight
        };
        push_haz(HazardCandidate {
            tier: kind.priority_tier(),
            dist: d,
            guid: 3_000_000 + li as u32,
            kind,
            x: l.x,
            z: l.z,
            vx: 0.0,
            vz: 0.0,
            radius: if lit { l.radius } else { 0.0 },
            is_damaging: false,
            is_light_source: lit,
            is_interactable: false,
            is_active_or_landed: lit,
            age_secs: 0.0,
            can_see: true,
            is_destructible: false,
        });
    }
    for (ei, &(lx, lz, lr, _lkind)) in arena.extra_lights.iter().enumerate() {
        let d = dist(px, pz, lx, lz);
        if d > AMBIENT_LIGHT_TOKEN_MAX_DIST {
            continue;
        }
        let lit = lr > 0.1;
        push_haz(HazardCandidate {
            tier: HazardKind::CampfireOrAmbientLight.priority_tier(),
            dist: d,
            guid: 3_100_000 + ei as u32,
            kind: HazardKind::CampfireOrAmbientLight,
            x: lx,
            z: lz,
            vx: 0.0,
            vz: 0.0,
            radius: if lit { lr } else { 0.0 },
            is_damaging: false,
            is_light_source: lit,
            is_interactable: false,
            is_active_or_landed: lit,
            age_secs: 0.0,
            can_see: true,
            is_destructible: false,
        });
    }
    for (wi, w) in arena.webs().iter().enumerate() {
        let d = dist(px, pz, w.x, w.z);
        if d > ENTITY_OBS_RANGE {
            continue;
        }
        push_haz(HazardCandidate {
            tier: 3,
            dist: d,
            guid: 4_000_000 + wi as u32,
            kind: HazardKind::SpiderwebZone,
            x: w.x,
            z: w.z,
            vx: 0.0,
            vz: 0.0,
            radius: w.radius,
            is_damaging: false,
            is_light_source: false,
            is_interactable: false,
            is_active_or_landed: true,
            age_secs: 0.0,
            can_see: true,
            is_destructible: false,
        });
    }
    // Tier 4: Nearest solid obstacles (`<= 14.0u`)
    for (oi, o) in arena.obstacles().iter().enumerate() {
        if (o.flags & OBS_FLAG_NON_SOLID) != 0 || arena.is_obstacle_destroyed(oi) {
            continue;
        }
        let d = dist(px, pz, o.x, o.z);
        if d > OBSTACLE_TOKEN_MAX_DIST {
            continue;
        }
        let kind = if (o.flags & OBS_FLAG_WATER_HAZARD) != 0 || o.kind == 5 {
            HazardKind::WaterOrPond
        } else if (o.flags & OBS_FLAG_DESTRUCTIBLE) != 0 {
            HazardKind::DestructibleObstacle
        } else {
            HazardKind::PermanentBarrier
        };
        push_haz(HazardCandidate {
            tier: 4,
            dist: d,
            guid: 5_000_000 + oi as u32,
            kind,
            x: o.x,
            z: o.z,
            vx: 0.0,
            vz: 0.0,
            radius: o.radius,
            is_damaging: false,
            is_light_source: false,
            is_interactable: false,
            is_active_or_landed: true,
            age_secs: 0.0,
            can_see: true,
            is_destructible: (o.flags & OBS_FLAG_DESTRUCTIBLE) != 0,
        });
    }

    haz_buf[..haz_n].sort_unstable_by(|a, b| {
        a.tier
            .cmp(&b.tier)
            .then_with(|| a.dist.total_cmp(&b.dist))
            .then_with(|| a.guid.cmp(&b.guid))
    });

    for slot in 0..haz_n.min(MAX_HAZARDS) {
        let c = haz_buf[slot];
        let base = OFF_HAZARDS + slot * HAZARD_FEAT_DIM;
        out[base] = 1.0;
        out[base + 1] = (c.kind as u8) as f32;
        out[base + 2] = (c.x - px) / 25.0;
        out[base + 3] = (c.z - pz) / 25.0;
        out[base + 4] = c.dist / 25.0;
        out[base + 5] = (c.vx / 30.0).clamp(-1.0, 1.0);
        out[base + 6] = (c.vz / 30.0).clamp(-1.0, 1.0);
        out[base + 7] = (c.radius / 10.0).clamp(0.0, 2.0);
        out[base + 8] = if c.is_damaging { 1.0 } else { 0.0 };
        out[base + 9] = if c.is_light_source { 1.0 } else { 0.0 };
        out[base + 10] = if c.is_interactable { 1.0 } else { 0.0 };
        out[base + 11] = if c.is_active_or_landed { 1.0 } else { 0.0 };
        out[base + 12] = (c.age_secs / 5.0).clamp(0.0, 2.0);
        out[base + 13] = if c.can_see { 1.0 } else { 0.0 };
        out[base + 14] = if c.is_destructible { 1.0 } else { 0.0 };
        out[base + 15] = 0.0; // reserved
    }

    // =========================================================================
    // Block 5: `rays_16[16][4]` (Offsets `776..840`)
    // =========================================================================
    let holding_lit_hand = (player.hands == WeaponKind::Lantern && player.lantern_fuel > 0.0)
        || (player.hands == WeaponKind::Torch && player.active_torch_fuel() > 0.0);
    let rays16 = arena.compute_rays16(
        px,
        pz,
        player.personal_light_radius(),
        holding_lit_hand,
        dyn_lights,
    );
    meta.rays16 = rays16;
    for i in 0..NUM_RAYS {
        let base = OFF_RAYS + i * RAY_FEAT_DIM;
        out[base..base + 4].copy_from_slice(&rays16[i]);
    }

    meta
}

/// Build exact `combat_v1` `move_mask[17]` & `verb_mask[40]` strictly from client-visible state.
#[allow(clippy::too_many_arguments)]
pub fn build_action_mask(
    player: &Player,
    goal: &GoalDirective,
    arena: &ArenaState,
    mobs: &[Mob],
    hazards: &HazardWorld,
    meta: &ObsBuildMeta,
    done: bool,
) -> ActionMask {
    if done || player.dead {
        return ActionMask::dead();
    }
    let mut verb_ok = [false; VERB_ACTIONS];
    verb_ok[0] = true; // NONE

    let mut burn_buf = [(0.0f32, 0.0f32, 0.0f32); 16];
    let burn_n = collect_burning_mob_lights(mobs, &mut burn_buf);
    let burning_lights = &burn_buf[..burn_n];

    let not_busy = !player.is_busy();
    let item_ok = not_busy && !player.swing_active;

    // 1..=8: Equipment & Slurper detach
    verb_ok[1] = not_busy && player.has_hambat && player.hands != WeaponKind::Hambat;
    verb_ok[2] = not_busy && player.has_spear() && player.hands != WeaponKind::Spear;
    verb_ok[3] = not_busy
        && player.has_axe_any()
        && !matches!(player.hands, WeaponKind::Axe | WeaponKind::GoldenAxe);
    verb_ok[4] = not_busy
        && player.has_pickaxe_any()
        && !matches!(player.hands, WeaponKind::Pickaxe | WeaponKind::GoldenPickaxe);
    verb_ok[5] = not_busy && player.hands != WeaponKind::None && player.inv_free_slots > 0;
    verb_ok[6] = not_busy
        && !player.slurper_on_head
        && player.spare_hats > 0
        && (player.head_durability <= 0.0 || player.head_pct() < 0.25);
    verb_ok[7] = not_busy
        && player.spare_armorwood > 0
        && (player.body_durability <= 0.0 || player.body_pct() < 0.25)
        && (!goal.preserve_backpack || player.head_pct() == 0.0 || !player.wearing_backpack);
    verb_ok[8] = not_busy && player.slurper_on_head;

    // 9: PICKUP_GROUND_GEAR (`<= 3.5u` & visible)
    verb_ok[9] = item_ok
        && hazards.dropped_gear.iter().any(|g| {
            dist(player.x, player.z, g.x, g.z) <= INTERACT_RANGE
                && player.can_see_point(arena, hazards, burning_lights, g.x, g.z)
        });

    // 10..=16: Lights
    verb_ok[10] = not_busy
        && player.has_lantern_carried
        && player.lantern_fuel > 0.0
        && player.hands != WeaponKind::Lantern;
    verb_ok[11] = not_busy && player.torch_cnt() > 0 && player.hands != WeaponKind::Torch;
    verb_ok[12] = not_busy
        && player.has_lantern_carried
        && player.lantern_fuel > 0.0
        && player.ground_lantern.is_none();
    let near_ground_lantern = player.ground_lantern.as_ref().map_or(false, |gl| {
        dist(player.x, player.z, gl.x, gl.z) <= INTERACT_RANGE
            && player.can_see_point(arena, hazards, burning_lights, gl.x, gl.z)
    });
    let near_lit_ground_lantern = player.ground_lantern.as_ref().map_or(false, |gl| {
        gl.lit
            && player.lantern_fuel >= LANTERN_GROUND_REFUEL_MIN_SECS
            && player.lantern_pct() < 0.995
            && dist(player.x, player.z, gl.x, gl.z) <= INTERACT_RANGE
            && player.can_see_point(arena, hazards, burning_lights, gl.x, gl.z)
    });
    verb_ok[13] = not_busy && near_ground_lantern;
    verb_ok[14] = item_ok && player.torch_skill && player.torch_cnt() > 0;
    verb_ok[15] = item_ok
        && hazards.ground_torches.iter().any(|gt| {
            gt.landed
                && gt.fuel > 0.0
                && dist(player.x, player.z, gt.x, gt.z) <= INTERACT_RANGE
                && player.can_see_point(arena, hazards, burning_lights, gt.x, gt.z)
        });
    verb_ok[16] = item_ok
        && player.bulb_cnt > 0
        && ((player.has_lantern_carried && player.lantern_pct() < 0.995) || near_lit_ground_lantern);

    // 17..=19: Consumables (strictly excludes `blue_cap_cooked`!)
    verb_ok[17] = item_ok && player.glow_cnt > 0;
    verb_ok[18] = item_ok && goal.heal_allowed && player.hp < 148.0 && player.quick_heal_cnt() > 0;
    verb_ok[19] = item_ok && goal.heal_allowed && player.hp < 148.0 && player.slow_heal_cnt() > 0;

    // 20: PLAY_PANFLUTE — MUST check explicit species immunity table (excludes `frankenpig`!)
    // Exact `SGwilson.lua:9288`: `"attack"` lacks `"busy"`, so `PLAY_PANFLUTE` is legal while
    // `swing_active` (`not_busy`, canceling the swing cleanly via `exit_swing()`).
    // CX-26: evaluate over admitted visible mob slots (`meta.slot_mob_idx[0..slot_count]`).
    let has_susceptible_awake = (0..meta.slot_count).any(|slot| {
        let m = &mobs[meta.slot_mob_idx[slot] as usize];
        m.alive()
            && !m.is_sleeping_tag
            && !m.has_nosleep_tag()
            && !m.species.is_panflute_immune()
            && dist(player.x, player.z, m.x, m.z) <= PANFLUTE_RANGE
    });
    verb_ok[20] = not_busy && goal.allow_panflute && player.panflute_uses > 0 && has_susceptible_awake;

    // 21..=23: In-combat crafting
    verb_ok[21] = item_ok && goal.allow_incombat_craft && player.can_craft_torch();
    verb_ok[22] = item_ok && goal.allow_incombat_craft && player.can_craft_hat();
    verb_ok[23] = item_ok && goal.allow_incombat_craft && player.can_craft_armorwood();

    // 24..=39: Pointer `ATTACK(slot_k)` aligned 1:1 with `mob_tokens[0..16]`!
    // Strictly client-visible (`!busy && mode != EVADE_AND_ESCAPE`, matching `dataset.py` — NEVER reads hidden `swing_cd`!)
    let can_attack_state = not_busy && goal.mode != GoalMode::EvadeAndEscape;
    if can_attack_state {
        for slot in 0..meta.slot_count {
            let idx = meta.slot_mob_idx[slot] as usize;
            let m = &mobs[idx];
            let can_see = player.can_see_point(arena, hazards, burning_lights, m.x, m.z);
            let can_atk = can_see && m.can_be_targeted(player);
            if !can_atk {
                continue;
            }
            // Operator directive #55: ordinary splumonkeys (`MonkeyNormal`) are non-hostile bystanders
            // Wilson must not attack unless explicitly designated as a goal target (matches `modmain.lua:7180`).
            if m.species == SpeciesId::MonkeyNormal && !m.is_goal_target {
                continue;
            }
            if goal.mode == GoalMode::DefendOnly
                && !m.targeting_player()
                && !m.is_hostile_to_player(player)
                && !m.is_goal_target
            {
                continue;
            }
            verb_ok[UTILITY_VERBS + slot] = true;
        }
    }

    ActionMask {
        alive: true,
        move_ok: [true; MOVE_ACTIONS],
        verb_ok,
    }
}
