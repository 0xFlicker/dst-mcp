//! Camera-invariant ego-centric 156-float observation builder and legal action mask.
//! Strictly limited to client-visible state (never reads hidden AG HP or RNG).

use crate::arena::{dist, Arena};
use crate::config::{LANTERN_FULL_SECS, MOVE_ACTIONS, OBS_DIM, VERB_ACTIONS};
use crate::guardian::{AgState, AncientGuardian};
use crate::player::{HandItem, Player};
use crate::shadows::{Shadow, ShadowKind, Tentacle, TentacleState};

// Section offsets (sum = 156).
pub const OFF_WILSON: usize = 0; // 36 floats
pub const OFF_AG: usize = 36; // 23 floats
pub const OFF_PILLARS: usize = 59; // 6 * 6 = 36 floats
pub const OFF_SHADOWS: usize = 95; // 4 * 9 = 36 floats
pub const OFF_TENTACLES: usize = 131; // 4 * 4 = 16 floats
pub const OFF_LIGHTS: usize = 147; // 3 + 2 * 3 = 9 floats
const _: () = assert!(OFF_LIGHTS + 9 == OBS_DIM);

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

pub fn build_action_mask(
    player: &Player,
    ag: &AncientGuardian,
    shadows: &[Shadow],
    arena: &Arena,
    done: bool,
) -> ActionMask {
    if done || player.dead {
        return ActionMask::dead();
    }
    let mut verb_ok = [false; VERB_ACTIONS];
    verb_ok[0] = true; // NONE
    verb_ok[1] = ag.state != AgState::Dead && dist(player.x, player.z, ag.x, ag.z) <= 48.0;
    let ag_fire = ag.fire_pos();
    verb_ok[2] = shadows.iter().any(|s| {
        matches!(s.kind, ShadowKind::Terrorbeak | ShadowKind::RuinsNightmare)
            && player.can_see_point(arena, ag_fire, s.x, s.z)
    });
    verb_ok[3] = shadows
        .iter()
        .any(|s| s.kind == ShadowKind::CrawlingHorror && player.can_see_point(arena, ag_fire, s.x, s.z));
    verb_ok[4] = player.has_hambat && player.hands != HandItem::Hambat;
    verb_ok[5] = player.has_lantern_carried
        && player.lantern_fuel > 0.0
        && player.hands != HandItem::Lantern;
    verb_ok[6] = player.torch_cnt > 0 && player.hands != HandItem::Torch;
    verb_ok[7] = player.has_lantern_carried && player.ground_lantern.is_none();
    verb_ok[8] = player
        .ground_lantern
        .as_ref()
        .map_or(false, |gl| dist(player.x, player.z, gl.x, gl.z) <= 3.2);
    let can_item_act = !player.is_busy() && !player.swing_active;
    verb_ok[9] = can_item_act && player.glow_cnt > 0;
    verb_ok[10] = can_item_act && player.blue_cnt > 0;
    verb_ok[11] = can_item_act && player.can_craft_hat();
    verb_ok[12] = can_item_act && player.can_craft_torch();
    let near_ground_lantern = player
        .ground_lantern
        .as_ref()
        .map_or(false, |gl| dist(player.x, player.z, gl.x, gl.z) <= 3.2);
    verb_ok[13] = player.bulb_cnt > 0
        && player.lantern_fuel < LANTERN_FULL_SECS - 1.0
        && (player.has_lantern_carried || near_ground_lantern);

    ActionMask {
        alive: true,
        move_ok: [true; MOVE_ACTIONS],
        verb_ok,
    }
}

/// Build the exact 156-float ego-centric, camera-invariant observation vector.
/// IMPORTANT: Never reads `ag.hp`, `ag.total_damage_taken`, `rng`, or server-only state.
pub fn build_obs(
    player: &Player,
    ag: &AncientGuardian,
    arena: &Arena,
    shadows: &[Shadow],
    tentacles: &[Tentacle],
    out: &mut [f32; OBS_DIM],
) {
    out.fill(0.0);
    let px = player.x;
    let pz = player.z;

    // 1. Wilson (36 floats: indices 0..36)
    out[0] = player.hp / 150.0;
    out[1] = player.hunger / 150.0;
    out[2] = player.sanity / 200.0;
    out[3] = player.vx / 6.0;
    out[4] = player.vz / 6.0;
    out[5] = if player.moving { 1.0 } else { 0.0 };
    out[6] = if player.is_busy() { 1.0 } else { 0.0 };
    out[7] = if player.swing_active { 1.0 } else { 0.0 };
    out[8] = if player.in_light { 1.0 } else { 0.0 };
    out[9] = player.light_val;
    out[10] = player.glow_rem / 60.0;
    out[11] = if player.hands == HandItem::Hambat { 1.0 } else { 0.0 };
    out[12] = if player.hands == HandItem::Lantern { 1.0 } else { 0.0 };
    out[13] = if player.hands == HandItem::Torch { 1.0 } else { 0.0 };
    out[14] = player.hambat_freshness;
    out[15] = player.lantern_pct();
    out[16] = player.head_pct();
    out[17] = (player.total_hats() as f32) / 4.0;
    out[18] = (player.torch_cnt as f32) / 3.0;
    out[19] = (player.glow_cnt as f32) / 3.0;
    out[20] = (player.blue_cnt as f32) / 5.0;
    out[21] = (player.bulb_cnt as f32) / 20.0;
    out[22] = (player.grass_cnt as f32) / 40.0;
    out[23] = (player.twigs_cnt as f32) / 40.0;
    out[24] = (player.skin_cnt as f32) / 10.0;
    out[25] = (player.swing_cd / 0.5).clamp(0.0, 1.0);
    out[26] = (player.flinch_rem / 0.3).clamp(0.0, 1.0);
    out[27] = (player.craft_rem / 1.5).clamp(0.0, 1.0);
    let clear8 = arena.clearance_8dir(px, pz);
    out[28..36].copy_from_slice(&clear8);

    // 2. Ancient Guardian (23 floats: indices 36..59)
    let gd = dist(px, pz, ag.x, ag.z);
    let ag_visible = gd <= 48.0;
    if ag_visible {
        out[OFF_AG] = 1.0;
        out[OFF_AG + 1] = (ag.x - px) / 25.0;
        out[OFF_AG + 2] = (ag.z - pz) / 25.0;
        out[OFF_AG + 3] = gd / 25.0;
        out[OFF_AG + 4] = ag.rot_rad.cos();
        out[OFF_AG + 5] = ag.rot_rad.sin();
        out[OFF_AG + 6] = ag.vx / 18.0;
        out[OFF_AG + 7] = ag.vz / 18.0;
        out[OFF_AG + 8] = if ag.phase2 { 1.0 } else { 0.0 };
        let oh = ag.state.anim_onehot_index();
        out[OFF_AG + 9 + oh] = 1.0;
        out[OFF_AG + 20] = (ag.state_timer / 10.0).clamp(0.0, 2.0);
        if ag.leap_locked && ag.state != AgState::Dead {
            out[OFF_AG + 21] = (ag.leap_tx - px) / 25.0;
            out[OFF_AG + 22] = (ag.leap_tz - pz) / 25.0;
        }
    }

    // 3. Pillars K=6 * 6 (36 floats: indices 59..95) — prioritize falling debris first, then nearest.
    let mut p_idx: Vec<(u8, f32, usize)> = arena
        .pillars
        .iter()
        .enumerate()
        .filter(|(_, p)| !p.breaking)
        .map(|(i, p)| {
            let prio = if p.falling { 0u8 } else { 1u8 };
            (prio, dist(px, pz, p.x, p.z), i)
        })
        .collect();
    p_idx.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    for (slot, &(_, _, i)) in p_idx.iter().take(6).enumerate() {
        let p = &arena.pillars[i];
        let base = OFF_PILLARS + slot * 6;
        out[base] = 1.0;
        out[base + 1] = (p.x - px) / 25.0;
        out[base + 2] = (p.z - pz) / 25.0;
        out[base + 3] = if p.permanent { 1.0 } else { 0.0 };
        out[base + 4] = if p.falling { 1.0 } else { 0.0 };
        out[base + 5] = if p.barrier { 1.0 } else { 0.0 };
    }

    // 4. Shadows K=4 * 9 (36 floats: indices 95..131) — sorted nearest first.
    let ag_fire = ag.fire_pos();
    let mut s_idx: Vec<(f32, usize)> = shadows
        .iter()
        .enumerate()
        .map(|(i, s)| (dist(px, pz, s.x, s.z), i))
        .filter(|(d, _)| *d <= 30.0)
        .collect();
    s_idx.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (slot, &(sd, i)) in s_idx.iter().take(4).enumerate() {
        let s = &shadows[i];
        let base = OFF_SHADOWS + slot * 9;
        out[base] = 1.0;
        out[base + 1] = (s.x - px) / 25.0;
        out[base + 2] = (s.z - pz) / 25.0;
        out[base + 3] = if s.kind == ShadowKind::Terrorbeak { 1.0 } else { 0.0 };
        out[base + 4] = if s.kind == ShadowKind::RuinsNightmare { 1.0 } else { 0.0 };
        out[base + 5] = if s.attacking { 1.0 } else { 0.0 };
        out[base + 6] = (s.atk_elapsed / 2.0).clamp(0.0, 2.0);
        out[base + 7] = if player.can_see_point(arena, ag_fire, s.x, s.z) { 1.0 } else { 0.0 };
        out[base + 8] = sd / 25.0;
    }

    // 5. Tentacles K=4 * 4 (16 floats: indices 131..147) — ignore despawning tentacles.
    let mut t_idx: Vec<(f32, usize)> = tentacles
        .iter()
        .enumerate()
        .filter(|(_, t)| t.state != TentacleState::Despawn)
        .map(|(i, t)| (dist(px, pz, t.x, t.z), i))
        .collect();
    t_idx.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (slot, &(_, i)) in t_idx.iter().take(4).enumerate() {
        let t = &tentacles[i];
        let base = OFF_TENTACLES + slot * 4;
        out[base] = 1.0;
        out[base + 1] = (t.x - px) / 25.0;
        out[base + 2] = (t.z - pz) / 25.0;
        out[base + 3] = if t.is_attacking() || t.state == TentacleState::Active {
            1.0
        } else {
            0.0
        };
    }

    // 6. Dropped lantern + nearest 2 lit flower_cave (9 floats: indices 147..156).
    if let Some(gl) = &player.ground_lantern {
        out[OFF_LIGHTS] = 1.0;
        out[OFF_LIGHTS + 1] = (gl.x - px) / 25.0;
        out[OFF_LIGHTS + 2] = (gl.z - pz) / 25.0;
    }
    let mut f_idx: Vec<(f32, usize)> = arena
        .flowers
        .iter()
        .enumerate()
        .filter(|(_, f)| f.radius > 0.5)
        .map(|(i, f)| (dist(px, pz, f.x, f.z), i))
        .collect();
    f_idx.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (slot, &(_, i)) in f_idx.iter().take(2).enumerate() {
        let f = &arena.flowers[i];
        let base = OFF_LIGHTS + 3 + slot * 3;
        out[base] = (f.x - px) / 25.0;
        out[base + 1] = (f.z - pz) / 25.0;
        out[base + 2] = f.radius / 10.0;
    }
}
