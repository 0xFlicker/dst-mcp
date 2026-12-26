//! Clean 100% client-visible scripted baseline policy (`combat_v1`) for Truth Gate Reachability
//! (Invariant 1), BC kickstart on sparse multi-step exploration cliffs, and apples-to-apples
//! Behavior Runner benchmarking.
//!
//! Reads ONLY `(obs[840], move_mask[17], verb_mask[40])` — NEVER touches hidden server state!

use crate::config::*;
use crate::latency::{PolicyAction, VerbAction, COMPASS_16};

#[derive(Clone, Copy, Debug)]
struct MobView {
    slot: usize,
    sp: SpeciesId,
    rx: f32,
    rz: f32,
    dist: f32,
    fdot: f32,
    anim: u8,
    st_el: f32,
    is_goal: bool,
    tgt_p: bool,
    hostile: bool,
    can_atk: bool,
    sleeping: bool,
}

#[derive(Clone, Debug, Default)]
pub struct ScriptedBaseline {
    pub tick_counter: u32,
    /// Client-side dead-reckoned Wilson displacement from episode start (integrated from `obs[3..5]`).
    pos_x: f32,
    pos_z: f32,
    /// Herd-split memory for `s2_beefalo_pair_*` (100% derived from visible mob tokens).
    seen_beefalo_pair: bool,
    herd_partner_x: f32,
    herd_partner_z: f32,
    has_partner_mem: bool,
    partner_absent_steps: u32,
    /// Smoothed pull heading to prevent boundary oscillation.
    pull_dx: f32,
    pull_dz: f32,
    /// Rising-edge punish window tracking (opened ONLY when a mob finishes an attack, never on HitFlinch!).
    punish_steps: u32,
    punish_swings_left: u32,
    punish_sp: u8,
    prev_target_sp: u8,
    prev_target_in_windup_or_pre: bool,
    prev_bishop_blast: bool,
    prev_swing_hit_counted: bool,
    /// Short decisive touch-and-go bait retreat timer (prevents hovering inside attack range at 185ms RTT!).
    bait_retreat_steps: u32,
    bait_retreat_dx: f32,
    bait_retreat_dz: f32,
    /// Debounce after `TossTorch` so Wilson doesn't double-toss while the first torch is airborne.
    torch_toss_debounce: u32,
    /// Orbit direction sign (`+1` or `-1`) flipped if wall-blocked.
    orbit_sign: f32,
}

impl ScriptedBaseline {
    pub fn new() -> Self {
        Self {
            orbit_sign: 1.0,
            ..Self::default()
        }
    }

    /// Exact client-visible local `AttackActive` impact time (seconds) before the mob's strike lands.
    #[inline]
    fn attack_active_impact_s(sp: SpeciesId) -> f32 {
        match sp {
            SpeciesId::Worm => 0.85,
            SpeciesId::Slurper => 1.02,
            SpeciesId::SpiderWarrior | SpeciesId::SpiderDropper => 0.65,
            SpeciesId::Spider | SpeciesId::SpiderHider | SpeciesId::SpiderSpitter => 0.72,
            SpeciesId::MonkeyNormal | SpeciesId::MonkeyNightmare => 0.58,
            SpeciesId::Knight | SpeciesId::KnightNightmare => 0.48,
            SpeciesId::Bunnyman | SpeciesId::BunnymanBeardlord | SpeciesId::Pigman | SpeciesId::Merm => 0.45,
            SpeciesId::Slurtle => 0.32,
            SpeciesId::Bat => 0.35,
            // Species with separate `Windup` reset `st_el` on entering `AttackActive`:
            SpeciesId::Beefalo | SpeciesId::Terrorbeak | SpeciesId::Nightmarebeak | SpeciesId::RuinsNightmare => 0.35,
            SpeciesId::Frog | SpeciesId::CrawlingHorror | SpeciesId::CrawlingNightmare => 0.28,
            SpeciesId::Tallbird | SpeciesId::Hound | SpeciesId::Firehound | SpeciesId::Icehound => 0.10,
            SpeciesId::Werepig | SpeciesId::Frankenpig => 0.06,
            _ => 0.45,
        }
    }

    /// Safe punish budget `(steps_at_10hz, max_swings)` tuned for `185ms` Lag-Comp-OFF RTT (`<= 1.0h` 1v1!).
    #[inline]
    fn punish_budget(sp: SpeciesId) -> (u32, u32) {
        match sp {
            SpeciesId::Beefalo => (24, 5),
            SpeciesId::Slurtle => (16, 3),
            SpeciesId::Slurper => (18, 4),
            SpeciesId::SpiderWarrior | SpeciesId::SpiderDropper => (15, 3),
            SpeciesId::SpiderSpitter => (12, 2),
            SpeciesId::Bishop | SpeciesId::BishopNightmare => (24, 5),
            SpeciesId::Rook | SpeciesId::RookNightmare => (13, 3),
            SpeciesId::Tallbird => (12, 2),
            SpeciesId::Pigman | SpeciesId::Merm => (11, 2),
            SpeciesId::Hound | SpeciesId::Firehound | SpeciesId::Icehound => (10, 2),
            SpeciesId::Knight
            | SpeciesId::KnightNightmare
            | SpeciesId::Werepig
            | SpeciesId::Frankenpig
            | SpeciesId::Bunnyman
            | SpeciesId::BunnymanBeardlord => (9, 2),
            SpeciesId::Worm => (11, 2),
            SpeciesId::CrawlingHorror
            | SpeciesId::CrawlingNightmare
            | SpeciesId::Terrorbeak
            | SpeciesId::Nightmarebeak
            | SpeciesId::RuinsNightmare
            | SpeciesId::Frog
            | SpeciesId::MonkeyNightmare => (7, 1),
            _ => (10, 2),
        }
    }

    /// True if `sp` requires touch-and-go pre-retreat bait instead of waiting to see Windup over 185ms RTT.
    /// (Slow-hopping `Frog` has a huge 25f = 0.83s windup, so reactive dodge gives 10/10 at 0 hits without stalling!)
    #[inline]
    fn needs_bait_and_punish(sp: SpeciesId) -> bool {
        matches!(
            sp,
            SpeciesId::Tallbird
                | SpeciesId::Beefalo
                | SpeciesId::Werepig
                | SpeciesId::Frankenpig
                | SpeciesId::Pigman
                | SpeciesId::Hound
                | SpeciesId::Firehound
                | SpeciesId::Icehound
                | SpeciesId::Merm
                | SpeciesId::Bunnyman
                | SpeciesId::BunnymanBeardlord
                | SpeciesId::Slurtle
                | SpeciesId::Worm
                | SpeciesId::MonkeyNightmare
                | SpeciesId::Knight
                | SpeciesId::KnightNightmare
                | SpeciesId::CrawlingHorror
                | SpeciesId::CrawlingNightmare
                | SpeciesId::Terrorbeak
                | SpeciesId::Nightmarebeak
                | SpeciesId::RuinsNightmare
                | SpeciesId::Slurper
                | SpeciesId::SpiderWarrior
                | SpeciesId::SpiderDropper
                | SpeciesId::SpiderSpitter
        )
    }

    /// True ONLY for true long-range linear lungers/projectiles where perpendicular sidestep beats radial retreat!
    /// (For 180° melee mobs like werepig/frankenpig/merm/bunnyman/knight, pure radial retreat exits hitrange fastest!)
    #[inline]
    fn is_linear_lunger_or_ranged(sp: SpeciesId) -> bool {
        matches!(
            sp,
            SpeciesId::SpiderWarrior
                | SpeciesId::SpiderDropper
                | SpeciesId::SpiderSpitter
                | SpeciesId::Slurper
                | SpeciesId::Rook
                | SpeciesId::RookNightmare
        )
    }

    /// Choose a strictly legal `(move_17, verb_40)` action from `obs[840]` and masks.
    pub fn act(
        &mut self,
        obs: &[f32; OBS_DIM],
        move_mask: &[bool; MOVE_ACTIONS],
        verb_mask: &[bool; VERB_ACTIONS],
    ) -> PolicyAction {
        self.tick_counter = self.tick_counter.wrapping_add(1);
        if self.orbit_sign == 0.0 {
            self.orbit_sign = 1.0;
        }
        if !move_mask[0] && !verb_mask[0] {
            return PolicyAction::HOLD;
        }

        // Integrate Wilson's client-visible velocity (`obs[3..5]`) for dead-reckoning return vectors.
        self.pos_x += obs[3] * 8.0 * ACTION_DT;
        self.pos_z += obs[4] * 8.0 * ACTION_DT;

        if self.torch_toss_debounce > 0 {
            self.torch_toss_debounce -= 1;
        }
        if self.punish_steps > 0 {
            self.punish_steps -= 1;
        }
        if self.bait_retreat_steps > 0 {
            self.bait_retreat_steps -= 1;
        }

        let hp = obs[0];
        let swing_active = obs[9] > 0.5;
        let swing_el = obs[54] * 0.5;
        let in_light = obs[14] > 0.5;
        let glow_lit = obs[16] > 0.36; // > 21.6s glowberry left (above pinhole cutoff)
        let needs_light = obs[17] > 0.5;
        let dark_secs = obs[18] * 10.0;
        let slurper_head = obs[32] > 0.5;
        let hands_unarmed = obs[20] > 0.5;
        let hands_lantern = obs[25] > 0.5;
        let hands_torch = obs[26] > 0.5;

        let is_evade = obs[OFF_GOAL + 3] > 0.5;
        let flee_dx = obs[OFF_GOAL + 4];
        let flee_dz = obs[OFF_GOAL + 5];
        let has_flee = obs[OFF_GOAL + 6] > 0.5;
        let has_explicit_targets = obs[OFF_GOAL + 7] > 0.5;

        // Track completed F8 swings inside the current punish window (`swing_el >= 0.24s`).
        if !swing_active {
            self.prev_swing_hit_counted = false;
        } else if swing_el >= 0.24 && !self.prev_swing_hit_counted {
            self.prev_swing_hit_counted = true;
            if self.punish_swings_left > 0 {
                self.punish_swings_left -= 1;
            }
        }

        // Parse rays_16 clearance `[0]=ground_obs_clr, [1]=web_clr, [2]=light_cov`
        let mut ray_clr = [1.0f32; 16];
        let mut ray_web = [1.0f32; 16];
        let mut ray_lit = [1.0f32; 16];
        for i in 0..16 {
            let b = OFF_RAYS + i * RAY_FEAT_DIM;
            ray_clr[i] = obs[b];
            ray_web[i] = obs[b + 1];
            ray_lit[i] = obs[b + 2];
        }

        let pick_safe_dir = |want_x: f32, want_z: f32, avoid_web: bool, prefer_open: f32, prefer_lit: bool| -> u8 {
            let len = want_x.hypot(want_z);
            let (ux, uz) = if len >= 1e-3 {
                (want_x / len, want_z / len)
            } else {
                (0.0, 0.0)
            };
            let mut best_dir = 0u8;
            let mut best_score = -1e9f32;
            for i in 0..16 {
                let d_idx = i + 1;
                if !move_mask[d_idx] {
                    continue;
                }
                let (cx, cz) = COMPASS_16[i];
                let dot = cx * ux + cz * uz;
                let clr = ray_clr[i];
                let web_pen = if avoid_web && ray_web[i] < 0.25 { -0.45 } else { 0.0 };
                let wall_pen = if clr < 0.08 {
                    -3.5
                } else if clr < 0.16 {
                    -1.8
                } else if clr < 0.26 {
                    -0.6
                } else {
                    0.0
                };
                let lit_bonus = if prefer_lit && needs_light { 0.45 * ray_lit[i] } else { 0.0 };
                let score = dot + prefer_open * clr + wall_pen + web_pen + lit_bonus;
                if score > best_score {
                    best_score = score;
                    best_dir = d_idx as u8;
                }
            }
            best_dir
        };

        let best_weapon_verb = || -> Option<VerbAction> {
            for &v in &[
                VerbAction::EquipHambat,
                VerbAction::EquipSpear,
                VerbAction::EquipAxe,
                VerbAction::EquipPickaxe,
            ] {
                if verb_mask[v as usize] {
                    return Some(v);
                }
            }
            None
        };

        // 1. Instant slurper head detachment (`0t`)!
        if slurper_head && verb_mask[VerbAction::DetachHead as usize] {
            return PolicyAction::new(0, VerbAction::DetachHead);
        }

        // 2. Scan visible mobs FIRST so circle-hazard zero-dist fallback can dodge away from mobs!
        let mut mobs: [MobView; MAX_MOBS] = [MobView {
            slot: 0,
            sp: SpeciesId::Spider,
            rx: 0.0,
            rz: 0.0,
            dist: 99.0,
            fdot: 1.0,
            anim: 0,
            st_el: 0.0,
            is_goal: false,
            tgt_p: false,
            hostile: false,
            can_atk: false,
            sleeping: false,
        }; MAX_MOBS];
        let mut mob_cnt = 0usize;

        let mut total_beefalo = 0usize;
        let mut chasing_beefalo = 0usize;
        let mut idle_beefalo = 0usize;
        let mut chase_beef_idx = [0usize; 4];
        let mut idle_beef_idx = 0usize;

        let mut threatening_near = 0usize;
        let mut worm_count = 0usize;
        let mut non_worm_count = 0usize;
        let mut rook_charging_idx: Option<usize> = None;
        let mut rook_pawing_idx: Option<usize> = None;
        let mut bishop_idx: Option<usize> = None;
        let mut threat_cx = 0.0f32;
        let mut threat_cz = 0.0f32;
        let mut threat_n = 0.0f32;

        for slot in 0..MAX_MOBS {
            let b = OFF_MOBS + slot * MOB_FEAT_DIM;
            if obs[b] < 0.5 {
                continue;
            }
            let sp = SpeciesId::from_u8(obs[b + 1].round() as u8);
            let rx = obs[b + 2] * 25.0;
            let rz = obs[b + 3] * 25.0;
            let dist = obs[b + 4] * 25.0;
            let fdot = obs[b + 9];
            let is_goal = obs[b + 11] > 0.5;
            let tgt_p = obs[b + 12] > 0.5;
            let hostile = obs[b + 13] > 0.5;
            let can_atk = obs[b + 14] > 0.5;
            let sleeping = obs[b + 29] > 0.5;
            let mut anim = 0u8;
            for a in 0..NUM_UNIFIED_ANIMS {
                if obs[b + 16 + a] > 0.5 {
                    anim = a as u8;
                    break;
                }
            }
            let st_el = obs[b + 26] * 4.0;
            let idx = mob_cnt;
            mobs[idx] = MobView {
                slot,
                sp,
                rx,
                rz,
                dist,
                fdot,
                anim,
                st_el,
                is_goal,
                tgt_p,
                hostile,
                can_atk,
                sleeping,
            };
            mob_cnt += 1;

            if sp == SpeciesId::Beefalo {
                total_beefalo += 1;
                if tgt_p {
                    if chasing_beefalo < 4 {
                        chase_beef_idx[chasing_beefalo] = idx;
                    }
                    chasing_beefalo += 1;
                } else {
                    idle_beefalo += 1;
                    idle_beef_idx = idx;
                    self.herd_partner_x = self.pos_x + rx;
                    self.herd_partner_z = self.pos_z + rz;
                    self.has_partner_mem = true;
                }
            }
            if sp == SpeciesId::Worm {
                worm_count += 1;
            } else {
                non_worm_count += 1;
            }
            if !sleeping && (tgt_p || hostile) && dist < 13.0 {
                threatening_near += 1;
                threat_cx += rx;
                threat_cz += rz;
                threat_n += 1.0;
            }
            if matches!(sp, SpeciesId::Bishop | SpeciesId::BishopNightmare) && !sleeping {
                bishop_idx = Some(idx);
            }
            if matches!(sp, SpeciesId::Rook | SpeciesId::RookNightmare) && !sleeping && dist < 18.0 {
                if anim == UnifiedAnim::AttackActive as u8 {
                    rook_charging_idx = Some(idx);
                } else if anim == UnifiedAnim::Windup as u8 {
                    rook_pawing_idx = Some(idx);
                }
            }
        }

        if total_beefalo >= 2 {
            self.seen_beefalo_pair = true;
        }
        if idle_beefalo > 0 {
            self.partner_absent_steps = 0;
        } else if self.seen_beefalo_pair && chasing_beefalo == 1 {
            self.partner_absent_steps = self.partner_absent_steps.saturating_add(1);
        }

        // Compute herd-split separation status (`> 33u` safely clears `30u ShareTarget`!).
        let mut beefalo_split_safe = true;
        let mut herd_away_x = 0.0f32;
        let mut herd_away_z = 0.0f32;
        if self.seen_beefalo_pair && chasing_beefalo == 1 {
            let ch = mobs[chase_beef_idx[0]];
            if idle_beefalo > 0 {
                let idl = mobs[idle_beef_idx];
                let sep = (ch.rx - idl.rx).hypot(ch.rz - idl.rz);
                beefalo_split_safe = sep >= 34.0;
                herd_away_x = -idl.rx;
                herd_away_z = -idl.rz;
            } else if self.has_partner_mem {
                let ch_wx = self.pos_x + ch.rx;
                let ch_wz = self.pos_z + ch.rz;
                let sep = (ch_wx - self.herd_partner_x).hypot(ch_wz - self.herd_partner_z);
                beefalo_split_safe = self.partner_absent_steps >= 16 && sep >= 33.0;
                herd_away_x = self.pos_x - self.herd_partner_x;
                herd_away_z = self.pos_z - self.herd_partner_z;
            }
        }

        // Keep torch equipped (NEVER toss!) whenever we are pulling or about to poke a 2-beefalo herd!
        let in_mobile_pull = is_evade
            || chasing_beefalo >= 2
            || (self.seen_beefalo_pair && total_beefalo >= 2)
            || (self.seen_beefalo_pair && total_beefalo == 0 && self.has_partner_mem)
            || (self.seen_beefalo_pair && chasing_beefalo == 1 && !beefalo_split_safe);

        let nearest_awake_dist = mobs[..mob_cnt]
            .iter()
            .filter(|m| !m.sleeping)
            .map(|m| m.dist)
            .fold(f32::INFINITY, f32::min);

        // 3. Scan visible hazards for dodge vectors, stationary lights, and dropped gear!
        let mut dodge_x = 0.0f32;
        let mut dodge_z = 0.0f32;
        let mut urgent_dodge = false;
        let mut bishop_blast_active = false;
        let mut has_interactable_gear = false;
        let mut has_interactable_torch = false;
        let mut nearest_light_d = f32::INFINITY;
        let mut nearest_light_rx = 0.0f32;
        let mut nearest_light_rz = 0.0f32;
        let mut nearest_light_r = 0.0f32;
        let mut inside_stationary_light = false;

        for h in 0..MAX_HAZARDS {
            let b = OFF_HAZARDS + h * HAZARD_FEAT_DIM;
            if obs[b] < 0.5 {
                continue;
            }
            let kind = obs[b + 1].round() as u8;
            let rx = obs[b + 2] * 25.0;
            let rz = obs[b + 3] * 25.0;
            let dist = obs[b + 4] * 25.0;
            let vx = obs[b + 5] * 30.0;
            let vz = obs[b + 6] * 30.0;
            let rad = obs[b + 7] * 10.0;
            let damaging = obs[b + 8] > 0.5;
            let is_light = obs[b + 9] > 0.5;
            let interactable = obs[b + 10] > 0.5;
            let active_or_landed = obs[b + 11] > 0.5;

            if kind == HazardKind::DroppedGear as u8 && interactable {
                has_interactable_gear = true;
            }
            if kind == HazardKind::GroundTorch as u8 && interactable && active_or_landed {
                has_interactable_torch = true;
            }
            if is_light && active_or_landed && rad >= 1.8 && matches!(kind, 8 | 9 | 11) {
                if dist < (rad - 0.55).max(1.2) {
                    inside_stationary_light = true;
                }
                if dist < nearest_light_d {
                    nearest_light_d = dist;
                    nearest_light_rx = rx;
                    nearest_light_rz = rz;
                    nearest_light_r = rad;
                }
            }
            if kind == HazardKind::BishopBlastFx as u8 {
                bishop_blast_active = true;
            }
            if !damaging {
                continue;
            }
            match kind {
                // Circle AoEs: Bishop reticle (3), lingering blast (4), debris (6), houndfire/slurtle blast (7).
                // CRITICAL: when reticle spawns directly on Wilson (`dist < 0.35`), NEVER output `(0, 0)`!
                3 | 4 | 6 | 7 => {
                    let pad = if kind == 3 || kind == 4 { 2.0 } else { 1.5 };
                    let safe_r = rad + pad;
                    if dist < safe_r {
                        let w = if kind == 3 || kind == 4 { 4.8 } else { 3.4 };
                        if dist >= 0.35 {
                            dodge_x -= (rx / dist) * w;
                            dodge_z -= (rz / dist) * w;
                        } else if threat_n > 0.0 {
                            let td = threat_cx.hypot(threat_cz).max(0.1);
                            let lx = -threat_cz / td * self.orbit_sign - (threat_cx / td) * 0.35;
                            let lz = threat_cx / td * self.orbit_sign - (threat_cz / td) * 0.35;
                            dodge_x += lx * w;
                            dodge_z += lz * w;
                        } else {
                            let od = pick_safe_dir(0.0, 0.0, true, 2.0, false);
                            if od > 0 {
                                let (cx, cz) = COMPASS_16[(od - 1) as usize];
                                dodge_x += cx * w;
                                dodge_z += cz * w;
                            } else {
                                dodge_x += w;
                            }
                        }
                        urgent_dodge = true;
                    }
                }
                // Linear projectiles (0, 1), Horn Pincers (2), Rook Charge Lane (5): sidestep perpendicular!
                0 | 1 | 2 | 5 => {
                    let spd = vx.hypot(vz);
                    let max_d = if kind == 5 { 16.0 } else { 14.0 };
                    if spd > 1.0 && dist < max_d {
                        let ux = vx / spd;
                        let uz = vz / spd;
                        let along = (-rx) * ux + (-rz) * uz;
                        let perp = (-rx) * (-uz) + (-rz) * ux;
                        let clear_w = rad + if kind == 5 { 2.8 } else { 2.2 };
                        let min_along = if kind == 5 { -8.0 } else { -1.5 };
                        if along > min_along && along < 15.5 && perp.abs() < clear_w {
                            let lx = -uz;
                            let lz = ux;
                            let dir_p = pick_safe_dir(lx, lz, true, 0.85, false);
                            let dir_n = pick_safe_dir(-lx, -lz, true, 0.85, false);
                            let clr_p = if dir_p > 0 { ray_clr[(dir_p - 1) as usize] } else { 0.0 };
                            let clr_n = if dir_n > 0 { ray_clr[(dir_n - 1) as usize] } else { 0.0 };
                            let sign = if perp.abs() > 0.65 {
                                if perp >= 0.0 { 1.0 } else { -1.0 }
                            } else if clr_p >= clr_n {
                                1.0
                            } else {
                                -1.0
                            };
                            let w = if kind == 5 || kind == 2 { 5.0 } else { 4.0 };
                            dodge_x += lx * sign * w;
                            dodge_z += lz * sign * w;
                            urgent_dodge = true;
                        }
                    }
                }
                _ => {}
            }
        }
        let bishop_blast_rising = bishop_blast_active && !self.prev_bishop_blast;
        self.prev_bishop_blast = bishop_blast_active;

        let stationary_safe = !needs_light || inside_stationary_light || glow_lit;
        // Hard stationary-light circle tether: when fighting at night/in caves near a dropped lantern,
        // tossed torch, or campfire, strongly bias movement back inside `(nearest_light_r - 0.5)` so
        // Wilson NEVER wanders out of his own 5u torchlight/campfire circle!
        let light_tether = |wx: f32, wz: f32| -> (f32, f32) {
            if needs_light
                && !in_mobile_pull
                && !glow_lit
                && nearest_light_d < 16.0
                && nearest_light_d > (nearest_light_r - 1.2).max(1.4)
            {
                let ld = nearest_light_d.max(0.1);
                let overshot = (nearest_light_d - (nearest_light_r - 1.0)).max(0.0);
                let pull = if dark_secs >= 1.2 || !in_light {
                    4.5
                } else {
                    (0.8 + overshot * 1.4).min(3.5)
                };
                (wx + (nearest_light_rx / ld) * pull, wz + (nearest_light_rz / ld) * pull)
            } else {
                (wx, wz)
            }
        };

        // 4. Instant `0t` armor re-equip if broken & spare axe/weapon swap if unarmed (paired with dodge!)
        let dodge_move = if urgent_dodge {
            let (tx, tz) = light_tether(dodge_x, dodge_z);
            pick_safe_dir(tx, tz, true, 0.8, true)
        } else {
            0
        };
        if verb_mask[VerbAction::EquipFootballhat as usize] && obs[30] <= 0.01 {
            return PolicyAction::new(dodge_move, VerbAction::EquipFootballhat);
        }
        if verb_mask[VerbAction::EquipArmorwood as usize] && obs[31] <= 0.01 {
            return PolicyAction::new(dodge_move, VerbAction::EquipArmorwood);
        }
        if hands_unarmed && !is_evade && (stationary_safe || dark_secs < 2.2) {
            if let Some(wv) = best_weapon_verb() {
                return PolicyAction::new(dodge_move, wv);
            }
        }

        // 5. Darkness survival (use `dark_secs >= 2.2` grace so brief 0.5s dodges outside lantern light NEVER panic-craft!)
        let dark_emergency = needs_light
            && !in_light
            && (dark_secs >= 2.2 || (nearest_light_d > 10.0 && !urgent_dodge));
        if dark_emergency {
            let move_d = if is_evade {
                pick_safe_dir(flee_dx, flee_dz, true, 0.75, true)
            } else if urgent_dodge {
                dodge_move
            } else if nearest_light_d < 12.0 {
                pick_safe_dir(nearest_light_rx, nearest_light_rz, true, 0.4, true)
            } else if in_mobile_pull && self.pull_dx.hypot(self.pull_dz) > 0.1 {
                pick_safe_dir(self.pull_dx, self.pull_dz, true, 1.0, false)
            } else if threat_n > 0.0 {
                pick_safe_dir(-threat_cx, -threat_cz, true, 0.9, false)
            } else {
                0
            };

            if in_mobile_pull || urgent_dodge {
                if verb_mask[VerbAction::EquipLantern as usize] {
                    return PolicyAction::new(move_d, VerbAction::EquipLantern);
                }
                if verb_mask[VerbAction::EquipTorch as usize] {
                    return PolicyAction::new(move_d, VerbAction::EquipTorch);
                }
                if !urgent_dodge && verb_mask[VerbAction::EatGlowberry as usize] {
                    return PolicyAction::new(0, VerbAction::EatGlowberry);
                }
                if !urgent_dodge && nearest_awake_dist >= 6.0 && verb_mask[VerbAction::CraftTorch as usize] {
                    return PolicyAction::new(0, VerbAction::CraftTorch);
                }
                if move_d > 0 {
                    return PolicyAction::new(move_d, VerbAction::None);
                }
            } else {
                if nearest_light_d < 7.5 && dark_secs < 3.4 {
                    if verb_mask[VerbAction::EquipLantern as usize] {
                        return PolicyAction::new(move_d, VerbAction::EquipLantern);
                    }
                    if verb_mask[VerbAction::EquipTorch as usize] {
                        return PolicyAction::new(move_d, VerbAction::EquipTorch);
                    }
                    return PolicyAction::new(move_d, VerbAction::None);
                }
                if verb_mask[VerbAction::DropLantern as usize] && nearest_light_d > 8.0 {
                    return PolicyAction::new(0, VerbAction::DropLantern);
                }
                if verb_mask[VerbAction::EatGlowberry as usize] && nearest_awake_dist >= 3.2 {
                    return PolicyAction::new(0, VerbAction::EatGlowberry);
                }
                if verb_mask[VerbAction::EquipLantern as usize] {
                    return PolicyAction::new(move_d, VerbAction::EquipLantern);
                }
                if self.torch_toss_debounce == 0
                    && nearest_light_d > 8.0
                    && nearest_awake_dist >= 2.8
                    && verb_mask[VerbAction::TossTorch as usize]
                {
                    self.torch_toss_debounce = 15;
                    return PolicyAction::new(0, VerbAction::TossTorch);
                }
                if verb_mask[VerbAction::EquipTorch as usize] {
                    return PolicyAction::new(move_d, VerbAction::EquipTorch);
                }
                if nearest_awake_dist >= 6.5 && verb_mask[VerbAction::CraftTorch as usize] {
                    return PolicyAction::new(0, VerbAction::CraftTorch);
                }
                if threat_n > 0.0 {
                    return PolicyAction::new(pick_safe_dir(-threat_cx, -threat_cz, true, 1.0, true), VerbAction::None);
                }
            }
        }

        // Urgent hazard dodge overrides offensive actions!
        if urgent_dodge {
            return PolicyAction::new(dodge_move, VerbAction::None);
        }

        // Transitioning from carried hand light into stationary fighting light when ready to fight
        if needs_light && (hands_lantern || hands_torch) && !in_mobile_pull {
            if stationary_safe {
                if let Some(wv) = best_weapon_verb() {
                    return PolicyAction::new(0, wv);
                }
            } else if nearest_light_d < 9.5 && nearest_light_r >= 2.0 {
                let d = pick_safe_dir(nearest_light_rx, nearest_light_rz, true, 0.45, true);
                return PolicyAction::new(d, VerbAction::None);
            } else if hands_lantern && verb_mask[VerbAction::DropLantern as usize] {
                return PolicyAction::new(0, VerbAction::DropLantern);
            } else if hands_torch
                && self.torch_toss_debounce == 0
                && verb_mask[VerbAction::TossTorch as usize]
                && nearest_awake_dist >= 2.5
            {
                self.torch_toss_debounce = 15;
                return PolicyAction::new(0, VerbAction::TossTorch);
            }
        }
        if (hands_lantern || hands_torch) && stationary_safe && !in_mobile_pull {
            if let Some(wv) = best_weapon_verb() {
                return PolicyAction::new(0, wv);
            }
        }

        // Recover ground torch after finishing a night kill before leaving the worksite!
        if needs_light
            && has_interactable_torch
            && self.seen_beefalo_pair
            && total_beefalo == 0
            && obs[41] <= 0.01
            && verb_mask[VerbAction::PickupTorch as usize]
        {
            return PolicyAction::new(0, VerbAction::PickupTorch);
        }

        // 6. Pan Flute crowd control (`>= 3` threats or overwhelming escape, when safe enough to finish F30!)
        if verb_mask[VerbAction::PlayPanflute as usize]
            && ((is_evade && threatening_near >= 2 && nearest_awake_dist >= 4.0)
                || (threatening_near >= 3 && nearest_awake_dist >= 4.0))
        {
            return PolicyAction::new(0, VerbAction::PlayPanflute);
        }

        // 7. Emergency heal when HP low & safe
        if hp < 0.55 && verb_mask[VerbAction::EatHealQuick as usize] {
            let too_close = mobs[..mob_cnt]
                .iter()
                .any(|m| !m.sleeping && m.dist < 4.5 && (m.anim == UnifiedAnim::Windup as u8 || m.anim == UnifiedAnim::AttackActive as u8));
            if !too_close {
                return PolicyAction::new(0, VerbAction::EatHealQuick);
            }
        }
        if hp < 0.42 && verb_mask[VerbAction::EatHealMeat as usize] {
            let too_close = mobs[..mob_cnt].iter().any(|m| !m.sleeping && m.dist < 6.0);
            if !too_close {
                return PolicyAction::new(0, VerbAction::EatHealMeat);
            }
        }

        // 8. `EVADE_AND_ESCAPE` mode: disengage cleanly along `flee_bearing`!
        if is_evade {
            let mut fx = if has_flee { flee_dx * 2.2 } else { 0.0 };
            let mut fz = if has_flee { flee_dz * 2.2 } else { 0.0 };
            for m in &mobs[..mob_cnt] {
                if m.sleeping || m.dist > 16.0 {
                    continue;
                }
                let d = m.dist.max(0.2);
                let w = 1.6 / d;
                fx -= (m.rx / d) * w;
                fz -= (m.rz / d) * w;
            }
            if fx.hypot(fz) < 0.05 {
                fx = 1.0;
            }
            return PolicyAction::new(pick_safe_dir(fx, fz, true, 0.75, false), VerbAction::None);
        }

        // 9. Recover dropped gear if close and not immediately threatened
        if has_interactable_gear && verb_mask[VerbAction::PickupGroundGear as usize] {
            let threat_imminent = mobs[..mob_cnt]
                .iter()
                .any(|m| !m.sleeping && m.dist < 4.5 && (m.anim == UnifiedAnim::Windup as u8 || m.anim == UnifiedAnim::AttackActive as u8));
            if !threat_imminent {
                return PolicyAction::new(0, VerbAction::PickupGroundGear);
            }
        }

        // 10. Dedicated Beefalo Pair Herd-Split Controller (`s2_beefalo_pair_day` & `s2_beefalo_pair_dusk_night`)
        if self.seen_beefalo_pair {
            // (a) Dual pursuit: lead BOTH smoothly along open space; keep closer beefalo within ~3.8u
            // so the front beefalo swings & resets its 6.0s timer while the trailing beefalo drops!
            if chasing_beefalo >= 2 {
                let mut b_near = mobs[chase_beef_idx[0]];
                let mut b_far = mobs[chase_beef_idx[1]];
                if b_far.dist < b_near.dist {
                    std::mem::swap(&mut b_near, &mut b_far);
                }
                let (mut wx, mut wz) = if b_near.dist > 5.0 && b_far.dist > b_near.dist + 2.5 {
                    // Briefly step back toward the closer beefalo so ONLY it swings & renews its 6s timer!
                    (b_near.rx, b_near.rz)
                } else {
                    let cx = 0.65 * b_near.rx + 0.35 * b_far.rx;
                    let cz = 0.65 * b_near.rz + 0.35 * b_far.rz;
                    (-cx, -cz)
                };
                let wlen = wx.hypot(wz);
                if wlen > 0.1 {
                    wx /= wlen;
                    wz /= wlen;
                } else {
                    wx = 1.0;
                    wz = 0.0;
                }
                if self.pull_dx.hypot(self.pull_dz) > 0.1 && b_near.dist <= 5.0 {
                    wx = wx * 0.60 + self.pull_dx * 0.40;
                    wz = wz * 0.60 + self.pull_dz * 0.40;
                }
                let dir = pick_safe_dir(wx, wz, true, 1.35, false);
                if dir > 0 {
                    let (ux, uz) = COMPASS_16[(dir - 1) as usize];
                    self.pull_dx = ux;
                    self.pull_dz = uz;
                }
                if needs_light && !hands_torch && !hands_lantern {
                    if verb_mask[VerbAction::EquipLantern as usize] {
                        return PolicyAction::new(dir, VerbAction::EquipLantern);
                    }
                    if verb_mask[VerbAction::EquipTorch as usize] {
                        return PolicyAction::new(dir, VerbAction::EquipTorch);
                    }
                }
                return PolicyAction::new(dir, VerbAction::None);
            }
            // (b) One beefalo visibly dropped pursuit — bait & lead the lone chaser past `> 33u`!
            if chasing_beefalo == 1 && !beefalo_split_safe {
                let ch = mobs[chase_beef_idx[0]];
                let a_len = herd_away_x.hypot(herd_away_z).max(0.1);
                let ax = herd_away_x / a_len;
                let az = herd_away_z / a_len;
                let (wx, wz) = if ch.dist > 4.6 {
                    (ch.rx, ch.rz)
                } else if ch.anim == UnifiedAnim::Windup as u8
                    || (ch.anim == UnifiedAnim::AttackActive as u8 && ch.st_el < 0.36)
                {
                    (ax - (ch.rx / ch.dist.max(0.1)) * 0.55, az - (ch.rz / ch.dist.max(0.1)) * 0.55)
                } else {
                    (ax, az)
                };
                let dir = pick_safe_dir(wx, wz, true, 1.15, false);
                if dir > 0 {
                    let (ux, uz) = COMPASS_16[(dir - 1) as usize];
                    self.pull_dx = ux;
                    self.pull_dz = uz;
                }
                if needs_light && !hands_torch && !hands_lantern {
                    if verb_mask[VerbAction::EquipLantern as usize] {
                        return PolicyAction::new(dir, VerbAction::EquipLantern);
                    }
                    if verb_mask[VerbAction::EquipTorch as usize] {
                        return PolicyAction::new(dir, VerbAction::EquipTorch);
                    }
                }
                return PolicyAction::new(dir, VerbAction::None);
            }
            // (c) Both idle while dark: walk up holding Torch, swap Axe right at `<= 3.2u`, poke 1x!
            if total_beefalo >= 2 && chasing_beefalo == 0 && needs_light {
                // Find nearer beefalo
                let mut near_i = 0usize;
                let mut near_d = f32::INFINITY;
                for i in 0..mob_cnt {
                    if mobs[i].sp == SpeciesId::Beefalo && mobs[i].dist < near_d {
                        near_d = mobs[i].dist;
                        near_i = i;
                    }
                }
                let nb = mobs[near_i];
                if nb.dist > 3.2 {
                    let dir = pick_safe_dir(nb.rx, nb.rz, true, 0.7, false);
                    if !hands_torch && !hands_lantern && verb_mask[VerbAction::EquipTorch as usize] {
                        return PolicyAction::new(dir, VerbAction::EquipTorch);
                    }
                    return PolicyAction::new(dir, VerbAction::None);
                } else if (hands_torch || hands_lantern) && best_weapon_verb().is_some() {
                    return PolicyAction::new(0, best_weapon_verb().unwrap());
                } else if verb_mask[UTILITY_VERBS + nb.slot] {
                    return PolicyAction::new(0, VerbAction::attack_slot(nb.slot));
                }
            }
            // (d) Killed #1 and #2 is outside `32u` vision — recover/craft torch if dark, then walk back!
            if total_beefalo == 0 && self.has_partner_mem {
                if needs_light && !hands_torch && !hands_lantern {
                    if verb_mask[VerbAction::EquipLantern as usize] {
                        return PolicyAction::new(0, VerbAction::EquipLantern);
                    }
                    if verb_mask[VerbAction::EquipTorch as usize] {
                        return PolicyAction::new(0, VerbAction::EquipTorch);
                    }
                    if verb_mask[VerbAction::CraftTorch as usize] {
                        return PolicyAction::new(0, VerbAction::CraftTorch);
                    }
                }
                let rx = self.herd_partner_x - self.pos_x;
                let rz = self.herd_partner_z - self.pos_z;
                let dir = pick_safe_dir(rx, rz, true, 0.85, false);
                return PolicyAction::new(dir, VerbAction::None);
            }
        }

        // 11. Dedicated Depthworm Controller (`s1_worm`, `s3_depthworm_wave_2`, `s3_depthworm_wave_4`!)
        if worm_count >= 1 && non_worm_count == 0 {
            let mut ex = 0.0f32;
            let mut ez = 0.0f32;
            let mut any_emerging_close = false;
            let mut best_punish: Option<usize> = None;
            let mut best_punish_d = f32::INFINITY;
            let mut nearest_burrowed: Option<usize> = None;
            let mut nearest_burrowed_d = f32::INFINITY;

            for i in 0..mob_cnt {
                let m = mobs[i];
                if m.anim == UnifiedAnim::AttackActive as u8 && m.st_el < 0.86 {
                    if m.dist < 5.0 {
                        let d = m.dist.max(0.1);
                        ex -= (m.rx / d) * (5.4 - m.dist);
                        ez -= (m.rz / d) * (5.4 - m.dist);
                        any_emerging_close = true;
                    }
                } else if m.can_atk
                    && verb_mask[UTILITY_VERBS + m.slot]
                    && ((m.anim == UnifiedAnim::AttackActive as u8 && m.st_el >= 0.85 && m.st_el < 1.95)
                        || (m.anim == UnifiedAnim::Recovery as u8 && m.st_el < 0.65))
                {
                    if m.dist < best_punish_d {
                        best_punish_d = m.dist;
                        best_punish = Some(i);
                    }
                } else if m.anim == UnifiedAnim::BurrowOrTeleport as u8 && m.dist < nearest_burrowed_d {
                    nearest_burrowed_d = m.dist;
                    nearest_burrowed = Some(i);
                }
            }
            if any_emerging_close {
                let (tx, tz) = light_tether(ex, ez);
                return PolicyAction::new(pick_safe_dir(tx, tz, true, 1.05, true), VerbAction::None);
            }
            if swing_active && swing_el < 0.25 {
                return PolicyAction::HOLD;
            }
            if let Some(pi) = best_punish {
                let m = mobs[pi];
                if m.dist <= 3.0 {
                    return PolicyAction::new(0, VerbAction::attack_slot(m.slot));
                }
                if m.dist <= 7.5 {
                    return PolicyAction::new(
                        pick_safe_dir(m.rx, m.rz, true, 0.5, true),
                        VerbAction::attack_slot(m.slot),
                    );
                }
            }
            // Orbit closely (`2.6..3.4u`) around NEAREST burrowed worm at 6 u/s to trigger rapid emerge & whiff!
            if let Some(bi) = nearest_burrowed {
                let m = mobs[bi];
                let cd = m.dist.max(0.1);
                let ux = m.rx / cd;
                let uz = m.rz / cd;
                let tx = -uz * self.orbit_sign;
                let tz = ux * self.orbit_sign;
                let probe_d = pick_safe_dir(tx, tz, true, 0.5, false);
                if probe_d > 0 && ray_clr[(probe_d - 1) as usize] < 0.22 {
                    self.orbit_sign = -self.orbit_sign;
                }
                let radial = if cd < 2.6 {
                    -0.55
                } else if cd > 3.6 {
                    0.85
                } else {
                    0.15
                };
                let wx = ux * radial + (-uz * self.orbit_sign) * 0.85;
                let wz = uz * radial + (ux * self.orbit_sign) * 0.85;
                let (lx, lz) = light_tether(wx, wz);
                return PolicyAction::new(pick_safe_dir(lx, lz, true, 1.0, true), VerbAction::None);
            }
        }

        // 12. Operator Rook Collateral & Room Rule (when Rook is pawing/charging with allies present!)
        if let Some(ri) = rook_charging_idx {
            if threatening_near >= 2 {
                let rm = mobs[ri];
                let d = rm.dist.max(0.1);
                let lx = -rm.rz / d;
                let lz = rm.rx / d;
                let dp = pick_safe_dir(lx - (rm.rx / d) * 0.45, lz - (rm.rz / d) * 0.45, true, 1.0, false);
                let dn = pick_safe_dir(-lx - (rm.rx / d) * 0.45, -lz - (rm.rz / d) * 0.45, true, 1.0, false);
                let cp = if dp > 0 { ray_clr[(dp - 1) as usize] } else { 0.0 };
                let cn = if dn > 0 { ray_clr[(dn - 1) as usize] } else { 0.0 };
                return PolicyAction::new(if cp >= cn { dp } else { dn }, VerbAction::None);
            }
        }
        // When Rook is pawing (`Windup`) alongside Bishop/Knight, kite behind Bishop/Knight to bait 90-dmg friendly fire!
        if let Some(ri) = rook_pawing_idx {
            if threatening_near >= 2 {
                let rm = mobs[ri];
                if let Some(bi) = bishop_idx {
                    let bm = mobs[bi];
                    // Vector from Rook through Bishop -> place Wilson on the far side of Bishop!
                    let rbx = bm.rx - rm.rx;
                    let rbz = bm.rz - rm.rz;
                    let rbd = rbx.hypot(rbz).max(0.1);
                    let want_x = bm.rx + (rbx / rbd) * 5.0;
                    let want_z = bm.rz + (rbz / rbd) * 5.0;
                    if want_x.hypot(want_z) > 1.2 {
                        return PolicyAction::new(pick_safe_dir(want_x, want_z, true, 0.9, false), VerbAction::None);
                    }
                }
                let d = rm.dist.max(0.1);
                return PolicyAction::new(
                    pick_safe_dir(-rm.rz / d - (rm.rx / d) * 0.4, rm.rx / d - (rm.rz / d) * 0.4, true, 1.0, false),
                    VerbAction::None,
                );
            }
        }

        // 13. Select primary target with clean tactical priority!
        let mut chosen_idx: Option<usize> = None;
        let mut best_prio = i32::MIN;
        for i in 0..mob_cnt {
            let m = mobs[i];
            if !m.can_atk || !verb_mask[UTILITY_VERBS + m.slot] {
                continue;
            }
            if has_explicit_targets && !m.is_goal && !m.tgt_p {
                continue;
            }
            if m.anim == UnifiedAnim::ShellHide as u8 {
                continue;
            }
            let mut prio = -(m.dist * 10.0) as i32;
            if m.is_goal {
                prio += 200;
            }
            if !m.sleeping {
                prio += 500;
            }
            match m.sp {
                SpeciesId::Bishop | SpeciesId::BishopNightmare => prio += 220,
                SpeciesId::Knight | SpeciesId::KnightNightmare => prio += 80,
                SpeciesId::Rook | SpeciesId::RookNightmare => prio -= 100,
                SpeciesId::SpiderSpitter => prio += 90,
                SpeciesId::SpiderWarrior | SpeciesId::SpiderDropper => prio += 50,
                _ => {}
            }
            if prio > best_prio {
                best_prio = prio;
                chosen_idx = Some(i);
            }
        }

        // 14. Active mob windup dodge + strict RISING-EDGE punish window detection!
        let mut evade_x = 0.0f32;
        let mut evade_z = 0.0f32;
        let mut must_dodge_mob = false;
        let mut flank_mob_closing = false;
        let mut flank_x = 0.0f32;
        let mut flank_z = 0.0f32;

        for i in 0..mob_cnt {
            let m = mobs[i];
            if m.sleeping {
                continue;
            }
            let imp_s = Self::attack_active_impact_s(m.sp);
            let in_danger_windup = m.anim == UnifiedAnim::Windup as u8
                || (m.anim == UnifiedAnim::AttackActive as u8 && m.st_el < imp_s);
            let is_post_impact = m.anim == UnifiedAnim::AttackActive as u8 && m.st_el >= imp_s;
            let is_recovery = m.anim == UnifiedAnim::Recovery as u8;

            // Strict RISING-EDGE punish opener on `chosen_idx` (NEVER re-armed by `HitFlinch`!)
            if Some(i) == chosen_idx {
                let same_sp = self.prev_target_sp == m.sp as u8;
                let rising_punish = (same_sp && self.prev_target_in_windup_or_pre && !in_danger_windup)
                    || (is_post_impact && (!same_sp || self.prev_target_in_windup_or_pre))
                    || (is_recovery && m.st_el < 0.25 && self.punish_steps == 0)
                    || (matches!(m.sp, SpeciesId::Bishop | SpeciesId::BishopNightmare) && bishop_blast_rising);
                if rising_punish {
                    let (p_steps, p_swings) = Self::punish_budget(m.sp);
                    self.punish_steps = p_steps;
                    self.punish_swings_left = p_swings;
                    self.punish_sp = m.sp as u8;
                    self.bait_retreat_steps = 0;
                }
                self.prev_target_sp = m.sp as u8;
                self.prev_target_in_windup_or_pre = in_danger_windup;
            }

            // Pure 1v1 stunlockable species (`spider`, `bee`, `killerbee`) need zero dodging!
            if matches!(m.sp, SpeciesId::Spider | SpeciesId::Bee | SpeciesId::Killerbee)
                && threatening_near <= 1
            {
                continue;
            }
            // Don't panic-dodge Bishop `Windup` (reticle dodge in section 3 handles it cleanly!)
            if matches!(m.sp, SpeciesId::Bishop | SpeciesId::BishopNightmare) {
                continue;
            }

            // Clockwork/group anti-sandwich rule: only step back when a non-chosen Knight/Rook is very close (`< 3.3u`)!
            if Some(i) != chosen_idx
                && threatening_near >= 2
                && m.dist < 3.3
                && m.fdot > 0.25
                && m.anim != UnifiedAnim::Recovery as u8
                && matches!(
                    m.sp,
                    SpeciesId::Knight
                        | SpeciesId::KnightNightmare
                        | SpeciesId::Rook
                        | SpeciesId::RookNightmare
                        | SpeciesId::Terrorbeak
                        | SpeciesId::Nightmarebeak
                        | SpeciesId::RuinsNightmare
                )
            {
                let d = m.dist.max(0.1);
                flank_x -= m.rx / d;
                flank_z -= m.rz / d;
                flank_mob_closing = true;
            }

            let danger_r = match m.sp {
                SpeciesId::Frog => 3.75, // Stop right outside 3.5u tongue so Wilson punishes immediately before 1.0s CD!
                SpeciesId::RuinsNightmare => 4.8,
                SpeciesId::SpiderWarrior | SpeciesId::SpiderDropper => 7.2,
                SpeciesId::SpiderSpitter => 12.5,
                SpeciesId::Slurper => 8.0,
                SpeciesId::Rook | SpeciesId::RookNightmare => 10.0,
                SpeciesId::Worm => 4.8,
                SpeciesId::Tallbird => 4.1, // Stay tight (~4.1u) so we land 2 hits inside 64f taunt!
                _ => 4.3,
            };
            if in_danger_windup && m.dist < danger_r {
                let d = m.dist.max(0.1);
                let (wx, wz) = if Self::is_linear_lunger_or_ranged(m.sp) {
                    let lx = -m.rz / d;
                    let lz = m.rx / d;
                    let dp = pick_safe_dir(lx - (m.rx / d) * 0.25, lz - (m.rz / d) * 0.25, true, 0.75, false);
                    let dn = pick_safe_dir(-lx - (m.rx / d) * 0.25, -lz - (m.rz / d) * 0.25, true, 0.75, false);
                    let cp = if dp > 0 { ray_clr[(dp - 1) as usize] } else { 0.0 };
                    let cn = if dn > 0 { ray_clr[(dn - 1) as usize] } else { 0.0 };
                    if cp >= cn {
                        (lx - (m.rx / d) * 0.25, lz - (m.rz / d) * 0.25)
                    } else {
                        (-lx - (m.rx / d) * 0.25, -lz - (m.rz / d) * 0.25)
                    }
                } else {
                    // Pure radial retreat exits 180° melee arcs & 3.5u/4.0u hit ranges FASTEST!
                    (-m.rx / d, -m.rz / d)
                };
                evade_x += wx * 2.5;
                evade_z += wz * 2.5;
                must_dodge_mob = true;
            }
        }

        if must_dodge_mob {
            self.punish_steps = 0;
            self.punish_swings_left = 0;
            self.bait_retreat_steps = 0;
            let (tx, tz) = light_tether(evade_x, evade_z);
            return PolicyAction::new(pick_safe_dir(tx, tz, true, 0.85, true), VerbAction::None);
        }

        // 15. Do NOT abort our own F1..F7 swing (unless urgent/mob dodge already fired above)!
        if swing_active && swing_el < 0.25 {
            return PolicyAction::HOLD;
        }

        // Anti-sandwich step-back if a flanking Knight/Rook is right on our tail while targeting Bishop!
        if flank_mob_closing {
            let (tx, tz) = light_tether(flank_x, flank_z);
            return PolicyAction::new(pick_safe_dir(tx, tz, true, 0.9, true), VerbAction::None);
        }

        // 16. Execute clean Touch-and-Go Bait & Rising-Edge Punish on `chosen_idx`!
        if let Some(ci) = chosen_idx {
            let m = mobs[ci];
            // If mob is actively FLEEING away from Wilson (`fdot < -0.15` while moving — e.g. panicked `<33%` bunnyman
            // or cooldown-kiting knight/merm/pigman/snurtle!), NEVER bait-retreat — chase & hit directly!
            let mob_fleeing = m.anim == UnifiedAnim::Move as u8 && m.fdot < -0.15;
            let bait_required = Self::needs_bait_and_punish(m.sp) && !m.sleeping && !mob_fleeing;
            let needs_initial_poke = !m.tgt_p && !m.hostile;
            let in_punish = !bait_required
                || needs_initial_poke
                || (self.punish_steps > 0 && self.punish_swings_left > 0 && self.punish_sp == m.sp as u8);

            // Post-F8 animation-cancel immediate radial disengage right after our punish swing quota finishes!
            if bait_required && !needs_initial_poke && self.punish_swings_left == 0 && swing_el >= 0.25 {
                self.punish_steps = 0;
                let d = m.dist.max(0.1);
                let (wx, wz) = (-m.rx / d, -m.rz / d);
                self.bait_retreat_steps = 4;
                self.bait_retreat_dx = wx;
                self.bait_retreat_dz = wz;
                let (tx, tz) = light_tether(wx, wz);
                return PolicyAction::new(pick_safe_dir(tx, tz, true, 0.9, true), VerbAction::None);
            }

            if in_punish {
                let melee_r = if m.sp == SpeciesId::RuinsNightmare { 4.2 } else { 3.0 };
                if m.dist <= melee_r {
                    return PolicyAction::new(0, VerbAction::attack_slot(m.slot));
                }
                if m.dist <= 16.0 {
                    return PolicyAction::new(
                        pick_safe_dir(m.rx, m.rz, true, 0.5, true),
                        VerbAction::attack_slot(m.slot),
                    );
                }
                return PolicyAction::new(pick_safe_dir(m.rx, m.rz, true, 0.7, true), VerbAction::None);
            } else {
                // Continue decisive touch-and-go retreat if currently pulling back from a bait touch!
                let safe_pull_d = match m.sp {
                    SpeciesId::RuinsNightmare => 4.8,
                    SpeciesId::Tallbird => 4.0,
                    SpeciesId::Werepig | SpeciesId::Frankenpig => 4.4,
                    _ => 4.5,
                };
                if self.bait_retreat_steps > 0 && m.dist < safe_pull_d {
                    let (tx, tz) = light_tether(self.bait_retreat_dx, self.bait_retreat_dz);
                    return PolicyAction::new(pick_safe_dir(tx, tz, true, 0.9, true), VerbAction::None);
                }
                self.bait_retreat_steps = 0;

                // SpiderSpitter special bait: ALWAYS strafe perpendicular at `4.5..9u` until it shoots & enters taunt!
                if m.sp == SpeciesId::SpiderSpitter {
                    let d = m.dist.max(0.1);
                    let lx = -m.rz / d * self.orbit_sign;
                    let lz = m.rx / d * self.orbit_sign;
                    let rad_in = if m.dist > 8.5 { 0.7 } else if m.dist < 4.5 { -0.4 } else { 0.1 };
                    let wx = lx + (m.rx / d) * rad_in;
                    let wz = lz + (m.rz / d) * rad_in;
                    return PolicyAction::new(pick_safe_dir(wx, wz, true, 0.8, true), VerbAction::None);
                }

                // TOUCH-AND-GO BAIT: approach to outer edge of attack trigger, then IMMEDIATELY pull radially out
                // BEFORE `185ms` RTT `Windup` arrives so F12..F16 hits whiff cleanly with 0 hits taken!
                let bait_touch_r = match m.sp {
                    SpeciesId::RuinsNightmare => 3.90,
                    SpeciesId::SpiderWarrior | SpeciesId::SpiderDropper => 5.5,
                    SpeciesId::Slurper => 6.6,
                    SpeciesId::Slurtle => 2.90,
                    SpeciesId::Knight | SpeciesId::KnightNightmare => 2.95,
                    SpeciesId::Frankenpig => 2.95,
                    _ => 3.40,
                };
                if m.dist > bait_touch_r {
                    return PolicyAction::new(pick_safe_dir(m.rx, m.rz, true, 0.65, true), VerbAction::None);
                } else {
                    let d = m.dist.max(0.1);
                    let (wx, wz) = if Self::is_linear_lunger_or_ranged(m.sp) {
                        (-m.rz / d * self.orbit_sign - (m.rx / d) * 0.45, m.rx / d * self.orbit_sign - (m.rz / d) * 0.45)
                    } else {
                        // Add a slight tangent component (`0.35`) when backing near walls so Wilson arcs around the arena
                        // instead of backing straight into a corner!
                        (-m.rx / d + (-m.rz / d) * 0.35 * self.orbit_sign, -m.rz / d + (m.rx / d) * 0.35 * self.orbit_sign)
                    };
                    self.bait_retreat_steps = match m.sp {
                        SpeciesId::Tallbird => 2,
                        SpeciesId::RuinsNightmare => 4,
                        _ => 3,
                    };
                    self.bait_retreat_dx = wx;
                    self.bait_retreat_dz = wz;
                    let (tx, tz) = light_tether(wx, wz);
                    return PolicyAction::new(pick_safe_dir(tx, tz, true, 0.9, true), VerbAction::None);
                }
            }
        }

        // 17. No currently attackable mob (shelled snurtle/slurtle/hider, underground mole):
        if mob_cnt > 0 {
            let m = mobs[0];
            if m.anim == UnifiedAnim::ShellHide as u8 {
                let want_d = if m.sp == SpeciesId::Snurtle { 2.2 } else { 3.8 };
                if m.dist < want_d - 0.5 {
                    return PolicyAction::new(pick_safe_dir(-m.rx, -m.rz, true, 0.7, true), VerbAction::None);
                } else if m.dist > want_d + 0.6 {
                    return PolicyAction::new(pick_safe_dir(m.rx, m.rz, true, 0.7, true), VerbAction::None);
                }
                return PolicyAction::HOLD;
            }
            if m.dist > 2.5 {
                return PolicyAction::new(pick_safe_dir(m.rx, m.rz, true, 0.7, true), VerbAction::None);
            }
        }

        PolicyAction::HOLD
    }
}
