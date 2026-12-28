//! Clean 100% client-visible scripted baseline policy (`combat_v2`) for Truth Gate Reachability
//! (Invariant 1), BC kickstart on sparse multi-step exploration cliffs, and apples-to-apples
//! Behavior Runner benchmarking.
//!
//! Reads ONLY `(obs[965], move_mask[17], verb_mask[44])` — NEVER touches hidden server state!

use crate::config::*;
use crate::latency::{PolicyAction, VerbAction, COMPASS_16};

#[derive(Clone, Copy, Debug)]
struct MobView {
    slot: usize,
    sp: SpeciesId,
    rx: f32,
    rz: f32,
    vx: f32,
    vz: f32,
    fcos: f32,
    fsin: f32,
    dist: f32,
    fdot: f32,
    anim: u8,
    st_el: f32,
    #[allow(dead_code)]
    secs_since_last_atk: f32,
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
    returning_to_last_beefalo: bool,
    herd_partner_x: f32,
    herd_partner_z: f32,
    has_partner_mem: bool,
    /// Smoothed pull heading to prevent boundary oscillation.
    pull_dx: f32,
    pull_dz: f32,
    /// `rev 15`: Focus-target world-coord lock for `s2_beefalo_pair_*` (100% client-visible).
    beef_a_wx: f32,
    beef_a_wz: f32,
    beef_b_wx: f32,
    beef_b_wz: f32,
    beef_id_init: bool,
    /// Rising-edge punish window tracking (30 Hz ticks; opened ONLY when a mob finishes an attack, never on HitFlinch!).
    punish_ticks: u32,
    punish_swings_left: u32,
    punish_sp: u8,
    prev_target_sp: u8,
    prev_target_in_windup_or_pre: bool,
    prev_bishop_blast: bool,
    prev_swing_hit_counted: bool,
    /// Short decisive touch-and-go bait retreat timer (30 Hz ticks; prevents hovering inside attack range!).
    bait_retreat_ticks: u32,
    bait_retreat_dx: f32,
    bait_retreat_dz: f32,
    /// Debounce after `TossTorch` (30 Hz ticks) so Wilson doesn't double-toss while the first torch is airborne.
    torch_toss_debounce_ticks: u32,
    /// Orbit direction sign (`+1` or `-1`) flipped if wall-blocked.
    orbit_sign: f32,
    /// Policy step cadence in 30 Hz simulation ticks (`3` = 10 Hz default, `2` = 15 Hz native Lua).
    ticks_per_step: u32,
    /// Nominal client-server RTT in seconds used for bait-touch closing-speed lead (`0.185` = 10 Hz HTTP default).
    nominal_rtt_s: f32,
}

impl ScriptedBaseline {
    pub fn new() -> Self {
        Self {
            orbit_sign: 1.0,
            ticks_per_step: TICKS_PER_ACTION,
            nominal_rtt_s: 0.185,
            ..Self::default()
        }
    }

    /// Create a baseline synced to the active policy cadence (`ticks_per_step`) and nominal RTT (`rtt_mean_ms`).
    /// Preserves bit-identical `rev 11` defaults for `10 Hz` (`ticks_per_step = 3`, `160..=230 ms` RTT).
    pub fn with_timing(ticks_per_step: u32, rtt_mean_ms: f32) -> Self {
        let mut s = Self::new();
        s.set_timing(ticks_per_step, rtt_mean_ms);
        s
    }

    pub fn set_timing(&mut self, ticks_per_step: u32, rtt_mean_ms: f32) {
        let tps = ticks_per_step.clamp(1, 6);
        self.ticks_per_step = tps;
        self.nominal_rtt_s = if tps == TICKS_PER_ACTION && (160.0..=230.0).contains(&rtt_mean_ms) {
            0.185
        } else {
            (rtt_mean_ms / 1000.0).clamp(0.0, 0.50)
        };
    }

    /// Exact client-visible local `AttackActive` impact time (seconds) before the mob's strike lands.
    #[inline]
    fn attack_active_impact_s(sp: SpeciesId) -> f32 {
        match sp {
            SpeciesId::Rook | SpeciesId::RookNightmare => 2.50, // NEVER run into a charging Rook; punish ONLY in Recovery!
            SpeciesId::SpiderSpitter => 0.85, // Wait for F21 spit launch + short flight, then rush 31f taunt!
            SpeciesId::Worm => 0.85,
            SpeciesId::Slurper => 1.02,
            SpeciesId::SpiderWarrior | SpeciesId::SpiderDropper => 0.65,
            SpeciesId::Spider | SpeciesId::SpiderHider => 0.72,
            SpeciesId::MonkeyNormal | SpeciesId::MonkeyNightmare => 0.58,
            SpeciesId::Knight | SpeciesId::KnightNightmare => 0.48,
            SpeciesId::Bunnyman | SpeciesId::BunnymanBeardlord | SpeciesId::Pigman | SpeciesId::Merm => 0.45,
            SpeciesId::LightningGoat | SpeciesId::LightningGoatCharged => 0.42, // F12 impact (0.40s) of 30f `atk`
            SpeciesId::Otter => 0.50, // F15 impact (0.50s) of 24f `bite` (also covers F10 steal!)
            SpeciesId::Bee | SpeciesId::Killerbee => 0.50, // F15 impact (0.50s) of 27f `atk`
            SpeciesId::Slurtle => 0.32,
            SpeciesId::Bat => 0.35,
            // Species with separate `Windup` reset `st_el` on entering `AttackActive`:
            SpeciesId::Beefalo | SpeciesId::Terrorbeak | SpeciesId::Nightmarebeak | SpeciesId::RuinsNightmare => 0.35,
            SpeciesId::Frog | SpeciesId::CrawlingHorror | SpeciesId::CrawlingNightmare => 0.28,
            SpeciesId::Tallbird | SpeciesId::Hound | SpeciesId::Firehound | SpeciesId::Icehound | SpeciesId::Werepig => 0.14,
            SpeciesId::Frankenpig => 0.05, // Impact is F1 (0.033s) of AttackActive -> enter punish 3f earlier!
            _ => 0.45,
        }
    }

    /// Safe punish budget `(steps_at_10hz, max_swings)` tuned for Lag-Comp-OFF RTT (`<= 1.0h` 1v1!).
    /// At `15 Hz` (`ticks_per_step <= 2`), `Tallbird` (`F14..F60 = 1.533s` CD + `16f` flinch) cleanly
    /// lands `2` crisp swings without letting Tallbird pursue!
    #[inline]
    fn punish_budget(&self, sp: SpeciesId, in_recovery: bool, is_insulated: bool) -> (u32, u32) {
        match sp {
            SpeciesId::Beefalo => (24, 5),
            SpeciesId::Otter => (22, 4), // 4.0s CD (96t punish window) -> 4 crisp swings/cycle!
            SpeciesId::Slurtle => (14, 3),
            SpeciesId::Slurper => (18, 4),
            SpeciesId::SpiderWarrior | SpeciesId::SpiderDropper => (15, 3),
            SpeciesId::SpiderSpitter => (14, 3),
            SpeciesId::Bishop | SpeciesId::BishopNightmare => (26, 6),
            SpeciesId::Rook | SpeciesId::RookNightmare => (20, 4), // 3.0s CD + skid/collide -> 4 clean hits!
            SpeciesId::Tallbird => {
                if in_recovery {
                    (12, 2)
                } else if self.ticks_per_step <= 2 {
                    (11, 2) // `rev 12`: reliable 2-hit 15 Hz kiting (guarded by `punish_ticks >= 16` late-cancel!)
                } else {
                    (7, 1)
                }
            }
            // `rev 12` / `rev 13`: Uninsulated `LightningGoatCharged` melee thorns applies `20t` stun ->
            // cap at `(10, 1)`; when `is_insulated == true` (`eyebrellahat`/`raincoat`), ZERO thorns stun ->
            // full 2-hit `(12, 2)` kiting identical to Normal Volt Goat!
            SpeciesId::LightningGoat => (12, 2),
            SpeciesId::LightningGoatCharged => if is_insulated { (12, 2) } else { (10, 1) },
            SpeciesId::Knight | SpeciesId::KnightNightmare => (9, 2), // `rev 7`: 2.0s super-armor RunAway -> 1-2 crisp hits!
            SpeciesId::Werepig => if self.ticks_per_step <= 2 { (12, 2) } else { (10, 2) },
            SpeciesId::Frankenpig => if self.ticks_per_step <= 2 { (12, 2) } else { (11, 2) },
            SpeciesId::Pigman => (9, 1),
            SpeciesId::Merm => (8, 1),
            SpeciesId::Hound | SpeciesId::Firehound | SpeciesId::Icehound => (8, 1),
            SpeciesId::Bunnyman | SpeciesId::BunnymanBeardlord => (8, 1),
            SpeciesId::Worm => (11, 2),
            SpeciesId::CrawlingHorror
            | SpeciesId::CrawlingNightmare
            | SpeciesId::Terrorbeak
            | SpeciesId::Nightmarebeak
            | SpeciesId::RuinsNightmare
            | SpeciesId::Frog
            | SpeciesId::MonkeyNightmare => (7, 1),
            _ => (9, 1),
        }
    }

    /// True if `sp` requires touch-and-go pre-retreat bait instead of waiting to see Windup over RTT.
    /// (Slow-hopping `Frog` has a huge 25f = 0.83s windup, so reactive dodge gives 10/10 at 0 hits without stalling!)
    #[inline]
    fn needs_bait_and_punish(sp: SpeciesId) -> bool {
        matches!(
            sp,
            SpeciesId::Tallbird
                | SpeciesId::Beefalo
                | SpeciesId::LightningGoat
                | SpeciesId::LightningGoatCharged
                | SpeciesId::Otter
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
                | SpeciesId::Rook
                | SpeciesId::RookNightmare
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

    /// Choose a strictly legal `(move_17, verb_44)` action from `obs[965]` and masks.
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
        if self.ticks_per_step == 0 {
            self.ticks_per_step = TICKS_PER_ACTION;
            self.nominal_rtt_s = 0.185;
        }
        let tps = self.ticks_per_step.clamp(1, 6);
        let step_dt = if tps == TICKS_PER_ACTION {
            ACTION_DT
        } else {
            (tps as f32) * DT
        };
        if !move_mask[0] && !verb_mask[0] {
            return PolicyAction::HOLD;
        }

        // Integrate Wilson's client-visible velocity (`obs[3..5]`) for dead-reckoning & RTT closing lead.
        let pvx = obs[3] * 8.0;
        let pvz = obs[4] * 8.0;
        self.pos_x += pvx * step_dt;
        self.pos_z += pvz * step_dt;

        self.torch_toss_debounce_ticks = self.torch_toss_debounce_ticks.saturating_sub(tps);
        self.punish_ticks = self.punish_ticks.saturating_sub(tps);
        self.bait_retreat_ticks = self.bait_retreat_ticks.saturating_sub(tps);

        // `combat_v2` `self_state[69]` offsets (`0..69`)
        let hp = obs[0];
        let is_busy = obs[9] > 0.5;
        let swing_active = obs[10] > 0.5;
        let swing_el = obs[11] * 0.5;
        let is_flinching = obs[12] > 0.5;
        let is_crafting = obs[13] > 0.5;
        let in_light = obs[16] > 0.5;
        let glow_lit = obs[18] > 0.36; // > 21.6s glowberry left (above pinhole cutoff)
        let needs_light = obs[19] > 0.5;
        let dark_secs = obs[20] * 10.0;
        let taking_fire_dmg = obs[21] > 0.5;
        let hands_unarmed = obs[26] > 0.5;
        let hands_melee = obs[27] > 0.5;
        let hands_light = obs[28] > 0.5;
        let hands_speed = obs[29] > 0.5;
        let eq_dmg = obs[30] * 60.0;
        let eq_hits_rem = obs[32] * 50.0;
        let eq_ignites = obs[34] > 0.5;
        let best_stowed_dmg = obs[36] * 60.0;
        let best_stowed_hits = obs[37] * 50.0;
        let backup_melee_norm = obs[39];
        let has_speed_item = obs[40] > 0.5;
        let head_abs = obs[42];
        let head_pct = obs[43];
        let body_abs = obs[44];
        let body_pct = obs[45];
        let spare_head_norm = obs[47];
        let best_spare_head_abs = obs[48];
        let spare_body_norm = obs[49];
        let best_spare_body_abs = obs[50];
        let slurper_head = obs[51] > 0.5;
        let has_lantern_carried = obs[53] > 0.5;
        let torch_cnt_norm = obs[55];
        let quick_heal_norm = obs[58];
        let best_craft_wpn_dmg = obs[67] * 60.0;
        let is_insulated = obs[68] > 0.5;
        let hands_torch = hands_light && eq_ignites;
        let hands_lantern = hands_light && !eq_ignites;

        let is_evade = obs[OFF_GOAL + 3] > 0.5;
        let flee_dx = obs[OFF_GOAL + 4];
        let flee_dz = obs[OFF_GOAL + 5];
        let has_flee = obs[OFF_GOAL + 6] > 0.5;
        let has_explicit_targets = obs[OFF_GOAL + 7] > 0.5;
        let loot_mode_urgent = obs[OFF_GOAL + 13] > 0.5;
        let loot_mode_wanted = obs[OFF_GOAL + 14] > 0.5;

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
            if verb_mask[VerbAction::EquipBestWeapon as usize] {
                Some(VerbAction::EquipBestWeapon)
            } else {
                None
            }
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
            vx: 0.0,
            vz: 0.0,
            fcos: 1.0,
            fsin: 0.0,
            dist: 99.0,
            fdot: 1.0,
            anim: 0,
            st_el: 0.0,
            secs_since_last_atk: 12.0,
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
        let mut clockwork_count = 0usize;
        let mut cw_bishop_idx: Option<usize> = None;
        let mut cw_knight_idx: Option<usize> = None;
        let mut cw_rook_idx: Option<usize> = None;
        let mut rook_pawing_idx: Option<usize> = None;
        let mut non_chess_hostile_idx: Option<usize> = None;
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
            let vx = obs[b + 5] * 18.0;
            let vz = obs[b + 6] * 18.0;
            let fcos = obs[b + 7];
            let fsin = obs[b + 8];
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
            let secs_since_last_atk = obs[b + 32] * 6.0;
            let idx = mob_cnt;
            mobs[idx] = MobView {
                slot,
                sp,
                rx,
                rz,
                vx,
                vz,
                fcos,
                fsin,
                dist,
                fdot,
                anim,
                st_el,
                secs_since_last_atk,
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
            if !sleeping && (tgt_p || hostile) && dist < 14.0 {
                threatening_near += 1;
                threat_cx += rx;
                threat_cz += rz;
                threat_n += 1.0;
                if !sp.is_chess() && non_chess_hostile_idx.is_none() {
                    non_chess_hostile_idx = Some(idx);
                }
            }
            if sp.is_chess() && !sleeping {
                clockwork_count += 1;
                match sp {
                    SpeciesId::Bishop | SpeciesId::BishopNightmare => {
                        if cw_bishop_idx.map_or(true, |oi| dist < mobs[oi].dist) {
                            cw_bishop_idx = Some(idx);
                        }
                    }
                    SpeciesId::Knight | SpeciesId::KnightNightmare => {
                        if cw_knight_idx.map_or(true, |oi| dist < mobs[oi].dist) {
                            cw_knight_idx = Some(idx);
                        }
                    }
                    SpeciesId::Rook | SpeciesId::RookNightmare => {
                        if cw_rook_idx.map_or(true, |oi| dist < mobs[oi].dist) {
                            cw_rook_idx = Some(idx);
                        }
                        if dist < 20.0 && anim == UnifiedAnim::Windup as u8 {
                            rook_pawing_idx = Some(idx);
                        }
                    }
                    _ => {}
                }
            }
        }

        if total_beefalo >= 2 {
            self.seen_beefalo_pair = true;
            self.returning_to_last_beefalo = false;
        }
        // CRITICAL (`43`/`44` fix): once Beefalo #1 dies (`total_beefalo == 0` while `has_partner_mem`),
        // mark `returning_to_last_beefalo = true`; the moment Beefalo #2 re-enters vision (`total_beefalo == 1`),
        // clear `seen_beefalo_pair` so Wilson NEVER tries to herd-split the last beefalo away from its own ghost!
        if self.seen_beefalo_pair && total_beefalo == 0 && self.has_partner_mem {
            self.returning_to_last_beefalo = true;
        } else if self.returning_to_last_beefalo && total_beefalo == 1 {
            self.seen_beefalo_pair = false;
            self.has_partner_mem = false;
            self.returning_to_last_beefalo = false;
        }
        let _ = (idle_beefalo, idle_beef_idx);

        // Keep torch/lantern equipped (NEVER toss!) during escapes or while walking >6.5u in darkness
        // (unless a chasing mob is already running toward our nearby >=4.5u campfire!).
        let base_mobile_pull = is_evade
            || (self.seen_beefalo_pair && total_beefalo == 0 && self.has_partner_mem);

        let nearest_awake_dist = mobs[..mob_cnt]
            .iter()
            .filter(|m| !m.sleeping)
            .map(|m| m.dist)
            .fold(f32::INFINITY, f32::min);
        let any_chasing_awake = mobs[..mob_cnt].iter().any(|m| !m.sleeping && m.tgt_p);

        // 3. Scan visible hazards & `combat_v2` `loot_tokens[8]`!
        let mut dodge_x = 0.0f32;
        let mut dodge_z = 0.0f32;
        let mut bishop_dodge_x = 0.0f32;
        let mut bishop_dodge_z = 0.0f32;
        let mut urgent_bishop_dodge = false;
        let mut urgent_dodge = false;
        let mut has_rook_or_bishop_hazard = false;
        let mut bishop_blast_active = false;
        let mut nearest_blast_d = f32::INFINITY;
        let mut has_interactable_torch = false;
        let mut has_interactable_lantern = false;
        let mut nearest_torch_d = f32::INFINITY;
        let mut nearest_torch_rx = 0.0f32;
        let mut nearest_torch_rz = 0.0f32;
        let mut dropped_lantern_d = f32::INFINITY;
        let mut dropped_lantern_rx = 0.0f32;
        let mut dropped_lantern_rz = 0.0f32;
        let mut nearest_light_d = f32::INFINITY;
        let mut nearest_light_rx = 0.0f32;
        let mut nearest_light_rz = 0.0f32;
        let mut nearest_light_r = 0.0f32;
        let mut inside_stationary_light = false;
        let mut fire_zones = [(0.0f32, 0.0f32, 0.0f32); 8];
        let mut fire_cnt = 0usize;

        // Scan `loot_tokens[8][12]` (`OFF_LOOT..OFF_RAYS`) for urgent/contested gear/meat/pigskin & wanted drops!
        let mut best_urgent_loot: Option<(usize, f32, f32, f32, bool, bool)> = None; // (slot, rx, rz, dist, can_pick, contested)
        let mut best_wanted_loot: Option<(usize, f32, f32, f32, bool)> = None; // (slot, rx, rz, dist, can_pick)
        for j in 0..MAX_LOOT {
            let b = OFF_LOOT + j * LOOT_FEAT_DIM;
            if obs[b] < 0.5 {
                continue;
            }
            let kind = obs[b + 1].round() as u8;
            let rx = obs[b + 2] * 25.0;
            let rz = obs[b + 3] * 25.0;
            let d = obs[b + 4] * 25.0;
            let is_urg = obs[b + 5] > 0.5 || kind == 0;
            let is_want = obs[b + 6] > 0.5;
            let can_pick = obs[b + 7] > 0.5 && verb_mask[LOOT_SLOT_OFFSET + j];
            let contested = obs[b + 8] > 0.5;
            let in_fire = obs[b + 10] > 0.5;
            if in_fire {
                continue;
            }
            if is_urg && (kind == 0 || loot_mode_urgent) {
                let better = match best_urgent_loot {
                    None => true,
                    Some((_, _, _, bd, _, bc)) => (contested && !bc) || (contested == bc && d < bd),
                };
                if better {
                    best_urgent_loot = Some((j, rx, rz, d, can_pick, contested));
                }
            } else if is_want && loot_mode_wanted {
                if best_wanted_loot.map_or(true, |(_, _, _, bd, _)| d < bd) {
                    best_wanted_loot = Some((j, rx, rz, d, can_pick));
                }
            }
        }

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
            let age_secs = obs[b + 12] * 5.0;

            if kind == HazardKind::DroppedLantern as u8 {
                if interactable {
                    has_interactable_lantern = true;
                }
                if dist < dropped_lantern_d {
                    dropped_lantern_d = dist;
                    dropped_lantern_rx = rx;
                    dropped_lantern_rz = rz;
                }
            }
            if kind == HazardKind::GroundTorch as u8 && active_or_landed {
                if interactable {
                    has_interactable_torch = true;
                }
                if dist < nearest_torch_d {
                    nearest_torch_d = dist;
                    nearest_torch_rx = rx;
                    nearest_torch_rz = rz;
                }
            }
            if is_light && active_or_landed && rad >= 1.8 && matches!(kind, 10 | 11 | 12) {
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
            if kind == HazardKind::HoundfireOrFire as u8 && damaging && fire_cnt < fire_zones.len() {
                fire_zones[fire_cnt] = (rx, rz, rad);
                fire_cnt += 1;
            }
            if kind == HazardKind::BishopBlastFx as u8 {
                bishop_blast_active = true;
                if dist < nearest_blast_d {
                    nearest_blast_d = dist;
                }
            }
            if !damaging {
                continue;
            }
            match kind {
                // Circle AoEs: Bishop reticle (3), lingering blast (4), houndfire/slurtle blast (6), debris (7).
                // CRITICAL: Bishop electric stun (`0.8s`) causes instant 3-hit deaths in `48` — keep Bishop
                // dodge strictly separate (`urgent_bishop_dodge`, `pad = 3.0`) so a Rook lane NEVER cancels it!
                // `rev 12`: `HoundfireOrFire` (6) gets immediate step-out repulsion (`w=6.5` when inside `rad+1.0`
                // or `taking_fire_dmg`) so Wilson never stands in burning houndfire patches!
                3 | 4 | 6 | 7 => {
                    let is_bishop = kind == 3 || kind == 4;
                    let is_fire = kind == 6;
                    let pad = if is_bishop { 3.0 } else if is_fire { if taking_fire_dmg { 1.8 } else { 1.1 } } else { 1.5 };
                    let safe_r = rad + pad;
                    if dist < safe_r {
                        let w = if is_bishop { 8.0 } else if is_fire { 6.5 } else { 3.4 };
                        // CRITICAL for `BishopTargetFx` (3): while tracking (`dist < 1.5`), NEVER zig-zag
                        // or U-turn back through the reticle! Keep running straight `(pvx, pvz)` unless
                        // wall-blocked, running straight into a close Knight/Rook (`< 4.5u` ahead), OR
                        // running straight into Bishop (`< 5.5u` ahead, e.g. cardinal `±z` approach!), in
                        // which case steer 90° PERPENDICULAR around the mob (still escaping reticle at 6 u/s!).
                        let pv_spd = pvx.hypot(pvz);
                        let blocking_mob = |ux: f32, uz: f32| -> Option<(f32, f32)> {
                            for m in &mobs[..mob_cnt] {
                                if !m.sleeping
                                    && !matches!(m.sp, SpeciesId::Bishop | SpeciesId::BishopNightmare)
                                    && m.dist < 4.5
                                    && ((ux * m.rx + uz * m.rz) / m.dist.max(0.1)) > 0.45
                                {
                                    return Some((m.rx, m.rz));
                                }
                            }
                            None
                        };
                        let (bx, bz) = if kind == 3 && dist < 1.5 && pv_spd > 2.5 {
                            let ux = pvx / pv_spd;
                            let uz = pvz / pv_spd;
                            let mut cur_i = 0usize;
                            let mut cur_dot = -2.0f32;
                            for i in 0..16 {
                                let d0 = COMPASS_16[i].0 * ux + COMPASS_16[i].1 * uz;
                                if d0 > cur_dot {
                                    cur_dot = d0;
                                    cur_i = i;
                                }
                            }
                            if let Some((mx, mz)) = blocking_mob(ux, uz) {
                                // Turn 90° away from blocking mob (NEVER 180° back into Bishop reticle!)
                                let lx = -uz;
                                let lz = ux;
                                let side = if lx * mx + lz * mz > 0.0 { -1.0 } else { 1.0 };
                                (lx * side * w, lz * side * w)
                            } else if ray_clr[cur_i] >= 0.18 {
                                (ux * w, uz * w)
                            } else {
                                (-uz * self.orbit_sign * w, ux * self.orbit_sign * w)
                            }
                        } else if dist >= 0.35 {
                            (-(rx / dist) * w, -(rz / dist) * w)
                        } else if threat_n > 0.0 {
                            let td = threat_cx.hypot(threat_cz).max(0.1);
                            (
                                (-threat_cz / td * self.orbit_sign - (threat_cx / td) * 0.35) * w,
                                (threat_cx / td * self.orbit_sign - (threat_cz / td) * 0.35) * w,
                            )
                        } else {
                            let od = pick_safe_dir(0.0, 0.0, true, 2.0, false);
                            if od > 0 {
                                let (cx, cz) = COMPASS_16[(od - 1) as usize];
                                (cx * w, cz * w)
                            } else {
                                (w, 0.0)
                            }
                        };
                        if is_bishop {
                            has_rook_or_bishop_hazard = true;
                            bishop_dodge_x += bx;
                            bishop_dodge_z += bz;
                            urgent_bishop_dodge = true;
                        } else {
                            dodge_x += bx;
                            dodge_z += bz;
                        }
                        urgent_dodge = true;
                    }
                }
                // Linear projectiles (0, 1), Horn Pincers (2), Rook Charge Lane (5): sidestep perpendicular!
                // CRITICAL for `RookChargeLane` (5): token position is `+6u` ahead of Rook; ignore early
                // stationary `RookPawLoop` (`!active_or_landed && age_secs < 0.65`) and stop dodging once
                // Rook has already passed Wilson (`along < -6.5`) so Bishop/Knight DPS isn't starved!
                0 | 1 | 2 | 5 => {
                    if kind == 5 && !active_or_landed && age_secs < 0.45 {
                        continue;
                    }
                    let spd = vx.hypot(vz);
                    let max_d = if kind == 5 { 15.5 } else { 14.0 };
                    if spd > 1.0 && dist < max_d {
                        let ux = vx / spd;
                        let uz = vz / spd;
                        let along = (-rx) * ux + (-rz) * uz;
                        let perp = (-rx) * (-uz) + (-rz) * ux;
                        let clear_w = if kind == 5 { 4.4 } else { rad + 2.2 };
                        let min_along = if kind == 5 { -6.5 } else { -1.5 };
                        let max_along = if kind == 5 { 11.5 } else { 15.5 };
                        if along > min_along && along < max_along && perp.abs() < clear_w {
                            if kind == 5 {
                                has_rook_or_bishop_hazard = true;
                            }
                            let lx = -uz;
                            let lz = ux;
                            let dir_p = pick_safe_dir(lx, lz, true, 0.45, false);
                            let dir_n = pick_safe_dir(-lx, -lz, true, 0.45, false);
                            let clr_p = if dir_p > 0 { ray_clr[(dir_p - 1) as usize] } else { 0.0 };
                            let clr_n = if dir_n > 0 { ray_clr[(dir_n - 1) as usize] } else { 0.0 };
                            // For fast linear projectiles (`SpitterSpit`), preserve current perpendicular momentum;
                            // for `RookChargeLane` (5), ALWAYS use consistent `self.orbit_sign` (NEVER `perp > 0.85`
                            // which caused 180-deg `7<->15` oscillation right into Rook's horn while F0..15 tracking!),
                            // flipping ONLY if wall-blocked or walking straight into a close Knight!
                            let v_perp = lx * pvx + lz * pvz;
                            let sign = if kind == 0 && v_perp.abs() > 1.5 {
                                if v_perp >= 0.0 { 1.0 } else { -1.0 }
                            } else if kind == 5 {
                                let score_side = |s: f32, clr: f32| -> f32 {
                                    let mut sc = clr * 1.5;
                                    let sx = lx * s;
                                    let sz = lz * s;
                                    for m in &mobs[..mob_cnt] {
                                        if m.sleeping || m.dist > 5.5 || matches!(m.sp, SpeciesId::Rook | SpeciesId::RookNightmare) {
                                            continue;
                                        }
                                        let md = m.dist.max(0.1);
                                        let toward = (sx * m.rx + sz * m.rz) / md;
                                        if toward > 0.25 {
                                            sc -= toward * (6.0 - m.dist) * 0.45;
                                        }
                                    }
                                    sc
                                };
                                let sp_sc = score_side(self.orbit_sign, if self.orbit_sign >= 0.0 { clr_p } else { clr_n });
                                let alt_sc = score_side(-self.orbit_sign, if self.orbit_sign >= 0.0 { clr_n } else { clr_p });
                                if alt_sc > sp_sc + 0.65 {
                                    self.orbit_sign = -self.orbit_sign;
                                }
                                self.orbit_sign
                            } else if perp.abs() > 0.65 {
                                if perp >= 0.0 { 1.0 } else { -1.0 }
                            } else if clr_p >= clr_n {
                                1.0
                            } else {
                                -1.0
                            };
                            // Don't let a distant stationary pawing Rook (`> 10u`, `!active_or_landed`) override
                            // dodging a Knight/mob actively swinging `< 4.2u` away!
                            let close_melee_swing = !active_or_landed
                                && kind == 5
                                && dist > 6.0
                                && mobs[..mob_cnt].iter().any(|m| {
                                    !m.sleeping
                                        && !matches!(m.sp, SpeciesId::Rook | SpeciesId::RookNightmare | SpeciesId::Bishop | SpeciesId::BishopNightmare)
                                        && m.dist < 4.5
                                        && (m.anim == UnifiedAnim::Windup as u8 || m.anim == UnifiedAnim::AttackActive as u8)
                                });
                            if !close_melee_swing {
                                let w = if kind == 5 || kind == 2 { 5.0 } else { 4.2 };
                                dodge_x += lx * sign * w;
                                dodge_z += lz * sign * w;
                                urgent_dodge = true;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        let bishop_blast_rising = bishop_blast_active && !self.prev_bishop_blast;
        self.prev_bishop_blast = bishop_blast_active;

        let has_nearby_campfire = nearest_light_d < 14.0 && nearest_light_r >= 4.5;
        let in_mobile_pull = base_mobile_pull
            || (needs_light && nearest_awake_dist > 6.5 && !(any_chasing_awake && has_nearby_campfire));

        let stationary_safe = !needs_light || inside_stationary_light || glow_lit;
        // Hard stationary-light circle tether + directional ray clamp: when fighting at night/caves
        // inside a dropped lantern, tossed torch, or campfire, penalize ANY ray whose next 1.2u step
        // exits `(nearest_light_r - 0.55)` so Wilson NEVER wanders out of his 5u torchlight circle!
        let clamp_in_light = needs_light
            && !in_mobile_pull
            && !glow_lit
            && cw_rook_idx.is_none()
            && nearest_light_d < 14.0
            && nearest_light_r >= 2.0;
        let pick_lit_dir = |want_x: f32, want_z: f32, avoid_web: bool, prefer_open: f32, enforce_light: bool| -> u8 {
            let len = want_x.hypot(want_z);
            let (ux, uz) = if len >= 1e-3 {
                (want_x / len, want_z / len)
            } else {
                (0.0, 0.0)
            };
            let max_r = (nearest_light_r - 0.55).max(2.6);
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
                let lit_bonus = if enforce_light && needs_light { 0.45 * ray_lit[i] } else { 0.0 };
                let circle_pen = if enforce_light && clamp_in_light {
                    let next_d = (cx * 1.2 - nearest_light_rx).hypot(cz * 1.2 - nearest_light_rz);
                    if next_d > max_r && next_d > nearest_light_d {
                        -6.0
                    } else if next_d < nearest_light_d && nearest_light_d > max_r {
                        2.2
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                // `rev 12`: Houndfire step-out guard — penalize stepping deeper into active fire patches!
                let mut fire_pen = 0.0f32;
                for fz_i in 0..fire_cnt {
                    let (frx, frz, frad) = fire_zones[fz_i];
                    let cur_fd = frx.hypot(frz);
                    let nxt_fd = (cx * 1.4 - frx).hypot(cz * 1.4 - frz);
                    if nxt_fd < frad + 0.55 && nxt_fd < cur_fd + 0.15 {
                        fire_pen -= 5.0;
                    }
                }
                let score = dot + prefer_open * clr + wall_pen + web_pen + lit_bonus + circle_pen + fire_pen;
                if score > best_score {
                    best_score = score;
                    best_dir = d_idx as u8;
                }
            }
            best_dir
        };
        let light_tether = |wx: f32, wz: f32| -> (f32, f32) {
            if clamp_in_light && nearest_light_d > (nearest_light_r - 1.2).max(1.4) {
                let ld = nearest_light_d.max(0.1);
                let overshot = (nearest_light_d - (nearest_light_r - 1.0)).max(0.0);
                let pull = if dark_secs >= 1.2 || !in_light {
                    4.5
                } else {
                    (0.9 + overshot * 1.5).min(3.6)
                };
                (wx + (nearest_light_rx / ld) * pull, wz + (nearest_light_rz / ld) * pull)
            } else {
                (wx, wz)
            }
        };

        // 4. Instant `0t` armor re-equip (broken OR `< 25%` damaged with spare!) & spare weapon swap
        //    CRITICAL: during `urgent_dodge` from Rook/Bishop, NEVER let stationary-light `circle_pen`
        //    block dodging unless dark >= 2.6s; during stationary-torch night melee (`44` Beefalo inside
        //    5u tossed torch/campfire!), KEEP Wilson strictly inside his 5u light circle so Charlie = 0!
        let dodge_light_clamp = dark_secs >= 2.6
            || (clamp_in_light && nearest_light_r >= 4.0 && !has_rook_or_bishop_hazard);
        let (eff_dodge_x, eff_dodge_z) = if urgent_bishop_dodge {
            // Only deflect straight-line Bishop escape if a non-Bishop mob is VERY close (`< 3.0u`)
            // directly in front (never swerve 90-deg for a Knight `4.5u` away, which caused Bishop hits!).
            let mut bx = bishop_dodge_x;
            let mut bz = bishop_dodge_z;
            let blen = bx.hypot(bz).max(0.1);
            let bux = bx / blen;
            let buz = bz / blen;
            for m in &mobs[..mob_cnt] {
                if m.sleeping || m.dist > 3.2 || matches!(m.sp, SpeciesId::Bishop | SpeciesId::BishopNightmare) {
                    continue;
                }
                let md = m.dist.max(0.1);
                let toward = (bux * m.rx + buz * m.rz) / md;
                if toward > 0.50 {
                    let tx = -buz;
                    let tz = bux;
                    let side = if tx * m.rx + tz * m.rz > 0.0 { -1.0 } else { 1.0 };
                    bx += tx * side * blen * 0.75;
                    bz += tz * side * blen * 0.75;
                }
            }
            (bx, bz)
        } else {
            (dodge_x, dodge_z)
        };
        let dodge_move = if urgent_dodge {
            let (tx, tz) = if dodge_light_clamp && !has_rook_or_bishop_hazard {
                light_tether(eff_dodge_x, eff_dodge_z)
            } else {
                (eff_dodge_x, eff_dodge_z)
            };
            pick_lit_dir(tx, tz, true, 0.20, dodge_light_clamp && !has_rook_or_bishop_hazard)
        } else {
            0
        };
        if verb_mask[VerbAction::EquipBestHeadArmor as usize]
            && (head_pct <= 0.01
                || best_spare_head_abs > head_abs + 0.01
                || (head_pct < 0.25 && !urgent_dodge && !swing_active))
        {
            return PolicyAction::new(dodge_move, VerbAction::EquipBestHeadArmor);
        }
        if verb_mask[VerbAction::EquipBestBodyArmor as usize]
            && (body_pct <= 0.01
                || best_spare_body_abs > body_abs + 0.01
                || (body_pct < 0.25 && !urgent_dodge && !swing_active))
        {
            return PolicyAction::new(dodge_move, VerbAction::EquipBestBodyArmor);
        }
        if !is_evade
            && (stationary_safe || dark_secs < 2.2)
            && verb_mask[VerbAction::EquipBestWeapon as usize]
            && (hands_unarmed
                || (hands_melee
                    && !swing_active
                    && (best_stowed_dmg > eq_dmg + 0.5
                        || (eq_hits_rem <= 5.0 && best_stowed_hits > eq_hits_rem + 5.0))))
        {
            return PolicyAction::new(dodge_move, VerbAction::EquipBestWeapon);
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
                if self.torch_toss_debounce_ticks == 0
                    && nearest_light_d > 8.0
                    && nearest_awake_dist >= 2.2
                    && nearest_awake_dist <= 6.5
                    && verb_mask[VerbAction::TossTorch as usize]
                {
                    self.torch_toss_debounce_ticks = 45;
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

        // Urgent hazard dodge overrides offensive actions! (Equip Cane if carried & lit!)
        if urgent_dodge {
            if has_speed_item
                && !hands_speed
                && stationary_safe
                && verb_mask[VerbAction::EquipSpeedItem as usize]
            {
                return PolicyAction::new(dodge_move, VerbAction::EquipSpeedItem);
            }
            return PolicyAction::new(dodge_move, VerbAction::None);
        }

        // Do NOT walk-cancel our own `6t` `doshortaction` (e.g. `PICKUP_LOOT`, `DROP_LANTERN`, `REFUEL`)
        // or safe `30t` in-combat `CRAFT_*` (`F4..29` is move-cancellable!) unless a mob is closing right on us!
        if is_busy && !is_flinching {
            if !is_crafting {
                return PolicyAction::HOLD;
            }
            let craft_threat = mobs[..mob_cnt].iter().any(|m| {
                !m.sleeping
                    && (m.dist < 3.8
                        || (m.dist < 5.0
                            && (m.anim == UnifiedAnim::Windup as u8
                                || m.anim == UnifiedAnim::AttackActive as u8)))
            });
            if !craft_threat {
                return PolicyAction::HOLD;
            }
        }

        // Transitioning from carried hand light into stationary fighting light (or hands-free Glowberry!)
        // In dark cave fights (`KnightNightmare`, `RookNightmare`, `SpiderSpitter`, Ruins), eating a carried
        // Glowberry gives 60s hands-free mobile light — NEVER eat mid-spit while a Spitter is firing at Wilson!
        let spitter_firing = mobs[..mob_cnt]
            .iter()
            .any(|m| m.sp == SpeciesId::SpiderSpitter && m.anim == UnifiedAnim::AttackActive as u8);
        if needs_light
            && !glow_lit
            && !is_evade
            && !in_mobile_pull
            && !swing_active
            && !spitter_firing
            && nearest_awake_dist >= 3.2
            && verb_mask[VerbAction::EatGlowberry as usize]
        {
            return PolicyAction::new(0, VerbAction::EatGlowberry);
        }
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
                && self.torch_toss_debounce_ticks == 0
                && verb_mask[VerbAction::TossTorch as usize]
                && nearest_awake_dist >= 2.0
                && nearest_awake_dist <= 6.5
            {
                self.torch_toss_debounce_ticks = 45;
                return PolicyAction::new(0, VerbAction::TossTorch);
            }
        }
        if (hands_lantern || hands_torch) && stationary_safe && !in_mobile_pull {
            if let Some(wv) = best_weapon_verb() {
                // Never stop dead to swap weapon while a SpiderSpitter is aiming!
                let swap_mv = if spitter_firing {
                    if let Some(sp_m) = mobs[..mob_cnt].iter().find(|m| m.sp == SpeciesId::SpiderSpitter) {
                        let sd = sp_m.dist.max(0.1);
                        pick_lit_dir(-sp_m.rz / sd * self.orbit_sign, sp_m.rx / sd * self.orbit_sign, true, 0.15, dodge_light_clamp)
                    } else {
                        0
                    }
                } else {
                    0
                };
                return PolicyAction::new(swap_mv, wv);
            }
        }

        // Recover ground torch or dropped lantern when combat clears / relocates!
        let combat_idle_clear = mob_cnt == 0
            || mobs[..mob_cnt]
                .iter()
                .all(|m| m.sleeping || (!m.hostile && !m.tgt_p && !m.is_goal));
        if needs_light && has_interactable_torch && self.seen_beefalo_pair && total_beefalo == 0 && torch_cnt_norm <= 0.01 {
            if verb_mask[VerbAction::PickupTorch as usize] {
                return PolicyAction::new(0, VerbAction::PickupTorch);
            }
        }
        if !is_evade
            && has_interactable_lantern
            && verb_mask[VerbAction::PickupLantern as usize]
            && !swing_active
            && (combat_idle_clear || (needs_light && (in_mobile_pull || nearest_awake_dist >= 8.5)))
        {
            return PolicyAction::new(0, VerbAction::PickupLantern);
        }
        // `rev 15`: Post-clear walk-back recovery for dropped lantern when `> 3.5u` away!
        if !is_evade
            && combat_idle_clear
            && dropped_lantern_d.is_finite()
            && dropped_lantern_d > 2.8
            && best_urgent_loot.is_none()
            && !swing_active
        {
            let mv = pick_safe_dir(dropped_lantern_rx, dropped_lantern_rz, true, 0.35, false);
            return PolicyAction::new(mv, VerbAction::None);
        }
        // Proactive `CRAFT_TORCH` in darkness when Wilson has 0 torches, no carried lantern, and safe spacing
        if needs_light
            && !is_evade
            && !hands_torch
            && !hands_lantern
            && !has_lantern_carried
            && torch_cnt_norm <= 0.01
            && (nearest_awake_dist >= 4.5 || self.punish_ticks >= 42 || dark_secs >= 3.2)
            && !swing_active
            && verb_mask[VerbAction::CraftTorch as usize]
        {
            return PolicyAction::new(0, VerbAction::CraftTorch);
        }
        // Proactive `CRAFT_ARMOR`:
        // - Mid-fight (when spaced >= 5u): craft if head missing (no spare) OR both slots critically low (< 22%)
        // - Between waves (`mob_cnt == 0`): top up any missing armor slot (`body_pct == 0` or `head_pct < 0.45`)!
        let need_armor_craft = (head_pct <= 0.01 && spare_head_norm <= 0.01 && obs[63] > 0.5)
            || (head_pct < 0.22 && body_pct < 0.22 && spare_head_norm <= 0.01 && spare_body_norm <= 0.01)
            || (mob_cnt == 0
                && ((body_pct <= 0.01 && spare_body_norm <= 0.01 && obs[64] > 0.5)
                    || (head_pct < 0.45 && spare_head_norm <= 0.01 && obs[63] > 0.5)));
        if !is_evade
            && need_armor_craft
            && (mob_cnt == 0 || nearest_awake_dist >= 5.0)
            && !swing_active
            && verb_mask[VerbAction::CraftArmor as usize]
        {
            return PolicyAction::new(0, VerbAction::CraftArmor);
        }
        // Proactive `CRAFT_WEAPON`: unarmed, low-durability weapon (`<= 5` hits), or upgrade between waves (`mob_cnt == 0`)!
        let need_weapon_craft = hands_unarmed
            || (hands_melee && eq_hits_rem <= 5.0 && backup_melee_norm <= 0.01)
            || (hands_melee
                && (eq_hits_rem <= 6.0 || mob_cnt == 0)
                && best_craft_wpn_dmg > eq_dmg + 4.0
                && best_stowed_dmg < best_craft_wpn_dmg - 0.5)
            || (mob_cnt == 0 && hands_melee && eq_hits_rem <= 15.0 && backup_melee_norm <= 0.01);
        if !is_evade
            && need_weapon_craft
            && (mob_cnt == 0 || nearest_awake_dist >= 5.0)
            && !swing_active
            && verb_mask[VerbAction::CraftWeapon as usize]
        {
            return PolicyAction::new(0, VerbAction::CraftWeapon);
        }

        // 6. Pan Flute crowd control (`>= 3` threats, `>= 2` Charged Volt Goats, or overwhelming escape!)
        let awake_charged_goats = mobs[..mob_cnt]
            .iter()
            .filter(|m| !m.sleeping && m.sp == SpeciesId::LightningGoatCharged && m.dist < 15.0)
            .count();
        if verb_mask[VerbAction::PlayPanflute as usize]
            && ((is_evade && threatening_near >= 2 && nearest_awake_dist >= 4.0)
                || (awake_charged_goats >= 2 && nearest_awake_dist >= 5.2)
                || (threatening_near >= 3 && nearest_awake_dist >= 4.0))
        {
            return PolicyAction::new(0, VerbAction::PlayPanflute);
        }
        // `rev 15`: When 2+ Charged Volt Goats are awake & PanFlute is ready, step back to >=5.2u
        // so the 30f flute cast lands uninterrupted instead of fighting both goats simultaneously!
        if awake_charged_goats >= 2
            && nearest_awake_dist < 5.2
            && !swing_active
            && verb_mask[VerbAction::PlayPanflute as usize]
            && threat_n > 0.0
        {
            let (tx, tz) = if dodge_light_clamp {
                light_tether(-threat_cx, -threat_cz)
            } else {
                (-threat_cx, -threat_cz)
            };
            return PolicyAction::new(pick_lit_dir(tx, tz, true, 0.25, dodge_light_clamp), VerbAction::None);
        }

        // 7. Heal when HP low & safe (`EAT_HEAL_QUICK` first; `EAT_HEAL_MEAT` when no quick heal & spaced!)
        //    `rev 12`: Raise heal threshold vs Charged Volt Goats (`7.5 HP` unavoidable thorns per swing!).
        let fighting_charged_goat = mobs[..mob_cnt]
            .iter()
            .any(|m| !m.sleeping && m.sp == SpeciesId::LightningGoatCharged && m.dist < 18.0);
        let quick_heal_thresh = if fighting_charged_goat { 0.68 } else { 0.55 };
        if hp < quick_heal_thresh && verb_mask[VerbAction::EatHealQuick as usize] {
            let too_close = mobs[..mob_cnt]
                .iter()
                .any(|m| !m.sleeping && m.dist < 4.5 && (m.anim == UnifiedAnim::Windup as u8 || m.anim == UnifiedAnim::AttackActive as u8));
            if !too_close {
                return PolicyAction::new(0, VerbAction::EatHealQuick);
            }
        }
        let meat_heal_thresh = if fighting_charged_goat {
            0.60
        } else if quick_heal_norm <= 0.01 {
            0.65
        } else {
            0.42
        };
        if hp < meat_heal_thresh && verb_mask[VerbAction::EatHealMeat as usize] {
            let too_close = mobs[..mob_cnt].iter().any(|m| !m.sleeping && m.dist < 5.5);
            if !too_close {
                return PolicyAction::new(0, VerbAction::EatHealMeat);
            }
            // `rev 12`: Against Charged Volt Goats (`7.5 HP` unavoidable melee thorns), create spacing to eat Pierogi!
            if fighting_charged_goat && hp < 0.52 && quick_heal_norm <= 0.01 && threat_n > 0.0 {
                let (tx, tz) = if dodge_light_clamp {
                    light_tether(-threat_cx, -threat_cz)
                } else {
                    (-threat_cx, -threat_cz)
                };
                return PolicyAction::new(pick_lit_dir(tx, tz, true, 0.30, dodge_light_clamp), VerbAction::None);
            }
        }

        // 8. `EVADE_AND_ESCAPE` mode: disengage cleanly along `flee_bearing`!
        //    `rev 7`: against `7.0 u/s` `MonkeyNightmare`s with a pawing `RookNightmare` nearby (`sid=59`),
        //    line up Rook's `90 dmg` charge through the chasing monkeys (exact live `[47]` escape!),
        //    then sprint along `(flee_dx, flee_dz)` past `22u`!
        if is_evade {
            if has_speed_item && !hands_speed && stationary_safe && verb_mask[VerbAction::EquipSpeedItem as usize] {
                let d0 = if has_flee { pick_safe_dir(flee_dx, flee_dz, true, 0.75, false) } else { 0 };
                return PolicyAction::new(d0, VerbAction::EquipSpeedItem);
            }
            if let Some(ri) = rook_pawing_idx {
                let rm = mobs[ri];
                if rm.dist < 15.0 && rm.st_el >= 0.35 {
                    if let Some(mk) = mobs[..mob_cnt]
                        .iter()
                        .find(|m| !m.sleeping && m.sp == SpeciesId::MonkeyNightmare && m.dist < 12.0)
                    {
                        let rnx = mk.rx - rm.rx;
                        let rnz = mk.rz - rm.rz;
                        let rnd = rnx.hypot(rnz).max(0.1);
                        let want_x = mk.rx + (rnx / rnd) * 4.5;
                        let want_z = mk.rz + (rnz / rnd) * 4.5;
                        if want_x.hypot(want_z) > 1.2 {
                            return PolicyAction::new(pick_safe_dir(want_x, want_z, true, 0.45, false), VerbAction::None);
                        }
                    }
                }
            }
            let flee_proj = if has_flee {
                self.pos_x * flee_dx + self.pos_z * flee_dz
            } else {
                0.0
            };
            // Check if `flee_bearing` is running into an arena wall once we already satisfied `>= 8u` projection!
            let mut flee_ray_clr = 1.0f32;
            if has_flee {
                let mut best_dot = -2.0f32;
                for i in 0..16 {
                    let dp = COMPASS_16[i].0 * flee_dx + COMPASS_16[i].1 * flee_dz;
                    if dp > best_dot {
                        best_dot = dp;
                        flee_ray_clr = ray_clr[i];
                    }
                }
            }
            let wall_pinned = has_flee && flee_proj >= 8.0 && flee_ray_clr < 0.30;
            let flee_w = if wall_pinned { 0.35 } else if flee_proj >= 10.0 { 1.1 } else { 2.4 };
            let mut fx = if has_flee { flee_dx * flee_w } else { 0.0 };
            let mut fz = if has_flee { flee_dz * flee_w } else { 0.0 };
            for m in &mobs[..mob_cnt] {
                if m.sleeping || m.dist > 22.0 {
                    continue;
                }
                let d = m.dist.max(0.2);
                let w = if wall_pinned { 4.2 / d.max(2.0) } else { 1.8 / d.max(1.0) };
                fx -= (m.rx / d) * w;
                fz -= (m.rz / d) * w;
            }
            if fx.hypot(fz) < 0.05 {
                fx = 1.0;
            }
            return PolicyAction::new(
                pick_safe_dir(fx, fz, true, if wall_pinned { 1.25 } else { 0.75 }, false),
                VerbAction::None,
            );
        }

        // 9. Unified `combat_v2` Loot Pickup (`PICKUP_LOOT(0..7)`):
        //    (a) Urgent / contested gear, meat, pigskin: snatch mid-fight whenever no mob is winding up `< 4.5u`
        //        and either contested or comfortably reachable; once combat clears, walk over and collect all!
        let threat_imminent = mobs[..mob_cnt]
            .iter()
            .any(|m| !m.sleeping && m.dist < 4.8 && (m.anim == UnifiedAnim::Windup as u8 || m.anim == UnifiedAnim::AttackActive as u8));
        if let Some((slot, rx, rz, d, can_pick, contested)) = best_urgent_loot {
            let no_active_pursuer = !mobs[..mob_cnt]
                .iter()
                .any(|m| !m.sleeping && (m.tgt_p || m.hostile) && m.dist < 8.5);
            let safe_snatch = mob_cnt == 0
                || no_active_pursuer
                || (!threat_imminent
                    && (contested
                        || nearest_awake_dist >= 4.2
                        || (d <= 2.6 && nearest_awake_dist >= 3.2)
                        || (self.punish_ticks >= 18 && d <= 4.0 && nearest_awake_dist >= 2.6)));
            if safe_snatch && !swing_active {
                if can_pick {
                    return PolicyAction::new(0, VerbAction::pickup_loot_slot(slot));
                }
                if mob_cnt == 0
                    || (no_active_pursuer && d <= 18.0)
                    || (contested && d <= 14.0 && nearest_awake_dist >= 4.8)
                {
                    let mv = pick_lit_dir(rx, rz, true, 0.35, dodge_light_clamp);
                    if has_speed_item && !hands_speed && stationary_safe && d > 5.0 && verb_mask[VerbAction::EquipSpeedItem as usize] {
                        return PolicyAction::new(mv, VerbAction::EquipSpeedItem);
                    }
                    return PolicyAction::new(mv, VerbAction::None);
                }
            }
        }
        //    (b) Post-fight wanted drops (`loot_mode_wanted`): collect all remaining wanted drops!
        //    (c) If `mob_cnt == 0` and `goal_cond[15]` (`wanted_loot_rem`) > 0 while no loot is in `32u`
        //        vision (e.g. kited >32u away from an initial drop in `sid=71`), walk back toward start `(0,0)`!
        if mob_cnt == 0 || mobs[..mob_cnt].iter().all(|m| m.sleeping || (!m.hostile && !m.tgt_p && !m.is_goal)) {
            if let Some((slot, rx, rz, _d, can_pick)) = best_wanted_loot {
                if !swing_active {
                    if can_pick {
                        return PolicyAction::new(0, VerbAction::pickup_loot_slot(slot));
                    }
                    return PolicyAction::new(pick_lit_dir(rx, rz, true, 0.35, dodge_light_clamp), VerbAction::None);
                }
            }
            if mob_cnt == 0 && best_urgent_loot.is_none() && best_wanted_loot.is_none() && obs[OFF_GOAL + 15] > 0.01 {
                let d_home = self.pos_x.hypot(self.pos_z);
                if d_home > 1.5 {
                    let mv = pick_lit_dir(-self.pos_x, -self.pos_z, true, 0.55, dodge_light_clamp);
                    if has_speed_item && !hands_speed && stationary_safe && verb_mask[VerbAction::EquipSpeedItem as usize] {
                        return PolicyAction::new(mv, VerbAction::EquipSpeedItem);
                    }
                    return PolicyAction::new(mv, VerbAction::None);
                }
            }
        }

        // 10. `rev 15`: Base-Speed (`6.0 u/s`) Synced Dual-Beefalo Controller (`s2_beefalo_pair_day` & `dusk_night`)!
        //     Uses 100% client-observable `secs_since_last_atk` (`obs[base+32]*6`) to align BOTH Beefalo
        //     swings together (`|dt| <= 0.6s`, holding fire while one is ready) and focus-fire Beefalo #1
        //     (`beef_a_wx/wz` world-coord lock) for 3–5 hits during the shared `4.0s` cooldown gap!
        if self.seen_beefalo_pair {
            if chasing_beefalo >= 2 {
                let m0 = mobs[chase_beef_idx[0]];
                let m1 = mobs[chase_beef_idx[1]];
                let (m0_wx, m0_wz) = (self.pos_x + m0.rx, self.pos_z + m0.rz);
                let (m1_wx, m1_wz) = (self.pos_x + m1.rx, self.pos_z + m1.rz);
                // Stable focus-target lock so Axe swings concentrate 100% onto Beefalo #1 until dead!
                let (bfocus, bother) = if !self.beef_id_init {
                    self.beef_id_init = true;
                    if m0.dist <= m1.dist {
                        self.beef_a_wx = m0_wx;
                        self.beef_a_wz = m0_wz;
                        self.beef_b_wx = m1_wx;
                        self.beef_b_wz = m1_wz;
                        (m0, m1)
                    } else {
                        self.beef_a_wx = m1_wx;
                        self.beef_a_wz = m1_wz;
                        self.beef_b_wx = m0_wx;
                        self.beef_b_wz = m0_wz;
                        (m1, m0)
                    }
                } else {
                    let cost_same = (m0_wx - self.beef_a_wx).hypot(m0_wz - self.beef_a_wz)
                        + (m1_wx - self.beef_b_wx).hypot(m1_wz - self.beef_b_wz);
                    let cost_swap = (m0_wx - self.beef_b_wx).hypot(m0_wz - self.beef_b_wz)
                        + (m1_wx - self.beef_a_wx).hypot(m1_wz - self.beef_a_wz);
                    if cost_swap < cost_same {
                        self.beef_a_wx = m1_wx;
                        self.beef_a_wz = m1_wz;
                        self.beef_b_wx = m0_wx;
                        self.beef_b_wz = m0_wz;
                        (m1, m0)
                    } else {
                        self.beef_a_wx = m0_wx;
                        self.beef_a_wz = m0_wz;
                        self.beef_b_wx = m1_wx;
                        self.beef_b_wz = m1_wz;
                        (m0, m1)
                    }
                };
                let fa_atk = bfocus.anim == UnifiedAnim::Windup as u8
                    || (bfocus.anim == UnifiedAnim::AttackActive as u8 && bfocus.st_el < 0.40);
                let fb_atk = bother.anim == UnifiedAnim::Windup as u8
                    || (bother.anim == UnifiedAnim::AttackActive as u8 && bother.st_el < 0.40);

                // Client-observable remaining cooldown from `obs[base + 32]` (`secs_since_last_atk`):
                // Beefalo attack period = 4.0s, F15 impact = 0.50s from Windup rising edge!
                let fa_cd_rem = (4.0 - bfocus.secs_since_last_atk).max(0.0);
                let fb_cd_rem = (4.0 - bother.secs_since_last_atk).max(0.0);
                let min_cd_rem = fa_cd_rem.min(fb_cd_rem);
                let lead_b = (self.nominal_rtt_s + 0.5 * step_dt).clamp(0.05, 0.25);

                // Gentle home tether keeps daylight `beefalo_pair` circling within ~16u of start!
                let apply_beef_tether = |wx: f32, wz: f32| -> (f32, f32) {
                    if dodge_light_clamp {
                        light_tether(wx, wz)
                    } else {
                        let hd = self.pos_x.hypot(self.pos_z);
                        if hd > 14.0 {
                            (wx + (-self.pos_x / hd) * 0.55, wz + (-self.pos_z / hd) * 0.55)
                        } else {
                            (wx, wz)
                        }
                    }
                };

                // (a) Immediate dodge if EITHER chasing beefalo is winding up / pre-impact within `< 5.5u`!
                if (fa_atk && bfocus.dist < 5.5) || (fb_atk && bother.dist < 5.5) {
                    self.bait_retreat_ticks = self.bait_retreat_ticks.max(if tps <= 2 { 10 } else { 14 });
                    let mut ex = 0.0f32;
                    let mut ez = 0.0f32;
                    if fa_atk && bfocus.dist < 5.8 {
                        let d0 = bfocus.dist.max(0.1);
                        ex -= bfocus.rx / d0;
                        ez -= bfocus.rz / d0;
                    }
                    if fb_atk && bother.dist < 5.8 {
                        let d1 = bother.dist.max(0.1);
                        ex -= bother.rx / d1;
                        ez -= bother.rz / d1;
                    }
                    let (tx, tz) = apply_beef_tether(ex, ez);
                    return PolicyAction::new(pick_lit_dir(tx, tz, true, 0.20, dodge_light_clamp), VerbAction::None);
                }

                // Do NOT abort our own F1..F7 swing during synced punish!
                if swing_active && swing_el < 0.25 {
                    return PolicyAction::HOLD;
                }

                // (b) Shared post-swing punish window: BOTH beefalo recently swung (`>= 0.48s` post-rising-edge,
                //     meaning past F15 impact!) AND BOTH have enough CD remaining (`min_cd_rem >= safety_s`)!
                let punish_min_cd = if bfocus.dist <= 2.7 { 0.88 + lead_b } else { 1.15 + lead_b };
                let both_safely_on_cd = !fa_atk
                    && !fb_atk
                    && bfocus.secs_since_last_atk >= 0.48
                    && bother.secs_since_last_atk >= 0.48
                    && min_cd_rem >= punish_min_cd;
                // Also allow fast 1-2 hit punish if focus target is safely on CD and the OTHER beefalo is
                // genuinely far away (`> 9.0u`, e.g., opening 12u separation or graze/bellow split!).
                let far_split_punish = !fa_atk
                    && !fb_atk
                    && bfocus.secs_since_last_atk >= 0.48
                    && fa_cd_rem >= (0.95 + lead_b)
                    && bother.dist >= 9.0;
                if both_safely_on_cd || far_split_punish {
                    self.bait_retreat_ticks = 0;
                    let tgt = if bfocus.can_atk && verb_mask[UTILITY_VERBS + bfocus.slot] {
                        bfocus
                    } else {
                        bother
                    };
                    if tgt.can_atk && verb_mask[UTILITY_VERBS + tgt.slot] {
                        if tgt.dist <= 6.5 {
                            return PolicyAction::new(0, VerbAction::attack_slot(tgt.slot));
                        }
                        return PolicyAction::new(
                            pick_lit_dir(tgt.rx, tgt.rz, true, 0.25, dodge_light_clamp),
                            VerbAction::None,
                        );
                    }
                }

                // (c) Smart Sync Alignment Bait: hold fire during desynced alternating swings and
                //     provoke whichever beefalo has the LOWER remaining cooldown (`cd_rem < 1.25s`) so
                //     both swings align within `<= 0.35s`, opening a clean 4-5 hit focus window!
                let (b_near, b_far) = if bfocus.dist <= bother.dist { (bfocus, bother) } else { (bother, bfocus) };
                let bait_tgt = if fa_cd_rem < 1.25 && fb_cd_rem >= 1.25 {
                    bfocus
                } else if fb_cd_rem < 1.25 && fa_cd_rem >= 1.25 {
                    bother
                } else {
                    b_near
                };
                let td = bait_tgt.dist.max(0.1);
                let v_close = (((pvx - bait_tgt.vx) * bait_tgt.rx + (pvz - bait_tgt.vz) * bait_tgt.rz) / td).clamp(0.0, 15.0);
                let trigger_d = (3.00 + lead_b * v_close).clamp(3.35, 5.5);
                let pull_d = (4.65 + lead_b * 3.5).clamp(4.8, 5.8);
                let danger_near = if fa_cd_rem < 1.15 && fb_cd_rem < 1.15 {
                    b_near.dist
                } else {
                    bait_tgt.dist
                };
                let (wx, wz) = if self.bait_retreat_ticks > 0 && danger_near < pull_d {
                    (-bait_tgt.rx / td, -bait_tgt.rz / td)
                } else if b_far.dist > b_near.dist + 2.5 && b_far.dist > 4.5 && bait_tgt.slot == b_far.slot {
                    let d_near = b_near.dist.max(0.1);
                    let d_far = b_far.dist.max(0.1);
                    let safe_near = if b_near.secs_since_last_atk >= 2.8 { 4.2 } else { 2.6 };
                    if b_near.dist < safe_near {
                        (-b_near.rx / d_near * 0.9 + b_far.rx / d_far * 0.4, -b_near.rz / d_near * 0.9 + b_far.rz / d_far * 0.4)
                    } else {
                        (b_far.rx / d_far, b_far.rz / d_far)
                    }
                } else if danger_near > trigger_d {
                    self.bait_retreat_ticks = 0;
                    (bait_tgt.rx / td, bait_tgt.rz / td)
                } else {
                    self.bait_retreat_ticks = if tps <= 2 { 10 } else { 14 };
                    (-bait_tgt.rx / td, -bait_tgt.rz / td)
                };
                let (tx, tz) = apply_beef_tether(wx, wz);
                return PolicyAction::new(pick_lit_dir(tx, tz, true, 0.25, dodge_light_clamp), VerbAction::None);
            } else {
                self.beef_id_init = false;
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
            // (d) Killed #1 and #2 is outside `32u` vision — recover dropped torch/lantern or craft torch if dark, then walk back!
            if total_beefalo == 0 && self.has_partner_mem {
                if needs_light && !hands_torch && !hands_lantern {
                    if has_interactable_torch && torch_cnt_norm <= 0.01 && verb_mask[VerbAction::PickupTorch as usize] {
                        return PolicyAction::new(0, VerbAction::PickupTorch);
                    }
                    if has_interactable_lantern && verb_mask[VerbAction::PickupLantern as usize] {
                        return PolicyAction::new(0, VerbAction::PickupLantern);
                    }
                    if verb_mask[VerbAction::EquipLantern as usize] {
                        return PolicyAction::new(0, VerbAction::EquipLantern);
                    }
                    if verb_mask[VerbAction::EquipTorch as usize] {
                        return PolicyAction::new(0, VerbAction::EquipTorch);
                    }
                    if torch_cnt_norm <= 0.01 && nearest_torch_d < 8.5 {
                        return PolicyAction::new(
                            pick_safe_dir(nearest_torch_rx, nearest_torch_rz, true, 0.4, true),
                            VerbAction::None,
                        );
                    }
                    if dropped_lantern_d < 8.5 {
                        return PolicyAction::new(
                            pick_safe_dir(dropped_lantern_rx, dropped_lantern_rz, true, 0.4, true),
                            VerbAction::None,
                        );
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

        // 12. Operator Rook Room Rule & Non-Chess Collateral (Build 768999: Rook rams non-chess mobs
        //     for 90 dmg, NOT other chess mobs! Against Bishop/Knight+Rook, give Rook room & let it
        //     charge 20u past Wilson so Bishop/Knight can be isolated 1v1!)
        // 12. Dedicated Clockwork Group & Lone Rook Controller (`30`, `31`, `46`, `47`, `48`!)
        //     Obeys the Operator Rook Room Rule:
        //     - Never walk inside Rook's `<= 2.5u` instant quick-ram when Rook is off cooldown (`hold 4.5..6.5u`!)
        //     - Against `Bishop + Knight (+ Rook)`: if Knight guards Bishop (`< 4.8u` & not fleeing on CD),
        //       pull Knight slightly away to bait Knight's 2.0s cooldown flee, then hammer isolated Bishop!
        //     - Against `Knight + Rook`: sidestep Rook paw/charge so Rook shoots 20u away, then fight Knight 1v1!
        //     - Against Rook + NON-chess hostiles (Ruins): line up Rook paw through non-chess hostiles for 90 dmg!
        if let Some(ri) = rook_pawing_idx {
            if non_chess_hostile_idx.is_some() && threatening_near >= 2 {
                let rm = mobs[ri];
                if rm.dist < 13.0 && rm.st_el >= 0.45 {
                    let nm = mobs[non_chess_hostile_idx.unwrap()];
                    let rnx = nm.rx - rm.rx;
                    let rnz = nm.rz - rm.rz;
                    let rnd = rnx.hypot(rnz).max(0.1);
                    let want_x = nm.rx + (rnx / rnd) * 5.0;
                    let want_z = nm.rz + (rnz / rnd) * 5.0;
                    if want_x.hypot(want_z) > 1.2 {
                        return PolicyAction::new(pick_lit_dir(want_x, want_z, true, 0.35, dodge_light_clamp), VerbAction::None);
                    }
                }
            }
        }
        // Pure Clockwork encounters (`clockwork_count >= 1 && non_chess_hostile_idx.is_none()`):
        // handles Lone Rook (`30`/`31`), Bishop+Knight (`46`), Knight+Rook (`47`), and Clockwork Trio (`48`)!
        if clockwork_count >= 1 && non_chess_hostile_idx.is_none() && (clockwork_count >= 2 || cw_rook_idx.is_some()) {
            // (a) Rook room & high-DPS chase-behind punish tracker:
            //     - When Rook is charging PAST us (not in `urgent_dodge`, i.e., we are safely clear/behind!),
            //       sprint behind Rook (`rm.rx, rm.rz`) during 1v1 so when Rook skids to a halt we're `4u` away,
            //       NOT `18u` away!
            //     - On `RookSkid`/`RookCollide` (`Recovery`), arm `punish_steps = 30, punish_swings = 6` (`5-6` hits!)
            if let Some(ri) = cw_rook_idx {
                let rm = mobs[ri];
                if (rm.anim == UnifiedAnim::Recovery as u8 && rm.st_el < 0.35 && self.punish_sp != rm.sp as u8)
                    || (rm.anim == UnifiedAnim::Recovery as u8 && self.punish_ticks == 0)
                {
                    self.punish_ticks = 90;
                    self.punish_swings_left = 6;
                    self.punish_sp = rm.sp as u8;
                }
                let rook_safe_window = rm.anim == UnifiedAnim::Recovery as u8
                    || (rm.anim == UnifiedAnim::Move as u8 && rm.fdot < -0.15)
                    || (self.punish_ticks > 0 && self.punish_swings_left > 0 && self.punish_sp == rm.sp as u8);
                // In 1v1 Rook (`clockwork_count == 1`), sidestep pawing Rook with consistent `self.orbit_sign`.
                if clockwork_count == 1 && rm.anim == UnifiedAnim::Windup as u8 && rm.dist < 11.0 {
                    let d = rm.dist.max(0.1);
                    let lx = -rm.rz / d * self.orbit_sign;
                    let lz = rm.rx / d * self.orbit_sign;
                    let dp = pick_lit_dir(lx - (rm.rx / d) * 0.15, lz - (rm.rz / d) * 0.15, true, 0.20, dodge_light_clamp);
                    let cp = if dp > 0 { ray_clr[(dp - 1) as usize] } else { 0.0 };
                    if cp < 0.20 {
                        self.orbit_sign = -self.orbit_sign;
                        let dn = pick_lit_dir(-lx - (rm.rx / d) * 0.15, -lz - (rm.rz / d) * 0.15, true, 0.20, dodge_light_clamp);
                        return PolicyAction::new(dn, VerbAction::None);
                    }
                    return PolicyAction::new(dp, VerbAction::None);
                }
                // Never walk inside Rook's `<= 2.5u` instant quick-ram when Rook is off cooldown!
                if !rook_safe_window
                    && rm.anim != UnifiedAnim::AttackActive as u8
                    && rm.dist < 4.2
                    && !(swing_active && swing_el < 0.25)
                {
                    let d = rm.dist.max(0.1);
                    return PolicyAction::new(
                        pick_lit_dir(-rm.rx / d, -rm.rz / d, true, 0.20, dodge_light_clamp),
                        VerbAction::None,
                    );
                }
                // Lone Rook 1v1 (`clockwork_count == 1`): chase behind RookCharge once clear of its lane,
                // then unload `5-6` hits inside Rook's full `3.0s` cooldown (~35-45s Axe kill, ~20s Hambat kill!)
                if clockwork_count == 1 {
                    if swing_active && swing_el < 0.25 {
                        return PolicyAction::HOLD;
                    }
                    if self.punish_sp == rm.sp as u8 && self.punish_swings_left == 0 && swing_el >= 0.25 {
                        self.punish_ticks = 0;
                        let d = rm.dist.max(0.1);
                        return PolicyAction::new(
                            pick_lit_dir(-rm.rx / d, -rm.rz / d, true, 0.20, dodge_light_clamp),
                            VerbAction::None,
                        );
                    }
                    // While Rook is charging AWAY from us (`AttackActive` & `urgent_dodge == false`, meaning
                    // we are already clear/behind its lane!), sprint right behind it in daylight/glowberry
                    // so we close the 20u skid gap (`49s` Axe kill on `30`!); in dark stationary-lantern caves
                    // (`31`), stay inside our lantern light so Rook walks/charges right back to us!
                    if rm.anim == UnifiedAnim::AttackActive as u8
                        && rm.dist > 5.0
                        && (!needs_light || glow_lit)
                    {
                        return PolicyAction::new(pick_lit_dir(rm.rx, rm.rz, true, 0.30, false), VerbAction::None);
                    }
                    if rook_safe_window && rm.anim != UnifiedAnim::AttackActive as u8 {
                        if rm.can_atk && verb_mask[UTILITY_VERBS + rm.slot] {
                            if rm.dist <= 6.5 {
                                return PolicyAction::new(0, VerbAction::attack_slot(rm.slot));
                            }
                            let enforce_r = !(rm.dist > nearest_light_r + 1.5 && dark_secs < 2.0);
                            return PolicyAction::new(pick_lit_dir(rm.rx, rm.rz, true, 0.35, enforce_r), VerbAction::None);
                        }
                    }
                    if rm.dist > 6.8 && rm.anim != UnifiedAnim::AttackActive as u8 {
                        let enforce_r = !(rm.dist > nearest_light_r + 1.5 && dark_secs < 2.0);
                        return PolicyAction::new(pick_lit_dir(rm.rx, rm.rz, true, 0.35, enforce_r), VerbAction::None);
                    }
                    return PolicyAction::HOLD;
                }
            }
            // (b) `Bishop + Knight` (2-mob `46`) OR `Bishop + Knight + Rook` (3-mob `48`):
            //     isolate & melt Bishop FIRST (`900 HP`, zero melee attack, never kites away!),
            //     keeping Knight off our back (`knight_blocking_bishop`), while Section 3 & 12(a)
            //     keep Rook cleanly dodged! Once Bishop dies, `48` cleanly becomes `47` (`Knight + Rook`)!
            if let (Some(bi), Some(ki)) = (cw_bishop_idx, cw_knight_idx) {
                    let bm = mobs[bi];
                    let km = mobs[ki];
                    let knight_fleeing = km.anim == UnifiedAnim::Move as u8 && km.fdot < -0.15;
                    let knight_winding = km.anim == UnifiedAnim::Windup as u8
                        || (km.anim == UnifiedAnim::AttackActive as u8 && km.st_el < 0.50);
                    if knight_winding && km.dist < 4.8 {
                        let kd = km.dist.max(0.1);
                        return PolicyAction::new(
                            pick_lit_dir(-km.rx / kd, -km.rz / kd, true, 0.20, dodge_light_clamp),
                            VerbAction::None,
                        );
                    }
                    if swing_active && swing_el < 0.25 {
                        return PolicyAction::HOLD;
                    }
                    let kb_sep = (km.rx - bm.rx).hypot(km.rz - bm.rz);
                    let knight_blocking_bishop = !knight_fleeing
                        && km.anim != UnifiedAnim::Recovery as u8
                        && (km.dist < 4.5 || (cw_rook_idx.is_none() && kb_sep < 4.8 && km.dist < bm.dist + 2.5));
                    if knight_blocking_bishop {
                        if km.anim == UnifiedAnim::AttackActive as u8
                            && km.st_el >= 0.50
                            && km.can_atk
                            && verb_mask[UTILITY_VERBS + km.slot]
                            && km.dist <= 4.5
                        {
                            return PolicyAction::new(0, VerbAction::attack_slot(km.slot));
                        }
                        let kd = km.dist.max(0.1);
                        if km.dist > 3.6 && cw_rook_idx.is_none() {
                            return PolicyAction::new(pick_lit_dir(km.rx, km.rz, true, 0.30, false), VerbAction::None);
                        } else {
                            let bd = bm.dist.max(0.1);
                            return PolicyAction::new(
                                pick_lit_dir(-km.rx / kd - (bm.rx / bd) * 0.45, -km.rz / kd - (bm.rz / bd) * 0.45, true, 0.20, false),
                                VerbAction::None,
                            );
                        }
                    }
                    if bm.can_atk && verb_mask[UTILITY_VERBS + bm.slot] && !(bishop_blast_active && nearest_blast_d < 5.5) {
                        if bm.dist <= 6.5 {
                            return PolicyAction::new(0, VerbAction::attack_slot(bm.slot));
                        }
                        return PolicyAction::new(pick_lit_dir(bm.rx, bm.rz, true, 0.35, false), VerbAction::None);
                    }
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
                // In 3-mob Clockwork Trio (`48`: Bishop+Knight+Rook), kill front-running `Knight` FIRST
                // (`0` Knight hits like `47`!), then `Bishop`, then `Rook` last!
                SpeciesId::Knight | SpeciesId::KnightNightmare if cw_rook_idx.is_some() => prio += 360,
                SpeciesId::Bishop | SpeciesId::BishopNightmare => prio += 300,
                SpeciesId::Knight | SpeciesId::KnightNightmare => prio += 120,
                SpeciesId::Rook | SpeciesId::RookNightmare => prio -= 150,
                SpeciesId::SpiderSpitter => prio += 90,
                SpeciesId::Spider => prio += 85,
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
                    || (is_recovery && m.st_el < 0.25 && self.punish_ticks == 0)
                    || (matches!(m.sp, SpeciesId::Bishop | SpeciesId::BishopNightmare) && bishop_blast_rising);
                if rising_punish {
                    let (p_steps, p_swings) = self.punish_budget(m.sp, is_recovery, is_insulated);
                    self.punish_ticks = p_steps * TICKS_PER_ACTION;
                    self.punish_swings_left = p_swings;
                    self.punish_sp = m.sp as u8;
                    self.bait_retreat_ticks = 0;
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

            // Clockwork/group anti-sandwich rule: when fighting `Bishop` (`46`/`48`), NEVER let a non-fleeing
            // `Knight` stay `< 4.4u` (bait Knight into its 2.0s cooldown kite first, then hammer isolated Bishop!)
            // or a non-recovering `Rook` stay `< 4.5u`!
            if Some(i) != chosen_idx
                && threatening_near >= 2
                && m.anim != UnifiedAnim::Recovery as u8
                && !(m.anim == UnifiedAnim::Move as u8 && m.fdot < -0.15)
                && ((matches!(m.sp, SpeciesId::Knight | SpeciesId::KnightNightmare) && m.dist < 4.4)
                    || (matches!(m.sp, SpeciesId::Rook | SpeciesId::RookNightmare) && m.dist < 4.5)
                    || (matches!(
                        m.sp,
                        SpeciesId::Terrorbeak | SpeciesId::Nightmarebeak | SpeciesId::RuinsNightmare
                    ) && m.dist < 4.2 && m.fdot > 0.20))
            {
                let d = m.dist.max(0.1);
                flank_x -= m.rx / d;
                flank_z -= m.rz / d;
                flank_mob_closing = true;
            }

            let danger_r = match m.sp {
                SpeciesId::Frog => 3.75, // Stop right outside 3.5u tongue so Wilson punishes immediately before 1.0s CD!
                SpeciesId::Bee | SpeciesId::Killerbee => 2.2, // Exact 1.1u hit reach -> tight swarm kite!
                SpeciesId::RuinsNightmare => 5.0,
                SpeciesId::SpiderWarrior | SpeciesId::SpiderDropper => 7.2,
                SpeciesId::SpiderSpitter => 12.5,
                SpeciesId::Slurper => 8.0,
                // In 1v1 Rook, sidestep immediately at `< 11u` (6/6 @ 1.0h); in multi-mob `47`/`48`,
                // Section 3 handles Rook's exact charge lane while `< 5.2u` blocks close quick-rams!
                SpeciesId::Rook | SpeciesId::RookNightmare => if threatening_near <= 1 { 11.0 } else { 5.2 },
                SpeciesId::Worm => 4.8,
                SpeciesId::Tallbird => 4.6,
                _ => 4.6,
            };
            if in_danger_windup && m.dist < danger_r {
                let d = m.dist.max(0.1);
                // CRITICAL: `SpiderSpitter` ONLY does melee at strict `< 2.0u` (`mobs.rs:1886`)!
                // At `>= 1.95u`, ALWAYS strafe STRICTLY perpendicular (`orbit_sign`) at full 6 u/s so 20 u/s spit whiffs!
                let use_perp = Self::is_linear_lunger_or_ranged(m.sp)
                    && !(m.sp == SpeciesId::SpiderSpitter && m.dist < 1.95);
                let (wx, wz) = if matches!(m.sp, SpeciesId::Werepig | SpeciesId::Frankenpig) && tps <= 2 {
                    // `rev 15` (`#614` §2): Against locked-facing `180°` Werepig/Frankenpig lunge:
                    // if caught right beside flank (`fwd <= 1.55`), slice past shoulder (`dfwd < 0`);
                    // otherwise hold diagonal-outward (`~25°` off radial, `5.4+ u/s` away + off centerline)
                    // so `1.37-1.77u` forward lunge ALWAYS whiffs at `4.2-4.6u >> 3.5u` even at `100±25ms` RTT!
                    let px_rel = -m.rx;
                    let pz_rel = -m.rz;
                    let lx = -m.fsin;
                    let lz = m.fcos;
                    let fwd = px_rel * m.fcos + pz_rel * m.fsin;
                    let lat = px_rel * lx + pz_rel * lz;
                    let side_pref = if lat.abs() > 0.12 {
                        if lat >= 0.0 { 1.0 } else { -1.0 }
                    } else {
                        self.orbit_sign
                    };
                    let (perp_w, along_w) = if fwd <= 1.55 {
                        (0.85, -0.52)
                    } else {
                        (0.42, 0.91)
                    };
                    let cand_p = if m.sp == SpeciesId::Frankenpig && fwd > 1.55 {
                        // Pure radial outward vs 11f Frankenpig lunge -> literal max 6.0 u/s radial exit!
                        (-m.rx / d, -m.rz / d)
                    } else {
                        (lx * side_pref * perp_w + m.fcos * along_w, lz * side_pref * perp_w + m.fsin * along_w)
                    };
                    let probe = pick_lit_dir(cand_p.0, cand_p.1, true, 0.15, dodge_light_clamp);
                    if probe > 0 && ray_clr[(probe - 1) as usize] < 0.16 {
                        self.orbit_sign = -self.orbit_sign;
                        (-lx * side_pref * perp_w + m.fcos * along_w, -lz * side_pref * perp_w + m.fsin * along_w)
                    } else {
                        cand_p
                    }
                } else if m.sp == SpeciesId::SpiderSpitter && use_perp {
                    let lx = -m.rz / d * self.orbit_sign;
                    let lz = m.rx / d * self.orbit_sign;
                    let probe = pick_lit_dir(lx, lz, true, 0.15, dodge_light_clamp);
                    if probe > 0 && ray_clr[(probe - 1) as usize] < 0.16 {
                        self.orbit_sign = -self.orbit_sign;
                        (-lx, -lz)
                    } else {
                        (lx, lz)
                    }
                } else if use_perp {
                    let lx = -m.rz / d;
                    let lz = m.rx / d;
                    let dp = pick_lit_dir(lx - (m.rx / d) * 0.25, lz - (m.rz / d) * 0.25, true, 0.45, dodge_light_clamp);
                    let dn = pick_lit_dir(-lx - (m.rx / d) * 0.25, -lz - (m.rz / d) * 0.25, true, 0.45, dodge_light_clamp);
                    let cp = if dp > 0 { ray_clr[(dp - 1) as usize] } else { 0.0 };
                    let cn = if dn > 0 { ray_clr[(dn - 1) as usize] } else { 0.0 };
                    if cp >= cn {
                        (lx - (m.rx / d) * 0.25, lz - (m.rz / d) * 0.25)
                    } else {
                        (-lx - (m.rx / d) * 0.25, -lz - (m.rz / d) * 0.25)
                    }
                } else {
                    // Pure radial retreat exits 180° melee arcs & 3.5u/4.0u hit ranges FASTEST!
                    // `rev 7`: for `Tallbird` (`32u` nest leash), curve gently back toward home when
                    // drifted >16u from episode start so Wilson kites circularly inside the nest leash!
                    let (mut rx0, mut rz0) = (-m.rx / d, -m.rz / d);
                    if m.sp == SpeciesId::Tallbird {
                        let home_d = self.pos_x.hypot(self.pos_z);
                        if home_d > 16.0 {
                            rx0 += (-self.pos_x / home_d) * 0.55;
                            rz0 += (-self.pos_z / home_d) * 0.55;
                        }
                    } else if m.sp == SpeciesId::Beefalo {
                        let home_d = self.pos_x.hypot(self.pos_z);
                        if home_d > 14.0 {
                            rx0 += (-self.pos_x / home_d) * 0.60;
                            rz0 += (-self.pos_z / home_d) * 0.60;
                        }
                        if let Some((_, lrx, lrz, ld, _, _)) = best_urgent_loot {
                            if ld > 6.5 {
                                rx0 += (lrx / ld) * 0.72;
                                rz0 += (lrz / ld) * 0.72;
                            }
                        }
                    } else if let Some((_, lrx, lrz, ld, _, _)) = best_urgent_loot {
                        if ld > 8.0 {
                            rx0 += (lrx / ld) * 0.55;
                            rz0 += (lrz / ld) * 0.55;
                        }
                    }
                    (rx0, rz0)
                };
                evade_x += wx * 2.5;
                evade_z += wz * 2.5;
                must_dodge_mob = true;
            }
        }

        if must_dodge_mob {
            self.punish_ticks = 0;
            self.punish_swings_left = 0;
            self.bait_retreat_ticks = 0;
            // `rev 15`: Never trap Wilson inside a 4.7u lantern cage during an active mob windup dodge
            // while `dark_secs < 2.0` (Charlie can't strike until 5.0s; stepping 1.5u out for 0.3s dodges
            // Tallbird cleanly, then Wilson steps straight back into lantern light on punish!).
            let mob_dodge_light = dark_secs >= 2.0 || (dodge_light_clamp && nearest_light_r >= 4.95);
            let (tx, tz) = if mob_dodge_light {
                light_tether(evade_x, evade_z)
            } else {
                (evade_x, evade_z)
            };
            let mv = pick_lit_dir(tx, tz, true, 0.15, mob_dodge_light);
            if has_speed_item && !hands_speed && stationary_safe && verb_mask[VerbAction::EquipSpeedItem as usize] {
                return PolicyAction::new(mv, VerbAction::EquipSpeedItem);
            }
            return PolicyAction::new(mv, VerbAction::None);
        }

        // 15. Do NOT abort our own F1..F7 swing (unless urgent/mob dodge already fired above)!
        if swing_active && swing_el < 0.25 {
            return PolicyAction::HOLD;
        }

        // Anti-sandwich step-back if a flanking Knight/Rook is right on our tail while targeting Bishop!
        if flank_mob_closing {
            let (tx, tz) = if dodge_light_clamp {
                light_tether(flank_x, flank_z)
            } else {
                (flank_x, flank_z)
            };
            return PolicyAction::new(pick_lit_dir(tx, tz, true, 0.25, dodge_light_clamp), VerbAction::None);
        }

        // 16. Execute clean RTT-Lead Touch-and-Go Bait & Rising-Edge Punish on `chosen_idx`!
        if let Some(ci) = chosen_idx {
            let m = mobs[ci];
            // If mob is actively FLEEING away from Wilson (`fdot < -0.15` while moving — e.g. panicked `<33%` bunnyman
            // or cooldown-kiting knight/merm/pigman/snurtle!) OR locked in harmless `Recovery` (taunt / RookSkid / RookCollide!),
            // NEVER bait-retreat — punish directly!
            // CRITICAL (`47`/`48` Knight DPS fix): when we catch a cooldown-fleeing `Knight` after a Rook dodge,
            // arm a 3-swing punish window (`punish_steps = 14, punish_swings_left = 3`) so Knight's `17f` HitFlinch
            // after Swing #1 doesn't drop `mob_fleeing` and make Wilson retreat after only 1 hit!
            let mob_fleeing = m.anim == UnifiedAnim::Move as u8 && m.fdot < -0.15;
            if ((clockwork_count >= 2 && mob_fleeing && m.st_el < 0.45)
                || (m.anim == UnifiedAnim::Recovery as u8 && m.st_el < 1.35))
                && matches!(m.sp, SpeciesId::Knight | SpeciesId::KnightNightmare)
                && self.punish_ticks == 0
                && self.bait_retreat_ticks == 0
            {
                self.punish_ticks = if mob_fleeing { 24 } else { 33 };
                self.punish_swings_left = 2;
                self.punish_sp = m.sp as u8;
            }
            let mob_in_taunt_or_skid = m.anim == UnifiedAnim::Recovery as u8
                && match m.sp {
                    SpeciesId::Tallbird => m.st_el < 0.70, // Never greed Swing #3 at the tail of Tallbird's taunt!
                    SpeciesId::Knight | SpeciesId::KnightNightmare => m.st_el < 1.35,
                    SpeciesId::Rook | SpeciesId::RookNightmare => m.st_el < 1.15,
                    SpeciesId::SpiderSpitter => m.st_el < 0.75,
                    SpeciesId::Slurper => m.st_el < 1.40,
                    _ => false,
                };
            // `rev 7`: Knight has retroactive `2.0s` super-armor during `RunAway`, so do NOT let
            // `mob_fleeing` bypass `punish_swings_left == 0` retreat (otherwise Wilson chases into
            // Knight's `t=2.0s` instant turnaround counter!).
            let mob_fleeing_exempt =
                mob_fleeing && !matches!(m.sp, SpeciesId::Knight | SpeciesId::KnightNightmare);
            let bait_required = Self::needs_bait_and_punish(m.sp)
                && !m.sleeping
                && !mob_fleeing_exempt
                && !mob_in_taunt_or_skid;
            let needs_initial_poke = !m.tgt_p && !m.hostile;
            let charged_goat_late =
                m.sp == SpeciesId::LightningGoatCharged && !is_insulated && self.punish_ticks < 18;
            let in_punish = !bait_required
                || needs_initial_poke
                || (self.punish_ticks > 0
                    && self.punish_swings_left > 0
                    && self.punish_sp == m.sp as u8
                    && !charged_goat_late);

            // On `Werepig` (`2.0s` CD, 15f windup -> 1.47s post-F16), `Frankenpig` (`11f` windup -> 1.60s post-F12),
            // and `15 Hz` `Tallbird` (`2.0s` CD), cancel late swings (including late walk-ins while `!swing_active`!)
            // whenever `pig_cd_rem` is too tight to land a hit AND exit past `3.5u` cleanly!
            let pig_cd_rem = (2.0 - m.secs_since_last_atk).max(0.0);
            let pig_swing_done = !swing_active || swing_el >= 0.25;
            let werepig_too_late = m.sp == SpeciesId::Werepig
                && tps <= 2
                && pig_cd_rem < (0.68 + self.nominal_rtt_s)
                && pig_swing_done;
            let franken_too_late = m.sp == SpeciesId::Frankenpig
                && tps <= 2
                && pig_cd_rem < (0.50 + self.nominal_rtt_s)
                && pig_swing_done;
            let fast_pig_late_cancel = in_punish
                && (werepig_too_late
                    || franken_too_late
                    || (((m.sp == SpeciesId::Werepig && self.punish_ticks < 18)
                        || (m.sp == SpeciesId::Tallbird && self.ticks_per_step <= 2 && self.punish_ticks < 16))
                        && self.punish_swings_left == 1
                        && swing_el >= 0.25));
            if bait_required
                && !needs_initial_poke
                && ((self.punish_swings_left == 0 && swing_el >= 0.25) || fast_pig_late_cancel)
            {
                self.punish_ticks = 0;
                self.punish_swings_left = 0;
                let d = m.dist.max(0.1);
                let (mut wx, mut wz) = if matches!(m.sp, SpeciesId::Werepig | SpeciesId::Frankenpig) && tps <= 2 {
                    // `rev 15`: Fast outward disengage + gentle home tether (never back into an arena wall!)
                    let ux = m.rx / d;
                    let uz = m.rz / d;
                    let tx = -uz * self.orbit_sign;
                    let tz = ux * self.orbit_sign;
                    let (mut dx0, mut dz0) = if m.sp == SpeciesId::Frankenpig {
                        (-ux, -uz)
                    } else {
                        (tx * 0.34 - ux * 0.94, tz * 0.34 - uz * 0.94)
                    };
                    let hd = self.pos_x.hypot(self.pos_z);
                    if hd > 15.0 {
                        dx0 += (-self.pos_x / hd) * 0.45;
                        dz0 += (-self.pos_z / hd) * 0.45;
                    }
                    (dx0, dz0)
                } else {
                    (-m.rx / d, -m.rz / d)
                };
                if let Some((_, lrx, lrz, ld, _, _)) = best_urgent_loot {
                    if ld > 7.5 {
                        wx += (lrx / ld) * 0.55;
                        wz += (lrz / ld) * 0.55;
                    }
                }
                self.bait_retreat_ticks = match m.sp {
                    SpeciesId::Knight | SpeciesId::KnightNightmare => 12,
                    SpeciesId::Werepig | SpeciesId::Frankenpig => if tps <= 2 { 12 } else { 12 },
                    _ => 15,
                };
                self.bait_retreat_dx = wx;
                self.bait_retreat_dz = wz;
                let (tx, tz) = if dodge_light_clamp {
                    light_tether(wx, wz)
                } else {
                    (wx, wz)
                };
                return PolicyAction::new(pick_lit_dir(tx, tz, true, 0.15, dodge_light_clamp), VerbAction::None);
            }

            if in_punish {
                // If holding Cane while closing in to punish (`<= 6.5u`), swap instantly to best melee weapon!
                if hands_speed && m.dist <= 6.5 && verb_mask[VerbAction::EquipBestWeapon as usize] {
                    let mv = if m.dist > 2.5 { pick_lit_dir(m.rx, m.rz, true, 0.25, false) } else { 0 };
                    return PolicyAction::new(mv, VerbAction::EquipBestWeapon);
                }
                // Never sprint straight into an active `18f` lingering Bishop blast right in front of us!
                if matches!(m.sp, SpeciesId::Bishop | SpeciesId::BishopNightmare)
                    && bishop_blast_active
                    && nearest_blast_d < 5.5
                {
                    return PolicyAction::HOLD;
                }
                // `rev 7` (`#209`): Against a retreating `Knight` (`5.0 u/s` `RunAway` with retroactive
                // `2.0s` super-armor!), step inside `<= 1.85u` early in cooldown (`punish_steps >= 5`)
                // BEFORE swinging so Wilson doesn't stop at `2.50u` and whiff F8 as Knight walks out!
                if matches!(m.sp, SpeciesId::Knight | SpeciesId::KnightNightmare)
                    && mob_fleeing
                    && self.punish_ticks >= 15
                    && m.dist > 1.85
                    && m.dist <= 6.5
                {
                    return PolicyAction::new(pick_lit_dir(m.rx, m.rz, true, 0.15, false), VerbAction::None);
                }
                // CRITICAL (`rev 6` RTT fix): sending `(mv != 0, AttackSlot)` while approaching inside
                // `6.5u` ABORTS our own in-flight `F1..F7` swing `185ms` later on the server!
                // Sending `(mv = 0, AttackSlot)` lets `LocoMotor` sprint straight in at `6.0 u/s` AND
                // swing on the exact first tick `d <= reach` with ZERO self-cancellation!
                if m.dist <= 6.5 {
                    return PolicyAction::new(0, VerbAction::attack_slot(m.slot));
                }
                // Equip Walking Cane when chasing down a skittish fleeing Normal Volt Goat (`6.67 u/s`)!
                if m.sp == SpeciesId::LightningGoat
                    && !m.tgt_p
                    && has_speed_item
                    && !hands_speed
                    && stationary_safe
                    && verb_mask[VerbAction::EquipSpeedItem as usize]
                {
                    let mv = pick_lit_dir(m.rx, m.rz, true, 0.25, false);
                    return PolicyAction::new(mv, VerbAction::EquipSpeedItem);
                }
                // Don't trap Wilson inside a distant stale lantern circle if target is out of reach & dark_secs < 2.0,
                // EXCEPT when a non-clockwork mob is chasing us beside a >=4.5u campfire/torch — stay lit!
                let tether_campfire = clamp_in_light
                    && m.tgt_p
                    && nearest_light_r >= 4.5
                    && !m.sp.is_chess();
                let enforce_chase_light = tether_campfire
                    || !(m.dist > nearest_light_r + 1.5 && dark_secs < 2.0);
                return PolicyAction::new(pick_lit_dir(m.rx, m.rz, true, 0.40, enforce_chase_light), VerbAction::None);
            } else {
                // Continue decisive PURE-RADIAL touch-and-go retreat if currently pulling back from a bait touch!
                let safe_pull_d = match m.sp {
                    SpeciesId::RuinsNightmare => 5.6,
                    SpeciesId::Frankenpig => 5.6,
                    SpeciesId::Tallbird | SpeciesId::Werepig => 5.4,
                    SpeciesId::Terrorbeak | SpeciesId::Nightmarebeak => 5.4,
                    SpeciesId::Knight | SpeciesId::KnightNightmare => 4.2,
                    SpeciesId::SpiderSpitter => 5.5,
                    _ => 4.8,
                };
                if self.bait_retreat_ticks > 0 && m.dist < safe_pull_d {
                    let (tx, tz) = if dodge_light_clamp {
                        light_tether(self.bait_retreat_dx, self.bait_retreat_dz)
                    } else {
                        (self.bait_retreat_dx, self.bait_retreat_dz)
                    };
                    return PolicyAction::new(pick_lit_dir(tx, tz, true, 0.15, dodge_light_clamp), VerbAction::None);
                }
                self.bait_retreat_ticks = 0;

                // SpiderSpitter special bait: back out past `4.5u` first (no melee bite!), then strafe perpendicular until spit!
                if m.sp == SpeciesId::SpiderSpitter {
                    let d = m.dist.max(0.1);
                    if m.dist < 4.4 {
                        return PolicyAction::new(pick_lit_dir(-m.rx / d, -m.rz / d, true, 0.15, dodge_light_clamp), VerbAction::None);
                    }
                    let lx = -m.rz / d * self.orbit_sign;
                    let lz = m.rx / d * self.orbit_sign;
                    let rad_in = if m.dist > 8.5 { 0.7 } else { 0.05 };
                    let wx = lx + (m.rx / d) * rad_in;
                    let wz = lz + (m.rz / d) * rad_in;
                    return PolicyAction::new(pick_lit_dir(wx, wz, true, 0.35, dodge_light_clamp), VerbAction::None);
                }

                // `rev 15`: For `Werepig` (`7.0 u/s`) / `Frankenpig` (`0.8 u/s` slow walk -> `9.0 u/s` ramp!):
                // - When pig is sprinting fast (`mob_spd >= 4.5`), NEVER turn head-first back into it at `d < 4.7u` —
                //   hold diagonal-outward motion so it hits `d <= 3.5u` while Wilson ALREADY moves away at `5.5+ u/s`!
                // - When `Frankenpig` is in its `0.8 u/s` slow walk (`mob_spd < 4.5`, after hit/attack), close right
                //   into `3.45 + lead * v_close` (`~4.1u`) to trigger its `11f` lunge immediately (zero regen stall!),
                //   then step outward cleanly for `0`-hit `2`-swing punish!
                if matches!(m.sp, SpeciesId::Werepig | SpeciesId::Frankenpig) && tps <= 2 && m.tgt_p {
                    let d = m.dist.max(0.1);
                    let ux = m.rx / d;
                    let uz = m.rz / d;
                    let tx = -uz * self.orbit_sign;
                    let tz = ux * self.orbit_sign;
                    let mob_spd = m.vx.hypot(m.vz);
                    let (mut ax, mut az) = if m.sp == SpeciesId::Werepig || mob_spd >= 2.0 {
                        if m.dist < 4.7 {
                            (tx * 0.34 - ux * 0.94, tz * 0.34 - uz * 0.94)
                        } else if m.dist < 5.8 {
                            (tx * 0.94 + ux * 0.34, tz * 0.94 + uz * 0.34)
                        } else {
                            (ux * 0.85 + tx * 0.52, uz * 0.85 + tz * 0.52)
                        }
                    } else {
                        // Slow-walking Frankenpig (`0.8 u/s`): stage cleanly at `4.25..4.55u` until `2.0s` CD
                        // nearly ends (`secs_since_last_atk >= 1.78`), THEN touch `3.14 + lead_p * v_close`
                        // (flooring `v_close` at `6.0 + mob_spd` so RTT-delayed `obs[3..5]` never under-leads!)
                        // and step PURE radially outward (`3.25 + 2.20 - 1.37 = 4.08u >> 3.50u` -> 0-hit whiff!).
                        let lead_p = (self.nominal_rtt_s + 0.70 * step_dt).clamp(0.07, 0.26);
                        let raw_vc = (((pvx - m.vx) * m.rx + (pvz - m.vz) * m.rz) / d).clamp(0.0, 10.0);
                        let v_close = raw_vc.max(6.0 + mob_spd);
                        let touch_r = (3.20 + lead_p * v_close).clamp(3.28, 4.30);
                        let pull_r = (4.25 + lead_p * 1.2).clamp(4.28, 4.75);
                        if m.secs_since_last_atk < 1.78 {
                            if m.dist < 4.25 {
                                (-ux, -uz)
                            } else if m.dist > 4.65 {
                                (ux * 0.65 + tx * 0.76, uz * 0.65 + tz * 0.76)
                            } else {
                                (tx, tz)
                            }
                        } else if self.bait_retreat_ticks > 0 && m.dist < pull_r {
                            (-ux, -uz)
                        } else if m.dist > touch_r {
                            self.bait_retreat_ticks = 0;
                            (ux, uz)
                        } else {
                            self.bait_retreat_ticks = 6;
                            self.bait_retreat_dx = -ux;
                            self.bait_retreat_dz = -uz;
                            (-ux, -uz)
                        }
                    };
                    let hd = self.pos_x.hypot(self.pos_z);
                    if hd > 15.0 && m.dist >= 4.2 && m.dist < 5.8 {
                        ax += (-self.pos_x / hd) * 0.45;
                        az += (-self.pos_z / hd) * 0.45;
                    }
                    let enforce_pig_light = dodge_light_clamp || !(m.dist > nearest_light_r + 1.5 && dark_secs < 2.0);
                    return PolicyAction::new(pick_lit_dir(ax, az, true, 0.25, enforce_pig_light), VerbAction::None);
                }

                // Exact 1D RTT-lead kinematics (`rev 6` / `rev 15`): predict distance after RTT + half-step
                // quantization using ACTUAL radial closing speed `raw_v_close = ((pvx-mvx)*rx + (pvz-mvz)*rz)/d`!
                let d_safe = m.dist.max(0.1);
                let raw_v_close = (((pvx - m.vx) * m.rx + (pvz - m.vz) * m.rz) / d_safe).clamp(0.0, 16.0);
                let (trigger_r, lead_s_base) = match m.sp {
                    SpeciesId::RuinsNightmare => (3.85, 0.195),
                    SpeciesId::SpiderWarrior | SpeciesId::SpiderDropper => (5.0, 0.180),
                    SpeciesId::Slurper => (6.2, 0.180),
                    SpeciesId::Rook | SpeciesId::RookNightmare => (4.50, 0.160),
                    SpeciesId::Terrorbeak | SpeciesId::Nightmarebeak => (3.25, 0.200),
                    SpeciesId::Frankenpig => (3.45, 0.215),
                    SpeciesId::Werepig => (3.20, 0.215),
                    SpeciesId::Tallbird => (2.90, 0.215),
                    SpeciesId::LightningGoat | SpeciesId::LightningGoatCharged => (2.90, 0.195),
                    SpeciesId::Slurtle => (2.75, 0.175),
                    SpeciesId::Knight | SpeciesId::KnightNightmare => (2.85, 0.175),
                    _ => (2.85, 0.185),
                };
                let lead_s = if tps == TICKS_PER_ACTION && (self.nominal_rtt_s - 0.185).abs() <= 1e-6 {
                    lead_s_base
                } else {
                    let lead_delta = (self.nominal_rtt_s - 0.185) + 0.5 * (step_dt - ACTION_DT);
                    (lead_s_base + lead_delta).clamp(0.02, 0.45)
                };
                let bait_touch_r = trigger_r + lead_s * raw_v_close;
                let tether_campfire = clamp_in_light
                    && m.tgt_p
                    && nearest_light_r >= 4.5
                    && !m.sp.is_chess();
                let enforce_approach_light = dodge_light_clamp
                    || tether_campfire
                    || !(m.dist > nearest_light_r + 1.5 && dark_secs < 2.0);
                if m.dist > bait_touch_r {
                    // For `Tallbird` / `Werepig` / `Frankenpig`: curved shoulder-offset approach inside `5.4u`
                    // pre-positions Wilson off-center so `180°` pig lunges whiff straight past Wilson's shoulder!
                    let short_windup_curve = matches!(
                        m.sp,
                        SpeciesId::Tallbird | SpeciesId::Werepig | SpeciesId::Frankenpig
                    ) && m.dist <= 5.4;
                    let (ax, az) = if short_windup_curve {
                        let d = m.dist.max(0.1);
                        let ux = m.rx / d;
                        let uz = m.rz / d;
                        let tx = -uz * self.orbit_sign;
                        let tz = ux * self.orbit_sign;
                        (ux * 0.48 + tx * 0.88, uz * 0.48 + tz * 0.88)
                    } else {
                        (m.rx, m.rz)
                    };
                    return PolicyAction::new(pick_lit_dir(ax, az, true, 0.30, enforce_approach_light), VerbAction::None);
                } else {
                    let d = m.dist.max(0.1);
                    let (mut wx, mut wz) = if matches!(m.sp, SpeciesId::Werepig | SpeciesId::Frankenpig) && tps <= 2 {
                        // `rev 15`: `55°` tangential-outward shoulder-sidestep bait around `180°` lunge cone!
                        let lx = -m.rz / d * self.orbit_sign;
                        let lz = m.rx / d * self.orbit_sign;
                        (lx * 0.78 - (m.rx / d) * 0.62, lz * 0.78 - (m.rz / d) * 0.62)
                    } else if Self::is_linear_lunger_or_ranged(m.sp) {
                        (-m.rz / d * self.orbit_sign - (m.rx / d) * 0.45, m.rx / d * self.orbit_sign - (m.rz / d) * 0.45)
                    } else {
                        // PURE radial retreat exits 360° melee hit arcs at full 6.0 u/s!
                        (-m.rx / d, -m.rz / d)
                    };
                    if let Some((_, lrx, lrz, ld, _, _)) = best_urgent_loot {
                        if ld > 6.5 {
                            wx += (lrx / ld) * 0.72;
                            wz += (lrz / ld) * 0.72;
                        }
                    } else if m.sp == SpeciesId::Beefalo {
                        let home_d = self.pos_x.hypot(self.pos_z);
                        if home_d > 14.0 {
                            wx += (-self.pos_x / home_d) * 0.60;
                            wz += (-self.pos_z / home_d) * 0.60;
                        }
                    }
                    self.bait_retreat_ticks = match m.sp {
                        SpeciesId::Tallbird => 18,
                        SpeciesId::Werepig | SpeciesId::Frankenpig => if tps <= 2 { 9 } else { 18 },
                        SpeciesId::RuinsNightmare => 15,
                        SpeciesId::Knight | SpeciesId::KnightNightmare => 6,
                        _ => 12,
                    };
                    self.bait_retreat_dx = wx;
                    self.bait_retreat_dz = wz;
                    let (tx, tz) = if dodge_light_clamp {
                        light_tether(wx, wz)
                    } else {
                        (wx, wz)
                    };
                    return PolicyAction::new(pick_lit_dir(tx, tz, true, 0.15, dodge_light_clamp), VerbAction::None);
                }
            }
        }

        // 17. No currently attackable mob (shelled snurtle/slurtle/hider, underground mole, or unseen dark mob):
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
            // `rev 12`: If an unseen mob in darkness is already chasing us beside a stationary campfire/torch,
            // return to our light circle so it enters vision instead of wandering into darkness!
            if needs_light && !m.can_atk && m.tgt_p && nearest_light_d < 16.0 && nearest_light_r >= 4.0 {
                let mv = pick_safe_dir(nearest_light_rx, nearest_light_rz, true, 0.35, true);
                if !in_light && !hands_torch && !hands_lantern {
                    if verb_mask[VerbAction::EquipLantern as usize] {
                        return PolicyAction::new(mv, VerbAction::EquipLantern);
                    }
                    if verb_mask[VerbAction::EquipTorch as usize] {
                        return PolicyAction::new(mv, VerbAction::EquipTorch);
                    }
                }
                return PolicyAction::new(mv, VerbAction::None);
            }
            if m.dist > 2.5 {
                let mv = pick_safe_dir(m.rx, m.rz, true, 0.7, true);
                if needs_light && !m.can_atk && !hands_torch && !hands_lantern && !glow_lit {
                    if verb_mask[VerbAction::EquipLantern as usize] {
                        return PolicyAction::new(mv, VerbAction::EquipLantern);
                    }
                    if verb_mask[VerbAction::EquipTorch as usize] {
                        return PolicyAction::new(mv, VerbAction::EquipTorch);
                    }
                }
                return PolicyAction::new(mv, VerbAction::None);
            }
        }

        PolicyAction::HOLD
    }
}
