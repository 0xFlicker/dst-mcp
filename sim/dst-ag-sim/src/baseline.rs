//! Clean scripted baseline policy consuming **STRICTLY** the 196-float client-visible
//! observation vector `[f32; OBS_DIM]` (zero hidden AG HP, zero RNG peeking, zero server
//! shortcuts).
//!
//! Tactics (all legal under 180 ms Lag-Comp-OFF RTT):
//! 1. Anchor Wilson's frame strictly to observed permanent `pillar_ruins` positions so
//!    `recentlycharged` pillar cooldowns never drift.
//! 2. During `paw_loop`, hold behind a ready pillar, slip into reachable nearby cover, or
//!    maximize straight-away `D_launch` into open space before sending a pre-launch
//!    perpendicular sprint (`ag_el >= 1.18s`, arriving right before `1.45s` launch).
//! 3. During Phase 2 `jump_atk_pre`, wait until just before the exact `1.00s` lock, then
//!    sprint strictly perpendicular to clear both GroundPound Ring 1 (4.0u) and Ring 2 (5.35u).
//! 4. Keep sanity high by cleanly kiting and killing Crawling Horrors (bait strike -> punish
//!    inside the `SGshadowcreature` `animqueueover` 0.54–1.10s window so they do not teleport),
//!    suppressing Terrorbeak spawns and keeping blue caps strictly for HP emergencies.

use crate::config::{
    ACTION_DT, AG_BURN_LIGHT_RADIUS, AG_BURN_SECS, DT, GLOWBERRY_DURATION_SECS, GLOWBERRY_MAX_RADIUS,
    LANTERN_MAX_RADIUS, LANTERN_MIN_RADIUS, OBS_DIM, TORCH_SKILL_LIGHT_RADIUS,
};
use crate::latency::{PolicyAction, VerbAction};
use crate::obs::{OFF_AG, OFF_ARENA_OBJ, OFF_LIGHTS, OFF_PILLARS, OFF_SHADOWS, OFF_SPIDERS, OFF_TENTACLES, OFF_TORCHES};

#[derive(Clone, Copy)]
struct PilObs {
    rx: f32,
    rz: f32,
    perm: bool,
    falling: bool,
    barrier: bool,
}

#[derive(Clone, Copy)]
struct ShObs {
    rx: f32,
    rz: f32,
    beak: bool,
    atk: bool,
    atk_el: f32,
    can_hit: bool,
    dist: f32,
}

#[derive(Clone, Debug, Default)]
pub struct ScriptedBaseline {
    prev_ag_anim: usize,
    leap_dodge_dir: u8,
    charge_dodge_dir: u8,
    paw_launch_dir: u8,
    stun_ring2_rem: f32,
    elapsed_t: f32,
    pick_lantern_cd: f32,
    pick_approach_active: bool,
    pick_stall_t: f32,
    pick_detour_rem: f32,
    ground_lantern_extinguished: bool,
    ag_burn_until: f32,
    pick_sent_wait: f32,
    pick_saw_response: bool,
    pick_sent_dist: f32,
    pick_unconfirmed_cd: f32,
    drop_lantern_cd: f32,
    shadow_atk_cd: f32,
    shadow_swing_hold: f32,
    shadow_pursue_rem: f32,
    shadow_pursue_beak: bool,
    dropped_in_flight: bool,
    last_ag_dir: (f32, f32),
    /// Client-side position anchored to observed permanent `pillar_ruins` (zero drift).
    est_x: f32,
    est_z: f32,
    perm_anchors: Vec<(f32, f32)>,
    /// Client-observed recently slammed permanent pillars `(anchor_x, anchor_z, ready_at)`.
    pillar_cds: Vec<(f32, f32, f32)>,
    /// Post-stun rotation timer so Wilson pulls AG away from the cooling pillar.
    rotate_until: f32,
    rotate_target: Option<(f32, f32)>,
    /// Persistent CW (-1) / CCW (+1) orbital sign so Wilson never oscillates back into AG or Crawlers.
    orbit_sign: f32,
    /// Policy step wall-clock duration (`ticks_per_step * DT`; default `ACTION_DT = 0.1s` @ 10 Hz).
    step_dt: f32,
}

impl ScriptedBaseline {
    pub fn new() -> Self {
        Self {
            last_ag_dir: (0.0, 1.0),
            orbit_sign: 1.0,
            step_dt: ACTION_DT,
            ..Self::default()
        }
    }

    pub fn with_ticks_per_step(ticks_per_step: u32) -> Self {
        let mut s = Self::new();
        s.step_dt = (ticks_per_step.clamp(1, 6) as f32) * DT;
        s
    }

    #[inline]
    fn dt(&self) -> f32 {
        if self.step_dt > 0.0 { self.step_dt } else { ACTION_DT }
    }

    /// Reconcile `(est_x, est_z)` strictly against observed static permanent pillars.
    fn update_anchors(&mut self, vx: f32, vz: f32, pillars: &[PilObs]) {
        let sdt = self.dt();
        self.est_x += vx * 6.0 * sdt;
        self.est_z += vz * 6.0 * sdt;

        let mut sum_dx = 0.0f32;
        let mut sum_dz = 0.0f32;
        let mut matches = 0usize;
        for p in pillars {
            if !p.perm {
                continue;
            }
            let wx = self.est_x + p.rx;
            let wz = self.est_z + p.rz;
            let best = self
                .perm_anchors
                .iter()
                .map(|&(ax, az)| (((ax - wx).powi(2) + (az - wz).powi(2)).sqrt(), (ax, az)))
                .min_by(|a, b| a.0.total_cmp(&b.0));
            match best {
                Some((d, (ax, az))) if d <= 5.5 => {
                    sum_dx += ax - p.rx;
                    sum_dz += az - p.rz;
                    matches += 1;
                }
                _ if self.perm_anchors.len() < 4 => {
                    self.perm_anchors.push((wx, wz));
                    sum_dx += self.est_x;
                    sum_dz += self.est_z;
                    matches += 1;
                }
                _ => {}
            }
        }
        if matches > 0 {
            self.est_x = sum_dx / matches as f32;
            self.est_z = sum_dz / matches as f32;
        }
    }

    pub fn act(&mut self, obs: &[f32; OBS_DIM]) -> (PolicyAction, &'static str) {
        let sdt = self.dt();
        self.elapsed_t += sdt;
        self.stun_ring2_rem = (self.stun_ring2_rem - sdt).max(0.0);
        self.pick_lantern_cd = (self.pick_lantern_cd - sdt).max(0.0);
        self.pick_detour_rem = (self.pick_detour_rem - sdt).max(0.0);
        self.drop_lantern_cd = (self.drop_lantern_cd - sdt).max(0.0);
        self.shadow_atk_cd = (self.shadow_atk_cd - sdt).max(0.0);
        self.shadow_swing_hold = (self.shadow_swing_hold - sdt).max(0.0);
        self.shadow_pursue_rem = (self.shadow_pursue_rem - sdt).max(0.0);
        self.pillar_cds.retain(|&(_, _, until)| until > self.elapsed_t);

        let holding_swing = obs[7] > 0.5;
        let _ = holding_swing;
        let hp = obs[0] * 150.0;
        let san_now = obs[2] * 200.0;
        let in_light = obs[8] > 0.5;
        let glow_rem = obs[10] * 60.0;
        let holding_hambat = obs[11] > 0.5;
        let holding_lantern = obs[12] > 0.5;
        let holding_torch = obs[13] > 0.5;
        let lantern_pct = obs[15];
        let head_pct = obs[16];
        let hats = (obs[17] * 4.0).round() as u32;
        let torch_cnt = (obs[18] * 3.0).round() as u32;
        let glow_cnt = (obs[19] * 3.0).round() as u32;
        let blue_cnt = (obs[20] * 5.0).round() as u32;
        let bulb_cnt = (obs[21] * 20.0).round() as u32;
        let grass_cnt = (obs[22] * 40.0).round() as u32;
        let skin_cnt = (obs[24] * 10.0).round() as u32;
        let clear8 = &obs[28..36];

        let ag_vis = obs[OFF_AG] > 0.5;
        let ag_rx = obs[OFF_AG + 1] * 25.0;
        let ag_rz = obs[OFF_AG + 2] * 25.0;
        let ag_dist = obs[OFF_AG + 3] * 25.0;
        let ag_fcos = obs[OFF_AG + 4];
        let ag_fsin = obs[OFF_AG + 5];
        let ag_p2 = obs[OFF_AG + 8] > 0.5;
        let mut ag_anim = 0usize;
        for i in 0..11 {
            if obs[OFF_AG + 9 + i] > 0.5 {
                ag_anim = i;
                break;
            }
        }
        let ag_el = obs[OFF_AG + 20] * 10.0;
        let ag_leap_locked = ag_anim == 8
            && (obs[OFF_AG + 21].abs() > 1e-4 || obs[OFF_AG + 22].abs() > 1e-4);

        let lan_ground = obs[OFF_LIGHTS] > 0.5;
        let lan_rx = obs[OFF_LIGHTS + 1] * 25.0;
        let lan_rz = obs[OFF_LIGHTS + 2] * 25.0;
        let lan_dist = if lan_ground {
            (lan_rx * lan_rx + lan_rz * lan_rz).sqrt()
        } else {
            999.0
        };
        if lan_ground || self.drop_lantern_cd <= 0.0 {
            self.dropped_in_flight = false;
        }
        let f1_rx = obs[OFF_LIGHTS + 3] * 25.0;
        let f1_rz = obs[OFF_LIGHTS + 4] * 25.0;
        let f1_r = obs[OFF_LIGHTS + 5] * 10.0;
        let f1_dist = (f1_rx * f1_rx + f1_rz * f1_rz).sqrt();
        let f2_rx = obs[OFF_LIGHTS + 6] * 25.0;
        let f2_rz = obs[OFF_LIGHTS + 7] * 25.0;
        let f2_r = obs[OFF_LIGHTS + 8] * 10.0;
        let ambient_flower_lit = f1_r >= 2.2 && f1_dist <= (f1_r - 0.6).max(1.2);
        // An extinguished ground lantern refueled under another light stays off (`gl.lit == false`)
        // even with `lantern_pct > 0`. Track depletion, dark-at-feet, or rejected pickup attempts so
        // we never infer light from fuel alone (even when Wilson stands inside a nearby flower's light).
        let expected_lan_r = LANTERN_MIN_RADIUS + (LANTERN_MAX_RADIUS - LANTERN_MIN_RADIUS) * lantern_pct;
        if !lan_ground {
            self.ground_lantern_extinguished = false;
            self.pick_sent_wait = 0.0;
            self.pick_saw_response = false;
            self.pick_unconfirmed_cd = 0.0;
        } else {
            if lantern_pct <= 0.0001 || (!in_light && lan_dist <= expected_lan_r) {
                self.ground_lantern_extinguished = true;
            }
            self.pick_unconfirmed_cd = (self.pick_unconfirmed_cd - sdt).max(0.0);
            if self.pick_sent_wait > 0.0 {
                if obs[5] > 0.5 || obs[6] > 0.5 || lan_dist < self.pick_sent_dist - 0.15 {
                    self.pick_saw_response = true;
                    self.pick_unconfirmed_cd = 0.0;
                }
                self.pick_sent_wait = (self.pick_sent_wait - sdt).max(0.0);
                if self.pick_sent_wait <= 0.0 && !self.pick_saw_response {
                    // Treat an unconfirmed pickup timeout as temporary backoff (not permanent
                    // extinction) so a burning lantern under high RTT is never abandoned, and reset
                    // approach stall tracking so the next attempt measures its own progress.
                    self.pick_unconfirmed_cd = 1.5;
                    self.pick_approach_active = false;
                    self.pick_stall_t = 0.0;
                }
            }
        }
        let ground_lantern_lit = lan_ground && lantern_pct > 0.0001 && !self.ground_lantern_extinguished;
        let near_ground_lantern_lit = ground_lantern_lit && lan_dist <= 3.6;
        let lan_f1_dist = ((lan_rx - f1_rx).powi(2) + (lan_rz - f1_rz).powi(2)).sqrt();
        let lan_f2_dist = ((lan_rx - f2_rx).powi(2) + (lan_rz - f2_rz).powi(2)).sqrt();
        let glow_r = if glow_rem > 0.0 {
            GLOWBERRY_MAX_RADIUS * (glow_rem / GLOWBERRY_DURATION_SECS).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let lan_torch_lit = (0..4).any(|slot| {
            let b = OFF_TORCHES + slot * 4;
            obs[b] > 0.5
                && (lan_rx - obs[b + 1] * 25.0).hypot(lan_rz - obs[b + 2] * 25.0)
                    <= TORCH_SKILL_LIGHT_RADIUS - 0.25
        });
        let point_other_lit = |tx: f32, tz: f32| -> bool {
            let dp = tx.hypot(tz);
            (holding_lantern && lantern_pct > 0.0001 && dp <= expected_lan_r + 10.0)
                || (holding_torch && dp <= TORCH_SKILL_LIGHT_RADIUS + 8.0)
                || glow_r >= 1.95
                || (glow_r > 0.2 && dp <= glow_r)
                || (ground_lantern_lit && (tx - lan_rx).hypot(tz - lan_rz) <= expected_lan_r + 0.5)
                || (f1_r > 0.25 && (tx - f1_rx).hypot(tz - f1_rz) <= f1_r)
                || (f2_r > 0.25 && (tx - f2_rx).hypot(tz - f2_rz) <= f2_r)
                || (0..4).any(|slot| {
                    let b = OFF_TORCHES + slot * 4;
                    obs[b] > 0.5
                        && (tx - obs[b + 1] * 25.0).hypot(tz - obs[b + 2] * 25.0)
                            <= TORCH_SKILL_LIGHT_RADIUS + 0.5
                })
        };
        // Track Guardian fire strictly from client-visible cues: torch-swing ignition (`AG_BURN_SECS`),
        // direct firelight on Wilson or an otherwise-dark shadow/spider near AG, and immediate clear on
        // AG death or darkness inside AG's fire radius. This works even when another light covers Wilson.
        if !ag_vis || ag_anim == 10 || (ag_dist <= AG_BURN_LIGHT_RADIUS - 0.5 && !in_light) {
            self.ag_burn_until = 0.0;
        } else {
            if holding_torch && holding_swing && ag_dist <= 5.5 && self.ag_burn_until <= self.elapsed_t {
                self.ag_burn_until = self.elapsed_t + AG_BURN_SECS;
            }
            let wilson_ag_fire_lit =
                in_light && ag_dist <= AG_BURN_LIGHT_RADIUS + 0.5 && !point_other_lit(0.0, 0.0);
            let mob_ag_fire_lit = (0..4).any(|i| {
                let b = OFF_SHADOWS + i * 9;
                if obs[b] <= 0.5 || obs[b + 7] <= 0.5 {
                    return false;
                }
                let sx = obs[b + 1] * 25.0;
                let sz = obs[b + 2] * 25.0;
                (sx - ag_rx).hypot(sz - ag_rz) <= AG_BURN_LIGHT_RADIUS + 0.5 && !point_other_lit(sx, sz)
            }) || (0..3).any(|i| {
                let b = OFF_SPIDERS + i * 6;
                if obs[b] <= 0.5 || obs[b + 5] <= 0.5 {
                    return false;
                }
                let sx = obs[b + 1] * 25.0;
                let sz = obs[b + 2] * 25.0;
                (sx - ag_rx).hypot(sz - ag_rz) <= AG_BURN_LIGHT_RADIUS + 0.5 && !point_other_lit(sx, sz)
            });
            if wilson_ag_fire_lit || mob_ag_fire_lit {
                self.ag_burn_until = self.ag_burn_until.max(self.elapsed_t + 0.5);
            }
        }
        let lan_ag_lit = ag_vis
            && ag_anim != 10
            && self.ag_burn_until > self.elapsed_t
            && (lan_rx - ag_rx).hypot(lan_rz - ag_rz) <= AG_BURN_LIGHT_RADIUS + 0.5;
        let lan_visible = lan_ground
            && (ground_lantern_lit
                || (holding_torch && lan_dist <= TORCH_SKILL_LIGHT_RADIUS + 8.0)
                || glow_r >= 1.95
                || (glow_r > 0.2 && lan_dist <= glow_r)
                || (f1_r > 0.25 && lan_f1_dist <= f1_r - 0.25)
                || (f2_r > 0.25 && lan_f2_dist <= f2_r - 0.25)
                || lan_torch_lit
                || lan_ag_lit);
        let lan_pickup_ready = lan_visible && self.pick_unconfirmed_cd <= 0.0;
        let fresh_glow = glow_rem >= 22.0;
        let stationary_lit = ambient_flower_lit || near_ground_lantern_lit || fresh_glow;

        let mut pillars = Vec::with_capacity(6);
        for i in 0..6 {
            let b = OFF_PILLARS + i * 6;
            if obs[b] > 0.5 {
                pillars.push(PilObs {
                    rx: obs[b + 1] * 25.0,
                    rz: obs[b + 2] * 25.0,
                    perm: obs[b + 3] > 0.5,
                    falling: obs[b + 4] > 0.5,
                    barrier: obs[b + 5] > 0.5,
                });
            }
        }
        self.update_anchors(obs[3], obs[4], &pillars);

        let mut shadows = Vec::with_capacity(4);
        for i in 0..4 {
            let b = OFF_SHADOWS + i * 9;
            if obs[b] > 0.5 {
                shadows.push(ShObs {
                    rx: obs[b + 1] * 25.0,
                    rz: obs[b + 2] * 25.0,
                    beak: obs[b + 3] > 0.5 || obs[b + 4] > 0.5,
                    atk: obs[b + 5] > 0.5,
                    atk_el: obs[b + 6] * 2.0,
                    can_hit: obs[b + 7] > 0.5,
                    dist: obs[b + 8] * 25.0,
                });
            }
        }
        let mut tentacles: Vec<(f32, f32, f32)> = Vec::with_capacity(4);
        for i in 0..4 {
            let b = OFF_TENTACLES + i * 4;
            // Include `minotaur_blood_big` puddles (`obs[b+3]==0`) so Wilson steers out BEFORE breach!
            if obs[b] > 0.5 {
                let rx = obs[b + 1] * 25.0;
                let rz = obs[b + 2] * 25.0;
                tentacles.push((rx, rz, (rx * rx + rz * rz).sqrt()));
            }
        }

        let (ag_ux, ag_uz) = if ag_dist > 0.1 {
            self.last_ag_dir = (ag_rx / ag_dist, ag_rz / ag_dist);
            self.last_ag_dir
        } else {
            self.last_ag_dir
        };

        if ag_anim != self.prev_ag_anim {
            if ag_anim == 8 {
                self.leap_dodge_dir = 0;
            }
            if ag_anim == 2 {
                self.paw_launch_dir = 0;
                self.charge_dodge_dir = 0;
            }
            if ag_anim == 3 {
                self.charge_dodge_dir = self.paw_launch_dir;
            }
            if ag_anim == 5 {
                if self.prev_ag_anim == 3 {
                    // Mark permanent pillar nearest AG as cooling down for 20.5s.
                    for p in &pillars {
                        if p.perm {
                            let d = ((p.rx - ag_rx).powi(2) + (p.rz - ag_rz).powi(2)).sqrt();
                            if d <= 5.8 {
                                self.pillar_cds.push((
                                    self.est_x + p.rx,
                                    self.est_z + p.rz,
                                    self.elapsed_t + 20.5,
                                ));
                            }
                        }
                    }
                } else if self.prev_ag_anim == 9 {
                    self.stun_ring2_rem = 0.40;
                }
            }
            if ag_anim == 6 && self.prev_ag_anim == 9 {
                self.stun_ring2_rem = 0.40;
            }
            if ag_anim == 7 || (self.prev_ag_anim == 7 && ag_anim == 1) {
                self.dropped_in_flight = false;
                let cds = &self.pillar_cds;
                let est_x = self.est_x;
                let est_z = self.est_z;
                let now = self.elapsed_t;
                self.rotate_target = pillars
                    .iter()
                    .filter(|p| {
                        p.perm
                            && p.barrier
                            && !p.falling
                            && !cds.iter().any(|&(cx, cz, until)| {
                                until > now
                                    && ((cx - (est_x + p.rx)).powi(2)
                                        + (cz - (est_z + p.rz)).powi(2))
                                    .sqrt()
                                        < 3.6
                            })
                    })
                    .map(|p| {
                        let d = (p.rx * p.rx + p.rz * p.rz).sqrt();
                        (d, (est_x + p.rx, est_z + p.rz))
                    })
                    .max_by(|a, b| a.0.total_cmp(&b.0))
                    .map(|(_, pt)| pt);
                self.rotate_until = self.elapsed_t + 3.4;
            }
            self.prev_ag_anim = ag_anim;
        }

        let is_pillar_ready = |p: &PilObs| -> bool {
            if !p.barrier || p.falling {
                return false;
            }
            let wx = self.est_x + p.rx;
            let wz = self.est_z + p.rz;
            !self.pillar_cds.iter().any(|&(cx, cz, until)| {
                until > self.elapsed_t && ((cx - wx).powi(2) + (cz - wz).powi(2)).sqrt() < 3.6
            })
        };

        let clearance_of = |d_idx: u8| -> f32 {
            if d_idx == 0 {
                return 0.0;
            }
            let a_bin = ((d_idx - 1) as f32) * 0.5;
            let i0 = (a_bin.floor() as usize) % 8;
            let i1 = (i0 + 1) % 8;
            let frac = a_bin - a_bin.floor();
            clear8[i0] * (1.0 - frac) + clear8[i1] * frac
        };

        let hazard_pen = |cx: f32, cz: f32, step_d: f32| -> f32 {
            let nx = cx * step_d;
            let nz = cz * step_d;
            let mut pen = 0.0f32;
            for p in &pillars {
                let pd = ((nx - p.rx).powi(2) + (nz - p.rz).powi(2)).sqrt();
                if p.falling && pd < 4.2 {
                    pen -= 45.0;
                } else if !p.falling && pd < if p.perm { 2.95 } else { 1.65 } {
                    pen -= 12.0;
                }
            }
            for &(trx, trz, _) in &tentacles {
                if ((nx - trx).powi(2) + (nz - trz).powi(2)).sqrt() < 4.8 {
                    pen -= 22.0;
                }
            }
            pen
        };

        let steer_ex = |tx: f32, tz: f32, avoid_ag: f32, avoid_sh: f32| -> u8 {
            let len = (tx * tx + tz * tz).sqrt();
            let (ux, uz) = if len >= 0.05 {
                (tx / len, tz / len)
            } else {
                (-ag_ux, -ag_uz)
            };
            let mut best = 0u8;
            let mut best_sc = -1e9f32;
            for d_idx in 1..=16u8 {
                let Some((cx, cz)) = PolicyAction::move_vec(d_idx) else {
                    continue;
                };
                let wc = clearance_of(d_idx);
                let wall_pen = if wc < 0.06 {
                    -50.0
                } else if wc < 0.14 {
                    -22.0 * (0.14 - wc) / 0.14
                } else {
                    0.0
                };
                let mut sc = (cx * ux + cz * uz) * 4.0 + wc * 0.9 + wall_pen + hazard_pen(cx, cz, 2.4);
                if avoid_ag > 0.0 && ag_vis {
                    let nxt_d = ((cx * 2.5 - ag_rx).powi(2) + (cz * 2.5 - ag_rz).powi(2)).sqrt();
                    if nxt_d < ag_dist && nxt_d < 7.2 {
                        sc -= avoid_ag * (7.2 - nxt_d);
                    }
                    if nxt_d < 3.0 {
                        sc -= 45.0;
                    } else if nxt_d < 4.5 {
                        sc -= 18.0;
                    }
                }
                if avoid_sh > 0.0 {
                    for sh in &shadows {
                        let nxt_sd = ((cx * 2.2 - sh.rx).powi(2) + (cz * 2.2 - sh.rz).powi(2)).sqrt();
                        let thresh = if sh.atk && sh.atk_el <= 0.54 {
                            4.2
                        } else if sh.beak {
                            4.0
                        } else {
                            3.3
                        };
                        if nxt_sd < thresh {
                            let w = if sh.atk && sh.atk_el <= 0.54 { 2.4 } else { 1.0 };
                            sc -= avoid_sh * w * (thresh - nxt_sd);
                        }
                    }
                }
                if sc > best_sc {
                    best_sc = sc;
                    best = d_idx;
                }
            }
            best
        };
        let steer = |tx: f32, tz: f32, avoid_ag: f32| -> u8 { steer_ex(tx, tz, avoid_ag, 0.0) };

        // Reconstruct arena center strictly from anchored static permanent pillars (zero hidden state).
        let (cen_rx, cen_rz) = if self.perm_anchors.len() >= 2 {
            let ax = self.perm_anchors.iter().map(|p| p.0).sum::<f32>()
                / self.perm_anchors.len() as f32;
            let az = self.perm_anchors.iter().map(|p| p.1).sum::<f32>()
                / self.perm_anchors.len() as f32;
            (ax - self.est_x, az - self.est_z)
        } else {
            (ag_rx, ag_rz)
        };

        let cur_orbit_sign = self.orbit_sign;
        let pick_open_perp = |ax: f32, az: f32, avoid_ag: f32| -> u8 {
            let d1 = steer_ex(-az, ax, avoid_ag, 0.0);
            let d2 = steer_ex(az, -ax, avoid_ag, 0.0);
            let c1 = clearance_of(d1);
            let c2 = clearance_of(d2);
            let v1 = PolicyAction::move_vec(d1).unwrap_or((0.0, 0.0));
            let v2 = PolicyAction::move_vec(d2).unwrap_or((0.0, 0.0));
            let in1 = v1.0 * cen_rx + v1.1 * cen_rz;
            let in2 = v2.0 * cen_rx + v2.1 * cen_rz;
            // Align charge/leap dodge with our persistent orbit tangent when clearance allows.
            let rx = -cen_rx;
            let rz = -cen_rz;
            let r = (rx * rx + rz * rz).sqrt().max(0.1);
            let ox = (-rz / r) * cur_orbit_sign;
            let oz = (rx / r) * cur_orbit_sign;
            let o1 = v1.0 * ox + v1.1 * oz;
            let o2 = v2.0 * ox + v2.1 * oz;
            let sc1 = c1 * 12.0 + in1 * 0.16 + o1 * 1.2;
            let sc2 = c2 * 12.0 + in2 * 0.16 + o2 * 1.2;
            if sc1 >= sc2 { d1 } else { d2 }
        };

        // Shared persistent CW/CCW orbital vector around the 4-pillar ring (strictly from `perm_anchors`!).
        let mut orbit_dir = || -> (f32, f32) {
            let rx = -cen_rx;
            let rz = -cen_rz;
            let r = (rx * rx + rz * rz).sqrt().max(0.1);
            let ux = -rz / r;
            let uz = rx / r;
            let tx = ux * self.orbit_sign;
            let tz = uz * self.orbit_sign;
            if ag_vis && ag_dist < 10.5 && (tx * ag_ux + tz * ag_uz) > 0.35 {
                self.orbit_sign = -self.orbit_sign;
            }
            let fx = ux * self.orbit_sign;
            let fz = uz * self.orbit_sign;
            let rad_err = (13.2 - r) * 0.20;
            (fx + (rx / r) * rad_err, fz + (rz / r) * rad_err)
        };

        let stunned = ag_anim == 5 || ag_anim == 6;
        let stun_pst = ag_anim == 7;
        let paw = ag_anim == 2;
        let charge = ag_anim == 3;
        let melee = ag_anim == 4;
        let leap_pre = ag_anim == 8;
        let leap_air = ag_anim == 9;

        // Pillar cover check against AG (shared by pickup deferral, pursuit, and combat gates).
        let blocking_pillar = if ag_vis {
            pillars.iter().find(|p| {
                if !p.barrier || p.falling {
                    return false;
                }
                let rx = p.rx - ag_rx;
                let rz = p.rz - ag_rz;
                let proj = rx * (-ag_ux) + rz * (-ag_uz);
                let perp = (rx * ag_uz + rz * (-ag_ux)).abs();
                let pw = if p.perm { 1.85 } else { 1.40 };
                proj > 1.2 && proj < ag_dist - 0.5 && perp < pw
            })
        } else {
            None
        };
        let is_behind_ready = blocking_pillar.map_or(false, is_pillar_ready);

        // 1. Falling ceiling cave-in rock -> hard evade immediately.
        for p in &pillars {
            if p.falling && (p.rx * p.rx + p.rz * p.rz).sqrt() < 4.4 {
                self.shadow_swing_hold = 0.0;
                self.charge_dodge_dir = 0;
                return (PolicyAction::new(steer(-p.rx, -p.rz, 1.0), VerbAction::None), "evade_cavein");
            }
        }

        // 1b. Opportunistic ground lantern pickup ONLY when safe (under rev 8, PickupLantern stops
        //     directional movement for a 6-tick doshortaction or walks toward the lantern from 1.2..3.2u,
        //     so never interrupt active AG/shadow/tentacle evasion!).
        let defer_pickup_for_shadow = (self.shadow_pursue_rem > 0.0 || self.shadow_swing_hold > 0.0)
            && in_light
            && (ag_dist >= 8.0 || (is_behind_ready && ag_dist >= 6.0));
        let spider_danger = (0..3).any(|s| {
            let b = OFF_SPIDERS + s * 6;
            obs[b] > 0.5 && obs[b + 3] > 0.5 && (obs[b + 1] * 25.0).hypot(obs[b + 2] * 25.0) <= 5.2
        });
        let no_imminent_attack = !charge
            && !melee
            && !paw
            && !leap_pre
            && !leap_air
            && !(ag_vis && !stunned && !stun_pst && ag_dist < 6.8 && !is_behind_ready)
            && !shadows.iter().any(|s| s.atk && s.dist <= 4.1 && s.atk_el <= 0.56)
            && !tentacles.iter().any(|&(_, _, td)| td < 5.6)
            && !spider_danger;
        let safe_for_free_pickup = in_light && no_imminent_attack;
        if !lan_ground || lan_dist <= 1.15 {
            self.pick_approach_active = false;
            self.pick_stall_t = 0.0;
            self.pick_detour_rem = 0.0;
        }
        let speed_norm = obs[3].hypot(obs[4]);
        let mut try_pickup_or_detour = |label: &'static str| -> (PolicyAction, &'static str) {
            if lan_dist > 1.15 {
                if self.pick_detour_rem > 0.0 {
                    let tx = lan_rz * cur_orbit_sign + lan_rx * 0.35;
                    let tz = -lan_rx * cur_orbit_sign + lan_rz * 0.35;
                    return (PolicyAction::new(steer(tx, tz, 0.2), VerbAction::None), "detour_lantern");
                }
                if !self.pick_approach_active {
                    self.pick_approach_active = true;
                    self.pick_stall_t = 0.0;
                } else if speed_norm < 0.08 {
                    self.pick_stall_t += sdt;
                    // Allow >= 0.60s (> 250ms RTT arrival + sustained zero-displacement) before detouring.
                    if self.pick_stall_t >= 0.60 {
                        self.pick_stall_t = 0.0;
                        self.pick_approach_active = false;
                        self.pick_sent_wait = 0.0;
                        self.pick_detour_rem = 0.50;
                        let tx = lan_rz * cur_orbit_sign + lan_rx * 0.35;
                        let tz = -lan_rx * cur_orbit_sign + lan_rz * 0.35;
                        return (PolicyAction::new(steer(tx, tz, 0.2), VerbAction::None), "detour_lantern");
                    }
                } else {
                    self.pick_stall_t = 0.0;
                }
                if self.pick_sent_wait <= 0.0 {
                    // Strictly exceed the 0.60s stall-detour threshold so a blocked approach detours
                    // around obstacles instead of timing out and resetting `pick_stall_t` first.
                    self.pick_sent_wait = 0.70;
                    self.pick_saw_response = false;
                    self.pick_sent_dist = lan_dist;
                }
                return (PolicyAction::new(0, VerbAction::PickupLantern), label);
            }
            if self.pick_lantern_cd <= 0.0 {
                self.pick_lantern_cd = 0.55;
                if self.pick_sent_wait <= 0.0 {
                    self.pick_sent_wait = 0.70;
                    self.pick_saw_response = false;
                    self.pick_sent_dist = lan_dist;
                }
                return (PolicyAction::new(0, VerbAction::PickupLantern), label);
            }
            (PolicyAction::HOLD, "wait_pickup_lantern")
        };
        if lan_pickup_ready
            && lan_dist <= 3.15
            && !stunned
            && safe_for_free_pickup
            && !defer_pickup_for_shadow
            && !self.dropped_in_flight
        {
            return try_pickup_or_detour("pickup_lantern_free");
        }

        // 2. Darkness emergency -> restore light without letting stationary pickups preempt dodges!
        if !in_light {
            self.shadow_swing_hold = 0.0;
            if lan_pickup_ready && lan_dist <= 3.2 && no_imminent_attack {
                return try_pickup_or_detour("pickup_lantern_dark");
            }
            if !lan_ground && !self.dropped_in_flight && !holding_lantern && lantern_pct > 0.01 {
                return (PolicyAction::new(steer(-ag_ux, -ag_uz, 2.0), VerbAction::EquipLantern), "emerg_lantern");
            }
            if !holding_torch && torch_cnt > 0 {
                let dir = if ground_lantern_lit {
                    steer(lan_rx, lan_rz, 1.8)
                } else {
                    steer(-ag_ux, -ag_uz, 2.0)
                };
                return (PolicyAction::new(dir, VerbAction::EquipTorch), "emerg_torch");
            }
            if no_imminent_attack {
                if ground_lantern_lit {
                    return (PolicyAction::new(steer(lan_rx, lan_rz, 1.8), VerbAction::None), "run_to_lantern");
                }
                if !holding_torch && glow_cnt > 0 {
                    return (PolicyAction::new(0, VerbAction::EatGlowberry), "emerg_glow");
                }
                if lan_pickup_ready && (lantern_pct > 0.01 || bulb_cnt > 0) {
                    return (PolicyAction::new(steer(lan_rx, lan_rz, 1.8), VerbAction::None), "run_to_lantern");
                }
                if let Some((tx, tz)) = (0..4)
                    .filter_map(|slot| {
                        let b = OFF_TORCHES + slot * 4;
                        (obs[b] > 0.5).then_some((obs[b + 1] * 25.0, obs[b + 2] * 25.0))
                    })
                    .min_by(|a, b| a.0.hypot(a.1).total_cmp(&b.0.hypot(b.1)))
                {
                    if f1_r <= 0.25 || tx.hypot(tz) < f1_dist {
                        return (PolicyAction::new(steer(tx, tz, 1.8), VerbAction::None), "run_to_torch");
                    }
                }
                return (PolicyAction::new(steer(f1_rx, f1_rz, 1.8), VerbAction::None), "run_to_flower");
            }
        }

        // 3. Post-AG-kill minotaurchest objective: stay clear of tentacles/shadows/spiders until clear, then open chest!
        if ag_anim == 10 {
            let chest_ex = obs[OFF_ARENA_OBJ] > 0.5;
            let chest_rx = obs[OFF_ARENA_OBJ + 1] * 25.0;
            let chest_rz = obs[OFF_ARENA_OBJ + 2] * 25.0;
            let chest_clear = obs[OFF_ARENA_OBJ + 3] > 0.5;
            let chest_d = (chest_rx * chest_rx + chest_rz * chest_rz).sqrt();
            for &(trx, trz, td) in &tentacles {
                if td < 6.8 {
                    return (PolicyAction::new(steer(-trx, -trz, 0.0), VerbAction::None), "clear_chest_tentacles");
                }
            }
            if let Some(sh) = shadows.iter().find(|s| s.atk && s.dist <= 4.1 && s.atk_el <= 0.56) {
                return (PolicyAction::new(steer(-sh.rx, -sh.rz, 0.0), VerbAction::None), "evade_chest_shadow");
            }
            for s in 0..3 {
                let b = OFF_SPIDERS + s * 6;
                if obs[b] > 0.5 && obs[b + 3] > 0.5 {
                    let srx = obs[b + 1] * 25.0;
                    let srz = obs[b + 2] * 25.0;
                    let sd = (srx * srx + srz * srz).sqrt();
                    if sd <= 5.2 {
                        return (PolicyAction::new(steer(-srx, -srz, 0.0), VerbAction::None), "evade_chest_spider");
                    }
                }
            }
            if chest_ex && chest_clear {
                // Ensure the chest itself is illuminated (Wilson may stand on the edge of a flower light
                // while a dark chest rejects OpenChest). Treat an equipped lantern as lit only with positive fuel (F-018, F-027).
                let holding_lit_lantern = holding_lantern && lantern_pct > 0.0;
                if !holding_lit_lantern && !holding_torch {
                    if !lan_ground && !self.dropped_in_flight && lantern_pct > 0.0 {
                        return (PolicyAction::new(steer(chest_rx, chest_rz, 0.0), VerbAction::EquipLantern), "light_chest_lantern");
                    }
                    if torch_cnt > 0 {
                        return (PolicyAction::new(steer(chest_rx, chest_rz, 0.0), VerbAction::EquipTorch), "light_chest_torch");
                    }
                    if bulb_cnt > 0 && !lan_ground && !self.dropped_in_flight {
                        return (PolicyAction::new(0, VerbAction::RefuelLantern), "refuel_chest_lantern");
                    }
                }
                if chest_d <= 2.4 {
                    return (PolicyAction::new(0, VerbAction::OpenChest), "open_chest");
                }
                return (PolicyAction::new(steer(chest_rx, chest_rz, 0.0), VerbAction::None), "approach_chest");
            }
            return (PolicyAction::HOLD, "wait_chest");
        }

        // 4. Phase 2 Leap -> hold/kite shadows before exact 1.00s lock, then sprint pure perpendicular
        //    so Ring 1 (4.0u) AND Ring 2 (5.35u) both miss cleanly and award a 3.6s stun!
        if leap_pre {
            self.shadow_swing_hold = 0.0;
            if ag_el < 0.88 && !ag_leap_locked {
                if let Some(sh) = shadows.iter().find(|s| s.atk && s.dist <= 3.7 && s.atk_el <= 0.54) {
                    return (PolicyAction::new(steer(-sh.rx, -sh.rz, 1.2), VerbAction::None), "bait_leap_evade_sh");
                }
                if ag_dist < 7.8 {
                    return (PolicyAction::new(steer(-ag_ux, -ag_uz, 2.0), VerbAction::None), "bait_leap");
                }
                return (PolicyAction::HOLD, "bait_leap_hold");
            }
            if self.leap_dodge_dir == 0 {
                self.leap_dodge_dir = pick_open_perp(ag_ux, ag_uz, 0.3);
            }
            if clearance_of(self.leap_dodge_dir) < 0.08 {
                self.leap_dodge_dir = pick_open_perp(ag_ux, ag_uz, 0.3);
            }
            return (PolicyAction::new(self.leap_dodge_dir, VerbAction::None), "dodge_leap");
        }
        if leap_air {
            self.shadow_swing_hold = 0.0;
            let mut dir = if self.leap_dodge_dir != 0 {
                self.leap_dodge_dir
            } else {
                pick_open_perp(ag_ux, ag_uz, 0.3)
            };
            if clearance_of(dir) < 0.06 {
                dir = pick_open_perp(ag_ux, ag_uz, 0.3);
                self.leap_dodge_dir = dir;
            }
            return (PolicyAction::new(dir, VerbAction::None), "dodge_leap_air");
        }

        // 5. Active AG charge -> hold behind ready pillar, else commit perpendicular away from walls.
        if charge {
            self.shadow_swing_hold = 0.0;
            if is_behind_ready {
                return (PolicyAction::HOLD, "hold_behind_pillar");
            }
            if self.charge_dodge_dir == 0 || clearance_of(self.charge_dodge_dir) < 0.08 {
                let d1 = steer_ex(-ag_fsin, ag_fcos, 0.2, 0.0);
                let d2 = steer_ex(ag_fsin, -ag_fcos, 0.2, 0.0);
                let v1 = PolicyAction::move_vec(d1).unwrap_or((0.0, 0.0));
                let v2 = PolicyAction::move_vec(d2).unwrap_or((0.0, 0.0));
                let sc1 = clearance_of(d1) * 14.0 + (v1.0 * cen_rx + v1.1 * cen_rz) * 0.22;
                let sc2 = clearance_of(d2) * 14.0 + (v2.0 * cen_rx + v2.1 * cen_rz) * 0.22;
                self.charge_dodge_dir = if sc1 >= sc2 { d1 } else { d2 };
            }
            return (PolicyAction::new(self.charge_dodge_dir, VerbAction::None), "sidestep_charge");
        }

        // 6. Active melee swipe (`bite`) -> peel toward open interior away from AG.
        if melee {
            self.shadow_swing_hold = 0.0;
            let mut best = 0u8;
            let mut bsc = -1e9f32;
            for d_idx in 1..=16u8 {
                let Some((cx, cz)) = PolicyAction::move_vec(d_idx) else {
                    continue;
                };
                let wc = clearance_of(d_idx);
                if wc < 0.10 {
                    continue;
                }
                let nxt_d = ((cx * 3.0 - ag_rx).powi(2) + (cz * 3.0 - ag_rz).powi(2)).sqrt();
                let to_cen = cx * cen_rx + cz * cen_rz;
                let sc = wc * 5.0 + (nxt_d - ag_dist) * 2.2 + to_cen * 0.16 + hazard_pen(cx, cz, 2.8);
                if sc > bsc {
                    bsc = sc;
                    best = d_idx;
                }
            }
            return (
                PolicyAction::new(if best != 0 { best } else { steer(-ag_ux, -ag_uz, 2.5) }, VerbAction::None),
                "evade_melee",
            );
        }

        // 7. Two-stage `paw_loop` (priority over shadow dodging so we never lose a pillar bait
        //    or cancel `paw_pre_dodge` right before AG launches!).
        if paw {
            self.shadow_swing_hold = 0.0;
            let sh_crowding = shadows.iter().any(|s| s.dist <= 3.7 && s.atk && s.atk_el <= 0.52);
            if is_behind_ready && ag_dist >= 5.2 && !(sh_crowding && ag_dist >= 11.5 && ag_el < 0.85) {
                return (PolicyAction::HOLD, "hold_bait_pillar");
            }
            // Dodge attacking Beaks early, or Crawlers early when AG is far enough to still dodge charge!
            if ag_el < 1.05 {
                if let Some(sh) = shadows.iter().find(|s| {
                    s.atk
                        && s.dist <= 3.65
                        && s.atk_el <= 0.52
                        && (s.beak || (ag_el < 0.92 && ag_dist >= 11.5))
                }) {
                    return (PolicyAction::new(steer(-sh.rx, -sh.rz, 2.2), VerbAction::None), "paw_evade_sh");
                }
            }
            if ag_el < 1.24 {
                if let Some((hx, hz)) =
                    Self::best_pillar_hide(&pillars, ag_rx, ag_rz, ag_dist, clear8, is_pillar_ready)
                {
                    let hd = (hx * hx + hz * hz).sqrt();
                    if hd <= 3.8 && ag_dist >= 7.2 && ag_el <= 0.85 {
                        return (PolicyAction::new(steer(hx, hz, 0.8), VerbAction::None), "bait_pillar_charge");
                    }
                }
                if ag_dist >= 11.5 {
                    let (ox, oz) = orbit_dir();
                    return (PolicyAction::new(steer(ox, oz, 1.8), VerbAction::None), "paw_extend_range");
                }
                let mut best = 0u8;
                let mut bsc = -1e9f32;
                for d_idx in 1..=16u8 {
                    let Some((cx, cz)) = PolicyAction::move_vec(d_idx) else {
                        continue;
                    };
                    let wc = clearance_of(d_idx);
                    if wc < 0.14 {
                        continue;
                    }
                    let nxt_d = ((cx * 3.0 - ag_rx).powi(2) + (cz * 3.0 - ag_rz).powi(2)).sqrt();
                    let to_cen = cx * cen_rx + cz * cen_rz;
                    let sc = (nxt_d - ag_dist) * 2.8 + wc * 3.4 + to_cen * 0.08 + hazard_pen(cx, cz, 2.8);
                    if sc > bsc {
                        bsc = sc;
                        best = d_idx;
                    }
                }
                return (
                    PolicyAction::new(if best != 0 { best } else { steer(-ag_ux, -ag_uz, 2.0) }, VerbAction::None),
                    "paw_extend_range",
                );
            }
            if self.paw_launch_dir == 0 {
                self.paw_launch_dir = pick_open_perp(ag_ux, ag_uz, 0.2);
            }
            return (PolicyAction::new(self.paw_launch_dir, VerbAction::None), "paw_pre_dodge");
        }

        // 8. Active tentacle underfoot.
        if !is_behind_ready {
            for &(trx, trz, td) in &tentacles {
                if td < 4.7 {
                    self.shadow_swing_hold = 0.0;
                    return (PolicyAction::new(steer(-trx, -trz, 1.8), VerbAction::None), "evade_tentacle");
                }
            }
        }

        // 9. Refuel lantern when safe (doshortaction = 6 frames busy).
        if bulb_cnt > 0 && lantern_pct <= 0.45 && !lan_ground && !self.dropped_in_flight && ag_dist >= 8.5 {
            return (PolicyAction::new(0, VerbAction::RefuelLantern), "refuel_lantern");
        }

        // 10. STUNNED AG -> maximize Frame-13 Ham Bat DPS!
        if stunned {
            if self.stun_ring2_rem > 0.0 && ag_dist < 5.8 {
                return (PolicyAction::new(steer(-ag_ux, -ag_uz, 2.0), VerbAction::None), "avoid_ring2");
            }
            // During stun, dodge ANY shadow windup early enough to whiff under 180 ms RTT!
            let close_danger_sh: Vec<&ShObs> = shadows
                .iter()
                .filter(|s| s.atk && s.dist <= 4.0 && s.atk_el <= 0.36)
                .collect();
            if self.shadow_swing_hold <= 0.0 && !close_danger_sh.is_empty() {
                let (mut sx, mut sz) = (0.0f32, 0.0f32);
                for sh in &close_danger_sh {
                    sx -= sh.rx;
                    sz -= sh.rz;
                }
                return (PolicyAction::new(steer_ex(sx, sz, 0.4, 0.0), VerbAction::None), "evade_shadow_stun");
            }
            // During `paw_extend_range` (or `hold_bait_pillar`), ignore shadows only inside charge danger.
            if self.shadow_swing_hold > 0.0 && ag_dist <= 4.5 {
                return (PolicyAction::new(0, VerbAction::AttackAg), "finish_swat_stun");
            }
            // Craft a spare helmet proactively during stun (and eat a blue cap if critical) so we never
            // die at 0 helmets or with 3 unused blue caps in inventory!
            let safe_sh_stun = shadows.iter().all(|s| !s.atk || s.dist > 3.9 || s.atk_el > 0.55);
            if safe_sh_stun && self.stun_ring2_rem <= 0.0 {
                let want_hat = (hats == 0 || (hats == 1 && head_pct < 0.55)) && skin_cnt >= 1 && grass_cnt >= 3;
                let want_cap = blue_cnt > 0 && (hp <= 42.0 || (hp <= 95.0 && san_now <= 8.0));
                if want_hat || want_cap {
                    if holding_swing {
                        return (PolicyAction::HOLD, "wait_swing_stun_item");
                    }
                    if want_hat {
                        return (PolicyAction::new(0, VerbAction::CraftFootballhat), "craft_hat_stun_emerg");
                    }
                    return (PolicyAction::new(0, VerbAction::EatBluecap), "eat_bluecap_stun");
                }
            }
            // Wait strictly past the Crawler/Beak impact (0.50s) and before the animqueueover deadline
            // (1.10s - 0.18s RTT - 0.267s swing = 0.65s cutoff) so hits land without teleport or trade.
            if holding_hambat && self.shadow_atk_cd <= 0.0 && ag_dist <= 6.2 {
                if let Some(sh) = shadows.iter().find(|s| {
                    s.can_hit && s.dist <= 5.4 && s.atk && s.atk_el >= 0.50 && s.atk_el <= 0.66
                }) {
                    self.shadow_atk_cd = 0.35;
                    self.shadow_swing_hold = 0.44;
                    let v = if sh.beak {
                        VerbAction::AttackNearestBeak
                    } else {
                        VerbAction::AttackNearestCrawler
                    };
                    return (PolicyAction::new(0, v), "swat_shadow_stun");
                }
            }
            if self.dropped_in_flight && self.drop_lantern_cd > 0.10 {
                return (PolicyAction::HOLD, "wait_drop_lantern");
            }
            let want_drop = !stationary_lit
                && holding_lantern
                && !lan_ground
                && !self.dropped_in_flight
                && self.drop_lantern_cd <= 0.0;
            if ag_dist > 3.80 {
                if !holding_hambat && stationary_lit && ag_dist <= 4.9 {
                    return (PolicyAction::new(steer(ag_rx, ag_rz, 0.0), VerbAction::EquipHambat), "equip_bat_closing");
                }
                if !holding_lantern && !stationary_lit && !lan_ground && !self.dropped_in_flight && lantern_pct > 0.01 {
                    return (PolicyAction::new(steer(ag_rx, ag_rz, 0.0), VerbAction::EquipLantern), "stun_approach_lit");
                }
                let (mut best_tx, mut best_tz, mut best_sc) = (ag_rx, ag_rz, -1e9f32);
                for i in 0..8 {
                    let ang = (i as f32) * std::f32::consts::FRAC_PI_4;
                    let cx = ag_rx + ang.cos() * 3.1;
                    let cz = ag_rz + ang.sin() * 3.1;
                    let dp = (cx * cx + cz * cz).sqrt();
                    let min_td = tentacles
                        .iter()
                        .map(|&(trx, trz, _)| ((cx - trx).powi(2) + (cz - trz).powi(2)).sqrt())
                        .fold(99.0f32, f32::min);
                    let sc = if min_td < 4.55 { -50.0 } else { 0.0 } - dp;
                    if sc > best_sc {
                        best_sc = sc;
                        best_tx = cx;
                        best_tz = cz;
                    }
                }
                return (PolicyAction::new(steer_ex(best_tx, best_tz, 0.0, 2.8), VerbAction::None), "stun_approach");
            }
            if want_drop {
                self.dropped_in_flight = true;
                self.drop_lantern_cd = 0.5;
                return (PolicyAction::new(0, VerbAction::DropLantern), "drop_lantern_stun");
            }
            if !holding_hambat && stationary_lit {
                return (PolicyAction::new(0, VerbAction::EquipHambat), "equip_bat_stun");
            }
            // Also swat non-attacking Crawlers inside reach when standing on stunned AG (+41 dmg & 4s peace).
            if holding_hambat && self.shadow_atk_cd <= 0.0 {
                if let Some(sh) = shadows.iter().find(|s| {
                    s.can_hit && s.dist <= 4.35 && !s.beak && !s.atk
                }) {
                    self.shadow_atk_cd = 0.45;
                    self.shadow_swing_hold = 0.44;
                    let v = if sh.beak {
                        VerbAction::AttackNearestBeak
                    } else {
                        VerbAction::AttackNearestCrawler
                    };
                    return (PolicyAction::new(0, v), "swat_shadow_stun");
                }
            }
            return (PolicyAction::new(0, VerbAction::AttackAg), "punish_stun");
        }

        // Shared safety & lighting gate used identically when starting AND continuing out-of-range shadow pursuit.
        let safe_vs_ag_sh = ag_dist >= 8.0 || (is_behind_ready && ag_dist >= 6.0);
        let can_swing_sh_now = stationary_lit || ag_dist >= 9.5;

        // 11. Finish in-flight shadow punish swing (or continue explicit pursuit until swing starts;
        //     never emit HOLD while pursuing an out-of-range shadow or STOP cancels pending_shadow_target).
        if self.shadow_pursue_rem > 0.0 {
            if holding_swing {
                self.shadow_pursue_rem = 0.0;
                self.shadow_swing_hold = 0.45;
                return (PolicyAction::HOLD, "finish_shadow_swing");
            }
            if safe_vs_ag_sh && can_swing_sh_now {
                let v = if self.shadow_pursue_beak {
                    VerbAction::AttackNearestBeak
                } else {
                    VerbAction::AttackNearestCrawler
                };
                return (PolicyAction::new(0, v), "pursue_shadow_window");
            }
            self.shadow_pursue_rem = 0.0;
        }
        if self.shadow_swing_hold > 0.0 {
            return (PolicyAction::HOLD, "finish_shadow_swing");
        }

        // 11b. Imminent shadow strike evasion preempts lantern recovery under rev 8 (pickup is no longer instant).
        if let Some(sh) = shadows.iter().find(|s| s.atk && s.atk_el <= 0.52 && s.dist <= 4.15) {
            let d = steer_ex(-sh.rx, -sh.rz, if ag_dist >= 6.8 { 0.2 } else { 2.0 }, 0.0);
            return (PolicyAction::new(d, VerbAction::None), "evade_shadow");
        }

        // Wait for any in-flight lantern drop (stun or shadow-punish window) to land before orbiting
        // or repositioning, since DirectWalking before frame 6 cancels doshortaction under rev 8.
        if self.dropped_in_flight && self.drop_lantern_cd > 0.10 {
            return (PolicyAction::HOLD, "wait_drop_lantern");
        }

        // 12. Recover dropped lantern cleanly before drifting into darkness or away on `stun_pst`.
        let actively_kiting_sh = lan_ground
            && lan_dist <= 3.6
            && ag_dist >= 10.5
            && shadows.iter().any(|s| s.dist <= 8.5);
        if lan_pickup_ready && !spider_danger && !actively_kiting_sh && (stun_pst || ag_dist >= 5.2) {
            if lan_dist <= 3.15 && no_imminent_attack {
                return try_pickup_or_detour("pickup_lantern");
            }
            if lan_dist > 3.15 {
                return (PolicyAction::new(steer(lan_rx, lan_rz, 0.2), VerbAction::None), "return_to_lantern");
            }
        }

        // 12b. Proactive clean shadow-kite & kill!
        if let Some(sh) = shadows.iter().min_by(|a, b| a.dist.total_cmp(&b.dist)) {
            if sh.atk
                && sh.atk_el >= 0.50
                && sh.atk_el <= 0.66
                && sh.dist <= 5.5
                && sh.can_hit
                && safe_vs_ag_sh
                && can_swing_sh_now
                && self.shadow_atk_cd <= 0.0
            {
                if !stationary_lit && holding_lantern && !lan_ground && !self.dropped_in_flight && self.drop_lantern_cd <= 0.0 && sh.dist <= 3.6 {
                    self.dropped_in_flight = true;
                    self.drop_lantern_cd = 0.5;
                    return (PolicyAction::new(0, VerbAction::DropLantern), "drop_lantern_shadow");
                }
                if !holding_hambat && stationary_lit {
                    return (PolicyAction::new(0, VerbAction::EquipHambat), "equip_bat_sh");
                }
                if holding_hambat {
                    let v = if sh.beak {
                        VerbAction::AttackNearestBeak
                    } else {
                        VerbAction::AttackNearestCrawler
                    };
                    self.shadow_atk_cd = 0.65;
                    if sh.dist <= 4.35 {
                        self.shadow_swing_hold = 0.45;
                        self.shadow_pursue_rem = 0.0;
                        return (PolicyAction::new(0, v), "punish_shadow_window");
                    }
                    // Out-of-range target (4.35..=5.5u): keep explicit pursuit alive until swing starts.
                    self.shadow_swing_hold = 0.0;
                    self.shadow_pursue_rem = 0.75;
                    self.shadow_pursue_beak = sh.beak;
                    return (PolicyAction::new(0, v), "pursue_shadow_window");
                }
            }
            // Never walk into a Crawler's face just to stop and get smacked (`approach_bait_sh` / `bait_shadow_swing`)!
            // Keep orbiting at 6.0 u/s (2x Crawler speed) and kill Crawlers cleanly inside stun/post-window!
        }

        // 13. Safe healing & helmet crafting.
        //     Do NOT eat a blue cap (-15 san) in the 16..35 sanity band unless HP is critical (<= 45),
        //     or else it spawns 2 Terrorbeaks immediately!
        let sh_safe_craft = shadows
            .iter()
            .all(|s| s.dist > if s.beak { 6.5 } else { 3.5 } || (s.atk && s.atk_el > 0.55));
        let sh_safe_eat = shadows.iter().all(|s| s.dist > if s.beak { 6.5 } else { 3.5 });
        let sh_no_beak_eat = shadows.iter().all(|s| !s.beak || s.dist > 5.0);
        if !lan_ground && !self.dropped_in_flight && (!ag_vis || ag_dist >= 8.0 || is_behind_ready) {
            let safe_blue_san = san_now <= 5.0 || san_now >= 46.0;
            if blue_cnt > 0
                && ((sh_safe_eat && (hp <= 42.0 || (hp <= 115.0 && (safe_blue_san || san_now <= 12.0))))
                    || (sh_no_beak_eat && san_now <= 12.0 && hp <= 105.0)
                    || (sh_no_beak_eat && hp <= 38.0))
            {
                return (PolicyAction::new(0, VerbAction::EatBluecap), "eat_bluecap_emerg");
            }
            if ag_p2 && glow_cnt > 0 && glow_rem <= 5.0 && (san_now <= 5.0 || san_now >= 42.0 || lantern_pct < 0.08) {
                if holding_swing {
                    return (PolicyAction::HOLD, "wait_swing_glow");
                }
                return (PolicyAction::new(0, VerbAction::EatGlowberry), "eat_glowberry");
            }
            if (hats == 0 || (hats <= 1 && head_pct < 0.60)) && skin_cnt >= 1 && grass_cnt >= 3 && sh_safe_craft {
                return (PolicyAction::new(0, VerbAction::CraftFootballhat), "craft_hat");
            }
        }

        // 15. Keep light equipped outside stationary light.
        if !stationary_lit && !holding_lantern && !lan_ground && !self.dropped_in_flight && lantern_pct > 0.01 {
            return (PolicyAction::new(steer(-ag_ux, -ag_uz, 2.0), VerbAction::EquipLantern), "re_equip_lantern");
        }

        // 16. Post-stun / walk orbital kiting around the 4-pillar ring.
        if self.elapsed_t < self.rotate_until && ag_dist >= 8.2 && ag_dist < 16.0 {
            let (ox, oz) = orbit_dir();
            return (PolicyAction::new(steer(ox, oz, 2.5), VerbAction::None), "rotate_pillar");
        }

        // 17. Walk state: stay out of bite range via smooth non-oscillating orbit, else align behind ready pillar!
        if ag_vis {
            if is_behind_ready && ag_dist >= 7.2 && shadows.iter().all(|s| s.dist > 5.0) {
                return (PolicyAction::HOLD, "hold_cover_ready");
            }
            if ag_dist < 8.2 {
                let (ox, oz) = orbit_dir();
                return (PolicyAction::new(steer(ox, oz, 2.2), VerbAction::None), "evade_melee");
            }
            if let Some((hx, hz)) =
                Self::best_pillar_hide(&pillars, ag_rx, ag_rz, ag_dist, clear8, is_pillar_ready)
            {
                let hd = (hx * hx + hz * hz).sqrt();
                if hd > 0.8 && shadows.iter().all(|s| s.dist > 4.8) {
                    return (PolicyAction::new(steer(hx, hz, 1.6), VerbAction::None), "position_pillar_bait");
                }
                if hd <= 0.8 && shadows.iter().all(|s| s.dist > 4.8) {
                    return (PolicyAction::HOLD, "hold_cover_ready");
                }
            }
            let (ox, oz) = orbit_dir();
            return (PolicyAction::new(steer(ox, oz, 2.0), VerbAction::None), "open_charge_gap");
        }

        (PolicyAction::HOLD, "idle")
    }

    fn best_pillar_hide(
        pillars: &[PilObs],
        ag_rx: f32,
        ag_rz: f32,
        ag_dist: f32,
        clear8: &[f32],
        is_ready: impl Fn(&PilObs) -> bool,
    ) -> Option<(f32, f32)> {
        let mut best: Option<(f32, (f32, f32))> = None;
        for p in pillars {
            if !is_ready(p) {
                continue;
            }
            let d_ag_p_x = p.rx - ag_rx;
            let d_ag_p_z = p.rz - ag_rz;
            let d_ag_p = (d_ag_p_x * d_ag_p_x + d_ag_p_z * d_ag_p_z).sqrt();
            if d_ag_p < 2.2 {
                continue;
            }
            let ux = d_ag_p_x / d_ag_p;
            let uz = d_ag_p_z / d_ag_p;
            let off = if p.perm { 3.45 } else { 2.35 };
            let hx = p.rx + ux * off;
            let hz = p.rz + uz * off;
            let dh = (hx * hx + hz * hz).sqrt();

            let mut wall_pen = 0.0f32;
            if dh > 1.0 {
                let mut ang = hz.atan2(hx);
                if ang < 0.0 {
                    ang += std::f32::consts::TAU;
                }
                let bin = ((ang / std::f32::consts::FRAC_PI_4).round() as usize) % 8;
                if dh > clear8[bin] * 20.0 + 1.5 {
                    wall_pen = 14.0;
                }
            }
            let mut ag_pen = 0.0f32;
            if dh > 0.5 && ag_dist > 0.1 {
                let dot_ag = (hx / dh) * (ag_rx / ag_dist) + (hz / dh) * (ag_rz / ag_dist);
                if dot_ag > 0.35 {
                    ag_pen = 26.0 * dot_ag;
                }
            }
            let score = dh + ag_pen + wall_pen + if p.perm { -1.5 } else { 1.0 };

            let mut wx = hx;
            let mut wz = hz;
            if dh > 0.5 {
                let sx = hx / dh;
                let sz = hz / dh;
                let proj = p.rx * sx + p.rz * sz;
                let perp = (p.rx * (-sz) + p.rz * sx).abs();
                let block_r = if p.perm { 3.0 } else { 1.75 };
                if proj > 0.1 && proj < dh - 0.1 && perp < block_r {
                    let side = if p.rx * (-sz) + p.rz * sx >= 0.0 {
                        -1.0
                    } else {
                        1.0
                    };
                    wx = p.rx + (-sz) * side * (block_r + 0.9);
                    wz = p.rz + sx * side * (block_r + 0.9);
                }
            }
            if best.as_ref().map_or(true, |(bs, _)| score < *bs) {
                best = Some((score, (wx, wz)));
            }
        }
        best.map(|(_, pt)| pt)
    }
}
