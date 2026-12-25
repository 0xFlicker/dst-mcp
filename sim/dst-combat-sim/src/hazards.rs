//! Dynamic combat hazards, projectiles, reworked Bishop AoE FX, Ruinsnightmare horn pincers,
//! firehound `houndfire`, falling debris, tossed torches, and dropped gear (`combat_v1`).

use crate::arena::{dist, dist_sq, ArenaState};
use crate::config::*;
use crate::player::WeaponKind;
use crate::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProjectileKind {
    SpitterSpit,
    MonkeyPoop,
}

#[derive(Clone, Debug)]
pub struct Projectile {
    pub id: u32,
    pub kind: ProjectileKind,
    pub owner_id: u32,
    pub x: f32,
    pub z: f32,
    pub start_x: f32,
    pub start_z: f32,
    pub vx: f32,
    pub vz: f32,
    pub hitdist: f32,
    pub damage: f32,
    pub max_range: f32,
    /// `spider_web_spit` has `2.5 * FRAMES` (`0.083s`) hidden visibility delay while moving.
    pub hidden_rem: f32,
    pub age_secs: f32,
    /// Stuck/overshoot timer (`1.0s` moving away from initial target).
    pub stuck_secs: f32,
    pub prev_dist_to_player: f32,
    pub alive: bool,
}

#[derive(Clone, Debug)]
pub struct HornPincer {
    pub id: u32,
    pub pair_id: u32,
    pub owner_id: u32,
    pub x: f32,
    pub z: f32,
    pub collision_x: f32,
    pub collision_z: f32,
    pub dir_x: f32,
    pub dir_z: f32,
    pub speed: f32,
    pub elapsed: f32,
    pub age_secs: f32,
    pub damage: f32,
    pub hit_player: bool,
    pub post_ticks: u32, // 20f `horn_atk_pst` after reaching fixed center (`d² < 3.0`)
    pub clashing: bool,
    pub alive: bool,
}

#[derive(Clone, Debug)]
pub struct BishopReticle {
    pub id: u32,
    pub owner_id: u32,
    pub x: f32,
    pub z: f32,
    pub tracking_speed: f32, // Starts 0.50, decrements -0.02/tick until <= 0.02
    pub age_secs: f32,
    pub remaining_ticks: u32, // Fires blast when reaching 0 (F6 -> F31 = 25 ticks)
    pub alive: bool,
}

#[derive(Clone, Debug)]
pub struct BishopBlast {
    pub id: u32,
    pub owner_id: u32,
    pub x: f32,
    pub z: f32,
    pub age_secs: f32,
    pub active_ticks: u32, // Lingers active for `BISHOP_BLAST_ACTIVE_TICKS = 18` frames!
    pub total_ticks: u32,  // Visual fade (`27f` crackle_hit, `CX-17`)
    pub hit_player: bool,
    pub hit_mobs: [u32; 32], // CX-17: 32-slot zero-alloc ledger (covers all mobs in any pack!)
    pub hit_mob_cnt: usize,
    pub alive: bool,
}

impl BishopBlast {
    pub fn already_hit_mob(&self, id: u32) -> bool {
        self.hit_mobs[..self.hit_mob_cnt].contains(&id)
    }

    pub fn mark_hit_mob(&mut self, id: u32) {
        if self.hit_mob_cnt < self.hit_mobs.len() && !self.already_hit_mob(id) {
            self.hit_mobs[self.hit_mob_cnt] = id;
            self.hit_mob_cnt += 1;
        }
    }
}

#[derive(Clone, Debug)]
pub struct HoundFire {
    pub id: u32,
    pub x: f32,
    pub z: f32,
    pub dps: f32, // 6.0..=9.5 unarmored DPS inside 3.0u
    pub rem_secs: f32, // 6.0..=12.0 s
    pub age_secs: f32,
    pub pulse_ticks: u32, // 0.5s = 15t propagator pulse
    pub alive: bool,
}

#[derive(Clone, Debug)]
pub struct FallingDebris {
    pub id: u32,
    pub x: f32,
    pub z: f32,
    pub rem_secs: f32,
    pub age_secs: f32,
    pub damage: f32,
    pub radius: f32,
    pub alive: bool,
}

#[derive(Clone, Debug)]
pub struct GroundTorch {
    pub id: u32,
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub vx: f32,
    pub vy: f32,
    pub vz: f32,
    pub landed: bool,
    pub fuel: f32,
    pub fuel_rate_mult: f32,
    pub radius: f32,
    pub age_secs: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GearItem {
    Footballhat { durability: f32 },
    Armorwood { durability: f32 },
    Backpack,
    Weapon { kind: WeaponKind, uses_or_fresh: f32 },
    Trailmix,
    Perogies,
    CutGrass,
}

#[derive(Clone, Debug)]
pub struct DroppedGear {
    pub id: u32,
    pub x: f32,
    pub z: f32,
    pub item: GearItem,
    pub age_secs: f32,
}

/// Container for all active dynamic hazards & ground items in an episode.
#[derive(Clone, Debug, Default)]
pub struct HazardWorld {
    pub projectiles: Vec<Projectile>,
    pub horn_pincers: Vec<HornPincer>,
    pub bishop_reticles: Vec<BishopReticle>,
    pub bishop_blasts: Vec<BishopBlast>,
    pub fires: Vec<HoundFire>,
    pub debris: Vec<FallingDebris>,
    pub ground_torches: Vec<GroundTorch>,
    pub dropped_gear: Vec<DroppedGear>,
    pub next_id: u32,
}

impl HazardWorld {
    pub fn new() -> Self {
        Self {
            projectiles: Vec::with_capacity(8),
            horn_pincers: Vec::with_capacity(4),
            bishop_reticles: Vec::with_capacity(4),
            bishop_blasts: Vec::with_capacity(4),
            fires: Vec::with_capacity(12),
            debris: Vec::with_capacity(8),
            ground_torches: Vec::with_capacity(4),
            dropped_gear: Vec::with_capacity(8),
            next_id: 50_000,
        }
    }

    #[inline]
    pub fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    pub fn spawn_spitter_spit(&mut self, owner_id: u32, sx: f32, sz: f32, tx: f32, tz: f32) {
        let dx = tx - sx;
        let dz = tz - sz;
        let d = dx.hypot(dz).max(1e-4);
        let id = self.alloc_id();
        self.projectiles.push(Projectile {
            id,
            kind: ProjectileKind::SpitterSpit,
            owner_id,
            x: sx,
            z: sz,
            start_x: sx,
            start_z: sz,
            vx: (dx / d) * SPITTER_SPIT_SPEED,
            vz: (dz / d) * SPITTER_SPIT_SPEED,
            hitdist: SPITTER_SPIT_HITDIST,
            damage: 20.0,
            // CX-21 (`spider_web_spit.lua:65-72`): normal spit sets NO max range (only stuck/overshoot)!
            max_range: f32::INFINITY,
            hidden_rem: 2.5 * DT,
            age_secs: 0.0,
            stuck_secs: 0.0,
            prev_dist_to_player: d,
            alive: true,
        });
    }

    pub fn spawn_monkey_poop(&mut self, owner_id: u32, sx: f32, sz: f32, tx: f32, tz: f32) {
        let dx = tx - sx;
        let dz = tz - sz;
        let d = dx.hypot(dz).max(1e-4);
        let id = self.alloc_id();
        self.projectiles.push(Projectile {
            id,
            kind: ProjectileKind::MonkeyPoop,
            owner_id,
            x: sx,
            z: sz,
            start_x: sx,
            start_z: sz,
            vx: (dx / d) * MONKEY_POOP_SPEED,
            vz: (dz / d) * MONKEY_POOP_SPEED,
            hitdist: MONKEY_POOP_HITDIST,
            damage: 0.0,
            max_range: MONKEY_POOP_RANGE,
            hidden_rem: 0.0,
            age_secs: 0.0,
            stuck_secs: 0.0,
            prev_dist_to_player: d,
            alive: true,
        });
    }

    /// Spawn two opposite `ruinsnightmare_horn_attack` pincers `10u` from fixed center `(tx, tz)`
    /// along a 45°-quantized axis (`CX-08`: each stores `collision_x/z` & partner `pair_id`).
    pub fn spawn_ruinsnightmare_pincers(&mut self, owner_id: u32, tx: f32, tz: f32, rng: &mut Rng) {
        let axis_idx = rng.range_u32(4); // 0, 45, 90, 135 degrees
        let ang = (axis_idx as f32) * std::f32::consts::FRAC_PI_4;
        let ca = ang.cos();
        let sa = ang.sin();
        let id_a = self.alloc_id();
        let id_b = self.alloc_id();
        for &(sign, my_id, other_id) in &[(1.0f32, id_a, id_b), (-1.0f32, id_b, id_a)] {
            let sx = tx + ca * HORN_PINCER_SPAWN_DIST * sign;
            let sz = tz + sa * HORN_PINCER_SPAWN_DIST * sign;
            self.horn_pincers.push(HornPincer {
                id: my_id,
                pair_id: other_id,
                owner_id,
                x: sx,
                z: sz,
                collision_x: tx,
                collision_z: tz,
                dir_x: -ca * sign,
                dir_z: -sa * sign,
                speed: 5.5,
                elapsed: 0.0,
                age_secs: 0.0,
                damage: HORN_PINCER_DMG,
                hit_player: false,
                post_ticks: 0,
                clashing: false,
                alive: true,
            });
        }
    }

    /// Spawn client-visible `bishop_targeting_fx` clamped to `[3.0, 12.0]u` from bishop.
    pub fn spawn_bishop_reticle(
        &mut self,
        owner_id: u32,
        bx: f32,
        bz: f32,
        tx: f32,
        tz: f32,
        remaining_ticks: u32,
    ) -> u32 {
        let dx = tx - bx;
        let dz = tz - bz;
        let d = dx.hypot(dz);
        let clamped_d = d.clamp(3.0, 12.0);
        let (rx, rz) = if d > 1e-4 {
            (bx + (dx / d) * clamped_d, bz + (dz / d) * clamped_d)
        } else {
            (bx + 3.0, bz)
        };
        let id = self.alloc_id();
        self.bishop_reticles.push(BishopReticle {
            id,
            owner_id,
            x: rx,
            z: rz,
            tracking_speed: 0.50,
            age_secs: 0.0,
            remaining_ticks,
            alive: true,
        });
        id
    }

    pub fn spawn_bishop_blast(&mut self, owner_id: u32, x: f32, z: f32) {
        let id = self.alloc_id();
        self.bishop_blasts.push(BishopBlast {
            id,
            owner_id,
            x,
            z,
            age_secs: 0.0,
            active_ticks: BISHOP_BLAST_ACTIVE_TICKS,
            total_ticks: 27,
            hit_player: false,
            hit_mobs: [0; 32],
            hit_mob_cnt: 0,
            alive: true,
        });
    }

    /// Spawn `3x houndfire` on `firehound` death (`6..12s`, `3.0u`, `6.0..9.5 DPS` each).
    /// CX-09 (`propagator.lua:94`): first pulse arrives at `0.5 + U(0, 0.67) s` (`15..35t`), then every `0.5 s` (`15t`).
    pub fn spawn_firehound_fires(&mut self, cx: f32, cz: f32, rng: &mut Rng) {
        for _ in 0..FIREHOUND_FIRE_COUNT {
            let ang = rng.range_f32(0.0, std::f32::consts::TAU);
            let r = rng.range_f32(0.3, 1.4);
            let id = self.alloc_id();
            let first_pulse = ((0.5 + rng.range_f32(0.0, 0.67)) * (TICK_RATE_HZ as f32)).round() as u32;
            self.fires.push(HoundFire {
                id,
                x: cx + ang.cos() * r,
                z: cz + ang.sin() * r,
                dps: rng.range_f32(6.0, 9.5),
                rem_secs: rng.range_f32(6.0, 12.0),
                age_secs: 0.0,
                pulse_ticks: first_pulse.max(15),
                alive: true,
            });
        }
    }

    pub fn spawn_ground_torch(
        &mut self,
        sx: f32,
        sz: f32,
        tx: f32,
        tz: f32,
        fuel: f32,
        fuel_rate_mult: f32,
        radius: f32,
    ) {
        let dx = tx - sx;
        let dz = tz - sz;
        let d = dx.hypot(dz);
        let clamped_d = d.min(TORCH_TOSS_MAX_DIST);
        let (ux, uz) = if d > 1e-4 { (dx / d, dz / d) } else { (1.0, 0.0) };
        let flight_t = (clamped_d / TORCH_TOSS_SPEED).max(0.10);
        let y0 = 1.0f32;
        let vy0 = (0.05 - y0 - 0.5 * TORCH_TOSS_GRAVITY * flight_t * flight_t) / flight_t;
        let id = self.alloc_id();
        self.ground_torches.push(GroundTorch {
            id,
            x: sx + ux * 0.25,
            y: y0,
            z: sz + uz * 0.25,
            vx: ux * (clamped_d / flight_t),
            vy: vy0,
            vz: uz * (clamped_d / flight_t),
            landed: clamped_d < 0.3,
            fuel,
            fuel_rate_mult,
            radius,
            age_secs: 0.0,
        });
    }

    pub fn spawn_dropped_gear(&mut self, x: f32, z: f32, item: GearItem) -> u32 {
        let id = self.alloc_id();
        self.dropped_gear.push(DroppedGear {
            id,
            x,
            z,
            item,
            age_secs: 0.0,
        });
        id
    }

    /// Tick ground torches (parabolic flight & fuel burn).
    pub fn tick_torches(&mut self, arena: &ArenaState) {
        for gt in &mut self.ground_torches {
            gt.age_secs += DT;
            gt.fuel = (gt.fuel - DT * gt.fuel_rate_mult).max(0.0);
            if !gt.landed {
                gt.x += gt.vx * DT;
                gt.z += gt.vz * DT;
                gt.y += gt.vy * DT + 0.5 * TORCH_TOSS_GRAVITY * DT * DT;
                gt.vy += TORCH_TOSS_GRAVITY * DT;
                if gt.y <= 0.05 {
                    gt.y = 0.0;
                    gt.vx = 0.0;
                    gt.vy = 0.0;
                    gt.vz = 0.0;
                    gt.landed = true;
                    let (cx, cz) = arena.clamp_passable(gt.x, gt.z);
                    gt.x = cx;
                    gt.z = cz;
                }
            }
        }
        self.ground_torches.retain(|gt| gt.fuel > 0.0);
    }

    pub fn has_landed_torch_within(&self, x: f32, z: f32, max_d: f32) -> bool {
        let r2 = max_d * max_d;
        self.ground_torches
            .iter()
            .any(|gt| gt.landed && gt.fuel > 0.0 && dist_sq(x, z, gt.x, gt.z) <= r2)
    }

    pub fn nearest_landed_torch(&self, x: f32, z: f32, max_d: f32) -> Option<(u32, f32, f32)> {
        let mut best: Option<(u32, f32, f32)> = None;
        let mut best_d2 = max_d * max_d;
        for gt in &self.ground_torches {
            if !gt.landed || gt.fuel <= 0.0 {
                continue;
            }
            let d2 = dist_sq(x, z, gt.x, gt.z);
            if d2 <= best_d2 {
                best_d2 = d2;
                best = Some((gt.id, gt.x, gt.z));
            }
        }
        best
    }

    pub fn take_landed_torch_by_id(&mut self, id: u32, x: f32, z: f32, max_d: f32) -> Option<f32> {
        let r2 = max_d * max_d;
        if let Some(i) = self
            .ground_torches
            .iter()
            .position(|gt| gt.id == id && gt.landed && gt.fuel > 0.0 && dist_sq(x, z, gt.x, gt.z) <= r2)
        {
            return Some(self.ground_torches.remove(i).fuel);
        }
        None
    }

    pub fn take_nearest_landed_torch(&mut self, x: f32, z: f32, max_d: f32) -> Option<f32> {
        let mut best_i = None;
        let mut best_d2 = max_d * max_d;
        for (i, gt) in self.ground_torches.iter().enumerate() {
            if !gt.landed || gt.fuel <= 0.0 {
                continue;
            }
            let d2 = dist_sq(x, z, gt.x, gt.z);
            if d2 <= best_d2 {
                best_d2 = d2;
                best_i = Some(i);
            }
        }
        best_i.map(|i| self.ground_torches.remove(i).fuel)
    }

    pub fn has_gear_within(&self, x: f32, z: f32, max_d: f32) -> bool {
        let r2 = max_d * max_d;
        self.dropped_gear
            .iter()
            .any(|g| dist_sq(x, z, g.x, g.z) <= r2)
    }

    pub fn nearest_gear(&self, x: f32, z: f32, max_d: f32) -> Option<(u32, f32, f32)> {
        let mut best: Option<(u32, f32, f32)> = None;
        let mut best_d2 = max_d * max_d;
        for g in &self.dropped_gear {
            let d2 = dist_sq(x, z, g.x, g.z);
            if d2 <= best_d2 {
                best_d2 = d2;
                best = Some((g.id, g.x, g.z));
            }
        }
        best
    }

    pub fn peek_gear_by_id(&self, id: u32, x: f32, z: f32, max_d: f32) -> Option<GearItem> {
        let r2 = max_d * max_d;
        self.dropped_gear
            .iter()
            .find(|g| g.id == id && dist_sq(x, z, g.x, g.z) <= r2)
            .map(|g| g.item)
    }

    pub fn take_gear_by_id(&mut self, id: u32, x: f32, z: f32, max_d: f32) -> Option<GearItem> {
        let r2 = max_d * max_d;
        if let Some(i) = self
            .dropped_gear
            .iter()
            .position(|g| g.id == id && dist_sq(x, z, g.x, g.z) <= r2)
        {
            return Some(self.dropped_gear.remove(i).item);
        }
        None
    }

    pub fn take_nearest_gear(&mut self, x: f32, z: f32, max_d: f32) -> Option<GearItem> {
        let mut best_i = None;
        let mut best_d2 = max_d * max_d;
        for (i, g) in self.dropped_gear.iter().enumerate() {
            let d2 = dist_sq(x, z, g.x, g.z);
            if d2 <= best_d2 {
                best_d2 = d2;
                best_i = Some(i);
            }
        }
        best_i.map(|i| self.dropped_gear.remove(i).item)
    }

    pub fn cancel_reticles_for_owner(&mut self, owner_id: u32) {
        self.bishop_reticles.retain(|r| r.owner_id != owner_id);
    }

    pub fn fire_light_at(&self, x: f32, z: f32) -> f32 {
        let mut best = 0.0f32;
        for f in &self.fires {
            if !f.alive {
                continue;
            }
            let d = dist(x, z, f.x, f.z);
            if d < 4.0 {
                best = best.max(4.0 - d);
            }
        }
        for gt in &self.ground_torches {
            if gt.fuel <= 0.0 {
                continue;
            }
            let d = dist(x, z, gt.x, gt.z);
            if d < gt.radius {
                best = best.max(gt.radius - d);
            }
        }
        best
    }
}
