//! Arena geometry, permanent `pillar_ruins`, falling/settled `ruins_cavein_obstacle`,
//! ambient `flower_cave` lights, collisions, and line-of-sight / clearance helpers.

use crate::config::*;
use crate::rng::Rng;

#[derive(Clone, Debug)]
pub struct Pillar {
    pub id: u32,
    pub x: f32,
    pub z: f32,
    pub y: f32, // Height above ground (> 0.3 while falling)
    pub permanent: bool,
    pub falling: bool,
    pub falling_timer: f32,
    pub settle_timer: f32,
    pub barrier: bool, // Has tag "charge_barrier"
    pub cooldown: f32, // `recentlycharged` remaining seconds
    pub breaking: bool,
    pub break_timer: f32,
}

impl Pillar {
    pub fn permanent_pillar(id: u32, x: f32, z: f32) -> Self {
        Self {
            id,
            x,
            z,
            y: 0.0,
            permanent: true,
            falling: false,
            falling_timer: 0.0,
            settle_timer: 0.0,
            barrier: true,
            cooldown: 0.0,
            breaking: false,
            break_timer: 0.0,
        }
    }

    pub fn falling_cavein(id: u32, x: f32, z: f32) -> Self {
        Self {
            id,
            x,
            z,
            y: 35.0,
            permanent: false,
            falling: true,
            falling_timer: PILLAR_FALLING_SECS,
            settle_timer: 0.0,
            barrier: false,
            cooldown: 0.0,
            breaking: false,
            break_timer: 0.0,
        }
    }

    pub fn anim_name(&self) -> &'static str {
        if self.breaking {
            "break_big"
        } else if self.falling {
            let progress = 1.0 - (self.falling_timer / PILLAR_FALLING_SECS).clamp(0.0, 1.0);
            if progress < 0.25 {
                "fall1"
            } else if progress < 0.50 {
                "fall2"
            } else if progress < 0.75 {
                "fall3"
            } else {
                "fall4"
            }
        } else {
            "idle1"
        }
    }

    pub fn player_clear_radius(&self) -> f32 {
        if self.permanent {
            PILLAR_PERM_PLAYER_CLEAR
        } else {
            PILLAR_FALLEN_PLAYER_CLEAR
        }
    }

    pub fn ag_collide_radius(&self) -> f32 {
        if self.permanent {
            PILLAR_PERM_AG_COLLIDE
        } else {
            PILLAR_FALLEN_AG_COLLIDE
        }
    }
}

#[derive(Clone, Debug)]
pub struct FlowerLight {
    pub id: u32,
    pub x: f32,
    pub z: f32,
    pub radius: f32,
}

#[derive(Clone, Debug)]
pub struct GroundLantern {
    pub x: f32,
    pub z: f32,
}

#[derive(Clone, Debug)]
pub struct Arena {
    pub center_x: f32,
    pub center_z: f32,
    pub half_x: f32,
    pub half_z: f32,
    pub pillars: Vec<Pillar>,
    pub pending_caveins: Vec<(f32, f32, f32)>, // (delay_rem, x, z) staggered 0.3..2.3s drops
    pub flowers: Vec<FlowerLight>,
    pub next_entity_id: u32,
}

impl Arena {
    pub fn world7(rng: &mut Rng, pillar_jitter: f32) -> Self {
        let mut pillars = Vec::with_capacity(4 + MAX_FALLEN_PILLARS);
        let mut id = 101u32;
        for &(px, pz) in &WORLD7_PILLARS {
            let jx = if pillar_jitter > 0.0 {
                rng.range_f32(-pillar_jitter, pillar_jitter)
            } else {
                0.0
            };
            let jz = if pillar_jitter > 0.0 {
                rng.range_f32(-pillar_jitter, pillar_jitter)
            } else {
                0.0
            };
            pillars.push(Pillar::permanent_pillar(id, px + jx, pz + jz));
            id += 1;
        }
        let mut flowers = Vec::with_capacity(WORLD7_FLOWERS.len());
        let mut fid = 201u32;
        for &(fx, fz, fr) in &WORLD7_FLOWERS {
            let jx = if pillar_jitter > 0.0 {
                rng.range_f32(-pillar_jitter, pillar_jitter)
            } else {
                0.0
            };
            let jz = if pillar_jitter > 0.0 {
                rng.range_f32(-pillar_jitter, pillar_jitter)
            } else {
                0.0
            };
            flowers.push(FlowerLight {
                id: fid,
                x: fx + jx,
                z: fz + jz,
                radius: fr,
            });
            fid += 1;
        }
        Self {
            center_x: ARENA_CENTER_X,
            center_z: ARENA_CENTER_Z,
            half_x: ARENA_HALF_X,
            half_z: ARENA_HALF_Z,
            pillars,
            pending_caveins: Vec::new(),
            flowers,
            next_entity_id: 300,
        }
    }

    pub fn alloc_id(&mut self) -> u32 {
        let id = self.next_entity_id;
        self.next_entity_id += 1;
        id
    }

    #[inline]
    pub fn min_x(&self) -> f32 {
        self.center_x - self.half_x
    }
    #[inline]
    pub fn max_x(&self) -> f32 {
        self.center_x + self.half_x
    }
    #[inline]
    pub fn min_z(&self) -> f32 {
        self.center_z - self.half_z
    }
    #[inline]
    pub fn max_z(&self) -> f32 {
        self.center_z + self.half_z
    }

    #[inline]
    pub fn is_passable(&self, x: f32, z: f32) -> bool {
        x >= self.min_x() && x <= self.max_x() && z >= self.min_z() && z <= self.max_z()
    }

    #[inline]
    pub fn clamp(&self, x: f32, z: f32) -> (f32, f32) {
        (
            x.clamp(self.min_x(), self.max_x()),
            z.clamp(self.min_z(), self.max_z()),
        )
    }

    pub fn spawn_cavein(&mut self, x: f32, z: f32) -> Option<u32> {
        let fallen_count = self.pillars.iter().filter(|p| !p.permanent && !p.breaking).count();
        if fallen_count + self.pending_caveins.len() >= MAX_FALLEN_PILLARS {
            return None;
        }
        let (cx, cz) = self.clamp(x, z);
        // Avoid stacking directly inside a permanent pillar (shared 4.0u exclusion rule).
        for p in &self.pillars {
            if p.permanent && dist(cx, cz, p.x, p.z) < CAVEIN_PILLAR_CLEARANCE {
                return None;
            }
        }
        let id = self.alloc_id();
        self.pillars.push(Pillar::falling_cavein(id, cx, cz));
        Some(id)
    }

    /// Resolve 2D circular capsule collision against all solid pillars (slides tangentially).
    pub fn resolve_player_pos(&self, x: f32, z: f32) -> (f32, f32) {
        let (mut nx, mut nz) = self.clamp(x, z);
        for _ in 0..2 {
            for p in &self.pillars {
                if p.falling || p.breaking {
                    continue;
                }
                let r = p.player_clear_radius();
                let dx = nx - p.x;
                let dz = nz - p.z;
                let d2 = dx * dx + dz * dz;
                if d2 < r * r {
                    let (ux, uz) = if d2 > 1e-12 {
                        let d = d2.sqrt();
                        (dx / d, dz / d)
                    } else if p.x > self.center_x {
                        (-1.0, 0.0)
                    } else {
                        (1.0, 0.0)
                    };
                    nx = p.x + ux * (r + 0.01);
                    nz = p.z + uz * (r + 0.01);
                }
            }
            let c = self.clamp(nx, nz);
            nx = c.0;
            nz = c.1;
        }
        (nx, nz)
    }

    pub fn resolve_ag_walk_pos(&self, x: f32, z: f32) -> (f32, f32) {
        let (mut nx, mut nz) = self.clamp(x, z);
        for p in &self.pillars {
            if p.falling || p.breaking || !p.barrier {
                continue;
            }
            let r = if p.permanent {
                PILLAR_PERM_AG_WALK_CLEAR
            } else {
                PILLAR_FALLEN_AG_COLLIDE
            };
            let dx = nx - p.x;
            let dz = nz - p.z;
            let d2 = dx * dx + dz * dz;
            if d2 < r * r {
                let d = d2.sqrt().max(0.001);
                nx = p.x + (dx / d) * (r + 0.01);
                nz = p.z + (dz / d) * (r + 0.01);
            }
        }
        self.clamp(nx, nz)
    }

    /// Distance from `(x, z)` along unit vector `(ux, uz)` until island edge or solid pillar.
    pub fn clearance_along(&self, x: f32, z: f32, ux: f32, uz: f32, max_dist: f32) -> f32 {
        let mut best = max_dist;
        if ux > 1e-4 {
            best = best.min((self.max_x() - x) / ux);
        } else if ux < -1e-4 {
            best = best.min((self.min_x() - x) / ux);
        }
        if uz > 1e-4 {
            best = best.min((self.max_z() - z) / uz);
        } else if uz < -1e-4 {
            best = best.min((self.min_z() - z) / uz);
        }
        for p in &self.pillars {
            if p.falling || p.breaking {
                continue;
            }
            let rx = p.x - x;
            let rz = p.z - z;
            let proj = rx * ux + rz * uz;
            let r = p.player_clear_radius();
            // Check near-surface range (`proj - r < best`) and exact half-chord exit (`proj + half > 0`)
            // so forward pillars centered past `best` still clip, while rearward off-axis pillars do not.
            if proj + r > 0.0 && proj - r < best {
                let perp2 = (rx * rx + rz * rz) - proj * proj;
                if perp2 < r * r {
                    let half = (r * r - perp2).sqrt();
                    if proj + half > 0.0 {
                        let hit = (proj - half).max(0.0);
                        best = best.min(hit);
                    }
                }
            }
        }
        best.clamp(0.0, max_dist)
    }

    pub fn clearance_8dir(&self, x: f32, z: f32) -> [f32; 8] {
        let mut out = [0.0f32; 8];
        for (i, slot) in out.iter_mut().enumerate() {
            let ang = (i as f32) * std::f32::consts::FRAC_PI_4;
            *slot = self.clearance_along(x, z, ang.cos(), ang.sin(), 20.0) / 20.0;
        }
        out
    }

    /// Returns true if a barrier pillar blocks the segment `(ax, az) -> (bx, bz)`.
    pub fn barrier_blocks(&self, ax: f32, az: f32, bx: f32, bz: f32) -> Option<u32> {
        let dx = bx - ax;
        let dz = bz - az;
        let len = (dx * dx + dz * dz).sqrt();
        if len < 0.5 {
            return None;
        }
        let ux = dx / len;
        let uz = dz / len;
        for p in &self.pillars {
            if !p.barrier || p.falling || p.breaking {
                continue;
            }
            let rx = p.x - ax;
            let rz = p.z - az;
            let proj = rx * ux + rz * uz;
            if proj > 1.2 && proj < len - 0.3 {
                let perp = (rx * (-uz) + rz * ux).abs();
                let pw = if p.permanent { 2.20 } else { 1.65 };
                if perp < pw {
                    return Some(p.id);
                }
            }
        }
        None
    }

    /// Queue a staggered falling cave-in (0.3..2.3s delay before spawn_cavein),
    /// enforcing total fallen + pending capacity and shared pillar clearance upfront.
    pub fn schedule_cavein(&mut self, delay: f32, x: f32, z: f32) -> bool {
        let fallen_count = self.pillars.iter().filter(|p| !p.permanent && !p.breaking).count();
        if fallen_count + self.pending_caveins.len() >= MAX_FALLEN_PILLARS {
            return false;
        }
        let (cx, cz) = self.clamp(x, z);
        if self.pillars.iter().any(|p| p.permanent && dist(cx, cz, p.x, p.z) < CAVEIN_PILLAR_CLEARANCE) {
            return false;
        }
        self.pending_caveins.push((delay.max(0.0), cx, cz));
        true
    }

    /// Advance scheduled/falling cave-in debris, obstacle settle timers, pillar cooldowns, and shatter timers.
    /// Returns list of `(x, z)` coordinates where a falling ceiling rock impacted this tick.
    pub fn tick(&mut self, dt: f32) -> Vec<(f32, f32)> {
        let mut ready = Vec::new();
        self.pending_caveins.retain_mut(|(delay, x, z)| {
            *delay -= dt;
            if *delay <= 0.0 {
                ready.push((*x, *z));
                false
            } else {
                true
            }
        });
        for (rx, rz) in ready {
            let spawned = self.spawn_cavein(rx, rz);
            assert!(
                spawned.is_some(),
                "reserved cave-in failed to realize at ({rx}, {rz})"
            );
        }
        let mut impacts = Vec::new();
        for p in &mut self.pillars {
            if p.cooldown > 0.0 {
                p.cooldown = (p.cooldown - dt).max(0.0);
            }
            if p.falling {
                p.falling_timer -= dt;
                let frac = (p.falling_timer / PILLAR_FALLING_SECS).clamp(0.0, 1.0);
                p.y = 35.0 * frac * frac;
                if p.falling_timer <= 0.0 {
                    p.falling = false;
                    p.falling_timer = 0.0;
                    p.y = 0.0;
                    p.settle_timer = PILLAR_SETTLE_SECS;
                    impacts.push((p.x, p.z));
                }
            } else if !p.permanent && !p.breaking && !p.barrier {
                p.settle_timer -= dt;
                if p.settle_timer <= 0.0 {
                    p.settle_timer = 0.0;
                    p.barrier = true;
                }
            } else if p.breaking {
                p.break_timer -= dt;
            }
        }
        self.pillars.retain(|p| !p.breaking || p.break_timer > 0.0);
        impacts
    }

    pub fn shatter_pillar(&mut self, id: u32) {
        if let Some(p) = self.pillars.iter_mut().find(|p| p.id == id) {
            if p.permanent {
                p.cooldown = AG_PILLAR_PERM_COOLDOWN;
            } else {
                p.cooldown = AG_PILLAR_FALLEN_COOLDOWN;
                p.barrier = false;
                p.breaking = true;
                p.break_timer = 0.35;
            }
        }
    }

    pub fn max_ambient_light_at(&self, x: f32, z: f32) -> f32 {
        let mut best = 0.0f32;
        for f in &self.flowers {
            let d = dist(x, z, f.x, f.z);
            if d <= f.radius {
                // Remaining radius coverage margin (matches light falloff).
                let cov = (f.radius - d).max(0.0);
                if cov > best {
                    best = cov;
                }
            }
        }
        best
    }
}

#[inline]
pub fn dist(ax: f32, az: f32, bx: f32, bz: f32) -> f32 {
    let dx = bx - ax;
    let dz = bz - az;
    (dx * dx + dz * dz).sqrt()
}

#[inline]
pub fn dist_sq(ax: f32, az: f32, bx: f32, bz: f32) -> f32 {
    let dx = bx - ax;
    let dz = bz - az;
    dx * dx + dz * dz
}
