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
    pub settle_ticks: u32,
    pub barrier: bool,            // Has tag "charge_barrier"
    pub player_passthrough: bool, // `ruins_cavein_obstacle.lua` `ischaracterpassthrough` while settling/zero-radius
    pub player_radius: f32,       // Progressive character collision radius (0..PILLAR_FALLEN_PHYS_RADIUS)
    pub obstacle_update_ticks: u32, // `DoPeriodicTask(0.5, OnUpdateObstacleSize)` remaining 30 Hz ticks
    pub cooldown: f32,            // `recentlycharged` remaining seconds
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
            settle_ticks: 0,
            barrier: true,
            player_passthrough: false,
            player_radius: PILLAR_PERM_PHYS_RADIUS,
            obstacle_update_ticks: 0,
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
            settle_ticks: 0,
            barrier: false,
            player_passthrough: true,
            player_radius: 0.0,
            obstacle_update_ticks: 0,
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
        } else if self.player_passthrough || self.player_radius <= 0.0 {
            0.0
        } else {
            self.player_radius + WILSON_PHYSICS_RADIUS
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum FlowerLightState {
    On = 0,
    Recharging = 1,
    Charged = 2,
    Burnt = 3,
}

#[derive(Clone, Debug)]
pub struct FlowerLight {
    pub id: u32,
    pub x: f32,
    pub z: f32,
    pub base_radius: f32,
    pub radius: f32,
    pub state: FlowerLightState,
    pub state_timer: f32,
    pub tween_dur: f32,
    pub tween_elapsed: f32,
    pub heat: f32,
    /// Active smolder countdown (`burnable.lua:StartWildfire`) before igniting (`burn_rem > 0`).
    pub smolder_rem: f32,
    /// Time remaining until the next `SMOLDER_TICK_TIME = 2.0s` `SmolderUpdate` (`burnable.lua:287`).
    pub smolder_tick_rem: f32,
    /// Remaining burn duration (`MakeMediumBurnable`: 20s). Orthogonal to the flower's own
    /// `On`/`Recharging`/`Charged` light cycle until burnout turns it permanently into `Burnt`.
    pub burn_rem: f32,
    /// `Propagator:StartUpdating` 0.5s (15-tick) periodic task countdown (initial delay `0.5..1.17s`).
    pub prop_pulse_ticks: u32,
    /// Heat absorbed within the current 0.5s propagator update window (`propagator.lua:34-35`).
    pub heat_this_update: f32,
    /// Per-update heat cap rerolled via Klei's `outCubic` formula on each 0.5s update.
    pub max_heat_this_update: f32,
}

#[inline]
fn roll_propagator_heat_cap(flashpoint: f32, rng: &mut Rng) -> f32 {
    // Klei `propagator.lua:35` + `easing.lua:76-79`:
    // `(flashpoint / easing.outCubic(math.random(), 1, 3, 1)) * PROPAGATOR_DT`
    let t = rng.next_f32() - 1.0;
    let denom = 3.0 * (t * t * t + 1.0) + 1.0;
    (flashpoint / denom) * PROPAGATOR_DT_SECS
}

#[inline]
fn roll_propagator_init_ticks(rng: &mut Rng) -> u32 {
    PROPAGATOR_PULSE_TICKS + (rng.range_f32(0.0, PROPAGATOR_INIT_JITTER_SECS) * 30.0).round() as u32
}

impl FlowerLight {
    pub fn new_lit(id: u32, x: f32, z: f32, base_radius: f32, rem_on_secs: f32) -> Self {
        Self {
            id,
            x,
            z,
            base_radius,
            radius: base_radius,
            state: FlowerLightState::On,
            state_timer: rem_on_secs,
            tween_dur: 0.0,
            tween_elapsed: 0.0,
            heat: 0.0,
            smolder_rem: 0.0,
            smolder_tick_rem: 0.0,
            burn_rem: 0.0,
            prop_pulse_ticks: 0,
            heat_this_update: 0.0,
            // Klei `propagator.lua:10,27`: initial cap is rolled with default flashpoint=100 before
            // `MakeSmallPropagator` lowers flashpoint to 5..10, so a cold flower absorbs its first pulse uncapped.
            max_heat_this_update: (FLOWER_CAVE_DEFAULT_INIT_FLASHPOINT / 2.9057) * PROPAGATOR_DT_SECS,
        }
    }

    #[inline]
    pub fn is_burning(&self) -> bool {
        self.burn_rem > 0.0 && self.state != FlowerLightState::Burnt
    }

    pub fn turn_off(&mut self, rng: &mut Rng) {
        let tween = FLOWER_CAVE_TWEEN_MIN
            + rng.range_u32((FLOWER_CAVE_TWEEN_MAX - FLOWER_CAVE_TWEEN_MIN) as u32 + 1) as f32;
        self.state = FlowerLightState::Recharging;
        self.tween_dur = tween;
        self.tween_elapsed = 0.0;
        self.state_timer = FLOWER_CAVE_RECHARGE_TIME + tween;
    }

    pub fn turn_on(&mut self, rng: &mut Rng) {
        let tween = FLOWER_CAVE_TWEEN_MIN
            + rng.range_u32((FLOWER_CAVE_TWEEN_MAX - FLOWER_CAVE_TWEEN_MIN) as u32 + 1) as f32;
        self.state = FlowerLightState::On;
        self.tween_dur = tween;
        self.tween_elapsed = 0.0;
        self.radius = 0.0;
        self.state_timer =
            FLOWER_CAVE_LIGHT_TIME + tween + rng.range_f32(0.0, FLOWER_CAVE_LIGHT_JITTER);
    }
}

#[derive(Clone, Debug)]
pub struct GroundLantern {
    pub x: f32,
    pub z: f32,
    pub lit: bool,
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
}

impl GroundTorch {
    #[inline]
    pub fn is_landed(&self) -> bool {
        self.landed
    }

    #[inline]
    pub fn fuel_pct(&self) -> f32 {
        (self.fuel / TORCH_FULL_SECS).clamp(0.0, 1.0)
    }
}

#[derive(Clone, Debug)]
pub struct DropperWeb {
    pub active: bool,
    pub x: f32,
    pub z: f32,
    pub children_inside: u8,
    pub max_children: u8,
    pub regen_timer: f32,
    pub trigger_cd: f32,
}

impl DropperWeb {
    pub fn world7(rng: &mut Rng, active: bool) -> Self {
        let max_children = DROPPERWEB_MIN_CHILDREN
            + rng.range_u32((DROPPERWEB_MAX_CHILDREN - DROPPERWEB_MIN_CHILDREN) as u32 + 1) as u8;
        Self {
            active,
            x: DROPPERWEB_X,
            z: DROPPERWEB_Z,
            children_inside: if active { max_children } else { 0 },
            max_children,
            regen_timer: DROPPERWEB_REGEN_SECS,
            trigger_cd: 0.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Arena {
    pub center_x: f32,
    pub center_z: f32,
    pub half_x: f32,
    pub half_z: f32,
    /// When true, `is_passable` uses the continuous empirical Day 9.74 World 7 tapered footprint;
    /// when false (procedural `randomize=true` arenas), uses the 64x64 1.0u `passable_grid`.
    pub world7_exact_bounds: bool,
    pub grid_origin_x: f32,
    pub grid_origin_z: f32,
    pub passable_grid: [u64; PASSABLE_GRID_DIM],
    /// Small static solid perimeter blockers `(x, z, radius)` (ruins walls, gravestones, statues, rubble).
    pub blockers: Vec<(f32, f32, f32)>,
    /// Verified passable Wilson spawn coordinate for this arena layout.
    pub spawn_x: f32,
    pub spawn_z: f32,
    pub pillars: Vec<Pillar>,
    pub pending_caveins: Vec<(f32, f32, f32)>, // (delay_rem, x, z) staggered 0.3..2.3s drops
    pub pending_miniquake: Vec<(f32, f32, f32)>, // (impact_rem, x, z) ms_miniquake quaker debris
    pub flowers: Vec<FlowerLight>,
    pub ground_torches: Vec<GroundTorch>,
    pub dropper_web: DropperWeb,
    pub next_entity_id: u32,
}

impl Arena {
    pub fn world7(rng: &mut Rng, pillar_jitter: f32) -> Self {
        Self::world7_configured(rng, pillar_jitter, false)
    }

    pub fn world7_configured(rng: &mut Rng, pillar_jitter: f32, spawn_spiders: bool) -> Self {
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
            // Stagger initial ON countdown (55..105s, matching run-06 first dark waves at 67..114s).
            let rem_on = rng.range_f32(55.0, 105.0);
            flowers.push(FlowerLight::new_lit(fid, fx + jx, fz + jz, fr, rem_on));
            fid += 1;
        }
        let mut passable_grid = [0u64; PASSABLE_GRID_DIM];
        for (iz, row) in passable_grid.iter_mut().enumerate() {
            let cz = WORLD7_GRID_ORIGIN_Z + (iz as f32) + 0.5;
            let mut bits = 0u64;
            for ix in 0..PASSABLE_GRID_DIM {
                let cx = WORLD7_GRID_ORIGIN_X + (ix as f32) + 0.5;
                if world7_point_passable(cx, cz) {
                    bits |= 1u64 << ix;
                }
            }
            *row = bits;
        }
        let dropper_web = DropperWeb::world7(rng, spawn_spiders);
        Self {
            center_x: ARENA_CENTER_X,
            center_z: ARENA_CENTER_Z,
            half_x: ARENA_HALF_X,
            half_z: ARENA_HALF_Z,
            world7_exact_bounds: true,
            grid_origin_x: WORLD7_GRID_ORIGIN_X,
            grid_origin_z: WORLD7_GRID_ORIGIN_Z,
            passable_grid,
            blockers: Vec::new(),
            spawn_x: WILSON_WORLD7_START_X,
            spawn_z: WILSON_WORLD7_START_Z,
            pillars,
            pending_caveins: Vec::new(),
            pending_miniquake: Vec::new(),
            flowers,
            ground_torches: Vec::with_capacity(MAX_GROUND_TORCHES),
            dropper_web,
            next_entity_id: 300,
        }
    }

    /// Procedural Ruins labyrinth island for `randomize = true`:
    /// keeps the 4 permanent pillars + central 24x24u brick core, while randomizing tapered/notched
    /// void cliffs (including cliffs tight behind 1-2 pillars), variable `flower_cave` counts &
    /// placements (including sparse/dark arenas), randomized connector entry side, and small solid
    /// perimeter blockers (ruins walls / gravestones / statues / rubble).
    pub fn procedural_randomized(rng: &mut Rng, pillar_jitter: f32, spawn_spiders: bool) -> Self {
        let cx = ARENA_CENTER_X;
        let cz = ARENA_CENTER_Z;
        let ox = WORLD7_GRID_ORIGIN_X;
        let oz = WORLD7_GRID_ORIGIN_Z;

        // 1. 4 permanent pillars around the central brick core with optional jitter.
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

        // 2. Base tapered superellipse island + guaranteed 33.6x33.6u WalledGarden pillar deck
        //    (keeps >= 4.0u walkable hiding room behind all 4 permanent pillars at ±12u in 90% of eps).
        let rx = rng.range_f32(21.0, 28.0);
        let rz = rng.range_f32(21.0, 28.0);
        let exp_p = rng.range_f32(2.4, 4.4);
        let mut grid = [0u64; PASSABLE_GRID_DIM];
        let set_cell = |g: &mut [u64; PASSABLE_GRID_DIM], ix: i32, iz: i32, val: bool| {
            if (0..PASSABLE_GRID_DIM as i32).contains(&ix) && (0..PASSABLE_GRID_DIM as i32).contains(&iz) {
                if val {
                    g[iz as usize] |= 1u64 << (ix as u32);
                } else {
                    g[iz as usize] &= !(1u64 << (ix as u32));
                }
            }
        };
        let in_inner_core = |x: f32, z: f32| -> bool { (x - cx).abs() <= 12.2 && (z - cz).abs() <= 12.2 };
        let in_core = |x: f32, z: f32| -> bool { (x - cx).abs() <= 16.8 && (z - cz).abs() <= 16.8 };

        for iz in 0..PASSABLE_GRID_DIM {
            let wz = oz + (iz as f32) + 0.5;
            for ix in 0..PASSABLE_GRID_DIM {
                let wx = ox + (ix as f32) + 0.5;
                let nx = ((wx - cx).abs() / rx).powf(exp_p);
                let nz = ((wz - cz).abs() / rz).powf(exp_p);
                if (nx + nz) <= 1.0 || in_core(wx, wz) {
                    set_cell(&mut grid, ix as i32, iz as i32, true);
                }
            }
        }

        // 3. Carve 1..3 randomized perimeter void notches (never cutting the central brick core).
        let n_notches = 1 + rng.range_u32(3);
        for _ in 0..n_notches {
            let ang = rng.range_f32(0.0, std::f32::consts::TAU);
            let nr = rng.range_f32(17.5, 26.5);
            let ncx = cx + ang.cos() * nr;
            let ncz = cz + ang.sin() * nr;
            let nrad = rng.range_f32(4.0, 8.5);
            for iz in 0..PASSABLE_GRID_DIM {
                let wz = oz + (iz as f32) + 0.5;
                for ix in 0..PASSABLE_GRID_DIM {
                    let wx = ox + (ix as f32) + 0.5;
                    if !in_core(wx, wz) && dist_sq(wx, wz, ncx, ncz) <= nrad * nrad {
                        set_cell(&mut grid, ix as i32, iz as i32, false);
                    }
                }
            }
        }

        // 4. With 10% probability (`rev 14`, reduced from 45% so 90% of training episodes retain
        //    3-4 fully hideable permanent pillars), carve a tight cliff behind 1-2 permanent pillars.
        if rng.chance(PROCEDURAL_TIGHT_CLIFF_PROB) {
            let n_tight = 1 + rng.range_u32(2) as usize;
            let first_p = rng.range_u32(4) as usize;
            for k in 0..n_tight {
                let pi = (first_p + k * (1 + rng.range_u32(2) as usize)) % 4;
                let p = &pillars[pi];
                let odx = p.x - cx;
                let odz = p.z - cz;
                let olen = odx.hypot(odz).max(1.0);
                let ux = odx / olen;
                let uz = odz / olen;
                // Carve outside a half-plane just behind this pillar's outer face (+1.4..2.6u past center,
                // i.e. within PILLAR_PERM_PLAYER_CLEAR=2.85u so Wilson cannot squeeze behind it!).
                let margin = rng.range_f32(1.4, 2.5);
                let clip_proj = olen + margin;
                for iz in 0..PASSABLE_GRID_DIM {
                    let wz = oz + (iz as f32) + 0.5;
                    for ix in 0..PASSABLE_GRID_DIM {
                        let wx = ox + (ix as f32) + 0.5;
                        let dx = wx - cx;
                        let dz = wz - cz;
                        let proj = dx * ux + dz * uz;
                        let perp = (dx * (-uz) + dz * ux).abs();
                        if !in_inner_core(wx, wz) && proj > clip_proj && perp < 11.0 {
                            set_cell(&mut grid, ix as i32, iz as i32, false);
                        }
                    }
                }
            }
        }

        // 5. Add a randomized connector entry tongue on a random cardinal side (S/N/W/E)
        //    and spawn Wilson near the entry tongue facing AG across the core.
        let entry_side = rng.range_u32(4);
        let tongue_half_w = rng.range_f32(3.5, 5.5);
        let tongue_len = rng.range_f32(17.5, 23.0);
        let (edir_x, edir_z) = match entry_side {
            0 => (0.0f32, -1.0f32), // South (like World 7)
            1 => (0.0, 1.0),        // North
            2 => (-1.0, 0.0),       // West
            _ => (1.0, 0.0),        // East
        };
        let offset_perp = rng.range_f32(-3.5, 3.5);
        for iz in 0..PASSABLE_GRID_DIM {
            let wz = oz + (iz as f32) + 0.5;
            for ix in 0..PASSABLE_GRID_DIM {
                let wx = ox + (ix as f32) + 0.5;
                let dx = wx - cx;
                let dz = wz - cz;
                let along = dx * edir_x + dz * edir_z;
                let perp = (dx * (-edir_z) + dz * edir_x - offset_perp).abs();
                if along >= 10.0 && along <= tongue_len && perp <= tongue_half_w {
                    set_cell(&mut grid, ix as i32, iz as i32, true);
                }
            }
        }

        // Guarantee each permanent pillar base sits on passable ground (never floating in void).
        for p in &pillars {
            let ix0 = (p.x - ox).floor() as i32;
            let iz0 = (p.z - oz).floor() as i32;
            for dz in -1..=1 {
                for dx in -1..=1 {
                    set_cell(&mut grid, ix0 + dx, iz0 + dz, true);
                }
            }
        }

        let is_grid_passable = |g: &[u64; PASSABLE_GRID_DIM], x: f32, z: f32| -> bool {
            let ix = (x - ox).floor() as i32;
            let iz = (z - oz).floor() as i32;
            if (0..PASSABLE_GRID_DIM as i32).contains(&ix) && (0..PASSABLE_GRID_DIM as i32).contains(&iz) {
                (g[iz as usize] >> (ix as u32)) & 1 != 0
            } else {
                false
            }
        };

        // Pick Wilson spawn along the entry tongue (14..19u from center, clear of pillars).
        let spawn_along = rng.range_f32(14.5, (tongue_len - 1.5).max(15.0));
        let raw_sx = cx + edir_x * spawn_along - edir_z * offset_perp;
        let raw_sz = cz + edir_z * spawn_along + edir_x * offset_perp;

        // 6. Variable flower_cave count (3..10, including sparse/dark arenas) & randomized positions.
        let n_flowers = (3 + rng.range_u32(8)) as usize;
        let mut flowers = Vec::with_capacity(n_flowers);
        let mut fid = 201u32;
        for _ in 0..n_flowers {
            for _attempt in 0..24 {
                let ang = rng.range_f32(0.0, std::f32::consts::TAU);
                let fr = rng.range_f32(3.0, 19.5);
                let fx = cx + ang.cos() * fr;
                let fz = cz + ang.sin() * fr;
                if !is_grid_passable(&grid, fx, fz) {
                    continue;
                }
                if pillars.iter().any(|p| dist(fx, fz, p.x, p.z) < 2.6) {
                    continue;
                }
                let base_r = if rng.chance(0.30) { 12.54 } else { 8.19 };
                let rem_on = rng.range_f32(30.0, 105.0);
                let mut fl = FlowerLight::new_lit(fid, fx, fz, base_r, rem_on);
                // In sparse arenas (<=5 flowers), occasionally start a flower already recharging dark.
                if n_flowers <= 5 && rng.chance(0.25) {
                    fl.state = FlowerLightState::Recharging;
                    fl.radius = 0.0;
                    fl.state_timer = rng.range_f32(30.0, 95.0);
                }
                flowers.push(fl);
                fid += 1;
                break;
            }
        }

        // 7. Authentic `WalledGarden` perimeter `wall_ruins` blocker clusters (~70% of randomized
        //    episodes, matching `scripts/map/static_layouts/walledgarden.lua` ±17.5u walls with
        //    wide cardinal doorways) PLUS occasional small scattered perimeter rubble blockers.
        let n_blockers = rng.range_u32(7) as usize;
        let mut blockers = Vec::with_capacity(n_blockers + 32);
        if rng.chance(PROCEDURAL_WALLEDGARDEN_PROB) {
            let hw = WALLEDGARDEN_WALL_HALF;
            let wr = WALLEDGARDEN_WALL_RADIUS;
            // Place flanking wall segments near each corner on all 4 sides, leaving ~12u central doorway gaps.
            let seg_offsets: [f32; 8] = [-15.5, -13.7, -11.9, -10.1, 10.1, 11.9, 13.7, 15.5];
            let sides: [(f32, f32, bool); 4] = [
                (0.0, -hw, true),  // South wall (x varies)
                (0.0, hw, true),   // North wall (x varies)
                (-hw, 0.0, false), // West wall (z varies)
                (hw, 0.0, false),  // East wall (z varies)
            ];
            for &(ox_s, oz_s, horiz) in &sides {
                for &off in &seg_offsets {
                    // Leave random broken gaps like DST's `brokenwall_ruins` segments
                    if rng.chance(0.25) {
                        continue;
                    }
                    let bx = cx + if horiz { off } else { ox_s };
                    let bz = cz + if horiz { oz_s } else { off };
                    if !is_grid_passable(&grid, bx, bz) {
                        continue;
                    }
                    if pillars.iter().any(|p| dist(bx, bz, p.x, p.z) < 5.0) {
                        continue;
                    }
                    if dist(bx, bz, AG_WORLD7_START_X, AG_WORLD7_START_Z) < 8.0
                        || dist(bx, bz, raw_sx, raw_sz) < 4.5
                    {
                        continue;
                    }
                    blockers.push((bx, bz, wr));
                }
            }
        }
        for _ in 0..n_blockers {
            for _attempt in 0..20 {
                let ang = rng.range_f32(0.0, std::f32::consts::TAU);
                let br_dist = rng.range_f32(13.5, 22.5);
                let bx = cx + ang.cos() * br_dist;
                let bz = cz + ang.sin() * br_dist;
                if !is_grid_passable(&grid, bx, bz) {
                    continue;
                }
                if pillars.iter().any(|p| dist(bx, bz, p.x, p.z) < 4.5) {
                    continue;
                }
                if dist(bx, bz, AG_WORLD7_START_X, AG_WORLD7_START_Z) < 8.0
                    || dist(bx, bz, raw_sx, raw_sz) < 4.0
                {
                    continue;
                }
                let brad = rng.range_f32(0.5, 1.1);
                blockers.push((bx, bz, brad));
                break;
            }
        }

        // 8. DropperWeb on a passable perimeter spot (default SE corner when passable).
        let mut dropper_web = DropperWeb::world7(rng, spawn_spiders);
        if !is_grid_passable(&grid, dropper_web.x, dropper_web.z) {
            for _ in 0..20 {
                let ang = rng.range_f32(0.0, std::f32::consts::TAU);
                let r = rng.range_f32(14.0, 20.0);
                let wx = cx + ang.cos() * r;
                let wz = cz + ang.sin() * r;
                if is_grid_passable(&grid, wx, wz) && dist(wx, wz, raw_sx, raw_sz) > 6.0 {
                    dropper_web.x = wx;
                    dropper_web.z = wz;
                    break;
                }
            }
        }

        let mut arena = Self {
            center_x: cx,
            center_z: cz,
            half_x: rx,
            half_z: rz,
            world7_exact_bounds: false,
            grid_origin_x: ox,
            grid_origin_z: oz,
            passable_grid: grid,
            blockers,
            spawn_x: raw_sx,
            spawn_z: raw_sz,
            pillars,
            pending_caveins: Vec::new(),
            pending_miniquake: Vec::new(),
            flowers,
            ground_torches: Vec::with_capacity(MAX_GROUND_TORCHES),
            dropper_web,
            next_entity_id: 300,
        };
        let (sx, sz) = arena.resolve_player_pos(raw_sx, raw_sz);
        arena.spawn_x = sx;
        arena.spawn_z = sz;
        arena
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
        if self.world7_exact_bounds {
            return world7_point_passable(x, z);
        }
        let ix = (x - self.grid_origin_x).floor() as i32;
        let iz = (z - self.grid_origin_z).floor() as i32;
        if (0..PASSABLE_GRID_DIM as i32).contains(&ix) && (0..PASSABLE_GRID_DIM as i32).contains(&iz) {
            (self.passable_grid[iz as usize] >> (ix as u32)) & 1 != 0
        } else {
            false
        }
    }

    pub fn clamp(&self, x: f32, z: f32) -> (f32, f32) {
        if self.is_passable(x, z) {
            return (x, z);
        }
        if self.world7_exact_bounds {
            let cz = z.clamp(538.5, 595.5);
            if let Some((lo_x, hi_x)) = world7_x_bounds(cz) {
                return (x.clamp(lo_x, hi_x), cz);
            }
        }
        // Nearest passable point search around (x, z), falling back to binary pull toward arena center.
        for &r in &[0.5f32, 1.0, 1.5, 2.5, 4.0] {
            for k in 0..16u32 {
                let ang = (k as f32) * (std::f32::consts::TAU / 16.0);
                let cx = x + ang.cos() * r;
                let cz = z + ang.sin() * r;
                if self.is_passable(cx, cz) {
                    return (cx, cz);
                }
            }
        }
        let mut lo = 0.0f32;
        let mut hi = 1.0f32;
        for _ in 0..10 {
            let mid = 0.5 * (lo + hi);
            let mx = self.center_x + (x - self.center_x) * mid;
            let mz = self.center_z + (z - self.center_z) * mid;
            if self.is_passable(mx, mz) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        (
            self.center_x + (x - self.center_x) * lo,
            self.center_z + (z - self.center_z) * lo,
        )
    }

    /// Resolve a player walking step from passable `(prev_x, prev_z)` toward `(raw_x, raw_z)` with
    /// smooth axis-aligned cliff sliding (stops cleanly when pushing perpendicular into a cliff edge).
    pub fn resolve_player_move(&self, prev_x: f32, prev_z: f32, raw_x: f32, raw_z: f32) -> (f32, f32) {
        let (cx, cz) = if self.is_passable(raw_x, raw_z) {
            (raw_x, raw_z)
        } else if self.is_passable(raw_x, prev_z) {
            (raw_x, prev_z)
        } else if self.is_passable(prev_x, raw_z) {
            (prev_x, raw_z)
        } else if self.is_passable(prev_x, prev_z) {
            (prev_x, prev_z)
        } else {
            self.clamp(raw_x, raw_z)
        };
        self.resolve_player_pos(cx, cz)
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

    /// Resolve 2D circular capsule collision against all solid pillars & perimeter blockers.
    pub fn resolve_player_pos(&self, x: f32, z: f32) -> (f32, f32) {
        let (mut nx, mut nz) = self.clamp(x, z);
        for _ in 0..2 {
            for p in &self.pillars {
                let r = p.player_clear_radius();
                if p.falling || p.breaking || r <= 0.0 {
                    continue;
                }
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
            for &(bx, bz, br) in &self.blockers {
                let r = br + WILSON_PHYSICS_RADIUS;
                let dx = nx - bx;
                let dz = nz - bz;
                let d2 = dx * dx + dz * dz;
                if d2 < r * r {
                    let (ux, uz) = if d2 > 1e-12 {
                        let d = d2.sqrt();
                        (dx / d, dz / d)
                    } else if bx > self.center_x {
                        (-1.0, 0.0)
                    } else {
                        (1.0, 0.0)
                    };
                    nx = bx + ux * (r + 0.01);
                    nz = bz + uz * (r + 0.01);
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
        for &(bx, bz, br) in &self.blockers {
            let r = br + AG_PHYSICS_RADIUS;
            let dx = nx - bx;
            let dz = nz - bz;
            let d2 = dx * dx + dz * dz;
            if d2 < r * r {
                let d = d2.sqrt().max(0.001);
                nx = bx + (dx / d) * (r + 0.01);
                nz = bz + (dz / d) * (r + 0.01);
            }
        }
        self.clamp(nx, nz)
    }

    /// Resolve solid 2D capsule collision against cooldown barrier pillars during `AgState::Charge`
    /// (`minotaur.lua`: `recentlycharged` skips stun/quake callbacks, NOT `COLLISION.OBSTACLES`).
    /// Slides AG tangentially around solid cooldown pillars while keeping its charge heading intact.
    pub fn resolve_ag_cooldown_pillars(
        &self,
        x: f32,
        z: f32,
        fallback_dx: f32,
        fallback_dz: f32,
    ) -> (f32, f32) {
        let (mut nx, mut nz) = self.clamp(x, z);
        for _ in 0..2 {
            for p in &self.pillars {
                if !p.barrier || p.falling || p.breaking || p.cooldown <= 0.0 {
                    continue;
                }
                let r = p.ag_collide_radius();
                let dx = nx - p.x;
                let dz = nz - p.z;
                let d2 = dx * dx + dz * dz;
                if d2 < r * r {
                    let (ux, uz) = if d2 > 1e-12 {
                        let d = d2.sqrt();
                        (dx / d, dz / d)
                    } else {
                        let fl = fallback_dx.hypot(fallback_dz);
                        if fl > 1e-6 {
                            (-fallback_dx / fl, -fallback_dz / fl)
                        } else if p.x > self.center_x {
                            (-1.0, 0.0)
                        } else {
                            (1.0, 0.0)
                        }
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

    /// Distance from `(x, z)` along unit vector `(ux, uz)` until void cliff, solid pillar, or blocker.
    /// Uses 0.5u ground raymarching + 2-step binary refinement (0.125u), matching live Lua `compute_clr8`.
    pub fn clearance_along(&self, x: f32, z: f32, ux: f32, uz: f32, max_dist: f32) -> f32 {
        let mut best = max_dist;
        let max_steps = (max_dist / 0.5).ceil() as u32;
        for step in 1..=max_steps {
            let d = ((step as f32) * 0.5).min(max_dist);
            if !self.is_passable(x + ux * d, z + uz * d) {
                let mut lo = ((step - 1) as f32) * 0.5;
                let mut hi = d;
                for _ in 0..2 {
                    let mid = 0.5 * (lo + hi);
                    if self.is_passable(x + ux * mid, z + uz * mid) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                best = best.min(lo);
                break;
            }
        }
        for p in &self.pillars {
            let r = p.player_clear_radius();
            if p.falling || p.breaking || r <= 0.0 {
                continue;
            }
            let rx = p.x - x;
            let rz = p.z - z;
            let proj = rx * ux + rz * uz;
            if proj > 0.0 && proj - r < best {
                let perp2 = (rx * rx + rz * rz) - proj * proj;
                if perp2 < r * r {
                    let half = (r * r - perp2).sqrt();
                    let hit = (proj - half).max(0.0);
                    best = best.min(hit);
                }
            }
        }
        for &(bx, bz, br) in &self.blockers {
            let r = br + WILSON_PHYSICS_RADIUS;
            let rx = bx - x;
            let rz = bz - z;
            let proj = rx * ux + rz * uz;
            if proj > 0.0 && proj - r < best {
                let perp2 = (rx * rx + rz * rz) - proj * proj;
                if perp2 < r * r {
                    let half = (r * r - perp2).sqrt();
                    let hit = (proj - half).max(0.0);
                    best = best.min(hit);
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

    /// Schedule Klei `ms_miniquake` (`minotaur.lua:209`, `quaker.lua:384-396,632-641`):
    /// `20` debris items over `2.5s` around `(center_x, center_z)` with linear `U(0, 1) * 20u`
    /// radius and 12-ray fan validation (`FindValidPositionByFan`).
    pub fn schedule_miniquake_debris(&mut self, center_x: f32, center_z: f32, rng: &mut Rng) {
        let step_dt = MINIQUAKE_DURATION_SECS / (MINIQUAKE_DEBRIS_COUNT as f32);
        for k in 0..MINIQUAKE_DEBRIS_COUNT {
            let base_theta = rng.range_f32(0.0, std::f32::consts::TAU);
            let r = rng.range_f32(0.0, 1.0) * MINIQUAKE_RADIUS;
            let mut chosen = None;
            for attempt in 0..12u32 {
                let theta = base_theta + (attempt as f32) * (std::f32::consts::TAU / 12.0);
                let x = center_x + theta.cos() * r;
                let z = center_z + theta.sin() * r;
                if self.is_passable(x, z) {
                    chosen = Some((x, z));
                    break;
                }
            }
            if let Some((mx, mz)) = chosen {
                let impact_rem = (k as f32) * step_dt + MINIQUAKE_FALL_SECS;
                self.pending_miniquake.push((impact_rem, mx, mz));
            }
        }
    }

    /// Advance `ms_miniquake` debris impact timers; returns `(x, z)` coordinates that hit ground this tick.
    pub fn tick_miniquake(&mut self, dt: f32) -> Vec<(f32, f32)> {
        let mut impacts = Vec::new();
        self.pending_miniquake.retain_mut(|(rem, x, z)| {
            *rem -= dt;
            if *rem <= 0.0 {
                impacts.push((*x, *z));
                false
            } else {
                true
            }
        });
        impacts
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
                    p.settle_ticks = PILLAR_SETTLE_TICKS;
                    impacts.push((p.x, p.z));
                }
            } else if !p.permanent && !p.breaking && !p.barrier {
                p.settle_ticks = p.settle_ticks.saturating_sub(1);
                if p.settle_ticks == 0 {
                    p.barrier = true;
                    p.obstacle_update_ticks = 0;
                }
            } else if p.breaking {
                p.break_timer -= dt;
            }
        }
        self.pillars.retain(|p| !p.breaking || p.break_timer > 0.0);
        impacts
    }

    /// Progressive character capsule sizing for settled `ruins_cavein_obstacle` rocks
    /// (`ruins_cavein_obstacle.lua` `OnChangeToObstacle` + `DoPeriodicTask(0.5, OnUpdateObstacleSize)`):
    /// evaluates immediately on settle completion (`obstacle_update_ticks == 0`) and every exact
    /// 15 ticks (0.5 s @ 30 Hz) until `player_radius` reaches `PILLAR_FALLEN_PHYS_RADIUS` (1.0 u).
    /// Any positive clearance establishes a partial capsule (`player_passthrough = false`) so
    /// Wilson cannot walk inward back through the rock.
    pub fn update_cavein_passthrough(&mut self, px: f32, pz: f32) {
        for p in &mut self.pillars {
            if !p.permanent
                && !p.falling
                && !p.breaking
                && p.barrier
                && p.player_radius < PILLAR_FALLEN_PHYS_RADIUS
            {
                if p.obstacle_update_ticks > 0 {
                    p.obstacle_update_ticks -= 1;
                    if p.obstacle_update_ticks > 0 {
                        continue;
                    }
                }
                let avail = (dist(px, pz, p.x, p.z) - WILSON_PHYSICS_RADIUS)
                    .clamp(0.0, PILLAR_FALLEN_PHYS_RADIUS);
                if avail > 0.0 {
                    p.player_radius = avail;
                    p.player_passthrough = false;
                }
                p.obstacle_update_ticks = if p.player_radius < PILLAR_FALLEN_PHYS_RADIUS {
                    PILLAR_OBSTACLE_UPDATE_TICKS
                } else {
                    0
                };
            }
        }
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

    /// Launch a lit tossed torch (`torch.lua` + `components/complexprojectile.lua`):
    /// `LAUNCH_OFFSET = (0.25, 1.0, 0)`, `horizontalSpeed = 15`, `gravity = -35`, `usehigharc = true`.
    /// All active torches stay in simulation state (observation serialization caps at nearest 4).
    pub fn spawn_ground_torch(
        &mut self,
        start_x: f32,
        start_z: f32,
        target_x: f32,
        target_z: f32,
        fuel: f32,
        fuel_rate_mult: f32,
        radius: f32,
    ) -> u32 {
        let (tx, tz) = self.clamp(target_x, target_z);
        let raw_dx = tx - start_x;
        let raw_dz = tz - start_z;
        let raw_d = (raw_dx * raw_dx + raw_dz * raw_dz).sqrt();
        let (dir_x, dir_z) = if raw_d > 1e-4 {
            (raw_dx / raw_d, raw_dz / raw_d)
        } else {
            (1.0, 0.0)
        };
        let (sx, sz) = self.clamp(
            start_x + dir_x * TORCH_TOSS_LAUNCH_OFFSET_X,
            start_z + dir_z * TORCH_TOSS_LAUNCH_OFFSET_X,
        );
        let sy = TORCH_TOSS_LAUNCH_OFFSET_Y;
        let dx = tx - sx;
        let dz = tz - sz;
        let range = (dx * dx + dz * dz).sqrt();
        let dy = -sy;
        let speed = TORCH_TOSS_SPEED;
        let speed_sq = speed * speed;
        let g = -TORCH_TOSS_GRAVITY;
        let disc = speed_sq * speed_sq - g * (g * range * range + 2.0 * dy * speed_sq);
        let angle = if range <= 1e-4 {
            std::f32::consts::FRAC_PI_2
        } else if disc >= 0.0 {
            let disc_sqrt = disc.sqrt();
            let gx = g * range;
            let angle_a = ((speed_sq - disc_sqrt) / gx).atan();
            let angle_b = ((speed_sq + disc_sqrt) / gx).atan();
            angle_a.max(angle_b) // usehigharc = true
        } else {
            30.0_f32.to_radians()
        };
        let (fdir_x, fdir_z) = if range > 1e-4 {
            (dx / range, dz / range)
        } else {
            (dir_x, dir_z)
        };
        let hspeed = angle.cos() * speed;
        let vx = fdir_x * hspeed;
        let vz = fdir_z * hspeed;
        let vy = angle.sin() * speed;
        if fuel <= 0.0 {
            return 0;
        }
        let id = self.alloc_id();
        self.ground_torches.push(GroundTorch {
            id,
            x: sx,
            y: sy,
            z: sz,
            vx,
            vy,
            vz,
            landed: false,
            fuel,
            fuel_rate_mult: fuel_rate_mult.max(0.05),
            radius,
        });
        id
    }

    pub fn tick_ground_torches(&mut self, dt: f32) {
        for i in 0..self.ground_torches.len() {
            if !self.ground_torches[i].landed {
                let raw_x = self.ground_torches[i].x + self.ground_torches[i].vx * dt;
                let raw_z = self.ground_torches[i].z + self.ground_torches[i].vz * dt;
                let (cx, cz) = self.clamp(raw_x, raw_z);
                let gt = &mut self.ground_torches[i];
                gt.x = cx;
                gt.z = cz;
                gt.y += gt.vy * dt;
                gt.vy += TORCH_TOSS_GRAVITY * dt;
                if gt.vy < 0.0 && gt.y <= TORCH_TOSS_LAND_Y {
                    let (lx, lz) = self.resolve_player_pos(cx, cz);
                    let gt = &mut self.ground_torches[i];
                    gt.x = lx;
                    gt.z = lz;
                    gt.y = 0.0;
                    gt.vx = 0.0;
                    gt.vy = 0.0;
                    gt.vz = 0.0;
                    gt.landed = true;
                }
            }
            let gt = &mut self.ground_torches[i];
            gt.fuel = (gt.fuel - dt * gt.fuel_rate_mult).max(0.0);
        }
        self.ground_torches.retain(|gt| gt.fuel > 0.0);
    }

    /// True if any landed lit ground torch is within `max_dist` of `(px, pz)`.
    pub fn has_landed_torch_within(&self, px: f32, pz: f32, max_dist: f32) -> bool {
        self.ground_torches.iter().any(|gt| {
            gt.is_landed() && gt.fuel > 0.0 && dist(px, pz, gt.x, gt.z) <= max_dist
        })
    }

    /// Pick up the nearest landed lit ground torch within `max_dist`, returning its remaining fuel.
    pub fn pickup_nearest_torch(&mut self, px: f32, pz: f32, max_dist: f32) -> Option<f32> {
        let mut best: Option<(f32, usize)> = None;
        for (i, gt) in self.ground_torches.iter().enumerate() {
            if !gt.is_landed() || gt.fuel <= 0.0 {
                continue;
            }
            let d = dist(px, pz, gt.x, gt.z);
            if d <= max_dist && best.map_or(true, |(bd, _)| d < bd) {
                best = Some((d, i));
            }
        }
        best.map(|(_, idx)| self.ground_torches.remove(idx).fuel)
    }

    /// Advance `flower_cave*` light cycles (`flower_cave.lua`) and `PROPAGATOR_DT = 0.5s` fire
    /// propagation (`propagator.lua`, `burnable.lua`).
    /// `external_lights`: `(x, z, radius)` circles from Wilson/lantern/AG fire; active ground torches
    /// and currently-lit neighboring flowers are included automatically.
    /// `ag_fire_pulse`: `Some((x, z))` on ticks where burning AG's 0.5s propagator pulse fires.
    /// Returns positions of burning flowers whose 0.5s propagator pulse fired on this tick.
    pub fn tick_flowers(
        &mut self,
        dt: f32,
        external_lights: &[(f32, f32, f32)],
        ag_fire_pulse: Option<(f32, f32)>,
        rng: &mut Rng,
    ) -> Vec<(f32, f32)> {
        let lit_flowers: Vec<(u32, f32, f32, f32)> = self
            .flowers
            .iter()
            .filter_map(|f| {
                let r = if f.state == FlowerLightState::Burnt {
                    0.0
                } else if f.is_burning() {
                    f.radius.max(FLOWER_CAVE_FIRE_LIGHT_RADIUS)
                } else {
                    f.radius
                };
                (r > 0.5).then_some((f.id, f.x, f.z, r))
            })
            .collect();
        let torches: Vec<(f32, f32, f32)> = self
            .ground_torches
            .iter()
            .filter(|t| t.fuel > 0.0)
            .map(|t| (t.x, t.z, t.radius))
            .collect();

        // Pass A: Snapshot retained heat for `Burnable:SmolderUpdate` (12u) and advance each
        // active flower's 0.5s `Propagator:OnUpdate` pulse (heat decay, cubic cap reroll, spread).
        let mut heat_sources: Vec<(Option<u32>, f32, f32, f32, f32)> = Vec::new();
        let mut burning_flower_pulses: Vec<(f32, f32)> = Vec::new();
        if let Some((fx, fz)) = ag_fire_pulse {
            heat_sources.push((None, fx, fz, AG_FIRE_PROP_RANGE, AG_FIRE_HEAT_OUTPUT));
        }
        let mut flower_heats: Vec<(f32, f32, f32)> = Vec::new();
        for fl in &mut self.flowers {
            if fl.state == FlowerLightState::Burnt {
                fl.prop_pulse_ticks = 0;
                continue;
            }
            if fl.heat > 0.0 {
                flower_heats.push((fl.x, fl.z, fl.heat));
            }
            if fl.heat > 0.0 || fl.is_burning() {
                if fl.prop_pulse_ticks == 0 {
                    fl.prop_pulse_ticks = roll_propagator_init_ticks(rng);
                }
                fl.prop_pulse_ticks -= 1;
                if fl.prop_pulse_ticks == 0 {
                    fl.prop_pulse_ticks = PROPAGATOR_PULSE_TICKS;
                    fl.heat_this_update = 0.0;
                    fl.max_heat_this_update = roll_propagator_heat_cap(FLOWER_CAVE_FLASHPOINT, rng);
                    if fl.heat > 0.0 {
                        fl.heat = (fl.heat - FLOWER_CAVE_HEAT_DECAY * PROPAGATOR_DT_SECS).max(0.0);
                    }
                    if fl.is_burning() {
                        heat_sources.push((
                            Some(fl.id),
                            fl.x,
                            fl.z,
                            FLOWER_CAVE_PROP_RANGE,
                            FLOWER_CAVE_HEAT_OUTPUT,
                        ));
                        burning_flower_pulses.push((fl.x, fl.z));
                    }
                }
            } else {
                fl.prop_pulse_ticks = 0;
                fl.heat_this_update = 0.0;
            }
        }

        let is_lit = |fid: u32, fx: f32, fz: f32| -> bool {
            for &(lx, lz, lr) in external_lights {
                if lr > 0.0 && dist(fx, fz, lx, lz) <= lr {
                    return true;
                }
            }
            for &(tx, tz, tr) in &torches {
                if tr > 0.0 && dist(fx, fz, tx, tz) <= tr {
                    return true;
                }
            }
            for &(oid, ox, oz, orad) in &lit_flowers {
                if oid != fid && dist(fx, fz, ox, oz) <= orad {
                    return true;
                }
            }
            false
        };

        // Pass B: Apply pulsing heat sources, smolder/burn countdowns, and orthogonal light cycles.
        for fl in &mut self.flowers {
            if fl.state == FlowerLightState::Burnt {
                fl.radius = 0.0;
                continue;
            }

            // Orthogonal fire lifecycle (`propagator.lua`, `burnable.lua:SmolderUpdate`/`Ignite`):
            // flower retains its own light & recharge cycle while smoldering and burning until burnout.
            if fl.burn_rem > 0.0 {
                fl.burn_rem -= dt;
                if fl.burn_rem <= 0.0 {
                    fl.state = FlowerLightState::Burnt;
                    fl.burn_rem = 0.0;
                    fl.smolder_rem = 0.0;
                    fl.smolder_tick_rem = 0.0;
                    fl.prop_pulse_ticks = 0;
                    fl.heat_this_update = 0.0;
                    fl.state_timer = 0.0;
                    fl.tween_dur = 0.0;
                    fl.tween_elapsed = 0.0;
                    fl.radius = 0.0;
                    fl.heat = 0.0;
                    continue;
                }
            } else if fl.smolder_rem > 0.0 {
                // `Burnable:StartWildfire` runs `SmolderUpdate` periodically every `SMOLDER_TICK_TIME = 2.0s`
                // after a random `0..2.0s` initial phase (`burnable.lua:212-288`).
                fl.smolder_tick_rem -= dt;
                if fl.smolder_tick_rem <= 0.0 {
                    fl.smolder_tick_rem += FLOWER_CAVE_SMOLDER_TICK_SECS;
                    let r12_sq = FLOWER_CAVE_SMOLDER_HEAT_RADIUS * FLOWER_CAVE_SMOLDER_HEAT_RADIUS;
                    let mut nearby_heat = 0.0f32;
                    for &(hx, hz, hval) in &flower_heats {
                        if dist_sq(fl.x, fl.z, hx, hz) <= r12_sq {
                            nearby_heat += hval;
                        }
                    }
                    let t = ((nearby_heat - FLOWER_CAVE_SMOLDER_HEAT_MIN)
                        / (FLOWER_CAVE_SMOLDER_HEAT_MAX - FLOWER_CAVE_SMOLDER_HEAT_MIN))
                        .clamp(0.0, 1.0);
                    let heatmod = 1.0 + t * (FLOWER_CAVE_SMOLDER_HEAT_MAX_MULT - 1.0);
                    fl.smolder_rem -= FLOWER_CAVE_SMOLDER_TICK_SECS * heatmod;
                    if fl.smolder_rem <= 0.0 {
                        fl.smolder_rem = 0.0;
                        fl.smolder_tick_rem = 0.0;
                        fl.burn_rem = FLOWER_CAVE_BURN_SECS;
                        if fl.prop_pulse_ticks == 0 {
                            fl.prop_pulse_ticks = roll_propagator_init_ticks(rng);
                        }
                    }
                }
            } else if !heat_sources.is_empty() {
                for &(src_id, sx, sz, range, output) in &heat_sources {
                    if src_id == Some(fl.id) {
                        continue;
                    }
                    let r_sq = range * range;
                    let dsq = dist_sq(fl.x, fl.z, sx, sz);
                    if dsq <= r_sq {
                        let pct = (1.0 - dsq / r_sq).max(0.1);
                        let amount = output * pct * PROPAGATOR_DT_SECS;
                        let cap_rem = (fl.max_heat_this_update - fl.heat_this_update).max(0.0);
                        let added = amount.min(cap_rem);
                        if added > 0.0 {
                            fl.heat_this_update += added;
                            fl.heat += added;
                            if fl.prop_pulse_ticks == 0 {
                                fl.prop_pulse_ticks = roll_propagator_init_ticks(rng);
                            }
                            if fl.heat > FLOWER_CAVE_FLASHPOINT {
                                // `Propagator:AddHeat` sets `pauseheating = true` immediately on crossing
                                // flashpoint, rejecting any remaining heat pulses on the same tick.
                                fl.smolder_rem = FLOWER_CAVE_SMOLDER_SECS;
                                fl.smolder_tick_rem = rng.range_f32(0.0, FLOWER_CAVE_SMOLDER_TICK_SECS);
                                break;
                            }
                        }
                    }
                }
            }

            match fl.state {
                FlowerLightState::On => {
                    if fl.tween_dur > 0.0 {
                        fl.tween_elapsed = (fl.tween_elapsed + dt).min(fl.tween_dur);
                        let k = (fl.tween_elapsed / fl.tween_dur).clamp(0.0, 1.0);
                        if k < FLOWER_CAVE_FLARE_PEAK_FRAC {
                            let p = k / FLOWER_CAVE_FLARE_PEAK_FRAC;
                            fl.radius = fl.base_radius * FLOWER_CAVE_FLARE_MULT * p;
                        } else {
                            let p = (k - FLOWER_CAVE_FLARE_PEAK_FRAC) / (1.0 - FLOWER_CAVE_FLARE_PEAK_FRAC);
                            fl.radius =
                                fl.base_radius * (p + FLOWER_CAVE_FLARE_MULT * (1.0 - p));
                        }
                        if fl.tween_elapsed >= fl.tween_dur {
                            fl.tween_dur = 0.0;
                            fl.tween_elapsed = 0.0;
                            fl.radius = fl.base_radius;
                        }
                    } else {
                        fl.radius = fl.base_radius;
                    }
                    fl.state_timer -= dt;
                    if fl.state_timer <= 0.0 {
                        fl.turn_off(rng);
                    }
                }
                FlowerLightState::Recharging => {
                    if fl.tween_dur > 0.0 {
                        fl.tween_elapsed = (fl.tween_elapsed + dt).min(fl.tween_dur);
                        let k = (fl.tween_elapsed / fl.tween_dur).clamp(0.0, 1.0);
                        fl.radius = fl.base_radius * (1.0 - k);
                        if fl.tween_elapsed >= fl.tween_dur {
                            fl.tween_dur = 0.0;
                            fl.tween_elapsed = 0.0;
                            fl.radius = 0.0;
                        }
                    } else {
                        fl.radius = 0.0;
                    }
                    fl.state_timer -= dt;
                    if fl.state_timer <= 0.0 {
                        fl.state = FlowerLightState::Charged;
                        fl.state_timer = 0.0;
                        fl.tween_dur = 0.0;
                        fl.tween_elapsed = 0.0;
                        fl.radius = 0.0;
                        if is_lit(fl.id, fl.x, fl.z) {
                            fl.turn_on(rng);
                        }
                    }
                }
                FlowerLightState::Charged => {
                    fl.radius = 0.0;
                    if is_lit(fl.id, fl.x, fl.z) {
                        fl.turn_on(rng);
                    }
                }
                FlowerLightState::Burnt => {
                    fl.radius = 0.0;
                }
            }
        }
        burning_flower_pulses
    }

    pub fn max_ambient_light_at(&self, x: f32, z: f32) -> f32 {
        let mut best = 0.0f32;
        for f in &self.flowers {
            if f.state == FlowerLightState::Burnt {
                continue;
            }
            let d = dist(x, z, f.x, f.z);
            if f.radius > 0.0 && d <= f.radius {
                // Remaining radius coverage margin (matches light falloff).
                let cov = (f.radius - d).max(0.0);
                if cov > best {
                    best = cov;
                }
            }
            // Separate `MakeMediumBurnable` flame FX light while burning.
            if f.is_burning() && d <= FLOWER_CAVE_FIRE_LIGHT_RADIUS {
                let cov = (FLOWER_CAVE_FIRE_LIGHT_RADIUS - d).max(0.0);
                if cov > best {
                    best = cov;
                }
            }
        }
        for gt in &self.ground_torches {
            if gt.fuel <= 0.0 {
                continue;
            }
            let d = dist(x, z, gt.x, gt.z);
            if d <= gt.radius {
                let cov = (gt.radius - d).max(0.0);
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
