//! Pure-Rust DST-calibrated `FastDstPhysics` backend (`Clone`-able `<1 us` resets).
//!
//! Calibrated against live macOS DST build `768999` (`LIVE_DST_MEASUREMENTS.md` §5):
//! - Fixed `2 × (1/60 s)` substeps per 30 Hz sim tick (`substeps_per_tick = 2`)
//! - Exact gravity `g = -40.0 u/s^2`, ground `Y = 0` (`restitution = 0.5`, `friction = 1.0`)
//! - Exact upstream Bullet linear damping: `v *= (1 - damping.clamp(0, 1))^(1/60)`
//! - Exact local-to-world motor transform + `SetMotorVelOverride` + additive `SetMotorVelExternal`
//! - Exact 3D vertical capsule-interval gap:
//!   `dy = max(0, max(y1_lo, y2_lo) - min(y1_hi, y2_hi))`, `d_horiz = sqrt((r1+r2)^2 - dy^2)`
//!   reproducing BOTH Wilson-vs-pillar (`~2.75u`) AND minotaur-vs-pillar (`4.10u`)!
//! - Persistent manifold `lifetime_in_frames` with `life == 1` pre-impact velocity capture.

use crate::{BodyHandle, CollisionShape, ContactEvent, PhysicsBackend, PhysicsCalibration};
use dst_core::{collision, Guid, TileWallSegment, Vec3};
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

const BROADPHASE_CELL: f32 = 8.0;
const INV_BROADPHASE_CELL: f32 = 1.0 / BROADPHASE_CELL;
const WALL_CELL: f32 = 8.0;
const INV_WALL_CELL: f32 = 1.0 / WALL_CELL;
/// Small positive contact distance tolerance matching Bullet's `pt.getDistance() <= 0.001f`.
const CONTACT_TOL: f32 = 0.001;
/// Small scenes skip broadphase hashing completely for sub-microsecond combat/AG rollouts.
const BROADPHASE_THRESHOLD: usize = 24;

#[derive(Clone, Debug)]
struct FastBody {
    guid: Guid,
    alive: bool,
    active: bool,
    collides: bool,
    dont_remove_on_sleep: bool,
    disable_sleep_deactivation: bool,
    has_callback: bool,

    shape: CollisionShape,
    radius: f32,
    height: f32,

    mass: f32,
    inv_mass: f32,
    temp_mass0: bool,
    friction: f32,
    damping: f32,
    restitution: f32,

    group: u32,
    mask: u32,
    local_mask: Option<u32>,

    pos: Vec3,
    /// Pre-integration Y base coordinate snapshotted at the start of each substep (`F-080`, `F-096`).
    prev_y: f32,
    yaw_rad: f32,
    vel: Vec3,
    pre_vel: Vec3,

    motor_active: bool,
    motor_local: Vec3,
    motor_override: Option<Vec3>,
    motor_external: Vec3,

    constrain_to: Option<BodyHandle>,
    p2p_target: Option<BodyHandle>,
    p2p_pivot_a: Vec3,
    p2p_pivot_b: Vec3,
}

impl FastBody {
    fn new(guid: Guid) -> Self {
        Self {
            guid,
            alive: true,
            active: true,
            collides: true,
            dont_remove_on_sleep: false,
            disable_sleep_deactivation: false,
            has_callback: false,
            shape: CollisionShape::None,
            radius: 0.0,
            height: 0.0,
            mass: 0.0,
            inv_mass: 0.0,
            temp_mass0: false,
            friction: 0.0,
            damping: 0.0,
            restitution: 0.0,
            group: 0,
            mask: 0,
            local_mask: None,
            pos: Vec3::ZERO,
            prev_y: 0.0,
            yaw_rad: 0.0,
            vel: Vec3::ZERO,
            pre_vel: Vec3::ZERO,
            motor_active: false,
            motor_local: Vec3::ZERO,
            motor_override: None,
            motor_external: Vec3::ZERO,
            constrain_to: None,
            p2p_target: None,
            p2p_pivot_a: Vec3::ZERO,
            p2p_pivot_b: Vec3::ZERO,
        }
    }

    #[inline]
    fn eff_mask(&self) -> u32 {
        self.local_mask.unwrap_or(self.mask)
    }

    #[inline]
    fn eff_inv_mass(&self) -> f32 {
        if self.temp_mass0 || self.mass <= 0.0 {
            0.0
        } else {
            self.inv_mass
        }
    }

    #[inline]
    fn has_shape(&self) -> bool {
        !matches!(self.shape, CollisionShape::None)
    }

    /// Ground-collision eligibility matching Bullet's `DstOverlapFilterCallback` against the
    /// `COLLISION_GROUND` static plane (`group = GROUND`, `mask = 0x7FFF_FFFF`).
    #[inline]
    fn collides_with_ground(&self) -> bool {
        self.collides
            && self.has_shape()
            && collision::should_collide(self.group, self.eff_mask(), collision::GROUND, 0x7FFF_FFFF)
    }

    /// Full world-space vertical extent `[y_min, y_max]` of the body's shape.
    #[inline]
    fn vertical_bounds(&self) -> (f32, f32) {
        match self.shape {
            CollisionShape::Capsule { radius, height } => {
                (self.pos.y, self.pos.y + 2.0 * radius + height)
            }
            CollisionShape::Sphere { radius } => (self.pos.y, self.pos.y + 2.0 * radius),
            CollisionShape::Cylinder { height, .. } => (self.pos.y, self.pos.y + height),
            CollisionShape::TriangleMesh { .. } => (self.pos.y, self.pos.y + self.height),
            CollisionShape::None => (self.pos.y, self.pos.y),
        }
    }

    /// Ground-aligned vertical core segment `[y_lo, y_hi]` at an arbitrary base Y coordinate.
    #[inline]
    fn vertical_core_interval_at(&self, base_y: f32) -> (f32, f32) {
        match self.shape {
            CollisionShape::Capsule { radius, height } => {
                (base_y + radius, base_y + radius + height)
            }
            CollisionShape::Sphere { radius } => (base_y + radius, base_y + radius),
            CollisionShape::Cylinder { height, .. } => (base_y, base_y + height),
            CollisionShape::TriangleMesh { .. } => (base_y, base_y + self.height),
            CollisionShape::None => (base_y, base_y),
        }
    }

    /// Ground-aligned vertical core segment `[y_lo, y_hi]` matching Bullet's upright primitives:
    /// - Capsule(r, h): hemisphere centers at `[y + r, y + r + h]`
    /// - Sphere(r): center at `[y + r, y + r]`
    /// - Cylinder(r, h): body height `[y, y + h]` (cylinder vs capsule uses flat top/bottom caps)
    #[inline]
    fn vertical_core_interval(&self) -> (f32, f32) {
        self.vertical_core_interval_at(self.pos.y)
    }
}

#[derive(Clone, Copy)]
struct PrimitiveContact {
    /// Separation/impulse direction pointing from body B toward body A.
    sep_normal: Vec3,
    /// True 3D geometric surface normal pointing from body B toward body A (for callbacks).
    contact_normal: Vec3,
    /// Effective separation/impulse weight for body A (`wa`, adjusted for floor-blocked stacks).
    weight_a: f32,
    /// Effective separation/impulse weight for body B (`wb`, adjusted for floor-blocked stacks).
    weight_b: f32,
    /// Horizontal separation radius (`> 0` for side/slanted contacts; `0` for vertical-cap contacts).
    min_d_xz: f32,
    /// Non-negative vertical penetration depth along `sep_normal.y` for penetrating cap contacts.
    pen_y: f32,
    /// Exact 3D surface contact point on body A.
    pos_a: Vec3,
    /// Exact 3D surface contact point on body B.
    pos_b: Vec3,
    /// True when this contact resolved a vertical cap/polar support stack (`F-080`).
    is_vertical_stack: bool,
}

#[derive(Clone, Copy)]
struct RawContact {
    guid_a: Guid,
    guid_b: Guid,
    pos_a: Vec3,
    pos_b: Vec3,
    normal_b: Vec3,
    pre_a: Vec3,
    pre_b: Vec3,
    post_a: Vec3,
    post_b: Vec3,
}

#[derive(Clone, Copy, Debug)]
struct TriMeshSegment {
    ax: f32,
    az: f32,
    bx: f32,
    bz: f32,
    /// Mesh-local vertical span `[min_y, max_y]` of this wall segment.
    min_y: f32,
    max_y: f32,
}

#[derive(Clone, Debug)]
struct TriMeshCollider {
    /// Deduplicated 2D wall segments with mesh-local vertical bounds `[min_y, max_y]`.
    segments: Vec<TriMeshSegment>,
    max_radius: f32,
    min_y: f32,
    max_y: f32,
}

#[derive(Clone, Debug)]
struct TileWallLayer {
    world_guid: Guid,
    segments: Vec<TileWallSegment>,
    grid: FxHashMap<(i32, i32), SmallVec<[u32; 4]>>,
}

impl TileWallLayer {
    fn new(world_guid: Guid, segments: Vec<TileWallSegment>) -> Self {
        let mut grid: FxHashMap<(i32, i32), SmallVec<[u32; 4]>> =
            FxHashMap::with_capacity_and_hasher(segments.len(), Default::default());
        for (idx, s) in segments.iter().enumerate() {
            let min_cx = (s.ax.min(s.bx) * INV_WALL_CELL).floor() as i32;
            let max_cx = (s.ax.max(s.bx) * INV_WALL_CELL).floor() as i32;
            let min_cz = (s.az.min(s.bz) * INV_WALL_CELL).floor() as i32;
            let max_cz = (s.az.max(s.bz) * INV_WALL_CELL).floor() as i32;
            for cz in min_cz..=max_cz {
                for cx in min_cx..=max_cx {
                    grid.entry((cx, cz)).or_default().push(idx as u32);
                }
            }
        }
        Self {
            world_guid,
            segments,
            grid,
        }
    }
}

/// Fast, bit-deterministic, `Clone`-able pure-Rust physics backend calibrated to live DST build `768999`.
#[derive(Clone, Debug)]
pub struct FastDstPhysics {
    cal: PhysicsCalibration,
    bodies: Vec<FastBody>, // index 0 reserved so BodyHandle(1..) is always non-zero
    free_handles: Vec<u32>,
    meshes: Vec<Option<TriMeshCollider>>,
    free_mesh_ids: Vec<u32>,
    tile_walls: FxHashMap<u32, TileWallLayer>,
    contacts_prev: FxHashMap<u64, i32>,
    contacts_curr: FxHashMap<u64, i32>,
    /// Active vertical cap/polar stack orientations (`+1.0` if smaller handle index is on top,
    /// `-1.0` if larger handle index is on top) persisted across substeps for multi-body tiny stacks.
    vertical_stacks_prev: FxHashMap<u64, f32>,
    vertical_stacks_curr: FxHashMap<u64, f32>,
    // Reusable scratch buffers to keep step() allocation-free on steady state
    active_list: Vec<usize>,
    broad_grid: FxHashMap<(i32, i32), SmallVec<[usize; 8]>>,
    body_cells: Vec<(i32, i32, i32, i32)>,
    candidate_pairs: Vec<(usize, usize)>,
    pair_heap: BinaryHeap<Reverse<(usize, usize)>>,
    pass_seen_pairs: FxHashSet<(usize, usize)>,
}

impl Default for FastDstPhysics {
    fn default() -> Self {
        Self::new(PhysicsCalibration::default())
    }
}

impl FastDstPhysics {
    pub fn new(cal: PhysicsCalibration) -> Self {
        Self {
            cal,
            bodies: vec![FastBody {
                alive: false,
                ..FastBody::new(Guid::INVALID)
            }],
            free_handles: Vec::new(),
            meshes: Vec::new(),
            free_mesh_ids: Vec::new(),
            tile_walls: FxHashMap::default(),
            contacts_prev: FxHashMap::default(),
            contacts_curr: FxHashMap::default(),
            vertical_stacks_prev: FxHashMap::default(),
            vertical_stacks_curr: FxHashMap::default(),
            active_list: Vec::with_capacity(128),
            broad_grid: FxHashMap::default(),
            body_cells: Vec::with_capacity(128),
            candidate_pairs: Vec::with_capacity(256),
            pair_heap: BinaryHeap::with_capacity(256),
            pass_seen_pairs: FxHashSet::default(),
        }
    }

    pub fn calibration(&self) -> PhysicsCalibration {
        self.cal
    }

    /// Number of currently allocated live triangle-mesh colliders (bounded via slot reclamation).
    pub fn live_mesh_count(&self) -> usize {
        self.meshes.iter().filter(|m| m.is_some()).count()
    }

    /// Total triangle-mesh arena slot capacity (including reusable freed slots).
    pub fn mesh_slot_capacity(&self) -> usize {
        self.meshes.len()
    }

    fn release_mesh_if_any(&mut self, h: BodyHandle) {
        let old_mesh_id = self.body(h).and_then(|b| match b.shape {
            CollisionShape::TriangleMesh { mesh_id } => Some(mesh_id),
            _ => None,
        });
        if let Some(id) = old_mesh_id {
            if let Some(slot) = self.meshes.get_mut(id as usize) {
                if slot.take().is_some() {
                    self.free_mesh_ids.push(id);
                }
            }
        }
    }

    #[inline]
    fn body(&self, h: BodyHandle) -> Option<&FastBody> {
        self.bodies.get(h.0 as usize).filter(|b| b.alive)
    }

    #[inline]
    fn body_mut(&mut self, h: BodyHandle) -> Option<&mut FastBody> {
        self.bodies.get_mut(h.0 as usize).filter(|b| b.alive)
    }

    #[inline]
    fn pair_key(ga: Guid, gb: Guid) -> u64 {
        let a = ga.raw() as u64;
        let b = gb.raw() as u64;
        if a <= b {
            (a << 32) | b
        } else {
            (b << 32) | a
        }
    }

    #[inline]
    fn handle_pair_key(i: usize, j: usize) -> u64 {
        let (lo, hi) = if i <= j { (i as u64, j as u64) } else { (j as u64, i as u64) };
        (lo << 32) | hi
    }

    #[inline]
    fn clear_vertical_stack_history(&mut self, h: BodyHandle) {
        if !self.vertical_stacks_prev.is_empty() {
            let id = h.0 as u64;
            self.vertical_stacks_prev
                .retain(|&k, _| (k >> 32) != id && (k & 0xFFFF_FFFF) != id);
        }
    }

    fn record_contact(&mut self, c: RawContact, out_sub: &mut Vec<ContactEvent>) {
        let key = Self::pair_key(c.guid_a, c.guid_b);
        if self.contacts_curr.contains_key(&key) {
            return;
        }
        let life = self.contacts_prev.get(&key).copied().unwrap_or(0) + 1;
        self.contacts_curr.insert(key, life);
        let (va, vb) = if life == 1 {
            (c.pre_a, c.pre_b)
        } else {
            (c.post_a, c.post_b)
        };
        if c.guid_a <= c.guid_b {
            out_sub.push(ContactEvent {
                guid_a: c.guid_a,
                guid_b: c.guid_b,
                world_pos_on_a: c.pos_a,
                world_pos_on_b: c.pos_b,
                world_normal_on_b: c.normal_b,
                lifetime_in_frames: life,
                pre_vel_a: va,
                pre_vel_b: vb,
            });
        } else {
            out_sub.push(ContactEvent {
                guid_a: c.guid_b,
                guid_b: c.guid_a,
                world_pos_on_a: c.pos_b,
                world_pos_on_b: c.pos_a,
                world_normal_on_b: -c.normal_b,
                lifetime_in_frames: life,
                pre_vel_a: vb,
                pre_vel_b: va,
            });
        }
    }

    /// Resolves effective vertical weights `(eff_wa, eff_wb)` for a vertical separation along `ny`
    /// (`ny > 0` pushes A up / B down; `ny < 0` pushes A down / B up).
    ///
    /// When the downward-pushed body is floor-constrained (`collides_with_ground()`):
    /// - If the upper body is movable (`w_upper > 0`), transfers `100%` of the vertical positional
    ///   correction onto the upper body so grounded dynamic supports hold stacked bodies (`F-080`),
    ///   while velocity impulse resolution stays decoupled in `resolve_pair` (`F-086`).
    /// - If the upper body is static (`w_upper == 0`) and penetration would push the lower body
    ///   below `Y = 0`, returns `None` so the caller falls back cleanly to horizontal separation.
    #[inline]
    fn resolve_vertical_floor_weights(
        a: &FastBody,
        b: &FastBody,
        wa: f32,
        wb: f32,
        ny: f32,
        pen_y: f32,
    ) -> Option<(f32, f32)> {
        if ny > 0.0 {
            let b_at_floor = wb > 0.0
                && b.collides_with_ground()
                && (b.pos.y <= CONTACT_TOL || b.pos.y - pen_y * wb < -CONTACT_TOL);
            if b_at_floor {
                if wa > 0.0 {
                    return Some((1.0, 0.0));
                }
                if pen_y > 0.0 && b.pos.y - pen_y * wb < -CONTACT_TOL {
                    return None;
                }
            }
            Some((wa, wb))
        } else {
            let a_at_floor = wa > 0.0
                && a.collides_with_ground()
                && (a.pos.y <= CONTACT_TOL || a.pos.y - pen_y * wa < -CONTACT_TOL);
            if a_at_floor {
                if wb > 0.0 {
                    return Some((0.0, 1.0));
                }
                if pen_y > 0.0 && a.pos.y - pen_y * wa < -CONTACT_TOL {
                    return None;
                }
            }
            Some((wa, wb))
        }
    }

    /// Helper for Cylinder `cyl` (body B) vs Capsule/Sphere `cap` (body A).
    /// Returns separation normal, 3D surface normal, floor-adjusted weights, vertical/horizontal
    /// penetration, and exact 3D surface contact points (`pos_a` on `cap`, `pos_b` on `cyl`).
    #[inline]
    fn detect_cap_vs_cyl(
        cap: &FastBody,
        cyl: &FastBody,
        w_cap: f32,
        w_cyl: f32,
        prev_stack_ny: Option<f32>,
    ) -> Option<PrimitiveContact> {
        let (c_lo, c_hi) = cyl.vertical_core_interval();
        let (s_lo, s_hi) = cap.vertical_core_interval();
        let dx = cap.pos.x - cyl.pos.x;
        let dz = cap.pos.z - cyl.pos.z;
        let d_xz = dx.hypot(dz);

        let (y_c, y_s) = if s_lo > c_hi {
            (c_hi, s_lo)
        } else if s_hi < c_lo {
            (c_lo, s_hi)
        } else {
            let ym = 0.5 * (s_lo.max(c_lo) + s_hi.min(c_hi));
            (ym, ym)
        };
        let dy = y_s - y_c;
        let abs_dy = dy.abs();

        if d_xz <= cyl.radius {
            if s_lo > c_hi + cap.radius + CONTACT_TOL || s_hi < c_lo - cap.radius - CONTACT_TOL {
                return None;
            }
            // Directly above top cap or below bottom cap of cylinder, or continuing/recovering
            // a vertical cap support contact (`F-073`, `F-080`).
            let (pc_lo, pc_hi) = cyl.vertical_core_interval_at(cyl.prev_y);
            let (ps_lo, ps_hi) = cap.vertical_core_interval_at(cap.prev_y);
            let cap_tol = CONTACT_TOL.min(0.5 * cap.radius);
            let stack_ny = if ps_lo >= pc_hi + cap.radius - cap_tol {
                Some(1.0)
            } else if ps_hi <= pc_lo - cap.radius + cap_tol {
                Some(-1.0)
            } else if prev_stack_ny.is_some() {
                prev_stack_ny
            } else if abs_dy > 0.0 {
                Some(if dy > 0.0 { 1.0 } else { -1.0 })
            } else {
                None
            };
            if let Some(ny) = stack_ny {
                let pen_y = if ny > 0.0 {
                    (c_hi + cap.radius - s_lo).max(0.0)
                } else {
                    (s_hi + cap.radius - c_lo).max(0.0)
                };
                if let Some((eff_w_cap, eff_w_cyl)) =
                    Self::resolve_vertical_floor_weights(cap, cyl, w_cap, w_cyl, ny, pen_y)
                {
                    let (cap_y, cyl_y) = if ny > 0.0 {
                        (s_lo - cap.radius, c_hi)
                    } else {
                        (s_hi + cap.radius, c_lo)
                    };
                    let n = Vec3::new(0.0, ny, 0.0);
                    return Some(PrimitiveContact {
                        sep_normal: n,
                        contact_normal: n,
                        weight_a: eff_w_cap,
                        weight_b: eff_w_cyl,
                        min_d_xz: 0.0,
                        pen_y,
                        pos_a: Vec3::new(cap.pos.x, cap_y, cap.pos.z),
                        pos_b: Vec3::new(cap.pos.x, cyl_y, cap.pos.z),
                        is_vertical_stack: true,
                    });
                }
            }
            // Core segment sits vertically inside cylinder barrel OR vertical push was blocked by
            // the floor against a static ceiling: use exact rim-tangency distance (`F-081`), which
            // reduces to `cyl.radius + cap.radius` when `dy == 0` and lands cleanly on the touching
            // rim when `abs_dy > 0`!
            let (nx, nz) = if d_xz > 1e-6 {
                (dx / d_xz, dz / d_xz)
            } else {
                (1.0, 0.0)
            };
            let min_d_xz = cyl.radius + (cap.radius * cap.radius - dy * dy).max(0.0).sqrt();
            let pos_cyl = Vec3::new(cyl.pos.x + nx * cyl.radius, y_c, cyl.pos.z + nz * cyl.radius);
            let pos_cap = Vec3::new(cap.pos.x - nx * cap.radius, y_s, cap.pos.z - nz * cap.radius);
            let n = Vec3::new(nx, 0.0, nz);
            return Some(PrimitiveContact {
                sep_normal: n,
                contact_normal: n,
                weight_a: w_cap,
                weight_b: w_cyl,
                min_d_xz,
                pen_y: 0.0,
                pos_a: pos_cap,
                pos_b: pos_cyl,
                is_vertical_stack: false,
            });
        }

        // Radially outside cylinder disk: exact closest point on cylinder rim
        let ux = dx / d_xz;
        let uz = dz / d_xz;
        let rad_gap = d_xz - cyl.radius;
        let d_rim = rad_gap.hypot(dy);
        if d_rim > cap.radius + CONTACT_TOL {
            return None;
        }
        let p_cx = cyl.pos.x + ux * cyl.radius;
        let p_cz = cyl.pos.z + uz * cyl.radius;
        let pos_cyl = Vec3::new(p_cx, y_c, p_cz);

        if abs_dy >= cap.radius - CONTACT_TOL && rad_gap <= CONTACT_TOL {
            // Sphere/capsule sitting right on top/bottom cylinder rim within tolerance
            let ny = if dy >= 0.0 { 1.0 } else { -1.0 };
            let pen_y = (cap.radius - abs_dy).max(0.0);
            if let Some((eff_w_cap, eff_w_cyl)) =
                Self::resolve_vertical_floor_weights(cap, cyl, w_cap, w_cyl, ny, pen_y)
            {
                let pos_cap = Vec3::new(cap.pos.x, y_s - ny * cap.radius, cap.pos.z);
                let n = Vec3::new(0.0, ny, 0.0);
                return Some(PrimitiveContact {
                    sep_normal: n,
                    contact_normal: n,
                    weight_a: eff_w_cap,
                    weight_b: eff_w_cyl,
                    min_d_xz: 0.0,
                    pen_y,
                    pos_a: pos_cap,
                    pos_b: pos_cyl,
                    is_vertical_stack: true,
                });
            }
        }

        let n3 = if d_rim > 1e-6 {
            Vec3::new(ux * rad_gap / d_rim, dy / d_rim, uz * rad_gap / d_rim)
        } else {
            Vec3::new(ux, 0.0, uz)
        };
        let pos_cap = Vec3::new(cap.pos.x, y_s, cap.pos.z) - n3 * cap.radius;
        let min_d_xz = cyl.radius + (cap.radius * cap.radius - dy * dy).max(0.0).sqrt();
        Some(PrimitiveContact {
            sep_normal: Vec3::new(ux, 0.0, uz),
            contact_normal: n3,
            weight_a: w_cap,
            weight_b: w_cyl,
            min_d_xz,
            pen_y: 0.0,
            pos_a: pos_cap,
            pos_b: pos_cyl,
            is_vertical_stack: false,
        })
    }

    /// Exact 3D primitive contact detection accounting for vertical hemisphere tucking
    /// (`LIVE_DST_MEASUREMENTS.md` §5.4), signed vertical cap depenetration (`F-073`),
    /// ground-constraint-safe cylinder separation & floor-weight transfer (`F-078`, `F-080`, `F-081`),
    /// pre-integration & persistent vertical-stack classification (`F-080`, `F-096`, `F-097`),
    /// tolerance-aware vertical tangency (`F-027`), and true 3D surface contact points (`F-064`).
    #[inline]
    fn detect_primitive_contact(
        a: &FastBody,
        b: &FastBody,
        wa: f32,
        wb: f32,
        prev_stack_ny: Option<f32>,
    ) -> Option<PrimitiveContact> {
        let r_sum = a.radius + b.radius;
        if r_sum <= 0.0 {
            return None;
        }
        let is_cyl_a = matches!(a.shape, CollisionShape::Cylinder { .. });
        let is_cyl_b = matches!(b.shape, CollisionShape::Cylinder { .. });

        if is_cyl_a && is_cyl_b {
            let (a_lo, a_hi) = a.vertical_core_interval();
            let (b_lo, b_hi) = b.vertical_core_interval();
            let dx = a.pos.x - b.pos.x;
            let dz = a.pos.z - b.pos.z;
            let d_xz = dx.hypot(dz);
            if d_xz > r_sum + CONTACT_TOL {
                return None;
            }
            let gap_ab = a_lo - b_hi; // >= 0 when A sits above B
            let gap_ba = b_lo - a_hi; // >= 0 when B sits above A
            let v_gap = gap_ab.max(gap_ba);
            if v_gap > CONTACT_TOL {
                return None;
            }
            let pen_v = (-v_gap).max(0.0);
            let pen_h = (r_sum - d_xz).max(0.0);
            let (pa_lo, pa_hi) = a.vertical_core_interval_at(a.prev_y);
            let (pb_lo, pb_hi) = b.vertical_core_interval_at(b.prev_y);
            let cyl_tol = CONTACT_TOL.min(0.25 * (a_hi - a_lo).min(b_hi - b_lo));
            let prev_cyl_ny = if d_xz < r_sum {
                if pa_lo >= pb_hi - cyl_tol {
                    Some(1.0)
                } else if pb_lo >= pa_hi - cyl_tol {
                    Some(-1.0)
                } else {
                    prev_stack_ny
                }
            } else {
                None
            };
            // Vertical cap separation applies on exact cap tangency, persistent/pre-integration
            // stacked cylinders, or genuinely stacked cylinders (upper base above lower base;
            // `F-078`, `F-080`).
            let stacked_above = if gap_ab > gap_ba {
                a_lo > b_lo + CONTACT_TOL
            } else if gap_ba > gap_ab {
                b_lo > a_lo + CONTACT_TOL
            } else {
                false
            };
            let cyl_vertical_ny = if let Some(ny) = prev_cyl_ny {
                Some(ny)
            } else if v_gap >= -CONTACT_TOL || (stacked_above && d_xz < r_sum && pen_v <= pen_h) {
                Some(if gap_ab >= gap_ba { 1.0 } else { -1.0 })
            } else {
                None
            };
            if let Some(ny) = cyl_vertical_ny {
                let a_above = ny > 0.0;
                let signed_pen_v = if a_above {
                    (b_hi - a_lo).max(0.0)
                } else {
                    (a_hi - b_lo).max(0.0)
                };
                if let Some((eff_wa, eff_wb)) =
                    Self::resolve_vertical_floor_weights(a, b, wa, wb, ny, signed_pen_v)
                {
                    let (sx, sz) = if d_xz <= 1e-6 {
                        (a.pos.x, a.pos.z)
                    } else {
                        let ux = dx / d_xz;
                        let uz = dz / d_xz;
                        let lo = (-b.radius).max(d_xz - a.radius);
                        let hi = b.radius.min(d_xz + a.radius);
                        let t = 0.5 * (lo + hi);
                        (b.pos.x + ux * t, b.pos.z + uz * t)
                    };
                    let (ya, yb) = if a_above { (a_lo, b_hi) } else { (a_hi, b_lo) };
                    let n = Vec3::new(0.0, ny, 0.0);
                    return Some(PrimitiveContact {
                        sep_normal: n,
                        contact_normal: n,
                        weight_a: eff_wa,
                        weight_b: eff_wb,
                        min_d_xz: 0.0,
                        pen_y: signed_pen_v,
                        pos_a: Vec3::new(sx, ya, sz),
                        pos_b: Vec3::new(sx, yb, sz),
                        is_vertical_stack: true,
                    });
                }
            }
            let (nx, nz) = if d_xz > 1e-6 {
                (dx / d_xz, dz / d_xz)
            } else {
                (1.0, 0.0)
            };
            let cy = 0.5 * (a_lo.max(b_lo) + a_hi.min(b_hi));
            let n = Vec3::new(nx, 0.0, nz);
            return Some(PrimitiveContact {
                sep_normal: n,
                contact_normal: n,
                weight_a: wa,
                weight_b: wb,
                min_d_xz: r_sum,
                pen_y: 0.0,
                pos_a: Vec3::new(a.pos.x - nx * a.radius, cy, a.pos.z - nz * a.radius),
                pos_b: Vec3::new(b.pos.x + nx * b.radius, cy, b.pos.z + nz * b.radius),
                is_vertical_stack: false,
            });
        }

        if is_cyl_b {
            return Self::detect_cap_vs_cyl(a, b, wa, wb, prev_stack_ny);
        }
        if is_cyl_a {
            return Self::detect_cap_vs_cyl(b, a, wb, wa, prev_stack_ny.map(|ny| -ny)).map(|c| {
                PrimitiveContact {
                    sep_normal: -c.sep_normal,
                    contact_normal: -c.contact_normal,
                    weight_a: c.weight_b,
                    weight_b: c.weight_a,
                    min_d_xz: c.min_d_xz,
                    pen_y: c.pen_y,
                    pos_a: c.pos_b,
                    pos_b: c.pos_a,
                    is_vertical_stack: c.is_vertical_stack,
                }
            });
        }

        // Capsule/Sphere vs Capsule/Sphere: exact 3D closest points between vertical core segments
        let (a_lo, a_hi) = a.vertical_core_interval();
        let (b_lo, b_hi) = b.vertical_core_interval();
        let (ya, yb) = if a_lo > b_hi {
            (a_lo, b_hi)
        } else if b_lo > a_hi {
            (a_hi, b_lo)
        } else {
            let ym = 0.5 * (a_lo.max(b_lo) + a_hi.min(b_hi));
            (ym, ym)
        };
        let dx = a.pos.x - b.pos.x;
        let dz = a.pos.z - b.pos.z;
        let dy = ya - yb;
        let d_xz = dx.hypot(dz);
        let d_3d = (dx * dx + dy * dy + dz * dz).sqrt();
        if d_3d > r_sum + CONTACT_TOL {
            return None;
        }
        let n3 = if d_3d > 1e-6 {
            Vec3::new(dx / d_3d, dy / d_3d, dz / d_3d)
        } else {
            Vec3::new(1.0, 0.0, 0.0)
        };
        let pos_a = Vec3::new(a.pos.x, ya, a.pos.z) - n3 * a.radius;
        let pos_b = Vec3::new(b.pos.x, yb, b.pos.z) + n3 * b.radius;

        // Pre-integration & persistent polar-stack classification (`F-080`, `F-096`, `F-097`):
        // Classify a vertically aligned (`d_xz <= polar_tol`) rounded pair as a vertical stack iff:
        // 1. Vertically separated/tangent BEFORE this substep's motion (`|prev_dy| >= r_sum - polar_tol`), OR
        // 2. Continuing an active vertical stack from the prior substep (`prev_stack_ny`), OR
        // 3. Currently vertically tangent (`|dy| >= r_sum - polar_tol`), OR
        // 4. Shallow initial/teleported vertical compression (`F-097`): distinct base ordering
        //    agreeing with `prev_dy` (`prev_dy * (a.prev_y - b.prev_y) > 0`, `|base_diff| > polar_tol`)
        //    and shallow penetration (`<= 0.2 * r_sum` and `<= 0.5 * min(r_a, r_b)`), which cleanly
        //    excludes coincident/near-grounded unequal overlaps (`F-096`) and deep `0.5*r_sum` overlaps (`F-064`).
        let polar_tol = CONTACT_TOL.min(0.5 * a.radius.min(b.radius));
        let polar_ny: Option<f32> = if d_xz <= polar_tol {
            let (pa_lo, pa_hi) = a.vertical_core_interval_at(a.prev_y);
            let (pb_lo, pb_hi) = b.vertical_core_interval_at(b.prev_y);
            let prev_dy = if pa_lo > pb_hi {
                pa_lo - pb_hi
            } else if pb_lo > pa_hi {
                pa_hi - pb_lo
            } else {
                0.0
            };
            let base_diff = a.prev_y - b.prev_y;
            let prev_pen = r_sum - prev_dy.abs();
            let shallow_initial_stack = prev_dy != 0.0
                && prev_dy * base_diff > 0.0
                && base_diff.abs() > polar_tol
                && prev_pen <= 0.2 * r_sum
                && prev_pen <= 0.5 * a.radius.min(b.radius);
            if prev_dy.abs() >= r_sum - polar_tol {
                Some(if prev_dy >= 0.0 { 1.0 } else { -1.0 })
            } else if prev_stack_ny.is_some() {
                prev_stack_ny
            } else if dy.abs() >= r_sum - polar_tol {
                Some(if dy >= 0.0 { 1.0 } else { -1.0 })
            } else if shallow_initial_stack {
                Some(if prev_dy >= 0.0 { 1.0 } else { -1.0 })
            } else {
                None
            }
        } else {
            None
        };

        if let Some(ny) = polar_ny {
            let pen_y = if ny > 0.0 {
                (b_hi + r_sum - a_lo).max(0.0)
            } else {
                (a_hi + r_sum - b_lo).max(0.0)
            };
            if let Some((eff_wa, eff_wb)) =
                Self::resolve_vertical_floor_weights(a, b, wa, wb, ny, pen_y)
            {
                let n = Vec3::new(0.0, ny, 0.0);
                let (pole_a, pole_b) = if ny > 0.0 {
                    (
                        Vec3::new(a.pos.x, a_lo - a.radius, a.pos.z),
                        Vec3::new(b.pos.x, b_hi + b.radius, b.pos.z),
                    )
                } else {
                    (
                        Vec3::new(a.pos.x, a_hi + a.radius, a.pos.z),
                        Vec3::new(b.pos.x, b_lo - b.radius, b.pos.z),
                    )
                };
                return Some(PrimitiveContact {
                    sep_normal: n,
                    contact_normal: n,
                    weight_a: eff_wa,
                    weight_b: eff_wb,
                    min_d_xz: 0.0,
                    pen_y,
                    pos_a: pole_a,
                    pos_b: pole_b,
                    is_vertical_stack: true,
                });
            }
        }
        let min_d_xz = (r_sum * r_sum - dy * dy).max(0.0).sqrt();
        let (nx, nz) = if d_xz > 1e-6 {
            (dx / d_xz, dz / d_xz)
        } else {
            (1.0, 0.0)
        };
        Some(PrimitiveContact {
            sep_normal: Vec3::new(nx, 0.0, nz),
            contact_normal: n3,
            weight_a: wa,
            weight_b: wb,
            min_d_xz,
            pen_y: 0.0,
            pos_a,
            pos_b,
            is_vertical_stack: false,
        })
    }

    #[inline]
    fn cell_rect(b: &FastBody) -> (i32, i32, i32, i32) {
        let r = b.radius + 0.1;
        (
            ((b.pos.x - r) * INV_BROADPHASE_CELL).floor() as i32,
            ((b.pos.x + r) * INV_BROADPHASE_CELL).floor() as i32,
            ((b.pos.z - r) * INV_BROADPHASE_CELL).floor() as i32,
            ((b.pos.z + r) * INV_BROADPHASE_CELL).floor() as i32,
        )
    }

    fn build_exhaustive_pairs(&mut self) {
        self.candidate_pairs.clear();
        let n = self.active_list.len();
        for ai in 0..n {
            let i = self.active_list[ai];
            for bi in (ai + 1)..n {
                let j = self.active_list[bi];
                self.candidate_pairs.push((i, j));
            }
        }
    }

    fn build_broadphase_heap(&mut self) {
        self.broad_grid.clear();
        self.pair_heap.clear();
        self.pass_seen_pairs.clear();
        self.body_cells.resize(self.bodies.len(), (0, -1, 0, -1));
        for &idx in &self.active_list {
            let rect = Self::cell_rect(&self.bodies[idx]);
            self.body_cells[idx] = rect;
            let (min_cx, max_cx, min_cz, max_cz) = rect;
            for cz in min_cz..=max_cz {
                for cx in min_cx..=max_cx {
                    self.broad_grid.entry((cx, cz)).or_default().push(idx);
                }
            }
        }
        for bucket in self.broad_grid.values() {
            let m = bucket.len();
            for ai in 0..m {
                let i = bucket[ai];
                for bi in (ai + 1)..m {
                    let j = bucket[bi];
                    let pair = if i < j { (i, j) } else { (j, i) };
                    if self.pass_seen_pairs.insert(pair) {
                        self.pair_heap.push(Reverse(pair));
                    }
                }
            }
        }
    }

    /// Updates `broad_grid` when a solver positional correction moves `idx` into new grid cells.
    /// Any newly co-celled pair strictly AFTER `current_pair` in lexicographic order is inserted
    /// into `pair_heap`, guaranteeing 100% identical pair-visit order to the exhaustive solver.
    fn refresh_broadphase_body(&mut self, idx: usize, current_pair: (usize, usize)) {
        let new_rect = Self::cell_rect(&self.bodies[idx]);
        if new_rect == self.body_cells[idx] {
            return;
        }
        self.body_cells[idx] = new_rect;
        let (nmin_x, nmax_x, nmin_z, nmax_z) = new_rect;
        for cz in nmin_z..=nmax_z {
            for cx in nmin_x..=nmax_x {
                let bucket = self.broad_grid.entry((cx, cz)).or_default();
                if bucket.contains(&idx) {
                    continue;
                }
                for &other in bucket.iter() {
                    let pair = if idx < other { (idx, other) } else { (other, idx) };
                    if pair > current_pair && self.pass_seen_pairs.insert(pair) {
                        self.pair_heap.push(Reverse(pair));
                    }
                }
                bucket.push(idx);
            }
        }
    }

    fn resolve_pair(
        &mut self,
        i: usize,
        j: usize,
        use_broadphase: bool,
        sub_events: &mut Vec<ContactEvent>,
    ) {
        let (ga, ma, ima, sh_a) = {
            let a = &self.bodies[i];
            (a.group, a.eff_mask(), a.eff_inv_mass(), a.shape)
        };
        let (gb, mb, imb, sh_b) = {
            let b = &self.bodies[j];
            (b.group, b.eff_mask(), b.eff_inv_mass(), b.shape)
        };
        if ima == 0.0 && imb == 0.0 {
            return;
        }
        if !collision::should_collide(ga, ma, gb, mb) {
            return;
        }

        // Handle TriangleMesh vs primitive body
        match (sh_a, sh_b) {
            (CollisionShape::TriangleMesh { mesh_id }, _) => {
                let prev = self.bodies[j].pos;
                self.resolve_body_vs_trimesh(j, i, mesh_id as usize, sub_events);
                if use_broadphase && self.bodies[j].pos != prev {
                    self.refresh_broadphase_body(j, (i, j));
                }
                return;
            }
            (_, CollisionShape::TriangleMesh { mesh_id }) => {
                let prev = self.bodies[i].pos;
                self.resolve_body_vs_trimesh(i, j, mesh_id as usize, sub_events);
                if use_broadphase && self.bodies[i].pos != prev {
                    self.refresh_broadphase_body(i, (i, j));
                }
                return;
            }
            _ => {}
        }

        let sum_im = ima + imb;
        let wa = ima / sum_im;
        let wb = imb / sum_im;

        let pair_k = Self::handle_pair_key(i, j);
        let prev_stack_ny = self
            .vertical_stacks_curr
            .get(&pair_k)
            .or_else(|| self.vertical_stacks_prev.get(&pair_k))
            .copied()
            .map(|ny| if i <= j { ny } else { -ny });

        let Some(c) =
            Self::detect_primitive_contact(&self.bodies[i], &self.bodies[j], wa, wb, prev_stack_ny)
        else {
            return;
        };
        if c.is_vertical_stack {
            let canon_ny = if i <= j { c.sep_normal.y } else { -c.sep_normal.y };
            self.vertical_stacks_curr.insert(pair_k, canon_ny);
        }

        let eff_wa = c.weight_a;
        let eff_wb = c.weight_b;
        let mut moved_i = false;
        let mut moved_j = false;

        if c.min_d_xz > 0.0 {
            let dx = self.bodies[i].pos.x - self.bodies[j].pos.x;
            let dz = self.bodies[i].pos.z - self.bodies[j].pos.z;
            let d = dx.hypot(dz);
            if d < c.min_d_xz {
                let pen = c.min_d_xz - d;
                if eff_wa > 0.0 {
                    self.bodies[i].pos.x += c.sep_normal.x * pen * eff_wa;
                    self.bodies[i].pos.z += c.sep_normal.z * pen * eff_wa;
                    moved_i = true;
                }
                if eff_wb > 0.0 {
                    self.bodies[j].pos.x -= c.sep_normal.x * pen * eff_wb;
                    self.bodies[j].pos.z -= c.sep_normal.z * pen * eff_wb;
                    moved_j = true;
                }
            }
        } else if c.pen_y > 0.0 {
            // Vertical cap/pole depenetration along `sep_normal.y` (`F-073`, `F-080`), never below ground
            if eff_wa > 0.0 {
                let next_y = self.bodies[i].pos.y + c.sep_normal.y * c.pen_y * eff_wa;
                self.bodies[i].pos.y = if self.bodies[i].collides_with_ground() {
                    next_y.max(0.0)
                } else {
                    next_y
                };
                moved_i = true;
            }
            if eff_wb > 0.0 {
                let next_y = self.bodies[j].pos.y - c.sep_normal.y * c.pen_y * eff_wb;
                self.bodies[j].pos.y = if self.bodies[j].collides_with_ground() {
                    next_y.max(0.0)
                } else {
                    next_y
                };
                moved_j = true;
            }
        }

        // Normal velocity impulse (smooth sliding for e=0, elastic bounce for e>0).
        // Separate positional floor constraints (`eff_wa/eff_wb`) from velocity impulse constraints
        // (`F-086`): for vertical contacts, use ordinary inverse-mass weights `(wa, wb)` whenever
        // the lower body's post-impulse velocity stays `>= 0` (e.g. rebounding upward), and only
        // engage the rigid floor reaction on the portion of impulse that would drive a grounded
        // lower body below `vy = 0`.
        let rv = self.bodies[i].vel - self.bodies[j].vel;
        let vn = rv.x * c.sep_normal.x + rv.y * c.sep_normal.y + rv.z * c.sep_normal.z;
        if vn < 0.0 {
            let mut e = (self.bodies[i].restitution * self.bodies[j].restitution).clamp(0.0, 1.0);
            if c.sep_normal.y != 0.0 && (-vn * e) <= 0.25 {
                e = 0.0;
            }
            if c.sep_normal.y == 0.0 {
                let impulse = -(1.0 + e) * vn;
                self.bodies[i].vel.x += c.sep_normal.x * impulse * wa;
                self.bodies[i].vel.z += c.sep_normal.z * impulse * wa;
                self.bodies[j].vel.x -= c.sep_normal.x * impulse * wb;
                self.bodies[j].vel.z -= c.sep_normal.z * impulse * wb;
            } else {
                let (u_idx, l_idx, w_u, w_l) = if c.sep_normal.y > 0.0 {
                    (i, j, wa, wb)
                } else {
                    (j, i, wb, wa)
                };
                let l_on_floor = w_l > 0.0
                    && self.bodies[l_idx].collides_with_ground()
                    && self.bodies[l_idx].pos.y <= CONTACT_TOL;
                let impulse = -(1.0 + e) * vn;
                let vy_l_ord = self.bodies[l_idx].vel.y - impulse * w_l;
                if !l_on_floor || vy_l_ord >= 0.0 {
                    // Ordinary momentum/energy-conserving inverse-mass sharing
                    self.bodies[u_idx].vel.y += impulse * w_u;
                    self.bodies[l_idx].vel.y -= impulse * w_l;
                } else {
                    // First decelerate any upward rebound of the lower body down to 0 via ordinary
                    // impulse sharing, then resolve the remaining closing velocity against the floor.
                    if self.bodies[l_idx].vel.y > 0.0 {
                        let j_free = self.bodies[l_idx].vel.y / w_l;
                        self.bodies[u_idx].vel.y += j_free * w_u;
                        self.bodies[l_idx].vel.y = 0.0;
                    }
                    let rem_vn = self.bodies[u_idx].vel.y - self.bodies[l_idx].vel.y;
                    if rem_vn < 0.0 && w_u > 0.0 {
                        let mut rem_e = e;
                        if (-rem_vn * rem_e) <= 0.25 {
                            rem_e = 0.0;
                        }
                        self.bodies[u_idx].vel.y += -(1.0 + rem_e) * rem_vn;
                    }
                }
            }
        }

        if self.bodies[i].has_callback || self.bodies[j].has_callback {
            // Recompute exact surface witnesses & 3D normal from post-separation positions (`F-064`)
            let cb_stack_ny = if c.is_vertical_stack {
                Some(c.sep_normal.y)
            } else {
                prev_stack_ny
            };
            let cb_c = if moved_i || moved_j {
                Self::detect_primitive_contact(
                    &self.bodies[i],
                    &self.bodies[j],
                    wa,
                    wb,
                    cb_stack_ny,
                )
                .unwrap_or(c)
            } else {
                c
            };
            let guid_a = self.bodies[i].guid;
            let guid_b = self.bodies[j].guid;
            let pre_a = self.bodies[i].pre_vel;
            let pre_b = self.bodies[j].pre_vel;
            let post_a = self.bodies[i].vel;
            let post_b = self.bodies[j].vel;
            self.record_contact(
                RawContact {
                    guid_a,
                    guid_b,
                    pos_a: cb_c.pos_a,
                    pos_b: cb_c.pos_b,
                    normal_b: cb_c.contact_normal,
                    pre_a,
                    pre_b,
                    post_a,
                    post_b,
                },
                sub_events,
            );
        }

        if use_broadphase {
            if moved_i {
                self.refresh_broadphase_body(i, (i, j));
            }
            if moved_j {
                self.refresh_broadphase_body(j, (i, j));
            }
        }
    }

    fn step_one_substep(&mut self, sub_dt: f32, out_contacts: &mut Vec<ContactEvent>) {
        self.contacts_curr.clear();
        self.vertical_stacks_curr.clear();
        self.active_list.clear();

        // 1. Gather active bodies, snapshot pre-integration `prev_y`, & advance motors / gravity / damping
        for idx in 1..self.bodies.len() {
            let b = &mut self.bodies[idx];
            if !b.alive || !b.active {
                continue;
            }
            b.prev_y = b.pos.y;
            if b.has_shape() && b.collides {
                self.active_list.push(idx);
            }
            let inv_m = b.eff_inv_mass();
            if inv_m == 0.0 {
                b.vel = Vec3::ZERO;
                b.pre_vel = Vec3::ZERO;
                continue;
            }

            let has_ext = b.motor_external.length_sq() > 0.0;
            if let Some(ov) = b.motor_override {
                let vw = ov.local_to_world_vel(b.yaw_rad) + b.motor_external;
                b.vel.x = vw.x;
                b.vel.z = vw.z;
                if ov.y != 0.0 || b.motor_external.y != 0.0 || b.pos.y <= 0.001 {
                    b.vel.y = vw.y;
                } else {
                    b.vel.y += self.cal.gravity_y * sub_dt;
                }
            } else if b.motor_active {
                let vw = b.motor_local.local_to_world_vel(b.yaw_rad) + b.motor_external;
                b.vel.x = vw.x;
                b.vel.z = vw.z;
                if b.motor_local.y != 0.0 || b.motor_external.y != 0.0 || b.pos.y <= 0.001 {
                    b.vel.y = vw.y;
                } else {
                    b.vel.y += self.cal.gravity_y * sub_dt;
                }
            } else if has_ext {
                b.vel.x = b.motor_external.x;
                b.vel.z = b.motor_external.z;
                if b.motor_external.y != 0.0 || b.pos.y <= 0.001 {
                    b.vel.y = b.motor_external.y;
                } else {
                    b.vel.y += self.cal.gravity_y * sub_dt;
                }
            } else {
                // Free dynamics: gravity + unmodified Bullet [0, 1] linear damping!
                let on_ground = b.collides_with_ground() && b.pos.y <= 0.0 && b.vel.y <= 0.0;
                if !on_ground {
                    b.vel.y += self.cal.gravity_y * sub_dt;
                }
                let d_clamped = b.damping.clamp(0.0, 1.0);
                if d_clamped >= 1.0 {
                    b.vel = Vec3::ZERO;
                } else if d_clamped > 0.0 {
                    let f = (1.0 - d_clamped).powf(sub_dt);
                    b.vel.x *= f;
                    b.vel.y *= f;
                    b.vel.z *= f;
                }
            }

            // Capture pre-impact velocity BEFORE collision impulse resolution (live #17 §5.4)
            b.pre_vel = b.vel;
            b.pos += b.vel * sub_dt;

            // Ground plane Y = 0 (respects `collides`, non-zero group, and effective mask)
            if b.collides_with_ground() && b.pos.y <= 0.0 {
                b.pos.y = 0.0;
                if b.vel.y < 0.0 {
                    let e = self.cal.ground_restitution * b.restitution;
                    let bounce = -b.vel.y * e;
                    // Small resting threshold prevents micro-bounces forever
                    b.vel.y = if bounce > 0.25 { bounce } else { 0.0 };
                }
                // Ground friction when sliding freely (no motor/override)
                if !b.motor_active && b.motor_override.is_none() && b.friction > 0.0 {
                    let spd_xz = b.vel.length_xz();
                    if spd_xz > 0.0 {
                        let decel = self.cal.ground_friction * b.friction * (-self.cal.gravity_y) * sub_dt;
                        if spd_xz <= decel {
                            b.vel.x = 0.0;
                            b.vel.z = 0.0;
                        } else {
                            let scale = (spd_xz - decel) / spd_xz;
                            b.vel.x *= scale;
                            b.vel.z *= scale;
                        }
                    }
                }
            }
        }

        // 2. Apply ConstrainTo rigid follow locks
        for idx in 1..self.bodies.len() {
            let Some(target_h) = self.bodies[idx].constrain_to else {
                continue;
            };
            if !self.bodies[idx].alive || !self.bodies[idx].active {
                continue;
            }
            if let Some(tpos) = self.body(target_h).map(|t| t.pos) {
                self.bodies[idx].pos = tpos;
            }
        }

        // 3. Body-vs-body collisions (2 Gauss-Seidel iterations)
        // When broadphase is active (> BROADPHASE_THRESHOLD), traverse candidate pairs via a
        // lexicographic min-heap (`pair_heap`). Whenever a correction moves a body into a new grid
        // cell, newly discovered pairs strictly greater than `current_pair` enter the heap at their
        // exact lexicographic position — mathematically identical to exhaustive traversal (`F-027`).
        let mut sub_events: Vec<ContactEvent> = Vec::new();
        let use_broadphase = self.active_list.len() > BROADPHASE_THRESHOLD;

        if !use_broadphase {
            self.build_exhaustive_pairs();
            let n_pairs = self.candidate_pairs.len();
            for _iter in 0..2 {
                for p_idx in 0..n_pairs {
                    let (i, j) = self.candidate_pairs[p_idx];
                    self.resolve_pair(i, j, false, &mut sub_events);
                }
            }
        } else {
            for _iter in 0..2 {
                self.build_broadphase_heap();
                while let Some(Reverse((i, j))) = self.pair_heap.pop() {
                    self.resolve_pair(i, j, true, &mut sub_events);
                }
            }
        }

        // 4. Dynamic body vs static world tile-edge walls
        if !self.tile_walls.is_empty() {
            // Collect keys in deterministic sorted order
            let mut wall_groups: SmallVec<[u32; 4]> = self.tile_walls.keys().copied().collect();
            wall_groups.sort_unstable();
            let active_copy_len = self.active_list.len();
            for ai in 0..active_copy_len {
                let idx = self.active_list[ai];
                if self.bodies[idx].eff_inv_mass() == 0.0 {
                    continue;
                }
                let b_group = self.bodies[idx].group;
                let b_mask = self.bodies[idx].eff_mask();
                for &wg in &wall_groups {
                    if !collision::should_collide(b_group, b_mask, wg, 0x7FFF_FFFF) {
                        continue;
                    }
                    self.resolve_body_vs_wall_layer(idx, wg, &mut sub_events);
                }
            }
        }

        // 5. P2P distance constraints
        for idx in 1..self.bodies.len() {
            let Some(target_h) = self.bodies[idx].p2p_target else {
                continue;
            };
            let t_idx = target_h.0 as usize;
            if t_idx == 0 || t_idx >= self.bodies.len() || t_idx == idx {
                continue;
            }
            if !self.bodies[idx].alive
                || !self.bodies[idx].active
                || !self.bodies[t_idx].alive
                || !self.bodies[t_idx].active
            {
                continue;
            }
            let ima = self.bodies[idx].eff_inv_mass();
            let imb = self.bodies[t_idx].eff_inv_mass();
            let sum_im = ima + imb;
            if sum_im == 0.0 {
                continue;
            }
            let pa = self.bodies[idx].pos + self.bodies[idx].p2p_pivot_a;
            let pb = self.bodies[t_idx].pos + self.bodies[idx].p2p_pivot_b;
            let err = pb - pa;
            let wa = ima / sum_im;
            let wb = imb / sum_im;
            self.bodies[idx].pos += err * wa;
            self.bodies[t_idx].pos -= err * wb;
        }

        // Deterministic sort of emitted contact events
        sub_events.sort_unstable_by(|a, b| {
            a.guid_a
                .cmp(&b.guid_a)
                .then_with(|| a.guid_b.cmp(&b.guid_b))
        });
        out_contacts.extend(sub_events);
        std::mem::swap(&mut self.contacts_prev, &mut self.contacts_curr);
        std::mem::swap(&mut self.vertical_stacks_prev, &mut self.vertical_stacks_curr);
    }

    fn resolve_body_vs_trimesh(
        &mut self,
        dyn_idx: usize,
        mesh_idx: usize,
        mesh_id: usize,
        out_sub: &mut Vec<ContactEvent>,
    ) {
        if self.bodies[dyn_idx].eff_inv_mass() == 0.0 {
            return;
        }
        let m_pos = self.bodies[mesh_idx].pos;
        let b_pos = self.bodies[dyn_idx].pos;
        let (b_lo, b_hi) = self.bodies[dyn_idx].vertical_bounds();
        let r = self.bodies[dyn_idx].radius;
        let seg_count = {
            let Some(mesh) = self.meshes.get(mesh_id).and_then(|m| m.as_ref()) else {
                return;
            };
            let m_lo = m_pos.y + mesh.min_y;
            let m_hi = m_pos.y + mesh.max_y;
            if b_hi < m_lo - CONTACT_TOL || b_lo > m_hi + CONTACT_TOL {
                return;
            }
            let max_r = mesh.max_radius + r + 0.1;
            let dsq_c = (b_pos.x - m_pos.x).powi(2) + (b_pos.z - m_pos.z).powi(2);
            if dsq_c > max_r * max_r {
                return;
            }
            mesh.segments.len()
        };
        let mesh_rest = self.bodies[mesh_idx].restitution;
        for s_idx in 0..seg_count {
            let s = self.meshes[mesh_id]
                .as_ref()
                .expect("validated mesh slot")
                .segments[s_idx];
            let s_lo = m_pos.y + s.min_y;
            let s_hi = m_pos.y + s.max_y;
            if b_hi < s_lo - CONTACT_TOL || b_lo > s_hi + CONTACT_TOL {
                continue;
            }
            let ax = m_pos.x + s.ax;
            let az = m_pos.z + s.az;
            let bx = m_pos.x + s.bx;
            let bz = m_pos.z + s.bz;
            if let Some((nx, nz, cx, cz)) =
                Self::resolve_circle_vs_segment(&mut self.bodies[dyn_idx], ax, az, bx, bz, mesh_rest)
            {
                if self.bodies[dyn_idx].has_callback || self.bodies[mesh_idx].has_callback {
                    let guid_a = self.bodies[dyn_idx].guid;
                    let guid_b = self.bodies[mesh_idx].guid;
                    let cy = 0.5 * (b_lo.max(s_lo) + b_hi.min(s_hi));
                    let pos_a = Vec3::new(
                        self.bodies[dyn_idx].pos.x - nx * r,
                        cy,
                        self.bodies[dyn_idx].pos.z - nz * r,
                    );
                    let pos_b = Vec3::new(cx, cy, cz);
                    let pre_a = self.bodies[dyn_idx].pre_vel;
                    let pre_b = self.bodies[mesh_idx].pre_vel;
                    let post_a = self.bodies[dyn_idx].vel;
                    let post_b = self.bodies[mesh_idx].vel;
                    self.record_contact(
                        RawContact {
                            guid_a,
                            guid_b,
                            pos_a,
                            pos_b,
                            normal_b: Vec3::new(nx, 0.0, nz),
                            pre_a,
                            pre_b,
                            post_a,
                            post_b,
                        },
                        out_sub,
                    );
                }
            }
        }
    }

    fn resolve_body_vs_wall_layer(
        &mut self,
        idx: usize,
        wall_group: u32,
        out_sub: &mut Vec<ContactEvent>,
    ) {
        let r = self.bodies[idx].radius;
        let query_r = r + CONTACT_TOL;
        let px = self.bodies[idx].pos.x;
        let pz = self.bodies[idx].pos.z;
        let (b_lo, b_hi) = self.bodies[idx].vertical_bounds();
        let min_cx = ((px - query_r) * INV_WALL_CELL).floor() as i32;
        let max_cx = ((px + query_r) * INV_WALL_CELL).floor() as i32;
        let min_cz = ((pz - query_r) * INV_WALL_CELL).floor() as i32;
        let max_cz = ((pz + query_r) * INV_WALL_CELL).floor() as i32;

        // Collect candidate segment indices without holding an immutable borrow on self.tile_walls
        let mut seg_ids: SmallVec<[u32; 16]> = SmallVec::new();
        let world_guid = {
            let Some(layer) = self.tile_walls.get(&wall_group) else {
                return;
            };
            for cz in min_cz..=max_cz {
                for cx in min_cx..=max_cx {
                    if let Some(bucket) = layer.grid.get(&(cx, cz)) {
                        seg_ids.extend_from_slice(bucket);
                    }
                }
            }
            layer.world_guid
        };
        if seg_ids.is_empty() {
            return;
        }
        seg_ids.sort_unstable();
        seg_ids.dedup();

        let mut hit: Option<(f32, f32, f32, f32)> = None;
        for seg_id in seg_ids {
            let seg = self.tile_walls[&wall_group].segments[seg_id as usize];
            if b_hi < -CONTACT_TOL || b_lo > seg.height + CONTACT_TOL {
                continue;
            }
            if let Some(res) =
                Self::resolve_circle_vs_segment(&mut self.bodies[idx], seg.ax, seg.az, seg.bx, seg.bz, 0.0)
            {
                hit = Some(res);
            }
        }

        if let Some((nx, nz, cx, cz)) = hit {
            if self.bodies[idx].has_callback {
                let guid_a = self.bodies[idx].guid;
                let pos_a = Vec3::new(
                    self.bodies[idx].pos.x - nx * r,
                    self.bodies[idx].pos.y,
                    self.bodies[idx].pos.z - nz * r,
                );
                let pos_b = Vec3::new(cx, self.bodies[idx].pos.y, cz);
                let pre_a = self.bodies[idx].pre_vel;
                let post_a = self.bodies[idx].vel;
                self.record_contact(
                    RawContact {
                        guid_a,
                        guid_b: world_guid,
                        pos_a,
                        pos_b,
                        normal_b: Vec3::new(nx, 0.0, nz),
                        pre_a,
                        pre_b: Vec3::ZERO,
                        post_a,
                        post_b: Vec3::ZERO,
                    },
                    out_sub,
                );
            }
        }
    }

    #[inline]
    fn resolve_circle_vs_segment(
        b: &mut FastBody,
        ax: f32,
        az: f32,
        bx: f32,
        bz: f32,
        wall_restitution: f32,
    ) -> Option<(f32, f32, f32, f32)> {
        let abx = bx - ax;
        let abz = bz - az;
        let ab_sq = abx * abx + abz * abz;
        let t = if ab_sq > 1e-12 {
            (((b.pos.x - ax) * abx + (b.pos.z - az) * abz) / ab_sq).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let cx = ax + t * abx;
        let cz = az + t * abz;
        let dx = b.pos.x - cx;
        let dz = b.pos.z - cz;
        let dsq = dx * dx + dz * dz;
        let r = b.radius;
        let contact_r = r + CONTACT_TOL;
        if dsq > contact_r * contact_r {
            return None;
        }
        let d = dsq.sqrt();
        let (nx, nz) = if d > 1e-6 {
            (dx / d, dz / d)
        } else {
            let len = ab_sq.sqrt().max(1e-6);
            (-abz / len, abx / len)
        };
        if d < r {
            let pen = r - d;
            b.pos.x += nx * pen;
            b.pos.z += nz * pen;
        }
        let vn = b.vel.x * nx + b.vel.z * nz;
        if vn < 0.0 {
            let e = (b.restitution * wall_restitution).clamp(0.0, 1.0);
            let j = -(1.0 + e) * vn;
            b.vel.x += nx * j;
            b.vel.z += nz * j;
        }
        Some((nx, nz, cx, cz))
    }
}

impl PhysicsBackend for FastDstPhysics {
    fn create_body(&mut self, guid: Guid) -> BodyHandle {
        if let Some(h) = self.free_handles.pop() {
            self.bodies[h as usize] = FastBody::new(guid);
            BodyHandle(h)
        } else {
            let h = self.bodies.len() as u32;
            self.bodies.push(FastBody::new(guid));
            BodyHandle(h)
        }
    }

    fn remove_body(&mut self, handle: BodyHandle) {
        self.release_mesh_if_any(handle);
        self.clear_vertical_stack_history(handle);
        for b in &mut self.bodies {
            if !b.alive {
                continue;
            }
            if b.constrain_to == Some(handle) {
                b.constrain_to = None;
            }
            if b.p2p_target == Some(handle) {
                b.p2p_target = None;
            }
        }
        if let Some(b) = self.body_mut(handle) {
            b.shape = CollisionShape::None;
            b.alive = false;
            b.active = false;
            self.free_handles.push(handle.0);
        }
    }

    fn set_capsule(&mut self, h: BodyHandle, radius: f32, height: f32) {
        self.release_mesh_if_any(h);
        self.clear_vertical_stack_history(h);
        if let Some(b) = self.body_mut(h) {
            let r = radius.max(0.001);
            let ht = height.max(0.0);
            b.shape = CollisionShape::Capsule {
                radius: r,
                height: ht,
            };
            b.radius = r;
            b.height = ht;
        }
    }

    fn set_cylinder(&mut self, h: BodyHandle, radius: f32, height: f32) {
        self.release_mesh_if_any(h);
        self.clear_vertical_stack_history(h);
        if let Some(b) = self.body_mut(h) {
            let r = radius.max(0.001);
            let ht = height.max(0.001);
            b.shape = CollisionShape::Cylinder {
                radius: r,
                height: ht,
            };
            b.radius = r;
            b.height = ht;
        }
    }

    fn set_sphere(&mut self, h: BodyHandle, radius: f32) {
        self.release_mesh_if_any(h);
        self.clear_vertical_stack_history(h);
        if let Some(b) = self.body_mut(h) {
            let r = radius.max(0.001);
            b.shape = CollisionShape::Sphere { radius: r };
            b.radius = r;
            b.height = 2.0 * r;
        }
    }

    fn set_triangle_mesh(&mut self, h: BodyHandle, flat_xyz: &[f32]) {
        if self.body(h).is_none() {
            return;
        }
        self.release_mesh_if_any(h);
        self.clear_vertical_stack_history(h);
        let tris = flat_xyz.as_chunks::<9>().0;
        if tris.is_empty() {
            if let Some(b) = self.body_mut(h) {
                b.shape = CollisionShape::None;
                b.radius = 0.0;
                b.height = 0.0;
            }
            return;
        }

        let mut segments: Vec<TriMeshSegment> = Vec::new();
        let mut max_r2 = 0.0_f32;
        let mut mesh_min_y = f32::INFINITY;
        let mut mesh_max_y = f32::NEG_INFINITY;
        for tri in tris {
            let pts = [
                (tri[0], tri[1], tri[2]),
                (tri[3], tri[4], tri[5]),
                (tri[6], tri[7], tri[8]),
            ];
            let mut tri_min_y = f32::INFINITY;
            let mut tri_max_y = f32::NEG_INFINITY;
            for &(x, y, z) in &pts {
                max_r2 = max_r2.max(x * x + z * z);
                tri_min_y = tri_min_y.min(y);
                tri_max_y = tri_max_y.max(y);
            }
            mesh_min_y = mesh_min_y.min(tri_min_y);
            mesh_max_y = mesh_max_y.max(tri_max_y);
            // Extract non-degenerate horizontal edges (representing wall strips)
            for &(i0, i1) in &[(0, 1), (1, 2), (2, 0)] {
                let (ax, ay, az) = pts[i0];
                let (bx, by, bz) = pts[i1];
                let len2 = (bx - ax).powi(2) + (bz - az).powi(2);
                if len2 > 1e-6 && (ay - by).abs() < 0.05 {
                    let mut merged = false;
                    for s in &mut segments {
                        let same = (s.ax - ax).abs() < 1e-3
                            && (s.az - az).abs() < 1e-3
                            && (s.bx - bx).abs() < 1e-3
                            && (s.bz - bz).abs() < 1e-3;
                        let rev = (s.ax - bx).abs() < 1e-3
                            && (s.az - bz).abs() < 1e-3
                            && (s.bx - ax).abs() < 1e-3
                            && (s.bz - az).abs() < 1e-3;
                        if (same || rev)
                            && tri_max_y >= s.min_y - 1e-3
                            && tri_min_y <= s.max_y + 1e-3
                        {
                            s.min_y = s.min_y.min(tri_min_y);
                            s.max_y = s.max_y.max(tri_max_y);
                            merged = true;
                            break;
                        }
                    }
                    if !merged {
                        segments.push(TriMeshSegment {
                            ax,
                            az,
                            bx,
                            bz,
                            min_y: tri_min_y,
                            max_y: tri_max_y,
                        });
                    }
                }
            }
        }
        let max_radius = max_r2.sqrt();
        let collider = TriMeshCollider {
            segments,
            max_radius,
            min_y: mesh_min_y,
            max_y: mesh_max_y,
        };
        let mesh_id = if let Some(id) = self.free_mesh_ids.pop() {
            self.meshes[id as usize] = Some(collider);
            id
        } else {
            let id = self.meshes.len() as u32;
            self.meshes.push(Some(collider));
            id
        };
        if let Some(b) = self.body_mut(h) {
            b.shape = CollisionShape::TriangleMesh { mesh_id };
            b.radius = max_radius;
            b.height = (mesh_max_y - mesh_min_y).max(0.0);
        }
    }

    fn get_radius(&self, h: BodyHandle) -> f32 {
        self.body(h).map_or(0.0, |b| b.radius)
    }

    fn get_height(&self, h: BodyHandle) -> f32 {
        self.body(h).map_or(0.0, |b| b.height)
    }

    fn set_mass(&mut self, h: BodyHandle, mass: f32) {
        if let Some(b) = self.body_mut(h) {
            let m = mass.max(0.0);
            b.mass = m;
            b.inv_mass = if m > 0.0 { 1.0 / m } else { 0.0 };
            if m == 0.0 {
                b.vel = Vec3::ZERO;
            }
        }
    }

    fn get_mass(&self, h: BodyHandle) -> f32 {
        self.body(h).map_or(0.0, |b| b.mass)
    }

    fn set_temp_mass0(&mut self, h: BodyHandle, temp_zero: bool) {
        if let Some(b) = self.body_mut(h) {
            b.temp_mass0 = temp_zero;
            if temp_zero {
                b.vel = Vec3::ZERO;
            }
        }
    }

    fn set_friction(&mut self, h: BodyHandle, friction: f32) {
        if let Some(b) = self.body_mut(h) {
            b.friction = friction;
        }
    }

    fn set_damping(&mut self, h: BodyHandle, damping: f32) {
        if let Some(b) = self.body_mut(h) {
            b.damping = damping;
        }
    }

    fn set_restitution(&mut self, h: BodyHandle, restitution: f32) {
        if let Some(b) = self.body_mut(h) {
            b.restitution = restitution;
        }
    }

    fn set_collision_group(&mut self, h: BodyHandle, group: u32) {
        if let Some(b) = self.body_mut(h) {
            b.group = group;
        }
    }

    fn get_collision_group(&self, h: BodyHandle) -> u32 {
        self.body(h).map_or(0, |b| b.group)
    }

    fn set_collision_mask(&mut self, h: BodyHandle, mask: u32) {
        if let Some(b) = self.body_mut(h) {
            b.mask = mask;
        }
    }

    fn get_collision_mask(&self, h: BodyHandle) -> u32 {
        self.body(h).map_or(0, |b| b.mask)
    }

    fn set_local_collision_mask(&mut self, h: BodyHandle, mask: Option<u32>) {
        if let Some(b) = self.body_mut(h) {
            b.local_mask = mask;
        }
    }

    fn set_collides(&mut self, h: BodyHandle, collides: bool) {
        if let Some(b) = self.body_mut(h) {
            b.collides = collides;
        }
    }

    fn set_active(&mut self, h: BodyHandle, active: bool) {
        if let Some(b) = self.body_mut(h) {
            b.active = active;
        }
    }

    fn is_active(&self, h: BodyHandle) -> bool {
        self.body(h).is_some_and(|b| b.active)
    }

    fn set_dont_remove_on_sleep(&mut self, h: BodyHandle, keep: bool) {
        if let Some(b) = self.body_mut(h) {
            b.dont_remove_on_sleep = keep;
        }
    }

    fn set_has_collision_callback(&mut self, h: BodyHandle, enabled: bool) {
        if let Some(b) = self.body_mut(h) {
            b.has_callback = enabled;
        }
    }

    fn disable_sleep_deactivation(&mut self, h: BodyHandle) {
        if let Some(b) = self.body_mut(h) {
            b.disable_sleep_deactivation = true;
        }
    }

    fn set_rotation_rad(&mut self, h: BodyHandle, yaw_rad: f32) {
        if let Some(b) = self.body_mut(h) {
            b.yaw_rad = yaw_rad;
        }
    }

    fn teleport(&mut self, h: BodyHandle, pos: Vec3) {
        self.clear_vertical_stack_history(h);
        if let Some(b) = self.body_mut(h) {
            b.pos = pos;
            b.prev_y = pos.y;
        }
    }

    fn get_position(&self, h: BodyHandle) -> Vec3 {
        self.body(h).map_or(Vec3::ZERO, |b| b.pos)
    }

    fn set_motor_vel(&mut self, h: BodyHandle, local_vel: Vec3) {
        if let Some(b) = self.body_mut(h) {
            b.motor_local = local_vel;
            b.motor_active = local_vel.x != 0.0 || local_vel.y != 0.0 || local_vel.z != 0.0;
        }
    }

    fn get_motor_vel(&self, h: BodyHandle) -> Vec3 {
        self.body(h).map_or(Vec3::ZERO, |b| {
            if let Some(ov) = b.motor_override {
                ov
            } else if b.motor_active {
                b.motor_local
            } else {
                Vec3::ZERO
            }
        })
    }

    fn get_motor_speed(&self, h: BodyHandle) -> f32 {
        self.get_motor_vel(h).length()
    }

    fn set_motor_vel_override(&mut self, h: BodyHandle, local_vel: Vec3) {
        if let Some(b) = self.body_mut(h) {
            b.motor_override = Some(local_vel);
        }
    }

    fn clear_motor_vel_override(&mut self, h: BodyHandle) {
        if let Some(b) = self.body_mut(h) {
            b.motor_override = None;
        }
    }

    fn set_motor_vel_external(&mut self, h: BodyHandle, world_vel: Vec3) {
        if let Some(b) = self.body_mut(h) {
            b.motor_external = world_vel;
        }
    }

    fn set_vel(&mut self, h: BodyHandle, world_vel: Vec3) {
        if let Some(b) = self.body_mut(h) {
            if b.eff_inv_mass() > 0.0 {
                b.vel = world_vel;
            }
        }
    }

    fn get_velocity(&self, h: BodyHandle) -> Vec3 {
        self.body(h).map_or(Vec3::ZERO, |b| b.vel)
    }

    fn stop(&mut self, h: BodyHandle) {
        if let Some(b) = self.body_mut(h) {
            b.motor_active = false;
            b.motor_local = Vec3::ZERO;
            b.motor_override = None;
            b.vel = Vec3::ZERO;
        }
    }

    fn constrain_to(&mut self, h: BodyHandle, target: Option<BodyHandle>) {
        if let Some(b) = self.body_mut(h) {
            b.constrain_to = target;
        }
    }

    fn p2p_constrain_to(&mut self, h: BodyHandle, target: Option<BodyHandle>) {
        if let Some(b) = self.body_mut(h) {
            b.p2p_target = target;
        }
    }

    fn set_p2p_pivots(&mut self, h: BodyHandle, pivot_a: Vec3, pivot_b: Vec3) {
        if let Some(b) = self.body_mut(h) {
            b.p2p_pivot_a = pivot_a;
            b.p2p_pivot_b = pivot_b;
        }
    }

    fn set_world_tile_walls(
        &mut self,
        world_guid: Guid,
        collision_group: u32,
        segments: &[TileWallSegment],
    ) {
        if segments.is_empty() {
            self.tile_walls.remove(&collision_group);
        } else {
            self.tile_walls.insert(
                collision_group,
                TileWallLayer::new(world_guid, segments.to_vec()),
            );
        }
    }

    fn step(&mut self, dt: f32, out_contacts: &mut Vec<ContactEvent>) {
        out_contacts.clear();
        let n_sub = self.cal.substeps_per_tick.max(1);
        let sub_dt = dt / (n_sub as f32);
        for _ in 0..n_sub {
            self.step_one_substep(sub_dt, out_contacts);
        }
    }
}
