//! Dual-backend DST physics (`FastDstPhysics` + optional `--features bullet3` `Bullet3Backend`)
//! and exact 3D Euclidean [`SpatialIndex`], calibrated to live macOS DST build `768999`.
//!
//! See `docs/research/ARCHITECTURE_SPEC.md` §5.3 and `docs/research/PHYSICS_AND_SPATIAL.md`.

pub mod fast;
pub mod spatial;

#[cfg(feature = "bullet3")]
pub mod bullet;

pub use fast::FastDstPhysics;
pub use spatial::{SpatialIndex, TagFilter, SPATIAL_CELL_SIZE};

#[cfg(feature = "bullet3")]
pub use bullet::Bullet3Backend;

use dst_core::{Guid, TileWallSegment, Vec3};
use serde::{Deserialize, Serialize};

/// Opaque per-world handle referencing a physics body in a [`PhysicsBackend`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BodyHandle(pub u32);

/// Primitive or mesh collision shape attached to a physics body.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum CollisionShape {
    None,
    Capsule { radius: f32, height: f32 },
    Cylinder { radius: f32, height: f32 },
    Sphere { radius: f32 },
    TriangleMesh { mesh_id: u32 },
}

/// Deterministic contact manifold event emitted by [`PhysicsBackend::step`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContactEvent {
    pub guid_a: Guid,
    pub guid_b: Guid,
    pub world_pos_on_a: Vec3,
    pub world_pos_on_b: Vec3,
    pub world_normal_on_b: Vec3,
    pub lifetime_in_frames: i32,
    /// Live-verified (`#17` §5.4): `lifetime_in_frames == 1` carries PRE-IMPACT velocity
    /// (so `minotaur`/`rook` `v^2 >= 42` triggers reliably); `lifetime_in_frames >= 2` carries
    /// post-impulse velocity.
    pub pre_vel_a: Vec3,
    pub pre_vel_b: Vec3,
}

/// Live-calibrated physics parameters locked from macOS DST build `768999` (`#17` §5).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PhysicsCalibration {
    pub gravity_y: f32,
    pub substeps_per_tick: u32,
    pub ground_restitution: f32,
    pub ground_friction: f32,
    pub collision_margin: f32,
}

impl Default for PhysicsCalibration {
    fn default() -> Self {
        Self {
            gravity_y: -40.0,
            substeps_per_tick: 2,
            ground_restitution: 0.5,
            ground_friction: 1.0,
            collision_margin: 0.04,
        }
    }
}

/// Unified physics backend trait implemented by both [`FastDstPhysics`] (default pure-Rust)
/// and `Bullet3Backend` (`--features bullet3`).
pub trait PhysicsBackend: Send {
    fn create_body(&mut self, guid: Guid) -> BodyHandle;
    fn remove_body(&mut self, handle: BodyHandle);

    // Shape & material
    fn set_capsule(&mut self, h: BodyHandle, radius: f32, height: f32);
    fn set_cylinder(&mut self, h: BodyHandle, radius: f32, height: f32);
    fn set_sphere(&mut self, h: BodyHandle, radius: f32);
    fn set_triangle_mesh(&mut self, h: BodyHandle, flat_xyz: &[f32]);
    fn get_radius(&self, h: BodyHandle) -> f32;
    fn get_height(&self, h: BodyHandle) -> f32;
    fn set_mass(&mut self, h: BodyHandle, mass: f32);
    fn get_mass(&self, h: BodyHandle) -> f32;
    fn set_temp_mass0(&mut self, h: BodyHandle, temp_zero: bool);
    fn set_friction(&mut self, h: BodyHandle, friction: f32);
    fn set_damping(&mut self, h: BodyHandle, damping: f32);
    fn set_restitution(&mut self, h: BodyHandle, restitution: f32);

    // Filtering & lifecycle (symmetric `(gA & mB) != 0 && (gB & mA) != 0`)
    fn set_collision_group(&mut self, h: BodyHandle, group: u32);
    fn get_collision_group(&self, h: BodyHandle) -> u32;
    fn set_collision_mask(&mut self, h: BodyHandle, mask: u32);
    fn get_collision_mask(&self, h: BodyHandle) -> u32;
    fn set_local_collision_mask(&mut self, h: BodyHandle, mask: Option<u32>);
    fn set_collides(&mut self, h: BodyHandle, collides: bool);
    fn set_active(&mut self, h: BodyHandle, active: bool);
    fn is_active(&self, h: BodyHandle) -> bool;
    fn set_dont_remove_on_sleep(&mut self, h: BodyHandle, keep: bool);
    fn set_has_collision_callback(&mut self, h: BodyHandle, enabled: bool);
    fn disable_sleep_deactivation(&mut self, h: BodyHandle);

    // Transform, motor & velocity
    fn set_rotation_rad(&mut self, h: BodyHandle, yaw_rad: f32);
    fn teleport(&mut self, h: BodyHandle, pos: Vec3);
    fn get_position(&self, h: BodyHandle) -> Vec3;
    fn set_motor_vel(&mut self, h: BodyHandle, local_vel: Vec3);
    fn get_motor_vel(&self, h: BodyHandle) -> Vec3;
    fn get_motor_speed(&self, h: BodyHandle) -> f32;
    fn set_motor_vel_override(&mut self, h: BodyHandle, local_vel: Vec3);
    fn clear_motor_vel_override(&mut self, h: BodyHandle);
    fn set_motor_vel_external(&mut self, h: BodyHandle, world_vel: Vec3);
    fn set_vel(&mut self, h: BodyHandle, world_vel: Vec3);
    fn get_velocity(&self, h: BodyHandle) -> Vec3;
    fn stop(&mut self, h: BodyHandle);

    // Constraints & world tile-edge walls
    fn constrain_to(&mut self, h: BodyHandle, target: Option<BodyHandle>);
    fn p2p_constrain_to(&mut self, h: BodyHandle, target: Option<BodyHandle>);
    fn set_p2p_pivots(&mut self, h: BodyHandle, pivot_a: Vec3, pivot_b: Vec3);
    fn set_world_tile_walls(
        &mut self,
        world_guid: Guid,
        collision_group: u32,
        segments: &[TileWallSegment],
    );

    /// Advances physics by `dt` (typically `TICK_DT_F32 = 1/30s`, internally `2 × 1/60s` substeps)
    /// and writes deterministic contact events into `out_contacts`.
    fn step(&mut self, dt: f32, out_contacts: &mut Vec<ContactEvent>);
}

#[cfg(test)]
mod tests {
    use super::*;
    use dst_core::{collision, DeterministicRng, TagInterner, TagSet, TICK_DT_F32};

    fn spawn_character(p: &mut dyn PhysicsBackend, guid: u32, mass: f32, r: f32, h: f32, pos: Vec3) -> BodyHandle {
        let bh = p.create_body(Guid(guid));
        p.set_mass(bh, mass);
        p.set_friction(bh, 0.0);
        p.set_damping(bh, 5.0);
        p.set_collision_group(bh, collision::CHARACTERS);
        p.set_collision_mask(
            bh,
            collision::WORLD
                | collision::OBSTACLES
                | collision::SMALLOBSTACLES
                | collision::CHARACTERS
                | collision::GIANTS,
        );
        p.set_capsule(bh, r, h);
        p.teleport(bh, pos);
        bh
    }

    fn spawn_pillar(p: &mut dyn PhysicsBackend, guid: u32, r: f32, h: f32, pos: Vec3) -> BodyHandle {
        let bh = p.create_body(Guid(guid));
        p.set_mass(bh, 0.0);
        p.set_collision_group(bh, collision::OBSTACLES);
        p.set_collision_mask(
            bh,
            collision::ITEMS | collision::CHARACTERS | collision::GIANTS,
        );
        p.set_capsule(bh, r, h);
        p.teleport(bh, pos);
        bh
    }

    fn spawn_inventory_item(p: &mut dyn PhysicsBackend, guid: u32, pos: Vec3) -> BodyHandle {
        let bh = p.create_body(Guid(guid));
        p.set_mass(bh, 1.0);
        p.set_friction(bh, 0.1);
        p.set_damping(bh, 0.0);
        p.set_restitution(bh, 0.5);
        p.set_collision_group(bh, collision::ITEMS);
        p.set_collision_mask(
            bh,
            collision::WORLD | collision::OBSTACLES | collision::SMALLOBSTACLES,
        );
        p.set_sphere(bh, 0.5);
        p.teleport(bh, pos);
        bh
    }

    fn run_motor_and_damping_suite(p: &mut dyn PhysicsBackend) {
        let mut contacts = Vec::new();
        // 1. Local-to-world rotation test at 0°, 90°, 45°
        let b = spawn_character(p, 1, 75.0, 0.5, 1.0, Vec3::ZERO);
        p.set_rotation_rad(b, 0.0);
        p.set_motor_vel(b, Vec3::new(6.0, 0.0, 0.0));
        p.step(TICK_DT_F32, &mut contacts);
        let pos = p.get_position(b);
        assert!((pos.x - 0.2).abs() < 1e-4, "rot 0 dx={}", pos.x);
        assert!(pos.z.abs() < 1e-4);

        p.teleport(b, Vec3::ZERO);
        p.set_rotation_rad(b, std::f32::consts::FRAC_PI_2); // +90° -> -Z
        p.step(TICK_DT_F32, &mut contacts);
        let pos = p.get_position(b);
        assert!(pos.x.abs() < 1e-4, "rot 90 dx={}", pos.x);
        assert!((pos.z + 0.2).abs() < 1e-4, "rot 90 dz={}", pos.z);

        // 2. Override + External additive composition (live #17 §5.1)
        p.teleport(b, Vec3::ZERO);
        p.set_rotation_rad(b, 0.0);
        p.set_motor_vel(b, Vec3::new(3.0, 0.0, 0.0));
        p.set_motor_vel_override(b, Vec3::new(8.0, 0.0, 0.0));
        p.set_motor_vel_external(b, Vec3::new(4.0, 0.0, 0.0));
        assert!((p.get_motor_vel(b).x - 8.0).abs() < 1e-5);
        assert!((p.get_motor_speed(b) - 8.0).abs() < 1e-5);
        p.step(TICK_DT_F32, &mut contacts);
        assert!((p.get_velocity(b).x - 12.0).abs() < 1e-3, "vx={}", p.get_velocity(b).x);
        assert!((p.get_position(b).x - 0.4).abs() < 1e-3);

        p.clear_motor_vel_override(b);
        p.set_motor_vel_external(b, Vec3::ZERO);
        p.stop(b);
        assert_eq!(p.get_velocity(b), Vec3::ZERO);

        // 3. Exact Bullet [0, 1] damping law (live #17 §5.2):
        // damping = 5.0 -> clamped to 1.0 -> zeroes SetVel in 1 substep (dx == 0)!
        p.teleport(b, Vec3::ZERO);
        p.set_damping(b, 5.0);
        p.set_vel(b, Vec3::new(17.0, 0.0, 0.0));
        p.step(TICK_DT_F32, &mut contacts);
        assert!(p.get_velocity(b).x.abs() < 1e-5, "d=5 should zero vel: {:?}", p.get_velocity(b));
        assert!(p.get_position(b).x.abs() < 1e-5, "d=5 should have dx=0: {:?}", p.get_position(b));

        // damping = 0.9 -> 2 substeps of 1/60s -> vx = 6.0 * 0.1^(2/60)
        p.teleport(b, Vec3::ZERO);
        p.set_damping(b, 0.9);
        p.set_vel(b, Vec3::new(6.0, 0.0, 0.0));
        p.step(TICK_DT_F32, &mut contacts);
        let expected_vx = 6.0 * 0.1_f32.powf(2.0 / 60.0);
        assert!(
            (p.get_velocity(b).x - expected_vx).abs() < 1e-3,
            "d=0.9 vx={} expected={}",
            p.get_velocity(b).x,
            expected_vx
        );
    }

    #[test]
    fn fast_motor_and_damping_live_calibrated() {
        let mut fast = FastDstPhysics::default();
        run_motor_and_damping_suite(&mut fast);
    }

    #[test]
    fn fast_gravity_bounce_and_falling_rock() {
        let mut p = FastDstPhysics::default();
        let mut contacts = Vec::new();
        // Dropped item: y=1.0, SetVel(5, 10, 0), g=-40, ground e=0.5 * 0.5 = 0.25, friction=0.1
        let item = spawn_inventory_item(&mut p, 10, Vec3::new(0.0, 1.0, 0.0));
        p.set_vel(item, Vec3::new(5.0, 10.0, 0.0));
        // After 1 tick (2 substeps of 1/60s): vy drops by 40/30 = 1.333333
        p.step(TICK_DT_F32, &mut contacts);
        assert!((p.get_velocity(item).y - (10.0 - 40.0 / 30.0)).abs() < 1e-3);

        let mut saw_bounce = false;
        let mut prev_vy = p.get_velocity(item).y;
        for _ in 0..45 {
            p.step(TICK_DT_F32, &mut contacts);
            let vy = p.get_velocity(item).y;
            if prev_vy < -5.0 && vy > 1.0 {
                saw_bounce = true;
            }
            prev_vy = vy;
        }
        assert!(saw_bounce, "expected ground bounce with combined e=0.25");
        assert!(p.get_position(item).y >= 0.0);

        // Falling quaker rock from y=35 with damping=0.9 converges toward ~-16.92 u/s (live #17 §5.3)
        let rock = p.create_body(Guid(11));
        p.set_mass(rock, 1.0);
        p.set_damping(rock, 0.9);
        p.set_collision_group(rock, collision::ITEMS);
        p.set_collision_mask(rock, collision::GROUND);
        p.set_sphere(rock, 0.5);
        p.teleport(rock, Vec3::new(10.0, 35.0, 0.0));
        for _ in 0..40 {
            p.step(TICK_DT_F32, &mut contacts);
        }
        let vy = p.get_velocity(rock).y;
        assert!(
            (vy - (-16.92)).abs() < 0.8,
            "falling rock terminal vy={vy} (expected ~-16.92)"
        );
    }

    #[test]
    fn fast_3d_capsule_tucking_and_guardian_pillar_charge() {
        let mut p = FastDstPhysics::default();
        let mut contacts = Vec::new();

        // 1. Short Wilson (r=0.5, h=1) vs tall pillar_ruins (r=2.35, h=2):
        // 3D hemisphere tucking -> sqrt(2.85^2 - 0.85^2) = 2.7203 (NOT 2.85!)
        let wilson = spawn_character(&mut p, 1, 75.0, 0.5, 1.0, Vec3::new(-4.0, 0.0, 0.0));
        let _pillar = spawn_pillar(&mut p, 2, 2.35, 2.0, Vec3::new(0.0, 0.0, 0.0));
        p.set_motor_vel(wilson, Vec3::new(6.0, 0.0, 0.0));
        for _ in 0..20 {
            p.step(TICK_DT_F32, &mut contacts);
        }
        let dist_w = p.get_position(wilson).dist_xz(Vec3::ZERO);
        assert!(
            (dist_w - 2.7203).abs() < 0.04,
            "Wilson vs pillar 3D capsule tuck dist={dist_w} (expected ~2.72-2.75)"
        );

        // 2. Tall Ancient Guardian (r=1.75, h=4, v=17 u/s) vs pillar_ruins (r=2.35, h=2):
        // Cylindrical waist contact -> exact 4.10u, life==1 callback sees pre-impact v^2 = 289 >= 42!
        let mut p2 = FastDstPhysics::default();
        let ag = p2.create_body(Guid(100));
        p2.set_mass(ag, 1000.0);
        p2.set_friction(ag, 0.0);
        p2.set_damping(ag, 5.0);
        p2.set_collision_group(ag, collision::GIANTS);
        p2.set_collision_mask(
            ag,
            collision::WORLD | collision::OBSTACLES | collision::CHARACTERS | collision::GIANTS,
        );
        p2.set_capsule(ag, 1.75, 4.0);
        p2.set_has_collision_callback(ag, true);
        p2.teleport(ag, Vec3::new(-10.0, 0.0, 0.0));
        p2.set_motor_vel(ag, Vec3::new(17.0, 0.0, 0.0));

        let _pillar2 = spawn_pillar(&mut p2, 200, 2.35, 2.0, Vec3::ZERO);

        let mut life1_pre_vsq = None;
        let mut saw_life2 = false;
        for _ in 0..30 {
            p2.step(TICK_DT_F32, &mut contacts);
            for c in &contacts {
                if c.guid_a == Guid(100) && c.guid_b == Guid(200) {
                    if c.lifetime_in_frames == 1 {
                        life1_pre_vsq = Some(c.pre_vel_a.length_sq());
                    } else if c.lifetime_in_frames >= 2 {
                        saw_life2 = true;
                    }
                }
            }
        }
        let vsq = life1_pre_vsq.expect("expected life==1 pillar charge contact");
        assert!(vsq >= 42.0 && (vsq - 289.0).abs() < 1.0, "life=1 pre_vel^2={vsq}");
        assert!(saw_life2, "expected persistent manifold life>=2");
        let dist_ag = p2.get_position(ag).dist_xz(Vec3::ZERO);
        assert!((dist_ag - 4.10).abs() < 0.02, "AG resting dist={dist_ag}");
    }

    #[test]
    fn fast_filtering_temp_mass0_walls_and_clone_reset() {
        let mut p = FastDstPhysics::default();
        let mut contacts = Vec::new();

        // Small obstacle blocks CHARACTERS but NOT GIANTS
        let small_obs = p.create_body(Guid(5));
        p.set_mass(small_obs, 0.0);
        p.set_collision_group(small_obs, collision::SMALLOBSTACLES);
        p.set_collision_mask(small_obs, collision::ITEMS | collision::CHARACTERS);
        p.set_capsule(small_obs, 1.0, 2.0);
        p.teleport(small_obs, Vec3::new(3.0, 0.0, 0.0));

        let giant = p.create_body(Guid(6));
        p.set_mass(giant, 1000.0);
        p.set_damping(giant, 5.0);
        p.set_collision_group(giant, collision::GIANTS);
        p.set_collision_mask(giant, collision::WORLD | collision::OBSTACLES | collision::GIANTS);
        p.set_capsule(giant, 1.5, 4.0);
        p.teleport(giant, Vec3::ZERO);
        p.set_motor_vel(giant, Vec3::new(10.0, 0.0, 0.0));
        for _ in 0..18 {
            p.step(TICK_DT_F32, &mut contacts);
        }
        assert!(p.get_position(giant).x > 5.5, "giant must pass through small obstacle");

        // Coastline tile wall at x = 75.0 -> r=0.5 character stops at x = 74.5 and reports other == world_guid
        let world_guid = Guid(999);
        p.set_world_tile_walls(
            world_guid,
            collision::LAND_OCEAN_LIMITS,
            &[TileWallSegment {
                ax: 75.0,
                az: -20.0,
                bx: 75.0,
                bz: 20.0,
                height: 64.0,
            }],
        );
        let wilson = spawn_character(&mut p, 7, 75.0, 0.5, 1.0, Vec3::new(73.0, 0.0, 0.0));
        p.set_has_collision_callback(wilson, true);
        p.set_motor_vel(wilson, Vec3::new(6.0, 0.0, 0.0));
        let snap = p.clone();
        let mut hit_world = false;
        for _ in 0..20 {
            p.step(TICK_DT_F32, &mut contacts);
            if contacts.iter().any(|c| c.guid_a == Guid(7) && c.guid_b == world_guid) {
                hit_world = true;
            }
        }
        assert!((p.get_position(wilson).x - 74.5).abs() < 1e-3, "x={}", p.get_position(wilson).x);
        assert!(hit_world, "tile wall collision must report world_guid");

        // TempMass0 immobilizes target without overwriting GetMass()
        let rooted = spawn_character(&mut p, 8, 75.0, 0.5, 1.0, Vec3::new(10.0, 0.0, 0.0));
        p.set_temp_mass0(rooted, true);
        assert_eq!(p.get_mass(rooted), 75.0);
        p.set_motor_vel(rooted, Vec3::new(6.0, 0.0, 0.0));
        p.step(TICK_DT_F32, &mut contacts);
        assert_eq!(p.get_position(rooted), Vec3::new(10.0, 0.0, 0.0));

        // Snapshot clone restores exact earlier state
        let mut p_restored = snap.clone();
        assert_eq!(p_restored.get_position(wilson), Vec3::new(73.0, 0.0, 0.0));
        p_restored.step(TICK_DT_F32, &mut contacts);
        assert!((p_restored.get_position(wilson).x - 73.2).abs() < 1e-4);
    }

    #[test]
    fn spatial_index_live_semantics_and_3d_fuzz_parity() {
        let mut interner = TagInterner::new();
        let mut idx = SpatialIndex::new();
        let mut out = Vec::new();

        // 1. 3D Euclidean & inclusive boundary (live #17 §4)
        let mut tags_a = TagSet::new();
        tags_a.insert(interner.intern("Probe_Tag_M")); // case-insensitive
        idx.upsert(Guid(1), Vec3::new(0.0, 10.0, 0.0), &tags_a);
        idx.upsert(Guid(2), Vec3::new(0.0, 10.001, 0.0), &tags_a);
        idx.upsert(Guid(3), Vec3::new(8.0, 6.0, 0.0), &tags_a); // dist = 10.0 exact
        idx.upsert(Guid(4), Vec3::new(8.0, 6.1, 0.0), &tags_a); // dist = 10.06

        let f_case = TagFilter::from_names(&mut interner, &["probe_tag_m"], &[], &[]);
        idx.find_entities(Vec3::ZERO, 10.0, &f_case, &mut out);
        assert_eq!(out, vec![Guid(1), Guid(3)]);
        assert_eq!(idx.count_entities(Vec3::ZERO, 10.0, &f_case), 2);

        // 2. Empty mustoneof matches ALL; cant wins over must & oneof
        let f_conflict = TagFilter::from_names(&mut interner, &["probe_tag_m"], &["PROBE_TAG_M"], &[]);
        assert_eq!(idx.count_entities(Vec3::ZERO, 10.0, &f_conflict), 0);

        // 3. Bucket move-recency tie-break: [1,2,3,4,5,6] -> move #2 away & back -> [1,3,4,5,6,2]
        let mut tie_idx = SpatialIndex::new();
        let empty_tags = TagSet::new();
        for g in 1..=6u32 {
            tie_idx.upsert(Guid(g), Vec3::new(5.0, 0.0, 0.0), &empty_tags);
        }
        tie_idx.find_entities(Vec3::ZERO, 10.0, &TagFilter::match_all(), &mut out);
        assert_eq!(out, (1..=6).map(Guid).collect::<Vec<_>>());

        // Move #2 to another cell (cell_size = 16 -> x=40) then back to (5,0,0)
        tie_idx.update_position(Guid(2), Vec3::new(40.0, 0.0, 0.0));
        tie_idx.update_position(Guid(2), Vec3::new(5.0, 0.0, 0.0));
        tie_idx.find_entities(Vec3::ZERO, 10.0, &TagFilter::match_all(), &mut out);
        assert_eq!(out, vec![Guid(1), Guid(3), Guid(4), Guid(5), Guid(6), Guid(2)]);

        // Remove #3, spawn #7 -> [1,4,5,6,2,7]
        tie_idx.remove(Guid(3));
        tie_idx.upsert(Guid(7), Vec3::new(5.0, 0.0, 0.0), &empty_tags);
        tie_idx.find_entities(Vec3::ZERO, 10.0, &TagFilter::match_all(), &mut out);
        assert_eq!(out, vec![Guid(1), Guid(4), Guid(5), Guid(6), Guid(2), Guid(7)]);

        // 4. Randomized 3D fuzz test: 100% identical ordered results vs exhaustive scan (incl. overflow tags >128!)
        let mut rng = DeterministicRng::seed_from_u64(0xCAFE_BABE_1234_5678);
        let mut f_interner = TagInterner::new();
        let tag_ids: Vec<dst_core::TagId> = (0..145)
            .map(|i| f_interner.intern(&format!("tag_{i}")))
            .collect();
        let mut f_idx = SpatialIndex::new();

        for g in 1..=400u32 {
            let x = (rng.next_f64() as f32 - 0.5) * 160.0;
            let y = (rng.next_f64() as f32 - 0.5) * 20.0;
            let z = (rng.next_f64() as f32 - 0.5) * 160.0;
            let mut ts = TagSet::new();
            for _ in 0..4 {
                let tid = tag_ids[(rng.next_u64() as usize) % tag_ids.len()];
                ts.insert(tid);
            }
            f_idx.upsert(Guid(g), Vec3::new(x, y, z), &ts);
        }
        // Apply random moves, tag updates, and removals
        for _ in 0..100 {
            let g = Guid(1 + (rng.next_u64() as u32 % 400));
            if rng.next_u64().is_multiple_of(5) {
                f_idx.remove(g);
            } else {
                let x = (rng.next_f64() as f32 - 0.5) * 160.0;
                let y = (rng.next_f64() as f32 - 0.5) * 20.0;
                let z = (rng.next_f64() as f32 - 0.5) * 160.0;
                f_idx.update_position(g, Vec3::new(x, y, z));
            }
        }

        let mut grid_out = Vec::new();
        let mut ref_out = Vec::new();
        let mut reg_out = Vec::new();
        for _ in 0..250 {
            let c = Vec3::new(
                (rng.next_f64() as f32 - 0.5) * 140.0,
                (rng.next_f64() as f32 - 0.5) * 12.0,
                (rng.next_f64() as f32 - 0.5) * 140.0,
            );
            let r = (rng.next_f64() as f32) * 35.0;
            let must = if rng.next_u64().is_multiple_of(3) {
                vec![tag_ids[(rng.next_u64() as usize) % tag_ids.len()]]
            } else {
                vec![]
            };
            let cant = if rng.next_u64().is_multiple_of(2) {
                vec![tag_ids[(rng.next_u64() as usize) % tag_ids.len()]]
            } else {
                vec![]
            };
            let oneof = if rng.next_u64().is_multiple_of(3) {
                vec![
                    tag_ids[(rng.next_u64() as usize) % tag_ids.len()],
                    tag_ids[(rng.next_u64() as usize) % tag_ids.len()],
                ]
            } else {
                vec![]
            };
            let flt = TagFilter::from_tag_ids(&must, &cant, &oneof);
            let handle = f_idx.register_filter(flt.clone());

            f_idx.find_entities(c, r, &flt, &mut grid_out);
            f_idx.find_entities_exhaustive_ref(c, r, &flt, &mut ref_out);
            f_idx.find_entities_registered(c, r, handle, &mut reg_out);
            let cnt = f_idx.count_entities(c, r, &flt);

            assert_eq!(grid_out, ref_out, "SpatialIndex mismatch vs exhaustive ref!");
            assert_eq!(reg_out, ref_out, "FindEntities_Registered mismatch!");
            assert_eq!(cnt, ref_out.len(), "CountEntities mismatch!");
        }

        // 5. find_first_with_tag, unregister_filter, update_tags same-tick, radius=0 & huge radius
        let mut s_int = TagInterner::new();
        let t_boss = s_int.intern("epic");
        let t_limbo = s_int.intern("INLIMBO");
        let mut s_idx = SpatialIndex::new();
        let mut ts1 = TagSet::new();
        ts1.insert(t_boss);
        s_idx.upsert(Guid(50), Vec3::new(100.0, 0.0, -50.0), &ts1);
        s_idx.upsert(Guid(51), Vec3::new(100.0, 0.0, -50.0), &ts1);
        assert_eq!(s_idx.find_first_with_tag(t_boss), Some(Guid(50)));
        assert_eq!(s_idx.find_first_with_tag(t_limbo), None);

        // Same-tick update_tags adds INLIMBO -> excluded immediately
        let mut ts1_limbo = ts1.clone();
        ts1_limbo.insert(t_limbo);
        s_idx.update_tags(Guid(50), &ts1_limbo);
        let flt_no_limbo = TagFilter::from_tag_ids(&[t_boss], &[t_limbo], &[]);
        let h_reg = s_idx.register_filter(flt_no_limbo.clone());
        s_idx.find_entities_registered(Vec3::new(100.0, 0.0, -50.0), 0.0, h_reg, &mut out);
        assert_eq!(out, vec![Guid(51)]);
        s_idx.unregister_filter(h_reg);
        s_idx.find_entities_registered(Vec3::new(100.0, 0.0, -50.0), 1e6, h_reg, &mut out);
        assert!(out.is_empty());
        assert_eq!(s_idx.count_entities(Vec3::ZERO, 1e6, &flt_no_limbo), 1);
    }

    fn run_constraints_trimesh_and_lifecycle_suite(p: &mut dyn PhysicsBackend) {
        let mut contacts = Vec::new();

        // 1. Multiple world tile wall layers + clearing layer
        let world_guid = Guid(900);
        p.set_world_tile_walls(
            world_guid,
            collision::LAND_OCEAN_LIMITS,
            &[TileWallSegment {
                ax: 75.0,
                az: -20.0,
                bx: 75.0,
                bz: 20.0,
                height: 64.0,
            }],
        );
        p.set_world_tile_walls(
            world_guid,
            collision::GROUND,
            &[TileWallSegment {
                ax: -75.0,
                az: -20.0,
                bx: -75.0,
                bz: 20.0,
                height: 64.0,
            }],
        );
        let w = spawn_character(p, 10, 75.0, 0.5, 1.0, Vec3::new(73.0, 0.0, 0.0));
        p.set_has_collision_callback(w, true);
        p.set_motor_vel(w, Vec3::new(6.0, 0.0, 0.0));
        let mut saw_world_cb = false;
        for _ in 0..20 {
            p.step(TICK_DT_F32, &mut contacts);
            if contacts.iter().any(|c| {
                (c.guid_a == Guid(10) && c.guid_b == world_guid)
                    || (c.guid_a == world_guid && c.guid_b == Guid(10))
            }) {
                saw_world_cb = true;
            }
        }
        assert!(
            (p.get_position(w).x - 74.5).abs() <= 0.03,
            "coast wall stop x={} (expected 74.5)",
            p.get_position(w).x
        );
        assert!(saw_world_cb, "expected world_guid contact event on coastline wall");
        // Clearing LAND_OCEAN_LIMITS lets character walk past x=75
        p.set_world_tile_walls(world_guid, collision::LAND_OCEAN_LIMITS, &[]);
        for _ in 0..10 {
            p.step(TICK_DT_F32, &mut contacts);
        }
        assert!(p.get_position(w).x > 75.5, "clearing wall should allow passage");
        p.remove_body(w);

        // 2. SetTriangleMesh vertical wall at x=5.0
        let mesh_b = p.create_body(Guid(20));
        p.set_mass(mesh_b, 0.0);
        p.set_collision_group(mesh_b, collision::OBSTACLES);
        p.set_collision_mask(mesh_b, collision::CHARACTERS);
        // Two triangles forming vertical quad along x=5.0, z in [-4, 4], y in [0, 4]
        let wall_tris: [f32; 18] = [
            5.0, 0.0, -4.0, 5.0, 0.0, 4.0, 5.0, 4.0, 4.0,
            5.0, 0.0, -4.0, 5.0, 4.0, 4.0, 5.0, 4.0, -4.0,
        ];
        p.set_triangle_mesh(mesh_b, &wall_tris);
        p.teleport(mesh_b, Vec3::ZERO);

        let runner = spawn_character(p, 21, 75.0, 0.5, 1.0, Vec3::new(3.0, 0.0, 0.0));
        p.set_motor_vel(runner, Vec3::new(6.0, 0.0, 0.0));
        for _ in 0..20 {
            p.step(TICK_DT_F32, &mut contacts);
        }
        assert!(
            (p.get_position(runner).x - 4.5).abs() <= 0.03,
            "trimesh wall stop x={} (expected 4.5)",
            p.get_position(runner).x
        );

        // 3. SetLocalCollisionMask bypasses obstacle temporarily, None restores it
        p.set_local_collision_mask(runner, Some(collision::WORLD));
        for _ in 0..15 {
            p.step(TICK_DT_F32, &mut contacts);
        }
        assert!(p.get_position(runner).x > 6.0, "local mask should bypass trimesh obstacle");
        p.set_local_collision_mask(runner, None);
        p.remove_body(mesh_b);
        p.remove_body(runner);

        // 4. SetCylinder obstacle (r=1.0, h=2.0) vs character capsule (r=0.5, h=1.0)
        let cyl = p.create_body(Guid(30));
        p.set_mass(cyl, 0.0);
        p.set_collision_group(cyl, collision::OBSTACLES);
        p.set_collision_mask(cyl, collision::CHARACTERS);
        p.set_cylinder(cyl, 1.0, 2.0);
        p.teleport(cyl, Vec3::new(20.0, 0.0, 0.0));
        assert!((p.get_radius(cyl) - 1.0).abs() < 1e-5);
        assert!((p.get_height(cyl) - 2.0).abs() < 1e-5);

        let c_walk = spawn_character(p, 31, 75.0, 0.5, 1.0, Vec3::new(17.0, 0.0, 0.0));
        p.set_motor_vel(c_walk, Vec3::new(6.0, 0.0, 0.0));
        for _ in 0..20 {
            p.step(TICK_DT_F32, &mut contacts);
        }
        let d_cyl = p.get_position(c_walk).dist_xz(Vec3::new(20.0, 0.0, 0.0));
        assert!(
            (d_cyl - 1.5).abs() <= 0.05,
            "cylinder stop dist={d_cyl} (expected ~1.50)"
        );

        // SetCollides(false) passes right through cylinder
        p.set_collides(cyl, false);
        for _ in 0..20 {
            p.step(TICK_DT_F32, &mut contacts);
        }
        assert!(p.get_position(c_walk).x > 21.0, "SetCollides(false) should disable collision");

        // SetActive(false) freezes body motion
        p.set_active(c_walk, false);
        assert!(!p.is_active(c_walk));
        let frozen_pos = p.get_position(c_walk);
        for _ in 0..5 {
            p.step(TICK_DT_F32, &mut contacts);
        }
        assert_eq!(p.get_position(c_walk), frozen_pos);
        p.remove_body(cyl);
        p.remove_body(c_walk);

        // 5. ConstrainTo rigid follow + safe removal + P2PConstrainTo
        let leader = spawn_character(p, 40, 75.0, 0.5, 1.0, Vec3::new(-20.0, 0.0, 0.0));
        let follower = spawn_character(p, 41, 1.0, 0.25, 0.5, Vec3::new(-25.0, 0.0, 0.0));
        p.set_collides(follower, false);
        p.constrain_to(follower, Some(leader));
        p.set_motor_vel(leader, Vec3::new(6.0, 0.0, 0.0));
        for _ in 0..5 {
            p.step(TICK_DT_F32, &mut contacts);
        }
        assert!(
            p.get_position(follower).dist_xz(p.get_position(leader)) < 0.25,
            "ConstrainTo must track leader: follower={:?} leader={:?}",
            p.get_position(follower),
            p.get_position(leader)
        );
        // Removing leader must cleanly detach constraint and reuse handle safely
        p.remove_body(leader);
        let reused = spawn_character(p, 42, 75.0, 0.5, 1.0, Vec3::new(50.0, 0.0, 50.0));
        let pos_before = p.get_position(follower);
        p.step(TICK_DT_F32, &mut contacts);
        assert!(
            p.get_position(follower).dist_xz(pos_before) < 0.1,
            "removed target constraint must not jump to reused handle!"
        );
        p.remove_body(follower);
        p.remove_body(reused);

        // P2PConstrainTo tethers dynamic anchor + satellite together
        let anchor = spawn_character(p, 50, 0.0, 0.5, 1.0, Vec3::new(0.0, 0.0, 30.0));
        let tether = spawn_character(p, 51, 10.0, 0.5, 1.0, Vec3::new(2.0, 0.0, 30.0));
        p.set_damping(tether, 0.0);
        p.p2p_constrain_to(tether, Some(anchor));
        p.set_p2p_pivots(tether, Vec3::new(-1.5, 0.0, 0.0), Vec3::ZERO);
        for _ in 0..10 {
            p.step(TICK_DT_F32, &mut contacts);
        }
        assert!(
            p.get_position(tether).dist_xz(Vec3::new(1.5, 0.0, 30.0)) < 0.35,
            "P2P tether pos={:?} expected near (1.5, 0, 30)",
            p.get_position(tether)
        );
        p.remove_body(anchor);
        p.remove_body(tether);

        // 6. SetMotorVelExternal without active motor: constant drift even with damping=0
        let wind_item = spawn_character(p, 60, 10.0, 0.5, 1.0, Vec3::new(0.0, 0.0, -30.0));
        p.set_damping(wind_item, 0.0);
        p.set_motor_vel_external(wind_item, Vec3::new(3.0, 0.0, 0.0));
        for _ in 0..10 {
            p.step(TICK_DT_F32, &mut contacts);
        }
        assert!(
            (p.get_velocity(wind_item).x - 3.0).abs() < 0.05,
            "external wind without motor must not accelerate infinitely: vx={}",
            p.get_velocity(wind_item).x
        );
        assert!(
            (p.get_position(wind_item).x - 1.0).abs() < 0.05,
            "10 ticks at 3 u/s should move 1.0u: x={}",
            p.get_position(wind_item).x
        );
    }

    #[test]
    fn fast_constraints_trimesh_and_lifecycle() {
        let mut fast = FastDstPhysics::default();
        run_constraints_trimesh_and_lifecycle_suite(&mut fast);
    }

    #[test]
    fn fast_broadphase_stress_and_determinism() {
        let mut base = FastDstPhysics::default();
        let mut rng = DeterministicRng::seed_from_u64(0x1337_BEEF_4242);
        let mut handles = Vec::new();
        // 40 static pillars + 60 dynamic moving characters (> BROADPHASE_THRESHOLD = 24)
        for i in 0..40u32 {
            let x = (rng.next_f64() as f32 - 0.5) * 40.0;
            let z = (rng.next_f64() as f32 - 0.5) * 40.0;
            spawn_pillar(&mut base, 1000 + i, 1.2, 2.0, Vec3::new(x, 0.0, z));
        }
        for i in 0..60u32 {
            let x = (rng.next_f64() as f32 - 0.5) * 35.0;
            let z = (rng.next_f64() as f32 - 0.5) * 35.0;
            let h = spawn_character(&mut base, 2000 + i, 75.0, 0.5, 1.0, Vec3::new(x, 0.0, z));
            base.set_has_collision_callback(h, true);
            base.set_rotation_rad(h, (rng.next_f64() as f32) * std::f32::consts::TAU);
            base.set_motor_vel(h, Vec3::new(6.0, 0.0, 0.0));
            handles.push(h);
        }

        let mut run_a = base.clone();
        let mut run_b = base.clone();
        let mut ca = Vec::new();
        let mut cb = Vec::new();
        for _ in 0..40 {
            run_a.step(TICK_DT_F32, &mut ca);
            run_b.step(TICK_DT_F32, &mut cb);
            assert_eq!(ca, cb, "broadphase contact stream must be bit-deterministic");
        }
        for &h in &handles {
            let pa = run_a.get_position(h);
            let pb = run_b.get_position(h);
            assert_eq!(pa.x.to_bits(), pb.x.to_bits());
            assert_eq!(pa.y.to_bits(), pb.y.to_bits());
            assert_eq!(pa.z.to_bits(), pb.z.to_bits());
            assert!(pa.x.is_finite() && pa.z.is_finite());
        }
    }

    #[cfg(feature = "bullet3")]
    #[test]
    fn bullet3_motor_and_damping_live_calibrated() {
        let mut bt = Bullet3Backend::default();
        run_motor_and_damping_suite(&mut bt);
    }

    #[cfg(feature = "bullet3")]
    #[test]
    fn bullet3_constraints_trimesh_and_lifecycle() {
        let mut bt = Bullet3Backend::default();
        run_constraints_trimesh_and_lifecycle_suite(&mut bt);
    }

    #[cfg(feature = "bullet3")]
    #[test]
    fn differential_parity_fast_vs_bullet3() {
        // 1. Free motion & damping = 0.9 decay parity
        let mut fast = FastDstPhysics::default();
        let mut bt = Bullet3Backend::default();
        let mut cf = Vec::new();
        let mut cb = Vec::new();

        let bf = spawn_character(&mut fast, 1, 75.0, 0.5, 1.0, Vec3::ZERO);
        let bb = spawn_character(&mut bt, 1, 75.0, 0.5, 1.0, Vec3::ZERO);
        fast.set_damping(bf, 0.9);
        bt.set_damping(bb, 0.9);
        fast.set_vel(bf, Vec3::new(6.0, 0.0, 0.0));
        bt.set_vel(bb, Vec3::new(6.0, 0.0, 0.0));
        for t in 0..15 {
            fast.step(TICK_DT_F32, &mut cf);
            bt.step(TICK_DT_F32, &mut cb);
            let pf = fast.get_position(bf);
            let pb = bt.get_position(bb);
            assert!(
                pf.dist(pb) <= 0.02,
                "tick {t} damping=0.9 pos mismatch: fast={pf:?} bullet={pb:?}"
            );
        }

        // 2. Airborne item launch + ground bounce parity (g=-40, ground e=0.5, f=1.0)
        // Airborne flight (ticks 0..16, before ground touch) matches to <= 0.02u;
        // post-bounce settling X & Y also agree cleanly (transient 1-substep impact dip in Bullet).
        let mut fast2 = FastDstPhysics::default();
        let mut bt2 = Bullet3Backend::default();
        let if_h = spawn_inventory_item(&mut fast2, 10, Vec3::new(0.0, 1.0, 0.0));
        let ib_h = spawn_inventory_item(&mut bt2, 10, Vec3::new(0.0, 1.0, 0.0));
        fast2.set_vel(if_h, Vec3::new(5.0, 10.0, 0.0));
        bt2.set_vel(ib_h, Vec3::new(5.0, 10.0, 0.0));
        let mut fast_bounced = false;
        let mut bt_bounced = false;
        let mut prev_vy_f = 10.0f32;
        let mut prev_vy_b = 10.0f32;
        for t in 0..40 {
            fast2.step(TICK_DT_F32, &mut cf);
            bt2.step(TICK_DT_F32, &mut cb);
            let pf = fast2.get_position(if_h);
            let pb = bt2.get_position(ib_h);
            if t < 16 {
                assert!(
                    pf.dist(pb) <= 0.02,
                    "tick {t} airborne arc mismatch: fast={pf:?} bullet={pb:?}"
                );
            }
            let vyf = fast2.get_velocity(if_h).y;
            let vyb = bt2.get_velocity(ib_h).y;
            if prev_vy_f < -5.0 && vyf > 1.0 {
                fast_bounced = true;
            }
            if prev_vy_b < -5.0 && vyb > 1.0 {
                bt_bounced = true;
            }
            prev_vy_f = vyf;
            prev_vy_b = vyb;
        }
        assert!(fast_bounced && bt_bounced, "both backends must bounce on Y=0 ground");
        let final_pf = fast2.get_position(if_h);
        let final_pb = bt2.get_position(ib_h);
        assert!(
            (final_pf.y - final_pb.y).abs() <= 0.02,
            "settled Y mismatch: fast={final_pf:?} bullet={final_pb:?}"
        );

        // 2b. Falling rock with damping=0.9 parity (g=-40, terminal vy ~ -16.92)
        let mut fast2b = FastDstPhysics::default();
        let mut bt2b = Bullet3Backend::default();
        let setup_rock = |p: &mut dyn PhysicsBackend| {
            let r = p.create_body(Guid(11));
            p.set_mass(r, 1.0);
            p.set_damping(r, 0.9);
            p.set_collision_group(r, collision::ITEMS);
            p.set_collision_mask(r, collision::GROUND);
            p.set_sphere(r, 0.5);
            p.teleport(r, Vec3::new(0.0, 35.0, 0.0));
            r
        };
        let rf = setup_rock(&mut fast2b);
        let rb = setup_rock(&mut bt2b);
        for t in 0..30 {
            fast2b.step(TICK_DT_F32, &mut cf);
            bt2b.step(TICK_DT_F32, &mut cb);
            let pf = fast2b.get_position(rf);
            let pb = bt2b.get_position(rb);
            assert!(
                (pf.y - pb.y).abs() <= 0.02,
                "tick {t} falling rock parity mismatch: fast={:.4} bullet={:.4}",
                pf.y,
                pb.y
            );
        }

        // 3. Wilson (r=0.5, h=1) vs pillar_ruins (r=2.35, h=2) 3D capsule tucking parity
        let mut fast3 = FastDstPhysics::default();
        let mut bt3 = Bullet3Backend::default();
        let wf = spawn_character(&mut fast3, 1, 75.0, 0.5, 1.0, Vec3::new(-4.0, 0.0, 0.0));
        let wb = spawn_character(&mut bt3, 1, 75.0, 0.5, 1.0, Vec3::new(-4.0, 0.0, 0.0));
        spawn_pillar(&mut fast3, 2, 2.35, 2.0, Vec3::ZERO);
        spawn_pillar(&mut bt3, 2, 2.35, 2.0, Vec3::ZERO);
        fast3.set_motor_vel(wf, Vec3::new(6.0, 0.0, 0.0));
        bt3.set_motor_vel(wb, Vec3::new(6.0, 0.0, 0.0));
        for _ in 0..25 {
            fast3.step(TICK_DT_F32, &mut cf);
            bt3.step(TICK_DT_F32, &mut cb);
        }
        let df = fast3.get_position(wf).dist_xz(Vec3::ZERO);
        let db = bt3.get_position(wb).dist_xz(Vec3::ZERO);
        assert!(
            (df - db).abs() <= 0.02,
            "Wilson-vs-pillar resting parity failed: fast={df:.4} bullet={db:.4}"
        );

        // 4. Ancient Guardian 17 u/s pillar charge parity (resting 4.10u & life=1 v^2 >= 42!)
        let mut fast4 = FastDstPhysics::default();
        let mut bt4 = Bullet3Backend::default();
        let setup_ag = |p: &mut dyn PhysicsBackend| {
            let ag = p.create_body(Guid(100));
            p.set_mass(ag, 1000.0);
            p.set_friction(ag, 0.0);
            p.set_damping(ag, 5.0);
            p.set_collision_group(ag, collision::GIANTS);
            p.set_collision_mask(
                ag,
                collision::WORLD | collision::OBSTACLES | collision::CHARACTERS | collision::GIANTS,
            );
            p.set_capsule(ag, 1.75, 4.0);
            p.set_has_collision_callback(ag, true);
            p.teleport(ag, Vec3::new(-10.0, 0.0, 0.0));
            p.set_motor_vel(ag, Vec3::new(17.0, 0.0, 0.0));
            spawn_pillar(p, 200, 2.35, 2.0, Vec3::ZERO);
            ag
        };
        let agf = setup_ag(&mut fast4);
        let agb = setup_ag(&mut bt4);

        let mut hit_tick_f = None;
        let mut hit_tick_b = None;
        let mut vsq_f = 0.0f32;
        let mut vsq_b = 0.0f32;
        for t in 0..25 {
            fast4.step(TICK_DT_F32, &mut cf);
            bt4.step(TICK_DT_F32, &mut cb);
            if hit_tick_f.is_none() {
                if let Some(ev) = cf.iter().find(|c| c.guid_a == Guid(100) && c.guid_b == Guid(200) && c.lifetime_in_frames == 1) {
                    hit_tick_f = Some(t);
                    vsq_f = ev.pre_vel_a.length_sq();
                }
            }
            if hit_tick_b.is_none() {
                if let Some(ev) = cb.iter().find(|c| c.guid_a == Guid(100) && c.guid_b == Guid(200) && c.lifetime_in_frames == 1) {
                    hit_tick_b = Some(t);
                    vsq_b = ev.pre_vel_a.length_sq();
                }
            }
        }
        assert_eq!(hit_tick_f, hit_tick_b, "AG impact tick mismatch: fast={hit_tick_f:?} bullet={hit_tick_b:?}");
        assert!(vsq_f >= 42.0 && vsq_b >= 42.0, "life=1 v^2 mismatch: fast={vsq_f} bullet={vsq_b}");
        let ag_df = fast4.get_position(agf).dist_xz(Vec3::ZERO);
        let ag_db = bt4.get_position(agb).dist_xz(Vec3::ZERO);
        assert!(
            (ag_df - ag_db).abs() <= 0.02 && (ag_df - 4.10).abs() <= 0.02,
            "AG resting parity failed: fast={ag_df:.4} bullet={ag_db:.4}"
        );

        // 5. Glancing slide around pillar (+1.5u Z offset, 6 u/s +X; live #17 §5.4)
        let mut fast5 = FastDstPhysics::default();
        let mut bt5 = Bullet3Backend::default();
        let gf = spawn_character(&mut fast5, 1, 75.0, 0.5, 1.0, Vec3::new(-4.0, 0.0, 1.5));
        let gb = spawn_character(&mut bt5, 1, 75.0, 0.5, 1.0, Vec3::new(-4.0, 0.0, 1.5));
        spawn_pillar(&mut fast5, 2, 2.35, 2.0, Vec3::ZERO);
        spawn_pillar(&mut bt5, 2, 2.35, 2.0, Vec3::ZERO);
        fast5.set_motor_vel(gf, Vec3::new(6.0, 0.0, 0.0));
        bt5.set_motor_vel(gb, Vec3::new(6.0, 0.0, 0.0));
        for _ in 0..35 {
            fast5.step(TICK_DT_F32, &mut cf);
            bt5.step(TICK_DT_F32, &mut cb);
        }
        let pgf = fast5.get_position(gf);
        let pgb = bt5.get_position(gb);
        assert!(pgf.z > 2.2 && pgb.z > 2.2, "both must slide smoothly in +Z: fast={pgf:?} bullet={pgb:?}");
        assert!(
            (pgf.dist_xz(Vec3::ZERO) - pgb.dist_xz(Vec3::ZERO)).abs() <= 0.05,
            "glancing slide radial parity mismatch: fast={pgf:?} bullet={pgb:?}"
        );

        // 6. Character-vs-character pushing & SetTempMass0 parity (live #17 §5.4)
        let mut fast6 = FastDstPhysics::default();
        let mut bt6 = Bullet3Backend::default();
        let pf_a = spawn_character(&mut fast6, 1, 75.0, 0.5, 1.0, Vec3::new(-2.0, 0.0, 0.0));
        let pf_b = spawn_character(&mut fast6, 2, 75.0, 0.5, 1.0, Vec3::ZERO);
        let pb_a = spawn_character(&mut bt6, 1, 75.0, 0.5, 1.0, Vec3::new(-2.0, 0.0, 0.0));
        let pb_b = spawn_character(&mut bt6, 2, 75.0, 0.5, 1.0, Vec3::ZERO);
        fast6.set_motor_vel(pf_a, Vec3::new(6.0, 0.0, 0.0));
        bt6.set_motor_vel(pb_a, Vec3::new(6.0, 0.0, 0.0));
        for _ in 0..25 {
            fast6.step(TICK_DT_F32, &mut cf);
            bt6.step(TICK_DT_F32, &mut cb);
        }
        // Both pushers shove target forward and maintain ~1.0u contact separation
        assert!(fast6.get_position(pf_b).x > 1.5 && bt6.get_position(pb_b).x > 1.5);
        assert!(
            (fast6.get_position(pf_a).dist_xz(fast6.get_position(pf_b)) - 1.0).abs() <= 0.05
                && (bt6.get_position(pb_a).dist_xz(bt6.get_position(pb_b)) - 1.0).abs() <= 0.05
        );
        // SetTempMass0(true) makes target immovable in both backends
        fast6.set_temp_mass0(pf_b, true);
        bt6.set_temp_mass0(pb_b, true);
        let lock_f = fast6.get_position(pf_b);
        let lock_b = bt6.get_position(pb_b);
        for _ in 0..10 {
            fast6.step(TICK_DT_F32, &mut cf);
            bt6.step(TICK_DT_F32, &mut cb);
        }
        assert_eq!(fast6.get_position(pf_b), lock_f);
        assert_eq!(bt6.get_position(pb_b), lock_b);

        // 7. Static world coastline tile wall parity (x = 75.0 -> stops at 74.50 ± 0.02)
        let mut fast7 = FastDstPhysics::default();
        let mut bt7 = Bullet3Backend::default();
        let wall_seg = [TileWallSegment {
            ax: 75.0,
            az: -20.0,
            bx: 75.0,
            bz: 20.0,
            height: 64.0,
        }];
        fast7.set_world_tile_walls(Guid(999), collision::LAND_OCEAN_LIMITS, &wall_seg);
        bt7.set_world_tile_walls(Guid(999), collision::LAND_OCEAN_LIMITS, &wall_seg);
        let cf7 = spawn_character(&mut fast7, 7, 75.0, 0.5, 1.0, Vec3::new(73.0, 0.0, 0.0));
        let cb7 = spawn_character(&mut bt7, 7, 75.0, 0.5, 1.0, Vec3::new(73.0, 0.0, 0.0));
        fast7.set_motor_vel(cf7, Vec3::new(6.0, 0.0, 0.0));
        bt7.set_motor_vel(cb7, Vec3::new(6.0, 0.0, 0.0));
        for _ in 0..20 {
            fast7.step(TICK_DT_F32, &mut cf);
            bt7.step(TICK_DT_F32, &mut cb);
        }
        let xf7 = fast7.get_position(cf7).x;
        let xb7 = bt7.get_position(cb7).x;
        assert!(
            (xf7 - 74.5).abs() <= 0.02 && (xb7 - 74.5).abs() <= 0.02 && (xf7 - xb7).abs() <= 0.02,
            "coast wall parity mismatch: fast={xf7:.4} bullet={xb7:.4}"
        );
    }

    #[cfg(feature = "bullet3")]
    #[test]
    fn bullet3_multithreaded_8t_stress_and_scaling() {
        use std::sync::{Arc, Barrier};
        use std::time::Instant;

        fn run_worker_scene(ticks: usize) -> (Vec3, Vec3, usize) {
            let mut bt = Bullet3Backend::default();
            let mut contacts = Vec::new();
            // AG + Wilson + 4 pillars + 4 coastline wall segments (mirrors AG Arena workload)
            let world_guid = Guid(999);
            bt.set_world_tile_walls(
                world_guid,
                collision::LAND_OCEAN_LIMITS,
                &[
                    TileWallSegment { ax: -20.0, az: -20.0, bx: 20.0, bz: -20.0, height: 16.0 },
                    TileWallSegment { ax: 20.0, az: -20.0, bx: 20.0, bz: 20.0, height: 16.0 },
                    TileWallSegment { ax: 20.0, az: 20.0, bx: -20.0, bz: 20.0, height: 16.0 },
                    TileWallSegment { ax: -20.0, az: 20.0, bx: -20.0, bz: -20.0, height: 16.0 },
                ],
            );
            spawn_pillar(&mut bt, 200, 2.35, 2.0, Vec3::ZERO);
            spawn_pillar(&mut bt, 201, 2.35, 2.0, Vec3::new(10.0, 0.0, 10.0));
            spawn_pillar(&mut bt, 202, 2.35, 2.0, Vec3::new(-10.0, 0.0, 10.0));
            spawn_pillar(&mut bt, 203, 2.35, 2.0, Vec3::new(10.0, 0.0, -10.0));

            let ag = bt.create_body(Guid(100));
            bt.set_mass(ag, 1000.0);
            bt.set_friction(ag, 0.0);
            bt.set_damping(ag, 5.0);
            bt.set_collision_group(ag, collision::GIANTS);
            bt.set_collision_mask(
                ag,
                collision::WORLD | collision::OBSTACLES | collision::CHARACTERS | collision::GIANTS,
            );
            bt.set_capsule(ag, 1.75, 4.0);
            bt.set_has_collision_callback(ag, true);
            bt.teleport(ag, Vec3::new(-10.0, 0.0, 0.0));

            let wilson = spawn_character(&mut bt, 1, 75.0, 0.5, 1.0, Vec3::new(-4.0, 0.0, 1.5));
            bt.set_has_collision_callback(wilson, true);
            bt.set_motor_vel(ag, Vec3::new(17.0, 0.0, 0.0));
            bt.set_motor_vel(wilson, Vec3::new(6.0, 0.0, 0.0));

            let mut total_contacts = 0usize;
            for t in 0..ticks {
                if t % 60 == 30 {
                    bt.teleport(ag, Vec3::new(-10.0, 0.0, 0.0));
                    bt.teleport(wilson, Vec3::new(-4.0, 0.0, 1.5));
                }
                bt.step(TICK_DT_F32, &mut contacts);
                total_contacts += contacts.len();
            }
            (bt.get_position(ag), bt.get_position(wilson), total_contacts)
        }

        let ticks_per_thread = 1200;
        // 1T baseline
        let t0 = Instant::now();
        let ref_res = run_worker_scene(ticks_per_thread);
        let dt_1t = t0.elapsed().as_secs_f64();
        let rt_1t = (ticks_per_thread as f64 / 30.0) / dt_1t;

        // 8T parallel independent Bullet3Backend worlds
        let threads = 8usize;
        let barrier = Arc::new(Barrier::new(threads));
        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            let b = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                b.wait();
                let ts = Instant::now();
                let res = run_worker_scene(ticks_per_thread);
                (ts.elapsed().as_secs_f64(), res)
            }));
        }
        let mut max_dt_8t = 0.0f64;
        for h in handles {
            let (dt, res) = h.join().expect("Bullet3 worker panicked");
            max_dt_8t = max_dt_8t.max(dt);
            assert_eq!(
                res.0.x.to_bits(),
                ref_res.0.x.to_bits(),
                "8T AG position diverged from 1T baseline!"
            );
            assert_eq!(
                res.1.x.to_bits(),
                ref_res.1.x.to_bits(),
                "8T Wilson position diverged from 1T baseline!"
            );
            assert_eq!(res.2, ref_res.2, "8T contact count diverged from 1T baseline!");
        }
        let rt_8t = ((threads * ticks_per_thread) as f64 / 30.0) / max_dt_8t;
        let speedup = rt_8t / rt_1t;
        eprintln!(
            "Bullet3 pure scaling: 1T={:.1}x RT ({:.2} ms) | 8T={:.1}x RT ({:.2} ms) | speedup={:.2}x",
            rt_1t,
            dt_1t * 1e3,
            rt_8t,
            max_dt_8t * 1e3,
            speedup
        );
        let hw = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        let min_speedup = if hw >= 8 {
            3.0
        } else if hw >= 4 {
            2.0
        } else {
            1.0
        };
        assert!(
            speedup >= min_speedup,
            "expected strong multi-core Bullet3 scaling (>={min_speedup:.1}x on {hw} hw threads), got {speedup:.2}x (1T={rt_1t:.1}x RT, 8T={rt_8t:.1}x RT)"
        );
    }

    // --- Round 1 Codex Review Regression Tests (F-001, F-026..F-029) ---

    fn run_ground_eligibility_suite(p: &mut dyn PhysicsBackend, label: &str) {
        let mut contacts = Vec::new();
        let spawn_ball = |p: &mut dyn PhysicsBackend, guid: u32, group: u32, mask: u32| {
            let b = p.create_body(Guid(guid));
            p.set_mass(b, 1.0);
            p.set_damping(b, 0.0);
            p.set_restitution(b, 0.0);
            p.set_collision_group(b, group);
            p.set_collision_mask(b, mask);
            p.set_sphere(b, 0.5);
            p.teleport(b, Vec3::new(guid as f32 * 5.0, 0.5, 0.0));
            b
        };

        // A. collides == false with GROUND mask -> must fall through Y = 0
        let b_no_col = spawn_ball(p, 1, collision::ITEMS, collision::GROUND);
        p.set_collides(b_no_col, false);

        // B. zero collision group with GROUND mask -> must fall through Y = 0
        let b_zero_grp = spawn_ball(p, 2, 0, collision::GROUND);

        // C. local_collision_mask excludes GROUND -> must fall through Y = 0
        let b_local_off = spawn_ball(p, 3, collision::ITEMS, collision::GROUND);
        p.set_local_collision_mask(b_local_off, Some(collision::OBSTACLES));

        // D. base mask = 0, local_collision_mask enables GROUND -> must land on Y = 0
        let b_local_on = spawn_ball(p, 4, collision::ITEMS, 0);
        p.set_local_collision_mask(b_local_on, Some(collision::GROUND));

        for _ in 0..20 {
            p.step(TICK_DT_F32, &mut contacts);
        }
        assert!(
            p.get_position(b_no_col).y < -2.0,
            "{label}: collides=false should fall through ground, y={}",
            p.get_position(b_no_col).y
        );
        assert!(
            p.get_position(b_zero_grp).y < -2.0,
            "{label}: group=0 should fall through ground, y={}",
            p.get_position(b_zero_grp).y
        );
        assert!(
            p.get_position(b_local_off).y < -2.0,
            "{label}: local mask without GROUND should fall through ground, y={}",
            p.get_position(b_local_off).y
        );
        assert!(
            p.get_position(b_local_on).y.abs() <= 0.05,
            "{label}: local mask with GROUND should rest on ground, y={}",
            p.get_position(b_local_on).y
        );
    }

    fn run_tangent_and_three_body_contact_suite(p: &mut dyn PhysicsBackend, label: &str) {
        let mut contacts = Vec::new();

        // A. Exact tangency (d == r_sum == 1.0) must emit life=1 then persistent life>=2
        let t_a = spawn_character(p, 10, 75.0, 0.5, 1.0, Vec3::new(-1.0, 0.0, 0.0));
        let t_b = spawn_character(p, 11, 0.0, 0.5, 1.0, Vec3::new(0.0, 0.0, 0.0));
        p.set_has_collision_callback(t_a, true);
        p.set_has_collision_callback(t_b, true);
        let mut saw_life1 = false;
        let mut saw_life2 = false;
        for _ in 0..3 {
            p.step(TICK_DT_F32, &mut contacts);
            for c in &contacts {
                if c.guid_a == Guid(10) && c.guid_b == Guid(11) {
                    if c.lifetime_in_frames == 1 {
                        saw_life1 = true;
                    } else if c.lifetime_in_frames >= 2 {
                        saw_life2 = true;
                    }
                }
            }
        }
        assert!(saw_life1 && saw_life2, "{label}: exact tangency failed (life1={saw_life1}, life2={saw_life2})");
        p.remove_body(t_a);
        p.remove_body(t_b);

        // B. 3-body chain (C static handle<B<A): (C,B) runs before (B,A) in pass 0;
        //    A pushes B into C -> (B,C) must still emit a callback on the impact tick!
        let c_wall = spawn_character(p, 1, 0.0, 0.5, 1.0, Vec3::new(0.0, 0.0, 20.0));
        let b_mid = spawn_character(p, 2, 75.0, 0.5, 1.0, Vec3::new(-1.02, 0.0, 20.0));
        let a_push = spawn_character(p, 3, 75.0, 0.5, 1.0, Vec3::new(-2.05, 0.0, 20.0));
        p.set_has_collision_callback(c_wall, true);
        p.set_has_collision_callback(b_mid, true);
        p.set_has_collision_callback(a_push, true);
        p.set_motor_vel(a_push, Vec3::new(12.0, 0.0, 0.0));

        let mut saw_ab = false;
        let mut saw_bc = false;
        for _ in 0..6 {
            p.step(TICK_DT_F32, &mut contacts);
            for c in &contacts {
                if c.guid_a == Guid(2) && c.guid_b == Guid(3) {
                    saw_ab = true;
                }
                if c.guid_a == Guid(1) && c.guid_b == Guid(2) {
                    saw_bc = true;
                }
            }
        }
        assert!(
            saw_ab && saw_bc,
            "{label}: 3-body chain must emit both (A,B) and (B,C) callbacks (ab={saw_ab}, bc={saw_bc})"
        );
    }

    fn run_translated_trimesh_vertical_suite(p: &mut dyn PhysicsBackend, label: &str) {
        let mut contacts = Vec::new();
        // Vertical wall quad in local y in [0, 4], along x = 5.0, z in [-4, 4]
        let wall_tris: [f32; 18] = [
            5.0, 0.0, -4.0, 5.0, 0.0, 4.0, 5.0, 4.0, 4.0,
            5.0, 0.0, -4.0, 5.0, 4.0, 4.0, 5.0, 4.0, -4.0,
        ];

        // 1. Elevated wall at m_pos.y = +5.0 (world y in [5, 9])
        let m_hi = p.create_body(Guid(70));
        p.set_mass(m_hi, 0.0);
        p.set_collision_group(m_hi, collision::OBSTACLES);
        p.set_collision_mask(m_hi, collision::CHARACTERS);
        p.set_triangle_mesh(m_hi, &wall_tris);
        p.teleport(m_hi, Vec3::new(0.0, 5.0, 0.0));

        // Character at y = 0.0 (span [0, 2]) must pass underneath [5, 9]
        let under = spawn_character(p, 71, 75.0, 0.5, 1.0, Vec3::new(3.0, 0.0, 0.0));
        p.set_motor_vel(under, Vec3::new(6.0, 0.0, 0.0));
        // Character at y = 6.0 (span [6, 8]) must collide with [5, 9] and stop at x = 4.5
        let at_hi = spawn_character(p, 72, 75.0, 0.5, 1.0, Vec3::new(3.0, 6.0, 1.0));
        p.set_collision_mask(at_hi, collision::OBSTACLES);
        p.set_motor_vel(at_hi, Vec3::new(6.0, 1e-5, 0.0));

        for _ in 0..20 {
            p.step(TICK_DT_F32, &mut contacts);
        }
        assert!(
            p.get_position(under).x > 6.0,
            "{label}: char under elevated trimesh should pass, x={}",
            p.get_position(under).x
        );
        assert!(
            (p.get_position(at_hi).x - 4.5).abs() <= 0.04,
            "{label}: char at elevated trimesh height should stop at 4.5, x={}",
            p.get_position(at_hi).x
        );
        p.remove_body(m_hi);
        p.remove_body(under);
        p.remove_body(at_hi);

        // 2. Negatively translated wall at m_pos.y = -10.0 (world y in [-10, -6])
        let m_lo = p.create_body(Guid(73));
        p.set_mass(m_lo, 0.0);
        p.set_collision_group(m_lo, collision::OBSTACLES);
        p.set_collision_mask(m_lo, collision::CHARACTERS);
        p.set_triangle_mesh(m_lo, &wall_tris);
        p.teleport(m_lo, Vec3::new(0.0, -10.0, 0.0));

        // Character at y = 0.0 (span [0, 2]) must pass above [-10, -6]
        let above = spawn_character(p, 74, 75.0, 0.5, 1.0, Vec3::new(3.0, 0.0, 0.0));
        p.set_motor_vel(above, Vec3::new(6.0, 0.0, 0.0));
        // Character at y = -8.0 (span [-8, -6]) must collide with [-10, -6] and stop at x = 4.5
        let at_lo = spawn_character(p, 75, 75.0, 0.5, 1.0, Vec3::new(3.0, -8.0, 1.0));
        p.set_collision_mask(at_lo, collision::OBSTACLES);
        p.set_motor_vel(at_lo, Vec3::new(6.0, 1e-5, 0.0));

        for _ in 0..20 {
            p.step(TICK_DT_F32, &mut contacts);
        }
        assert!(
            p.get_position(above).x > 6.0,
            "{label}: char above negative trimesh should pass, x={}",
            p.get_position(above).x
        );
        assert!(
            (p.get_position(at_lo).x - 4.5).abs() <= 0.04,
            "{label}: char at negative trimesh height should stop at 4.5, x={}",
            p.get_position(at_lo).x
        );
    }

    #[test]
    fn fast_f026_f027_f028_f029_regressions() {
        // F-026: ground collision eligibility
        let mut p1 = FastDstPhysics::default();
        run_ground_eligibility_suite(&mut p1, "FastDst");

        // F-027: tangent, persistent, and 3-body later-pass contacts
        let mut p2 = FastDstPhysics::default();
        run_tangent_and_three_body_contact_suite(&mut p2, "FastDst");

        // F-028: translated triangle mesh vertical bounds
        let mut p3 = FastDstPhysics::default();
        run_translated_trimesh_vertical_suite(&mut p3, "FastDst");

        // F-029: triangle mesh validation & reclamation across replacements/removals
        let mut p4 = FastDstPhysics::default();
        let wall_tris: [f32; 18] = [
            5.0, 0.0, -4.0, 5.0, 0.0, 4.0, 5.0, 4.0, 4.0,
            5.0, 0.0, -4.0, 5.0, 4.0, 4.0, 5.0, 4.0, -4.0,
        ];
        // Invalid handle allocates nothing
        p4.set_triangle_mesh(BodyHandle(999), &wall_tris);
        assert_eq!(p4.live_mesh_count(), 0);
        assert_eq!(p4.mesh_slot_capacity(), 0);

        // Repeated replace on single body reuses the single slot
        let b = p4.create_body(Guid(1));
        for _ in 0..200 {
            p4.set_triangle_mesh(b, &wall_tris);
        }
        assert_eq!(p4.live_mesh_count(), 1);
        assert_eq!(p4.mesh_slot_capacity(), 1);

        // Replacing shape with capsule/cylinder/sphere reclaims mesh
        p4.set_capsule(b, 0.5, 1.0);
        assert_eq!(p4.live_mesh_count(), 0);
        p4.set_triangle_mesh(b, &wall_tris);
        assert_eq!(p4.live_mesh_count(), 1);
        p4.set_cylinder(b, 0.5, 1.0);
        assert_eq!(p4.live_mesh_count(), 0);
        p4.set_triangle_mesh(b, &wall_tris);
        p4.set_sphere(b, 0.5);
        assert_eq!(p4.live_mesh_count(), 0);

        // Removing body reclaims mesh and dead handle rejects subsequent set_triangle_mesh
        p4.set_triangle_mesh(b, &wall_tris);
        assert_eq!(p4.live_mesh_count(), 1);
        p4.remove_body(b);
        assert_eq!(p4.live_mesh_count(), 0);
        p4.set_triangle_mesh(b, &wall_tris);
        assert_eq!(p4.live_mesh_count(), 0);

        // Repeated spawn + remove stays strictly O(1) slots
        for i in 0..200u32 {
            let h = p4.create_body(Guid(100 + i));
            p4.set_triangle_mesh(h, &wall_tris);
            p4.remove_body(h);
        }
        assert_eq!(p4.live_mesh_count(), 0);
        assert!(
            p4.mesh_slot_capacity() <= 2,
            "mesh arena leaked: capacity={}",
            p4.mesh_slot_capacity()
        );
    }

    #[cfg(feature = "bullet3")]
    #[test]
    fn bullet3_f001_f026_f027_f028_parity_and_concurrent_construction() {
        use std::sync::{Arc, Barrier};

        // F-026, F-027, F-028 parity on Bullet3Backend
        let mut b1 = Bullet3Backend::default();
        run_ground_eligibility_suite(&mut b1, "Bullet3");

        let mut b2 = Bullet3Backend::default();
        run_tangent_and_three_body_contact_suite(&mut b2, "Bullet3");

        let mut b3 = Bullet3Backend::default();
        run_translated_trimesh_vertical_suite(&mut b3, "Bullet3");

        // F-001: 8 threads concurrently constructing & destroying Bullet3 worlds + rigid bodies
        // (exercises atomic btRigidBody::uniqueId & thread-safe btCpuFeatureUtility::getCpuFeatures)
        let threads = 8usize;
        let barrier = Arc::new(Barrier::new(threads));
        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            let bar = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                bar.wait();
                let mut contacts = Vec::new();
                let mut final_x = 0.0f32;
                for w_idx in 0..25u32 {
                    let mut bt = Bullet3Backend::default();
                    let mut last = BodyHandle(0);
                    for i in 0..12u32 {
                        let bh = spawn_character(
                            &mut bt,
                            w_idx * 100 + i + 1,
                            75.0,
                            0.5,
                            1.0,
                            Vec3::new((i as f32) * 3.0, 0.0, 0.0),
                        );
                        bt.set_motor_vel(bh, Vec3::new(6.0, 0.0, 0.0));
                        last = bh;
                    }
                    bt.step(TICK_DT_F32, &mut contacts);
                    final_x = bt.get_position(last).x;
                }
                final_x
            }));
        }
        let expected = 11.0 * 3.0 + 0.2;
        for h in handles {
            let x = h.join().expect("concurrent Bullet3 construction panicked");
            assert!((x - expected).abs() < 1e-3, "x={x} expected={expected}");
        }
    }

    // --- Round 2 Codex Review Regression Tests (F-027 reopened, F-056) ---

    fn run_f027_broadphase_chain_and_vertical_tangency_suite(
        p: &mut dyn PhysicsBackend,
        label: &str,
        chain_ticks: usize,
    ) {
        let mut contacts = Vec::new();

        // 1. >24-body broadphase cross-cell 2nd-pass chain (exact F-027 counterexample):
        //    22 distant fillers + static A(7.25) + dynamic B(7.3) + static C(8.7), all r=0.5.
        //    Before pass 0, B is strictly in grid cell 0 ([6.7, 7.9]) and C is strictly in
        //    cell 1 ([8.1, 9.3]). On FastDst (100% positional projection), pass 0 pushes B
        //    across x=8.0 into C -> pass 1 MUST emit (B, C) within a single substep!
        //    On Bullet3 (ERP=0.2/substep), B reaches C across a few ticks.
        for i in 0..22u32 {
            spawn_pillar(p, 500 + i, 0.5, 1.0, Vec3::new(100.0 + (i as f32) * 20.0, 0.0, 100.0));
        }
        let a_stat = spawn_character(p, 1, 0.0, 0.5, 1.0, Vec3::new(7.25, 0.0, 0.0));
        let b_dyn = spawn_character(p, 2, 75.0, 0.5, 1.0, Vec3::new(7.3, 0.0, 0.0));
        let c_stat = spawn_character(p, 3, 0.0, 0.5, 1.0, Vec3::new(8.7, 0.0, 0.0));
        p.set_has_collision_callback(a_stat, true);
        p.set_has_collision_callback(b_dyn, true);
        p.set_has_collision_callback(c_stat, true);

        let mut pairs = std::collections::BTreeSet::new();
        for _ in 0..chain_ticks {
            p.step(TICK_DT_F32, &mut contacts);
            for c in &contacts {
                pairs.insert((c.guid_a, c.guid_b));
            }
        }
        let expected_pairs: std::collections::BTreeSet<(Guid, Guid)> =
            [(Guid(1), Guid(2)), (Guid(2), Guid(3))].into_iter().collect();
        assert_eq!(
            pairs, expected_pairs,
            "{label}: >24-body 2nd-pass chain callback set mismatch"
        );
        p.remove_body(a_stat);
        p.remove_body(b_dyn);
        p.remove_body(c_stat);

        // 2. Exact vertical tangency across all primitive combinations (zero horizontal shove):
        let spawn_stacked = |p: &mut dyn PhysicsBackend, guid: u32, mass: f32, pos: Vec3| {
            let h = p.create_body(Guid(guid));
            p.set_mass(h, mass);
            p.set_damping(h, 5.0);
            p.set_collision_group(h, collision::CHARACTERS);
            p.set_collision_mask(h, collision::CHARACTERS | collision::OBSTACLES);
            p.set_has_collision_callback(h, true);
            p.teleport(h, pos);
            h
        };

        // 2a. Capsule(r=0.5, h=1.0) on Capsule(r=0.5, h=1.0) at y=0 and y=2.0 (exact pole tangency)
        let cap_lo = spawn_stacked(p, 10, 0.0, Vec3::new(0.0, 0.0, -30.0));
        p.set_capsule(cap_lo, 0.5, 1.0);
        let cap_hi = spawn_stacked(p, 11, 75.0, Vec3::new(0.0, 2.0, -30.0));
        p.set_capsule(cap_hi, 0.5, 1.0);

        // 2b. Sphere(r=0.5) on Sphere(r=0.5) at y=0 and y=1.0
        let sph_lo = spawn_stacked(p, 12, 0.0, Vec3::new(10.0, 0.0, -30.0));
        p.set_sphere(sph_lo, 0.5);
        let sph_hi = spawn_stacked(p, 13, 10.0, Vec3::new(10.0, 1.0, -30.0));
        p.set_sphere(sph_hi, 0.5);

        // 2c. Sphere(r=0.5) on Cylinder(r=1.0, h=2.0) at y=0 and y=2.0
        let cyl_lo = spawn_stacked(p, 14, 0.0, Vec3::new(20.0, 0.0, -30.0));
        p.set_cylinder(cyl_lo, 1.0, 2.0);
        let sph_on_cyl = spawn_stacked(p, 15, 10.0, Vec3::new(20.0, 2.0, -30.0));
        p.set_sphere(sph_on_cyl, 0.5);

        // 2d. Cylinder(r=1.0, h=2.0) on Cylinder(r=1.0, h=2.0) at y=0 and y=2.0
        let c2_lo = spawn_stacked(p, 16, 0.0, Vec3::new(30.0, 0.0, -30.0));
        p.set_cylinder(c2_lo, 1.0, 2.0);
        let c2_hi = spawn_stacked(p, 17, 10.0, Vec3::new(30.0, 2.0, -30.0));
        p.set_cylinder(c2_hi, 1.0, 2.0);

        p.step(TICK_DT_F32, &mut contacts);
        let v_pairs: std::collections::BTreeSet<(Guid, Guid)> =
            contacts.iter().map(|c| (c.guid_a, c.guid_b)).collect();
        let expected_v: std::collections::BTreeSet<(Guid, Guid)> = [
            (Guid(10), Guid(11)),
            (Guid(12), Guid(13)),
            (Guid(14), Guid(15)),
            (Guid(16), Guid(17)),
        ]
        .into_iter()
        .collect();
        assert_eq!(
            v_pairs, expected_v,
            "{label}: exact vertical tangency callback set mismatch"
        );
        // None of the vertically stacked dynamic bodies should be shoved sideways
        assert!(p.get_position(cap_hi).x.abs() < 1e-4, "{label}: cap_hi shoved in X");
        assert!((p.get_position(sph_hi).x - 10.0).abs() < 1e-4, "{label}: sph_hi shoved in X");
        assert!((p.get_position(sph_on_cyl).x - 20.0).abs() < 1e-4, "{label}: sph_on_cyl shoved in X");
        assert!((p.get_position(c2_hi).x - 30.0).abs() < 1e-4, "{label}: c2_hi shoved in X");
    }

    fn run_f056_trimesh_height_and_nonzero_min_y_suite(p: &mut dyn PhysicsBackend, label: &str) {
        let mut contacts = Vec::new();
        // Mesh with local Y strictly in [5.0, 9.0] -> height MUST be 4.0 (max_y - min_y)
        let elevated_local_tris: [f32; 18] = [
            5.0, 5.0, -4.0, 5.0, 5.0, 4.0, 5.0, 9.0, 4.0,
            5.0, 5.0, -4.0, 5.0, 9.0, 4.0, 5.0, 9.0, -4.0,
        ];
        // Mesh with local Y strictly in [-6.0, -2.0] -> height MUST be 4.0 (max_y - min_y)
        let negative_local_tris: [f32; 18] = [
            5.0, -6.0, -4.0, 5.0, -6.0, 4.0, 5.0, -2.0, 4.0,
            5.0, -6.0, -4.0, 5.0, -2.0, 4.0, 5.0, -2.0, -4.0,
        ];

        let m = p.create_body(Guid(80));
        p.set_mass(m, 0.0);
        p.set_collision_group(m, collision::OBSTACLES);
        p.set_collision_mask(m, collision::CHARACTERS);
        p.set_triangle_mesh(m, &elevated_local_tris);
        assert!(
            (p.get_height(m) - 4.0).abs() < 1e-5,
            "{label}: [5,9] mesh height={} expected 4.0",
            p.get_height(m)
        );
        let r_expected = (5.0f32 * 5.0 + 4.0 * 4.0).sqrt();
        assert!(
            (p.get_radius(m) - r_expected).abs() < 1e-4,
            "{label}: [5,9] mesh radius={} expected {r_expected}",
            p.get_radius(m)
        );

        // Collision at m_pos = (0, 0, 0): local [5, 9] blocks y=6 and lets y=0 pass underneath
        p.teleport(m, Vec3::ZERO);
        let c_lo = spawn_character(p, 81, 75.0, 0.5, 1.0, Vec3::new(3.0, 0.0, 0.0));
        p.set_motor_vel(c_lo, Vec3::new(6.0, 0.0, 0.0));
        let c_hi = spawn_character(p, 82, 75.0, 0.5, 1.0, Vec3::new(3.0, 6.0, 1.0));
        p.set_collision_mask(c_hi, collision::OBSTACLES);
        p.set_motor_vel(c_hi, Vec3::new(6.0, 1e-5, 0.0));
        for _ in 0..20 {
            p.step(TICK_DT_F32, &mut contacts);
        }
        assert!(p.get_position(c_lo).x > 6.0, "{label}: y=0 must pass under [5,9] mesh");
        assert!(
            (p.get_position(c_hi).x - 4.5).abs() <= 0.04,
            "{label}: y=6 must hit [5,9] mesh at x=4.5, got {}",
            p.get_position(c_hi).x
        );

        // Translate [5, 9] mesh down by -5.0 -> world Y [0, 4]: now y=0 MUST collide!
        p.teleport(m, Vec3::new(0.0, -5.0, 0.0));
        p.teleport(c_lo, Vec3::new(3.0, 0.0, 0.0));
        p.teleport(c_hi, Vec3::new(3.0, 6.0, 1.0));
        for _ in 0..20 {
            p.step(TICK_DT_F32, &mut contacts);
        }
        assert!(
            (p.get_position(c_lo).x - 4.5).abs() <= 0.04,
            "{label}: y=0 must hit [5,9]-5=[0,4] mesh at x=4.5, got {}",
            p.get_position(c_lo).x
        );
        assert!(p.get_position(c_hi).x > 6.0, "{label}: y=6 must pass over [5,9]-5=[0,4] mesh");

        // Negative local Y [-6, -2] -> height 4.0; empty mesh -> height 0.0, radius 0.0
        p.set_triangle_mesh(m, &negative_local_tris);
        assert!(
            (p.get_height(m) - 4.0).abs() < 1e-5,
            "{label}: [-6,-2] mesh height={} expected 4.0",
            p.get_height(m)
        );
        p.set_triangle_mesh(m, &[]);
        assert_eq!(p.get_height(m), 0.0, "{label}: empty mesh height must be 0");
        assert_eq!(p.get_radius(m), 0.0, "{label}: empty mesh radius must be 0");
    }

    #[test]
    fn fast_f027_and_f056_round2_regressions() {
        // Explicit 1-substep test verifying pass-1 broadphase refresh emits BOTH (1,2) & (2,3)
        let mut single = FastDstPhysics::new(PhysicsCalibration {
            substeps_per_tick: 1,
            ..PhysicsCalibration::default()
        });
        run_f027_broadphase_chain_and_vertical_tangency_suite(&mut single, "FastDst-1sub", 1);

        let mut p1 = FastDstPhysics::default();
        run_f027_broadphase_chain_and_vertical_tangency_suite(&mut p1, "FastDst", 1);
        let mut p2 = FastDstPhysics::default();
        run_f056_trimesh_height_and_nonzero_min_y_suite(&mut p2, "FastDst");
    }

    #[cfg(feature = "bullet3")]
    #[test]
    fn bullet3_f027_and_f056_round2_differential_parity() {
        let mut b1 = Bullet3Backend::default();
        run_f027_broadphase_chain_and_vertical_tangency_suite(&mut b1, "Bullet3", 5);
        let mut b2 = Bullet3Backend::default();
        run_f056_trimesh_height_and_nonzero_min_y_suite(&mut b2, "Bullet3");
    }

    // --- Round 3 Codex Review Regression Tests (F-027 final-pass/rounding, F-064 contact coords) ---

    fn run_f027_rounding_and_f064_surface_coords_suite(p: &mut dyn PhysicsBackend, label: &str) {
        let mut contacts = Vec::new();
        let setup_body = |p: &mut dyn PhysicsBackend, guid: u32, mass: f32, pos: Vec3| {
            let h = p.create_body(Guid(guid));
            p.set_mass(h, mass);
            p.set_damping(h, 5.0);
            p.set_collision_group(h, collision::CHARACTERS);
            p.set_collision_mask(h, collision::CHARACTERS | collision::OBSTACLES);
            p.set_has_collision_callback(h, true);
            p.teleport(h, pos);
            h
        };

        // 1. Exact F-027 float-rounding repro + F-064 off-axis cylinder surface contact:
        //    r=0.3 sphere at (0.4, 2.0, 0.0) resting on r=1.0, h=2.0 cylinder at (0.0, 0.0, 0.0).
        //    2.3_f32 - 2.0_f32 = 0.29999995_f32 < 0.3_f32 -> MUST NOT shove horizontally,
        //    and BOTH pos_a and pos_b MUST report shared surface point (0.4, 2.0, 0.0)!
        let cyl = setup_body(p, 10, 0.0, Vec3::new(0.0, 0.0, 0.0));
        p.set_cylinder(cyl, 1.0, 2.0);
        let sph = setup_body(p, 11, 10.0, Vec3::new(0.4, 2.0, 0.0));
        p.set_sphere(sph, 0.3);

        // 2. Exact F-064 unequal-radii sphere vertical tangency repro:
        //    r=1.0 sphere at base y=0 (center y=1) + r=0.5 sphere at base y=2.0 (center y=2.5)
        //    touching at exact surface Y=2.0 (NOT core-midpoint Y=1.75!).
        let big_s = setup_body(p, 20, 0.0, Vec3::new(20.0, 0.0, 0.0));
        p.set_sphere(big_s, 1.0);
        let small_s = setup_body(p, 21, 10.0, Vec3::new(20.0, 2.0, 0.0));
        p.set_sphere(small_s, 0.5);

        // 3. Off-axis stacked cylinders: r=0.5, h=1.0 at (40.4, 2.0, 0.0) on r=1.0, h=2.0 at (40.0, 0.0, 0.0)
        let cyl_b = setup_body(p, 30, 0.0, Vec3::new(40.0, 0.0, 0.0));
        p.set_cylinder(cyl_b, 1.0, 2.0);
        let cyl_t = setup_body(p, 31, 10.0, Vec3::new(40.4, 2.0, 0.0));
        p.set_cylinder(cyl_t, 0.5, 1.0);

        p.step(TICK_DT_F32, &mut contacts);

        // Zero bogus horizontal shove on all 3 vertical-tangency pairs
        assert!(
            (p.get_position(sph).x - 0.4).abs() < 1e-3 && p.get_position(sph).z.abs() < 1e-3,
            "{label}: r=0.3 sphere on y=2 cylinder was horizontally shoved: {:?}",
            p.get_position(sph)
        );
        assert!(
            (p.get_position(small_s).x - 20.0).abs() < 1e-3,
            "{label}: unequal stacked sphere shoved: {:?}",
            p.get_position(small_s)
        );
        assert!(
            (p.get_position(cyl_t).x - 40.4).abs() < 1e-3,
            "{label}: off-axis stacked cylinder shoved: {:?}",
            p.get_position(cyl_t)
        );

        // Verify F-064 exact surface coordinates on all 3 pairs
        let c_cyl_sph = contacts
            .iter()
            .find(|c| c.guid_a == Guid(10) && c.guid_b == Guid(11))
            .unwrap_or_else(|| panic!("{label}: missing r=0.3 sphere vs cylinder contact"));
        assert!(
            c_cyl_sph.world_pos_on_a.dist(Vec3::new(0.4, 2.0, 0.0)) <= 0.02
                && c_cyl_sph.world_pos_on_b.dist(Vec3::new(0.4, 2.0, 0.0)) <= 0.02,
            "{label}: off-axis sphere-cylinder contact pos mismatch: a={:?} b={:?}",
            c_cyl_sph.world_pos_on_a,
            c_cyl_sph.world_pos_on_b
        );

        let c_spheres = contacts
            .iter()
            .find(|c| c.guid_a == Guid(20) && c.guid_b == Guid(21))
            .unwrap_or_else(|| panic!("{label}: missing unequal spheres contact"));
        assert!(
            c_spheres.world_pos_on_a.dist(Vec3::new(20.0, 2.0, 0.0)) <= 0.02
                && c_spheres.world_pos_on_b.dist(Vec3::new(20.0, 2.0, 0.0)) <= 0.02,
            "{label}: unequal spheres surface Y mismatch (expected 2.0): a={:?} b={:?}",
            c_spheres.world_pos_on_a,
            c_spheres.world_pos_on_b
        );

        let c_cyls = contacts
            .iter()
            .find(|c| c.guid_a == Guid(30) && c.guid_b == Guid(31))
            .unwrap_or_else(|| panic!("{label}: missing off-axis cylinders contact"));
        assert!(
            (c_cyls.world_pos_on_a.y - 2.0).abs() <= 0.02
                && (c_cyls.world_pos_on_b.y - 2.0).abs() <= 0.02
                && c_cyls.world_pos_on_a.dist_xz(c_cyls.world_pos_on_b) <= 0.02,
            "{label}: off-axis cylinders contact pos mismatch: a={:?} b={:?}",
            c_cyls.world_pos_on_a,
            c_cyls.world_pos_on_b
        );
    }

    #[test]
    fn fast_f027_final_pass_chain_and_f064_surface_coords() {
        // 1. Exact F-027 4-body creation order: C(7.3,m1), B(6.2,m100), A(6.15,static), D(8.7,static)
        //    Compare 0-filler exhaustive path vs 21-filler broadphase path (25 > 24 active bodies):
        //    exact single-substep callback sets MUST be identical: {(1,2), (1,4), (2,3)}!
        let run_chain = |n_fillers: u32| {
            let mut p = FastDstPhysics::new(PhysicsCalibration {
                substeps_per_tick: 1,
                ..PhysicsCalibration::default()
            });
            let c_dyn = spawn_character(&mut p, 1, 1.0, 0.5, 1.0, Vec3::new(7.3, 0.0, 0.0));
            let b_dyn = spawn_character(&mut p, 2, 100.0, 0.5, 1.0, Vec3::new(6.2, 0.0, 0.0));
            let a_stat = spawn_character(&mut p, 3, 0.0, 0.5, 1.0, Vec3::new(6.15, 0.0, 0.0));
            let d_stat = spawn_character(&mut p, 4, 0.0, 0.5, 1.0, Vec3::new(8.7, 0.0, 0.0));
            for h in [c_dyn, b_dyn, a_stat, d_stat] {
                p.set_has_collision_callback(h, true);
            }
            for i in 0..n_fillers {
                spawn_pillar(
                    &mut p,
                    500 + i,
                    0.5,
                    1.0,
                    Vec3::new(100.0 + (i as f32) * 20.0, 0.0, 100.0),
                );
            }
            let mut contacts = Vec::new();
            p.step(TICK_DT_F32, &mut contacts);
            let pairs: std::collections::BTreeSet<(Guid, Guid)> =
                contacts.iter().map(|c| (c.guid_a, c.guid_b)).collect();
            (pairs, p.get_position(c_dyn), p.get_position(b_dyn))
        };

        let (pairs_exhaustive, c_pos_ex, b_pos_ex) = run_chain(0);
        let (pairs_broadphase, c_pos_bp, b_pos_bp) = run_chain(21);
        let expected: std::collections::BTreeSet<(Guid, Guid)> =
            [(Guid(1), Guid(2)), (Guid(1), Guid(4)), (Guid(2), Guid(3))]
                .into_iter()
                .collect();
        assert_eq!(pairs_exhaustive, expected, "exhaustive 4-body chain callback mismatch");
        assert_eq!(
            pairs_broadphase, pairs_exhaustive,
            "25-body broadphase callback set must match exhaustive 4-body path!"
        );
        assert!(
            c_pos_bp.dist(c_pos_ex) < 1e-5 && b_pos_bp.dist(b_pos_ex) < 1e-5,
            "25-body broadphase positions must match exhaustive: c={c_pos_bp:?} vs {c_pos_ex:?}"
        );

        // 2. F-027 rounding & F-064 vertical surface coordinates on FastDst
        let mut p2 = FastDstPhysics::default();
        run_f027_rounding_and_f064_surface_coords_suite(&mut p2, "FastDst");
    }

    #[cfg(feature = "bullet3")]
    #[test]
    fn bullet3_f027_rounding_and_f064_surface_coords_parity() {
        let mut bt = Bullet3Backend::default();
        run_f027_rounding_and_f064_surface_coords_suite(&mut bt, "Bullet3");
    }

    // --- Round 4 Codex Review Regression Tests (F-073, F-027 all-24 permutations, F-064 post-separation) ---

    fn run_f073_sustained_cylinder_cap_support_suite(p: &mut dyn PhysicsBackend, label: &str) {
        let mut contacts = Vec::new();
        let cyl = p.create_body(Guid(10));
        p.set_mass(cyl, 0.0);
        p.set_collision_group(cyl, collision::OBSTACLES);
        p.set_collision_mask(cyl, collision::ITEMS | collision::CHARACTERS);
        p.set_cylinder(cyl, 1.0, 2.0);
        p.teleport(cyl, Vec3::ZERO);

        // 1. r=0.3 sphere resting at y=2.0 (x=0.4 off-axis) under normal g=-40, damping=0
        let s_rest = p.create_body(Guid(11));
        p.set_mass(s_rest, 1.0);
        p.set_damping(s_rest, 0.0);
        p.set_restitution(s_rest, 0.0);
        p.set_collision_group(s_rest, collision::ITEMS);
        p.set_collision_mask(s_rest, collision::GROUND | collision::OBSTACLES);
        p.set_sphere(s_rest, 0.3);
        p.teleport(s_rest, Vec3::new(0.4, 2.0, 0.0));

        // 2. r=0.3 sphere falling from y=3.0 onto a second static cylinder at x=10, g=-40, damping=0
        let cyl2 = p.create_body(Guid(12));
        p.set_mass(cyl2, 0.0);
        p.set_collision_group(cyl2, collision::OBSTACLES);
        p.set_collision_mask(cyl2, collision::ITEMS | collision::CHARACTERS);
        p.set_cylinder(cyl2, 1.0, 2.0);
        p.teleport(cyl2, Vec3::new(10.0, 0.0, 0.0));

        let s_fall = p.create_body(Guid(13));
        p.set_mass(s_fall, 1.0);
        p.set_damping(s_fall, 0.0);
        p.set_restitution(s_fall, 0.0);
        p.set_collision_group(s_fall, collision::ITEMS);
        p.set_collision_mask(s_fall, collision::GROUND | collision::OBSTACLES);
        p.set_sphere(s_fall, 0.3);
        p.teleport(s_fall, Vec3::new(10.3, 3.0, 0.0));

        // 3. Dynamic cylinder (r=0.5, h=1.0) resting on static cylinder (r=1.0, h=2.0) at x=20, g=-40, damping=0
        let cyl3 = p.create_body(Guid(14));
        p.set_mass(cyl3, 0.0);
        p.set_collision_group(cyl3, collision::OBSTACLES);
        p.set_collision_mask(cyl3, collision::ITEMS | collision::CHARACTERS);
        p.set_cylinder(cyl3, 1.0, 2.0);
        p.teleport(cyl3, Vec3::new(20.0, 0.0, 0.0));

        let dyn_cyl = p.create_body(Guid(15));
        p.set_mass(dyn_cyl, 1.0);
        p.set_damping(dyn_cyl, 0.0);
        p.set_restitution(dyn_cyl, 0.0);
        p.set_collision_group(dyn_cyl, collision::ITEMS);
        p.set_collision_mask(dyn_cyl, collision::GROUND | collision::OBSTACLES);
        p.set_cylinder(dyn_cyl, 0.5, 1.0);
        p.teleport(dyn_cyl, Vec3::new(20.3, 2.0, 0.0));

        for t in 0..60 {
            p.step(TICK_DT_F32, &mut contacts);
            let p_rest = p.get_position(s_rest);
            assert!(
                (p_rest.y - 2.0).abs() <= 0.03 && (p_rest.x - 0.4).abs() <= 0.03,
                "{label}: tick {t} resting r=0.3 sphere sank or ejected sideways: {p_rest:?}"
            );
            let p_dc = p.get_position(dyn_cyl);
            assert!(
                (p_dc.y - 2.0).abs() <= 0.03 && (p_dc.x - 20.3).abs() <= 0.03,
                "{label}: tick {t} stacked dynamic cylinder sank or ejected: {p_dc:?}"
            );
        }
        let p_fall = p.get_position(s_fall);
        assert!(
            (p_fall.y - 2.0).abs() <= 0.03 && (p_fall.x - 10.3).abs() <= 0.03,
            "{label}: falling r=0.3 sphere failed to settle atop cylinder cap: {p_fall:?}"
        );
    }

    #[test]
    fn fast_f073_f027_permutations_and_f064_post_separation() {
        // 1. F-073: Sustained zero-damping cylinder cap support under g=-40
        let mut p_cap = FastDstPhysics::default();
        run_f073_sustained_cylinder_cap_support_suite(&mut p_cap, "FastDst");

        // 2. F-027: All 4! = 24 creation-order permutations of {A(6.15,static), B(6.2,m100),
        //    C(7.3,m1), D(8.7,static)} MUST produce bit-identical callback sets & positions
        //    between 0-filler exhaustive and 21-filler broadphase (incl. D/C/B/A)!
        let specs: [(u32, f32, f32); 4] = [
            (1, 0.0, 6.15),   // A static
            (2, 100.0, 6.2),  // B m=100
            (3, 1.0, 7.3),    // C m=1
            (4, 0.0, 8.7),    // D static
        ];
        fn permute(items: &mut [usize], start: usize, out: &mut Vec<[usize; 4]>) {
            if start == items.len() {
                out.push([items[0], items[1], items[2], items[3]]);
                return;
            }
            for i in start..items.len() {
                items.swap(start, i);
                permute(items, start + 1, out);
                items.swap(start, i);
            }
        }
        let mut perms = Vec::new();
        permute(&mut [0, 1, 2, 3], 0, &mut perms);
        assert_eq!(perms.len(), 24);

        for perm in perms {
            let run = |n_fillers: u32| {
                let mut p = FastDstPhysics::new(PhysicsCalibration {
                    substeps_per_tick: 1,
                    ..PhysicsCalibration::default()
                });
                let mut handles = [BodyHandle(0); 4];
                for &k in &perm {
                    let (guid, mass, x) = specs[k];
                    let h = spawn_character(&mut p, guid, mass, 0.5, 1.0, Vec3::new(x, 0.0, 0.0));
                    p.set_has_collision_callback(h, true);
                    handles[k] = h;
                }
                for i in 0..n_fillers {
                    spawn_pillar(
                        &mut p,
                        500 + i,
                        0.5,
                        1.0,
                        Vec3::new(100.0 + (i as f32) * 20.0, 0.0, 100.0),
                    );
                }
                let mut contacts = Vec::new();
                p.step(TICK_DT_F32, &mut contacts);
                let pos: [Vec3; 4] = [
                    p.get_position(handles[0]),
                    p.get_position(handles[1]),
                    p.get_position(handles[2]),
                    p.get_position(handles[3]),
                ];
                (contacts, pos)
            };
            let (c_ex, p_ex) = run(0);
            let (c_bp, p_bp) = run(21);
            assert_eq!(
                c_bp, c_ex,
                "perm {perm:?}: 25-body broadphase callbacks diverged from exhaustive!"
            );
            for k in 0..4 {
                assert_eq!(
                    (p_bp[k].x.to_bits(), p_bp[k].y.to_bits(), p_bp[k].z.to_bits()),
                    (p_ex[k].x.to_bits(), p_ex[k].y.to_bits(), p_ex[k].z.to_bits()),
                    "perm {perm:?} body {k}: broadphase pos {:?} != exhaustive {:?}",
                    p_bp[k],
                    p_ex[k]
                );
            }
        }

        // 3. F-064: Post-separation contact witnesses on penetrating unequal-height spheres
        //    Exact repro: r=1 static sphere at base (0,0,0) [center (0,1,0)] and r=1 dynamic
        //    sphere at base (0,1,0) [center (0,2,0)] -> separates horizontally by sqrt(3),
        //    and BOTH world_pos_on_a and world_pos_on_b MUST equal (sqrt(3)/2, 1.5, 0)!
        let mut p_sep = FastDstPhysics::new(PhysicsCalibration {
            substeps_per_tick: 1,
            ..PhysicsCalibration::default()
        });
        let s1 = p_sep.create_body(Guid(1));
        p_sep.set_mass(s1, 0.0);
        p_sep.set_collision_group(s1, collision::OBSTACLES);
        p_sep.set_collision_mask(s1, collision::CHARACTERS);
        p_sep.set_sphere(s1, 1.0);
        p_sep.set_has_collision_callback(s1, true);
        p_sep.teleport(s1, Vec3::new(0.0, 0.0, 0.0));

        let s2 = p_sep.create_body(Guid(2));
        p_sep.set_mass(s2, 10.0);
        p_sep.set_damping(s2, 5.0);
        p_sep.set_collision_group(s2, collision::CHARACTERS);
        p_sep.set_collision_mask(s2, collision::OBSTACLES);
        p_sep.set_sphere(s2, 1.0);
        p_sep.set_has_collision_callback(s2, true);
        p_sep.teleport(s2, Vec3::new(0.0, 1.0, 0.0));

        let mut contacts = Vec::new();
        p_sep.step(TICK_DT_F32, &mut contacts);
        let ev = contacts
            .iter()
            .find(|c| c.guid_a == Guid(1) && c.guid_b == Guid(2))
            .expect("expected penetrating unequal-height sphere contact");
        let p2 = p_sep.get_position(s2);
        assert!(
            (p2.x.abs() - 3.0_f32.sqrt()).abs() <= 1e-3,
            "s2 should separate horizontally by sqrt(3): {p2:?}"
        );
        let expected_pt = Vec3::new(p2.x * 0.5, 1.5, 0.0);
        assert!(
            ev.world_pos_on_a.dist(expected_pt) <= 1e-3
                && ev.world_pos_on_b.dist(expected_pt) <= 1e-3,
            "post-separation witnesses must meet at {expected_pt:?}: a={:?} b={:?}",
            ev.world_pos_on_a,
            ev.world_pos_on_b
        );
        // Normal from B(Guid 2, center (p2.x, 2, 0)) toward A(Guid 1, center (0, 1, 0))
        let expected_n = Vec3::new(-p2.x * 0.5, -0.5, 0.0);
        assert!(
            ev.world_normal_on_b.dist(expected_n) <= 1e-3,
            "post-separation normal mismatch: got {:?} expected {expected_n:?}",
            ev.world_normal_on_b
        );

        // 4. F-064: Penetrating rim contact (sphere r=0.5 at (1.2, 1.7, 0) against cylinder r=1, h=2)
        //    After horizontal separation to x = 1.0 + sqrt(0.5^2 - 0.2^2) = 1.4583, both
        //    witnesses MUST coincide at the cylinder rim (1.0, 2.0, 0)!
        let mut p_rim = FastDstPhysics::new(PhysicsCalibration {
            substeps_per_tick: 1,
            ..PhysicsCalibration::default()
        });
        let rcyl = p_rim.create_body(Guid(10));
        p_rim.set_mass(rcyl, 0.0);
        p_rim.set_collision_group(rcyl, collision::OBSTACLES);
        p_rim.set_collision_mask(rcyl, collision::CHARACTERS);
        p_rim.set_cylinder(rcyl, 1.0, 2.0);
        p_rim.set_has_collision_callback(rcyl, true);
        p_rim.teleport(rcyl, Vec3::ZERO);

        let rsph = p_rim.create_body(Guid(11));
        p_rim.set_mass(rsph, 10.0);
        p_rim.set_damping(rsph, 5.0);
        p_rim.set_collision_group(rsph, collision::CHARACTERS);
        p_rim.set_collision_mask(rsph, collision::OBSTACLES);
        p_rim.set_sphere(rsph, 0.5);
        p_rim.set_has_collision_callback(rsph, true);
        // Base y=1.7 -> sphere center y=2.2 (dy = 0.2 above cylinder top y=2.0), radially x=1.2 (penetrating rim)
        p_rim.teleport(rsph, Vec3::new(1.2, 1.7, 0.0));

        p_rim.step(TICK_DT_F32, &mut contacts);
        let ev_rim = contacts
            .iter()
            .find(|c| c.guid_a == Guid(10) && c.guid_b == Guid(11))
            .expect("expected penetrating rim contact");
        let rim_pt = Vec3::new(1.0, 2.0, 0.0);
        assert!(
            ev_rim.world_pos_on_a.dist(rim_pt) <= 1e-3
                && ev_rim.world_pos_on_b.dist(rim_pt) <= 1e-3,
            "post-separation rim witnesses must meet at {rim_pt:?}: a={:?} b={:?}",
            ev_rim.world_pos_on_a,
            ev_rim.world_pos_on_b
        );
    }

    #[cfg(feature = "bullet3")]
    #[test]
    fn bullet3_f073_sustained_cylinder_cap_support_parity() {
        let mut bt = Bullet3Backend::default();
        run_f073_sustained_cylinder_cap_support_suite(&mut bt, "Bullet3");
    }

    // --- Round 5 Codex Review Regression Tests (F-078 grounded short cylinders) ---

    fn run_f078_grounded_short_cylinders_suite(p: &mut dyn PhysicsBackend, label: &str) {
        let mut contacts = Vec::new();
        let make_short_cyl = |p: &mut dyn PhysicsBackend, guid: u32, mass: f32, x: f32, y: f32, z: f32| {
            let h = p.create_body(Guid(guid));
            p.set_mass(h, mass);
            p.set_damping(h, 0.0);
            p.set_restitution(h, 0.0);
            p.set_collision_group(h, if mass == 0.0 { collision::OBSTACLES } else { collision::CHARACTERS });
            p.set_collision_mask(h, collision::GROUND | collision::OBSTACLES | collision::CHARACTERS);
            p.set_cylinder(h, 1.0, 0.25);
            p.teleport(h, Vec3::new(x, y, z));
            h
        };

        // 1. Grounded walking side-approach in BOTH creation orders (stat-first & dyn-first)
        let _w_stat1 = make_short_cyl(p, 10, 0.0, 0.0, 0.0, -20.0);
        let w_dyn1 = make_short_cyl(p, 11, 10.0, 2.5, 0.0, -20.0);
        p.set_motor_vel(w_dyn1, Vec3::new(-6.0, 0.0, 0.0));

        let w_dyn2 = make_short_cyl(p, 12, 10.0, 2.5, 0.0, -40.0);
        let _w_stat2 = make_short_cyl(p, 13, 0.0, 0.0, 0.0, -40.0);
        p.set_motor_vel(w_dyn2, Vec3::new(-6.0, 0.0, 0.0));

        // 2. Deeply-overlapped grounded short cylinders (exact F-078 repro: r=1, h=0.25, dx=1.6)
        //    Order A: static A created FIRST, dynamic B created SECOND
        let _stat_a1 = make_short_cyl(p, 1, 0.0, 0.0, 0.0, 0.0);
        let dyn_b1 = make_short_cyl(p, 2, 10.0, 1.6, 0.0, 0.0);

        //    Order B: dynamic B created FIRST, static A created SECOND
        let dyn_b2 = make_short_cyl(p, 3, 10.0, 1.6, 0.0, 20.0);
        let _stat_a2 = make_short_cyl(p, 4, 0.0, 0.0, 0.0, 20.0);

        //    Dynamic-vs-dynamic ground-aligned short cylinders
        let dyn_a3 = make_short_cyl(p, 5, 10.0, 0.0, 0.0, 40.0);
        let dyn_b3 = make_short_cyl(p, 6, 10.0, 1.6, 0.0, 40.0);

        //    Slightly elevated static A (y=0.05) vs grounded dynamic B (y=0.0)
        let _stat_a4 = make_short_cyl(p, 7, 0.0, 0.0, 0.05, 60.0);
        let dyn_b4 = make_short_cyl(p, 8, 10.0, 1.6, 0.0, 60.0);

        for t in 0..20 {
            p.step(TICK_DT_F32, &mut contacts);
            // Walking side-approach stays at y == 0 on EVERY tick in BOTH backends & BOTH orders
            for &(name, h) in &[("walkOrderA", w_dyn1), ("walkOrderB", w_dyn2)] {
                let pos = p.get_position(h);
                assert!(
                    pos.y.abs() <= 0.02,
                    "{label}: tick {t} {name} drifted vertically: {pos:?}"
                );
            }
            if label == "FastDst" {
                for &(name, h) in &[
                    ("orderA", dyn_b1),
                    ("orderB", dyn_b2),
                    ("dynA", dyn_a3),
                    ("dynB", dyn_b3),
                    ("elevStatic", dyn_b4),
                ] {
                    let pos = p.get_position(h);
                    assert!(
                        pos.y >= -1e-5,
                        "FastDst: tick {t} {name} pushed below floor! pos={pos:?}"
                    );
                }
            }
        }

        // Walking approach stops cleanly at x == 2.0, y == 0.0 in BOTH backends & BOTH orders
        for &(name, h) in &[("walkOrderA", w_dyn1), ("walkOrderB", w_dyn2)] {
            let pos = p.get_position(h);
            assert!(
                (pos.x - 2.0).abs() <= 0.04 && pos.y.abs() <= 0.02,
                "{label}: {name} final pos={pos:?} (expected x=2.0, y=0.0)"
            );
        }

        // Settled ground-aligned cylinders never remain underground in EITHER backend
        for &(name, h) in &[
            ("orderA", dyn_b1),
            ("orderB", dyn_b2),
            ("dynA", dyn_a3),
            ("dynB", dyn_b3),
        ] {
            let pos = p.get_position(h);
            assert!(
                pos.y >= -0.02,
                "{label}: settled {name} remains below floor! pos={pos:?}"
            );
        }

        // For FastDst, verify exact creation-order symmetry and clean horizontal separation at y==0
        if label == "FastDst" {
            let p1 = p.get_position(dyn_b1);
            let p2 = p.get_position(dyn_b2);
            let p3a = p.get_position(dyn_a3);
            let p3b = p.get_position(dyn_b3);
            let p4 = p.get_position(dyn_b4);
            assert!(p1.y.abs() < 1e-5 && (p1.x - 2.0).abs() < 1e-3, "FastDst orderA={p1:?}");
            assert!(p2.y.abs() < 1e-5 && (p2.x - 2.0).abs() < 1e-3, "FastDst orderB={p2:?}");
            assert!(
                p3a.y.abs() < 1e-5 && p3b.y.abs() < 1e-5 && (p3b.x - p3a.x - 2.0).abs() < 1e-3,
                "FastDst dyn-dyn: a={p3a:?} b={p3b:?}"
            );
            assert!(p4.y.abs() < 1e-5 && (p4.x - 2.0).abs() < 1e-3, "FastDst elevStatic={p4:?}");
        }
    }

    #[test]
    fn fast_f078_grounded_short_cylinders() {
        let mut p = FastDstPhysics::default();
        run_f078_grounded_short_cylinders_suite(&mut p, "FastDst");
    }

    #[cfg(feature = "bullet3")]
    #[test]
    fn bullet3_f078_grounded_short_cylinders_parity() {
        let mut bt = Bullet3Backend::default();
        run_f078_grounded_short_cylinders_suite(&mut bt, "Bullet3");
    }

    // --- Round 6 Codex Review Regression Tests (F-080 dynamic stacks, F-081 floor-blocked rim) ---

    fn run_f080_dynamic_on_dynamic_stacks_suite(p: &mut dyn PhysicsBackend, label: &str) {
        let mut contacts = Vec::new();
        let make_dyn_cyl = |p: &mut dyn PhysicsBackend, guid: u32, r: f32, h: f32, pos: Vec3| {
            let b = p.create_body(Guid(guid));
            p.set_mass(b, 10.0);
            p.set_damping(b, 0.0);
            p.set_restitution(b, 0.0);
            p.set_collision_group(b, collision::CHARACTERS);
            p.set_collision_mask(b, collision::GROUND | collision::CHARACTERS);
            p.set_cylinder(b, r, h);
            p.teleport(b, pos);
            b
        };
        let make_dyn_sph = |p: &mut dyn PhysicsBackend, guid: u32, r: f32, pos: Vec3| {
            let b = p.create_body(Guid(guid));
            p.set_mass(b, 10.0);
            p.set_damping(b, 0.0);
            p.set_restitution(b, 0.0);
            p.set_collision_group(b, collision::CHARACTERS);
            p.set_collision_mask(b, collision::GROUND | collision::CHARACTERS);
            p.set_sphere(b, r);
            p.teleport(b, pos);
            b
        };

        // 1. Order A: lower dynamic cylinder (r=1, h=0.25) at y=0 created FIRST, upper at y=0.25 SECOND
        let lo_a = make_dyn_cyl(p, 1, 1.0, 0.25, Vec3::new(0.0, 0.0, 0.0));
        let hi_a = make_dyn_cyl(p, 2, 1.0, 0.25, Vec3::new(0.0, 0.25, 0.0));

        // 2. Order B: upper dynamic cylinder created FIRST, lower created SECOND (isolated at x=20)
        let hi_b = make_dyn_cyl(p, 3, 1.0, 0.25, Vec3::new(20.0, 0.25, 0.0));
        let lo_b = make_dyn_cyl(p, 4, 1.0, 0.25, Vec3::new(20.0, 0.0, 0.0));

        // 3. Dynamic sphere (r=0.3) stacked on grounded dynamic cylinder (r=1, h=1.0) in both orders
        let cyl_c = make_dyn_cyl(p, 5, 1.0, 1.0, Vec3::new(40.0, 0.0, 0.0));
        let sph_c = make_dyn_sph(p, 6, 0.3, Vec3::new(40.2, 1.0, 0.0));

        let sph_d = make_dyn_sph(p, 7, 0.3, Vec3::new(60.2, 1.0, 0.0));
        let cyl_d = make_dyn_cyl(p, 8, 1.0, 1.0, Vec3::new(60.0, 0.0, 0.0));

        for t in 0..45 {
            p.step(TICK_DT_F32, &mut contacts);
            let pa_lo = p.get_position(lo_a);
            let pa_hi = p.get_position(hi_a);
            assert!(
                pa_lo.y.abs() <= 0.03
                    && (pa_hi.y - 0.25).abs() <= 0.03
                    && pa_lo.dist_xz(pa_hi) <= 0.03,
                "{label}: tick {t} orderA dyn-dyn cyl stack collapsed/ejected: lo={pa_lo:?} hi={pa_hi:?}"
            );
            let pb_lo = p.get_position(lo_b);
            let pb_hi = p.get_position(hi_b);
            assert!(
                pb_lo.y.abs() <= 0.03
                    && (pb_hi.y - 0.25).abs() <= 0.03
                    && pb_lo.dist_xz(pb_hi) <= 0.03,
                "{label}: tick {t} orderB dyn-dyn cyl stack collapsed/ejected: lo={pb_lo:?} hi={pb_hi:?}"
            );
            let pc_lo = p.get_position(cyl_c);
            let pc_hi = p.get_position(sph_c);
            assert!(
                pc_lo.y.abs() <= 0.03
                    && (pc_hi.y - 1.0).abs() <= 0.03
                    && (pc_hi.x - 40.2).abs() <= 0.03,
                "{label}: tick {t} orderA sph-on-dyn-cyl collapsed/ejected: cyl={pc_lo:?} sph={pc_hi:?}"
            );
            let pd_lo = p.get_position(cyl_d);
            let pd_hi = p.get_position(sph_d);
            assert!(
                pd_lo.y.abs() <= 0.03
                    && (pd_hi.y - 1.0).abs() <= 0.03
                    && (pd_hi.x - 60.2).abs() <= 0.03,
                "{label}: tick {t} orderB sph-on-dyn-cyl collapsed/ejected: cyl={pd_lo:?} sph={pd_hi:?}"
            );
        }
    }

    #[test]
    fn fast_f080_dynamic_stacks_and_f081_floor_blocked_rim() {
        // 1. F-080: Dynamic-on-dynamic vertical stacks stay cleanly stacked in BOTH creation orders
        let mut p1 = FastDstPhysics::default();
        run_f080_dynamic_on_dynamic_stacks_suite(&mut p1, "FastDst");

        // 2. F-081: Floor-blocked grounded r=1 sphere at (0.5, 0, 0) under static r=1 cylinder
        //    at base y=1.8 (vertical core gap dy = -0.8): MUST separate horizontally to exact rim
        //    distance 1.0 + sqrt(1^2 - 0.8^2) = 1.6 (NOT 2.0!) and emit exact rim witnesses (1.0, 1.8, 0)!
        let mut p2 = FastDstPhysics::new(PhysicsCalibration {
            substeps_per_tick: 1,
            ..PhysicsCalibration::default()
        });
        let cyl = p2.create_body(Guid(10));
        p2.set_mass(cyl, 0.0);
        p2.set_collision_group(cyl, collision::OBSTACLES);
        p2.set_collision_mask(cyl, collision::CHARACTERS);
        p2.set_cylinder(cyl, 1.0, 1.0);
        p2.set_has_collision_callback(cyl, true);
        p2.teleport(cyl, Vec3::new(0.0, 1.8, 0.0));

        let sph = p2.create_body(Guid(11));
        p2.set_mass(sph, 10.0);
        p2.set_damping(sph, 5.0);
        p2.set_collision_group(sph, collision::CHARACTERS);
        p2.set_collision_mask(sph, collision::GROUND | collision::OBSTACLES);
        p2.set_sphere(sph, 1.0);
        p2.set_has_collision_callback(sph, true);
        p2.teleport(sph, Vec3::new(0.5, 0.0, 0.0));

        let mut contacts = Vec::new();
        p2.step(TICK_DT_F32, &mut contacts);
        let sp = p2.get_position(sph);
        assert!(
            (sp.x - 1.6).abs() <= 1e-3 && sp.y.abs() <= 1e-5,
            "F-081 sphere must land on exact rim x=1.6, y=0.0: got {sp:?}"
        );
        let ev_sph = contacts
            .iter()
            .find(|c| c.guid_a == Guid(10) && c.guid_b == Guid(11))
            .expect("expected floor-blocked sphere rim contact");
        let rim = Vec3::new(1.0, 1.8, 0.0);
        assert!(
            ev_sph.world_pos_on_a.dist(rim) <= 1e-3 && ev_sph.world_pos_on_b.dist(rim) <= 1e-3,
            "F-081 sphere rim witnesses must meet at {rim:?}: a={:?} b={:?}",
            ev_sph.world_pos_on_a,
            ev_sph.world_pos_on_b
        );
        // Normal from B(sphere, core (1.6, 1.0, 0)) toward A(cyl rim (1.0, 1.8, 0)) is (-0.6, +0.8, 0)
        assert!(
            ev_sph.world_normal_on_b.dist(Vec3::new(-0.6, 0.8, 0.0)) <= 1e-3,
            "F-081 sphere rim normal mismatch: {:?}",
            ev_sph.world_normal_on_b
        );

        // 3. F-081 capsule fixture: grounded r=0.5, h=1.0 capsule (top core y=1.5) at (0.5, 0, 0)
        //    under static r=1.0 cylinder at base y=1.8 (dy = -0.3) -> exact rim x = 1.0 + sqrt(0.5^2 - 0.3^2) = 1.4!
        let mut p3 = FastDstPhysics::new(PhysicsCalibration {
            substeps_per_tick: 1,
            ..PhysicsCalibration::default()
        });
        let cyl2 = p3.create_body(Guid(20));
        p3.set_mass(cyl2, 0.0);
        p3.set_collision_group(cyl2, collision::OBSTACLES);
        p3.set_collision_mask(cyl2, collision::CHARACTERS);
        p3.set_cylinder(cyl2, 1.0, 1.0);
        p3.set_has_collision_callback(cyl2, true);
        p3.teleport(cyl2, Vec3::new(0.0, 1.8, 0.0));

        let cap = p3.create_body(Guid(21));
        p3.set_mass(cap, 10.0);
        p3.set_damping(cap, 5.0);
        p3.set_collision_group(cap, collision::CHARACTERS);
        p3.set_collision_mask(cap, collision::GROUND | collision::OBSTACLES);
        p3.set_capsule(cap, 0.5, 1.0);
        p3.set_has_collision_callback(cap, true);
        p3.teleport(cap, Vec3::new(0.5, 0.0, 0.0));

        p3.step(TICK_DT_F32, &mut contacts);
        let cp = p3.get_position(cap);
        assert!(
            (cp.x - 1.4).abs() <= 1e-3 && cp.y.abs() <= 1e-5,
            "F-081 capsule must land on exact rim x=1.4, y=0.0: got {cp:?}"
        );
        let ev_cap = contacts
            .iter()
            .find(|c| c.guid_a == Guid(20) && c.guid_b == Guid(21))
            .expect("expected floor-blocked capsule rim contact");
        assert!(
            ev_cap.world_pos_on_a.dist(rim) <= 1e-3 && ev_cap.world_pos_on_b.dist(rim) <= 1e-3,
            "F-081 capsule rim witnesses must meet at {rim:?}: a={:?} b={:?}",
            ev_cap.world_pos_on_a,
            ev_cap.world_pos_on_b
        );
        assert!(
            ev_cap.world_normal_on_b.dist(Vec3::new(-0.8, 0.6, 0.0)) <= 1e-3,
            "F-081 capsule rim normal mismatch: {:?}",
            ev_cap.world_normal_on_b
        );
    }

    #[cfg(feature = "bullet3")]
    #[test]
    fn bullet3_f080_dynamic_on_dynamic_stacks_parity() {
        let mut bt = Bullet3Backend::default();
        run_f080_dynamic_on_dynamic_stacks_suite(&mut bt, "Bullet3");
    }

    // --- Round 7 Codex Review Regression Tests (F-080 rounded stacks, F-086 rebound energy) ---

    fn run_f080_rounded_dynamic_stacks_suite(p: &mut dyn PhysicsBackend, label: &str) {
        let mut contacts = Vec::new();
        let make_sph = |p: &mut dyn PhysicsBackend, guid: u32, pos: Vec3| {
            let b = p.create_body(Guid(guid));
            p.set_mass(b, 10.0);
            p.set_damping(b, 0.0);
            p.set_restitution(b, 0.0);
            p.set_collision_group(b, collision::CHARACTERS);
            p.set_collision_mask(b, collision::GROUND | collision::CHARACTERS);
            p.set_sphere(b, 0.5);
            p.teleport(b, pos);
            b
        };
        let make_cap = |p: &mut dyn PhysicsBackend, guid: u32, pos: Vec3| {
            let b = p.create_body(Guid(guid));
            p.set_mass(b, 10.0);
            p.set_damping(b, 0.0);
            p.set_restitution(b, 0.0);
            p.set_collision_group(b, collision::CHARACTERS);
            p.set_collision_mask(b, collision::GROUND | collision::CHARACTERS);
            p.set_capsule(b, 0.5, 1.0);
            p.teleport(b, pos);
            b
        };

        // 1. Sphere-on-sphere dynamic stack (r=0.5 at y=0 and y=1), BOTH creation orders
        let s_lo_a = make_sph(p, 1, Vec3::new(0.0, 0.0, 0.0));
        let s_hi_a = make_sph(p, 2, Vec3::new(0.0, 1.0, 0.0));

        let s_hi_b = make_sph(p, 3, Vec3::new(20.0, 1.0, 0.0));
        let s_lo_b = make_sph(p, 4, Vec3::new(20.0, 0.0, 0.0));

        // 2. Capsule-on-capsule dynamic stack (r=0.5, h=1.0 at y=0 and y=2), BOTH creation orders
        let c_lo_a = make_cap(p, 5, Vec3::new(40.0, 0.0, 0.0));
        let c_hi_a = make_cap(p, 6, Vec3::new(40.0, 2.0, 0.0));

        let c_hi_b = make_cap(p, 7, Vec3::new(60.0, 2.0, 0.0));
        let c_lo_b = make_cap(p, 8, Vec3::new(60.0, 0.0, 0.0));

        // 3. Mixed rounded stacks: Sphere-on-Capsule and Capsule-on-Sphere
        let sc_lo = make_cap(p, 9, Vec3::new(80.0, 0.0, 0.0));
        let sc_hi = make_sph(p, 10, Vec3::new(80.0, 2.0, 0.0));

        let cs_hi = make_cap(p, 11, Vec3::new(100.0, 1.0, 0.0));
        let cs_lo = make_sph(p, 12, Vec3::new(100.0, 0.0, 0.0));

        for t in 0..45 {
            p.step(TICK_DT_F32, &mut contacts);
            for &(name, lo, hi, base_x, exp_y) in &[
                ("sphOrderA", s_lo_a, s_hi_a, 0.0f32, 1.0f32),
                ("sphOrderB", s_lo_b, s_hi_b, 20.0f32, 1.0f32),
                ("capOrderA", c_lo_a, c_hi_a, 40.0f32, 2.0f32),
                ("capOrderB", c_lo_b, c_hi_b, 60.0f32, 2.0f32),
                ("sphOnCap", sc_lo, sc_hi, 80.0f32, 2.0f32),
                ("capOnSph", cs_lo, cs_hi, 100.0f32, 1.0f32),
            ] {
                let pl = p.get_position(lo);
                let ph = p.get_position(hi);
                assert!(
                    pl.y.abs() <= 0.03
                        && (ph.y - exp_y).abs() <= 0.03
                        && (pl.x - base_x).abs() <= 0.03
                        && (ph.x - base_x).abs() <= 0.03,
                    "{label}: tick {t} {name} ejected/collapsed: lo={pl:?} hi={ph:?}"
                );
            }
        }
    }

    #[test]
    fn fast_f080_rounded_stacks_and_f086_rebound_conservation() {
        // 1. F-080: Aligned dynamic sphere/capsule stacks in both creation orders
        let mut p1 = FastDstPhysics::default();
        run_f080_rounded_dynamic_stacks_suite(&mut p1, "FastDst");

        // 2. F-086: Floor-level lower body ACTUALLY AT `y == 0` rebounding upward into a stacked
        //    upper body MUST separate positional floor weights from velocity impulse weights:
        //    - Case A (ground bounce `lo` -> `y == 0, vy_lo == +2.0` into resting `hi` `vy_hi == 0.0`,
        //      equal mass, `e_pair == 0.0`): `l_on_floor == true` AND `vy_l_ord == +1.0 >= 0`, so
        //      ordinary inverse-mass impulse sharing gives exact `(vy_lo, vy_hi) == (+1.0, +1.0)`
        //      in BOTH creation orders (momentum conserved, KE halved, never doubled!).
        //    - Case B (ground bounce `lo` -> `y == 0, vy_lo == +2.0` colliding with fast-falling
        //      `hi` `vy_hi == -6.0`, both `e_pair == 0.0` and `e_pair == 1.0`): `l_on_floor == true`
        //      AND `vy_l_ord < 0`, exercising the two-stage passive rebound + floor reaction so
        //      `vy_lo == 0.0` (never driven into floor) and `KE_after <= KE_before`!
        let spawn_cyl = |p: &mut FastDstPhysics, guid: u32, y: f32, vy: f32, rest: f32| {
            let h = p.create_body(Guid(guid));
            p.set_mass(h, 10.0);
            p.set_damping(h, 0.0);
            p.set_restitution(h, rest);
            p.set_collision_group(h, collision::CHARACTERS);
            p.set_collision_mask(h, collision::GROUND | collision::CHARACTERS);
            p.set_cylinder(h, 1.0, 0.25);
            p.teleport(h, Vec3::new(0.0, y, 0.0));
            p.set_vel(h, Vec3::new(0.0, vy, 0.0));
            h
        };

        for order_lower_first in [true, false] {
            // Case A: lo hits floor from y=0.01 at vy=-4.0 with e_lo=1.0, ground_rest=0.5 ->
            // at resolve_pair time, lo.pos.y == 0.0 (on floor!) and lo.vel.y == +2.0; hi sits at
            // y=0.25, vy=0.0, e_hi=0.0 (e_pair=0.0).
            let mut p = FastDstPhysics::new(PhysicsCalibration {
                gravity_y: 0.0,
                substeps_per_tick: 1,
                ground_restitution: 0.5,
                ..PhysicsCalibration::default()
            });
            let (lo, hi) = if order_lower_first {
                (
                    spawn_cyl(&mut p, 1, 0.01, -4.0, 1.0),
                    spawn_cyl(&mut p, 2, 0.25, 0.0, 0.0),
                )
            } else {
                let hi = spawn_cyl(&mut p, 1, 0.25, 0.0, 0.0);
                let lo = spawn_cyl(&mut p, 2, 0.01, -4.0, 1.0);
                (lo, hi)
            };
            let ke_before_pair = 0.5 * 10.0 * (2.0_f32.powi(2) + 0.0_f32.powi(2));
            let mut contacts = Vec::new();
            p.step(TICK_DT_F32, &mut contacts);
            let pl = p.get_position(lo);
            let vy_lo = p.get_velocity(lo).y;
            let vy_hi = p.get_velocity(hi).y;
            let ke_after = 0.5 * 10.0 * (vy_lo * vy_lo + vy_hi * vy_hi);
            assert!(
                pl.y.abs() <= 1e-5,
                "F-086 Case A: lo must be at floor y==0 during resolve_pair, got y={}",
                pl.y
            );
            assert!(
                (vy_lo - 1.0).abs() <= 1e-4 && (vy_hi - 1.0).abs() <= 1e-4,
                "F-086 Case A order_lower_first={order_lower_first}: expected (+1.0, +1.0), got ({vy_lo}, {vy_hi})"
            );
            assert!(
                ke_after <= ke_before_pair + 1e-4,
                "F-086 Case A energy injected: before={ke_before_pair} after={ke_after}"
            );

            // Case B: two-stage partial rebound + floor clamp (`vy_lo=+2.0` at `y==0` vs `vy_hi=-6.0`)
            for &(e_hi, exp_vy_hi) in &[(0.0_f32, 0.0_f32), (1.0_f32, 4.0_f32)] {
                let mut pb = FastDstPhysics::new(PhysicsCalibration {
                    gravity_y: 0.0,
                    substeps_per_tick: 1,
                    ground_restitution: 0.5,
                    ..PhysicsCalibration::default()
                });
                let (lo_b, hi_b) = if order_lower_first {
                    (
                        spawn_cyl(&mut pb, 1, 0.01, -4.0, 1.0),
                        spawn_cyl(&mut pb, 2, 0.45, -6.0, e_hi),
                    )
                } else {
                    let hi_b = spawn_cyl(&mut pb, 1, 0.45, -6.0, e_hi);
                    let lo_b = spawn_cyl(&mut pb, 2, 0.01, -4.0, 1.0);
                    (lo_b, hi_b)
                };
                let ke_b_before = 0.5 * 10.0 * (2.0_f32.powi(2) + (-6.0_f32).powi(2));
                pb.step(TICK_DT_F32, &mut contacts);
                let vy_lo_b = pb.get_velocity(lo_b).y;
                let vy_hi_b = pb.get_velocity(hi_b).y;
                let ke_b_after = 0.5 * 10.0 * (vy_lo_b * vy_lo_b + vy_hi_b * vy_hi_b);
                assert!(
                    vy_lo_b.abs() <= 1e-4 && (vy_hi_b - exp_vy_hi).abs() <= 1e-4,
                    "F-086 Case B (e={e_hi}, order={order_lower_first}): expected (0.0, {exp_vy_hi}), got ({vy_lo_b}, {vy_hi_b})"
                );
                assert!(
                    ke_b_after <= ke_b_before + 1e-4,
                    "F-086 Case B energy injected: before={ke_b_before} after={ke_b_after}"
                );
            }
        }

        // Case C: Real g=-40 floor bounce (`lo` at `y=0.01, vy=-4.0, e=1.0` -> after gravity+bounce
        // `lo.pos.y == 0.0, vy_lo == +2.3333`) into resting `hi` (`y=0.25, vy=0.0, e=0.0`)
        for order_lower_first in [true, false] {
            let mut p = FastDstPhysics::new(PhysicsCalibration {
                substeps_per_tick: 1,
                ground_restitution: 0.5,
                ..PhysicsCalibration::default()
            });
            let (lo, hi) = if order_lower_first {
                (
                    spawn_cyl(&mut p, 1, 0.01, -4.0, 1.0),
                    spawn_cyl(&mut p, 2, 0.25, 0.0, 0.0),
                )
            } else {
                let hi = spawn_cyl(&mut p, 1, 0.25, 0.0, 0.0);
                let lo = spawn_cyl(&mut p, 2, 0.01, -4.0, 1.0);
                (lo, hi)
            };
            let mut contacts = Vec::new();
            p.step(TICK_DT_F32 * 0.5, &mut contacts); // single 1/60s substep
            // Pre-pair: lo hits floor at vy = -4.0 - 40/60 = -4.6667 -> rebounds to +2.3333 at y=0;
            // hi falls to vy = -0.6667 -> equal-mass inelastic midpoint = (+2.3333 - 0.6667)/2 = +0.8333!
            let vy_lo = p.get_velocity(lo).y;
            let vy_hi = p.get_velocity(hi).y;
            assert!(
                (vy_lo - 0.8333333).abs() <= 1e-3 && (vy_hi - 0.8333333).abs() <= 1e-3,
                "F-086 Case C g=-40 ground-bounce order_lower_first={order_lower_first}: expected (+0.8333, +0.8333), got ({vy_lo}, {vy_hi})"
            );
        }
    }

    #[cfg(feature = "bullet3")]
    #[test]
    fn bullet3_f080_rounded_dynamic_stacks_parity() {
        let mut bt = Bullet3Backend::default();
        run_f080_rounded_dynamic_stacks_suite(&mut bt, "Bullet3");
    }

    // --- Round 8 Codex Review Regression Tests (F-080 small-radius stacks, F-096 grounded unequal overlaps) ---

    fn run_f080_small_radius_rounded_stacks_suite(p: &mut dyn PhysicsBackend, label: &str) {
        let mut contacts = Vec::new();
        let make_small_sph = |p: &mut dyn PhysicsBackend, guid: u32, r: f32, pos: Vec3| {
            let b = p.create_body(Guid(guid));
            p.set_mass(b, 10.0);
            p.set_damping(b, 0.0);
            p.set_restitution(b, 0.0);
            p.set_collision_group(b, collision::CHARACTERS);
            p.set_collision_mask(b, collision::GROUND | collision::CHARACTERS);
            p.set_sphere(b, r);
            p.teleport(b, pos);
            b
        };
        let make_small_cap = |p: &mut dyn PhysicsBackend, guid: u32, r: f32, h: f32, pos: Vec3| {
            let b = p.create_body(Guid(guid));
            p.set_mass(b, 10.0);
            p.set_damping(b, 0.0);
            p.set_restitution(b, 0.0);
            p.set_collision_group(b, collision::CHARACTERS);
            p.set_collision_mask(b, collision::GROUND | collision::CHARACTERS);
            p.set_capsule(b, r, h);
            p.teleport(b, pos);
            b
        };

        // Exact F-080 Round 8 repro: r = 0.015 dynamic spheres at y = 0 and y = 0.03 (both orders)
        let s_lo_a = make_small_sph(p, 1, 0.015, Vec3::new(0.0, 0.0, 0.0));
        let s_hi_a = make_small_sph(p, 2, 0.015, Vec3::new(0.0, 0.03, 0.0));

        let s_hi_b = make_small_sph(p, 3, 0.015, Vec3::new(5.0, 0.03, 0.0));
        let s_lo_b = make_small_sph(p, 4, 0.015, Vec3::new(5.0, 0.0, 0.0));

        // Small-radius dynamic capsules: r = 0.015, h = 0.03 at y = 0 and y = 0.06 (both orders)
        let c_lo_a = make_small_cap(p, 5, 0.015, 0.03, Vec3::new(10.0, 0.0, 0.0));
        let c_hi_a = make_small_cap(p, 6, 0.015, 0.03, Vec3::new(10.0, 0.06, 0.0));

        let c_hi_b = make_small_cap(p, 7, 0.015, 0.03, Vec3::new(15.0, 0.06, 0.0));
        let c_lo_b = make_small_cap(p, 8, 0.015, 0.03, Vec3::new(15.0, 0.0, 0.0));

        for t in 0..45 {
            p.step(TICK_DT_F32, &mut contacts);
            for &(name, lo, hi, base_x, exp_y) in &[
                ("smallSphA", s_lo_a, s_hi_a, 0.0_f32, 0.03_f32),
                ("smallSphB", s_lo_b, s_hi_b, 5.0_f32, 0.03_f32),
                ("smallCapA", c_lo_a, c_hi_a, 10.0_f32, 0.06_f32),
                ("smallCapB", c_lo_b, c_hi_b, 15.0_f32, 0.06_f32),
            ] {
                let pl = p.get_position(lo);
                let ph = p.get_position(hi);
                assert!(
                    pl.y.abs() <= 0.005
                        && (ph.y - exp_y).abs() <= 0.005
                        && (pl.x - base_x).abs() <= 0.005
                        && (ph.x - base_x).abs() <= 0.005,
                    "{label}: tick {t} {name} ejected/collapsed: lo={pl:?} hi={ph:?}"
                );
            }
        }
    }

    #[test]
    fn fast_f080_small_radius_stacks_and_f096_grounded_unequal_overlaps() {
        // 1. F-080: Small-radius (r = 0.015) sphere and capsule dynamic stacks under g = -40
        let mut p1 = FastDstPhysics::default();
        run_f080_small_radius_rounded_stacks_suite(&mut p1, "FastDst");

        // 2. F-080 stress: ultra-tiny r = 0.005 spheres (gravity step 0.0111u > r_sum = 0.01u!),
        //    3-body tiny r = 0.015 stack in reverse creation order (C, B, A), and r = 0.005 sphere
        //    on a dynamic cylinder — all MUST stay vertically stacked without sideways ejection.
        let mut p2 = FastDstPhysics::default();
        let mut contacts = Vec::new();
        let spawn_sph = |p: &mut FastDstPhysics, guid: u32, r: f32, pos: Vec3| {
            let b = p.create_body(Guid(guid));
            p.set_mass(b, 10.0);
            p.set_damping(b, 0.0);
            p.set_restitution(b, 0.0);
            p.set_collision_group(b, collision::CHARACTERS);
            p.set_collision_mask(b, collision::GROUND | collision::CHARACTERS);
            p.set_sphere(b, r);
            p.teleport(b, pos);
            b
        };
        let t_hi = spawn_sph(&mut p2, 1, 0.005, Vec3::new(0.0, 0.01, 0.0));
        let t_lo = spawn_sph(&mut p2, 2, 0.005, Vec3::new(0.0, 0.0, 0.0));

        let s3_top = spawn_sph(&mut p2, 3, 0.015, Vec3::new(5.0, 0.06, 0.0));
        let s3_mid = spawn_sph(&mut p2, 4, 0.015, Vec3::new(5.0, 0.03, 0.0));
        let s3_bot = spawn_sph(&mut p2, 5, 0.015, Vec3::new(5.0, 0.0, 0.0));

        let cyl_base = p2.create_body(Guid(6));
        p2.set_mass(cyl_base, 10.0);
        p2.set_damping(cyl_base, 0.0);
        p2.set_restitution(cyl_base, 0.0);
        p2.set_collision_group(cyl_base, collision::CHARACTERS);
        p2.set_collision_mask(cyl_base, collision::GROUND | collision::CHARACTERS);
        p2.set_cylinder(cyl_base, 0.5, 1.0);
        p2.teleport(cyl_base, Vec3::new(10.0, 0.0, 0.0));
        let tiny_on_cyl = spawn_sph(&mut p2, 7, 0.005, Vec3::new(10.0, 1.0, 0.0));

        for t in 0..45 {
            p2.step(TICK_DT_F32, &mut contacts);
            let p_tlo = p2.get_position(t_lo);
            let p_thi = p2.get_position(t_hi);
            assert!(
                p_tlo.y.abs() <= 1e-4
                    && (p_thi.y - 0.01).abs() <= 1e-4
                    && p_tlo.x.abs() <= 1e-4
                    && p_thi.x.abs() <= 1e-4,
                "tick {t} ultra-tiny r=0.005 stack failed: lo={p_tlo:?} hi={p_thi:?}"
            );
            let pb = p2.get_position(s3_bot);
            let pm = p2.get_position(s3_mid);
            let pt = p2.get_position(s3_top);
            assert!(
                pb.y.abs() <= 1e-3
                    && (pm.y - 0.03).abs() <= 1e-2
                    && (pt.y - 0.06).abs() <= 1.5e-2
                    && (pb.x - 5.0).abs() <= 1e-4
                    && (pm.x - 5.0).abs() <= 1e-4
                    && (pt.x - 5.0).abs() <= 1e-4,
                "tick {t} 3-body tiny stack ejected: bot={pb:?} mid={pm:?} top={pt:?}"
            );
            let pc = p2.get_position(tiny_on_cyl);
            assert!(
                (pc.y - 1.0).abs() <= 1e-4 && (pc.x - 10.0).abs() <= 1e-4,
                "tick {t} tiny sphere on cylinder ejected: {pc:?}"
            );
        }

        // 3. F-096: Two grounded dynamic unequal spheres (r = 1.0 and r = 0.1) at the same base
        //    `(0, 0, 0)` MUST separate horizontally (`d_xz == sqrt(1.1^2 - 0.9^2) == sqrt(0.4)`)
        //    and BOTH remain strictly grounded at `y == 0.0` (never lifted to `y = 0.2`), in BOTH
        //    creation orders, and likewise for grounded unequal Capsule(1.0, 1.0) vs Sphere(0.1).
        let expected_dxz = (1.1_f32 * 1.1 - 0.9 * 0.9).sqrt();
        for big_first in [true, false] {
            let mut p = FastDstPhysics::default();
            let (big, small) = if big_first {
                (
                    spawn_sph(&mut p, 1, 1.0, Vec3::ZERO),
                    spawn_sph(&mut p, 2, 0.1, Vec3::ZERO),
                )
            } else {
                let small = spawn_sph(&mut p, 1, 0.1, Vec3::ZERO);
                let big = spawn_sph(&mut p, 2, 1.0, Vec3::ZERO);
                (big, small)
            };
            p.step(TICK_DT_F32, &mut contacts);
            let pb = p.get_position(big);
            let ps = p.get_position(small);
            let sep_xz = (pb.x - ps.x).hypot(pb.z - ps.z);
            assert!(
                pb.y.abs() <= 1e-5 && ps.y.abs() <= 1e-5,
                "F-096 big_first={big_first}: grounded unequal spheres lifted vertically: big={pb:?} small={ps:?}"
            );
            assert!(
                (sep_xz - expected_dxz).abs() <= 1e-3,
                "F-096 big_first={big_first}: expected horizontal separation {expected_dxz}, got {sep_xz} (big={pb:?}, small={ps:?})"
            );

            // Also verify Capsule(r=1.0, h=1.0) vs Sphere(r=0.1) both grounded at `(0, 0, 0)`
            let mut pc = FastDstPhysics::default();
            let make_big_cap = |p: &mut FastDstPhysics, guid: u32| {
                let b = p.create_body(Guid(guid));
                p.set_mass(b, 10.0);
                p.set_damping(b, 0.0);
                p.set_restitution(b, 0.0);
                p.set_collision_group(b, collision::CHARACTERS);
                p.set_collision_mask(b, collision::GROUND | collision::CHARACTERS);
                p.set_capsule(b, 1.0, 1.0);
                p.teleport(b, Vec3::ZERO);
                b
            };
            let (cap_b, sph_s) = if big_first {
                (make_big_cap(&mut pc, 1), spawn_sph(&mut pc, 2, 0.1, Vec3::ZERO))
            } else {
                let sph_s = spawn_sph(&mut pc, 1, 0.1, Vec3::ZERO);
                let cap_b = make_big_cap(&mut pc, 2);
                (cap_b, sph_s)
            };
            pc.step(TICK_DT_F32, &mut contacts);
            let pcb = pc.get_position(cap_b);
            let pcs = pc.get_position(sph_s);
            let csep_xz = (pcb.x - pcs.x).hypot(pcb.z - pcs.z);
            assert!(
                pcb.y.abs() <= 1e-5 && pcs.y.abs() <= 1e-5 && (csep_xz - expected_dxz).abs() <= 1e-3,
                "F-096 capsule/sphere big_first={big_first}: cap={pcb:?} sph={pcs:?} sep={csep_xz}"
            );
        }
    }

    #[cfg(feature = "bullet3")]
    #[test]
    fn bullet3_f080_small_radius_rounded_stacks_parity() {
        let mut bt = Bullet3Backend::default();
        run_f080_small_radius_rounded_stacks_suite(&mut bt, "Bullet3");
    }

    // --- Round 9 Codex Review Regression Tests (F-080 mixed 3-body cyl+tiny-spheres, F-097 shallow compression) ---

    fn run_f080_mixed_cyl_tiny_spheres_suite(p: &mut dyn PhysicsBackend, label: &str) {
        let mut contacts = Vec::new();
        let make_cyl = |p: &mut dyn PhysicsBackend, guid: u32, pos: Vec3| {
            let b = p.create_body(Guid(guid));
            p.set_mass(b, 10.0);
            p.set_damping(b, 0.0);
            p.set_restitution(b, 0.0);
            p.set_collision_group(b, collision::CHARACTERS);
            p.set_collision_mask(b, collision::GROUND | collision::CHARACTERS);
            p.set_cylinder(b, 0.5, 1.0);
            p.teleport(b, pos);
            b
        };
        let make_sph = |p: &mut dyn PhysicsBackend, guid: u32, pos: Vec3| {
            let b = p.create_body(Guid(guid));
            p.set_mass(b, 10.0);
            p.set_damping(b, 0.0);
            p.set_restitution(b, 0.0);
            p.set_collision_group(b, collision::CHARACTERS);
            p.set_collision_mask(b, collision::GROUND | collision::CHARACTERS);
            p.set_sphere(b, 0.005);
            p.teleport(b, pos);
            b
        };

        // Exact F-080 Round 9 repro: equal-mass grounded dynamic cylinder (r=0.5, h=1.0) +
        // two r=0.005 spheres at y=1.0 and y=1.01, in BOTH bottom-up and top-down creation orders.
        let cyl_a = make_cyl(p, 1, Vec3::new(0.0, 0.0, 0.0));
        let s1_a = make_sph(p, 2, Vec3::new(0.0, 1.0, 0.0));
        let s2_a = make_sph(p, 3, Vec3::new(0.0, 1.01, 0.0));

        let s2_b = make_sph(p, 4, Vec3::new(10.0, 1.01, 0.0));
        let s1_b = make_sph(p, 5, Vec3::new(10.0, 1.0, 0.0));
        let cyl_b = make_cyl(p, 6, Vec3::new(10.0, 0.0, 0.0));

        for t in 0..45 {
            p.step(TICK_DT_F32, &mut contacts);
            for &(name, cyl, s1, s2, base_x) in &[
                ("bottomUp", cyl_a, s1_a, s2_a, 0.0_f32),
                ("topDown", cyl_b, s1_b, s2_b, 10.0_f32),
            ] {
                let pc = p.get_position(cyl);
                let p1 = p.get_position(s1);
                let p2 = p.get_position(s2);
                let r_cyl = (pc.x - base_x).hypot(pc.z);
                let r_s1 = (p1.x - base_x).hypot(p1.z);
                let r_s2 = (p2.x - base_x).hypot(p2.z);
                // Nominal bases are cyl=0.0, s1=1.0, s2=1.01 (0.01 sphere-to-sphere spacing).
                // Under g=-40 over a 1/60s substep (0.01111u gravity drop), 2 Gauss-Seidel passes
                // on a top-down 3-body equal-mass stack converge to s1=1.0 and s2-s1 ≈ 0.005
                // (pairwise penetration <= 0.006u, strictly positive and non-inverted), while
                // Bullet3 ERP=0.2 settles within <= 0.003u ground penetration and <= 0.006u
                // pairwise compression. All three bodies must stay within 1e-3 radial XZ (`F-102`).
                assert!(
                    pc.y.abs() <= 0.003
                        && (p1.y - (pc.y + 1.0)).abs() <= 0.006
                        && (p2.y - p1.y) >= 0.004
                        && (p2.y - p1.y) <= 0.014
                        && r_cyl <= 1e-3
                        && r_s1 <= 1e-3
                        && r_s2 <= 1e-3,
                    "{label}: tick {t} {name} mixed cyl+2*tiny-sph failed vertical/radial bounds: cyl={pc:?} s1={p1:?} s2={p2:?} radial=({r_cyl},{r_s1},{r_s2})"
                );
            }
        }
    }

    #[test]
    fn fast_f080_mixed_cyl_tiny_stack_and_f097_shallow_compressed_stacks() {
        // 1. F-080: Mixed 3-body cylinder + two r=0.005 spheres in BOTH creation orders
        let mut p1 = FastDstPhysics::default();
        run_f080_mixed_cyl_tiny_spheres_suite(&mut p1, "FastDst");

        // 2. F-097: Slightly compressed aligned sphere stacks (r = 0.5 at y = 0 and y = 0.99,
        //    0.01 initial penetration with NO prior contact history) in BOTH creation orders AND
        //    after teleporting into compressed placement -> MUST resolve vertically to y = 1.0
        //    with zero sideways drift, while near-grounded unequal overlap (`r=1.0` at `y=0.002`
        //    vs `r=0.1` at `y=0.0`, and swapped) STILL resolves horizontally!
        let mut contacts = Vec::new();
        let spawn_sph = |p: &mut FastDstPhysics, guid: u32, r: f32, pos: Vec3| {
            let b = p.create_body(Guid(guid));
            p.set_mass(b, 10.0);
            p.set_damping(b, 0.0);
            p.set_restitution(b, 0.0);
            p.set_collision_group(b, collision::CHARACTERS);
            p.set_collision_mask(b, collision::GROUND | collision::CHARACTERS);
            p.set_sphere(b, r);
            p.teleport(b, pos);
            b
        };

        for lower_first in [true, false] {
            let mut p = FastDstPhysics::default();
            let (lo, hi) = if lower_first {
                (
                    spawn_sph(&mut p, 1, 0.5, Vec3::new(0.0, 0.0, 0.0)),
                    spawn_sph(&mut p, 2, 0.5, Vec3::new(0.0, 0.99, 0.0)),
                )
            } else {
                let hi = spawn_sph(&mut p, 1, 0.5, Vec3::new(0.0, 0.99, 0.0));
                let lo = spawn_sph(&mut p, 2, 0.5, Vec3::new(0.0, 0.0, 0.0));
                (lo, hi)
            };
            for t in 0..30 {
                p.step(TICK_DT_F32, &mut contacts);
                let pl = p.get_position(lo);
                let ph = p.get_position(hi);
                assert!(
                    pl.y.abs() <= 1e-4
                        && (ph.y - 1.0).abs() <= 0.015
                        && pl.x.abs() <= 1e-4
                        && ph.x.abs() <= 1e-4,
                    "F-097 lower_first={lower_first} tick {t}: compressed stack ejected: lo={pl:?} hi={ph:?}"
                );
            }

            // Teleport hi away (clearing stack history) then teleport right back into compressed
            // y = 0.99 placement -> MUST again resolve vertically!
            p.teleport(hi, Vec3::new(10.0, 0.0, 0.0));
            p.step(TICK_DT_F32, &mut contacts);
            p.teleport(hi, Vec3::new(0.0, 0.99, 0.0));
            p.set_vel(hi, Vec3::ZERO);
            for t in 0..30 {
                p.step(TICK_DT_F32, &mut contacts);
                let pl = p.get_position(lo);
                let ph = p.get_position(hi);
                assert!(
                    pl.y.abs() <= 1e-4
                        && (ph.y - 1.0).abs() <= 0.015
                        && pl.x.abs() <= 1e-4
                        && ph.x.abs() <= 1e-4,
                    "F-097 teleport lower_first={lower_first} tick {t}: lo={pl:?} hi={ph:?}"
                );
            }
        }

        // Near-grounded unequal overlaps (`r = 1.0` at `y = 0.002` vs `r = 0.1` at `y = 0.0`, and
        // `r = 1.0` at `y = 0.0` vs `r = 0.1` at `y = 0.002`) MUST still separate horizontally!
        for &(y_big, y_small) in &[(0.002_f32, 0.0_f32), (0.0_f32, 0.002_f32)] {
            let mut p = FastDstPhysics::default();
            let big = spawn_sph(&mut p, 1, 1.0, Vec3::new(0.0, y_big, 0.0));
            let small = spawn_sph(&mut p, 2, 0.1, Vec3::new(0.0, y_small, 0.0));
            p.step(TICK_DT_F32, &mut contacts);
            let pb = p.get_position(big);
            let ps = p.get_position(small);
            let sep_xz = (pb.x - ps.x).hypot(pb.z - ps.z);
            assert!(
                pb.y <= 0.01 && ps.y <= 0.01 && sep_xz > 0.5,
                "near-grounded unequal overlap ({y_big}, {y_small}) should separate horizontally: big={pb:?} small={ps:?}"
            );
        }
    }

    #[cfg(feature = "bullet3")]
    #[test]
    fn bullet3_f080_mixed_cyl_tiny_stack_parity() {
        let mut bt = Bullet3Backend::default();
        run_f080_mixed_cyl_tiny_spheres_suite(&mut bt, "Bullet3");
    }
}
