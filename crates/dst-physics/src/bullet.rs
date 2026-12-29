//! Native Bullet3 C++ backend (`--features bullet3`) wrapping `cpp/bullet_bridge.cpp`.
//!
//! Each [`Bullet3Backend`] owns an isolated heap-allocated `btDiscreteDynamicsWorld` with
//! deterministic solver flags (`SOLVER_RANDOMIZE_ORDER` and `SOLVER_USE_WARMSTARTING` cleared),
//! safe to run concurrently on separate OS threads (`Send`, not `Sync`).

use crate::{BodyHandle, ContactEvent, PhysicsBackend, PhysicsCalibration};
use dst_core::{Guid, TileWallSegment, Vec3};
use std::ffi::c_void;

#[repr(C)]
#[derive(Clone, Copy)]
struct CCalibration {
    gravity_y: f32,
    substeps_per_tick: u32,
    ground_restitution: f32,
    ground_friction: f32,
    collision_margin: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CContactEvent {
    guid_a: u32,
    guid_b: u32,
    pos_a: [f32; 3],
    pos_b: [f32; 3],
    normal_b: [f32; 3],
    lifetime_in_frames: i32,
    pre_vel_a: [f32; 3],
    pre_vel_b: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CTileWallSegment {
    ax: f32,
    az: f32,
    bx: f32,
    bz: f32,
    height: f32,
}

extern "C" {
    fn dst_bt_world_new(cal: *const CCalibration) -> *mut c_void;
    fn dst_bt_world_free(w: *mut c_void);

    fn dst_bt_create_body(w: *mut c_void, guid: u32) -> u32;
    fn dst_bt_remove_body(w: *mut c_void, h: u32);

    fn dst_bt_set_capsule(w: *mut c_void, h: u32, radius: f32, height: f32);
    fn dst_bt_set_cylinder(w: *mut c_void, h: u32, radius: f32, height: f32);
    fn dst_bt_set_sphere(w: *mut c_void, h: u32, radius: f32);
    fn dst_bt_set_triangle_mesh(w: *mut c_void, h: u32, flat_xyz: *const f32, len: usize);
    fn dst_bt_get_radius(w: *const c_void, h: u32) -> f32;
    fn dst_bt_get_height(w: *const c_void, h: u32) -> f32;

    fn dst_bt_set_mass(w: *mut c_void, h: u32, mass: f32);
    fn dst_bt_get_mass(w: *const c_void, h: u32) -> f32;
    fn dst_bt_set_temp_mass0(w: *mut c_void, h: u32, temp_zero: bool);
    fn dst_bt_set_friction(w: *mut c_void, h: u32, friction: f32);
    fn dst_bt_set_damping(w: *mut c_void, h: u32, damping: f32);
    fn dst_bt_set_restitution(w: *mut c_void, h: u32, restitution: f32);

    fn dst_bt_set_collision_group(w: *mut c_void, h: u32, group: u32);
    fn dst_bt_get_collision_group(w: *const c_void, h: u32) -> u32;
    fn dst_bt_set_collision_mask(w: *mut c_void, h: u32, mask: u32);
    fn dst_bt_get_collision_mask(w: *const c_void, h: u32) -> u32;
    fn dst_bt_set_local_collision_mask(w: *mut c_void, h: u32, has_mask: bool, mask: u32);
    fn dst_bt_set_collides(w: *mut c_void, h: u32, collides: bool);
    fn dst_bt_set_active(w: *mut c_void, h: u32, active: bool);
    fn dst_bt_is_active(w: *const c_void, h: u32) -> bool;
    fn dst_bt_set_dont_remove_on_sleep(w: *mut c_void, h: u32, keep: bool);
    fn dst_bt_set_has_collision_callback(w: *mut c_void, h: u32, enabled: bool);
    fn dst_bt_disable_sleep_deactivation(w: *mut c_void, h: u32);

    fn dst_bt_set_rotation_rad(w: *mut c_void, h: u32, yaw_rad: f32);
    fn dst_bt_teleport(w: *mut c_void, h: u32, x: f32, y: f32, z: f32);
    fn dst_bt_get_position(w: *const c_void, h: u32, out: *mut f32);

    fn dst_bt_set_motor_vel(w: *mut c_void, h: u32, lx: f32, ly: f32, lz: f32);
    fn dst_bt_get_motor_vel(w: *const c_void, h: u32, out: *mut f32);
    fn dst_bt_get_motor_speed(w: *const c_void, h: u32) -> f32;
    fn dst_bt_set_motor_vel_override(w: *mut c_void, h: u32, lx: f32, ly: f32, lz: f32);
    fn dst_bt_clear_motor_vel_override(w: *mut c_void, h: u32);
    fn dst_bt_set_motor_vel_external(w: *mut c_void, h: u32, wx: f32, wy: f32, wz: f32);
    fn dst_bt_set_vel(w: *mut c_void, h: u32, wx: f32, wy: f32, wz: f32);
    fn dst_bt_get_velocity(w: *const c_void, h: u32, out: *mut f32);
    fn dst_bt_stop(w: *mut c_void, h: u32);

    fn dst_bt_constrain_to(w: *mut c_void, h: u32, has_target: bool, target: u32);
    fn dst_bt_p2p_constrain_to(w: *mut c_void, h: u32, has_target: bool, target: u32);
    fn dst_bt_set_p2p_pivots(
        w: *mut c_void,
        h: u32,
        ax: f32,
        ay: f32,
        az: f32,
        bx: f32,
        by: f32,
        bz: f32,
    );

    fn dst_bt_set_world_tile_walls(
        w: *mut c_void,
        world_guid: u32,
        collision_group: u32,
        segs: *const CTileWallSegment,
        count: usize,
    );

    fn dst_bt_step(w: *mut c_void, dt: f32) -> usize;
    fn dst_bt_contacts_ptr(w: *const c_void) -> *const CContactEvent;
}

/// Native Bullet3 C++ physics backend implementing [`PhysicsBackend`].
pub struct Bullet3Backend {
    ptr: *mut c_void,
    cal: PhysicsCalibration,
}

// SAFETY: Each `DstBulletWorld` owns all its Bullet3 heap allocations exclusively (no shared mutable globals).
unsafe impl Send for Bullet3Backend {}

impl Default for Bullet3Backend {
    fn default() -> Self {
        Self::new(PhysicsCalibration::default())
    }
}

impl Bullet3Backend {
    pub fn new(cal: PhysicsCalibration) -> Self {
        let c_cal = CCalibration {
            gravity_y: cal.gravity_y,
            substeps_per_tick: cal.substeps_per_tick,
            ground_restitution: cal.ground_restitution,
            ground_friction: cal.ground_friction,
            collision_margin: cal.collision_margin,
        };
        let ptr = unsafe { dst_bt_world_new(&c_cal) };
        assert!(!ptr.is_null(), "dst_bt_world_new returned null");
        Self { ptr, cal }
    }

    pub fn calibration(&self) -> PhysicsCalibration {
        self.cal
    }
}

impl Drop for Bullet3Backend {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { dst_bt_world_free(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

impl PhysicsBackend for Bullet3Backend {
    fn create_body(&mut self, guid: Guid) -> BodyHandle {
        BodyHandle(unsafe { dst_bt_create_body(self.ptr, guid.raw()) })
    }

    fn remove_body(&mut self, handle: BodyHandle) {
        unsafe { dst_bt_remove_body(self.ptr, handle.0) };
    }

    fn set_capsule(&mut self, h: BodyHandle, radius: f32, height: f32) {
        unsafe { dst_bt_set_capsule(self.ptr, h.0, radius, height) };
    }

    fn set_cylinder(&mut self, h: BodyHandle, radius: f32, height: f32) {
        unsafe { dst_bt_set_cylinder(self.ptr, h.0, radius, height) };
    }

    fn set_sphere(&mut self, h: BodyHandle, radius: f32) {
        unsafe { dst_bt_set_sphere(self.ptr, h.0, radius) };
    }

    fn set_triangle_mesh(&mut self, h: BodyHandle, flat_xyz: &[f32]) {
        unsafe { dst_bt_set_triangle_mesh(self.ptr, h.0, flat_xyz.as_ptr(), flat_xyz.len()) };
    }

    fn get_radius(&self, h: BodyHandle) -> f32 {
        unsafe { dst_bt_get_radius(self.ptr, h.0) }
    }

    fn get_height(&self, h: BodyHandle) -> f32 {
        unsafe { dst_bt_get_height(self.ptr, h.0) }
    }

    fn set_mass(&mut self, h: BodyHandle, mass: f32) {
        unsafe { dst_bt_set_mass(self.ptr, h.0, mass) };
    }

    fn get_mass(&self, h: BodyHandle) -> f32 {
        unsafe { dst_bt_get_mass(self.ptr, h.0) }
    }

    fn set_temp_mass0(&mut self, h: BodyHandle, temp_zero: bool) {
        unsafe { dst_bt_set_temp_mass0(self.ptr, h.0, temp_zero) };
    }

    fn set_friction(&mut self, h: BodyHandle, friction: f32) {
        unsafe { dst_bt_set_friction(self.ptr, h.0, friction) };
    }

    fn set_damping(&mut self, h: BodyHandle, damping: f32) {
        unsafe { dst_bt_set_damping(self.ptr, h.0, damping) };
    }

    fn set_restitution(&mut self, h: BodyHandle, restitution: f32) {
        unsafe { dst_bt_set_restitution(self.ptr, h.0, restitution) };
    }

    fn set_collision_group(&mut self, h: BodyHandle, group: u32) {
        unsafe { dst_bt_set_collision_group(self.ptr, h.0, group) };
    }

    fn get_collision_group(&self, h: BodyHandle) -> u32 {
        unsafe { dst_bt_get_collision_group(self.ptr, h.0) }
    }

    fn set_collision_mask(&mut self, h: BodyHandle, mask: u32) {
        unsafe { dst_bt_set_collision_mask(self.ptr, h.0, mask) };
    }

    fn get_collision_mask(&self, h: BodyHandle) -> u32 {
        unsafe { dst_bt_get_collision_mask(self.ptr, h.0) }
    }

    fn set_local_collision_mask(&mut self, h: BodyHandle, mask: Option<u32>) {
        unsafe {
            dst_bt_set_local_collision_mask(self.ptr, h.0, mask.is_some(), mask.unwrap_or(0))
        };
    }

    fn set_collides(&mut self, h: BodyHandle, collides: bool) {
        unsafe { dst_bt_set_collides(self.ptr, h.0, collides) };
    }

    fn set_active(&mut self, h: BodyHandle, active: bool) {
        unsafe { dst_bt_set_active(self.ptr, h.0, active) };
    }

    fn is_active(&self, h: BodyHandle) -> bool {
        unsafe { dst_bt_is_active(self.ptr, h.0) }
    }

    fn set_dont_remove_on_sleep(&mut self, h: BodyHandle, keep: bool) {
        unsafe { dst_bt_set_dont_remove_on_sleep(self.ptr, h.0, keep) };
    }

    fn set_has_collision_callback(&mut self, h: BodyHandle, enabled: bool) {
        unsafe { dst_bt_set_has_collision_callback(self.ptr, h.0, enabled) };
    }

    fn disable_sleep_deactivation(&mut self, h: BodyHandle) {
        unsafe { dst_bt_disable_sleep_deactivation(self.ptr, h.0) };
    }

    fn set_rotation_rad(&mut self, h: BodyHandle, yaw_rad: f32) {
        unsafe { dst_bt_set_rotation_rad(self.ptr, h.0, yaw_rad) };
    }

    fn teleport(&mut self, h: BodyHandle, pos: Vec3) {
        unsafe { dst_bt_teleport(self.ptr, h.0, pos.x, pos.y, pos.z) };
    }

    fn get_position(&self, h: BodyHandle) -> Vec3 {
        let mut out = [0.0f32; 3];
        unsafe { dst_bt_get_position(self.ptr, h.0, out.as_mut_ptr()) };
        Vec3::new(out[0], out[1], out[2])
    }

    fn set_motor_vel(&mut self, h: BodyHandle, local_vel: Vec3) {
        unsafe { dst_bt_set_motor_vel(self.ptr, h.0, local_vel.x, local_vel.y, local_vel.z) };
    }

    fn get_motor_vel(&self, h: BodyHandle) -> Vec3 {
        let mut out = [0.0f32; 3];
        unsafe { dst_bt_get_motor_vel(self.ptr, h.0, out.as_mut_ptr()) };
        Vec3::new(out[0], out[1], out[2])
    }

    fn get_motor_speed(&self, h: BodyHandle) -> f32 {
        unsafe { dst_bt_get_motor_speed(self.ptr, h.0) }
    }

    fn set_motor_vel_override(&mut self, h: BodyHandle, local_vel: Vec3) {
        unsafe {
            dst_bt_set_motor_vel_override(self.ptr, h.0, local_vel.x, local_vel.y, local_vel.z)
        };
    }

    fn clear_motor_vel_override(&mut self, h: BodyHandle) {
        unsafe { dst_bt_clear_motor_vel_override(self.ptr, h.0) };
    }

    fn set_motor_vel_external(&mut self, h: BodyHandle, world_vel: Vec3) {
        unsafe {
            dst_bt_set_motor_vel_external(self.ptr, h.0, world_vel.x, world_vel.y, world_vel.z)
        };
    }

    fn set_vel(&mut self, h: BodyHandle, world_vel: Vec3) {
        unsafe { dst_bt_set_vel(self.ptr, h.0, world_vel.x, world_vel.y, world_vel.z) };
    }

    fn get_velocity(&self, h: BodyHandle) -> Vec3 {
        let mut out = [0.0f32; 3];
        unsafe { dst_bt_get_velocity(self.ptr, h.0, out.as_mut_ptr()) };
        Vec3::new(out[0], out[1], out[2])
    }

    fn stop(&mut self, h: BodyHandle) {
        unsafe { dst_bt_stop(self.ptr, h.0) };
    }

    fn constrain_to(&mut self, h: BodyHandle, target: Option<BodyHandle>) {
        unsafe {
            dst_bt_constrain_to(
                self.ptr,
                h.0,
                target.is_some(),
                target.map_or(0, |t| t.0),
            )
        };
    }

    fn p2p_constrain_to(&mut self, h: BodyHandle, target: Option<BodyHandle>) {
        unsafe {
            dst_bt_p2p_constrain_to(
                self.ptr,
                h.0,
                target.is_some(),
                target.map_or(0, |t| t.0),
            )
        };
    }

    fn set_p2p_pivots(&mut self, h: BodyHandle, pivot_a: Vec3, pivot_b: Vec3) {
        unsafe {
            dst_bt_set_p2p_pivots(
                self.ptr,
                h.0,
                pivot_a.x,
                pivot_a.y,
                pivot_a.z,
                pivot_b.x,
                pivot_b.y,
                pivot_b.z,
            )
        };
    }

    fn set_world_tile_walls(
        &mut self,
        world_guid: Guid,
        collision_group: u32,
        segments: &[TileWallSegment],
    ) {
        let c_segs: Vec<CTileWallSegment> = segments
            .iter()
            .map(|s| CTileWallSegment {
                ax: s.ax,
                az: s.az,
                bx: s.bx,
                bz: s.bz,
                height: s.height,
            })
            .collect();
        let ptr = if c_segs.is_empty() {
            std::ptr::null()
        } else {
            c_segs.as_ptr()
        };
        unsafe {
            dst_bt_set_world_tile_walls(self.ptr, world_guid.raw(), collision_group, ptr, c_segs.len())
        };
    }

    fn step(&mut self, dt: f32, out_contacts: &mut Vec<ContactEvent>) {
        out_contacts.clear();
        let n = unsafe { dst_bt_step(self.ptr, dt) };
        if n == 0 {
            return;
        }
        let ptr = unsafe { dst_bt_contacts_ptr(self.ptr) };
        if ptr.is_null() {
            return;
        }
        let slice = unsafe { std::slice::from_raw_parts(ptr, n) };
        out_contacts.reserve(n);
        for c in slice {
            out_contacts.push(ContactEvent {
                guid_a: Guid(c.guid_a),
                guid_b: Guid(c.guid_b),
                world_pos_on_a: Vec3::new(c.pos_a[0], c.pos_a[1], c.pos_a[2]),
                world_pos_on_b: Vec3::new(c.pos_b[0], c.pos_b[1], c.pos_b[2]),
                world_normal_on_b: Vec3::new(c.normal_b[0], c.normal_b[1], c.normal_b[2]),
                lifetime_in_frames: c.lifetime_in_frames,
                pre_vel_a: Vec3::new(c.pre_vel_a[0], c.pre_vel_a[1], c.pre_vel_a[2]),
                pre_vel_b: Vec3::new(c.pre_vel_b[0], c.pre_vel_b[1], c.pre_vel_b[2]),
            });
        }
    }
}
