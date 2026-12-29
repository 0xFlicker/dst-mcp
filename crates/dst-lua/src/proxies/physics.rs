use crate::host::HostState;
use crate::lunar::export_lunar_class;
use crate::proxies::entity::EntityProxy;
use dst_core::{Guid, Vec3, TILE_SCALE};
use dst_physics::BodyHandle;
use mlua::{Lua, MultiValue, Table, UserData, UserDataMethods, Value};
use std::cell::RefCell;
use std::rc::Rc;

fn or_mask_varargs(args: MultiValue) -> u32 {
    let mut mask = 0u32;
    for v in args {
        match v {
            Value::Integer(n) => mask |= n as u32,
            Value::Number(n) => mask |= (n as i64) as u32,
            _ => {}
        }
    }
    mask
}

fn resolve_target_body(st: &HostState, val: Value) -> Option<BodyHandle> {
    let guid = match val {
        Value::Nil => return None,
        Value::UserData(ud) => ud.borrow::<EntityProxy>().ok().map(|p| p.guid)?,
        Value::Table(t) => Guid(t.raw_get::<u32>("GUID").ok()?),
        Value::Integer(n) if n > 0 => Guid(n as u32),
        Value::Number(n) if n > 0.0 => Guid(n as u32),
        _ => return None,
    };
    st.entities.get(guid).and_then(|r| r.physics_body)
}

/// `Physics` native entity component (`inst.Physics`, 46 Mach-O methods backed by `dst_physics::PhysicsBackend`).
#[derive(Clone)]
pub struct PhysicsProxy {
    pub guid: Guid,
    pub state: Rc<RefCell<HostState>>,
}

impl PhysicsProxy {
    #[inline]
    fn body(&self, st: &HostState) -> Option<BodyHandle> {
        st.entities.get(self.guid).and_then(|r| r.physics_body)
    }
}

impl UserData for PhysicsProxy {
    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        // --- Shape & Material ---
        methods.add_method("SetCapsule", |_, this, (radius, height): (f64, f64)| {
            let mut st = this.state.borrow_mut();
            if let Some(h) = this.body(&st) {
                st.physics.set_capsule(h, radius as f32, height as f32);
            }
            Ok(())
        });

        methods.add_method("SetCylinder", |_, this, (radius, height): (f64, f64)| {
            let mut st = this.state.borrow_mut();
            if let Some(h) = this.body(&st) {
                st.physics.set_cylinder(h, radius as f32, height as f32);
            }
            Ok(())
        });

        methods.add_method("SetSphere", |_, this, radius: f64| {
            let mut st = this.state.borrow_mut();
            if let Some(h) = this.body(&st) {
                st.physics.set_sphere(h, radius as f32);
            }
            Ok(())
        });

        methods.add_method("SetTriangleMesh", |_, this, tbl: Table| {
            let mut flat = Vec::with_capacity(tbl.raw_len());
            for v in tbl.sequence_values::<f64>() {
                flat.push(v? as f32);
            }
            let mut st = this.state.borrow_mut();
            if let Some(h) = this.body(&st) {
                st.physics.set_triangle_mesh(h, &flat);
            }
            Ok(())
        });

        methods.add_method("GetRadius", |_, this, ()| {
            let st = this.state.borrow();
            Ok(this
                .body(&st)
                .map(|h| st.physics.get_radius(h) as f64)
                .unwrap_or(0.0))
        });

        methods.add_method("GetHeight", |_, this, ()| {
            let st = this.state.borrow();
            Ok(this
                .body(&st)
                .map(|h| st.physics.get_height(h) as f64)
                .unwrap_or(0.0))
        });

        methods.add_method("SetMass", |_, this, mass: f64| {
            let mut st = this.state.borrow_mut();
            if let Some(h) = this.body(&st) {
                st.physics.set_mass(h, mass as f32);
            }
            Ok(())
        });

        methods.add_method("GetMass", |_, this, ()| {
            let st = this.state.borrow();
            Ok(this
                .body(&st)
                .map(|h| st.physics.get_mass(h) as f64)
                .unwrap_or(0.0))
        });

        methods.add_method("SetTempMass0", |_, this, temp_zero: bool| {
            let mut st = this.state.borrow_mut();
            if let Some(h) = this.body(&st) {
                st.physics.set_temp_mass0(h, temp_zero);
            }
            Ok(())
        });

        methods.add_method("SetFriction", |_, this, friction: f64| {
            let mut st = this.state.borrow_mut();
            if let Some(h) = this.body(&st) {
                st.physics.set_friction(h, friction as f32);
            }
            Ok(())
        });

        methods.add_method("SetDamping", |_, this, damping: f64| {
            let mut st = this.state.borrow_mut();
            if let Some(h) = this.body(&st) {
                st.physics.set_damping(h, damping as f32);
            }
            Ok(())
        });

        methods.add_method("SetRestitution", |_, this, restitution: f64| {
            let mut st = this.state.borrow_mut();
            if let Some(h) = this.body(&st) {
                st.physics.set_restitution(h, restitution as f32);
            }
            Ok(())
        });

        // --- Collision Filtering & Lifecycle ---
        methods.add_method("SetCollisionGroup", |_, this, group: u32| {
            let mut st = this.state.borrow_mut();
            if let Some(h) = this.body(&st) {
                st.physics.set_collision_group(h, group);
            }
            Ok(())
        });

        methods.add_method("GetCollisionGroup", |_, this, ()| {
            let st = this.state.borrow();
            Ok(this
                .body(&st)
                .map(|h| st.physics.get_collision_group(h))
                .unwrap_or(0))
        });

        methods.add_method("SetCollisionMask", |_, this, args: MultiValue| {
            let mask = or_mask_varargs(args);
            let mut st = this.state.borrow_mut();
            if let Some(h) = this.body(&st) {
                st.physics.set_collision_mask(h, mask);
            }
            Ok(())
        });

        methods.add_method("ClearCollisionMask", |_, this, ()| {
            let mut st = this.state.borrow_mut();
            if let Some(h) = this.body(&st) {
                st.physics.set_collision_mask(h, 0);
            }
            Ok(())
        });

        methods.add_method("GetCollisionMask", |_, this, ()| {
            let st = this.state.borrow();
            Ok(this
                .body(&st)
                .map(|h| st.physics.get_collision_mask(h))
                .unwrap_or(0))
        });

        methods.add_method("CollidesWith", |_, this, bit: u32| {
            let mut st = this.state.borrow_mut();
            if let Some(h) = this.body(&st) {
                let cur = st.physics.get_collision_mask(h);
                st.physics.set_collision_mask(h, cur | bit);
            }
            Ok(())
        });

        methods.add_method("ClearCollidesWith", |_, this, bit: u32| {
            let mut st = this.state.borrow_mut();
            if let Some(h) = this.body(&st) {
                let cur = st.physics.get_collision_mask(h);
                st.physics.set_collision_mask(h, cur & !bit);
            }
            Ok(())
        });

        methods.add_method("SetLocalCollisionMask", |_, this, args: MultiValue| {
            let mask = or_mask_varargs(args);
            let mut st = this.state.borrow_mut();
            if let Some(h) = this.body(&st) {
                st.physics.set_local_collision_mask(h, Some(mask));
            }
            Ok(())
        });

        methods.add_method("ClearLocalCollisionMask", |_, this, ()| {
            let mut st = this.state.borrow_mut();
            if let Some(h) = this.body(&st) {
                st.physics.set_local_collision_mask(h, None);
            }
            Ok(())
        });

        methods.add_method("SetCollides", |_, this, collides: bool| {
            let mut st = this.state.borrow_mut();
            if let Some(h) = this.body(&st) {
                st.physics.set_collides(h, collides);
            }
            Ok(())
        });

        methods.add_method("SetActive", |_, this, active: bool| {
            let mut st = this.state.borrow_mut();
            if let Some(h) = this.body(&st) {
                st.physics.set_active(h, active);
            }
            Ok(())
        });

        methods.add_method("IsActive", |_, this, ()| {
            let st = this.state.borrow();
            Ok(this
                .body(&st)
                .is_some_and(|h| st.physics.is_active(h)))
        });

        methods.add_method("SetDontRemoveOnSleep", |_, this, keep: bool| {
            let mut st = this.state.borrow_mut();
            if let Some(h) = this.body(&st) {
                st.physics.set_dont_remove_on_sleep(h, keep);
            }
            Ok(())
        });

        methods.add_method("TEMPHACK_DisableSleepDeactivation", |_, this, ()| {
            let mut st = this.state.borrow_mut();
            if let Some(h) = this.body(&st) {
                st.physics.disable_sleep_deactivation(h);
            }
            Ok(())
        });

        // Registers the Lua callback in `_G.PhysicsCollisionCallbacks[guid]` (read by
        // `scripts/physics.lua:OnPhysicsCollision`) AND toggles native contact reporting!
        methods.add_method("SetCollisionCallback", |lua, this, cb: Value| {
            let enabled = !matches!(cb, Value::Nil);
            if let Ok(tbl) = lua.globals().raw_get::<Table>("PhysicsCollisionCallbacks") {
                tbl.raw_set(this.guid.0, cb)?;
            }
            let mut st = this.state.borrow_mut();
            if let Some(h) = this.body(&st) {
                st.physics.set_has_collision_callback(h, enabled);
            }
            Ok(())
        });

        // --- Motor, Velocity & Teleport ---
        methods.add_method("SetMotorVel", |_, this, (vx, vy, vz): (f64, f64, f64)| {
            let mut st = this.state.borrow_mut();
            if let Some(h) = this.body(&st) {
                st.physics
                    .set_motor_vel(h, Vec3::new(vx as f32, vy as f32, vz as f32));
            }
            Ok(())
        });

        methods.add_method("GetMotorVel", |_, this, ()| {
            let st = this.state.borrow();
            let v = this
                .body(&st)
                .map(|h| st.physics.get_motor_vel(h))
                .unwrap_or(Vec3::ZERO);
            Ok((v.x as f64, v.y as f64, v.z as f64))
        });

        methods.add_method("GetMotorSpeed", |_, this, ()| {
            let st = this.state.borrow();
            Ok(this
                .body(&st)
                .map(|h| st.physics.get_motor_speed(h) as f64)
                .unwrap_or(0.0))
        });

        methods.add_method(
            "SetMotorVelOverride",
            |_, this, (vx, vy, vz): (f64, f64, f64)| {
                let mut st = this.state.borrow_mut();
                if let Some(h) = this.body(&st) {
                    st.physics
                        .set_motor_vel_override(h, Vec3::new(vx as f32, vy as f32, vz as f32));
                }
                Ok(())
            },
        );

        methods.add_method("ClearMotorVelOverride", |_, this, ()| {
            let mut st = this.state.borrow_mut();
            if let Some(h) = this.body(&st) {
                st.physics.clear_motor_vel_override(h);
            }
            Ok(())
        });

        methods.add_method(
            "SetMotorVelExternal",
            |_, this, (vx, vy, vz): (f64, f64, f64)| {
                let mut st = this.state.borrow_mut();
                if let Some(h) = this.body(&st) {
                    st.physics
                        .set_motor_vel_external(h, Vec3::new(vx as f32, vy as f32, vz as f32));
                }
                Ok(())
            },
        );

        methods.add_method("SetVel", |_, this, (vx, vy, vz): (f64, f64, f64)| {
            let mut st = this.state.borrow_mut();
            if let Some(h) = this.body(&st) {
                st.physics
                    .set_vel(h, Vec3::new(vx as f32, vy as f32, vz as f32));
            }
            Ok(())
        });

        methods.add_method("GetVelocity", |_, this, ()| {
            let st = this.state.borrow();
            if let Some((ga, va, gb, vb)) = st.collision_vel_override {
                if this.guid == ga {
                    return Ok((va.x as f64, va.y as f64, va.z as f64));
                }
                if this.guid == gb {
                    return Ok((vb.x as f64, vb.y as f64, vb.z as f64));
                }
            }
            let v = this
                .body(&st)
                .map(|h| st.physics.get_velocity(h))
                .unwrap_or(Vec3::ZERO);
            Ok((v.x as f64, v.y as f64, v.z as f64))
        });

        methods.add_method("Stop", |_, this, ()| {
            let mut st = this.state.borrow_mut();
            if let Some(h) = this.body(&st) {
                st.physics.stop(h);
            }
            Ok(())
        });

        let teleport_impl = |this: &PhysicsProxy, x: f64, y: f64, z: f64| {
            let world_pos = Vec3::new(x as f32, y as f32, z as f32);
            let mut st = this.state.borrow_mut();
            if let Some(h) = this.body(&st) {
                st.physics.teleport(h, world_pos);
            }
            let parent_pos = st
                .entities
                .get(this.guid)
                .and_then(|r| r.parent)
                .map(|p| st.entities.world_position(p))
                .unwrap_or(Vec3::ZERO);
            st.entities
                .set_local_position(this.guid, world_pos - parent_pos);
            st.sync_entity_position(this.guid, false);
        };

        methods.add_method("Teleport", move |_, this, (x, y, z): (f64, f64, f64)| {
            teleport_impl(this, x, y, z);
            Ok(())
        });

        methods.add_method(
            "TeleportRespectingInterpolation",
            move |_, this, (x, y, z): (f64, f64, f64)| {
                teleport_impl(this, x, y, z);
                Ok(())
            },
        );

        // --- Constraints & Grid Check ---
        methods.add_method("ConstrainTo", |_, this, target: Value| {
            let mut st = this.state.borrow_mut();
            let target_h = resolve_target_body(&st, target);
            if let Some(h) = this.body(&st) {
                st.physics.constrain_to(h, target_h);
            }
            Ok(())
        });

        methods.add_method("P2PConstrainTo", |_, this, target: Value| {
            let mut st = this.state.borrow_mut();
            let target_h = resolve_target_body(&st, target);
            if let Some(h) = this.body(&st) {
                st.physics.p2p_constrain_to(h, target_h);
            }
            Ok(())
        });

        methods.add_method(
            "SetP2PConstrainPivots",
            |_, this, (ax, ay, az, bx, by, bz): (f64, f64, f64, f64, f64, f64)| {
                let mut st = this.state.borrow_mut();
                if let Some(h) = this.body(&st) {
                    st.physics.set_p2p_pivots(
                        h,
                        Vec3::new(ax as f32, ay as f32, az as f32),
                        Vec3::new(bx as f32, by as f32, bz as f32),
                    );
                }
                Ok(())
            },
        );

        methods.add_method("CheckGridOffset", |_, this, (dx, dz): (f64, f64)| {
            let st = this.state.borrow();
            let pos = st.entities.world_position(this.guid);
            let nx = pos.x + (dx as f32) * TILE_SCALE;
            let nz = pos.z + (dz as f32) * TILE_SCALE;
            Ok(st.map.is_passable_at_point(nx, pos.y, nz, false))
        });
    }
}

pub fn register_physics(lua: &Lua, state: &Rc<RefCell<HostState>>) -> mlua::Result<()> {
    export_lunar_class(
        lua,
        "Physics",
        PhysicsProxy {
            guid: Guid::INVALID,
            state: Rc::clone(state),
        },
        &[
            "ClearTransformationHistory",
            "SetPredictedMotorVel",
            "ClearPredictedMotorVel",
            "GeoProbe",
            "SetCylinderOffset",
        ],
    )?;
    Ok(())
}
