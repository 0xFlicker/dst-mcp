use crate::entity_store::TransformFacingModel;
use crate::host::HostState;
use crate::lunar::export_lunar_class;
use crate::proxies::anim::to_anim_facing_model;
use dst_anim::{Facing, DEFAULT_CAMERA_HEADING_DEG};
use dst_core::{Guid, Vec3};
use mlua::{Lua, UserData, UserDataMethods};
use std::cell::RefCell;
use std::rc::Rc;

/// `Transform` native entity component (`inst.Transform`, 29 Mach-O methods).
#[derive(Clone)]
pub struct TransformProxy {
    pub guid: Guid,
    pub state: Rc<RefCell<HostState>>,
}

impl UserData for TransformProxy {
    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_method("SetPosition", |_, this, (x, y, z): (f64, f64, f64)| {
            let mut st = this.state.borrow_mut();
            st.entities
                .set_local_position(this.guid, Vec3::new(x as f32, y as f32, z as f32));
            st.sync_entity_position(this.guid, true);
            Ok(())
        });

        methods.add_method("OffsetPosition", |_, this, (dx, dy, dz): (f64, f64, f64)| {
            let mut st = this.state.borrow_mut();
            let cur = st
                .entities
                .get(this.guid)
                .map(|r| r.local_pos)
                .unwrap_or(Vec3::ZERO);
            st.entities.set_local_position(
                this.guid,
                Vec3::new(cur.x + dx as f32, cur.y + dy as f32, cur.z + dz as f32),
            );
            st.sync_entity_position(this.guid, true);
            Ok(())
        });

        methods.add_method("GetWorldPosition", |_, this, ()| {
            let p = this.state.borrow().entities.world_position(this.guid);
            Ok((p.x as f64, p.y as f64, p.z as f64))
        });

        methods.add_method("GetLocalPosition", |_, this, ()| {
            let p = this
                .state
                .borrow()
                .entities
                .get(this.guid)
                .map(|r| r.local_pos)
                .unwrap_or(Vec3::ZERO);
            Ok((p.x as f64, p.y as f64, p.z as f64))
        });

        methods.add_method("GetPredictionPosition", |_, this, ()| {
            let p = this.state.borrow().entities.world_position(this.guid);
            Ok((p.x as f64, p.y as f64, p.z as f64))
        });

        methods.add_method("GetRotation", |_, this, ()| {
            let rot = this
                .state
                .borrow()
                .entities
                .get(this.guid)
                .map(|r| r.rotation_deg)
                .unwrap_or(0.0);
            Ok(rot as f64)
        });

        let set_rot_impl = |this: &TransformProxy, deg: f64| {
            let mut st = this.state.borrow_mut();
            let wrapped = wrap_deg_180(deg as f32);
            let mut phys_handle = None;
            if let Some(rec) = st.entities.get_mut(this.guid) {
                rec.rotation_deg = wrapped;
                let fm = to_anim_facing_model(rec.facing_model);
                if let Some(a) = rec.anim_state.as_mut() {
                    a.update_facing(wrapped, fm);
                }
                phys_handle = rec.physics_body;
            }
            if let Some(bh) = phys_handle {
                st.physics.set_rotation_rad(bh, wrapped.to_radians());
            }
        };

        methods.add_method("SetRotation", move |_, this, deg: f64| {
            set_rot_impl(this, deg);
            Ok(())
        });

        methods.add_method("LoadRotation", move |_, this, deg: f64| {
            set_rot_impl(this, deg);
            Ok(())
        });

        methods.add_method("GetScale", |_, this, ()| {
            let s = this
                .state
                .borrow()
                .entities
                .get(this.guid)
                .map(|r| r.scale)
                .unwrap_or(Vec3::new(1.0, 1.0, 1.0));
            Ok((s.x as f64, s.y as f64, s.z as f64))
        });

        methods.add_method(
            "SetScale",
            |_, this, (sx, sy, sz): (f64, Option<f64>, Option<f64>)| {
                let sy = sy.unwrap_or(sx);
                let sz = sz.unwrap_or(sx);
                if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                    rec.scale = Vec3::new(sx as f32, sy as f32, sz as f32);
                }
                Ok(())
            },
        );

        methods.add_method("SetNoFaced", |_, this, ()| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                rec.facing_model = TransformFacingModel::NoFaced;
                let rot = rec.rotation_deg;
                if let Some(a) = rec.anim_state.as_mut() {
                    a.update_facing(rot, to_anim_facing_model(TransformFacingModel::NoFaced));
                }
            }
            Ok(())
        });
        methods.add_method("SetTwoFaced", |_, this, ()| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                rec.facing_model = TransformFacingModel::TwoFaced;
                let rot = rec.rotation_deg;
                if let Some(a) = rec.anim_state.as_mut() {
                    a.update_facing(rot, to_anim_facing_model(TransformFacingModel::TwoFaced));
                }
            }
            Ok(())
        });
        methods.add_method("SetFourFaced", |_, this, ()| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                rec.facing_model = TransformFacingModel::FourFaced;
                let rot = rec.rotation_deg;
                if let Some(a) = rec.anim_state.as_mut() {
                    a.update_facing(rot, to_anim_facing_model(TransformFacingModel::FourFaced));
                }
            }
            Ok(())
        });
        methods.add_method("SetSixFaced", |_, this, ()| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                rec.facing_model = TransformFacingModel::SixFaced;
                let rot = rec.rotation_deg;
                if let Some(a) = rec.anim_state.as_mut() {
                    a.update_facing(rot, to_anim_facing_model(TransformFacingModel::SixFaced));
                }
            }
            Ok(())
        });
        methods.add_method("SetEightFaced", |_, this, ()| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                rec.facing_model = TransformFacingModel::EightFaced;
                let rot = rec.rotation_deg;
                if let Some(a) = rec.anim_state.as_mut() {
                    a.update_facing(rot, to_anim_facing_model(TransformFacingModel::EightFaced));
                }
            }
            Ok(())
        });

        methods.add_method("SetIsOnPlatform", |_, this, on_plat: bool| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                rec.is_on_platform = on_plat;
            }
            Ok(())
        });

        methods.add_method("GetFacing", |_, this, ()| {
            let facing = this
                .state
                .borrow()
                .entities
                .get(this.guid)
                .map(|r| {
                    Facing::from_rotation_deg(
                        r.rotation_deg,
                        DEFAULT_CAMERA_HEADING_DEG,
                        to_anim_facing_model(r.facing_model),
                    ) as i32
                })
                .unwrap_or(Facing::None as i32);
            Ok(facing)
        });
    }
}

#[inline]
fn wrap_deg_180(mut deg: f32) -> f32 {
    if !deg.is_finite() {
        return 0.0;
    }
    deg %= 360.0;
    if deg > 180.0 {
        deg -= 360.0;
    } else if deg <= -180.0 {
        deg += 360.0;
    }
    deg
}

pub fn register_transform(lua: &Lua, state: &Rc<RefCell<HostState>>) -> mlua::Result<()> {
    export_lunar_class(
        lua,
        "Transform",
        TransformProxy {
            guid: Guid::INVALID,
            state: Rc::clone(state),
        },
        &[
            "UpdateTransform",
            "SetPredictedNoFaced",
            "SetPredictedTwoFaced",
            "SetPredictedFourFaced",
            "SetPredictedSixFaced",
            "SetPredictedEightFaced",
            "ClearPredictedFacingModel",
            "ClearTransformationHistory",
            "SetFromProxy",
            "SetInterpolate",
            "GetHistoryData",
        ],
    )?;
    Ok(())
}
