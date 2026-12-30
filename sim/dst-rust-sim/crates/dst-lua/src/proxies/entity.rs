use crate::host::HostState;
use crate::lunar::{bind_component_on_ents, export_lunar_class};
use crate::proxies::anim::{to_anim_facing_model, AnimStateProxy};
use crate::proxies::network::NetworkCompProxy;
use crate::proxies::physics::PhysicsProxy;
use crate::proxies::stubs::{
    AccountManagerStub, ClientSleepableStub, DebugRenderStub, DynamicShadowStub,
    EnvelopeManagerStub, FollowerProxy, FontManagerStub, GraphicsOptionsStub, LabelStub,
    MapLayerManagerStub, MiniMapEntityProxy, PhysicsWakerStub, PostProcessorStub,
    ShadowManagerStub, SoundEmitterStub, TwitchOptionsStub, VFXEffectStub, WaveComponentStub,
};
use crate::proxies::transform::TransformProxy;
use crate::proxies::world::{
    GroundCreepEntityProxy, GroundCreepProxy, LightProxy, LightWatcherProxy, MapExplorerProxy,
    MapProxy, MiniMapProxy, PathfinderProxy, RoadManagerProxy,
};
use dst_core::{Guid, Vec3};
use dst_world::{CreepCircle, LightEmitter, LightWatcher};
use mlua::{Function, Lua, MultiValue, Table, UserData, UserDataMethods, Value};
use std::cell::RefCell;
use std::rc::Rc;

/// `Entity` native userdata (`inst.entity` — 43 Mach-O methods + all `Add<Component>` factories).
///
/// Exported as mutable `_G.Entity` via `export_lunar_class` so `scripts/entityscript.lua:172`
/// can capture `Entity.AddNetwork` and replace `Entity:AddNetwork()` at load time!
#[derive(Clone)]
pub struct EntityProxy {
    pub guid: Guid,
    pub state: Rc<RefCell<HostState>>,
}

impl UserData for EntityProxy {
    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        // --- Identity & lifecycle ---
        methods.add_method("GetGUID", |_, this, ()| Ok(this.guid.0));

        methods.add_method("IsValid", |_, this, ()| {
            Ok(this.state.borrow().entities.is_valid(this.guid))
        });

        methods.add_method("Retire", |lua, this, ()| {
            let retired = this.state.borrow_mut().retire_entity_all(this.guid);
            // Live-verified (#17 §3): `Entity:Retire()` synchronously triggers Lua `OnRemoveEntity(guid)`
            // which cancels `ent:KillTasks()`, clears `Ents[guid]`, `UpdatingEnts`, `SGManager`, `BrainManager`.
            if retired {
                if let Ok(on_remove) = lua.globals().raw_get::<Function>("OnRemoveEntity") {
                    on_remove.call::<()>(this.guid.0)?;
                }
            }
            Ok(())
        });

        methods.add_method("SetName", |_, this, name: String| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                rec.name = name;
            }
            Ok(())
        });
        methods.add_method("GetName", |_, this, ()| {
            Ok(this
                .state
                .borrow()
                .entities
                .get(this.guid)
                .map(|r| r.name.clone())
                .unwrap_or_default())
        });

        methods.add_method("SetPrefabName", |_, this, prefab: String| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                rec.prefab = prefab;
            }
            Ok(())
        });
        methods.add_method("GetPrefabName", |_, this, ()| {
            Ok(this
                .state
                .borrow()
                .entities
                .get(this.guid)
                .map(|r| r.prefab.clone())
                .unwrap_or_default())
        });

        methods.add_method(
            "SetAABB",
            |_, this, (x1, y1, z1, x2, y2, z2): (f64, f64, f64, f64, f64, f64)| {
                if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                    rec.aabb_min = Vec3::new(x1 as f32, y1 as f32, z1 as f32);
                    rec.aabb_max = Vec3::new(x2 as f32, y2 as f32, z2 as f32);
                }
                Ok(())
            },
        );

        // --- Case-insensitive Tags (`LIVE_DST_MEASUREMENTS.md` #17 §4) ---
        methods.add_method("AddTag", |_, this, tag: mlua::BorrowedStr| {
            let mut st = this.state.borrow_mut();
            let id = st.tags.intern(&tag);
            if let Some(rec) = st.entities.get_mut(this.guid) {
                rec.tags.insert(id);
            }
            st.sync_entity_tags(this.guid);
            Ok(())
        });

        methods.add_method("RemoveTag", |_, this, tag: mlua::BorrowedStr| {
            let mut st = this.state.borrow_mut();
            if let Some(id) = st.tags.lookup(&tag) {
                if let Some(rec) = st.entities.get_mut(this.guid) {
                    rec.tags.remove(id);
                }
                st.sync_entity_tags(this.guid);
            }
            Ok(())
        });

        methods.add_method("HasTag", |_, this, tag: mlua::BorrowedStr| {
            let st = this.state.borrow();
            let Some(id) = st.tags.lookup(&tag) else {
                return Ok(false);
            };
            Ok(st
                .entities
                .get(this.guid)
                .is_some_and(|r| r.tags.contains(id)))
        });

        methods.add_method("HasAnyTag", |_, this, args: MultiValue| {
            let st = this.state.borrow();
            let Some(rec) = st.entities.get(this.guid) else {
                return Ok(false);
            };
            for arg in args {
                match arg {
                    Value::String(s) => {
                        let id = match s.to_str() {
                            Ok(utf8) => st.tags.lookup(&utf8),
                            Err(_) => st.tags.lookup(&s.to_string_lossy()),
                        };
                        if let Some(id) = id {
                            if rec.tags.contains(id) {
                                return Ok(true);
                            }
                        }
                    }
                    Value::Table(tbl) => {
                        for v in tbl.sequence_values::<mlua::String>().flatten() {
                            let id = match v.to_str() {
                                Ok(utf8) => st.tags.lookup(&utf8),
                                Err(_) => st.tags.lookup(&v.to_string_lossy()),
                            };
                            if let Some(id) = id {
                                if rec.tags.contains(id) {
                                    return Ok(true);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            Ok(false)
        });

        methods.add_method("HasAllTags", |_, this, args: MultiValue| {
            let st = this.state.borrow();
            let Some(rec) = st.entities.get(this.guid) else {
                return Ok(false);
            };
            for arg in args {
                match arg {
                    Value::String(s) => {
                        let id = match s.to_str() {
                            Ok(utf8) => st.tags.lookup(&utf8),
                            Err(_) => st.tags.lookup(&s.to_string_lossy()),
                        };
                        let Some(id) = id else {
                            return Ok(false);
                        };
                        if !rec.tags.contains(id) {
                            return Ok(false);
                        }
                    }
                    Value::Table(tbl) => {
                        for v in tbl.sequence_values::<mlua::String>().flatten() {
                            let id = match v.to_str() {
                                Ok(utf8) => st.tags.lookup(&utf8),
                                Err(_) => st.tags.lookup(&v.to_string_lossy()),
                            };
                            let Some(id) = id else {
                                return Ok(false);
                            };
                            if !rec.tags.contains(id) {
                                return Ok(false);
                            }
                        }
                    }
                    _ => {}
                }
            }
            Ok(true)
        });

        // --- Parenting & platforms ---
        methods.add_method("SetParent", |_, this, parent: Value| {
            let parent_guid = match parent {
                Value::Nil => None,
                Value::UserData(ud) => ud.borrow::<EntityProxy>().ok().map(|p| p.guid),
                Value::Table(t) => t.raw_get::<u32>("GUID").ok().map(Guid),
                _ => None,
            };
            let mut st = this.state.borrow_mut();
            st.entities.set_parent(this.guid, parent_guid);
            st.sync_entity_position(this.guid, true);
            Ok(())
        });

        methods.add_method("GetParent", |lua, this, ()| {
            let parent = this
                .state
                .borrow()
                .entities
                .get(this.guid)
                .and_then(|r| r.parent);
            match parent {
                None => Ok(Value::Nil),
                Some(pg) => {
                    if let Ok(ents) = lua.globals().raw_get::<Table>("Ents") {
                        if let Ok(inst) = ents.raw_get::<Value>(pg.0) {
                            return Ok(inst);
                        }
                    }
                    Ok(Value::Nil)
                }
            }
        });

        methods.add_method("SetPlatform", |_, this, plat: Value| {
            let plat_guid = match plat {
                Value::Nil => None,
                Value::UserData(ud) => ud.borrow::<EntityProxy>().ok().map(|p| p.guid),
                Value::Table(t) => t.raw_get::<u32>("GUID").ok().map(Guid),
                _ => None,
            };
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                rec.platform = plat_guid;
            }
            Ok(())
        });

        methods.add_method("GetPlatform", |lua, this, ()| {
            let plat = this
                .state
                .borrow()
                .entities
                .get(this.guid)
                .and_then(|r| r.platform);
            match plat {
                None => Ok(Value::Nil),
                Some(pg) => {
                    if let Ok(ents) = lua.globals().raw_get::<Table>("Ents") {
                        if let Ok(inst) = ents.raw_get::<Value>(pg.0) {
                            return Ok(inst);
                        }
                    }
                    Ok(Value::Nil)
                }
            }
        });

        // --- Space conversions (3-float return arity) ---
        methods.add_method("LocalToWorldSpace", |_, this, (x, y, z): (f64, f64, f64)| {
            let p = this
                .state
                .borrow()
                .entities
                .local_to_world_space(this.guid, Vec3::new(x as f32, y as f32, z as f32));
            Ok((p.x as f64, p.y as f64, p.z as f64))
        });
        methods.add_method(
            "LocalToWorldSpaceIncParent",
            |_, this, (x, y, z): (f64, f64, f64)| {
                let p = this
                    .state
                    .borrow()
                    .entities
                    .local_to_world_space(this.guid, Vec3::new(x as f32, y as f32, z as f32));
                Ok((p.x as f64, p.y as f64, p.z as f64))
            },
        );
        methods.add_method("WorldToLocalSpace", |_, this, (x, y, z): (f64, f64, f64)| {
            let p = this
                .state
                .borrow()
                .entities
                .world_to_local_space(this.guid, Vec3::new(x as f32, y as f32, z as f32));
            Ok((p.x as f64, p.y as f64, p.z as f64))
        });

        // --- Visibility, sleep, limbo, prediction ---
        methods.add_method("Show", |_, this, ()| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                rec.visible = true;
            }
            Ok(())
        });
        methods.add_method("Hide", |_, this, ()| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                rec.visible = false;
            }
            Ok(())
        });
        methods.add_method("IsVisible", |_, this, ()| {
            Ok(this
                .state
                .borrow()
                .entities
                .get(this.guid)
                .is_some_and(|r| r.visible))
        });
        methods.add_method("IsAwake", |_, this, ()| {
            Ok(this
                .state
                .borrow()
                .entities
                .get(this.guid)
                .is_some_and(|r| r.awake))
        });
        methods.add_method("SetCanSleep", |_, this, can_sleep: bool| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                rec.can_sleep = can_sleep;
            }
            Ok(())
        });
        methods.add_method("SetInLimbo", |_, this, in_limbo: bool| {
            let mut st = this.state.borrow_mut();
            let limbo_tag = st.tags.intern("INLIMBO");
            if let Some(rec) = st.entities.get_mut(this.guid) {
                rec.in_limbo = in_limbo;
                if in_limbo {
                    rec.tags.insert(limbo_tag);
                } else {
                    rec.tags.remove(limbo_tag);
                }
            }
            st.sync_entity_tags(this.guid);
            Ok(())
        });
        methods.add_method("SetPristine", |_, this, ()| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                rec.pristine = true;
            }
            Ok(())
        });
        methods.add_method("SetClickable", |_, this, v: bool| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                rec.clickable = v;
            }
            Ok(())
        });
        methods.add_method("SetSelected", |_, this, v: bool| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                rec.selected = v;
            }
            Ok(())
        });
        methods.add_method("EnableMovementPrediction", |_, this, v: bool| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                rec.can_predict_movement = v;
            }
            Ok(())
        });
        methods.add_method("CanPredictMovement", |_, this, ()| {
            Ok(this
                .state
                .borrow()
                .entities
                .get(this.guid)
                .is_some_and(|r| r.can_predict_movement))
        });
        methods.add_method("SetIsPredictingMovement", |_, this, v: bool| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                rec.is_predicting_movement = v;
            }
            Ok(())
        });
        methods.add_method("FrustumCheck", |_, _, ()| Ok(true));
        methods.add_method("FrustumCheckWithAABB", |_, _, _: MultiValue| Ok(true));
        methods.add_method("GetDebugString", |_, this, ()| {
            let st = this.state.borrow();
            let desc = st
                .entities
                .get(this.guid)
                .map(|r| format!("{} ({})", r.prefab, r.guid.0))
                .unwrap_or_else(|| format!("INVALID ({})", this.guid.0));
            Ok(desc)
        });
        methods.add_method("FlushLocalDirtyNetVars", |lua, this, ()| {
            let mut events = Vec::new();
            this.state
                .borrow_mut()
                .netvars
                .drain_dirty_events_for_entity(this.guid, &mut events);
            if !events.is_empty() {
                if let Ok(push_fn) = lua.globals().raw_get::<Function>("PushEntityEvent") {
                    for (g, ev) in events {
                        push_fn.call::<()>((g.0, ev))?;
                    }
                }
            }
            Ok(())
        });

        // --- Native Component Factory Constructors (`Entity:Add<Comp>()`) ---
        // Every constructor attaches the native component, binds `Ents[guid].<Comp> = ud`, AND returns `ud`!
        methods.add_method("AddTransform", |lua, this, ()| {
            {
                let mut st = this.state.borrow_mut();
                if let Some(rec) = st.entities.get_mut(this.guid) {
                    rec.has_transform = true;
                }
                st.register_entity_in_spatial(this.guid);
            }
            let ud = lua.create_userdata(TransformProxy {
                guid: this.guid,
                state: Rc::clone(&this.state),
            })?;
            bind_component_on_ents(lua, this.guid.0, "Transform", Value::UserData(ud.clone()))?;
            Ok(ud)
        });

        methods.add_method("AddNetwork", |lua, this, ()| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                rec.has_network = true;
            }
            let ud = lua.create_userdata(NetworkCompProxy {
                guid: this.guid,
                state: Rc::clone(&this.state),
            })?;
            bind_component_on_ents(lua, this.guid.0, "Network", Value::UserData(ud.clone()))?;
            Ok(ud)
        });

        methods.add_method("AddFollower", |lua, this, ()| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                rec.has_follower = true;
            }
            let ud = lua.create_userdata(FollowerProxy {
                guid: this.guid,
                state: Rc::clone(&this.state),
            })?;
            bind_component_on_ents(lua, this.guid.0, "Follower", Value::UserData(ud.clone()))?;
            Ok(ud)
        });

        methods.add_method("AddMiniMapEntity", |lua, this, ()| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                rec.has_minimap_entity = true;
            }
            let ud = lua.create_userdata(MiniMapEntityProxy {
                guid: this.guid,
                state: Rc::clone(&this.state),
            })?;
            bind_component_on_ents(
                lua,
                this.guid.0,
                "MiniMapEntity",
                Value::UserData(ud.clone()),
            )?;
            Ok(ud)
        });

        // Stage-1 real native proxies (`dst-anim`, `dst-physics`, `dst-world`)
        methods.add_method("AddAnimState", |lua, this, ()| {
            {
                let mut st = this.state.borrow_mut();
                if let Some(rec) = st.entities.get_mut(this.guid) {
                    let mut anim = dst_anim::AnimState::new();
                    anim.update_facing(rec.rotation_deg, to_anim_facing_model(rec.facing_model));
                    rec.anim_state = Some(anim);
                    // Clear raw build/skin byte caches whenever AnimState is replaced (`F-079`).
                    rec.anim_build_raw.clear();
                    rec.anim_skin_raw.clear();
                }
            }
            let ud = lua.create_userdata(AnimStateProxy {
                guid: this.guid,
                state: Rc::clone(&this.state),
            })?;
            bind_component_on_ents(lua, this.guid.0, "AnimState", Value::UserData(ud.clone()))?;
            Ok(ud)
        });

        methods.add_method("AddPhysics", |lua, this, ()| {
            {
                let mut st = this.state.borrow_mut();
                let pos = st.entities.world_position(this.guid);
                let rot_rad = st
                    .entities
                    .get(this.guid)
                    .map(|r| r.rotation_deg.to_radians())
                    .unwrap_or(0.0);
                let existing = st.entities.get(this.guid).and_then(|r| r.physics_body);
                if existing.is_none() {
                    let bh = st.physics.create_body(this.guid);
                    st.physics.teleport(bh, pos);
                    st.physics.set_rotation_rad(bh, rot_rad);
                    if let Some(rec) = st.entities.get_mut(this.guid) {
                        rec.physics_body = Some(bh);
                    }
                }
            }
            let ud = lua.create_userdata(PhysicsProxy {
                guid: this.guid,
                state: Rc::clone(&this.state),
            })?;
            bind_component_on_ents(lua, this.guid.0, "Physics", Value::UserData(ud.clone()))?;
            Ok(ud)
        });

        methods.add_method("AddLight", |lua, this, ()| {
            {
                let mut st = this.state.borrow_mut();
                let pos = st.entities.world_position(this.guid);
                let mut emitter = LightEmitter::new(this.guid);
                emitter.pos = pos;
                emitter.enabled = true;
                st.lights.upsert_emitter(emitter);
                if let Some(rec) = st.entities.get_mut(this.guid) {
                    rec.has_light = true;
                }
            }
            let ud = lua.create_userdata(LightProxy {
                guid: this.guid,
                state: Rc::clone(&this.state),
            })?;
            bind_component_on_ents(lua, this.guid.0, "Light", Value::UserData(ud.clone()))?;
            Ok(ud)
        });

        methods.add_method("AddLightWatcher", |lua, this, ()| {
            {
                let mut st = this.state.borrow_mut();
                st.lights.upsert_watcher(LightWatcher::new(this.guid));
                if let Some(rec) = st.entities.get_mut(this.guid) {
                    rec.has_light_watcher = true;
                }
            }
            let ud = lua.create_userdata(LightWatcherProxy {
                guid: this.guid,
                state: Rc::clone(&this.state),
            })?;
            bind_component_on_ents(
                lua,
                this.guid.0,
                "LightWatcher",
                Value::UserData(ud.clone()),
            )?;
            Ok(ud)
        });

        methods.add_method("AddMap", |lua, this, ()| {
            let ud = lua.create_userdata(MapProxy {
                guid: this.guid,
                state: Rc::clone(&this.state),
            })?;
            bind_component_on_ents(lua, this.guid.0, "Map", Value::UserData(ud.clone()))?;
            Ok(ud)
        });

        methods.add_method("AddPathfinder", |lua, this, ()| {
            let ud = lua.create_userdata(PathfinderProxy {
                state: Rc::clone(&this.state),
            })?;
            bind_component_on_ents(lua, this.guid.0, "Pathfinder", Value::UserData(ud.clone()))?;
            Ok(ud)
        });

        methods.add_method("AddGroundCreep", |lua, this, ()| {
            let ud = lua.create_userdata(GroundCreepProxy {
                state: Rc::clone(&this.state),
            })?;
            bind_component_on_ents(
                lua,
                this.guid.0,
                "GroundCreep",
                Value::UserData(ud.clone()),
            )?;
            Ok(ud)
        });

        methods.add_method("AddGroundCreepEntity", |lua, this, ()| {
            {
                let mut st = this.state.borrow_mut();
                let pos = st.entities.world_position(this.guid);
                st.creep.upsert_circle(CreepCircle {
                    guid: this.guid,
                    x: pos.x,
                    z: pos.z,
                    radius: 0.0,
                    spawner_guid: Some(this.guid),
                });
                if let Some(rec) = st.entities.get_mut(this.guid) {
                    rec.has_ground_creep_entity = true;
                }
            }
            let ud = lua.create_userdata(GroundCreepEntityProxy {
                guid: this.guid,
                state: Rc::clone(&this.state),
            })?;
            bind_component_on_ents(
                lua,
                this.guid.0,
                "GroundCreepEntity",
                Value::UserData(ud.clone()),
            )?;
            Ok(ud)
        });

        methods.add_method("AddMapExplorer", |lua, this, ()| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                rec.has_map_explorer = true;
            }
            let ud = lua.create_userdata(MapExplorerProxy {
                guid: this.guid,
                state: Rc::clone(&this.state),
            })?;
            bind_component_on_ents(
                lua,
                this.guid.0,
                "MapExplorer",
                Value::UserData(ud.clone()),
            )?;
            Ok(ud)
        });

        methods.add_method("AddMiniMap", |lua, this, ()| {
            let ud = lua.create_userdata(MiniMapProxy {
                state: Rc::clone(&this.state),
            })?;
            bind_component_on_ents(lua, this.guid.0, "MiniMap", Value::UserData(ud.clone()))?;
            Ok(ud)
        });

        methods.add_method("AddRoadManager", |lua, this, ()| {
            let ud = lua.create_userdata(RoadManagerProxy {
                state: Rc::clone(&this.state),
            })?;
            bind_component_on_ents(
                lua,
                this.guid.0,
                "RoadManager",
                Value::UserData(ud.clone()),
            )?;
            Ok(ud)
        });

        // Tier-2 headless stub component constructors
        macro_rules! add_stub_ctor {
            ($add_name:literal, $field:literal, $ty:ident) => {
                methods.add_method($add_name, |lua, this, ()| {
                    let ud = lua.create_userdata($ty)?;
                    bind_component_on_ents(lua, this.guid.0, $field, Value::UserData(ud.clone()))?;
                    Ok(ud)
                });
            };
        }

        add_stub_ctor!("AddSoundEmitter", "SoundEmitter", SoundEmitterStub);
        add_stub_ctor!("AddDynamicShadow", "DynamicShadow", DynamicShadowStub);
        add_stub_ctor!("AddShadowManager", "ShadowManager", ShadowManagerStub);
        add_stub_ctor!("AddMapLayerManager", "MapLayerManager", MapLayerManagerStub);
        add_stub_ctor!("AddWaveComponent", "WaveComponent", WaveComponentStub);
        add_stub_ctor!("AddVFXEffect", "VFXEffect", VFXEffectStub);
        add_stub_ctor!("AddLabel", "Label", LabelStub);
        add_stub_ctor!("AddDebugRender", "DebugRender", DebugRenderStub);
        add_stub_ctor!("AddPostProcessor", "PostProcessor", PostProcessorStub);
        add_stub_ctor!("AddEnvelopeManager", "EnvelopeManager", EnvelopeManagerStub);
        add_stub_ctor!("AddFontManager", "FontManager", FontManagerStub);
        add_stub_ctor!("AddPhysicsWaker", "PhysicsWaker", PhysicsWakerStub);
        add_stub_ctor!("AddClientSleepable", "ClientSleepable", ClientSleepableStub);
        add_stub_ctor!("AddGraphicsOptions", "GraphicsOptions", GraphicsOptionsStub);
        add_stub_ctor!("AddTwitchOptions", "TwitchOptions", TwitchOptionsStub);
        add_stub_ctor!("AddAccountManager", "AccountManager", AccountManagerStub);
    }
}

pub fn register_entity(lua: &Lua, state: &Rc<RefCell<HostState>>) -> mlua::Result<()> {
    export_lunar_class(
        lua,
        "Entity",
        EntityProxy {
            guid: Guid::INVALID,
            state: Rc::clone(state),
        },
        &[
            "CallPrefabConstructionComplete",
            "FlattenMovementPrediction",
            "ClearMovementPrediction",
            "MoveToFront",
            "MoveToBack",
            "GetHistoryData",
            "GetAnimStateData",
            "AddServerNonSleepable",
            "AddShardNetwork",
            "AddShardClient",
        ],
    )?;
    Ok(())
}
