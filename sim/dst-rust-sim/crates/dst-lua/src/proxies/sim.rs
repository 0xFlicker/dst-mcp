use crate::host::HostState;
use crate::lunar::{export_lunar_singleton, install_lua_const_stubs};
use crate::proxies::entity::EntityProxy;
use dst_core::{Guid, Vec3, TICK_DT_F64};
use dst_physics::TagFilter;
use mlua::{Function, Lua, MultiValue, Table, UserData, UserDataMethods, Value};
use std::cell::RefCell;
use std::rc::Rc;

fn extract_tag_list(val: Option<Value>) -> mlua::Result<Vec<String>> {
    let mut out = Vec::new();
    match val {
        None | Some(Value::Nil) => {}
        Some(Value::String(s)) => out.push(s.to_string_lossy()),
        Some(Value::Table(tbl)) => {
            for v in tbl.sequence_values::<String>() {
                out.push(v?);
            }
        }
        Some(_) => {}
    }
    Ok(out)
}

fn compile_tag_filter(
    st: &mut HostState,
    must: &[String],
    cant: &[String],
    oneof: &[String],
) -> TagFilter {
    let m: Vec<&str> = must.iter().map(String::as_str).collect();
    let c: Vec<&str> = cant.iter().map(String::as_str).collect();
    let o: Vec<&str> = oneof.iter().map(String::as_str).collect();
    TagFilter::from_names(&mut st.tags, &m, &c, &o)
}

fn guids_to_lua_ents(lua: &Lua, guids: &[Guid]) -> mlua::Result<Table> {
    let out = lua.create_table_with_capacity(guids.len(), 0)?;
    let ents: Table = lua.globals().raw_get("Ents")?;
    let mut idx = 1usize;
    for &g in guids {
        let v: Value = ents.raw_get(g.0)?;
        if !matches!(v, Value::Nil) {
            out.raw_set(idx, v)?;
            idx += 1;
        }
    }
    Ok(out)
}

/// 2D ray-casting point-in-polygon check matching `TheSim:WorldPointInPoly(x, z, poly)`.
fn point_in_poly_2d(px: f64, pz: f64, poly: &[(f64, f64)]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let (xi, zi) = poly[i];
        let (xj, zj) = poly[j];
        let intersects =
            ((zi > pz) != (zj > pz)) && (px < (xj - xi) * (pz - zi) / (zj - zi) + xi);
        if intersects {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// `Sim` (`_G.TheSim`, 219 Mach-O methods — authoritative simulation core).
#[derive(Clone)]
pub struct TheSimProxy {
    pub state: Rc<RefCell<HostState>>,
}

impl UserData for TheSimProxy {
    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        // --- Authoritative Clocks (CRITICAL live #17 parity: GetTickTime = f32(1/30) as f64!) ---
        methods.add_method("GetTickTime", |_, _, ()| Ok(TICK_DT_F64));
        methods.add_method("GetTick", |_, this, ()| Ok(this.state.borrow().clock.tick));
        methods.add_method("GetStaticTick", |_, this, ()| {
            Ok(this.state.borrow().clock.static_tick)
        });
        methods.add_method("GetStep", |_, this, ()| Ok(this.state.borrow().clock.tick));
        methods.add_method("GetRealTime", |_, this, ()| {
            Ok(this.state.borrow().start_instant.elapsed().as_secs_f64() * 1000.0)
        });
        methods.add_method("SetTimeScale", |_, this, scale: f64| {
            this.state.borrow_mut().time_scale = scale as f32;
            Ok(())
        });
        methods.add_method("GetTimeScale", |_, this, ()| {
            Ok(this.state.borrow().time_scale as f64)
        });

        // --- Entity Creation & Population ---
        methods.add_method("CreateEntity", |_, this, ()| {
            let guid = this.state.borrow_mut().entities.create();
            Ok(EntityProxy {
                guid,
                state: Rc::clone(&this.state),
            })
        });

        methods.add_method("GetNumberOfEntities", |_, this, ()| {
            Ok(this.state.borrow().entities.active_count())
        });

        // --- Spatial Queries (exact 3D Euclidean `dst_physics::SpatialIndex`, `#17` §4) ---
        methods.add_method(
            "RegisterFindTags",
            |_, this, (must, cant, oneof): (Option<Value>, Option<Value>, Option<Value>)| {
                let must_v = extract_tag_list(must)?;
                let cant_v = extract_tag_list(cant)?;
                let oneof_v = extract_tag_list(oneof)?;
                let mut st = this.state.borrow_mut();
                let filter = compile_tag_filter(&mut st, &must_v, &cant_v, &oneof_v);
                let handle = st.spatial.register_filter(filter);
                Ok(handle)
            },
        );

        methods.add_method("UnregisterFindTags", |_, this, handle: u32| {
            this.state.borrow_mut().spatial.unregister_filter(handle);
            Ok(())
        });

        methods.add_method(
            "FindEntities",
            |lua,
             this,
             (x, y, z, radius, must, cant, oneof): (
                f64,
                f64,
                f64,
                f64,
                Option<Value>,
                Option<Value>,
                Option<Value>,
            )| {
                let must_v = extract_tag_list(must)?;
                let cant_v = extract_tag_list(cant)?;
                let oneof_v = extract_tag_list(oneof)?;
                let mut guids = Vec::new();
                {
                    let mut st = this.state.borrow_mut();
                    let filter = compile_tag_filter(&mut st, &must_v, &cant_v, &oneof_v);
                    st.spatial.find_entities(
                        Vec3::new(x as f32, y as f32, z as f32),
                        radius as f32,
                        &filter,
                        &mut guids,
                    );
                }
                guids_to_lua_ents(lua, &guids)
            },
        );

        methods.add_method(
            "FindEntities_Registered",
            |lua, this, (x, y, z, radius, handle): (f64, f64, f64, f64, u32)| {
                let mut guids = Vec::new();
                {
                    let st = this.state.borrow();
                    st.spatial.find_entities_registered(
                        Vec3::new(x as f32, y as f32, z as f32),
                        radius as f32,
                        handle,
                        &mut guids,
                    );
                }
                guids_to_lua_ents(lua, &guids)
            },
        );

        methods.add_method(
            "CountEntities",
            |_,
             this,
             (x, y, z, radius, must, cant, oneof): (
                f64,
                f64,
                f64,
                f64,
                Option<Value>,
                Option<Value>,
                Option<Value>,
            )| {
                let must_v = extract_tag_list(must)?;
                let cant_v = extract_tag_list(cant)?;
                let oneof_v = extract_tag_list(oneof)?;
                let mut st = this.state.borrow_mut();
                let filter = compile_tag_filter(&mut st, &must_v, &cant_v, &oneof_v);
                Ok(st.spatial.count_entities(
                    Vec3::new(x as f32, y as f32, z as f32),
                    radius as f32,
                    &filter,
                ))
            },
        );

        methods.add_method("FindFirstEntityWithTag", |lua, this, tag: String| {
            let found = {
                let st = this.state.borrow();
                st.tags.lookup(&tag).and_then(|tid| {
                    st.spatial.find_first_with_tag(tid).or_else(|| {
                        // Also find valid entities without Transform (e.g. world/net singletons).
                        st.entities
                            .iter_valid()
                            .filter(|r| r.tags.contains(tid))
                            .min_by_key(|r| r.guid)
                            .map(|r| r.guid)
                    })
                })
            };
            match found {
                None => Ok(Value::Nil),
                Some(guid) => {
                    let ents: Table = lua.globals().raw_get("Ents")?;
                    ents.raw_get::<Value>(guid.0)
                }
            }
        });

        // --- Geometry & Exact Live-Calibrated Lighting (`dst_world::LightWorld`) ---
        methods.add_method(
            "WorldPointInPoly",
            |_, _, (x, z, poly_tbl): (f64, f64, Table)| -> mlua::Result<bool> {
                let mut poly = Vec::with_capacity(poly_tbl.raw_len());
                for pt in poly_tbl.sequence_values::<Table>() {
                    let pt = pt?;
                    let px: f64 = pt.raw_get(1)?;
                    let pz: f64 = pt.raw_get(2)?;
                    poly.push((px, pz));
                }
                Ok(point_in_poly_2d(x, z, &poly))
            },
        );

        methods.add_method("SetAmbientColour", |_, this, (r, g, b): (f64, f64, f64)| {
            this.state
                .borrow_mut()
                .lights
                .set_ambient_colour(r as f32, g as f32, b as f32);
            Ok(())
        });
        methods.add_method("HandleAllSnowSymbols", |_, _, _show: mlua::Value| Ok(()));
        methods.add_method(
            "SetVisualAmbientColour",
            |_, this, (r, g, b): (f64, f64, f64)| {
                this.state
                    .borrow_mut()
                    .lights
                    .set_visual_ambient_colour(r as f32, g as f32, b as f32);
                Ok(())
            },
        );
        methods.add_method("GetAmbientColour", |_, this, ()| {
            let c = this.state.borrow().lights.get_ambient_colour();
            Ok((c[0] as f64, c[1] as f64, c[2] as f64))
        });
        methods.add_method("GetLightAtPoint", |_, this, (x, y, z): (f64, f64, f64)| {
            Ok(this
                .state
                .borrow()
                .lights
                .get_light_at_point(Vec3::new(x as f32, y as f32, z as f32))
                as f64)
        });

        // --- Persistent String Key-Value Store ---
        methods.add_method(
            "GetPersistentString",
            |_, this, (name, cb): (String, Option<Function>)| {
                let found = this.state.borrow().persistent_strings.get(&name).cloned();
                if let Some(cb) = cb {
                    match found {
                        Some(data) => cb.call::<()>((true, data))?,
                        None => cb.call::<()>((false, ""))?,
                    }
                }
                Ok(())
            },
        );
        methods.add_method(
            "GetPersistentStringInClusterSlot",
            |_, this, (slot, shard, name, cb): (Value, Value, String, Option<Function>)| {
                let key = format!("{slot:?}:{shard:?}:{name}");
                let found = {
                    let st = this.state.borrow();
                    st.persistent_strings
                        .get(&key)
                        .or_else(|| st.persistent_strings.get(&name))
                        .cloned()
                };
                if let Some(cb) = cb {
                    match found {
                        Some(data) => cb.call::<()>((true, data))?,
                        None => cb.call::<()>((false, ""))?,
                    }
                }
                Ok(())
            },
        );
        methods.add_method(
            "SetPersistentString",
            |_, this, (name, data, _encode, cb): (String, String, Option<bool>, Option<Function>)| {
                this.state
                    .borrow_mut()
                    .persistent_strings
                    .insert(name, data);
                if let Some(cb) = cb {
                    cb.call::<()>(true)?;
                }
                Ok(())
            },
        );
        methods.add_method(
            "ErasePersistentString",
            |_, this, (name, cb): (String, Option<Function>)| {
                this.state.borrow_mut().persistent_strings.remove(&name);
                if let Some(cb) = cb {
                    cb.call::<()>(true)?;
                }
                Ok(())
            },
        );
        methods.add_method("CheckPersistentStringExists", |_, this, name: String| {
            Ok(this.state.borrow().persistent_strings.contains_key(&name))
        });

        // --- Logging & Diagnostics ---
        methods.add_method("LuaPrint", |_, this, args: MultiValue| {
            let mut line = String::new();
            for (i, v) in args.iter().enumerate() {
                if i > 0 {
                    line.push('\t');
                }
                match v {
                    Value::String(s) => line.push_str(&s.to_string_lossy()),
                    Value::Integer(n) => line.push_str(&n.to_string()),
                    Value::Number(n) => line.push_str(&n.to_string()),
                    Value::Boolean(b) => line.push_str(if *b { "true" } else { "false" }),
                    Value::Nil => line.push_str("nil"),
                    _ => line.push_str("<value>"),
                }
            }
            this.state.borrow_mut().log_lines.push(line);
            Ok(())
        });

        methods.add_method("GetUsersName", |_, this, ()| {
            Ok(this.state.borrow().net_config.local_user_name.clone())
        });
        methods.add_method("GetNumLaunches", |_, _, ()| Ok(1i32));
        methods.add_method("GetFileModificationTime", |_, _, _path: String| Ok(0i64));
        methods.add_method("ShouldInitDebugger", |_, _, ()| Ok(false));
        methods.add_method("FeedbackEnabled", |_, _, ()| Ok(false));
        methods.add_method("IsSteamChinaClient", |_, _, ()| Ok(false));
        methods.add_method("HasPlayerSkeletons", |_, _, ()| Ok(false));
        methods.add_method("HasWindowFocus", |_, _, ()| Ok(false));
        methods.add_method("IsNetbookMode", |_, _, ()| Ok(false));
        methods.add_method(
            "AtlasContains",
            |_, _, (_atlas, _img): (String, String)| Ok(false),
        );
        methods.add_method("GetUserHasLicenseForApp", |_, _, _app: Value| Ok(true));
        methods.add_method(
            "GetScreenPos",
            |_, _, (_x, _y, _z): (f64, f64, f64)| Ok((0.0, 0.0, 0.0)),
        );
        methods.add_method(
            "ProjectScreenPos",
            |_, _, (_x, _y): (f64, f64)| Ok((0.0, 0.0, 0.0)),
        );
        methods.add_method("GetPosition", |_, _, ()| Ok((0.0, 0.0)));
        methods.add_method("GetWindowSize", |_, _, ()| Ok((1280.0, 720.0)));
        methods.add_method("GetEntitiesAtScreenPoint", |lua, _, _: MultiValue| {
            lua.create_table()
        });
        methods.add_method("DecodeAndUnzipString", |lua, _, s: mlua::String| {
            let raw = s.as_bytes();
            let decoded = if raw.len() >= 4 && &raw[..4] == b"KLEI" {
                dst_world::save_codec::decode_envelope(&raw).unwrap_or_else(|_| raw.to_vec())
            } else {
                // Also support unprefixed Klei base64+zlib strings (`TheSim:DecodeAndUnzipString`
                // on net payloads without the `KLEI     1D` file prefix).
                let mut wrapped = Vec::with_capacity(11 + raw.len());
                wrapped.extend_from_slice(b"KLEI     1D");
                wrapped.extend_from_slice(&raw);
                dst_world::save_codec::decode_envelope(&wrapped).unwrap_or_else(|_| raw.to_vec())
            };
            lua.create_string(&decoded)
        });
    }
}

pub fn register_sim(lua: &Lua, state: &Rc<RefCell<HostState>>) -> mlua::Result<()> {
    let (sim_tbl, _) = export_lunar_singleton(
        lua,
        "Sim",
        "TheSim",
        TheSimProxy {
            state: Rc::clone(state),
        },
        // Pure-Lua zero-FFI no-ops (JIT-eliminated to 0 instructions on hot tick loops!)
        &[
            "ProfilerPush",
            "ProfilerPop",
            "SetReverbPreset",
            "SetNetbookMode",
            "SetActiveAreaCenterpoint",
            "AddTextureToStreamingGroup",
            "SetRenderPassDefaultEffect",
            "SetErosionTexture",
            "SetHoloTexture",
            "ClearFileSystemAliases",
            "LoadPrefabs",
            "UnloadPrefabs",
            "RegisterPrefab",
            "UnregisterPrefabs",
            "UnregisterAllPrefabs",
            "SendProfileStats",
            "SendHardwareStats",
            "SetDLCEnabled",
            "SetMemInfoTrackingInterval",
            "ValidateLineNumber",
            "ResetError",
            "Quit",
            "ForceAbort",
            "DebugPause",
            "SetListener",
            "SetPersistentStringInClusterSlot",
            "SendJSMessage",
            "UpdateDeviceCaps",
            "PreloadFile",
            "RemapSoundEvent",
            "Reset",
        ],
    )?;
    install_lua_const_stubs(lua, &sim_tbl, &["GetUserPresetFiles"], "{}")?;
    Ok(())
}
