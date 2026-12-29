use crate::host::HostState;
use crate::lunar::{export_lunar_class, install_lua_const_stubs};
use dst_anim::{AnimEventKind, AnimState, FacingModel};
use dst_core::{klei_hash_bytes, Guid, Vec3};
use mlua::{Lua, MultiValue, UserData, UserDataMethods, Value};
use std::cell::RefCell;
use std::rc::Rc;

fn parse_hash_or_str(val: &Value) -> u32 {
    match val {
        Value::String(s) => klei_hash_bytes(&s.as_bytes()),
        Value::Integer(i) => *i as u32,
        Value::Number(n) if n.is_finite() => (n.trunc() as i64) as u32,
        _ => 0,
    }
}

fn display_name_opt(val: &Value) -> Option<String> {
    match val {
        Value::String(s) => Some(s.to_string_lossy()),
        _ => None,
    }
}

/// Real `AnimState` native entity component (`inst.AnimState`, 111 Mach-O methods)
/// backed by `dst_anim::AnimState` and shared `Arc<dst_anim::AnimCatalog>`.
#[derive(Clone)]
pub struct AnimStateProxy {
    pub guid: Guid,
    pub state: Rc<RefCell<HostState>>,
}

impl UserData for AnimStateProxy {
    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        // --- Bank / Build / Skin ---
        methods.add_method("SetBank", |_, this, bank: Value| {
            let h = parse_hash_or_str(&bank);
            let display = display_name_opt(&bank);
            let mut st = this.state.borrow_mut();
            if let Some(rec) = st.entities.get_mut(this.guid) {
                if let Some(anim) = rec.anim_state.as_mut() {
                    anim.set_bank(h);
                    if let Some(name) = display {
                        anim.bank_name = name;
                    }
                }
            }
            Ok(())
        });

        methods.add_method("GetBankHash", |_, this, ()| {
            let h = this
                .state
                .borrow()
                .entities
                .get(this.guid)
                .and_then(|r| r.anim_state.as_ref())
                .map_or(0, AnimState::bank_hash);
            Ok(h as f64)
        });

        methods.add_method("SetBuild", |_, this, build: mlua::String| {
            let raw = build.as_bytes().to_vec();
            let h = klei_hash_bytes(&raw);
            let display = build.to_string_lossy();
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                if let Some(anim) = rec.anim_state.as_mut() {
                    rec.anim_build_raw = raw;
                    anim.set_build(h, display);
                }
            }
            Ok(())
        });

        methods.add_method("GetBuild", |lua, this, ()| {
            let st = this.state.borrow();
            let bytes = st
                .entities
                .get(this.guid)
                .and_then(|r| {
                    let anim = r.anim_state.as_ref()?;
                    if !r.anim_build_raw.is_empty()
                        && klei_hash_bytes(&r.anim_build_raw) == anim.build_hash
                    {
                        Some(r.anim_build_raw.as_slice())
                    } else {
                        Some(anim.get_build().as_bytes())
                    }
                })
                .unwrap_or(&[]);
            lua.create_string(bytes)
        });

        methods.add_method(
            "SetSkin",
            |_, this, (skin_build, _base_build): (mlua::String, Option<mlua::String>)| {
                let raw = skin_build.as_bytes().to_vec();
                let h = klei_hash_bytes(&raw);
                let display = skin_build.to_string_lossy();
                if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                    if let Some(anim) = rec.anim_state.as_mut() {
                        rec.anim_skin_raw = raw;
                        anim.skin_build_hash = h;
                        anim.skin_build_name = display;
                    }
                }
                Ok(())
            },
        );

        methods.add_method("GetSkinBuild", |lua, this, ()| {
            let st = this.state.borrow();
            let bytes = st
                .entities
                .get(this.guid)
                .and_then(|r| {
                    let anim = r.anim_state.as_ref()?;
                    if !r.anim_skin_raw.is_empty()
                        && klei_hash_bytes(&r.anim_skin_raw) == anim.skin_build_hash
                    {
                        Some(r.anim_skin_raw.as_slice())
                    } else {
                        Some(anim.get_skin_build().as_bytes())
                    }
                })
                .unwrap_or(&[]);
            lua.create_string(bytes)
        });

        methods.add_method("IsSkinBuild", |_, this, build: mlua::String| {
            let h = klei_hash_bytes(&build.as_bytes());
            let eq = this
                .state
                .borrow()
                .entities
                .get(this.guid)
                .and_then(|r| {
                    let anim = r.anim_state.as_ref()?;
                    let has_skin = (!r.anim_skin_raw.is_empty()
                        && klei_hash_bytes(&r.anim_skin_raw) == anim.skin_build_hash)
                        || !anim.get_skin_build().is_empty();
                    Some(has_skin && anim.skin_build_hash == h)
                })
                .unwrap_or(false);
            Ok(eq)
        });

        methods.add_method("BuildHasSymbol", |_, this, sym: Value| {
            let sh = parse_hash_or_str(&sym);
            let st = this.state.borrow();
            let ok = st
                .entities
                .get(this.guid)
                .and_then(|r| r.anim_state.as_ref())
                .is_some_and(|a| a.build_has_symbol(&st.anim_catalog, sh));
            Ok(ok)
        });

        // --- Core Playback & Queueing ---
        methods.add_method(
            "PlayAnimation",
            |_, this, (anim, looping): (Value, Option<bool>)| {
                let ah = parse_hash_or_str(&anim);
                let display = display_name_opt(&anim);
                let lp = looping.unwrap_or(false);
                if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                    if let Some(a) = rec.anim_state.as_mut() {
                        a.play_animation(ah, lp);
                        if let Some(name) = display {
                            a.current_anim_name = name;
                        }
                    }
                }
                Ok(())
            },
        );

        methods.add_method(
            "SetBankAndPlayAnimation",
            |_, this, (bank, anim): (Value, Value)| {
                let bh = parse_hash_or_str(&bank);
                let ah = parse_hash_or_str(&anim);
                let b_display = display_name_opt(&bank);
                let a_display = display_name_opt(&anim);
                if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                    if let Some(a) = rec.anim_state.as_mut() {
                        a.set_bank(bh);
                        if let Some(name) = b_display {
                            a.bank_name = name;
                        }
                        a.play_animation(ah, false);
                        if let Some(name) = a_display {
                            a.current_anim_name = name;
                        }
                    }
                }
                Ok(())
            },
        );

        methods.add_method(
            "PushAnimation",
            |_, this, (anim, looping): (Value, Option<bool>)| {
                let ah = parse_hash_or_str(&anim);
                let lp = looping.unwrap_or(false);
                if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                    if let Some(a) = rec.anim_state.as_mut() {
                        a.push_animation(ah, lp);
                    }
                }
                Ok(())
            },
        );

        methods.add_method("SetFrame", |_, this, frame: i32| {
            let mut st = this.state.borrow_mut();
            let cat = std::sync::Arc::clone(&st.anim_catalog);
            if let Some(rec) = st.entities.get_mut(this.guid) {
                if let Some(a) = rec.anim_state.as_mut() {
                    a.set_frame(&cat, frame);
                }
            }
            Ok(())
        });

        methods.add_method("SetTime", |_, this, secs: f64| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                if let Some(a) = rec.anim_state.as_mut() {
                    a.set_time(secs as f32);
                }
            }
            Ok(())
        });

        methods.add_method("SetPercent", |_, this, (anim, pct): (Value, f64)| {
            let ah = parse_hash_or_str(&anim);
            let display = display_name_opt(&anim);
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                if let Some(a) = rec.anim_state.as_mut() {
                    a.set_percent(ah, pct as f32);
                    if let Some(name) = display {
                        a.current_anim_name = name;
                    }
                }
            }
            Ok(())
        });

        methods.add_method("SetDeltaTimeMultiplier", |_, this, mult: f64| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                if let Some(a) = rec.anim_state.as_mut() {
                    a.set_delta_time_multiplier(mult as f32);
                }
            }
            Ok(())
        });

        methods.add_method("FastForward", |lua, this, dt: f64| {
            let mut evs: Vec<AnimEventKind> = Vec::new();
            {
                let mut st = this.state.borrow_mut();
                let cat = std::sync::Arc::clone(&st.anim_catalog);
                if let Some(rec) = st.entities.get_mut(this.guid) {
                    if let Some(a) = rec.anim_state.as_mut() {
                        a.try_fast_forward(&cat, dt as f32, &mut evs)
                            .map_err(mlua::Error::external)?;
                    }
                }
            }
            if !evs.is_empty() {
                if let Ok(push_fn) = lua.globals().raw_get::<mlua::Function>("PushEntityEvent") {
                    for ev in evs {
                        push_fn.call::<()>((this.guid.0, ev.as_lua_event()))?;
                    }
                }
            }
            Ok(())
        });

        methods.add_method("Pause", |_, this, ()| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                if let Some(a) = rec.anim_state.as_mut() {
                    a.pause();
                }
            }
            Ok(())
        });

        methods.add_method("Resume", |_, this, ()| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                if let Some(a) = rec.anim_state.as_mut() {
                    a.resume();
                }
            }
            Ok(())
        });

        methods.add_method("AnimateWhilePaused", |_, this, enabled: bool| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                if let Some(a) = rec.anim_state.as_mut() {
                    a.set_animate_while_paused(enabled);
                }
            }
            Ok(())
        });

        // --- Queries ---
        methods.add_method("IsCurrentAnimation", |_, this, anim: Value| {
            let ah = parse_hash_or_str(&anim);
            let ok = this
                .state
                .borrow()
                .entities
                .get(this.guid)
                .and_then(|r| r.anim_state.as_ref())
                .is_some_and(|a| a.is_current_animation(ah));
            Ok(ok)
        });

        methods.add_method("AnimDone", |_, this, ()| {
            let done = this
                .state
                .borrow()
                .entities
                .get(this.guid)
                .and_then(|r| r.anim_state.as_ref())
                .is_none_or(AnimState::anim_done);
            Ok(done)
        });

        methods.add_method("GetCurrentAnimationLength", |_, this, ()| {
            let st = this.state.borrow();
            let len = st
                .entities
                .get(this.guid)
                .and_then(|r| r.anim_state.as_ref())
                .map_or(0.0, |a| a.get_current_animation_length(&st.anim_catalog));
            Ok(len as f64)
        });

        methods.add_method("GetCurrentAnimationTime", |_, this, ()| {
            let t = this
                .state
                .borrow()
                .entities
                .get(this.guid)
                .and_then(|r| r.anim_state.as_ref())
                .map_or(0.0, AnimState::get_current_animation_time);
            Ok(t as f64)
        });

        methods.add_method("GetCurrentAnimationFrame", |_, this, ()| {
            let st = this.state.borrow();
            let f = st
                .entities
                .get(this.guid)
                .and_then(|r| r.anim_state.as_ref())
                .map_or(0, |a| a.get_current_animation_frame(&st.anim_catalog));
            Ok(f)
        });

        methods.add_method("GetCurrentAnimationNumFrames", |_, this, ()| {
            let st = this.state.borrow();
            let n = st
                .entities
                .get(this.guid)
                .and_then(|r| r.anim_state.as_ref())
                .map_or(0, |a| a.get_current_animation_num_frames(&st.anim_catalog));
            Ok(n)
        });

        methods.add_method("GetCurrentFacing", |_, this, ()| {
            let f = this
                .state
                .borrow()
                .entities
                .get(this.guid)
                .and_then(|r| r.anim_state.as_ref())
                .map_or(8u8, |a| a.current_facing() as u8);
            Ok(f)
        });

        // --- Symbols, Builds, Visual BB & World Symbol Position ---
        methods.add_method("AddOverrideBuild", |_, this, build: mlua::String| {
            let h = klei_hash_bytes(&build.as_bytes());
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                if let Some(a) = rec.anim_state.as_mut() {
                    a.add_override_build(h);
                }
            }
            Ok(())
        });

        methods.add_method("ClearOverrideBuild", |_, this, build: mlua::String| {
            let h = klei_hash_bytes(&build.as_bytes());
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                if let Some(a) = rec.anim_state.as_mut() {
                    a.clear_override_build(h);
                }
            }
            Ok(())
        });

        methods.add_method(
            "OverrideSymbol",
            |_, this, (sym, ov_build, ov_sym): (Value, String, String)| {
                let sh = parse_hash_or_str(&sym);
                if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                    if let Some(a) = rec.anim_state.as_mut() {
                        a.override_symbol(sh, ov_build, ov_sym);
                    }
                }
                Ok(())
            },
        );

        methods.add_method(
            "OverrideItemSkinSymbol",
            |_, this, (sym, ov_build, ov_sym, _item_id, _base_build): (Value, String, String, Option<Value>, Option<Value>)| {
                let sh = parse_hash_or_str(&sym);
                if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                    if let Some(a) = rec.anim_state.as_mut() {
                        a.override_symbol(sh, ov_build, ov_sym);
                    }
                }
                Ok(())
            },
        );

        methods.add_method("ClearOverrideSymbol", |_, this, sym: Value| {
            let sh = parse_hash_or_str(&sym);
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                if let Some(a) = rec.anim_state.as_mut() {
                    a.clear_override_symbol(sh);
                }
            }
            Ok(())
        });

        methods.add_method("ClearAllOverrideSymbols", |_, this, ()| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                if let Some(a) = rec.anim_state.as_mut() {
                    a.clear_all_override_symbols();
                }
            }
            Ok(())
        });

        methods.add_method("GetSymbolOverride", |lua, this, sym: Value| {
            let sh = parse_hash_or_str(&sym);
            let st = this.state.borrow();
            let found = st
                .entities
                .get(this.guid)
                .and_then(|r| r.anim_state.as_ref())
                .and_then(|a| a.get_symbol_override(sh))
                .map(|(b, s)| (b.to_owned(), s.to_owned()));
            match found {
                Some((b, s)) => Ok((
                    Value::String(lua.create_string(b)?),
                    Value::String(lua.create_string(s)?),
                )),
                None => Ok((Value::Nil, Value::Nil)),
            }
        });

        methods.add_method("CompareSymbolBuilds", |_, this, (sym, build): (Value, String)| {
            let sh = parse_hash_or_str(&sym);
            let ok = this
                .state
                .borrow()
                .entities
                .get(this.guid)
                .and_then(|r| r.anim_state.as_ref())
                .is_some_and(|a| a.compare_symbol_builds(sh, &build));
            Ok(ok)
        });

        methods.add_method("GetVisualBB", |_, this, ()| {
            let st = this.state.borrow();
            let bb = st
                .entities
                .get(this.guid)
                .and_then(|r| r.anim_state.as_ref())
                .and_then(|a| a.get_visual_bb(&st.anim_catalog))
                .unwrap_or([0.0, 0.0, 0.0, 0.0]);
            Ok((bb[0] as f64, bb[1] as f64, bb[2] as f64, bb[3] as f64))
        });

        methods.add_method(
            "GetSymbolPosition",
            |_, this, (sym, ox, oy, oz): (Value, Option<f64>, Option<f64>, Option<f64>)| {
                let sh = parse_hash_or_str(&sym);
                let st = this.state.borrow();
                let world_pos = st.entities.world_position(this.guid);
                let offset = Vec3::new(
                    ox.unwrap_or(0.0) as f32,
                    oy.unwrap_or(0.0) as f32,
                    oz.unwrap_or(0.0) as f32,
                );
                let p = match st.entities.get(this.guid).and_then(|r| r.anim_state.as_ref()) {
                    Some(a) => a
                        .try_get_symbol_position(&st.anim_catalog, sh, world_pos, offset)
                        .map_err(mlua::Error::external)?
                        .unwrap_or(world_pos),
                    None => world_pos,
                };
                Ok((p.x as f64, p.y as f64, p.z as f64))
            },
        );

        // --- Visual Metadata (color/layer/scale read back by some gameplay scripts) ---
        methods.add_method("SetScale", |_, this, (sx, sy, sz): (f64, Option<f64>, Option<f64>)| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                if let Some(a) = rec.anim_state.as_mut() {
                    a.scale = [sx as f32, sy.unwrap_or(sx) as f32, sz.unwrap_or(sx) as f32];
                }
            }
            Ok(())
        });

        methods.add_method(
            "SetMultColour",
            |_, this, (r, g, b, alpha): (f64, f64, f64, f64)| {
                if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                    if let Some(a) = rec.anim_state.as_mut() {
                        a.mult_colour = [r as f32, g as f32, b as f32, alpha as f32];
                    }
                }
                Ok(())
            },
        );
        methods.add_method("GetMultColour", |_, this, ()| {
            let c = this
                .state
                .borrow()
                .entities
                .get(this.guid)
                .and_then(|r| r.anim_state.as_ref())
                .map_or([1.0, 1.0, 1.0, 1.0], |a| a.mult_colour);
            Ok((c[0] as f64, c[1] as f64, c[2] as f64, c[3] as f64))
        });

        methods.add_method(
            "SetAddColour",
            |_, this, (r, g, b, alpha): (f64, f64, f64, f64)| {
                if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                    if let Some(a) = rec.anim_state.as_mut() {
                        a.add_colour = [r as f32, g as f32, b as f32, alpha as f32];
                    }
                }
                Ok(())
            },
        );
        methods.add_method("GetAddColour", |_, this, ()| {
            let c = this
                .state
                .borrow()
                .entities
                .get(this.guid)
                .and_then(|r| r.anim_state.as_ref())
                .map_or([0.0, 0.0, 0.0, 0.0], |a| a.add_colour);
            Ok((c[0] as f64, c[1] as f64, c[2] as f64, c[3] as f64))
        });

        methods.add_method("SetLayer", |_, this, layer: u8| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                if let Some(a) = rec.anim_state.as_mut() {
                    a.layer = layer;
                }
            }
            Ok(())
        });
        methods.add_method("GetLayer", |_, this, ()| {
            let l = this
                .state
                .borrow()
                .entities
                .get(this.guid)
                .and_then(|r| r.anim_state.as_ref())
                .map_or(6u8, |a| a.layer);
            Ok(l)
        });

        methods.add_method("SetSortOrder", |_, this, order: i32| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                if let Some(a) = rec.anim_state.as_mut() {
                    a.sort_order = order;
                }
            }
            Ok(())
        });
        methods.add_method("GetSortOrder", |_, this, ()| {
            let o = this
                .state
                .borrow()
                .entities
                .get(this.guid)
                .and_then(|r| r.anim_state.as_ref())
                .map_or(0i32, |a| a.sort_order);
            Ok(o)
        });

        methods.add_method("SetSymbolMultColour", |_, this, (sym, r, g, b, alpha): (Value, f64, f64, f64, f64)| {
            let sh = parse_hash_or_str(&sym);
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                if let Some(a) = rec.anim_state.as_mut() {
                    a.symbol_mult_colours.insert(sh, [r as f32, g as f32, b as f32, alpha as f32]);
                }
            }
            Ok(())
        });
        methods.add_method("GetSymbolMultColour", |_, this, sym: Value| {
            let sh = parse_hash_or_str(&sym);
            let c = this
                .state
                .borrow()
                .entities
                .get(this.guid)
                .and_then(|r| r.anim_state.as_ref())
                .and_then(|a| a.symbol_mult_colours.get(&sh).copied())
                .unwrap_or([1.0, 1.0, 1.0, 1.0]);
            Ok((c[0] as f64, c[1] as f64, c[2] as f64, c[3] as f64))
        });

        methods.add_method("SetHaunted", |_, _, _: MultiValue| Ok(()));
    }
}

/// Converts our `TransformFacingModel` to `dst_anim::FacingModel`.
#[inline]
pub fn to_anim_facing_model(m: crate::entity_store::TransformFacingModel) -> FacingModel {
    match m {
        crate::entity_store::TransformFacingModel::NoFaced => FacingModel::NoFaced,
        crate::entity_store::TransformFacingModel::TwoFaced => FacingModel::TwoFaced,
        crate::entity_store::TransformFacingModel::FourFaced => FacingModel::FourFaced,
        crate::entity_store::TransformFacingModel::SixFaced => FacingModel::SixFaced,
        crate::entity_store::TransformFacingModel::EightFaced => FacingModel::EightFaced,
    }
}

/// Registers `AnimState` Lunar class with pure-Lua zero-FFI no-ops for visual-only shader/tint/bloom methods.
pub fn register_anim_state(lua: &Lua, state: &Rc<RefCell<HostState>>) -> mlua::Result<()> {
    let tbl = export_lunar_class(
        lua,
        "AnimState",
        AnimStateProxy {
            guid: Guid::INVALID,
            state: Rc::clone(state),
        },
        &[
            "Hide",
            "Show",
            "HideSymbol",
            "ShowSymbol",
            "SetFinalOffset",
            "SetOrientation",
            "SetLightOverride",
            "SetSymbolLightOverride",
            "SetBloomEffectHandle",
            "ClearBloomEffectHandle",
            "SetSymbolBloom",
            "ClearSymbolBloom",
            "SetRayTestOnBB",
            "SetErosionParams",
            "SetDepthTestEnabled",
            "SetDepthWriteEnabled",
            "SetSymbolAddColour",
            "OverrideMultColour",
            "SetHue",
            "SetSaturation",
            "SetBrightness",
            "SetSymbolHue",
            "SetSymbolSaturation",
            "SetSymbolBrightness",
            "SetHighlightColour",
            "SetClientsideBuildOverride",
            "SetUILightParams",
            "SetWorldSpaceAmbientLight",
            "UsePointFiltering",
            "SetManualBB",
            "SetSortWorldOffset",
            "SetInheritsSortKey",
            "SetOceanBlendParams",
            "SetDefaultEffectHandle",
            "ClearDefaultEffectHandle",
            "SetSymbolExchange",
            "ClearSymbolExchanges",
            "MakeFacingDirty",
            "AssignItemSkins",
            "SetHatOffset",
            "UseHeadHatExchange",
            "OverrideSkinSymbol",
            "OverrideShade",
            "SetFloatParams",
        ],
    )?;
    install_lua_const_stubs(lua, &tbl, &["GetInheritsSortKey"], "false")?;
    install_lua_const_stubs(lua, &tbl, &["GetHue", "GetSaturation", "GetBrightness"], "0")?;
    Ok(())
}
