use crate::host::HostState;
use crate::lunar::{export_lunar_class, export_lunar_singleton, install_lua_const_stubs};
use dst_core::{Guid, Vec3};
use mlua::{Lua, MultiValue, UserData, UserDataMethods};
use std::cell::RefCell;
use std::rc::Rc;

/// `Follower` native entity component (`inst.Follower`, 4 Mach-O methods).
#[derive(Clone)]
pub struct FollowerProxy {
    pub guid: Guid,
    pub state: Rc<RefCell<HostState>>,
}

impl UserData for FollowerProxy {
    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_method(
            "FollowSymbol",
            |_,
             this,
             (target_guid, symbol, ox, oy, oz): (
                u32,
                String,
                Option<f64>,
                Option<f64>,
                Option<f64>,
            )| {
                let mut st = this.state.borrow_mut();
                if let Some(rec) = st.entities.get_mut(this.guid) {
                    rec.follower_target = if target_guid == 0 {
                        None
                    } else {
                        Some(Guid(target_guid))
                    };
                    rec.follower_symbol = symbol;
                    rec.follower_offset = Vec3::new(
                        ox.unwrap_or(0.0) as f32,
                        oy.unwrap_or(0.0) as f32,
                        oz.unwrap_or(0.0) as f32,
                    );
                }
                Ok(())
            },
        );
        methods.add_method("SetOffset", |_, this, (ox, oy, oz): (f64, f64, f64)| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                rec.follower_offset = Vec3::new(ox as f32, oy as f32, oz as f32);
            }
            Ok(())
        });
        methods.add_method("StopFollowing", |_, this, ()| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                rec.follower_target = None;
                rec.follower_symbol.clear();
            }
            Ok(())
        });
        methods.add_method("IsFollowing", |_, this, ()| {
            Ok(this
                .state
                .borrow()
                .entities
                .get(this.guid)
                .is_some_and(|r| r.follower_target.is_some()))
        });
    }
}

/// `MiniMapEntity` native entity component (`inst.MiniMapEntity`, 12 Mach-O methods).
#[derive(Clone)]
pub struct MiniMapEntityProxy {
    pub guid: Guid,
    pub state: Rc<RefCell<HostState>>,
}

impl UserData for MiniMapEntityProxy {
    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_method("SetIcon", |_, this, icon: String| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                rec.minimap_icon = icon;
            }
            Ok(())
        });
        methods.add_method("CopyIcon", |_, this, other: mlua::AnyUserData| {
            let icon = other
                .borrow::<MiniMapEntityProxy>()
                .ok()
                .and_then(|o| {
                    this.state
                        .borrow()
                        .entities
                        .get(o.guid)
                        .map(|r| r.minimap_icon.clone())
                })
                .unwrap_or_default();
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                rec.minimap_icon = icon;
            }
            Ok(())
        });
        methods.add_method("SetPriority", |_, this, p: i32| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                rec.minimap_priority = p;
            }
            Ok(())
        });
        methods.add_method("SetEnabled", |_, this, enabled: bool| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                rec.minimap_enabled = enabled;
            }
            Ok(())
        });
        methods.add_method("SetCanUseCache", |_, this, v: bool| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                rec.minimap_can_use_cache = v;
            }
            Ok(())
        });
        methods.add_method("SetDrawOverFogOfWar", |_, this, v: bool| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                rec.minimap_draw_over_fog = v;
            }
            Ok(())
        });
        methods.add_method("SetAlwaysOutsideVRS", |_, this, v: bool| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                rec.minimap_always_outside_vrs = v;
            }
            Ok(())
        });
        methods.add_method("GetAlwaysOutsideVRS", |_, this, ()| {
            Ok(this
                .state
                .borrow()
                .entities
                .get(this.guid)
                .is_some_and(|r| r.minimap_always_outside_vrs))
        });
        methods.add_method("SetRestriction", |_, this, r: String| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                rec.minimap_restriction = r;
            }
            Ok(())
        });
        methods.add_method("EntityHasRestriction", |_, this, tag: String| {
            Ok(this
                .state
                .borrow()
                .entities
                .get(this.guid)
                .is_some_and(|r| !r.minimap_restriction.is_empty() && r.minimap_restriction == tag))
        });
        methods.add_method("SetIsFogRevealer", |_, _, _: MultiValue| Ok(()));
        methods.add_method("SetIsProxy", |_, _, _: MultiValue| Ok(()));
    }
}

macro_rules! define_stub_userdata {
    ($name:ident) => {
        #[derive(Clone, Copy, Debug, Default)]
        pub struct $name;
        impl UserData for $name {
            fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
                // Ensure `mlua` creates a mutable `Table` for `metatable.__index` so
                // `export_lunar_class` can populate pure-Lua zero-FFI methods on `_G.<Class>`.
                methods.add_method("_lunar_stub", |_, _, ()| Ok(()));
            }
        }
    };
}

// Tier-2 pure headless visual/audio/cosmetic stub classes (zero-FFI Lua no-ops on `_G.<ClassName>`)
define_stub_userdata!(SoundEmitterStub);
define_stub_userdata!(DynamicShadowStub);
define_stub_userdata!(StaticShadowStub);
define_stub_userdata!(ShadowManagerStub);
define_stub_userdata!(MapLayerManagerStub);
define_stub_userdata!(WaveComponentStub);
define_stub_userdata!(VFXEffectStub);
define_stub_userdata!(ParticleEmitterStub);
define_stub_userdata!(LabelStub);
define_stub_userdata!(DebugRenderStub);
define_stub_userdata!(PostProcessorStub);
define_stub_userdata!(EnvelopeManagerStub);
define_stub_userdata!(FontManagerStub);
define_stub_userdata!(ShadeRendererStub);
define_stub_userdata!(SystemServiceStub);
define_stub_userdata!(InventoryProxyStub);
define_stub_userdata!(ItemServerProxyStub);
define_stub_userdata!(ManifestManagerStub);
define_stub_userdata!(AccountManagerStub);
define_stub_userdata!(GraphicsOptionsStub);
define_stub_userdata!(TwitchOptionsStub);
define_stub_userdata!(RawImguiStub);
define_stub_userdata!(PhysicsWakerStub);
define_stub_userdata!(ClientSleepableStub);

/// Registers `Follower`, `MiniMapEntity`, and all Tier-2 headless visual/audio/cosmetic `Lunar<T>`
/// stubs. Using pure-Lua `function() end` closures on `_G.<ClassName>` lets LuaJIT inline and
/// eliminate audio, shadow, particle, and cosmetic calls to 0 machine instructions.
pub fn register_tier2_stubs(lua: &Lua, state: &Rc<RefCell<HostState>>) -> mlua::Result<()> {
    export_lunar_class(
        lua,
        "Follower",
        FollowerProxy {
            guid: Guid::INVALID,
            state: Rc::clone(state),
        },
        &[],
    )?;
    export_lunar_class(
        lua,
        "MiniMapEntity",
        MiniMapEntityProxy {
            guid: Guid::INVALID,
            state: Rc::clone(state),
        },
        &[],
    )?;

    // SoundEmitter (pure-Lua zero-FFI no-ops + PlayingSound -> false)
    let sound_tbl = export_lunar_class(
        lua,
        "SoundEmitter",
        SoundEmitterStub,
        &[
            "PlaySound",
            "PlaySoundWithParams",
            "KillSound",
            "KillAllSounds",
            "SetParameter",
            "SetVolume",
            "OverrideVolumeMultiplier",
            "SetMute",
        ],
    )?;
    install_lua_const_stubs(lua, &sound_tbl, &["PlayingSound", "GetEntity"], "false")?;

    // Visual / Audio / Platform Tier-2 stubs
    export_lunar_class(
        lua,
        "DynamicShadow",
        DynamicShadowStub,
        &["Enable", "SetSize"],
    )?;
    export_lunar_class(lua, "StaticShadow", StaticShadowStub, &["SetSize"])?;
    export_lunar_class(
        lua,
        "ShadowManager",
        ShadowManagerStub,
        &["GenerateStaticShadows", "SetTexture"],
    )?;
    export_lunar_class(
        lua,
        "MapLayerManager",
        MapLayerManagerStub,
        &[
            "CreateRenderLayer",
            "ReleaseRenderLayer",
            "SetPrimaryColor",
            "SetSecondaryColor",
            "SetSecondaryColorDusk",
            "SetMinimapColor",
            "SetSampleStyle",
        ],
    )?;
    export_lunar_class(
        lua,
        "WaveComponent",
        WaveComponentStub,
        &[
            "SetWaveParams",
            "SetWaveSize",
            "SetWaveTexture",
            "SetWaveEffect",
            "Init",
            "SetWaveMotion",
        ],
    )?;
    export_lunar_class(
        lua,
        "VFXEffect",
        VFXEffectStub,
        &[
            "InitEmitters",
            "SetRenderResources",
            "SetMaxNumParticles",
            "SetMaxLifetime",
            "SetColourEnvelope",
            "SetScaleEnvelope",
            "SetBlendMode",
            "EnableBloomPass",
            "SetUVFrameSize",
            "SetSortOrder",
            "SetSortOffset",
            "SetFollowEmitter",
            "SetWorldSpaceEmitter",
            "SetRotationStatus",
            "SetRotateOnVelocity",
            "SetAcceleration",
            "SetDragCoefficient",
            "SetAngularAcceleration",
            "SetAngularDragCoefficient",
            "AddParticle",
            "AddParticleUV",
            "AddRotatingParticle",
            "AddRotatingParticleUV",
            "ClearAllParticles",
            "FastForward",
            "SetLayer",
            "SetRadius",
            "SetKillOnEntityDeath",
            "SetSpawnVectors",
            "SetSpawnVectorsVEC",
            "SetGroundPhysics",
            "EnableDepthTest",
            "EnableDepthWrite",
            "SetIsTrailEmitter",
        ],
    )?;
    export_lunar_class(
        lua,
        "ParticleEmitter",
        ParticleEmitterStub,
        &[
            "SetRenderResources",
            "SetMaxNumParticles",
            "SetMaxLifetime",
            "SetColourEnvelope",
            "SetScaleEnvelope",
            "SetBlendMode",
            "AddParticle",
            "ClearAllParticles",
            "FastForward",
            "SetLayer",
        ],
    )?;
    export_lunar_class(
        lua,
        "Label",
        LabelStub,
        &[
            "Enable",
            "SetText",
            "SetFont",
            "SetFontSize",
            "SetUIOffset",
            "SetWorldOffset",
            "SetColour",
        ],
    )?;
    export_lunar_class(
        lua,
        "DebugRender",
        DebugRenderStub,
        &[
            "Flush",
            "SetZ",
            "SetRenderLoop",
            "SetMiniMap",
            "SetLineWidth",
            "Line",
            "String",
            "Circle",
            "Box",
            "Poly",
            "Triangle",
        ],
    )?;
    export_lunar_class(
        lua,
        "PostProcessor",
        PostProcessorStub,
        &[
            "SetColourCubeData",
            "SetColourCubeLerp",
            "SetOverlayTex",
            "SetOverlayBlend",
            "SetDistortionFactor",
            "SetDistortionRadii",
            "SetBloomSamplerParams",
            "SetUniformVariable",
            "EnablePostProcessEffect",
            "AddPostProcessEffect",
        ],
    )?;
    export_lunar_class(
        lua,
        "EnvelopeManager",
        EnvelopeManagerStub,
        &[
            "AddColourEnvelope",
            "AddFloatEnvelope",
            "AddVector2Envelope",
        ],
    )?;
    export_lunar_class(lua, "FontManager", FontManagerStub, &["RegisterFont"])?;
    export_lunar_class(
        lua,
        "ShadeRenderer",
        ShadeRendererStub,
        &[
            "Enable",
            "Update",
            "CreateShadeType",
            "SetShadeMaxRotation",
            "SetShadeRotationSpeed",
            "SetShadeMaxTranslation",
            "SetShadeTranslationSpeed",
            "SetShadeMaxScale",
            "SetShadeScaleSpeed",
            "SetShadeStrength",
            "SpawnShade",
            "RemoveShade",
        ],
    )?;
    export_lunar_class(
        lua,
        "PhysicsWaker",
        PhysicsWakerStub,
        &[
            "SetTimeBetweenWakeTests",
            "SetMaxWakeDist",
            "StartWakeTests",
            "StopWakeTests",
        ],
    )?;
    export_lunar_class(lua, "ClientSleepable", ClientSleepableStub, &[])?;
    export_lunar_class(
        lua,
        "GraphicsOptions",
        GraphicsOptionsStub,
        &["SetSmallTexturesMode"],
    )?;
    export_lunar_class(lua, "TwitchOptions", TwitchOptionsStub, &["Stop", "Start"])?;
    export_lunar_class(
        lua,
        "AccountManager",
        AccountManagerStub,
        &["Login", "Logout"],
    )?;

    // Singletons for Tier-2 platform/cosmetic services (with catch-all __index fallback for
    // the 99 cosmetic `TheInventory:AddScrapbook*Key` / `AddRestrictedBuildFromLua` calls)
    let (sys_tbl, _) = export_lunar_singleton(
        lua,
        "SystemService",
        "TheSystemService",
        SystemServiceStub,
        &[
            "SetStalling",
            "PrepareStorage",
            "OverwriteStorage",
            "EnableStorage",
            "EnableAutosave",
            "AdjustDisplaySafeArea",
        ],
    )?;
    install_lua_const_stubs(
        lua,
        &sys_tbl,
        &[
            "IsStorageAvailable",
            "IsStorageEnabled",
            "IsAutosaveEnabled",
        ],
        "true",
    )?;
    install_lua_const_stubs(lua, &sys_tbl, &["IsDisplaySafeAreaAdjusted"], "false")?;

    let (inv_tbl, _) = export_lunar_singleton(
        lua,
        "InventoryProxy",
        "TheInventory",
        InventoryProxyStub,
        &[
            "AddRestrictedBuildFromLua",
            "AddSkinLinkInput",
            "AddSkinSetInput",
            "AddSkinDLCInput",
            "AddFreeItemForEveryone",
            "AddCookBookKey",
            "AddPlantRegistryKey",
            "AddSkillTreeKey",
            "AddGenericKVKey",
            "AddEmoji",
            "StartGetAllItems",
            "CancelGetAllItems",
            "ForceLoadOfflineCache",
        ],
    )?;
    install_lua_const_stubs(
        lua,
        &inv_tbl,
        &[
            "CheckOwnership",
            "CheckClientOwnership",
            "CheckOwnershipGetLatest",
            "IsDownloadingInventory",
            "HasDownloadedInventory",
            "HasSupportForOfflineSkins",
        ],
        "false",
    )?;
    let inv_mt: mlua::Table = lua
        .load("local noop = function() end; return { __index = function() return noop end }")
        .eval()?;
    inv_tbl.set_metatable(Some(inv_mt));

    let (items_tbl, _) = export_lunar_singleton(
        lua,
        "ItemServerProxy",
        "TheItems",
        ItemServerProxyStub,
        &[],
    )?;
    install_lua_const_stubs(lua, &items_tbl, &["IsBarterQueueEnabled"], "false")?;

    export_lunar_singleton(
        lua,
        "ManifestManager",
        "ManifestManager",
        ManifestManagerStub,
        &[
            "LoadModManifest",
            "UnloadModManifest",
            "AddFileToModManifest",
        ],
    )?;
    let (imgui_tbl, _) =
        export_lunar_singleton(lua, "RawImgui", "TheRawImgui", RawImguiStub, &[])?;
    install_lua_const_stubs(lua, &imgui_tbl, &["IsImguiEnabled"], "false")?;

    Ok(())
}
