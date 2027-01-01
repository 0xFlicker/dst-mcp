//! Authoritative DST Lua gameplay bootstrap (`Stage B2-B5`) loading unmodified `scripts.zip`
//! core modules (`simutil`, `actions`, `bufferedaction`, `standardcomponents`, `update`, etc.)
//! and constructing the authoritative `TheWorld` singleton wired to `dst-world` + `dst-physics`.

use crate::error::SimError;
use dst_core::Guid;
use dst_lua::{BootProfile, DstLuaHost};
use dst_world::{ShardKind, WorldClockSnapshot};
use mlua::{AnyUserData, ObjectLike, Table, Value};
use std::rc::Rc;

/// Validated initial world clock, season, nightmare phase, weather, and default ambient lighting
/// derived from a saved [`WorldClockSnapshot`] (or shard defaults when no snapshot clock exists).
#[derive(Clone, Debug)]
pub struct ValidatedWorldEnv {
    pub cycles: u32,
    pub phase: &'static str,
    pub cave_phase: &'static str,
    pub time_frac: f32,
    pub season: &'static str,
    pub temperature: f32,
    pub is_fullmoon: bool,
    pub is_raining: bool,
    pub is_snowing: bool,
    pub wetness: f32,
    pub moisture: f32,
    pub nightmare_phase: &'static str,
    pub default_ambient_rgb: [f32; 3],
}

/// Validates a parsed [`WorldClockSnapshot`] (`F-016`), rejecting unrecognized or inconsistent
/// phase, season, full-moon, or nightmare state and deriving consistent dependent flags + ambient RGB.
pub fn validate_world_env(
    shard: ShardKind,
    clock: Option<&WorldClockSnapshot>,
) -> Result<ValidatedWorldEnv, SimError> {
    let is_caves = matches!(shard, ShardKind::Caves);
    let default_phase = if is_caves { "night" } else { "day" };

    if let Some(c) = clock {
        c.validate().map_err(|e| SimError::InvalidConfig(e.to_string()))?;
    }

    let (
        cycles,
        phase_str,
        total_time,
        rem_time,
        season_str,
        nm_opt,
        is_fullmoon,
        moisture,
        wetness,
        precip_type,
        saved_temp,
        saved_ambient,
    ) = match clock {
        Some(c) => (
            c.cycles,
            if c.phase.is_empty() {
                default_phase
            } else {
                c.normalized_phase()
            },
            c.total_time_in_phase,
            c.remaining_time_in_phase,
            if c.season.is_empty() {
                "autumn"
            } else {
                c.season.as_str()
            },
            c.nightmare_phase.as_deref(),
            c.is_fullmoon,
            c.moisture,
            c.wetness,
            c.precip_type.as_str(),
            c.temperature,
            Some(c.default_ambient_rgb(shard)),
        ),
        None => (
            0,
            default_phase,
            0.0,
            0.0,
            "autumn",
            None,
            false,
            0.0,
            0.0,
            "none",
            None,
            None,
        ),
    };

    let phase: &'static str = match phase_str {
        "day" => "day",
        "dusk" => "dusk",
        "night" => "night",
        other => {
            return Err(SimError::InvalidConfig(format!(
                "unsupported saved world phase '{other}' (expected day|dusk|night)"
            )));
        }
    };

    let season: &'static str = match season_str {
        "autumn" => "autumn",
        "winter" => "winter",
        "spring" => "spring",
        "summer" => "summer",
        other => {
            return Err(SimError::InvalidConfig(format!(
                "unsupported saved world season '{other}' (expected autumn|winter|spring|summer)"
            )));
        }
    };

    let nightmare_phase: &'static str = match nm_opt {
        None | Some("") | Some("calm") => "calm",
        Some("warn") => "warn",
        Some("wild") => "wild",
        Some("dawn") => "dawn",
        Some(other) => {
            return Err(SimError::InvalidConfig(format!(
                "unsupported saved nightmare phase '{other}' (expected calm|warn|wild|dawn)"
            )));
        }
    };

    let (segs_day, segs_dusk, segs_night, total_segs_u32) = match clock {
        Some(c) => {
            let sum = c
                .segs_day
                .checked_add(c.segs_dusk)
                .and_then(|s| s.checked_add(c.segs_night))
                .ok_or_else(|| {
                    SimError::InvalidConfig(format!(
                        "saved clock segment counts overflow u32: ({}, {}, {})",
                        c.segs_day, c.segs_dusk, c.segs_night
                    ))
                })?;
            if sum > 0 {
                (c.segs_day, c.segs_dusk, c.segs_night, sum)
            } else {
                (8u32, 4u32, 4u32, 16u32)
            }
        }
        None => (8u32, 4u32, 4u32, 16u32),
    };
    let total_segs = total_segs_u32 as f32;
    let day_span = segs_day as f32 / total_segs;
    let dusk_span = segs_dusk as f32 / total_segs;
    let night_span = segs_night as f32 / total_segs;
    let phase_segs = match phase {
        "day" => segs_day,
        "dusk" => segs_dusk,
        _ => segs_night,
    };

    if !rem_time.is_finite() || rem_time < 0.0 || !total_time.is_finite() || total_time < 0.0 {
        return Err(SimError::InvalidConfig(format!(
            "invalid saved phase timing: total={total_time}, remaining={rem_time}"
        )));
    }
    if total_time > 0.0 && rem_time > total_time + 1e-3 {
        return Err(SimError::InvalidConfig(format!(
            "inconsistent saved phase timing: remaining ({rem_time}) > total ({total_time})"
        )));
    }
    if !moisture.is_finite()
        || !wetness.is_finite()
        || saved_temp.is_some_and(|t| !t.is_finite())
    {
        return Err(SimError::InvalidConfig(
            "non-finite weather values in saved WorldClockSnapshot".to_owned(),
        ));
    }

    let phase_start_frac = match phase {
        "day" => 0.0f32,
        "dusk" => day_span,
        "night" => day_span + dusk_span,
        _ => 0.0f32,
    };
    let phase_span = match phase {
        "day" => day_span,
        "dusk" => dusk_span,
        _ => night_span,
    };
    let time_frac = if total_time > 0.0 {
        let elapsed_in_phase = (total_time - rem_time).clamp(0.0, total_time) / total_time;
        (phase_start_frac + elapsed_in_phase * phase_span).clamp(0.0, 1.0)
    } else if rem_time > 0.0 {
        let inferred_phase_secs = (phase_segs as f64) * 30.0;
        if inferred_phase_secs <= 0.0 || (rem_time as f64) > inferred_phase_secs + 1e-3 {
            return Err(SimError::InvalidConfig(format!(
                "inconsistent saved remaining_time_in_phase ({rem_time}) exceeds inferred '{phase}' phase duration ({inferred_phase_secs}s from {phase_segs} segments)"
            )));
        }
        let elapsed_in_phase =
            (((inferred_phase_secs - rem_time as f64) / inferred_phase_secs) as f32).clamp(0.0, 1.0);
        (phase_start_frac + elapsed_in_phase * phase_span).clamp(0.0, 1.0)
    } else {
        phase_start_frac
    };

    let default_temp = if is_caves {
        match season {
            "winter" => 5.0,
            "summer" => 25.0,
            _ => 15.0,
        }
    } else {
        match season {
            "winter" => -5.0,
            "summer" => 45.0,
            "spring" => 18.0,
            _ => 25.0,
        }
    };
    // Preserve explicit saved temperatures including exact `0.0°` freezing (`F-016`)!
    let temperature = saved_temp.unwrap_or(default_temp);

    let is_raining = precip_type == "rain" || precip_type == "acidrain";
    let is_snowing = precip_type == "snow";

    let default_ambient_rgb = saved_ambient.unwrap_or(if is_caves {
        [0.0, 0.0, 0.0]
    } else {
        match phase {
            "night" => [0.0, 0.0, 0.0],
            "dusk" => [0.4, 0.4, 0.5],
            _ => [1.0, 0.902, 0.620],
        }
    });

    Ok(ValidatedWorldEnv {
        cycles,
        phase,
        cave_phase: if is_caves { phase } else { "day" },
        time_frac,
        season,
        temperature,
        is_fullmoon,
        is_raining,
        is_snowing,
        wetness: wetness.max(0.0),
        moisture: moisture.max(0.0),
        nightmare_phase,
        default_ambient_rgb,
    })
}

/// Boots the full authoritative DST server gameplay Lua runtime on top of `BootProfile::GameplayCore`
/// and spawns the authoritative `TheWorld` singleton with `Map`, `Pathfinder`, `GroundCreep`,
/// `RoadManager`, `topology`, validated `state` (restored from `clock` when present), and
/// tile-edge physics walls.
///
/// Returns `(world_guid, validated_env)`.
pub fn boot_world_runtime(
    host: &DstLuaHost,
    shard: ShardKind,
    clock: Option<&WorldClockSnapshot>,
    ambient_override: Option<[f32; 3]>,
    enable_dynamic_world: bool,
) -> Result<(Guid, ValidatedWorldEnv), SimError> {
    let env = validate_world_env(shard, clock)?;
    let ambient_rgb = ambient_override.unwrap_or(env.default_ambient_rgb);
    host.boot_gameplay_runtime(BootProfile::GameplayCore)?;

    let is_caves = matches!(shard, ShardKind::Caves);
    let has_ocean = matches!(shard, ShardKind::Surface);
    let has_ambient_override = ambient_override.is_some();

    let snap_tbl = host.lua().create_table()?;
    snap_tbl.raw_set("enable_dynamic_world", enable_dynamic_world)?;
    snap_tbl.raw_set("has_ambient_override", has_ambient_override)?;
    if let Some(c) = clock {
        snap_tbl.raw_set("has_snapshot", true)?;
        snap_tbl.raw_set("segs_day", c.segs_day)?;
        snap_tbl.raw_set("segs_dusk", c.segs_dusk)?;
        snap_tbl.raw_set("segs_night", c.segs_night)?;
        snap_tbl.raw_set("total_time_in_phase", c.total_time_in_phase as f64)?;
        snap_tbl.raw_set("remaining_time_in_phase", c.remaining_time_in_phase as f64)?;
        snap_tbl.raw_set("moon_phase_cycle", c.moon_phase_cycle)?;
        snap_tbl.raw_set("elapsed_days_in_season", c.elapsed_days_in_season)?;
        snap_tbl.raw_set("remaining_days_in_season", c.remaining_days_in_season)?;
        snap_tbl.raw_set("nightmare_remaining_time", c.nightmare_remaining_time as f64)?;
        snap_tbl.raw_set("precip_type", c.precip_type.as_str())?;
        snap_tbl.raw_set("snow_level", c.snow_level as f64)?;
    } else {
        snap_tbl.raw_set("has_snapshot", false)?;
    }

    // Rust-backed canonical entity-ownership validator for `SerializeUserSession` /
    // `DeleteUserSession` (`F-070`): resolves `HostState.registered_clients` by `userid` directly
    // in Rust, requires exact Lua table pointer identity with `Ents[canonical_guid]`, and checks
    // both `player.GUID` and native `EntityProxy:GetGUID()`. Immune to spoofing mutable Lua fields
    // (`A.userid = B.userid; A.Network = B.Network`).
    let state_for_session = Rc::clone(host.state());
    let verify_session_owner =
        host.lua()
            .create_function(move |lua, (op_name, player_val): (String, Value)| {
                let Value::Table(player_tbl) = player_val else {
                    return Err(mlua::Error::RuntimeError(format!(
                        "{op_name} called with non-table player entity in headless dst-sim"
                    )));
                };
                let lua_uid: String = player_tbl.raw_get::<String>("userid").map_err(|_| {
                    mlua::Error::RuntimeError(format!(
                        "{op_name} requires a non-empty string player.userid in headless dst-sim"
                    ))
                })?;
                if lua_uid.is_empty() {
                    return Err(mlua::Error::RuntimeError(format!(
                        "{op_name} requires a non-empty string player.userid in headless dst-sim"
                    )));
                }
                let canonical_guid = {
                    let st = state_for_session.borrow();
                    let client = st.registered_clients.get(&lua_uid).ok_or_else(|| {
                        mlua::Error::RuntimeError(format!(
                            "{op_name} rejected unregistered userid '{lua_uid}' in headless dst-sim"
                        ))
                    })?;
                    let guid = client.entity_guid.ok_or_else(|| {
                        mlua::Error::RuntimeError(format!(
                            "{op_name} rejected client '{lua_uid}' with no live bound entity"
                        ))
                    })?;
                    let rec = st.entities.get(guid).ok_or_else(|| {
                        mlua::Error::RuntimeError(format!(
                            "{op_name} rejected retired entity for userid '{lua_uid}'"
                        ))
                    })?;
                    if rec.user_id != lua_uid {
                        return Err(mlua::Error::RuntimeError(format!(
                            "{op_name} rejected stale entity binding for userid '{lua_uid}'"
                        )));
                    }
                    guid
                };
                let ents: Table = lua.globals().raw_get("Ents")?;
                let canonical_ent: Table = ents.raw_get(canonical_guid.0).map_err(|_| {
                    mlua::Error::RuntimeError(format!(
                        "{op_name} rejected userid '{lua_uid}': canonical entity {} missing from Ents",
                        canonical_guid.0
                    ))
                })?;
                if canonical_ent.to_pointer() != player_tbl.to_pointer() {
                    return Err(mlua::Error::RuntimeError(format!(
                        "{op_name} rejected entity that is not the canonical registered player table for '{lua_uid}' (canonical guid={})",
                        canonical_guid.0
                    )));
                }
                let table_guid: u32 = player_tbl.raw_get("GUID").unwrap_or(0);
                if table_guid != canonical_guid.0 {
                    return Err(mlua::Error::RuntimeError(format!(
                        "{op_name} rejected entity with mismatched GUID {table_guid} != {}",
                        canonical_guid.0
                    )));
                }
                let ent_ud: AnyUserData = player_tbl.raw_get("entity").map_err(|_| {
                    mlua::Error::RuntimeError(format!(
                        "{op_name} rejected entity with missing native EntityProxy handle"
                    ))
                })?;
                let native_guid: u32 = ent_ud.call_method("GetGUID", ())?;
                if native_guid != canonical_guid.0 {
                    return Err(mlua::Error::RuntimeError(format!(
                        "{op_name} rejected entity whose native GetGUID()={native_guid} != {}",
                        canonical_guid.0
                    )));
                }
                Ok(lua_uid)
            })?;

    // 1. Install auto-vivifying `STRINGS`, `Profile`, `TheCamera`, `EmitterManager`, `Prefabs`,
    //    `CreateEntity`, `SpawnPrefab`, `RegisterPrefabs`, `OnRemoveEntity`, `OnEntityWake`,
    //    `OnEntitySleep`, `OnPhysicsWake`, `OnPhysicsSleep`, `PushEntityEvent`, and load real
    //    DST `simutil`, `bufferedaction`, `actions`, `equipslotutil`, `techtree`,
    //    `standardcomponents`, `components/lootdropper`, `update`!
    let boot_lua = r##"
        local is_caves, has_ocean, init_cycles, init_time, init_phase, init_cavephase, init_season, init_temp, init_nm, init_fullmoon, init_raining, init_snowing, init_wetness, init_moisture, verify_session_owner, snap_clock = ...
        local enable_dynamic_world = snap_clock.enable_dynamic_world == true
        local has_ambient_override = snap_clock.has_ambient_override == true

        -- Declare additional globals required by DST gameplay scripts under `strict.lua`
        -- (mirroring real `scripts/main.lua` startup declarations).
        global(
            "CAN_USE_DBUI", "CHEATS_ENABLED", "SOUNDDEBUG_ENABLED",
            "WORLDSTATEDEBUG_ENABLED", "DEBUG_MENU_ENABLED", "DEBUGGER_ENABLED",
            "ENCODE_SAVES", "MODS_ENABLED", "CREATING_SCRAPBOOK_DATA",
            "SERVER_TERMINATION_TIMER", "IsIntegrityChecking",
            "IsConsole", "IsNotConsole", "IsSteam", "IsPS4", "IsPS5",
            "IsXB1", "IsSwitch", "IsWin32", "IsLinux", "IsRail", "IsOSX",
            "CreateEntity", "SpawnPrefab", "ReplacePrefab", "RegisterPrefabs", "LoadPrefabFile",
            "OnRemoveEntity", "RemoveEntity", "PushEntityEvent",
            "OnEntityWake", "OnEntitySleep", "OnPhysicsWake", "OnPhysicsSleep",
            "Update", "StaticUpdate", "PostUpdate", "WallUpdate", "PostPhysicsWallUpdate",
            "RunScheduler", "RunStaticScheduler", "SpawnSaveRecord",
            "AllRecipes", "TECH", "CHARACTER_INGREDIENT", "IsRecipeValid",
            "GetRandomItem", "GetRandomKey", "GetRandomWithVariance",
            "WeightedRandomChoice", "FunctionOrValue", "GetGameModeProperty",
            "TheFocalPoint", "TheMixer", "TheInput", "TheInputProxy", "TheFrontEnd",
            "TheInventory", "TheItems", "TheShard", "TheNet", "TheSim",
            "TheGlobalInstance", "WORLD_TILES", "GROUND", "TILE_SCALE",
            "FRAMES", "TUNING", "COLLISION", "EQUIPSLOTS", "FACING_RIGHT",
            "Prefabs", "PREFABDEFINITIONS", "Prefab", "Asset",
            "CanEntitySeeTarget", "CanEntitySeePoint", "CanEntitySeeInDark",
            "FindEntity", "GetClosestInstWithTag", "FindWalkableOffset",
            "BufferedAction", "ACTIONS", "ACTION_MOD_IDS", "COMPONENT_ACTIONS",
            "RPC", "SendRPCToServer", "CLIENT_RPC", "SendRPCToClient",
            "SHARD_RPC", "SendRPCToShard", "DeleteUserSession", "SerializeUserSession",
            "GetNewDeathAnnouncementString", "GetNewRezAnnouncementString",
            "GetNewRevivedAnnouncementString", "GetWorld", "GetPlayer",
            "MakeCharacterPhysics", "MakeGiantCharacterPhysics", "MakeObstaclePhysics",
            "MakeSmallObstaclePhysics", "MakeInventoryPhysics", "MakeProjectilePhysics",
            "MakeFlyingCharacterPhysics", "MakeGhostPhysics",
            "RemovePhysicsColliders", "ChangeToObstaclePhysics", "ChangeToCharacterPhysics",
            "ChangeToInventoryPhysics", "ChangeToGhostPhysics", "ChangeToInventoryItemPhysics",
            "Launch", "Launch2", "LaunchAt", "LaunchAndClearArea",
            "SetDebugEntity", "GetDebugEntity", "GetDebugString", "dprint", "print",
            "InGamePlay", "IsPaused", "PrefabExists",
            "c_find", "c_findnext", "c_spawn", "c_give", "c_gonext",
            "IsSpecialEventActive", "WORLD_SPECIAL_EVENT", "SPECIAL_EVENTS",
            "IsAny_YearOfThe_SpecialEventActive", "IsFestivalEventActive",
            "GetCurrentFestivalEvent", "IsDST", "IsMigrating",
            "BRANCH", "PLATFORM", "CONFIGURATION", "APP_VERSION", "DataDumper",
            "TheSkillTree", "SKILLTREE_DEFS", "SKILLTREE_METAINFO",
            "TheRecipeBook", "TheCookbook", "ThePlantRegistry", "TheGenericKV",
            "TheScrapbookPartitions", "TheCraftingMenuProfile", "TheLoadingTips",
            "EventAchievements", "SaveGameIndex", "ShardGameIndex", "ShardSaveGameIndex",
            "ShadowManager", "RoadManager", "EnvelopeManager", "PostProcessor",
            "FontManager", "MapLayerManager", "Roads", "EmitterManager",
            "TheWorld", "ThePlayer", "AllPlayers", "STRINGS", "Profile", "TheCamera",
            "TheRawImgui", "LOC", "CLIENT_REQUESTED_ACTION", "ACTIONS_MAP_REMAP",
            "HandleRPCQueue", "TickRPCQueue", "HandleUserCmdQueue",
            "CheckForUpsellTimeout", "CheckDemoTimeout", "ShadeEffectUpdate",
            "HandleClassInstanceTracking", "ShowBadHashUI", "dbg_IsInPool",
            "SimTearingDown", "SimShuttingDown", "HashesMessageState", "global_error_widget",
            "num_updating_ents", "num_wallupdating_ents", "GetMaxItemSlots",
            "PerformingRestart", "known_error_key", "DEBUG_MODE",
            "AwardPlayerAchievement", "AwardRadialAchievement",
            "NotifyPlayerProgress", "NotifyPlayerPresence", "NotifyProgress",
            "NotifyLoadingState", "GetSkinData", "PREFAB_SKINS",
            "PREFAB_SKINS_IDS", "PREFAB_SKINS_SHOULD_NOT_SELECT", "WORLDSTATETAGS",
            "POPULATING",
            "_DST_SIM_EVENTS", "_DST_SIM_TRACE_EVENT", "_DST_SIM_DRAIN_EVENTS",
            "_DST_SIM_USER_SESSIONS", "_DST_SIM_SESSION_LOG"
        )

        CAN_USE_DBUI = false
        CHEATS_ENABLED = false
        SOUNDDEBUG_ENABLED = false
        WORLDSTATEDEBUG_ENABLED = false
        DEBUG_MENU_ENABLED = false
        DEBUGGER_ENABLED = false
        ENCODE_SAVES = true
        MODS_ENABLED = false
        CREATING_SCRAPBOOK_DATA = false
        function IsConsole() return false end
        function IsNotConsole() return true end
        function IsSteam() return true end
        function IsPS4() return false end
        function IsPS5() return false end
        function IsXB1() return false end
        function IsSwitch() return false end
        function IsWin32() return false end
        function IsLinux() return false end
        function IsRail() return false end
        function IsOSX() return true end

        -- Auto-vivifying STRINGS proxy so any prefab/component indexing STRINGS.NAMES.* etc. succeeds.
        local function make_strings_node()
            return setmetatable({}, {
                __index = function(t, k)
                    local child = make_strings_node()
                    rawset(t, k, child)
                    return child
                end,
                __tostring = function() return "" end,
            })
        end
        STRINGS = make_strings_node()

        Profile = {
            GetMovementPredictionEnabled = function() return false end,
            GetAutoLoginEnabled = function() return false end,
            GetPlayInstance = function() return 1 end,
            GetInstallID = function() return "dst-sim" end,
            GetValue = function() return nil end,
            SetValue = function() end,
            GetSkillTree = function() return {} end,
        }
        TheCamera = {
            GetHeading = function() return 45 end,
            GetHeadingTarget = function() return 45 end,
            GetDownVec = function() return Vector3(0.70710678, 0, 0.70710678) end,
            GetRightVec = function() return Vector3(0.70710678, 0, -0.70710678) end,
            Shake = function() end,
            SetTarget = function() end,
            Snap = function() end,
            Update = function() end,
        }
        TheMixer = {
            PushMix = function() end,
            PopMix = function() end,
            SetLevel = function() end,
            Update = function() end,
        }
        TheInput = {
            ControllerAttached = function() return false end,
            IsControlPressed = function() return false end,
            IsKeyDown = function() return false end,
            GetWorldPosition = function() return Vector3(0, 0, 0) end,
            OnUpdate = function() end,
            PlatformUsesVirtualKeyboard = function() return false end,
            AddGeneralControlHandler = function() return { Remove = function() end } end,
            AddControlHandler = function() return { Remove = function() end } end,
            AddKeyDownHandler = function() return { Remove = function() end } end,
            AddKeyUpHandler = function() return { Remove = function() end } end,
            AddMoveHandler = function() return { Remove = function() end } end,
        }
        TheInputProxy = {}
        TheFrontEnd = {
            Update = function() end,
            OnRenderImGui = function() end,
        }
        ShardGameIndex = {
            GetSlot = function() return 1 end,
            GetGameMode = function() return "survival" end,
            GetSlotGameMode = function() return "survival" end,
            GetSlotServerData = function() return {} end,
            GetSlotGenOptions = function() return {} end,
            GetServerData = function() return {} end,
            GetGenOptions = function() return {} end,
        }
        SaveGameIndex = ShardGameIndex
        ShardSaveGameIndex = ShardGameIndex
        num_updating_ents = 0
        num_wallupdating_ents = 0
        PerformingRestart = false
        known_error_key = nil
        DEBUG_MODE = false
        POPULATING = false
        function GetDebugEntity() return nil end
        function SetDebugEntity() end
        function GetDebugString() return "" end
        function InGamePlay() return true end
        function IsPaused() return TheNet:IsServerPaused() end
        function AwardPlayerAchievement() end
        function AwardRadialAchievement() end
        function NotifyPlayerProgress() end
        function NotifyPlayerPresence() end
        function NotifyProgress() end
        function NotifyLoadingState() end
        -- Strict allowlist for cosmetic/UI client RPCs (`F-070`): record verified cosmetic RPCs
        -- for evaluator diagnostics and fail loudly on any unverified client or shard RPC.
        _DST_SIM_USER_SESSIONS = {}
        _DST_SIM_SESSION_LOG = {}
        local ALLOWED_CLIENT_RPCS = {
            ShowPopup = "ShowPopup",
            PostActivateHandshake = "PostActivateHandshake",
            LearnFoodStats = "LearnFoodStats",
            LearnRecipe = "LearnRecipe",
            LearnBuilderRecipe = "LearnBuilderRecipe",
            LearnPlantStage = "LearnPlantStage",
            LearnFertilizerStage = "LearnFertilizerStage",
            TakeOversizedPicture = "TakeOversizedPicture",
            AddSkillXP = "AddSkillXP",
            SetSkillActivatedState = "SetSkillActivatedState",
            UpdateAccomplishment = "UpdateAccomplishment",
            UpdateCountAccomplishment = "UpdateCountAccomplishment",
        }
        CLIENT_RPC = setmetatable({}, {
            __index = function(_, k)
                local code = ALLOWED_CLIENT_RPCS[k]
                if code == nil then
                    error("unsupported CLIENT_RPC." .. tostring(k) .. " in headless dst-sim")
                end
                return code
            end,
        })
        SHARD_RPC = setmetatable({}, {
            __index = function(_, k)
                error("unsupported SHARD_RPC." .. tostring(k) .. " in single-shard dst-sim")
            end,
        })
        function SendRPCToClient(code, ...)
            if type(code) ~= "string" or ALLOWED_CLIENT_RPCS[code] == nil then
                error("unsupported SendRPCToClient(" .. tostring(code) .. ") in headless dst-sim")
            end
            if _DST_SIM_TRACE_EVENT ~= nil then
                _DST_SIM_TRACE_EVENT(0, "rpc", "client_rpc", code)
            end
        end
        function SendRPCToShard(code, ...)
            error("unsupported SendRPCToShard(" .. tostring(code) .. ") in single-shard dst-sim")
        end

        local function require_registered_userid(op_name, userid)
            if type(userid) ~= "string" or #userid == 0 then
                error(op_name .. " requires a non-empty registered player userid in headless dst-sim")
            end
            if TheNet == nil or TheNet:GetClientTableForUser(userid) == nil then
                error(op_name .. " rejected unregistered userid '" .. userid .. "' in headless dst-sim")
            end
            return userid
        end

        local function require_owned_player_userid(op_name, player)
            return verify_session_owner(op_name, player)
        end

        -- Back `TheNet:SerializeUserSession` / `TheNet:DeleteUserSession` with real in-memory
        -- per-user session persistence so both direct calls and `scripts/networking.lua` persist
        -- non-empty serialized save records and fail loudly on invalid/unregistered identities (`F-070`).
        if NetworkProxy ~= nil then
            function NetworkProxy:SerializeUserSession(userid, data, isnewspawn, _classified_ent, meta)
                require_registered_userid("TheNet:SerializeUserSession", userid)
                if type(data) ~= "string" or #data == 0 then
                    error("TheNet:SerializeUserSession requires non-empty serialized save data in headless dst-sim")
                end
                _DST_SIM_USER_SESSIONS[userid] = {
                    data = data,
                    meta = type(meta) == "string" and meta or "",
                    isnewspawn = isnewspawn == true,
                    tick = TheSim:GetTick(),
                }
                _DST_SIM_SESSION_LOG[#_DST_SIM_SESSION_LOG + 1] = {
                    op = "serialize",
                    userid = userid,
                    bytes = #data,
                    tick = TheSim:GetTick(),
                }
                if _DST_SIM_TRACE_EVENT ~= nil then
                    _DST_SIM_TRACE_EVENT(0, "session", "serialize_user_session", userid)
                end
            end
            function NetworkProxy:DeleteUserSession(userid)
                require_registered_userid("TheNet:DeleteUserSession", userid)
                _DST_SIM_USER_SESSIONS[userid] = nil
                _DST_SIM_SESSION_LOG[#_DST_SIM_SESSION_LOG + 1] = {
                    op = "delete",
                    userid = userid,
                    bytes = 0,
                    tick = TheSim:GetTick(),
                }
                if _DST_SIM_TRACE_EVENT ~= nil then
                    _DST_SIM_TRACE_EVENT(0, "session", "delete_user_session", userid)
                end
            end
        end

        local function strict_delete_user_session(player)
            local uid = require_owned_player_userid("DeleteUserSession", player)
            TheNet:DeleteUserSession(uid)
        end
        local function strict_serialize_user_session(player, isnewspawn)
            local uid = require_owned_player_userid("SerializeUserSession", player)
            local record = player:GetSaveRecord()
            local data = DataDumper(record, nil, BRANCH ~= "dev")
            if type(data) ~= "string" or #data == 0 then
                error("SerializeUserSession failed to produce non-empty player save payload")
            end
            local meta = DataDumper({ character = player.prefab }, nil, BRANCH ~= "dev")
            TheNet:SerializeUserSession(uid, data, isnewspawn == true, player.player_classified and player.player_classified.entity or nil, meta)
        end
        DeleteUserSession = strict_delete_user_session
        SerializeUserSession = strict_serialize_user_session
        -- Ensure lazy `require("networking")` (pulled in by player HUD/screens) cannot clobber
        -- our native entity-ownership checks on `DeleteUserSession` / `SerializeUserSession` (`F-070`).
        local orig_require = require
        function require(modname)
            local res = orig_require(modname)
            if modname == "networking" then
                DeleteUserSession = strict_delete_user_session
                SerializeUserSession = strict_serialize_user_session
            end
            return res
        end
        function GetNewDeathAnnouncementString() return "" end
        function GetNewRezAnnouncementString() return "" end
        function GetNewRevivedAnnouncementString() return "" end
        PREFAB_SKINS = PREFAB_SKINS or {}
        PREFAB_SKINS_IDS = PREFAB_SKINS_IDS or {}
        PREFAB_SKINS_SHOULD_NOT_SELECT = PREFAB_SKINS_SHOULD_NOT_SELECT or {}
        function GetSkinData() return nil end
        WORLDSTATETAGS = {
            GetTagEnabled = function() return false end,
            SetTagEnabled = function() end,
        }
        TheInventory = {
            GetClientGiftCount = function() return 0 end,
            HasSupportForOfflineSkins = function() return false end,
            CheckClientOwnership = function() return false end,
            CheckOwnership = function() return false end,
            GetLocalUsers = function() return {} end,
        }
        HandleRPCQueue = function() end
        TickRPCQueue = function() end
        HandleUserCmdQueue = function() end
        CheckForUpsellTimeout = function() end
        CheckDemoTimeout = function() end
        ShadeEffectUpdate = function() end
        HandleClassInstanceTracking = function() end
        ShowBadHashUI = function() end
        dbg_IsInPool = function() return false end
        SimTearingDown = false
        SimShuttingDown = false
        HashesMessageState = nil
        global_error_widget = nil
        EmitterManager = {
            PostUpdate = function() end,
            AddEmitter = function() end,
            RemoveEmitter = function() end,
            Hibernate = function() end,
            Wake = function() end,
        }
        function IsSpecialEventActive() return false end
        function IsAny_YearOfThe_SpecialEventActive() return false end
        function IsFestivalEventActive() return false end
        function IsDST() return true end

        -- Lightweight event ring captured for Rust parity & replay assertions.
        _DST_SIM_EVENTS = {}
        function _DST_SIM_TRACE_EVENT(guid, prefab, ev, detail)
            _DST_SIM_EVENTS[#_DST_SIM_EVENTS + 1] = {
                tick = TheSim:GetTick(),
                guid = guid or 0,
                prefab = prefab or "",
                event = ev or "",
                detail = detail or "",
            }
        end
        function _DST_SIM_DRAIN_EVENTS()
            local out = _DST_SIM_EVENTS
            _DST_SIM_EVENTS = {}
            return out
        end

        -- Authoritative entity lifecycle & prefab registry (matching mainfunctions.lua).
        Prefabs = Prefabs or {}
        PREFABDEFINITIONS = PREFABDEFINITIONS or {}
        function SpawnSaveRecord(saved, newents)
            if type(saved) ~= "table" or type(saved.prefab) ~= "string" then
                return nil
            end
            local inst = SpawnPrefab(saved.prefab, saved.skinname, saved.skin_id)
            if inst ~= nil then
                if saved.alt_skin_ids ~= nil then
                    inst.alt_skin_ids = saved.alt_skin_ids
                end
                if inst.Transform ~= nil then
                    inst.Transform:SetPosition(saved.x or 0, saved.y or 0, saved.z or 0)
                end
                if not inst:IsValid() then
                    return nil
                end
                if newents ~= nil then
                    if saved.id ~= nil then
                        newents[saved.id] = { entity = inst, data = saved.data }
                    else
                        newents[inst] = { entity = inst, data = saved.data }
                    end
                end
                if saved.scenario ~= nil or (saved.data ~= nil and saved.data.scenariorunner ~= nil) then
                    if inst.components.scenariorunner == nil then
                        inst:AddComponent("scenariorunner")
                    end
                    if saved.scenario ~= nil then
                        inst.components.scenariorunner:SetScript(saved.scenario)
                    end
                end
                inst:SetPersistData(saved.data, newents)
            end
            return inst
        end
        function CreateEntity(name)
            local ent = TheSim:CreateEntity()
            local guid = ent:GetGUID()
            local scr = EntityScript(ent)
            if name ~= nil then
                scr.name = name
                ent:SetName(name)
            end
            Ents[guid] = scr
            NumEnts = NumEnts + 1
            return scr
        end

        function RegisterPrefabs(...)
            for i = 1, select("#", ...) do
                local p = select(i, ...)
                if type(p) == "table" and p.name then
                    Prefabs[p.name] = p
                    PREFABDEFINITIONS[p.name] = p
                end
            end
        end

        local PREFAB_FILE_ALIASES = {
            lantern = "mininglantern",
            lanternlight = "mininglantern",
            armorwood = "armor_wood",
            monstermeat = "meats",
            cookedmonstermeat = "meats",
            meat = "meats",
            cookedmeat = "meats",
            meat_dried = "meats",
            smallmeat = "meats",
            cookedsmallmeat = "meats",
            smallmeat_dried = "meats",
            monstermeat_dried = "meats",
            drumstick = "meats",
            drumstick_cooked = "meats",
            batwing = "meats",
            batwing_cooked = "meats",
            batnose = "meats",
            batnose_cooked = "meats",
            fishmeat = "meats",
            fishmeat_cooked = "meats",
            fishmeat_small = "meats",
            fishmeat_small_cooked = "meats",
            froglegs_cooked = "froglegs",
            tallbirdegg_cooked = "tallbirdegg",
            carrot = "veggies",
            carrot_cooked = "veggies",
            berries = "veggies",
            berries_cooked = "veggies",
            berries_juicy = "veggies",
            berries_juicy_cooked = "veggies",
            red_cap = "mushrooms",
            red_cap_cooked = "mushrooms",
            green_cap = "mushrooms",
            green_cap_cooked = "mushrooms",
            blue_cap = "mushrooms",
            blue_cap_cooked = "mushrooms",
            moon_cap_cooked = "moon_mushroom",
            cave_banana = "veggies",
            cave_banana_cooked = "veggies",
            kelp = "veggies",
            kelp_cooked = "veggies",
            perogies = "preparedfoods",
            trailmix = "preparedfoods",
            butterflymuffin = "preparedfoods",
            honeyham = "preparedfoods",
            bonestew = "preparedfoods",
            meatballs = "preparedfoods",
            armormarble = "armor_marble",
            molehat = "hats",
            minerhat = "hats",
            minerhatlight = "hats",
            slurtlehat = "hats",
            ruinshat = "hats",
            eyebrellahat = "hats",
            strawhat = "hats",
            tophat = "hats",
            winterhat = "hats",
            yellowamulet = "amulet",
            yellowamuletlight = "amulet",
            yellowstaff = "staff",
            opalstaff = "staff",
            staffcoldlight = "stafflight",
            staffcoldlightfx = "stafflight",
            redgem = "gem",
            bluegem = "gem",
            purplegem = "gem",
            orangegem = "gem",
            yellowgem = "gem",
            greengem = "gem",
            sewing_kit = "sewingkit",
            slurper_pelt = "slurperpelt",
            heatrocklight = "heatrock",
            backpack_swap_fx = "backpack",
            crawlinghorror = "shadowcreature",
            terrorbeak = "shadowcreature",
            crawlingnightmare = "nightmarecreature",
            nightmarebeak = "nightmarecreature",
            ruinsnightmare = "nightmarecreature",
            shadow_despawn = "shadowwaxwell",
            rook_nightmare = "rook",
            bishop_nightmare = "bishop",
            knight_nightmare = "knight",
            bishop_charge_hit = "bishop_charge",
            slurperlight = "slurper",
            slurper_respawn = "fx",
            snurtle = "slurtle",
            explode_small_slurtle = "explode_small",
            explode_small_slurtlehole = "explode_small",
            explode_reskin = "explode_small",
            explode_firecrackers = "explode_small",
            slingshotammo_gunpowder_explode = "explode_small",
            wormlight_lesser = "wormlight",
            wormlight_light = "wormlight",
            wormlight_light_lesser = "wormlight",
            wormlight_light_greater = "wormlight",
            wormlight_light_fx = "wormlight",
            wormlight_light_fx_lesser = "wormlight",
            wormlight_light_fx_greater = "wormlight",
            spider_warrior = "spider",
            spider_hider = "spider",
            spider_spitter = "spider",
            spider_dropper = "spider",
            spider_spit = "spider_web_spit",
            spiderden_2 = "spiderden",
            spiderden_3 = "spiderden",
            spiderhole_rock = "spiderhole",
            mushtree_tall_webbed = "mushtree_webbed",
            killerbee = "bee",
            firehound = "hound",
            icehound = "hound",
            houndfire = "hound",
            minotaurchest = "treasurechest",
            minotaur_spawner = "minotaur",
            ruins_cavein_obstacle_rubble_fx = "ruins_cavein_obstacle",
            pandoraschest = "treasurechest",
            ruins_chipbowl = "smashables",
            ruins_rubble_chair = "smashables",
            ruins_rubble_vase = "smashables",
            flower_cave_double = "flower_cave",
            flower_cave_triple = "flower_cave",
            flower_cave_withered = "flower_cave",
            flower_cave_double_withered = "flower_cave",
            flower_cave_triple_withered = "flower_cave",
            fissure = "nightmarefissure",
            fissure_lower = "nightmarefissure",
            nightmarefissurefx = "nightmarelightfx",
            upper_nightmarefissurefx = "nightmarelightfx",
            spore_moon = "mushtree_moonspore",
            berrybush_juicy = "berrybush",
            evergreen = "evergreens",
            evergreen_short = "evergreens",
            evergreen_normal = "evergreens",
            evergreen_tall = "evergreens",
            evergreen_stump = "evergreens",
            evergreen_sparse = "evergreens",
            evergreen_sparse_short = "evergreens",
            evergreen_sparse_normal = "evergreens",
            evergreen_sparse_tall = "evergreens",
            berrybush2 = "berrybush",
            rocks = "inv_rocks",
            rock1 = "rocks",
            rock2 = "rocks",
            rock_flintless = "rocks",
            pillar_ruins = "pillar",
            wall_ruins = "walls",
            brokenwall_ruins = "brokenwalls",
            pillar_cave = "pillar",
            pillar_cave_rock = "pillar",
            pillar_algae = "pillar",
            pillar_stalactite = "pillar",
            groundpoundring_fx = "groundpoundringfx",
            groundpound_fx = "fx",
            pine_needles_chop = "fx",
            collapse_small = "structure_collapse_fx",
            collapse_big = "structure_collapse_fx",
            statue_transition = "fx",
            statue_transition_2 = "fx",
            small_puff = "fx",
            shadow_teleport_in = "fx",
            shadow_teleport_out = "fx",
            round_puff_fx_sm = "fx",
            mining_fx = "fx",
            frogsplash = "fx",
            splash_green = "fx",
            splash_ocean = "fx",
            torchfire = "torchfire",
            footballhat = "hats",
        }

        local loaded_prefab_files = {}
        function LoadPrefabFile(filename)
            local mod = filename:gsub("^scripts/", ""):gsub("^prefabs/", ""):gsub("%.lua$", "")
            local path = "scripts/prefabs/" .. mod .. ".lua"
            if loaded_prefab_files[path] then
                return
            end
            local fn, err = loadfile(path)
            if not fn then
                error("LoadPrefabFile(" .. tostring(filename) .. "): " .. tostring(err))
            end
            local res = { fn() }
            loaded_prefab_files[path] = true
            for i = 1, #res do
                local p = res[i]
                if type(p) == "table" and p.name then
                    RegisterPrefabs(p)
                end
            end
        end

        function PrefabExists(name)
            if type(name) ~= "string" or name == "" then
                return false
            end
            if Prefabs[name] ~= nil then
                return true
            end
            local file = PREFAB_FILE_ALIASES[name] or name
            if PREFAB_FILE_ALIASES[name] or kleifileexists("scripts/prefabs/" .. file .. ".lua") then
                LoadPrefabFile(file)
                return Prefabs[name] ~= nil
            end
            return false
        end

        function SpawnPrefab(name, skin, skin_id, creator)
            local p = Prefabs[name]
            if not p then
                local file = PREFAB_FILE_ALIASES[name] or name
                -- A file can define several prefabs. Preserve initialization failures instead
                -- of misreporting a broken module as an unknown prefab.
                if PREFAB_FILE_ALIASES[name] or kleifileexists("scripts/prefabs/" .. file .. ".lua") then
                    LoadPrefabFile(file)
                    p = Prefabs[name]
                end
            end
            -- Fallback for FX prefabs defined dynamically in scripts/prefabs/fx.lua
            if not p and not loaded_prefab_files["scripts/prefabs/fx.lua"] then
                LoadPrefabFile("fx")
                p = Prefabs[name]
            end
            if not p then
                return nil
            end
            local inst = p.fn(TheSim)
            if inst then
                if inst.SetPrefabName then
                    inst:SetPrefabName(inst.prefab or name)
                else
                    inst.prefab = inst.prefab or name
                    inst.entity:SetPrefabName(inst.prefab)
                end
                if inst.entity.CallPrefabConstructionComplete then
                    inst.entity:CallPrefabConstructionComplete()
                end
            end
            return inst
        end

        function ReplacePrefab(original_inst, name, skin, skin_id, creator)
            local x, y, z = original_inst.Transform:GetWorldPosition()
            local replacement_inst = SpawnPrefab(name, skin, skin_id, creator)
            if replacement_inst and replacement_inst.Transform then
                replacement_inst.Transform:SetPosition(x, y, z)
            end
            original_inst:Remove()
            return replacement_inst
        end

        function PushEntityEvent(guid, event, data)
            local inst = Ents[guid]
            if inst then
                inst:PushEvent(event, data)
            end
        end

        function OnRemoveEntity(entityguid)
            PhysicsCollisionCallbacks[entityguid] = nil
            local ent = Ents[entityguid]
            if ent then
                if BrainManager then BrainManager:OnRemoveEntity(ent) end
                if SGManager then SGManager:OnRemoveEntity(ent) end
                ent:KillTasks()
                NumEnts = NumEnts - 1
                Ents[entityguid] = nil
                AwakeEnts[entityguid] = nil
                UpdatingEnts[entityguid] = nil
                NewUpdatingEnts[entityguid] = nil
                StaticUpdatingEnts[entityguid] = nil
                NewStaticUpdatingEnts[entityguid] = nil
                WallUpdatingEnts[entityguid] = nil
                NewWallUpdatingEnts[entityguid] = nil
            end
        end

        function RemoveEntity(guid)
            local ent = Ents[guid]
            if ent then ent:Remove() end
        end

        function OnEntitySleep(guid)
            local inst = Ents[guid]
            if inst then
                AwakeEnts[guid] = nil
                inst:PushEvent("entitysleep")
                if inst.OnEntitySleep then inst:OnEntitySleep() end
                if inst._DisableBrain_Internal then
                    inst:_DisableBrain_Internal()
                elseif inst.brain then
                    BrainManager:Hibernate(inst)
                end
                if inst.sg then SGManager:Hibernate(inst.sg) end
                inst.sleepstatepending = nil
                if inst.emitter then EmitterManager:Hibernate(inst.emitter) end
                if inst.components then
                    for _, cmp in pairs(inst.components) do
                        if cmp.OnEntitySleep then cmp:OnEntitySleep() end
                    end
                end
            end
        end

        function OnEntityWake(guid)
            local inst = Ents[guid]
            if inst then
                AwakeEnts[guid] = inst
                inst:PushEvent("entitywake")
                if inst.OnEntityWake then inst:OnEntityWake() end
                if not inst:IsInLimbo() then
                    if inst._EnableBrain_Internal then
                        inst:_EnableBrain_Internal()
                    elseif inst.brain then
                        BrainManager:Wake(inst)
                    end
                    if inst.sg then SGManager:Wake(inst.sg) end
                end
                inst.sleepstatepending = nil
                if inst.emitter then EmitterManager:Wake(inst.emitter) end
                if inst.components then
                    for _, cmp in pairs(inst.components) do
                        if cmp.OnEntityWake then cmp:OnEntityWake() end
                    end
                end
            end
        end

        function OnPhysicsWake(guid)
            local inst = Ents[guid]
            if inst and inst.OnPhysicsWake then inst:OnPhysicsWake() end
        end

        function OnPhysicsSleep(guid)
            local inst = Ents[guid]
            if inst and inst.OnPhysicsSleep then inst:OnPhysicsSleep() end
        end

        -- Load real unmodified DST core gameplay modules in `main.lua` order!
        require("stringutil")
        require("vecutil")
        require("vec3util")
        require("mathutil")
        require("math2d")
        require("datagrid")
        require("ocean_util")
        require("util/sourcemodifierlist")
        local EquipSlot = require("equipslotutil")
        if EquipSlot.Count() == nil then
            EquipSlot.Initialize()
        end
        local GroundTiles = require("worldtiledefs")
        if GroundTiles.Initialize then
            pcall(GroundTiles.Initialize)
        end
        require("fonts")
        -- Skinner resolves Wilson's default normal and ghost builds through Prefabs.
        require("prefabskin")
        LoadPrefabFile("skinprefabs")
        require("gamemodes")
        require("techtree")
        require("bufferedaction")
        require("actions")
        require("simutil")
        require("physics")
        require("standardcomponents")
        require("componentutil")
        require("recipes")
        require("components/lootdropper")
        -- Preload standard DST behaviour tree nodes expected globally by brains (`spiderbrain`, `minotaurbrain`, etc.)
        for _, b in ipairs({
            "behaviours/chaseandattack",
            "behaviours/faceentity",
            "behaviours/follow",
            "behaviours/wander",
            "behaviours/runaway",
            "behaviours/doaction",
            "behaviours/standstill",
            "behaviours/panic",
            "behaviours/leash",
            "behaviours/avoidlight",
            "behaviours/attackwall",
            "behaviours/useshield",
            "behaviours/chaseandram",
            "behaviours/chattynode",
            "behaviours/avoidelectricfence",
            "behaviours/minperiod",
            "behaviours/findflower",
        }) do
            require(b)
        end
        require("dumper")
        TheSkillTree = require("skilltreedata")()
        require("update")

        -- Ensure build-768999 Vault/VirtualRoomSet Map predicates & Sim SaveString buffer exist.
        if Sim ~= nil then
            local _save_buf = {}
            if Sim.InitSaveString == nil then
                function Sim:InitSaveString() _save_buf = {} end
            end
            if Sim.AppendSaveString == nil then
                function Sim:AppendSaveString(s)
                    if s ~= nil then _save_buf[#_save_buf + 1] = tostring(s) end
                end
            end
            if Sim.RemoveLastCommaSaveString == nil then
                function Sim:RemoveLastCommaSaveString()
                    local n = #_save_buf
                    if n > 0 and _save_buf[n] == "," then
                        _save_buf[n] = nil
                    elseif n > 0 and string.sub(_save_buf[n], -1) == "," then
                        _save_buf[n] = string.sub(_save_buf[n], 1, -2)
                    end
                end
            end
            if Sim.GetSaveString == nil then
                function Sim:GetSaveString()
                    local out = table.concat(_save_buf)
                    _save_buf = {}
                    return out
                end
            end
        end
        if Map ~= nil then
            if Map.IsVirtualRoomSetInLobby == nil then
                function Map:IsVirtualRoomSetInLobby() return false end
            end
            if Map.IsPointInVirtualRoomSet == nil then
                function Map:IsPointInVirtualRoomSet() return false end
            end
            if Map.GetVirtualRoomSetHashAtPoint == nil then
                function Map:GetVirtualRoomSetHashAtPoint() return 0 end
            end
            if Map.GetVirtualRoomSetOriginInTiles == nil then
                function Map:GetVirtualRoomSetOriginInTiles() return nil, nil end
            end
            if Map.GetVirtualRoomSetHashes == nil then
                function Map:GetVirtualRoomSetHashes() return {} end
            end
            if Map.GetVirtualRoomSetNameAtPoint == nil then
                function Map:GetVirtualRoomSetNameAtPoint() return nil end
            end
        end

        -- Build authoritative TheWorld singleton wired to Rust Map / Pathfinder / GroundCreep / RoadManager!
        local world = CreateEntity("world")
        world.prefab = is_caves and "cave" or "forest"
        world.entity:SetPrefabName(world.prefab)
        world.entity:AddTransform()
        world.entity:AddSoundEmitter()
        world.entity:AddMap()
        world.entity:AddPathfinder()
        world.entity:AddGroundCreep()
        world.entity:AddRoadManager()
        world.entity:AddMiniMap()
        world.entity:AddTag("world")
        if is_caves then
            world.entity:AddTag("cave")
        else
            world.entity:AddTag("forest")
        end

        world.ismastersim = true
        world.ismastershard = not is_caves
        world.has_ocean = has_ocean
        world.cancrossbarriers_flying = false
        world.CanFlyingCrossBarriers = function(w)
            return w.has_ocean or w.cancrossbarriers_flying
        end
        world.PocketDimensionContainers = {}
        world.GetPocketDimensionContainer = function(w, name)
            return w.PocketDimensionContainers[name]
        end
        world.minimap = { MiniMap = world.MiniMap }
        world.topology = { ids = {}, nodes = {}, edges = {}, overrides = {} }
        world.meta = {
            session_identifier = TheNet:GetSessionIdentifier(),
            level_id = is_caves and "DST_CAVE" or "SURVIVAL_TOGETHER",
        }
        TheWorld = world
        world.net = CreateEntity(is_caves and "cave_network" or "forest_network")
        world.net.entity:AddNetwork()
        world.net.components = world.net.components or {}
        world.shard = CreateEntity("shard_network")
        world.shard.entity:AddNetwork()
        world.shard.components = world.shard.components or {}
        world.shard.components.shard_players = {
            GetNumPlayers = function() return #AllPlayers end,
            GetNumGhosts = function()
                local g = 0
                for _, p in ipairs(AllPlayers) do
                    if p:HasTag("playerghost") then g = g + 1 end
                end
                return g
            end,
            GetNumAlive = function()
                local a = 0
                for _, p in ipairs(AllPlayers) do
                    if not p:HasTag("playerghost") then a = a + 1 end
                end
                return a
            end,
        }

        -- Load real `components/worldstate` onto `TheWorld` + single-shard `charlie_tracker`
        world:AddComponent("worldstate")
        world:AddComponent("uniqueprefabids")
        world._fallback_spawn_x = 0
        world._fallback_spawn_z = 0
        world.components.playerspawner = {
            GetAnySpawnPoint = function()
                return world._fallback_spawn_x or 0, 0, world._fallback_spawn_z or 0
            end,
        }
        world.components.charlie_tracker = {
            IsCharlieDefeated = function() return false end,
        }
        -- Required by Build 768999 `merm.lua:594` (`ShouldSleep` evaluates
        -- `not mermkingmanager and mermkingmanager:IsCandidate(inst)`).
        world.components.mermkingmanager = {
            inst = world,
            king = nil,
            king_dying = false,
            main_throne = nil,
            thrones = {},
            HasKingLocal = function() return false end,
            HasKingAnywhere = function() return false end,
            HasTridentLocal = function() return false end,
            HasTridentAnywhere = function() return false end,
            HasCrownLocal = function() return false end,
            HasCrownAnywhere = function() return false end,
            HasPauldronLocal = function() return false end,
            HasPauldronAnywhere = function() return false end,
            IsCandidate = function() return false end,
            IsThrone = function() return false end,
            IsThroneValid = function() return false end,
            ShouldGoToThrone = function() return false end,
            ShouldTransform = function() return false end,
            GetThrone = function() return nil end,
            GetMainThrone = function() return nil end,
            FindMermCandidate = function() return nil end,
        }
        local ws = world.components.worldstate
        world.state = ws.data
        world.state.cycles = init_cycles
        world.state.time = init_time
        world.state.phase = init_phase
        world.state.cavephase = init_cavephase
        world.state.isday = (init_phase == "day")
        world.state.isdusk = (init_phase == "dusk")
        world.state.isnight = (init_phase == "night")
        world.state.iscaveday = (init_cavephase == "day")
        world.state.iscavedusk = (init_cavephase == "dusk")
        world.state.iscavenight = (init_cavephase == "night")
        world.state.isfullmoon = init_fullmoon
        world.state.isnewmoon = (init_phase == "night" and not init_fullmoon and (init_cycles + 1) % 20 == 1)
        world.state.iswaxingmoon = false
        world.state.isalterawake = false
        world.state.season = init_season
        world.state.isautumn = (init_season == "autumn")
        world.state.iswinter = (init_season == "winter")
        world.state.isspring = (init_season == "spring")
        world.state.issummer = (init_season == "summer")
        world.state.temperature = init_temp
        world.state.israining = init_raining
        world.state.precipitationrate = 0
        world.state.iswet = false
        world.state.iscave = is_caves
        world.state.startrain = false
        world.state.stopday = false
        world.state.issnowing = init_snowing
        world.state.isacidraining = false
        world.state.wetness = init_wetness
        world.state.moisture = init_moisture
        world.state.pop = 0
        world.state.nightmarephase = init_nm
        world.state.isnightmarecalm = (init_nm == "calm")
        world.state.isnightmarewarn = (init_nm == "warn")
        world.state.isnightmarewild = (init_nm == "wild")
        world.state.isnightmaredawn = (init_nm == "dawn")

        -- Phase 4 dynamic multi-day world drivers (`TheWorld.net` unmodified Build 768999
        -- `clock`, `worldtemperature`, `seasons`, `weather` / `caveweather`, `nightmareclock`).
        if enable_dynamic_world then
            world.net.entity:SetCanSleep(false)
            world.net.persists = false
            world.net:AddTag("CLASSIFIED")

            -- In standalone single-shard Caves mode, temporarily present `ismastershard = true`
            -- while constructing `clock` and `seasons` so they advance time/seasons locally
            -- instead of waiting indefinitely for `secondary_*update` RPCs from a remote shard.
            local orig_master_shard = world.ismastershard
            world.ismastershard = true
            world.net:AddComponent("clock")
            world.net:AddComponent("worldtemperature")
            world.net:AddComponent("seasons")
            world.ismastershard = orig_master_shard

            if is_caves then
                world.net:AddComponent("caveweather")
                world.net:AddComponent("nightmareclock")
                world.net.components.worldtemperature:SetTemperatureMod(
                    TUNING.CAVES_TEMP_MULT,
                    TUNING.CAVES_TEMP_LOCUS
                )
            else
                world.net:AddComponent("weather")
            end

            -- Restore saved snapshot state (or initial ValidatedWorldEnv defaults) via real OnLoad.
            local seg_d = snap_clock.has_snapshot and snap_clock.segs_day or 0
            local seg_k = snap_clock.has_snapshot and snap_clock.segs_dusk or 0
            local seg_n = snap_clock.has_snapshot and snap_clock.segs_night or 0
            local has_segs = (seg_d + seg_k + seg_n) > 0
            local clock_data = {
                cycles = init_cycles,
                phase = is_caves and init_cavephase or init_phase,
            }
            if has_segs then
                clock_data.segs = { day = seg_d, dusk = seg_k, night = seg_n }
            end
            if snap_clock.has_snapshot and (snap_clock.total_time_in_phase or 0) > 0 then
                clock_data.totaltimeinphase = snap_clock.total_time_in_phase
                clock_data.remainingtimeinphase = snap_clock.remaining_time_in_phase
            end
            if snap_clock.has_snapshot and (snap_clock.moon_phase_cycle or 0) > 0 then
                clock_data.mooomphasecycle = snap_clock.moon_phase_cycle
            end

            local season_data = {
                season = init_season,
            }
            if snap_clock.has_snapshot and (snap_clock.elapsed_days_in_season or 0) > 0 then
                season_data.elapseddaysinseason = snap_clock.elapsed_days_in_season
            end
            if snap_clock.has_snapshot and (snap_clock.remaining_days_in_season or 0) > 0 then
                season_data.remainingdaysinseason = snap_clock.remaining_days_in_season
            end
            if world.net.components.seasons.OnLoad then
                world.net.components.seasons:OnLoad(season_data)
            end
            if world.net.components.clock.OnLoad then
                world.net.components.clock:OnLoad(clock_data)
            end
            if init_fullmoon then
                world:PushEvent("ms_setmoonphase", { moonphase = "full", iswaxing = false })
            end

            local temp_data = {
                daylight = (init_phase == "day"),
                season = init_season,
                seasontemperature = init_temp,
                phasetemperature = 0,
                noisetime = 0,
            }
            if world.net.components.worldtemperature.OnLoad then
                world.net.components.worldtemperature:OnLoad(temp_data)
            end

            local weather_cmp = is_caves and world.net.components.caveweather or world.net.components.weather
            if weather_cmp and weather_cmp.OnLoad then
                local precip = (snap_clock.has_snapshot and snap_clock.precip_type and snap_clock.precip_type ~= "")
                    and snap_clock.precip_type
                    or (init_raining and "rain" or (init_snowing and "snow" or "none"))
                weather_cmp:OnLoad({
                    temperature = init_temp,
                    daylight = (init_phase == "day"),
                    season = init_season,
                    moisture = init_moisture,
                    wetness = init_wetness,
                    wet = init_wetness > 0,
                    preciptype = precip,
                    snowlevel = snap_clock.has_snapshot and snap_clock.snow_level or (init_snowing and 0.5 or 0),
                })
            end

            if is_caves and world.net.components.nightmareclock and world.net.components.nightmareclock.OnLoad then
                local nm_data = {
                    phase = init_nm,
                }
                if snap_clock.has_snapshot and (snap_clock.nightmare_remaining_time or 0) > 0 then
                    nm_data.remainingtimeinphase = snap_clock.nightmare_remaining_time
                end
                world.net.components.nightmareclock:OnLoad(nm_data)
            end

            -- Mirror `prefabs/world_network.lua` PostInit to flush netvars & sync worldstate.
            world.net:LongUpdate(0)
            world.net.entity:FlushLocalDirtyNetVars()
            world.net:LongUpdate(0)
            world.net.entity:FlushLocalDirtyNetVars()
            for _, cmp in pairs(world.net.components) do
                if cmp.OnPostInit ~= nil then
                    cmp:OnPostInit()
                end
            end

            -- Dynamic ambient lighting tracker matching `components/ambientlighting.lua` RGB values.
            world._sync_dynamic_ambient = function()
                if has_ambient_override then
                    return
                end
                if is_caves then
                    TheSim:SetAmbientColour(0, 0, 0)
                    return
                end
                local st = world.state
                local is_spring = (st.season == "spring")
                if st.isnight then
                    if st.isfullmoon then
                        TheSim:SetAmbientColour(84 / 255, 122 / 255, 156 / 255)
                    else
                        TheSim:SetAmbientColour(0, 0, 0)
                    end
                elseif st.isdusk then
                    if is_spring then
                        TheSim:SetAmbientColour(171 / 255, 146 / 255, 147 / 255)
                    else
                        TheSim:SetAmbientColour(150 / 255, 150 / 255, 150 / 255)
                    end
                else
                    if is_spring then
                        TheSim:SetAmbientColour(255 / 255, 244 / 255, 213 / 255)
                    else
                        TheSim:SetAmbientColour(255 / 255, 230 / 255, 158 / 255)
                    end
                end
            end
            if not has_ambient_override then
                world:ListenForEvent("phasechanged", world._sync_dynamic_ambient)
                world:ListenForEvent("moonphasechanged2", world._sync_dynamic_ambient)
                world:ListenForEvent("seasontick", world._sync_dynamic_ambient)
            end
        end

        -- PeriodicSpawner checks registration at construction, before its first spawn.
        for _, file in ipairs({ "poop", "guano", "slurtleslime", "mushtree_moonspore" }) do
            LoadPrefabFile(file)
        end
        -- Defines FindClosestQueenTorch and FindClosestQueenTorchAtXZ for shadow brains.
        LoadPrefabFile("queen_torch")

        world.components.ambientlighting = {
            GetVisualAmbientValue = function()
                local r, g, b = TheSim:GetAmbientColour()
                return math.sqrt(r*r + g*g + b*b)
            end,
        }
        TheWorld = world
        TheFocalPoint = CreateEntity("focalpoint")
        TheFocalPoint.entity:AddTransform()

        -- Register tile-edge physics collision walls on TheWorld.Map (live #17 §5.5: offset=0.25 tiles = +1.0u)!
        if has_ocean then
            world.Map:AddTileCollisionSet(
                COLLISION.LAND_OCEAN_LIMITS,
                TileGroups.LandTiles, false,
                TileGroups.LandTiles, true,
                0.25, 64
            )
            world.Map:AddTileCollisionSet(
                COLLISION.GROUND,
                TileGroups.ImpassableTiles, true,
                TileGroups.ImpassableTiles, false,
                0.25, 128
            )
        else
            world.Map:AddTileCollisionSet(
                COLLISION.LAND_OCEAN_LIMITS,
                TileGroups.ImpassableTiles, true,
                TileGroups.ImpassableTiles, false,
                0.25, 64
            )
        end

        return world.GUID, world.net.GUID
    "##;

    let (world_guid_raw, world_net_guid_raw): (u32, u32) = host
        .lua()
        .load(boot_lua)
        .set_name("@dst_sim_boot_world")
        .call((
            is_caves,
            has_ocean,
            env.cycles,
            env.time_frac as f64,
            env.phase,
            env.cave_phase,
            env.season,
            env.temperature as f64,
            env.nightmare_phase,
            env.is_fullmoon,
            env.is_raining,
            env.is_snowing,
            env.wetness as f64,
            env.moisture as f64,
            verify_session_owner,
            snap_tbl,
        ))?;

    // Set initial gameplay ambient colour in LightWorld and sync TheWorld collision wall owner.
    {
        let mut st = host.state().borrow_mut();
        st.lights
            .set_ambient_colour(ambient_rgb[0], ambient_rgb[1], ambient_rgb[2]);
    }
    if enable_dynamic_world && !has_ambient_override {
        host.flush_dirty_netvars()?;
        host.lua()
            .load("if TheWorld and TheWorld._sync_dynamic_ambient then TheWorld._sync_dynamic_ambient() end")
            .exec()?;
    }

    // Re-cache host-to-Lua closures now that real `update.lua` & `OnEntityWake`/`Sleep` are defined!
    host.refresh_cached_callbacks();

    // Wake TheWorld (and TheWorld.net when dynamic world drivers are active).
    let world_guid = Guid(world_guid_raw);
    host.call_on_entity_wake(world_guid)?;
    if enable_dynamic_world {
        host.call_on_entity_wake(Guid(world_net_guid_raw))?;
    }

    // Mirror topology tags/ids into `TheWorld.topology` for Lua `AreaAware` / `Map:GetTopologyIDAtPoint`.
    sync_topology_to_lua(host)?;

    Ok((world_guid, env))
}

/// Populates `TheWorld.topology.{ids, nodes, edges}` in Lua from `HostState.topology` so
/// unmodified DST `components/map.lua` topology queries (`GetTopologyIDAtPoint`, `NodeAtPointHasTag`,
/// `FindNodeAtPoint`) work identically to a live server!
pub fn sync_topology_to_lua(host: &DstLuaHost) -> Result<(), SimError> {
    let lua = host.lua();
    let world: Table = lua.globals().raw_get("TheWorld")?;
    let topo: Table = world.raw_get("topology")?;
    let ids_tbl = lua.create_table()?;
    let nodes_tbl = lua.create_table()?;

    let st = host.state().borrow();
    for (i, id) in st.topology.ids.iter().enumerate() {
        ids_tbl.raw_set(i + 1, id.as_str())?;
    }
    for (i, node) in st.topology.nodes.iter().enumerate() {
        let nt = lua.create_table()?;
        nt.raw_set("x", node.x as f64)?;
        nt.raw_set("y", node.y as f64)?;
        nt.raw_set("area", node.area as f64)?;
        let cent = lua.create_table()?;
        cent.raw_set(1, node.cent.0 as f64)?;
        cent.raw_set(2, node.cent.1 as f64)?;
        nt.raw_set("cent", cent)?;

        let tags = lua.create_table()?;
        for (ti, tag) in node.tags.iter().enumerate() {
            tags.raw_set(ti + 1, tag.as_str())?;
        }
        nt.raw_set("tags", tags)?;

        let poly = lua.create_table()?;
        for (pi, &(px, pz)) in node.poly.iter().enumerate() {
            let pt = lua.create_table()?;
            pt.raw_set(1, px as f64)?;
            pt.raw_set(2, pz as f64)?;
            poly.raw_set(pi + 1, pt)?;
        }
        nt.raw_set("poly", poly)?;
        nodes_tbl.raw_set(i + 1, nt)?;
    }

    topo.raw_set("ids", ids_tbl)?;
    topo.raw_set("nodes", nodes_tbl)?;
    Ok(())
}
