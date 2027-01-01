use crate::builtins::install_builtins;
use crate::entity_store::EntityStore;
use crate::error::LuaHostError;
use crate::netvars::{register_netvars, NetVarStore};
use crate::proxies::register_all_proxies;
use crate::scripts_archive::{is_lua_bytecode, ScriptsArchive};
use dst_anim::{AnimCatalog, AnimEventKind};
use dst_core::{DeterministicRng, Guid, SimClock, TagInterner, Vec3, TICK_DT_F32};
use dst_physics::{ContactEvent, FastDstPhysics, PhysicsBackend, SpatialIndex};
use dst_world::{
    world_tiles, GroundCreep, LightWorld, LoadedWorld, MapExplorer, Pathfinder, RoadManager,
    ShardKind, TopologyGraph, WorldMap,
};
use mlua::{ChunkMode, Function, Lua, LuaOptions, StdLib, Table};
use rustc_hash::FxHashMap;
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

/// Registered connected client record exposed through `TheNet:GetClientTable()` and
/// `TheNet:GetClientTableForUser(userid)` (`F-065`).
#[derive(Clone, Debug, PartialEq)]
pub struct ClientUserRecord {
    pub userid: String,
    pub name: String,
    pub prefab: String,
    pub colour: [f32; 4],
    pub player_age: f64,
    pub is_admin: bool,
    pub is_friend: bool,
    pub netid: u32,
    pub user_flags: u32,
    /// Optional bound player entity GUID: retiring that entity automatically removes this entry.
    pub entity_guid: Option<Guid>,
}

impl ClientUserRecord {
    /// Convenience constructor for a standard connected player client record.
    pub fn new(
        userid: impl Into<String>,
        name: impl Into<String>,
        prefab: impl Into<String>,
        is_admin: bool,
        entity_guid: Option<Guid>,
    ) -> Self {
        let netid = entity_guid.map_or(1, |g| g.0.max(1));
        Self {
            userid: userid.into(),
            name: name.into(),
            prefab: prefab.into(),
            colour: [1.0, 1.0, 1.0, 1.0],
            player_age: 1.0,
            is_admin,
            is_friend: false,
            netid,
            user_flags: 0,
            entity_guid,
        }
    }
}

/// Network / dedicated-server role flags returned by `TheNet`.
#[derive(Clone, Debug)]
pub struct NetConfig {
    pub is_dedicated: bool,
    pub is_server: bool,
    pub is_client: bool,
    pub is_client_hosted: bool,
    pub pvp_enabled: bool,
    pub game_mode: String,
    pub session_id: String,
    pub server_name: String,
    pub local_user_id: String,
    pub local_user_name: String,
    pub max_players: i32,
}

impl Default for NetConfig {
    fn default() -> Self {
        Self {
            is_dedicated: true,
            is_server: true,
            is_client: false,
            is_client_hosted: false,
            pvp_enabled: false,
            game_mode: "survival".to_owned(),
            session_id: "0000000000000001".to_owned(),
            server_name: "dst-rust-sim".to_owned(),
            local_user_id: "KU_SIMHOST".to_owned(),
            local_user_name: "Wilson".to_owned(),
            max_players: 6,
        }
    }
}

/// Incremental Lua module bootstrap profile (`NATIVE_DEPS_AND_LUA.md` §3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BootProfile {
    /// Builtins + `Lunar<T>` classes + `net_*` only (no DST scripts required yet).
    Bare,
    /// Stage B1: Minimal EntityScript + Scheduler + Update + Hunger (`12–18` modules).
    MinimalHunger,
    /// Stage B2–B5 core runtime: `strict`, `class`, `util`, `simutil`, `scheduler`, `stategraph`,
    /// `behaviourtree`, `brain`, `prefabs`, `netvars`, `entityscript`, `mainfunctions`, `update`,
    /// `physics`, `tiledefs`, `tilegroups`, `components/map`, `standardcomponents`, `actions`.
    GameplayCore,
}

/// Authoritative Rust host state borrowed by `Lunar<T>` closures via `Rc<RefCell<HostState>>`.
///
/// One isolated `HostState` + `mlua::Lua` per simulation world (zero cross-world locks!).
/// Matches `docs/research/ARCHITECTURE_SPEC.md` §5.5.
pub struct HostState {
    pub clock: SimClock,
    pub rng: DeterministicRng,
    pub tags: TagInterner,
    pub anim_catalog: Arc<AnimCatalog>,
    pub physics: Box<dyn PhysicsBackend>,
    pub spatial: SpatialIndex,
    pub map: WorldMap,
    pub roads: RoadManager,
    pub topology: TopologyGraph,
    pub creep: GroundCreep,
    pub pathfinder: Pathfinder,
    pub lights: LightWorld,
    pub map_explorer: MapExplorer,
    pub entities: EntityStore,
    pub netvars: NetVarStore,
    pub shard_kind: ShardKind,
    pub net_config: NetConfig,
    /// Explicitly registered connected client identities (`F-065`); empty by default so unknown
    /// user IDs return `nil` from `TheNet:GetClientTableForUser(uid)`.
    pub registered_clients: FxHashMap<String, ClientUserRecord>,
    pub time_scale: f32,
    pub start_instant: Instant,
    pub persistent_strings: FxHashMap<String, String>,
    pub log_lines: Vec<String>,
    pub pending_events: Vec<(Guid, String)>,
    /// Scoped pre-impact velocity override active during `OnPhysicsCollision` when
    /// `lifetime_in_frames == 1` (live `#17` §5.4: `minotaur`/`rook` pillar-charge `v^2 >= 42`).
    pub collision_vel_override: Option<(Guid, Vec3, Guid, Vec3)>,
}

impl HostState {
    pub fn new(seed: u64, shard_kind: ShardKind) -> Self {
        Self::with_anim_catalog(seed, shard_kind, Arc::new(AnimCatalog::empty()))
    }

    pub fn with_anim_catalog(
        seed: u64,
        shard_kind: ShardKind,
        anim_catalog: Arc<AnimCatalog>,
    ) -> Self {
        let default_w = 64u32;
        let default_h = 64u32;
        let map = WorldMap::new(default_w, default_h, world_tiles::GRASS);
        Self {
            clock: SimClock::new(),
            rng: DeterministicRng::seed_from_u64(seed),
            tags: TagInterner::new(),
            anim_catalog,
            physics: Box::new(FastDstPhysics::default()),
            spatial: SpatialIndex::new(),
            map,
            roads: RoadManager::new(),
            topology: TopologyGraph::default(),
            creep: GroundCreep::new(default_w, default_h),
            pathfinder: Pathfinder::new(default_w, default_h),
            lights: LightWorld::new(),
            map_explorer: MapExplorer::new(default_w, default_h),
            entities: EntityStore::new(),
            netvars: NetVarStore::new(),
            shard_kind,
            net_config: NetConfig::default(),
            registered_clients: FxHashMap::default(),
            time_scale: 1.0,
            start_instant: Instant::now(),
            persistent_strings: FxHashMap::default(),
            log_lines: Vec::new(),
            pending_events: Vec::new(),
            collision_vel_override: None,
        }
    }

    /// Constructs a [`HostState`] hydrated from a [`LoadedWorld`] (real DST save, `.npz` map,
    /// `DSTCA001` combat arena, or JSON arena) with a caller-selected [`PhysicsBackend`].
    pub fn from_loaded_world(
        seed: u64,
        loaded: LoadedWorld,
        anim_catalog: Arc<AnimCatalog>,
        physics: Box<dyn PhysicsBackend>,
    ) -> Self {
        Self {
            clock: SimClock::new(),
            rng: DeterministicRng::seed_from_u64(seed),
            tags: TagInterner::new(),
            anim_catalog,
            physics,
            spatial: SpatialIndex::new(),
            map: loaded.map,
            roads: loaded.roads,
            topology: loaded.topology,
            creep: loaded.creep,
            pathfinder: loaded.pathfinder,
            lights: loaded.lights,
            map_explorer: loaded.map_explorer,
            entities: EntityStore::new(),
            netvars: NetVarStore::new(),
            shard_kind: loaded.shard,
            net_config: NetConfig::default(),
            registered_clients: FxHashMap::default(),
            time_scale: 1.0,
            start_instant: Instant::now(),
            persistent_strings: FxHashMap::default(),
            log_lines: Vec::new(),
            pending_events: Vec::new(),
            collision_vel_override: None,
        }
    }

    /// Registers (or rebinds) a connected client user exposed by `TheNet:GetClientTable()` and
    /// `TheNet:GetClientTableForUser(userid)` (`F-065`).
    ///
    /// Maintains a strict 1-to-1 invariant between `registered_clients` and live entity `user_id`s:
    /// - If `record.userid` was previously bound to a different entity A, clears A's cached
    ///   `user_id`/`client_name` so displaced entity A loses administrator authority immediately.
    /// - If `record.entity_guid` was previously bound to a different user ID, removes that stale
    ///   user entry from `registered_clients`.
    pub fn register_client_user(&mut self, record: ClientUserRecord) {
        if let Some(prev) = self.registered_clients.remove(&record.userid) {
            if let Some(old_guid) = prev.entity_guid {
                if Some(old_guid) != record.entity_guid {
                    if let Some(old_ent) = self.entities.get_mut(old_guid) {
                        if old_ent.user_id == record.userid {
                            old_ent.user_id.clear();
                            old_ent.client_name.clear();
                        }
                    }
                }
            }
        }
        if let Some(guid) = record.entity_guid {
            // Ensure no other user record still points at `guid`.
            self.registered_clients
                .retain(|uid, c| c.entity_guid != Some(guid) || uid == &record.userid);
            if let Some(ent) = self.entities.get_mut(guid) {
                ent.user_id = record.userid.clone();
                ent.client_name = record.name.clone();
                ent.player_colour = record.colour;
                ent.player_age = record.player_age;
                ent.user_flags = record.user_flags;
            }
        }
        self.registered_clients.insert(record.userid.clone(), record);
    }

    /// Removes a connected client user registration by `userid` and clears any bound entity's
    /// cached `user_id` / `client_name` (`F-065`).
    pub fn unregister_client_user(&mut self, userid: &str) -> bool {
        if let Some(removed) = self.registered_clients.remove(userid) {
            if let Some(guid) = removed.entity_guid {
                if let Some(ent) = self.entities.get_mut(guid) {
                    if ent.user_id == userid {
                        ent.user_id.clear();
                        ent.client_name.clear();
                    }
                }
            }
            true
        } else {
            false
        }
    }

    /// Inserts or refreshes `guid` in `SpatialIndex` (called when `AddTransform` attaches).
    pub fn register_entity_in_spatial(&mut self, guid: Guid) {
        let Some(rec) = self.entities.get(guid) else {
            return;
        };
        if !rec.valid || !rec.has_transform {
            return;
        }
        let tags = rec.tags.clone();
        let pos = self.entities.world_position(guid);
        self.spatial.upsert(guid, pos, &tags);
    }

    /// Synchronizes an entity's tags to `SpatialIndex` immediately (same-tick visibility).
    pub fn sync_entity_tags(&mut self, guid: Guid) {
        let Some(rec) = self.entities.get(guid) else {
            return;
        };
        if rec.valid && rec.has_transform {
            let tags = rec.tags.clone();
            self.spatial.update_tags(guid, &tags);
        }
    }

    /// Synchronizes `guid` (and any attached children) after a position/parent update across
    /// `SpatialIndex`, `LightWorld`, `GroundCreep`, and optionally `PhysicsBackend`.
    pub fn sync_entity_position(&mut self, guid: Guid, sync_physics: bool) {
        self.sync_entity_position_depth(guid, sync_physics, 0);
    }

    fn sync_entity_position_depth(&mut self, guid: Guid, sync_physics: bool, depth: u8) {
        if depth >= 16 {
            return;
        }
        let Some((valid, has_transform, has_light, has_watcher, has_creep, physics_body, children)) =
            self.entities.get(guid).map(|r| {
                (
                    r.valid,
                    r.has_transform,
                    r.has_light,
                    r.has_light_watcher,
                    r.has_ground_creep_entity,
                    r.physics_body,
                    r.children.clone(),
                )
            })
        else {
            return;
        };
        if !valid {
            return;
        }
        let pos = self.entities.world_position(guid);
        if has_transform {
            self.spatial.update_position(guid, pos);
        }
        if has_light {
            self.lights.set_emitter_pos(guid, pos);
        }
        if has_creep {
            self.creep.set_circle_position(guid, pos.x, pos.z);
        }
        if let Some(bh) = physics_body {
            // Inactive attached bodies follow their parent. Keep their physics
            // positions current so readback cannot undo a carried item's movement.
            if sync_physics || (depth > 0 && !self.physics.is_active(bh)) {
                self.physics.teleport(bh, pos);
            }
        }
        for child in children {
            self.sync_entity_position_depth(child, sync_physics, depth + 1);
        }
        if sync_physics && has_watcher {
            self.lights.initialize_watcher_at(guid, pos);
        }
    }

    /// Syncs all physics-driven entity positions back into `EntityStore`, `SpatialIndex`,
    /// `LightWorld`, and `GroundCreep` in deterministic GUID order after `physics.step(...)`.
    pub fn sync_physics_to_entities(&mut self) {
        let mut phys_ents: Vec<(Guid, dst_physics::BodyHandle)> = self
            .entities
            .iter_valid()
            .filter_map(|r| r.physics_body.map(|bh| (r.guid, bh)))
            .collect();
        phys_ents.sort_unstable_by_key(|(g, _)| *g);

        for (guid, bh) in phys_ents {
            let new_world = self.physics.get_position(bh);
            let old_world = self.entities.world_position(guid);
            if new_world == old_world {
                continue;
            }
            let parent_pos = self
                .entities
                .get(guid)
                .and_then(|r| r.parent)
                .map(|p| self.entities.world_position(p))
                .unwrap_or(Vec3::ZERO);
            self.entities
                .set_local_position(guid, new_world - parent_pos);
            self.sync_entity_position(guid, false);
        }
    }

    /// Retires `guid` from `EntityStore`, `NetVarStore`, `SpatialIndex`, `PhysicsBackend`,
    /// `LightWorld`, and `GroundCreep`, and resynchronizes any surviving detached children
    /// (and their descendants) across spatial, physics, light, and creep subsystems.
    /// Returns `true` if `guid` was previously valid.
    pub fn retire_entity_all(&mut self, guid: Guid) -> bool {
        let cleanup = self.entities.get(guid).map(|r| {
            (
                r.physics_body,
                r.has_light,
                r.has_light_watcher,
                r.has_ground_creep_entity,
                r.children.clone(),
            )
        });
        let retired = self.entities.retire(guid);
        if retired {
            self.registered_clients
                .retain(|_, c| c.entity_guid != Some(guid));
            self.netvars.remove_entity(guid);
            self.spatial.remove(guid);
            if let Some((physics_body, has_light, has_light_watcher, has_creep, children)) = cleanup
            {
                if let Some(bh) = physics_body {
                    self.physics.remove_body(bh);
                }
                if has_light {
                    self.lights.remove_emitter(guid);
                }
                if has_light_watcher {
                    self.lights.remove_watcher(guid);
                }
                if has_creep {
                    self.creep.remove_circle(guid);
                }
                for child in children {
                    self.sync_entity_position(child, true);
                }
            }
        }
        retired
    }
}

/// Cached host-to-Lua callback handles (matching live DST's startup closure caching, `#17` §3).
#[derive(Default)]
struct CachedCallbacks {
    wall_update: Option<Function>,
    post_physics_wall_update: Option<Function>,
    update: Option<Function>,
    static_update: Option<Function>,
    post_update: Option<Function>,
    on_physics_collision: Option<Function>,
    push_entity_event: Option<Function>,
    on_entity_wake: Option<Function>,
    on_entity_sleep: Option<Function>,
    on_remove_entity: Option<Function>,
}

/// Complete DST Lua host owning an isolated `mlua::Lua` VM, [`HostState`], and shared [`ScriptsArchive`].
pub struct DstLuaHost {
    lua: Lua,
    state: Rc<RefCell<HostState>>,
    scripts: Arc<ScriptsArchive>,
    callbacks: RefCell<CachedCallbacks>,
}

impl DstLuaHost {
    /// Creates a new isolated DST Lua host with all live-verified builtins, `net_*` types, and
    /// `Lunar<T>` bindings installed from Rust/C.
    pub fn new(scripts: Arc<ScriptsArchive>, state: HostState) -> Result<Self, LuaHostError> {
        // Open `StdLib::ALL_SAFE | StdLib::DEBUG` because DST's `strict.lua` (`debug.getinfo`),
        // `_TRACEBACK = debug.traceback`, and `mods.lua` require the standard `debug` library.
        // SAFETY: We only run trusted local DST gameplay scripts inside a dedicated VM.
        let lua = unsafe {
            Lua::unsafe_new_with(StdLib::ALL_SAFE | StdLib::DEBUG, LuaOptions::default())
        };
        let state = Rc::new(RefCell::new(state));

        install_builtins(&lua, &state, &scripts)?;
        register_netvars(&lua, &state)?;
        register_all_proxies(&lua, &state)?;

        let host = Self {
            lua,
            state,
            scripts,
            callbacks: RefCell::new(CachedCallbacks::default()),
        };
        host.refresh_cached_callbacks();
        Ok(host)
    }

    /// Boots an incremental subset of real DST Lua scripts from `ScriptsArchive`.
    pub fn boot_gameplay_runtime(&self, profile: BootProfile) -> Result<(), LuaHostError> {
        match profile {
            BootProfile::Bare => Ok(()),
            BootProfile::MinimalHunger => {
                self.lua
                    .load(
                        r#"
                        function IsConsole() return false end
                        function IsNotConsole() return true end
                        function IsPS4() return false end
                        function IsPS5() return false end
                        function IsPSN() return false end
                        function IsXB1() return false end
                        function IsSteam() return true end
                        function IsWin32() return false end
                        function IsLinux() return PLATFORM == "LINUX_STEAM" end
                        function IsRail() return false end
                        function IsSteamDeck() return false end
                        function GetTickTime() return TheSim:GetTickTime() end
                        local _ticktime = GetTickTime()
                        function GetTime() return TheSim:GetTick() * _ticktime end
                        function GetStaticTime() return TheSim:GetStaticTick() * _ticktime end
                        function GetTick() return TheSim:GetTick() end
                        function GetStaticTick() return TheSim:GetStaticTick() end
                        function ProfileStatsSet() end
                        function ProfileStatsAdd() end
                        function Print() end
                        function debugstack_oneline() return "" end
                        ModManager = {
                            GetServerModsNames = function() return {} end,
                            GetEnabledServerModNames = function() return {} end,
                            GetPostInitFns = function() return {} end,
                            GetPostInitData = function() return {} end,
                        }
                        TheWorld = { ismastersim = true, state = {} }
                        ACTIONS = {}
                        require("class")
                        require("vector3")
                        require("vecutil")
                        require("vec3util")
                        require("mathutil")
                        require("math2d")
                        require("constants")
                        require("tuning")
                        require("scheduler")
                        require("entityscript")
                        function CreateEntity(name)
                            local ent = TheSim:CreateEntity()
                            local guid = ent:GetGUID()
                            local scr = EntityScript(ent)
                            if name ~= nil then scr.name = name end
                            Ents[guid] = scr
                            NumEnts = NumEnts + 1
                            return scr
                        end
                        function OnRemoveEntity(entityguid)
                            PhysicsCollisionCallbacks[entityguid] = nil
                            local ent = Ents[entityguid]
                            if ent then
                                ent:KillTasks()
                                NumEnts = NumEnts - 1
                                Ents[entityguid] = nil
                                UpdatingEnts[entityguid] = nil
                                StaticUpdatingEnts[entityguid] = nil
                                WallUpdatingEnts[entityguid] = nil
                            end
                        end
                        function PushEntityEvent(guid, event, data)
                            local inst = Ents[guid]
                            if inst then inst:PushEvent(event, data) end
                        end
                        function Update(dt)
                            local tick = TheSim:GetTick()
                            RunScheduler(tick)
                            for k, v in pairs(UpdatingEnts) do
                                if v.updatecomponents then
                                    for cmp in pairs(v.updatecomponents) do
                                        if cmp.OnUpdate and not StopUpdatingComponents[cmp] then
                                            cmp:OnUpdate(dt)
                                        end
                                    end
                                end
                            end
                            if next(NewUpdatingEnts) ~= nil then
                                for k, v in pairs(NewUpdatingEnts) do
                                    UpdatingEnts[k] = v
                                end
                                NewUpdatingEnts = {}
                            end
                        end
                        "#,
                    )
                    .set_name("@dst_lua_boot_minimal_hunger")
                    .exec()?;
                self.refresh_cached_callbacks();
                Ok(())
            }
            BootProfile::GameplayCore => {
                self.lua
                    .load(
                        r#"
                        MAIN = 1
                        ENCODE_SAVES = true
                        CHEATS_ENABLED = false
                        SOUNDDEBUG_ENABLED = false
                        SOUNDDEBUGUI_ENABLED = false
                        WORLDSTATEDEBUG_ENABLED = false
                        DEBUG_MENU_ENABLED = false
                        METRICS_ENABLED = false
                        TESTING_NETWORK = 1
                        AUTOSPAWN_MASTER_SECONDARY = false
                        DEBUGRENDER_ENABLED = false
                        SHOWLOG_ENABLED = false
                        POT_GENERATION = false
                        RELOADING = false
                        ExecutingLongUpdate = false
                        function IsConsole() return false end
                        function IsNotConsole() return true end
                        function IsPS4() return false end
                        function IsPS5() return false end
                        function IsPSN() return false end
                        function IsXB1() return false end
                        function IsSteam() return true end
                        function IsWin32() return false end
                        function IsLinux() return PLATFORM == "LINUX_STEAM" end
                        function IsRail() return false end
                        function IsSteamDeck() return false end
                        function ValidateLineNumber() end
                        function ProfileStatsSet() end
                        function ProfileStatsAdd() end
                        function Print() end
                        function debugstack_oneline() return "" end

                        require("strict")
                        global("TheCamera", "ShadowManager", "RoadManager", "EnvelopeManager",
                               "PostProcessor", "FontManager", "MapLayerManager", "Roads",
                               "TheFrontEnd", "TheWorld", "TheFocalPoint", "ThePlayer",
                               "AllPlayers", "ModManager", "TheGlobalInstance", "TheMixer",
                               "TheInput", "Profile", "LOC", "STRINGS", "ACTIONS", "EQUIPSLOTS",
                               "WORLD_TILES", "GROUND", "Prefabs", "Ents", "AwakeEnts",
                               "UpdatingEnts", "NewUpdatingEnts", "StaticUpdatingEnts",
                               "NewStaticUpdatingEnts", "WallUpdatingEnts", "NewWallUpdatingEnts",
                               "StopUpdatingComponents", "NumEnts", "PhysicsCollisionCallbacks",
                               "EmitterManager", "SGManager", "BrainManager", "scheduler",
                               "staticScheduler", "TileGroupManager", "TheSim", "TheNet",
                               "TheShard", "TheSystemService", "TheInventory", "TheItems",
                               "TheRawImgui", "ManifestManager", "GetTime", "GetTick",
                               "GetTickTime", "GetStaticTime", "GetStaticTick", "GetTimeReal",
                               "GetTimeRealSeconds",
                               "PopupManagerWidget", "POPUPS", "POPUPS_BY_POPUP_CODE", "POPUP_IDS",
                               "MOD_POPUPS_BY_POPUP_CODE", "MOD_POPUP_IDS",
                               "GetPopupFromPopupCode", "GetPopupIDFromPopupCode")

                        function GetTickTime() return TheSim:GetTickTime() end
                        local _ticktime = GetTickTime()
                        function GetTime() return TheSim:GetTick() * _ticktime end
                        function GetStaticTime() return TheSim:GetStaticTick() * _ticktime end
                        function GetTick() return TheSim:GetTick() end
                        function GetStaticTick() return TheSim:GetStaticTick() end
                        function GetTimeReal() return TheSim:GetRealTime() end
                        function GetTimeRealSeconds() return TheSim:GetRealTime() / 1000 end

                        ModManager = {
                            GetServerModsNames = function() return {} end,
                            GetEnabledServerModNames = function() return {} end,
                            GetPostInitFns = function() return {} end,
                            GetPostInitData = function() return {} end,
                        }
                        AllPlayers = {}
                        AwakeEnts = {}

                        require("vector3")
                        require("class")
                        require("constants")
                        require("tuning")
                        require("json")
                        require("util")
                        require("popupmanager")
                        require("vecutil")
                        require("vec3util")
                        require("mathutil")
                        require("math2d")
                        require("datagrid")
                        require("ocean_util")
                        require("netvars")
                        require("scheduler")
                        require("stategraph")
                        require("behaviourtree")
                        require("brain")
                        require("prefabs")
                        require("tiledefs")
                        require("tilegroups")
                        require("entityscript")
                        require("physics")
                        require("components/map")
                        "#,
                    )
                    .set_name("@dst_lua_boot_gameplay_core")
                    .exec()?;
                self.refresh_cached_callbacks();
                Ok(())
            }
        }
    }

    /// Re-caches global host-to-Lua entrypoint functions (call after loading `mainfunctions`/`update`).
    pub fn refresh_cached_callbacks(&self) {
        let g = self.lua.globals();
        let mut cb = self.callbacks.borrow_mut();
        cb.wall_update = g.raw_get("WallUpdate").ok();
        cb.post_physics_wall_update = g.raw_get("PostPhysicsWallUpdate").ok();
        cb.update = g.raw_get("Update").ok();
        cb.static_update = g.raw_get("StaticUpdate").ok();
        cb.post_update = g.raw_get("PostUpdate").ok();
        cb.on_physics_collision = g.raw_get("OnPhysicsCollision").ok();
        cb.push_entity_event = g.raw_get("PushEntityEvent").ok();
        cb.on_entity_wake = g.raw_get("OnEntityWake").ok();
        cb.on_entity_sleep = g.raw_get("OnEntitySleep").ok();
        cb.on_remove_entity = g.raw_get("OnRemoveEntity").ok();
    }

    /// Executes a decoded DST save Lua table chunk (`return { ... }`) inside an empty sandboxed
    /// environment so untrusted/save data cannot mutate `_G`.
    pub fn eval_sandboxed_save(&self, lua_bytes: &[u8]) -> Result<Table, LuaHostError> {
        if is_lua_bytecode(lua_bytes) {
            return Err(LuaHostError::UnsupportedBytecode {
                path: "<save_chunk>".to_owned(),
            });
        }
        let env = self.lua.create_table()?;
        let table: Table = self
            .lua
            .load(lua_bytes)
            .set_name("=save_sandbox")
            .set_mode(ChunkMode::Text)
            .set_environment(env)
            .eval()?;
        Ok(table)
    }

    /// Compiles every `.lua` entry in `self.scripts` (without executing) to validate compiler
    /// compatibility across the archive (Gate T1). Returns `(compiled_ok, rejected_bytecode, other_errors)`.
    pub fn compile_all_scripts_in_archive(
        &self,
    ) -> (usize, Vec<String>, Vec<(String, String)>) {
        let mut ok_count = 0usize;
        let mut bytecode_skipped = Vec::new();
        let mut errors = Vec::new();

        for (path, bytes) in self.scripts.iter() {
            if !path.ends_with(".lua") {
                continue;
            }
            if is_lua_bytecode(bytes) {
                bytecode_skipped.push(path.to_owned());
                continue;
            }
            let chunk_name = format!("@{path}");
            match self
                .lua
                .load(bytes)
                .set_name(&chunk_name)
                .set_mode(ChunkMode::Text)
                .into_function()
            {
                Ok(_) => ok_count += 1,
                Err(e) => errors.push((path.to_owned(), e.to_string())),
            }
        }

        (ok_count, bytecode_skipped, errors)
    }

    // --- Host-to-Lua engine entrypoints (`ARCHITECTURE_SPEC.md` §5.5) ---

    pub fn call_wall_update(&self, dt: f32) -> Result<(), LuaHostError> {
        if let Some(f) = self.callbacks.borrow().wall_update.clone() {
            f.call::<()>(dt as f64)?;
        }
        Ok(())
    }

    pub fn call_post_physics_wall_update(&self, dt: f32) -> Result<(), LuaHostError> {
        if let Some(f) = self.callbacks.borrow().post_physics_wall_update.clone() {
            f.call::<()>(dt as f64)?;
        }
        Ok(())
    }

    pub fn call_update(&self, dt: f32) -> Result<(), LuaHostError> {
        if let Some(f) = self.callbacks.borrow().update.clone() {
            f.call::<()>(dt as f64)?;
            Ok(())
        } else {
            Err(LuaHostError::MissingCallback("Update"))
        }
    }

    pub fn call_static_update(&self, dt: f32) -> Result<(), LuaHostError> {
        if let Some(f) = self.callbacks.borrow().static_update.clone() {
            f.call::<()>(dt as f64)?;
        }
        Ok(())
    }

    pub fn call_post_update(&self, dt: f32) -> Result<(), LuaHostError> {
        if let Some(f) = self.callbacks.borrow().post_update.clone() {
            f.call::<()>(dt as f64)?;
        }
        Ok(())
    }

    /// Dispatches one [`ContactEvent`] to Lua `OnPhysicsCollision(guid1, guid2, ...)`.
    ///
    /// Live-verified (`#17` §5.4): when `c.lifetime_in_frames == 1`, exposes `pre_vel_a` / `pre_vel_b`
    /// through `Physics:GetVelocity()` for the duration of the callback so `minotaur`/`rook`
    /// pillar-charge `vx^2 + vz^2 >= 42` triggers reliably, always clearing the override afterward.
    pub fn call_on_physics_collision(&self, c: &ContactEvent) -> Result<(), LuaHostError> {
        let Some(f) = self.callbacks.borrow().on_physics_collision.clone() else {
            return Ok(());
        };
        struct VelOverrideGuard<'a>(&'a Rc<RefCell<HostState>>);
        impl Drop for VelOverrideGuard<'_> {
            fn drop(&mut self) {
                self.0.borrow_mut().collision_vel_override = None;
            }
        }
        let _guard = if c.lifetime_in_frames == 1 {
            self.state.borrow_mut().collision_vel_override =
                Some((c.guid_a, c.pre_vel_a, c.guid_b, c.pre_vel_b));
            Some(VelOverrideGuard(&self.state))
        } else {
            None
        };
        f.call::<()>((
            c.guid_a.0,
            c.guid_b.0,
            c.world_pos_on_a.x as f64,
            c.world_pos_on_a.y as f64,
            c.world_pos_on_a.z as f64,
            c.world_pos_on_b.x as f64,
            c.world_pos_on_b.y as f64,
            c.world_pos_on_b.z as f64,
            c.world_normal_on_b.x as f64,
            c.world_normal_on_b.y as f64,
            c.world_normal_on_b.z as f64,
            c.lifetime_in_frames,
        ))?;
        Ok(())
    }

    pub fn call_push_entity_event(&self, guid: Guid, event: &str) -> Result<(), LuaHostError> {
        if let Some(f) = self.callbacks.borrow().push_entity_event.clone() {
            f.call::<()>((guid.0, event))?;
        }
        Ok(())
    }

    pub fn call_on_entity_wake(&self, guid: Guid) -> Result<(), LuaHostError> {
        {
            let mut st = self.state.borrow_mut();
            if let Some(rec) = st.entities.get_mut(guid) {
                rec.awake = true;
                rec.sleep_state_pending = false;
                if rec.has_light_watcher {
                    let pos = st.entities.world_position(guid);
                    st.lights.initialize_watcher_at(guid, pos);
                }
            }
        }
        if let Some(f) = self.callbacks.borrow().on_entity_wake.clone() {
            f.call::<()>(guid.0)?;
        }
        Ok(())
    }

    pub fn call_on_entity_sleep(&self, guid: Guid) -> Result<(), LuaHostError> {
        if let Some(rec) = self.state.borrow_mut().entities.get_mut(guid) {
            rec.awake = false;
            rec.sleep_state_pending = false;
        }
        if let Some(f) = self.callbacks.borrow().on_entity_sleep.clone() {
            f.call::<()>(guid.0)?;
        }
        Ok(())
    }

    /// Steps physics by `dt`, synchronizes moved bodies back into `EntityStore`/`SpatialIndex`/
    /// `LightWorld`/`GroundCreep`, and dispatches Lua `OnPhysicsCollision` for every contact event.
    pub fn step_physics(&self, dt: f32) -> Result<Vec<ContactEvent>, LuaHostError> {
        let mut contacts = Vec::new();
        {
            let mut st = self.state.borrow_mut();
            st.physics.step(dt, &mut contacts);
            st.sync_physics_to_entities();
        }
        for c in &contacts {
            self.call_on_physics_collision(c)?;
        }
        Ok(contacts)
    }

    /// Advances all `LightWatcher`s by `dt` and dispatches `"enterlight"`/`"enterdark"` events.
    pub fn step_light_watchers(&self, dt: f32) -> Result<(), LuaHostError> {
        let mut transitions: Vec<(Guid, bool)> = Vec::new();
        {
            let mut st = self.state.borrow_mut();
            let HostState {
                ref mut lights,
                ref entities,
                ..
            } = *st;
            lights.step_watchers(
                dt,
                |g| entities.get(g).filter(|r| r.valid).map(|_| entities.world_position(g)),
                &mut transitions,
            );
        }
        if !transitions.is_empty() {
            if let Some(f) = self.callbacks.borrow().push_entity_event.clone() {
                for (guid, entered_light) in transitions {
                    let ev = if entered_light {
                        "enterlight"
                    } else {
                        "enterdark"
                    };
                    f.call::<()>((guid.0, ev))?;
                }
            }
        }
        Ok(())
    }

    /// Steps all valid entities' `AnimState` by `dt` (Engine Step 6: AFTER Lua `Update`,
    /// BEFORE `PostUpdate`) and fires `PushEntityEvent("animover"/"animqueueover")` in
    /// deterministic GUID order.
    pub fn step_animations(&self, dt: f32) -> Result<(), LuaHostError> {
        let mut fired: Vec<(Guid, AnimEventKind)> = Vec::new();
        {
            let mut st = self.state.borrow_mut();
            let cat = Arc::clone(&st.anim_catalog);
            let paused = st.clock.paused;
            let mut guids: Vec<Guid> = st
                .entities
                .iter_valid()
                .filter(|r| r.anim_state.is_some())
                .map(|r| r.guid)
                .collect();
            guids.sort_unstable();

            let mut evs = Vec::new();
            for g in guids {
                if let Some(rec) = st.entities.get_mut(g) {
                    let asleep = !rec.awake || rec.in_limbo;
                    if let Some(anim) = rec.anim_state.as_mut() {
                        evs.clear();
                        anim.try_step_with_sleep(&cat, dt, asleep, paused, &mut evs)
                            .map_err(|source| LuaHostError::MissingAnimation {
                                guid: g.0,
                                prefab: rec.prefab.clone(),
                                source,
                            })?;
                        for &ev in &evs {
                            fired.push((g, ev));
                        }
                    }
                }
            }
        }
        if !fired.is_empty() {
            let push_fn = self.callbacks.borrow().push_entity_event.clone();
            if let Some(f) = push_fn {
                for (guid, ev) in fired {
                    f.call::<()>((guid.0, ev.as_lua_event()))?;
                }
            }
        }
        Ok(())
    }

    /// Flushes all pending `net_*` dirty events onto their owning entities (runs before Lua `Update`).
    pub fn flush_dirty_netvars(&self) -> Result<(), LuaHostError> {
        let mut events = Vec::new();
        self.state.borrow_mut().netvars.drain_dirty_events(&mut events);
        if events.is_empty() {
            return Ok(());
        }
        let push_fn = self.callbacks.borrow().push_entity_event.clone();
        if let Some(f) = push_fn {
            for (guid, ev) in events {
                f.call::<()>((guid.0, ev))?;
            }
        }
        Ok(())
    }

    /// Convenience helper for advancing 1 tick in minimal tests: increments clock, flushes dirty
    /// netvars, and calls `Update(TICK_DT_F32)`.
    pub fn step_minimal_tick(&self) -> Result<(), LuaHostError> {
        self.state.borrow_mut().clock.advance_tick();
        self.flush_dirty_netvars()?;
        self.call_update(TICK_DT_F32)?;
        Ok(())
    }

    #[inline]
    pub fn lua(&self) -> &Lua {
        &self.lua
    }

    #[inline]
    pub fn state(&self) -> &Rc<RefCell<HostState>> {
        &self.state
    }

    #[inline]
    pub fn scripts(&self) -> &Arc<ScriptsArchive> {
        &self.scripts
    }
}
