//! Core `Simulation` runtime implementing the exact live-verified 11-step 30 Hz DST tick pipeline
//! (`docs/research/LIVE_DST_MEASUREMENTS.md` §3, `docs/research/ARCHITECTURE_SPEC.md` §5.6).

use crate::bootstrap::boot_world_runtime;
use crate::config::{PhysicsBackendKind, SimConfig, SimPopulationMode, WorldInput};
use crate::error::SimError;
use crate::replay_bridge::{build_static_world, capture_frame, classify_event_kind, shard_to_replay};
use crate::rpc::{SimRpc, SimRpcQueue};
use dst_anim::AnimCatalog;
use dst_core::{
    Guid, Vec3, PLAYER_REVEAL_RADIUS, SLEEP_RADIUS_SQ, TICK_DT_F32, WAKE_RADIUS_SQ,
};
use dst_lua::{ClientUserRecord, DstLuaHost, HostState, ScriptsArchive};
use dst_physics::{ContactEvent, FastDstPhysics, PhysicsBackend};
use dst_replay::{ReplayEvent, ReplayFrame, ReplayMetadata, ReplayWriter, TileDelta};
use dst_world::{
    load_dst_save, load_world, GroundCreep, HydratedEntity, LoadedWorld, PopulationMode,
    RoadManager, ShardKind, TopologyGraph, WorldMap, WorldSource,
};
use mlua::{Function, Table};
use std::cell::RefCell;
use std::sync::Arc;

/// Curated set of headless-verified DST gameplay prefabs hydrated via full `SpawnPrefab`
/// when inside the active radius of a loaded save/map/arena.
fn is_full_hydration_prefab(prefab: &str) -> bool {
    matches!(
        prefab,
        "evergreen"
            | "evergreen_short"
            | "evergreen_normal"
            | "evergreen_tall"
            | "evergreen_sparse"
            | "pillar_ruins"
            | "pillar_cave"
            | "pillar_cave_rock"
            | "pillar_algae"
            | "pillar_stalactite"
            | "spider"
            | "minotaur"
            | "log"
            | "carrot"
            | "axe"
            | "armorwood"
            | "lantern"
            | "monstermeat"
            | "twigs"
            | "cutgrass"
            | "flint"
            | "rocks"
            | "goldnugget"
            | "silk"
            | "spidergland"
            | "pinecone"
    )
}

/// Summary metadata about the loaded world snapshot/map/arena.
#[derive(Clone, Debug)]
pub struct WorldSummary {
    pub shard: ShardKind,
    pub width: u32,
    pub height: u32,
    pub spawn_pos: Vec3,
    /// Actual number of loaded entities instantiated into the live runtime (`EntityStore` + `SpatialIndex` + `Ents`).
    pub hydrated_entity_count: usize,
    /// Subset hydrated via full real DST `SpawnPrefab(name)`.
    pub hydrated_prefab_count: usize,
    /// Subset hydrated as lightweight `EntityScript` + `Transform` + optional obstacle physics records.
    pub hydrated_record_count: usize,
    /// Total input entity descriptors returned by the world loader before hydration.
    pub hydrated_source_count: usize,
    pub world_guid: Guid,
    pub tile_checksum: u64,
    pub world_cycles: u32,
    pub world_phase: String,
    pub world_season: String,
}

#[derive(Clone, Debug)]
struct TileDeltaTracker {
    last_checksum: u32,
    last_tiles: Vec<u16>,
}

impl TileDeltaTracker {
    fn from_map(map: &WorldMap) -> Self {
        Self {
            last_checksum: map.tile_checksum(),
            last_tiles: map.tiles.clone(),
        }
    }

    /// Computes tile mutations relative to the last committed baseline without mutating state.
    fn peek_deltas(&self, map: &WorldMap) -> Vec<TileDelta> {
        let cur_checksum = map.tile_checksum();
        if cur_checksum == self.last_checksum && map.tiles == self.last_tiles {
            return Vec::new();
        }
        let w = map.width as usize;
        let mut deltas = Vec::new();
        if self.last_tiles.len() == map.tiles.len() {
            for (idx, (&old_t, &new_t)) in
                self.last_tiles.iter().zip(map.tiles.iter()).enumerate()
            {
                if old_t != new_t {
                    let tx = (idx % w) as u16;
                    let ty = (idx / w) as u16;
                    deltas.push(TileDelta {
                        tx,
                        ty,
                        new_tile: new_t,
                    });
                }
            }
        }
        deltas
    }

    /// Advances the committed baseline to `map` (called ONLY after output succeeds).
    fn commit(&mut self, map: &WorldMap) {
        self.last_tiles.clone_from(&map.tiles);
        self.last_checksum = map.tile_checksum();
    }
}

/// Complete authoritative DST simulation world (isolated per worker thread, zero global locks).
pub struct Simulation {
    config: SimConfig,
    host: DstLuaHost,
    rpc_queue: SimRpcQueue,
    recorder: Option<ReplayWriter>,
    player_guid: Option<Guid>,
    summary: WorldSummary,
    hydrated_entities: Vec<HydratedEntity>,
    hydrated_guids: Vec<Guid>,
    /// Independent committed tile baseline for the active `ReplayWriter` (`F-039`).
    recorder_tile_tracker: TileDeltaTracker,
    /// Separate tile baseline for manual `capture_replay_frame` calls so manual captures never
    /// steal tile deltas from the active recorder (`F-039`).
    manual_tile_tracker: RefCell<TileDeltaTracker>,
}

/// Summary returned by each [`Simulation::step_tick`] call.
#[derive(Clone, Debug, Default)]
pub struct TickSummary {
    pub tick: u64,
    pub sim_time: f64,
    pub rpcs_delivered: usize,
    pub physics_contacts: usize,
    pub woke_count: usize,
    pub slept_count: usize,
}

fn make_physics_backend(kind: PhysicsBackendKind) -> Result<Box<dyn PhysicsBackend>, SimError> {
    match kind {
        PhysicsBackendKind::FastDst => Ok(Box::new(FastDstPhysics::default())),
        PhysicsBackendKind::Bullet3 => {
            #[cfg(feature = "bullet3")]
            {
                Ok(Box::new(dst_physics::Bullet3Backend::default()))
            }
            #[cfg(not(feature = "bullet3"))]
            {
                Err(SimError::Bullet3NotEnabled)
            }
        }
    }
}

fn resolve_loaded_world(cfg: &SimConfig) -> Result<LoadedWorld, SimError> {
    match &cfg.world {
        WorldInput::Source(WorldSource::DstSave {
            snapshot_path,
            user_session_path,
            shard,
        }) => {
            let pop = match cfg.population_mode {
                SimPopulationMode::FullShard => PopulationMode::FullWorld,
                SimPopulationMode::RoiCrop { center, radius } => {
                    PopulationMode::RegionCropped { center, radius }
                }
            };
            let parsed = load_dst_save(
                snapshot_path,
                user_session_path.as_deref(),
                Some(*shard),
                pop,
            )?;
            Ok(parsed.into_loaded_world())
        }
        WorldInput::Source(src) => {
            let mut loaded = load_world(src)?;
            if let SimPopulationMode::RoiCrop { center, radius } = cfg.population_mode {
                let r2 = radius * radius;
                loaded
                    .entities
                    .retain(|e| e.pos.dist_sq_xz(center) <= r2);
            }
            Ok(loaded)
        }
        WorldInput::EmptyFlat {
            shard,
            width,
            height,
            default_tile,
        } => {
            let map = WorldMap::try_new(*width, *height, *default_tile)?;
            Ok(LoadedWorld::from_parts(
                *shard,
                map,
                RoadManager::new(),
                TopologyGraph::default(),
                GroundCreep::new(*width, *height),
                Vec3::ZERO,
                Vec::new(),
            ))
        }
    }
}

impl Simulation {
    /// Creates a new isolated simulation from `SimConfig` plus shared immutable `ScriptsArchive`
    /// and `AnimCatalog` (cheaply shared via `Arc` across parallel worker threads).
    pub fn new(
        cfg: SimConfig,
        shared_scripts: Arc<ScriptsArchive>,
        shared_anims: Arc<AnimCatalog>,
    ) -> Result<Self, SimError> {
        let loaded = resolve_loaded_world(&cfg)?;
        Self::from_loaded_world(cfg, loaded, shared_scripts, shared_anims)
    }

    /// Creates a new simulation directly from a pre-loaded [`LoadedWorld`].
    pub fn from_loaded_world(
        cfg: SimConfig,
        loaded: LoadedWorld,
        shared_scripts: Arc<ScriptsArchive>,
        shared_anims: Arc<AnimCatalog>,
    ) -> Result<Self, SimError> {
        let shard = loaded.shard;
        let width = loaded.map.width;
        let height = loaded.map.height;
        let spawn_pos = loaded.spawn_pos;
        let tile_checksum = loaded.map.tile_checksum();
        let saved_clock = loaded.clock.clone();
        let hydrated_entities = loaded.entities.clone();
        let recorder_tile_tracker = TileDeltaTracker::from_map(&loaded.map);
        let manual_tile_tracker = recorder_tile_tracker.clone();

        let physics = make_physics_backend(cfg.physics_backend)?;
        let state = HostState::from_loaded_world(cfg.seed, loaded, shared_anims, physics);
        let host = DstLuaHost::new(shared_scripts, state)?;

        let (world_guid, validated_env) =
            boot_world_runtime(&host, shard, saved_clock.as_ref(), cfg.ambient_rgb)?;

        // Actually populate `loaded.entities` into the live `HostState` (`EntityStore` +
        // `SpatialIndex` + Lua `Ents`) so loaded worlds are populated rather than empty (`F-015`).
        let (hydrated_guids, hydrated_prefab_count, hydrated_record_count) =
            hydrate_loaded_entities(&host, &hydrated_entities, spawn_pos, cfg.population_mode)?;
        let hydrated_entity_count = hydrated_guids.len();

        let recorder = if let Some(ref path) = cfg.record_replay {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            let st = host.state().borrow();
            let static_world = build_static_world(&st);
            let meta = ReplayMetadata {
                label: cfg.replay_label.clone(),
                world_source: cfg.world.sanitized_desc(),
                shard: shard_to_replay(shard),
                scenario_id: cfg.scenario_id.clone(),
                seed: cfg.seed,
                ..ReplayMetadata::default()
            };
            Some(ReplayWriter::create(path, meta, static_world)?)
        } else {
            None
        };

        let summary = WorldSummary {
            shard,
            width,
            height,
            spawn_pos,
            hydrated_entity_count,
            hydrated_prefab_count,
            hydrated_record_count,
            hydrated_source_count: hydrated_entities.len(),
            world_guid,
            tile_checksum: u64::from(tile_checksum),
            world_cycles: validated_env.cycles,
            world_phase: validated_env.phase.to_owned(),
            world_season: validated_env.season.to_owned(),
        };

        Ok(Self {
            config: cfg,
            host,
            rpc_queue: SimRpcQueue::new(),
            recorder,
            player_guid: None,
            summary,
            hydrated_entities,
            hydrated_guids,
            recorder_tile_tracker,
            manual_tile_tracker: RefCell::new(manual_tile_tracker),
        })
    }

    /// Executes the exact live-verified 11-step 30 Hz authoritative tick pipeline (`#17` §3):
    ///  1. Drain due client RPCs into Lua -> `WallUpdate(dt32)`
    ///  2. `PhysicsBackend::step(dt32)` (2×1/60s substeps) -> `OnPhysicsCollision` BEFORE `Update`
    ///  3. `PostPhysicsWallUpdate(dt32)`
    ///  4. `clock.advance_tick()` (`tick += 1`); `flush_dirty_netvars()`
    ///  5. `StaticUpdate(dt32)` + `Update(dt32)` (`RunScheduler` -> `StaticCmp` -> `UpdatingEnts` -> `SGManager` -> `BrainManager`)
    ///  6. Native `AnimManager::step(dt32)` AFTER `Update` -> `PushEntityEvent("animover"/"animqueueover")`
    ///  7. Native `LightWorld::step_watchers(dt32)` -> `PushEntityEvent("enterdark"/"enterlight")`
    ///  8. `PostUpdate(dt32)`
    ///  9. Native 2D XZ Activation Hysteresis (`R_wake=64.0u`, `R_sleep=76.8u`) -> `OnEntityWake`/`OnEntitySleep`
    /// 10. `MapExplorer::reveal_area(player_pos, 30.0)`
    /// 11. Emit `ReplayFrame` delta to `ReplayWriter` (`DSTRPL01`) when recording!
    pub fn step_tick(&mut self) -> Result<TickSummary, SimError> {
        // Step 1: Drain due RPCs at current tick -> WallUpdate(dt32)
        let cur_tick = self.host.state().borrow().clock.tick;
        let mut due = Vec::new();
        self.rpc_queue.drain_due(cur_tick, &mut due);
        let rpcs_delivered = due.len();
        for item in due {
            self.dispatch_rpc_now(&item.rpc)?;
        }
        self.host.call_wall_update(TICK_DT_F32)?;

        // Step 2: Bullet physics step (2×1/60s) -> OnPhysicsCollision BEFORE Update()!
        let contacts: Vec<ContactEvent> = self.host.step_physics(TICK_DT_F32)?;

        // Step 3: PostPhysicsWallUpdate(dt32)
        self.host.call_post_physics_wall_update(TICK_DT_F32)?;

        // Step 4: Advance authoritative simulation tick + pathfinder delay counters + flush netvars
        let (new_tick, sim_time) = {
            let mut st = self.host.state().borrow_mut();
            st.clock.advance_tick();
            st.pathfinder.step_tick();
            (st.clock.tick, st.clock.time())
        };
        self.host.flush_dirty_netvars()?;

        // Step 5: StaticUpdate + authoritative Lua Update(dt32)
        self.host.call_static_update(TICK_DT_F32)?;
        self.host.call_update(TICK_DT_F32)?;

        // Step 6: Native AnimManager step AFTER Update, BEFORE PostUpdate!
        self.host.step_animations(TICK_DT_F32)?;

        // Step 7: Sync Light emitter world positions (including parented lanternlight/torchfire!)
        // and step native LightWatcher transitions (`enterdark` / `enterlight`)
        {
            let mut st = self.host.state().borrow_mut();
            let em_positions: Vec<(Guid, Vec3)> = st
                .lights
                .emitters()
                .iter()
                .filter(|e| e.enabled)
                .filter_map(|e| {
                    st.entities
                        .get(e.guid)
                        .filter(|r| r.valid)
                        .map(|_| (e.guid, st.entities.world_position(e.guid)))
                })
                .collect();
            for (g, pos) in em_positions {
                st.lights.set_emitter_pos(g, pos);
            }
        }
        self.host.step_light_watchers(TICK_DT_F32)?;

        // Step 8: PostUpdate(dt32)
        self.host.call_post_update(TICK_DT_F32)?;

        // Step 9: Native 2D XZ Activation Hysteresis (`R_wake=64.0u`, `R_sleep=76.8u`)
        let (woke_count, slept_count) = if self.config.enable_activation_hysteresis {
            self.step_activation_hysteresis()?
        } else {
            (0, 0)
        };

        // Step 10: Automatic minimap reveal around alive player (`PLAYER_REVEAL_RADIUS = 30.0u`)
        if self.config.auto_reveal_minimap {
            if let Some(pg) = self.player_guid {
                let mut st = self.host.state().borrow_mut();
                if st.entities.is_valid(pg) && st.map_explorer.enabled {
                    let pos = st.entities.world_position(pg);
                    let HostState {
                        ref map,
                        ref mut map_explorer,
                        ..
                    } = *st;
                    map_explorer.reveal_area(map, pos, PLAYER_REVEAL_RADIUS);
                }
            }
        }

        // Step 11: Capture & stream replay frame if recorder is active; advance recorder
        // tile baseline ONLY after `push_frame` succeeds (`F-039`).
        if self.recorder.is_some() {
            let events = self.drain_lua_traced_events(new_tick as u32, sim_time)?;
            let tile_deltas = {
                let st = self.host.state().borrow();
                self.recorder_tile_tracker.peek_deltas(&st.map)
            };
            let frame = capture_frame(&self.host, self.player_guid, events, tile_deltas)?;
            if let Some(ref mut writer) = self.recorder {
                writer.push_frame(&frame)?;
                let st = self.host.state().borrow();
                self.recorder_tile_tracker.commit(&st.map);
            }
        }

        Ok(TickSummary {
            tick: new_tick,
            sim_time,
            rpcs_delivered,
            physics_contacts: contacts.len(),
            woke_count,
            slept_count,
        })
    }

    /// Runs `n` sequential authoritative 30 Hz ticks.
    pub fn step_ticks(&mut self, n: u64) -> Result<(), SimError> {
        for _ in 0..n {
            self.step_tick()?;
        }
        Ok(())
    }

    /// Evaluates DST's exact C++ 2D X/Z sleep/wake hysteresis (`#17` §7.1):
    /// - Asleep -> Awake when `dx^2 + dz^2 <= 4096.0` (`64.0u`)
    /// - Awake -> Asleep when `dx^2 + dz^2 > 5898.24` (`76.8u`) and `can_sleep == true`
    ///
    /// Entities with `sleep_state_pending == true` receive their initial Wake or Sleep event!
    fn step_activation_hysteresis(&self) -> Result<(usize, usize), SimError> {
        let Some(pg) = self.player_guid else {
            return Ok((0, 0));
        };
        let (to_wake, to_sleep) = {
            let st = self.host.state().borrow();
            if !st.entities.is_valid(pg) {
                return Ok((0, 0));
            }
            let player_pos = st.entities.world_position(pg);
            let mut wake = Vec::new();
            let mut sleep = Vec::new();
            let mut candidates: Vec<(Guid, bool, bool, bool, Vec3)> = st
                .entities
                .iter_valid()
                .filter(|r| {
                    r.guid != self.summary.world_guid
                        && r.guid != pg
                        && r.has_transform
                        && r.parent.is_none()
                })
                .map(|r| {
                    (
                        r.guid,
                        r.awake,
                        r.sleep_state_pending,
                        r.can_sleep,
                        st.entities.world_position(r.guid),
                    )
                })
                .collect();
            candidates.sort_unstable_by_key(|c| c.0);

            for (g, awake, pending, can_sleep, pos) in candidates {
                let d2 = pos.dist_sq_xz(player_pos);
                if pending {
                    if !can_sleep || d2 <= WAKE_RADIUS_SQ {
                        wake.push(g);
                    } else {
                        sleep.push(g);
                    }
                } else if !awake && (!can_sleep || d2 <= WAKE_RADIUS_SQ) {
                    wake.push(g);
                } else if awake && can_sleep && d2 > SLEEP_RADIUS_SQ {
                    sleep.push(g);
                }
            }
            (wake, sleep)
        };

        for g in &to_wake {
            self.host.call_on_entity_wake(*g)?;
        }
        for g in &to_sleep {
            self.host.call_on_entity_sleep(*g)?;
        }
        Ok((to_wake.len(), to_sleep.len()))
    }

    /// Enqueues a client RPC for delivery at `deliver_tick` (enforcing FIFO monotonicity).
    pub fn enqueue_rpc(&mut self, deliver_tick: u64, rpc: SimRpc) -> u64 {
        self.rpc_queue.push(deliver_tick, rpc)
    }

    /// Dispatches a [`SimRpc`] immediately onto the active player entity in Lua.
    pub fn dispatch_rpc_now(&mut self, rpc: &SimRpc) -> Result<(), SimError> {
        let lua = self.host.lua();
        match rpc {
            SimRpc::EvalLua(code) => {
                lua.load(code.as_str()).set_name("@sim_rpc_eval").exec()?;
            }
            SimRpc::DirectWalking { dx, dz } => {
                let Some(pg) = self.player_guid else {
                    return Ok(());
                };
                lua.load(
                    r#"
                    local pg, dx, dz = ...
                    local p = Ents[pg]
                    if p and p.components and p.components.locomotor then
                        local angle = math.atan2(-dz, dx) * RADIANS
                        p.components.locomotor:RunInDirection(angle)
                    end
                    "#,
                )
                .call::<()>((pg.0, *dx as f64, *dz as f64))?;
            }
            SimRpc::StopWalking => {
                let Some(pg) = self.player_guid else {
                    return Ok(());
                };
                lua.load(
                    r#"
                    local pg = ...
                    local p = Ents[pg]
                    if p and p.components and p.components.locomotor then
                        p.components.locomotor:Stop()
                    end
                    "#,
                )
                .call::<()>(pg.0)?;
            }
            SimRpc::LeftClick {
                action_name,
                x,
                z,
                target,
            } => {
                let Some(pg) = self.player_guid else {
                    return Ok(());
                };
                let target_guid = target.map(|g| g.0).unwrap_or(0);
                lua.load(
                    r#"
                    local pg, act_name, x, z, tguid = ...
                    local p = Ents[pg]
                    local act = ACTIONS and ACTIONS[act_name]
                    if p and act and p.components and p.components.locomotor then
                        local tgt = tguid > 0 and Ents[tguid] or nil
                        local tool = p.components.inventory and p.components.inventory:GetEquippedItem(EQUIPSLOTS.HANDS) or nil
                        local ba = BufferedAction(p, tgt, act, tool, Vector3(x, 0, z))
                        p.components.locomotor:PushAction(ba, true)
                    end
                    "#,
                )
                .call::<()>((pg.0, action_name.as_str(), *x as f64, *z as f64, target_guid))?;
            }
            SimRpc::RightClick {
                action_name,
                x,
                z,
                target,
            } => {
                let Some(pg) = self.player_guid else {
                    return Ok(());
                };
                let target_guid = target.map(|g| g.0).unwrap_or(0);
                lua.load(
                    r#"
                    local pg, act_name, x, z, tguid = ...
                    local p = Ents[pg]
                    local act = ACTIONS and ACTIONS[act_name]
                    if p and act and p.components and p.components.locomotor then
                        local tgt = tguid > 0 and Ents[tguid] or nil
                        local tool = p.components.inventory and p.components.inventory:GetEquippedItem(EQUIPSLOTS.HANDS) or nil
                        local ba = BufferedAction(p, tgt, act, tool, Vector3(x, 0, z))
                        p.components.locomotor:PushAction(ba, true)
                    end
                    "#,
                )
                .call::<()>((pg.0, action_name.as_str(), *x as f64, *z as f64, target_guid))?;
            }
            SimRpc::AttackButton { target, force } => {
                let Some(pg) = self.player_guid else {
                    return Ok(());
                };
                let target_guid = target.map(|g| g.0).unwrap_or(0);
                lua.load(
                    r#"
                    local pg, tguid, force = ...
                    local p = Ents[pg]
                    local tgt = tguid > 0 and Ents[tguid] or nil
                    if p and tgt and p.components and p.components.locomotor then
                        local ba = BufferedAction(p, tgt, ACTIONS.ATTACK, nil, nil, nil, nil, force)
                        p.components.locomotor:PushAction(ba, true)
                    end
                    "#,
                )
                .call::<()>((pg.0, target_guid, *force))?;
            }
            SimRpc::UseItemFromInvTile { action_name, item } => {
                let Some(pg) = self.player_guid else {
                    return Ok(());
                };
                lua.load(
                    r#"
                    local pg, act_name, iguid = ...
                    local p = Ents[pg]
                    local item = Ents[iguid]
                    local act = ACTIONS and ACTIONS[act_name]
                    local function is_owned_by_player(player, obj)
                        if not (obj and obj:IsValid() and obj.components and obj.components.inventoryitem) then
                            return false
                        end
                        local ii = obj.components.inventoryitem
                        if ii:IsHeldBy(player) then
                            return true
                        end
                        local owner = ii.owner
                        return owner ~= nil
                            and owner:IsValid()
                            and owner.components ~= nil
                            and owner.components.container ~= nil
                            and ii:GetGrandOwner() == player
                    end
                    if p and p:IsValid() and act and is_owned_by_player(p, item) then
                        if act == ACTIONS.EQUIP and p.components and p.components.inventory then
                            if item.components.equippable and not item.components.equippable:IsEquipped() then
                                p.components.inventory:Equip(item)
                            end
                        elseif act == ACTIONS.UNEQUIP and p.components and p.components.inventory then
                            if item.components.equippable
                                and item.components.equippable:IsEquipped()
                                and not item.components.equippable:ShouldPreventUnequipping()
                            then
                                if item.components.inventoryitem.cangoincontainer
                                    and not (GetGameModeProperty and GetGameModeProperty("non_item_equips"))
                                then
                                    p.components.inventory:GiveItem(item)
                                else
                                    p.components.inventory:DropItem(item, true, true)
                                end
                            end
                        elseif p.components and p.components.locomotor then
                            local ba = BufferedAction(p, nil, act, item)
                            p.components.locomotor:PushAction(ba, true)
                        end
                    end
                    "#,
                )
                .call::<()>((pg.0, action_name.as_str(), item.0))?;
            }
            SimRpc::DropItemFromInvTile { item, single } => {
                let Some(pg) = self.player_guid else {
                    return Ok(());
                };
                lua.load(
                    r#"
                    local pg, iguid, single = ...
                    local p = Ents[pg]
                    local item = Ents[iguid]
                    local function is_owned_by_player(player, obj)
                        if not (obj and obj:IsValid() and obj.components and obj.components.inventoryitem) then
                            return false
                        end
                        local ii = obj.components.inventoryitem
                        if ii:IsHeldBy(player) then
                            return true
                        end
                        local owner = ii.owner
                        return owner ~= nil
                            and owner:IsValid()
                            and owner.components ~= nil
                            and owner.components.container ~= nil
                            and ii:GetGrandOwner() == player
                    end
                    if p and p:IsValid() and p.components and p.components.inventory and is_owned_by_player(p, item) then
                        if item.components.equippable and item.components.equippable:IsEquipped() then
                            if item.components.equippable:ShouldPreventUnequipping() then
                                return
                            end
                        end
                        local wholestack = (not single)
                            and not (item.components.stackable and item.components.stackable.forcedropsingle)
                        p.components.inventory:DropItem(item, wholestack)
                    end
                    "#,
                )
                .call::<()>((pg.0, item.0, *single))?;
            }
            SimRpc::ControllerUseItemOnItemFromInvTile {
                action_name,
                item,
                active_item,
            } => {
                let Some(pg) = self.player_guid else {
                    return Ok(());
                };
                lua.load(
                    r#"
                    local pg, act_name, iguid, aguid = ...
                    local p = Ents[pg]
                    local item = Ents[iguid]
                    local active_item = Ents[aguid]
                    local act = ACTIONS and ACTIONS[act_name]
                    local function is_owned_by_player(player, obj)
                        if not (obj and obj:IsValid() and obj.components and obj.components.inventoryitem) then
                            return false
                        end
                        local ii = obj.components.inventoryitem
                        if ii:IsHeldBy(player) then
                            return true
                        end
                        local owner = ii.owner
                        return owner ~= nil
                            and owner:IsValid()
                            and owner.components ~= nil
                            and owner.components.container ~= nil
                            and ii:GetGrandOwner() == player
                    end
                    if p and p:IsValid() and act and p.components and p.components.locomotor
                        and item ~= active_item
                        and is_owned_by_player(p, item)
                        and is_owned_by_player(p, active_item)
                    then
                        local ba = BufferedAction(p, item, act, active_item)
                        p.components.locomotor:PushAction(ba, true)
                    end
                    "#,
                )
                .call::<()>((pg.0, action_name.as_str(), item.0, active_item.0))?;
            }
            SimRpc::ControllerUseItemOnSceneFromInvTile {
                action_name,
                item,
                target,
            } => {
                let Some(pg) = self.player_guid else {
                    return Ok(());
                };
                lua.load(
                    r#"
                    local pg, act_name, iguid, tguid = ...
                    local p = Ents[pg]
                    local item = Ents[iguid]
                    local tgt = Ents[tguid]
                    local act = ACTIONS and ACTIONS[act_name]
                    local function is_owned_by_player(player, obj)
                        if not (obj and obj:IsValid() and obj.components and obj.components.inventoryitem) then
                            return false
                        end
                        local ii = obj.components.inventoryitem
                        if ii:IsHeldBy(player) then
                            return true
                        end
                        local owner = ii.owner
                        return owner ~= nil
                            and owner:IsValid()
                            and owner.components ~= nil
                            and owner.components.container ~= nil
                            and ii:GetGrandOwner() == player
                    end
                    if p and p:IsValid() and act and p.components and p.components.locomotor
                        and is_owned_by_player(p, item)
                        and tgt and tgt:IsValid() and not tgt:IsInLimbo()
                    then
                        local pos = (act == ACTIONS.DEPLOY) and tgt:GetPosition() or nil
                        local ba = BufferedAction(p, tgt, act, item, pos)
                        p.components.locomotor:PushAction(ba, true)
                    end
                    "#,
                )
                .call::<()>((pg.0, action_name.as_str(), item.0, target.0))?;
            }
            SimRpc::MakeRecipeFromMenu { recipe_name } => {
                let Some(pg) = self.player_guid else {
                    return Ok(());
                };
                lua.load(
                    r#"
                    local pg, rname = ...
                    local p = Ents[pg]
                    local rec = AllRecipes and AllRecipes[rname]
                    if p and p:IsValid() and rec and p.components and p.components.builder then
                        p.components.builder:MakeRecipeFromMenu(rec)
                    end
                    "#,
                )
                .call::<()>((pg.0, recipe_name.as_str()))?;
            }
        }
        Ok(())
    }

    fn drain_lua_traced_events(
        &self,
        fallback_tick: u32,
        sim_t: f64,
    ) -> Result<Vec<ReplayEvent>, SimError> {
        let Ok(drain_fn) = self
            .host
            .lua()
            .globals()
            .raw_get::<Function>("_DST_SIM_DRAIN_EVENTS")
        else {
            return Ok(Vec::new());
        };
        let tbl: Table = drain_fn.call(())?;
        let mut out = Vec::with_capacity(tbl.raw_len());
        for row in tbl.sequence_values::<Table>() {
            let row = row?;
            let tick = row.raw_get::<u32>("tick").unwrap_or(fallback_tick);
            let guid = row.raw_get::<u32>("guid").unwrap_or(0);
            let prefab = row.raw_get::<String>("prefab").unwrap_or_default();
            let ev = row.raw_get::<String>("event").unwrap_or_default();
            let detail = row.raw_get::<String>("detail").unwrap_or_default();
            out.push(ReplayEvent {
                tick,
                sim_t,
                kind: classify_event_kind(&ev),
                actor: if guid > 0 { Some(Guid(guid)) } else { None },
                target: None,
                value: 0.0,
                detail: if detail.is_empty() {
                    format!("{prefab}:{ev}")
                } else {
                    format!("{prefab}:{ev} {detail}")
                },
            });
        }
        Ok(out)
    }

    /// Spawns a registered DST prefab at `pos` and wakes it cleanly.
    pub fn spawn_prefab(&mut self, prefab: &str, pos: Vec3) -> Result<Guid, SimError> {
        let guid_raw: u32 = self
            .host
            .lua()
            .load(
                r#"
                local name, x, y, z = ...
                local inst = SpawnPrefab(name)
                if not inst then error("SpawnPrefab returned nil for " .. tostring(name)) end
                if inst.Transform then inst.Transform:SetPosition(x, y, z) end
                return inst.GUID
                "#,
            )
            .call((prefab, pos.x as f64, pos.y as f64, pos.z as f64))?;
        let guid = Guid(guid_raw);
        self.host.call_on_entity_wake(guid)?;
        Ok(guid)
    }

    /// Executes an arbitrary Lua snippet in the authoritative simulation VM.
    pub fn exec_lua(&self, code: &str) -> Result<(), SimError> {
        self.host.lua().load(code).exec()?;
        Ok(())
    }

    /// Captures a one-off [`ReplayFrame`] without mutating the active recorder's tile delta
    /// baseline (`F-039`).
    pub fn capture_replay_frame(&self) -> Result<ReplayFrame, SimError> {
        let (tick, sim_t, tile_deltas) = {
            let st = self.host.state().borrow();
            let deltas = self.manual_tile_tracker.borrow().peek_deltas(&st.map);
            (st.clock.tick as u32, st.clock.time(), deltas)
        };
        let events = self.drain_lua_traced_events(tick, sim_t)?;
        let frame = capture_frame(&self.host, self.player_guid, events, tile_deltas)?;
        let st = self.host.state().borrow();
        self.manual_tile_tracker.borrow_mut().commit(&st.map);
        Ok(frame)
    }

    /// Finalizes and flushes the `.dstreplay` footer seek index (must be called before dropping
    /// a recording simulation to produce a valid seekable `DSTRPL01` file!).
    pub fn finish_replay(&mut self) -> Result<(), SimError> {
        if let Some(writer) = self.recorder.take() {
            writer.finish()?;
        }
        Ok(())
    }

    pub fn wake_entity(&mut self, guid: Guid) -> Result<(), SimError> {
        self.host.call_on_entity_wake(guid)?;
        Ok(())
    }

    pub fn sleep_entity(&mut self, guid: Guid) -> Result<(), SimError> {
        self.host.call_on_entity_sleep(guid)?;
        Ok(())
    }

    #[inline]
    pub fn tick(&self) -> u64 {
        self.host.state().borrow().clock.tick
    }

    #[inline]
    pub fn sim_time(&self) -> f64 {
        self.host.state().borrow().clock.time()
    }

    #[inline]
    pub fn host(&self) -> &DstLuaHost {
        &self.host
    }

    #[inline]
    pub fn player_guid(&self) -> Option<Guid> {
        self.player_guid
    }

    pub fn set_player_guid(&mut self, guid: Option<Guid>) {
        let prev_to_clear = self.player_guid.filter(|&prev| Some(prev) != guid);
        let bound_uid: Option<(Guid, String)> = {
            let mut st = self.host.state().borrow_mut();
            if let Some(prev) = prev_to_clear {
                let prev_uid = st.entities.get(prev).map(|r| r.user_id.clone());
                if let Some(rec) = st.entities.get_mut(prev) {
                    rec.user_id.clear();
                    rec.client_name.clear();
                }
                if let Some(uid) = prev_uid.filter(|u| !u.is_empty()) {
                    st.unregister_client_user(&uid);
                }
            }
            self.player_guid = guid;
            if let Some(pg) = guid {
                let uid = st.net_config.local_user_id.clone();
                let name = st.net_config.local_user_name.clone();
                let prefab = st
                    .entities
                    .get(pg)
                    .map(|r| {
                        if r.prefab.is_empty() {
                            "wilson".to_owned()
                        } else {
                            r.prefab.clone()
                        }
                    })
                    .unwrap_or_else(|| "wilson".to_owned());
                if let Some(rec) = st.entities.get_mut(pg) {
                    rec.user_id = uid.clone();
                    rec.client_name = name.clone();
                }
                st.register_client_user(ClientUserRecord::new(
                    uid.clone(),
                    name,
                    prefab,
                    true,
                    Some(pg),
                ));
                Some((pg, uid))
            } else {
                None
            }
        };
        // Synchronize Lua `Ents[guid].userid` on both displaced and newly bound player entities
        // so `SerializeUserSession` / `DeleteUserSession` native-ownership checks stay 1:1 with
        // Rust `HostState::registered_clients` without requiring manual Lua assignment (`F-070`).
        let lua = self.host.lua();
        if let Ok(ents) = lua.globals().raw_get::<Table>("Ents") {
            if let Some(prev) = prev_to_clear {
                if let Ok(ent_tbl) = ents.raw_get::<Table>(prev.0) {
                    let _ = ent_tbl.raw_set("userid", "");
                }
            }
            if let Some((pg, uid)) = bound_uid {
                if let Ok(ent_tbl) = ents.raw_get::<Table>(pg.0) {
                    let _ = ent_tbl.raw_set("userid", uid.as_str());
                }
            }
        }
    }

    #[inline]
    pub fn world_summary(&self) -> &WorldSummary {
        &self.summary
    }

    #[inline]
    pub fn hydrated_entities(&self) -> &[HydratedEntity] {
        &self.hydrated_entities
    }

    #[inline]
    pub fn hydrated_guids(&self) -> &[Guid] {
        &self.hydrated_guids
    }

    #[inline]
    pub fn pending_rpc_count(&self) -> usize {
        self.rpc_queue.len()
    }

    #[inline]
    pub fn config(&self) -> &SimConfig {
        &self.config
    }
}

impl Drop for Simulation {
    fn drop(&mut self) {
        let _ = self.finish_replay();
    }
}

/// Hydrates loaded world entity descriptors into the live runtime (`EntityStore`, `SpatialIndex`,
/// optional obstacle physics, and Lua `Ents`) so saved worlds and arenas have real participating
/// entities rather than an empty store (`F-015`).
fn hydrate_loaded_entities(
    host: &DstLuaHost,
    entities: &[HydratedEntity],
    spawn_pos: Vec3,
    pop_mode: SimPopulationMode,
) -> Result<(Vec<Guid>, usize, usize), SimError> {
    if entities.is_empty() {
        return Ok((Vec::new(), 0, 0));
    }

    for (idx, he) in entities.iter().enumerate() {
        if he.prefab.is_empty() {
            return Err(SimError::InvalidConfig(format!(
                "hydrated entity[{idx}] has empty prefab name"
            )));
        }
        if !he.pos.x.is_finite() || !he.pos.y.is_finite() || !he.pos.z.is_finite() {
            return Err(SimError::InvalidConfig(format!(
                "hydrated entity[{idx}] ('{}') has non-finite position {:?}",
                he.prefab, he.pos
            )));
        }
    }

    let full_prefab_center = match pop_mode {
        SimPopulationMode::RoiCrop { center, .. } => center,
        SimPopulationMode::FullShard => spawn_pos,
    };
    let allow_all_full =
        matches!(pop_mode, SimPopulationMode::RoiCrop { .. }) || entities.len() <= 256;

    let lua = host.lua();
    let specs = lua.create_table_with_capacity(entities.len(), 0)?;
    for (i, he) in entities.iter().enumerate() {
        let row = lua.create_table_with_capacity(0, 6)?;
        row.raw_set("prefab", he.prefab.as_str())?;
        row.raw_set("x", he.pos.x as f64)?;
        row.raw_set("y", he.pos.y as f64)?;
        row.raw_set("z", he.pos.z as f64)?;
        row.raw_set("radius", he.radius.unwrap_or(0.0) as f64)?;
        let near_active =
            allow_all_full || he.pos.dist_sq_xz(full_prefab_center) <= SLEEP_RADIUS_SQ;
        row.raw_set(
            "try_full",
            near_active && is_full_hydration_prefab(&he.prefab),
        )?;
        specs.raw_set(i + 1, row)?;
    }

    let hydrate_fn: Function = lua
        .load(
            r#"
            local specs = ...
            local guids = {}
            local full_count = 0
            local rec_count = 0
            for i = 1, #specs do
                local s = specs[i]
                local inst = nil
                local is_full = false
                if s.try_full then
                    -- Required active gameplay prefab (`F-015`): propagate any spawn failure cleanly!
                    local ok, spawned = pcall(SpawnPrefab, s.prefab)
                    if not ok then
                        error(string.format(
                            "required gameplay prefab '%s' at (%.2f, %.2f, %.2f) failed to spawn: %s",
                            tostring(s.prefab), s.x, s.y, s.z, tostring(spawned)
                        ))
                    end
                    if spawned == nil or not spawned:IsValid() then
                        error(string.format(
                            "required gameplay prefab '%s' at (%.2f, %.2f, %.2f) returned nil or invalid entity",
                            tostring(s.prefab), s.x, s.y, s.z
                        ))
                    end
                    inst = spawned
                    is_full = true
                else
                    -- Deliberately lightweight background/unregistered entity record
                    inst = CreateEntity(s.prefab)
                    inst:SetPrefabName(s.prefab)
                    inst.entity:AddTransform()
                    if s.radius and s.radius > 0 then
                        MakeObstaclePhysics(inst, s.radius)
                    end
                end
                if inst.Transform then
                    inst.Transform:SetPosition(s.x, s.y, s.z)
                end
                inst.sleepstatepending = true
                guids[#guids + 1] = inst.GUID
                if is_full then
                    full_count = full_count + 1
                else
                    rec_count = rec_count + 1
                end
            end
            return guids, full_count, rec_count
            "#,
        )
        .set_name("@dst_sim_hydrate_entities")
        .into_function()?;

    let (guids_tbl, full_count, rec_count): (Table, usize, usize) = hydrate_fn.call(specs)?;
    let mut guids = Vec::with_capacity(guids_tbl.raw_len());
    for g in guids_tbl.sequence_values::<u32>() {
        guids.push(Guid(g?));
    }

    // Mark hydrated entities as sleep-state-pending in Rust `EntityStore` so the first
    // `step_activation_hysteresis` pass wakes those within 64u of the player and sleeps distant ones.
    {
        let mut st = host.state().borrow_mut();
        for &g in &guids {
            if let Some(rec) = st.entities.get_mut(g) {
                rec.awake = false;
                rec.sleep_state_pending = true;
            }
        }
    }

    Ok((guids, full_count, rec_count))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn find_local_scripts_zip() -> Option<PathBuf> {
        let candidates = [
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.local/scripts.zip"),
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../dst-mcp/.local/scripts.zip"),
        ];
        candidates.into_iter().find(|p| p.exists())
    }

    /// Regression for `F-015`: a required active gameplay prefab whose `SpawnPrefab` fails MUST
    /// propagate `Err(SimError)` instead of silently falling back to an inert `CreateEntity` record.
    #[test]
    fn f015_required_gameplay_prefab_failure_propagates_without_fallback() {
        let Some(zip_path) = find_local_scripts_zip() else {
            if std::env::var("DST_REQUIRE_LIVE_TESTS")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false)
            {
                panic!("DST_REQUIRE_LIVE_TESTS=1 requires scripts.zip for F-015 unit test");
            }
            return;
        };
        let scripts = Arc::new(ScriptsArchive::load_zip(&zip_path).unwrap());
        let anims = Arc::new(AnimCatalog::empty());
        let cfg = SimConfig {
            world: WorldInput::EmptyFlat {
                shard: ShardKind::Surface,
                width: 16,
                height: 16,
                default_tile: dst_world::world_tiles::GRASS,
            },
            seed: 42,
            ..SimConfig::default()
        };
        let sim = Simulation::new(cfg, scripts, anims).expect("boot F-015 test sim");

        // Break `SpawnPrefab` for a required gameplay prefab (`pillar_ruins`)
        sim.exec_lua(
            r#"
            local orig = SpawnPrefab
            SpawnPrefab = function(name, ...)
                if name == "pillar_ruins" then
                    error("injected required prefab spawn failure")
                end
                return orig(name, ...)
            end
            "#,
        )
        .unwrap();

        let ents_before = sim.host().state().borrow().entities.iter_valid().count();
        let req = vec![HydratedEntity {
            prefab: "pillar_ruins".to_owned(),
            pos: Vec3::new(4.0, 0.0, 0.0),
            save_id: Some(101),
            radius: Some(2.35),
            flags: 0,
        }];
        let err = hydrate_loaded_entities(
            sim.host(),
            &req,
            Vec3::ZERO,
            SimPopulationMode::RoiCrop {
                center: Vec3::ZERO,
                radius: 64.0,
            },
        )
        .expect_err("required active gameplay prefab failure must propagate Err without fallback");
        let msg = err.to_string();
        assert!(
            msg.contains("pillar_ruins") && msg.contains("injected required prefab spawn failure"),
            "error should report prefab name and root failure cause, got: {msg}"
        );
        let ents_after = sim.host().state().borrow().entities.iter_valid().count();
        assert_eq!(
            ents_after, ents_before,
            "failed required prefab must not leave behind a fallback CreateEntity record"
        );
    }

    /// Regression for `F-058`: `WorldInput::EmptyFlat` with oversized or zero dimensions MUST
    /// fail cleanly with `Err(SimError::World(_))` instead of panicking inside `WorldMap::new`.
    #[test]
    fn f058_empty_flat_rejects_oversized_and_zero_dimensions_without_panicking() {
        let scripts = Arc::new(ScriptsArchive::from_entries(Default::default()));
        let anims = Arc::new(AnimCatalog::empty());

        for (w, h) in [(1025u32, 1u32), (1, 1025), (0, 16), (16, 0)] {
            let cfg = SimConfig {
                world: WorldInput::EmptyFlat {
                    shard: ShardKind::Surface,
                    width: w,
                    height: h,
                    default_tile: dst_world::world_tiles::GRASS,
                },
                seed: 1,
                ..SimConfig::default()
            };
            let err = Simulation::new(cfg, Arc::clone(&scripts), Arc::clone(&anims))
                .err()
                .unwrap_or_else(|| panic!("EmptyFlat ({w}x{h}) must return Err"));
            assert!(
                matches!(err, SimError::World(_)),
                "EmptyFlat ({w}x{h}) should return SimError::World, got {err:?}"
            );
        }
    }

    fn build_minimal_wilson_anim_catalog() -> Arc<AnimCatalog> {
        if let Some(data_dir) = std::env::var_os("DST_DATA_DIR").filter(|s| !s.is_empty()) {
            let pb = std::path::PathBuf::from(data_dir);
            if pb.join("anim").is_dir() {
                return Arc::new(
                    AnimCatalog::load_from_dst_data_dir(&pb, false)
                        .expect("DST_DATA_DIR must load valid real Steam anim catalog"),
                );
            }
        }
        let make_bank = |bank: &str, clips: &[(&str, u32)]| -> Vec<u8> {
            let bank_hash = dst_core::klei_hash(bank);
            let total_frames: u32 = clips.iter().map(|c| c.1).sum();
            let mut buf = Vec::new();
            buf.extend_from_slice(b"ANIM");
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&total_frames.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&(clips.len() as u32).to_le_bytes());
            for &(name, nframes) in clips {
                buf.extend_from_slice(&(name.len() as u32).to_le_bytes());
                buf.extend_from_slice(name.as_bytes());
                buf.push(0xFFu8); // facing byte (all facings)
                buf.extend_from_slice(&bank_hash.to_le_bytes());
                buf.extend_from_slice(&30.0f32.to_le_bytes());
                buf.extend_from_slice(&nframes.to_le_bytes());
                for _ in 0..nframes {
                    buf.extend_from_slice(&0.0f32.to_le_bytes()); // x
                    buf.extend_from_slice(&0.0f32.to_le_bytes()); // y
                    buf.extend_from_slice(&1.0f32.to_le_bytes()); // w
                    buf.extend_from_slice(&1.0f32.to_le_bytes()); // h
                    buf.extend_from_slice(&0u32.to_le_bytes()); // num_events
                    buf.extend_from_slice(&0u32.to_le_bytes()); // num_elements
                }
            }
            buf.extend_from_slice(&1u32.to_le_bytes()); // 1 hash-table entry
            buf.extend_from_slice(&bank_hash.to_le_bytes());
            buf.extend_from_slice(&(bank.len() as u32).to_le_bytes());
            buf.extend_from_slice(bank.as_bytes());
            buf
        };
        let mut cat = AnimCatalog::empty();
        cat.insert_anim_bin(&make_bank(
            "wilson",
            &[
                ("idle_loop", 66),
                ("idle_wilson", 66),
                ("idle_inaction", 77),
                ("item_in", 16),
                ("item_out", 16),
                ("item_hat", 16),
                ("pickup", 5),
                ("pickup_pst", 10),
                ("give", 12),
                ("give_pst", 6),
                ("run_pre", 4),
                ("run_loop", 16),
                ("run_pst", 8),
            ],
        ))
        .expect("minimal synthetic wilson anim catalog");
        cat.insert_anim_bin(&make_bank(
            "lantern",
            &[
                ("idle_off", 1),
                ("idle_on", 1),
                ("idle_on_carry", 1),
                ("idle_off_carry", 1),
            ],
        ))
        .expect("minimal synthetic lantern anim catalog");
        cat.insert_anim_bin(&make_bank("bulb", &[("idle", 1), ("idle_loop", 1)]))
            .expect("minimal synthetic bulb anim catalog");
        Arc::new(cat)
    }

    /// Verifies native GUID-addressed inventory RPCs (`UseItemFromInvTile`, `DropItemFromInvTile`,
    /// `ControllerUseItemOnItemFromInvTile`, `ControllerUseItemOnSceneFromInvTile`) execute real
    /// DST buffered actions (`ADDFUEL`, `UNEQUIP`, equipped `DROP`) and enforce player ownership.
    #[test]
    fn native_v1_inventory_and_controller_use_item_rpcs_and_ownership_guards() {
        let Some(zip_path) = find_local_scripts_zip() else {
            if std::env::var("DST_REQUIRE_LIVE_TESTS")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false)
            {
                panic!("DST_REQUIRE_LIVE_TESTS=1 requires scripts.zip for native SimRpc test");
            }
            return;
        };
        let scripts = Arc::new(ScriptsArchive::load_zip(&zip_path).unwrap());
        let anims = build_minimal_wilson_anim_catalog();
        let cfg = SimConfig {
            world: WorldInput::EmptyFlat {
                shard: ShardKind::Surface,
                width: 32,
                height: 32,
                default_tile: dst_world::world_tiles::GRASS,
            },
            seed: 77,
            ..SimConfig::default()
        };
        let mut sim = Simulation::new(cfg, scripts, anims).expect("boot native SimRpc test sim");

        let (pg, held_lantern, held_bulb, ground_bulb, ground_lantern): (u32, u32, u32, u32, u32) =
            sim.host()
                .lua()
                .load(
                    r#"
                    local w = SpawnPrefab("wilson")
                    w.Transform:SetPosition(0, 0, 0)
                    table.insert(AllPlayers, w)
                    ThePlayer = w

                    local held_lantern = SpawnPrefab("lantern")
                    held_lantern.components.fueled:SetPercent(0.25)
                    w.components.inventory:GiveItem(held_lantern)
                    w.components.inventory:Equip(held_lantern)

                    local bulb = SpawnPrefab("lightbulb")
                    bulb.components.stackable:SetStackSize(2)
                    w.components.inventory:GiveItem(bulb)

                    local gbulb = SpawnPrefab("lightbulb")
                    gbulb.Transform:SetPosition(2.0, 0, 0)

                    local glantern = SpawnPrefab("lantern")
                    glantern.components.fueled:SetPercent(0.25)
                    glantern.Transform:SetPosition(1.0, 0, 0)

                    return w.GUID, held_lantern.GUID, bulb.GUID, gbulb.GUID, glantern.GUID
                    "#,
                )
                .call(())
                .expect("spawn native SimRpc test fixtures");

        sim.set_player_guid(Some(Guid(pg)));
        sim.wake_entity(Guid(pg)).unwrap();
        sim.step_tick().unwrap();

        let fuel_pct = |s: &Simulation, g: u32| -> f64 {
            s.host()
                .lua()
                .load("local e = Ents[...]; return e.components.fueled:GetPercent()")
                .call(g)
                .unwrap()
        };

        // 1. Ownership guard: ground bulb CANNOT refuel held lantern, and lantern CANNOT refuel itself.
        let before_held = fuel_pct(&sim, held_lantern);
        sim.dispatch_rpc_now(&SimRpc::ControllerUseItemOnItemFromInvTile {
            action_name: "ADDFUEL".to_owned(),
            item: Guid(held_lantern),
            active_item: Guid(ground_bulb),
        })
        .unwrap();
        sim.dispatch_rpc_now(&SimRpc::ControllerUseItemOnItemFromInvTile {
            action_name: "ADDFUEL".to_owned(),
            item: Guid(held_lantern),
            active_item: Guid(held_lantern),
        })
        .unwrap();
        for _ in 0..10 {
            sim.step_tick().unwrap();
        }
        assert!(
            fuel_pct(&sim, held_lantern) <= before_held + 1e-6,
            "unheld or self item must not refuel held lantern (before={before_held}, after={})",
            fuel_pct(&sim, held_lantern)
        );
        let gbulb_still_exists: bool = sim
            .host()
            .lua()
            .load("local e = Ents[...]; return e ~= nil and e:IsValid()")
            .call(ground_bulb)
            .unwrap();
        assert!(gbulb_still_exists, "unheld ground_bulb must not be consumed");

        // 2. Valid ControllerUseItemOnItemFromInvTile: held lightbulb refuels equipped lantern
        //    (consuming 1 from the 2-stack).
        let before_refuel = fuel_pct(&sim, held_lantern);
        sim.dispatch_rpc_now(&SimRpc::ControllerUseItemOnItemFromInvTile {
            action_name: "ADDFUEL".to_owned(),
            item: Guid(held_lantern),
            active_item: Guid(held_bulb),
        })
        .unwrap();
        for _ in 0..20 {
            sim.step_tick().unwrap();
        }
        assert!(
            fuel_pct(&sim, held_lantern) > before_refuel + 0.1,
            "held lightbulb must refuel equipped lantern via ControllerUseItemOnItemFromInvTile (before={before_refuel}, after={})",
            fuel_pct(&sim, held_lantern)
        );

        // 3. Ownership guard on scene use: unheld ground_bulb cannot refuel ground_lantern.
        let before_ground = fuel_pct(&sim, ground_lantern);
        sim.dispatch_rpc_now(&SimRpc::ControllerUseItemOnSceneFromInvTile {
            action_name: "ADDFUEL".to_owned(),
            item: Guid(ground_bulb),
            target: Guid(ground_lantern),
        })
        .unwrap();
        for _ in 0..10 {
            sim.step_tick().unwrap();
        }
        assert!(
            fuel_pct(&sim, ground_lantern) <= before_ground + 1e-6,
            "unheld item must not trigger ControllerUseItemOnSceneFromInvTile (before={before_ground}, after={})",
            fuel_pct(&sim, ground_lantern)
        );

        // 4. Valid ControllerUseItemOnSceneFromInvTile: remaining held lightbulb refuels ground_lantern.
        sim.dispatch_rpc_now(&SimRpc::ControllerUseItemOnSceneFromInvTile {
            action_name: "ADDFUEL".to_owned(),
            item: Guid(held_bulb),
            target: Guid(ground_lantern),
        })
        .unwrap();
        for _ in 0..25 {
            sim.step_tick().unwrap();
        }
        assert!(
            fuel_pct(&sim, ground_lantern) > before_ground + 0.1,
            "held lightbulb must refuel world lantern via ControllerUseItemOnSceneFromInvTile"
        );

        // 5. DropItemFromInvTile ownership guard: attempting to drop unheld ground_bulb does not move it.
        sim.dispatch_rpc_now(&SimRpc::DropItemFromInvTile {
            item: Guid(ground_bulb),
            single: true,
        })
        .unwrap();
        let gx: f64 = sim
            .host()
            .lua()
            .load("local x = Ents[...].Transform:GetWorldPosition(); return x")
            .call(ground_bulb)
            .unwrap();
        assert!(
            (gx - 2.0).abs() < 1e-3,
            "DropItemFromInvTile must ignore unheld ground item (got x={gx})"
        );

        // 5. UseItemFromInvTile UNEQUIP moves equipped lantern into itemslots (not limbo), then
        //    EQUIP re-equips it, and DropItemFromInvTile cleanly drops the equipped lantern.
        sim.dispatch_rpc_now(&SimRpc::UseItemFromInvTile {
            action_name: "UNEQUIP".to_owned(),
            item: Guid(held_lantern),
        })
        .unwrap();
        let (hands_after_unequip, still_held): (bool, bool) = sim
            .host()
            .lua()
            .load(
                r#"
                local pg, lg = ...
                local p, l = Ents[pg], Ents[lg]
                return p.components.inventory:GetEquippedItem(EQUIPSLOTS.HANDS) ~= nil,
                       l.components.inventoryitem:IsHeldBy(p)
                "#,
            )
            .call((pg, held_lantern))
            .unwrap();
        assert!(!hands_after_unequip, "UNEQUIP must clear hands slot");
        assert!(still_held, "UNEQUIP must place lantern back into inventory (not lose it)");

        sim.dispatch_rpc_now(&SimRpc::UseItemFromInvTile {
            action_name: "EQUIP".to_owned(),
            item: Guid(held_lantern),
        })
        .unwrap();
        sim.dispatch_rpc_now(&SimRpc::DropItemFromInvTile {
            item: Guid(held_lantern),
            single: true,
        })
        .unwrap();
        let (hands_after_drop, in_limbo, is_held): (bool, bool, bool) = sim
            .host()
            .lua()
            .load(
                r#"
                local pg, lg = ...
                local p, l = Ents[pg], Ents[lg]
                return p.components.inventory:GetEquippedItem(EQUIPSLOTS.HANDS) ~= nil,
                       l:IsInLimbo(),
                       l.components.inventoryitem:IsHeldBy(p)
                "#,
            )
            .call((pg, held_lantern))
            .unwrap();
        assert!(!hands_after_drop, "DropItemFromInvTile must unequip dropped hands item");
        assert!(!in_limbo && !is_held, "dropped lantern must land cleanly in the world");
    }
}
