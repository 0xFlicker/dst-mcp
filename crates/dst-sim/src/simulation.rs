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
use dst_lua::{DstLuaHost, HostState, ScriptsArchive};
use dst_physics::{ContactEvent, FastDstPhysics, PhysicsBackend};
use dst_replay::{ReplayEvent, ReplayFrame, ReplayMetadata, ReplayWriter};
use dst_world::{
    load_dst_save, load_world, GroundCreep, HydratedEntity, LoadedWorld, PopulationMode,
    RoadManager, ShardKind, TopologyGraph, WorldMap, WorldSource,
};
use mlua::{Function, Table};
use std::sync::Arc;

/// Summary metadata about the loaded world snapshot/map/arena.
#[derive(Clone, Debug)]
pub struct WorldSummary {
    pub shard: ShardKind,
    pub width: u32,
    pub height: u32,
    pub spawn_pos: Vec3,
    pub hydrated_entity_count: usize,
    pub world_guid: Guid,
    pub tile_checksum: u64,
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

/// Complete authoritative DST simulation world (isolated per worker thread, zero global locks).
pub struct Simulation {
    config: SimConfig,
    host: DstLuaHost,
    rpc_queue: SimRpcQueue,
    recorder: Option<ReplayWriter>,
    player_guid: Option<Guid>,
    summary: WorldSummary,
    hydrated_entities: Vec<HydratedEntity>,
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
            let map = WorldMap::new(*width, *height, *default_tile);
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
        let hydrated_entities = loaded.entities.clone();

        let physics = make_physics_backend(cfg.physics_backend)?;
        let state = HostState::from_loaded_world(cfg.seed, loaded, shared_anims, physics);
        let host = DstLuaHost::new(shared_scripts, state)?;

        let default_ambient = match shard {
            ShardKind::Caves => [0.0, 0.0, 0.0],
            ShardKind::Surface | ShardKind::Arena => [1.0, 0.902, 0.620],
        };
        let ambient_rgb = cfg.ambient_rgb.unwrap_or(default_ambient);
        let world_guid = boot_world_runtime(&host, shard, ambient_rgb)?;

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
                world_source: format!("{:?}", cfg.world),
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
            hydrated_entity_count: hydrated_entities.len(),
            world_guid,
            tile_checksum: u64::from(tile_checksum),
        };

        Ok(Self {
            config: cfg,
            host,
            rpc_queue: SimRpcQueue::new(),
            recorder,
            player_guid: None,
            summary,
            hydrated_entities,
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

        // Step 4: Advance authoritative simulation tick + flush dirty net_* variables
        let (new_tick, sim_time) = {
            let mut st = self.host.state().borrow_mut();
            st.clock.advance_tick();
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

        // Step 11: Capture & stream replay frame if recorder is active
        if self.recorder.is_some() {
            let events = self.drain_lua_traced_events(new_tick as u32, sim_time)?;
            let frame = capture_frame(&self.host, self.player_guid, events)?;
            if let Some(ref mut writer) = self.recorder {
                writer.push_frame(&frame)?;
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
                    if p and item and act then
                        if act == ACTIONS.EQUIP and p.components.inventory then
                            p.components.inventory:Equip(item)
                        elseif act == ACTIONS.UNEQUIP and p.components.inventory then
                            p.components.inventory:Unequip(item.components.equippable and item.components.equippable.equipslot or EQUIPSLOTS.HANDS)
                        elseif p.components.locomotor then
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
                    if p and item and p.components.inventory then
                        p.components.inventory:DropItem(item, not single)
                    end
                    "#,
                )
                .call::<()>((pg.0, item.0, *single))?;
            }
            SimRpc::MakeRecipeFromMenu { recipe_name } => {
                let Some(pg) = self.player_guid else {
                    return Ok(());
                };
                lua.load(
                    r#"
                    local pg, rname = ...
                    local p = Ents[pg]
                    if p and p.components and p.components.builder then
                        p.components.builder:MakeRecipeByName(rname)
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

    /// Captures a one-off [`ReplayFrame`] without requiring an active file recorder.
    pub fn capture_replay_frame(&self) -> Result<ReplayFrame, SimError> {
        let (tick, sim_t) = {
            let st = self.host.state().borrow();
            (st.clock.tick as u32, st.clock.time())
        };
        let events = self.drain_lua_traced_events(tick, sim_t)?;
        capture_frame(&self.host, self.player_guid, events)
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

    #[inline]
    pub fn set_player_guid(&mut self, guid: Option<Guid>) {
        self.player_guid = guid;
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
