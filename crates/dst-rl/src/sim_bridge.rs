//! Real-simulation zero-cheat adapter bridging `dst_sim::Simulation` to `dst-rl`:
//!
//! 1. [`extract_zero_cheat_view`]: projects live authoritative `Simulation` state into a strict
//!    client-observable [`ZeroCheatView`] (enforcing `CanEntitySeeTarget` darkness/vision gating,
//!    `MapExplorer` fog-of-war gating, and structural omission of mob HP, combat cooldowns, and
//!    internal StateGraph/Brain state).
//! 2. [`dispatch_client_rpc`]: converts client-originated [`ClientRpc`] commands (after
//!    Lag-Comp-OFF FIFO [`RpcDelayQueue`] delivery and `64.0u` click clamping) into native
//!    `dst_sim::SimRpc` / DST `BufferedAction` calls on `ThePlayer`.
//! 3. End-to-end Gate T6 rollout runners driving unmodified `dst-mcp` `combat_lua_runtime.lua`,
//!    `ag_lua_runtime.lua`, and `MapOracle` (`LuaMobileUNetOracle` / `HttpMapUNetOracle`) against
//!    real `dst_sim::Simulation` instances with optional `DSTRPL01` `.dstreplay` export.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use dst_anim::AnimCatalog;
use dst_core::{klei_hash, Guid, Vec3, PLAYER_REVEAL_RADIUS};
use dst_lua::{HostState, ScriptsArchive};
use dst_replay::{ReplayMetadata, ReplayWriter};
use dst_sim::replay_bridge::{build_static_world, shard_to_replay};
use dst_sim::{PhysicsBackendKind, SimConfig, SimPopulationMode, SimRpc, Simulation, WorldInput};
use dst_world::{load_dst_save, lua_table, world_tiles, PopulationMode, ShardKind, WorldSource};
use mlua::Table;
use serde_json::Value as JsonValue;

use crate::error::RlError;
use crate::latency::{
    clamp_click_to_range, try_translate_ag_action, try_translate_combat_action, ClientRpc,
    LatencyConfig, ObsDelayRing, RpcDelayQueue,
};
use crate::lua_policy::{AgLuaPolicy, CombatLuaPolicy};
use crate::map_oracle::{MapOracle, MapPredictRequest, VisitedBranch};
use crate::zero_cheat::{
    ClientCraftSnap, ClientEntitySnap, ClientHazardSnap, ClientInvItem, ClientInventorySnap,
    ClientLootSnap, ClientPlayerSnap, ClientWitnessedPoi, ClientWorldEnv, LocalObstacle,
    ZeroCheatView, DEFAULT_ENTITY_OBS_RANGE,
};

/// Client-side memory of static POIs that Wilson actually observed within client vision range
/// on a revealed tile (`F-004`). Never consults authoritative server entity tables outside current
/// client vision and never updates out-of-sight moving entities.
#[derive(Clone, Debug, Default)]
pub struct WitnessedPoiMemory {
    static_pois: BTreeSet<(u16, u16, String)>,
}

impl WitnessedPoiMemory {
    pub fn record(&mut self, tx: u16, ty: u16, prefab: String) {
        self.static_pois.insert((tx, ty, prefab));
    }

    pub fn len(&self) -> usize {
        self.static_pois.len()
    }

    pub fn is_empty(&self) -> bool {
        self.static_pois.is_empty()
    }

    pub fn clear(&mut self) {
        self.static_pois.clear();
    }
}

/// Summary metrics returned by [`run_combat_sim_trial`] and [`run_ag_sim_trial`].
#[derive(Clone, Debug)]
pub struct SimTrialSummary {
    pub policy_schema: String,
    pub steps_run: u32,
    pub ticks_run: u64,
    pub rpcs_enqueued: usize,
    pub rpcs_delivered: usize,
    pub player_start_hp: f32,
    pub player_end_hp: f32,
    pub player_start_pos: [f32; 2],
    pub player_end_pos: [f32; 2],
    pub player_alive: bool,
    pub visible_mobs_start: usize,
    pub visible_mobs_end: usize,
    pub overlap_threat_steps: u32,
    pub mean_policy_ms: f64,
    pub replay_path: Option<PathBuf>,
}

/// Summary metrics returned by [`run_mapunet_sim_trial`].
#[derive(Clone, Debug)]
pub struct MapUNetSimSummary {
    pub backend: String,
    pub shard: String,
    pub target: String,
    pub steps_run: u32,
    pub ticks_run: u64,
    pub oracle_queries: u32,
    pub revealed_tiles_start: usize,
    pub revealed_tiles_end: usize,
    pub witnessed_pois_end: usize,
    pub player_start_pos: [f32; 2],
    pub player_end_pos: [f32; 2],
    pub travel_distance_u: f32,
    pub last_top_frontier: Option<[f32; 2]>,
    pub replay_path: Option<PathBuf>,
}

fn read_item_percent(item: &Table) -> f32 {
    let Ok(cmps) = item.raw_get::<Table>("components") else {
        return 1.0;
    };
    if let Ok(armor) = cmps.raw_get::<Table>("armor") {
        if let (Ok(c), Ok(m)) = (armor.get::<f64>("condition"), armor.get::<f64>("maxcondition")) {
            if m > 0.0 {
                return (c / m).clamp(0.0, 1.0) as f32;
            }
        }
    }
    if let Ok(fu) = cmps.raw_get::<Table>("finiteuses") {
        if let (Ok(c), Ok(t)) = (fu.get::<f64>("current"), fu.get::<f64>("total")) {
            if t > 0.0 {
                return (c / t).clamp(0.0, 1.0) as f32;
            }
        }
    }
    if let Ok(fueled) = cmps.raw_get::<Table>("fueled") {
        if let (Ok(c), Ok(m)) = (fueled.get::<f64>("currentfuel"), fueled.get::<f64>("maxfuel")) {
            if m > 0.0 {
                return (c / m).clamp(0.0, 1.0) as f32;
            }
        }
    }
    if let Ok(perish) = cmps.raw_get::<Table>("perishable") {
        if let (Ok(c), Ok(m)) = (
            perish.get::<f64>("perishremainingtime"),
            perish.get::<f64>("perishtime"),
        ) {
            if m > 0.0 {
                return (c / m).clamp(0.0, 1.0) as f32;
            }
        }
    }
    1.0
}

fn read_stack_size(item: &Table) -> u32 {
    item.raw_get::<Table>("components")
        .ok()
        .and_then(|c| c.raw_get::<Table>("stackable").ok())
        .and_then(|s| s.get::<u32>("stacksize").ok())
        .unwrap_or(1)
}

fn has_tag_fast(st: &HostState, rec_tags: &dst_core::TagSet, name: &str) -> bool {
    st.tags.lookup(name).is_some_and(|tid| rec_tags.contains(tid))
}

fn is_pillar_prefab(prefab: &str) -> bool {
    matches!(
        prefab,
        "pillar_ruins"
            | "pillar_cave"
            | "pillar_cave_rock"
            | "pillar_algae"
            | "pillar_stalactite"
            | "ruins_statue_head"
            | "ruins_statue_mage"
    )
}

fn is_shadow_prefab(prefab: &str) -> bool {
    matches!(
        prefab,
        "crawlinghorror" | "terrorbeak" | "crawlingnightmare" | "nightmarebeak"
    )
}

fn is_tentacle_prefab(prefab: &str) -> bool {
    matches!(prefab, "tentacle" | "bigshadowtentacle")
}

fn is_known_mob_prefab(prefab: &str) -> bool {
    matches!(
        prefab,
        "minotaur"
            | "spider"
            | "spider_warrior"
            | "spider_hider"
            | "spider_spitter"
            | "spider_dropper"
            | "spider_moon"
            | "spiderqueen"
            | "hound"
            | "firehound"
            | "icehound"
            | "beefalo"
            | "tallbird"
            | "rook"
            | "rook_nightmare"
            | "knight"
            | "knight_nightmare"
            | "bishop"
            | "bishop_nightmare"
            | "pigman"
            | "bunnyman"
            | "merm"
            | "monkey"
            | "slurper"
            | "bat"
            | "frog"
            | "mosquito"
            | "bee"
            | "killerbee"
            | "koalefant_summer"
            | "koalefant_winter"
            | "deerclops"
            | "bearger"
            | "dragonfly"
            | "moose"
            | "klaus"
    )
}

fn is_verified_light_owner_prefab(prefab: &str) -> bool {
    matches!(
        prefab,
        "lantern"
            | "torch"
            | "campfire"
            | "firepit"
            | "coldfire"
            | "coldfirepit"
            | "nightlight"
            | "pigtorch"
            | "deluxe_firepit"
            | "cotl_tabernacle_level1"
            | "cotl_tabernacle_level2"
            | "cotl_tabernacle_level3"
            | "mushlight"
            | "mushroom_light"
            | "mushroom_light2"
            | "dragonflyfurnace"
            | "endothermic_fire"
            | "endothermic_firepit"
            | "minerhat"
            | "molehat"
            | "pumpkin_lantern"
            | "yellowamulet"
            | "redlantern"
            | "lighter"
            | "starstaff_light"
            | "stafflight"
            | "staffcoldlight"
            | "yellowstaff_light"
            | "opalstaff_light"
            | "wormlight_plant"
            | "fireflies"
            | "fissure"
            | "fissure_lower"
            | "nightmarefissure"
            | "nightmarelight"
            | "lava_pond"
    ) || prefab.starts_with("flower_cave")
        || prefab.starts_with("mushtree_")
        || prefab.starts_with("cavelight")
}

fn is_light_or_hazard_prefab(prefab: &str) -> bool {
    matches!(
        prefab,
        "lantern"
            | "torch"
            | "campfire"
            | "firepit"
            | "coldfire"
            | "coldfirepit"
            | "nightlight"
            | "starstaff_light"
            | "stafflight"
            | "staffcoldlight"
            | "sporecloud"
            | "eyeturret"
            | "shadowmeteor"
            | "groundpoundring_fx"
    )
}

fn is_solid_obstacle_prefab(prefab: &str) -> bool {
    is_pillar_prefab(prefab)
        || prefab.starts_with("evergreen")
        || prefab.starts_with("deciduoustree")
        || prefab.starts_with("twiggytree")
        || prefab.starts_with("rock")
        || prefab.starts_with("wall_")
        || prefab.starts_with("statue")
}

fn is_client_attack_anim(anim: &str) -> bool {
    anim.starts_with("atk")
        || anim.starts_with("jump_atk")
        || anim == "gore"
        || anim == "bite"
        || anim == "leap_attack"
}

fn client_can_build(builder: &Table, recipe_name: &str) -> bool {
    builder
        .get::<mlua::Function>("CanBuild")
        .ok()
        .and_then(|f| f.call::<bool>((builder.clone(), recipe_name)).ok())
        .unwrap_or(false)
}

/// Projects authoritative `dst_sim::Simulation` state into a strict zero-cheat [`ZeroCheatView`]
/// for `player_guid`.
///
/// # Anti-Cheat Guarantees
/// - Only reads Wilson's own replicated state (position, velocity, vitals, equipment, inventory,
///   craftability, own animation, own light exposure).
/// - Excludes `Entity:Hide()` (`!rec.visible`), `INLIMBO`, and `CLASSIFIED` entities before any
///   actor record or POI is produced (`F-004`).
/// - Every nearby entity is filtered through [`ZeroCheatView::can_see_point`] (`CanEntitySeeTarget`
///   darkness/vision formula) and truncated to [`DEFAULT_ENTITY_OBS_RANGE`] (`48.0u`).
/// - Reads `is_targeting_player` exclusively from `replica.combat:GetTarget()`, never falling back
///   to authoritative `components.combat.target` (`F-005`).
/// - **NEVER** reads mob `components.health`, combat cooldowns, internal StateGraph names/timers,
///   Brain state, or raw `sim.hydrated_entities()`.
/// - `revealed_tiles` and `witnessed_pois` are gated strictly by `st.map_explorer.is_tile_seeable`
///   and actual client entity visibility (`F-004`).
pub fn extract_zero_cheat_view(
    sim: &Simulation,
    player_guid: Guid,
) -> Result<ZeroCheatView, RlError> {
    extract_zero_cheat_view_with_memory(sim, player_guid, None)
}

/// Same as [`extract_zero_cheat_view`], optionally updating and merging a client-side
/// [`WitnessedPoiMemory`] of static POIs that Wilson actually saw inside vision range.
pub fn extract_zero_cheat_view_with_memory(
    sim: &Simulation,
    player_guid: Guid,
    mut poi_memory: Option<&mut WitnessedPoiMemory>,
) -> Result<ZeroCheatView, RlError> {
    let lua = sim.host().lua();
    let ents_tbl: Table = lua.globals().raw_get("Ents")?;
    let st = sim.host().state().borrow();

    let Some(p_rec) = st.entities.get(player_guid).filter(|r| r.valid) else {
        return Err(RlError::InvalidArg(format!(
            "player guid {} is invalid or removed",
            player_guid.0
        )));
    };

    let player_pos = st.entities.world_position(player_guid);
    let player_vel = p_rec
        .physics_body
        .map(|bh| st.physics.get_velocity(bh))
        .unwrap_or(Vec3::ZERO);
    let (p_anim, p_anim_frame) = match p_rec.anim_state.as_ref() {
        Some(a) => (
            st.anim_catalog
                .anim_name(a.current_anim_hash)
                .unwrap_or("")
                .to_owned(),
            a.get_current_animation_frame(&st.anim_catalog),
        ),
        None => (String::new(), 0),
    };

    let light_val = st.lights.get_light_at_point(player_pos);
    let in_light = st
        .lights
        .watcher(player_guid)
        .map(|w| w.in_light)
        .unwrap_or(light_val > 0.075);
    let on_road = st.roads.is_on_road(&st.map, player_pos.x, player_pos.z);
    let on_web = st.creep.on_creep(&st.map, player_pos.x, player_pos.z);

    let shard_kind = sim.world_summary().shard;
    let is_caves = matches!(shard_kind, ShardKind::Caves);
    let shard_name = match shard_kind {
        ShardKind::Caves => "caves",
        ShardKind::Surface | ShardKind::Arena => "surface",
    };

    let (day, phase, nightmare_phase, is_fullmoon) = lua
        .globals()
        .raw_get::<Table>("TheWorld")
        .ok()
        .and_then(|w| w.raw_get::<Table>("state").ok())
        .map(|ws| {
            let cycles = ws.raw_get::<u32>("cycles").unwrap_or(0);
            let ph = ws
                .raw_get::<String>("phase")
                .unwrap_or_else(|_| if is_caves { "night" } else { "day" }.to_owned());
            let nm = ws
                .raw_get::<String>("nightmarephase")
                .unwrap_or_else(|_| "calm".to_owned());
            let fm = ws.raw_get::<bool>("isfullmoon").unwrap_or(false);
            (cycles + 1, ph, nm, fm)
        })
        .unwrap_or_else(|| {
            (
                1,
                if is_caves { "night" } else { "day" }.to_owned(),
                "calm".to_owned(),
                false,
            )
        });

    let world_env = ClientWorldEnv {
        sim_t: st.clock.time() as f32,
        tick: st.clock.tick,
        day: day as f32,
        shard: shard_name.to_owned(),
        is_caves,
        phase,
        nightmare_phase,
        is_fullmoon,
    };

    let mut player = ClientPlayerSnap {
        guid: player_guid,
        x: player_pos.x,
        z: player_pos.z,
        vx: player_vel.x,
        vz: player_vel.z,
        rot_deg: p_rec.rotation_deg,
        in_light,
        light_val,
        on_road,
        on_web,
        anim: p_anim,
        anim_frame: p_anim_frame,
        moving: player_vel.length_sq_xz() > 0.04,
        ..ClientPlayerSnap::default()
    };

    // Player's own client-replicated vitals, tags, equipment, inventory, and craftability.
    let mut player_lua_inst: Option<Table> = None;
    if let Ok(inst) = ents_tbl.raw_get::<Table>(player_guid.0) {
        if let Ok(sg) = inst.raw_get::<Table>("sg") {
            if let Ok(has_st) = sg.get::<mlua::Function>("HasStateTag") {
                player.busy = has_st.call::<bool>((sg.clone(), "busy")).unwrap_or(false);
                player.attacking = has_st.call::<bool>((sg.clone(), "attack")).unwrap_or(false);
                if has_st.call::<bool>((sg.clone(), "moving")).unwrap_or(false) {
                    player.moving = true;
                }
            }
        }
        player.is_ghost = has_tag_fast(&st, &p_rec.tags, "playerghost");
        if has_tag_fast(&st, &p_rec.tags, "busy") {
            player.busy = true;
        }
        if has_tag_fast(&st, &p_rec.tags, "attack") {
            player.attacking = true;
        }

        if let Ok(cmps) = inst.raw_get::<Table>("components") {
            if let Ok(hp) = cmps.raw_get::<Table>("health") {
                player.hp = hp.get::<f64>("currenthealth").unwrap_or(150.0) as f32;
                player.hp_max = hp.get::<f64>("maxhealth").unwrap_or(150.0) as f32;
                player.alive = player.hp > 0.0 && !player.is_ghost;
            }
            if let Ok(hun) = cmps.raw_get::<Table>("hunger") {
                player.hunger = hun.get::<f64>("current").unwrap_or(150.0) as f32;
            }
            if let Ok(san) = cmps.raw_get::<Table>("sanity") {
                player.sanity = san.get::<f64>("current").unwrap_or(200.0) as f32;
                player.sanity_max = san.get::<f64>("max").unwrap_or(200.0) as f32;
            }
            if let Ok(moist) = cmps.raw_get::<Table>("moisture") {
                let m = moist.get::<f64>("moisture").unwrap_or(0.0);
                let mm = moist.get::<f64>("maxmoisture").unwrap_or(100.0);
                if mm > 0.0 {
                    player.wet_pct = (m / mm).clamp(0.0, 1.0) as f32;
                }
            }
            if let Ok(inv) = cmps.raw_get::<Table>("inventory") {
                let mut inv_snap = ClientInventorySnap::default();
                let mut occupied_slots = 0u32;

                if let Ok(eq) = inv.raw_get::<Table>("equipslots") {
                    for slot_key in ["hands", "head", "body"] {
                        if let Ok(item) = eq.raw_get::<Table>(slot_key) {
                            let pf = item.raw_get::<String>("prefab").unwrap_or_default();
                            let pct = read_item_percent(&item);
                            match slot_key {
                                "hands" => {
                                    player.hands = Some(pf.clone());
                                    player.hands_pct = pct;
                                    if pf == "lantern" {
                                        inv_snap.has_lantern_carried = true;
                                        inv_snap.lantern_pct = inv_snap.lantern_pct.max(pct);
                                    } else if pf == "hambat" {
                                        inv_snap.hambat_pct = inv_snap.hambat_pct.max(pct);
                                    }
                                }
                                "head" => {
                                    player.head = Some(pf.clone());
                                    player.head_pct = pct;
                                }
                                "body" => {
                                    player.body = Some(pf.clone());
                                    player.body_pct = pct;
                                }
                                _ => {}
                            }
                        }
                    }
                }

                if let Ok(items) = inv.raw_get::<Table>("itemslots") {
                    for slot in 1u8..=15 {
                        if let Ok(item) = items.raw_get::<Table>(slot) {
                            occupied_slots += 1;
                            let pf = item.raw_get::<String>("prefab").unwrap_or_default();
                            let count = read_stack_size(&item);
                            let pct = read_item_percent(&item);
                            let iguid = item.raw_get::<u32>("GUID").unwrap_or(0);
                            match pf.as_str() {
                                "hambat" => {
                                    inv_snap.hambat_cnt += count;
                                    inv_snap.hambat_pct = inv_snap.hambat_pct.max(pct);
                                }
                                "spear" => inv_snap.spear_cnt += count,
                                "axe" => inv_snap.axe_cnt += count,
                                "pickaxe" => inv_snap.pickaxe_cnt += count,
                                "footballhat" | "ruinshat" | "wathgrithrhat" => {
                                    inv_snap.hat_cnt += count;
                                }
                                "armorwood" | "armorruins" | "armormarble" => {
                                    inv_snap.armorwood_cnt += count;
                                }
                                "lantern" => {
                                    inv_snap.has_lantern_carried = true;
                                    inv_snap.lantern_pct = inv_snap.lantern_pct.max(pct);
                                }
                                "torch" => inv_snap.torch_cnt += count,
                                "wormlight" | "wormlight_lesser" => inv_snap.glow_cnt += count,
                                "lightbulb" => inv_snap.bulb_cnt += count,
                                "blue_cap" | "blue_cap_cooked" | "pierogi" | "healingsalve"
                                | "spidergland" | "bandage" | "butter" | "butterflywings" => {
                                    inv_snap.quick_heal_cnt += count;
                                }
                                "meat" | "cookedmeat" | "meat_dried" | "bonestew" | "meatballs" => {
                                    inv_snap.meat_heal_cnt += count;
                                }
                                "panflute" => {
                                    inv_snap.panflute_uses += ((pct * 10.0).round() as u32).max(1);
                                }
                                "cutgrass" => inv_snap.grass_cnt += count,
                                "twigs" => inv_snap.twigs_cnt += count,
                                "pigskin" => inv_snap.skin_cnt += count,
                                _ => {}
                            }
                            if iguid > 0 {
                                inv_snap.items.push(ClientInvItem {
                                    guid: Some(iguid),
                                    prefab: pf,
                                    count,
                                    pct,
                                });
                            }
                        }
                    }
                }
                inv_snap.free_slots = 15u32.saturating_sub(occupied_slots);
                player.inv = inv_snap;
            }
            if let Ok(builder) = cmps.raw_get::<Table>("builder") {
                player.craft = ClientCraftSnap {
                    torch: client_can_build(&builder, "torch"),
                    hat: client_can_build(&builder, "footballhat"),
                    armorwood: client_can_build(&builder, "armorwood"),
                    armorgrass: client_can_build(&builder, "armorgrass"),
                    hambat: client_can_build(&builder, "hambat"),
                    spear: client_can_build(&builder, "spear"),
                    axe: client_can_build(&builder, "axe"),
                    pickaxe: client_can_build(&builder, "pickaxe"),
                };
            }
        }
        player_lua_inst = Some(inst);
    }

    // Also include own attached light radius in player.vis_radius (e.g. equipped lantern/torch!).
    for em in st.lights.emitters() {
        if !em.enabled {
            continue;
        }
        let attached_to_player = st
            .entities
            .get(em.guid)
            .is_some_and(|r| r.guid == player_guid || r.parent == Some(player_guid));
        if attached_to_player {
            player.vis_radius = player.vis_radius.max(em.calculated_radius());
        }
    }

    // Collect client-visible replicated entities within DEFAULT_ENTITY_OBS_RANGE preserving the
    // exact `SpatialHash::find_entities(px, 0, pz, range)` `(d2_f32, bucket_seq)` traversal order
    // (`F-100`, with deterministic GUID fallback for any non-spatial entity).
    // F-004: Strictly require network replication (`r.has_network`) and exclude hidden (`!r.visible`),
    // limbo (`r.in_limbo` / `INLIMBO`), and `CLASSIFIED` server-only records.
    let mut spatial_guids = Vec::new();
    st.spatial.find_entities(
        Vec3::new(player_pos.x, 0.0, player_pos.z),
        DEFAULT_ENTITY_OBS_RANGE + 16.0,
        &Default::default(),
        &mut spatial_guids,
    );
    let spatial_rank: std::collections::HashMap<Guid, usize> = spatial_guids
        .into_iter()
        .enumerate()
        .map(|(idx, g)| (g, idx))
        .collect();

    let range_sq = DEFAULT_ENTITY_OBS_RANGE * DEFAULT_ENTITY_OBS_RANGE;
    let mut guids: Vec<Guid> = st
        .entities
        .iter_valid()
        .filter(|r| {
            r.guid != player_guid
                && r.valid
                && r.has_network
                && r.visible
                && !r.in_limbo
                && r.has_transform
                && r.parent.is_none()
                && !has_tag_fast(&st, &r.tags, "INLIMBO")
                && !has_tag_fast(&st, &r.tags, "CLASSIFIED")
                && !matches!(
                    r.prefab.as_str(),
                    "world" | "forest" | "cave" | "forest_network" | "cave_network" | "shard_network"
                )
        })
        .map(|r| r.guid)
        .collect();
    guids.sort_unstable_by_key(|g| (spatial_rank.get(g).copied().unwrap_or(usize::MAX), g.0));

    let mut mobs = Vec::new();
    let mut hazards = Vec::new();
    let mut loot = Vec::new();
    let mut pillars = Vec::new();
    let mut shadows = Vec::new();
    let mut tentacles = Vec::new();
    let mut local_obstacles = Vec::new();
    let mut witnessed_poi_set: BTreeSet<(u16, u16, String)> = BTreeSet::new();

    // F-111, F-113 & F-115: Track own-GUID emitted light radii separately from co-located
    // child-emitter inheritance (restricted strictly to verified light-owner prefabs whose child
    // emitter sits within `<= 0.5u` AND genuinely illuminates the parent above the `0.01`
    // visibility threshold, e.g. `lanternlight`/`torchfire`/`firefx_light`). Visibility itself is
    // ALWAYS governed strictly by `ZeroCheatView::can_see_point(&st.lights, player_pos, pos)`.
    let mut own_light_radius: std::collections::HashMap<Guid, f32> =
        std::collections::HashMap::new();
    let mut owner_child_light_radius: std::collections::HashMap<Guid, f32> =
        std::collections::HashMap::new();
    for em in st.lights.emitters() {
        if !em.enabled {
            continue;
        }
        let r = em.calculated_radius();
        if r <= 0.0 {
            continue;
        }
        if em.luminance_at_dist(0.0) > 0.01 {
            own_light_radius
                .entry(em.guid)
                .and_modify(|cur| *cur = cur.max(r))
                .or_insert(r);
        }
        if let Some(parent_guid) = st.entities.get(em.guid).and_then(|rec| rec.parent) {
            if let Some(parent_rec) = st.entities.get(parent_guid) {
                if is_verified_light_owner_prefab(&parent_rec.prefab) {
                    let child_pos = st.entities.world_position(em.guid);
                    let parent_pos = st.entities.world_position(parent_guid);
                    let d_xz = child_pos.dist_sq_xz(parent_pos).sqrt();
                    if child_pos.dist_sq(parent_pos) <= 0.25 && em.luminance_at_dist(d_xz) > 0.01 {
                        owner_child_light_radius
                            .entry(parent_guid)
                            .and_modify(|cur| *cur = cur.max(r))
                            .or_insert(r);
                    }
                }
            }
        }
    }

    for g in guids {
        let Some(rec) = st.entities.get(g) else {
            continue;
        };
        let pos = st.entities.world_position(g);

        // F-004: Distance and darkness visibility MUST gate ALL actor records AND witnessed POIs.
        if pos.dist_sq_xz(player_pos) > range_sq {
            continue;
        }

        // Strict CanEntitySeeTarget darkness/vision check — NO calculated_radius bypass (`F-113`)!
        // Any genuinely lit entity (own emitter or co-located child light) illuminates `pos`
        // directly in `st.lights` (`get_light_at_point(pos) > 0.01`).
        let visible = ZeroCheatView::can_see_point(&st.lights, player_pos, pos);
        if !visible {
            continue;
        }
        let own_r = own_light_radius.get(&g).copied().unwrap_or(0.0);
        let light_radius = own_r.max(owner_child_light_radius.get(&g).copied().unwrap_or(0.0));

        let prefab = rec.prefab.clone();
        let vel = rec
            .physics_body
            .map(|bh| st.physics.get_velocity(bh))
            .unwrap_or(Vec3::ZERO);
        let phys_radius = rec
            .physics_body
            .map(|bh| st.physics.get_radius(bh))
            .unwrap_or(0.5);
        let (anim, anim_frame) = match rec.anim_state.as_ref() {
            Some(a) => (
                st.anim_catalog
                    .anim_name(a.current_anim_hash)
                    .unwrap_or("")
                    .to_owned(),
                a.get_current_animation_frame(&st.anim_catalog),
            ),
            None => (String::new(), 0),
        };

        // Solid obstacles contribute to local 16-ray clearance.
        if is_solid_obstacle_prefab(&prefab)
            || has_tag_fast(&st, &rec.tags, "blocker")
            || has_tag_fast(&st, &rec.tags, "wall")
        {
            local_obstacles.push(LocalObstacle {
                x: pos.x,
                z: pos.z,
                radius: phys_radius.max(0.5),
            });
        }

        // Public network tags only (ZERO mob HP / cooldown / internal SG reads!).
        let is_hostile = has_tag_fast(&st, &rec.tags, "hostile")
            || has_tag_fast(&st, &rec.tags, "monster")
            || has_tag_fast(&st, &rec.tags, "epic");
        let is_dead = has_tag_fast(&st, &rec.tags, "isdead") || anim == "death";
        let is_attacking = has_tag_fast(&st, &rec.tags, "attack") || is_client_attack_anim(&anim);
        let is_burning = has_tag_fast(&st, &rec.tags, "fire");
        let is_sleeping = has_tag_fast(&st, &rec.tags, "sleeping");
        let has_combat = has_tag_fast(&st, &rec.tags, "_combat");
        let is_inv_item = has_tag_fast(&st, &rec.tags, "_inventoryitem");

        // F-005: Client-replicated combat target ONLY (`replica.combat:GetTarget() == ThePlayer`).
        // Uses `Table::get` (invoking `replica_mt.__index`) and NEVER consults authoritative
        // `components.combat.target` when replica is absent or nil.
        let is_targeting_player = if let (Some(p_inst), Ok(ent_inst)) =
            (player_lua_inst.as_ref(), ents_tbl.raw_get::<Table>(g.0))
        {
            ent_inst
                .raw_get::<Table>("replica")
                .ok()
                .and_then(|rep| rep.get::<Table>("combat").ok())
                .and_then(|rc| {
                    rc.get::<mlua::Function>("GetTarget")
                        .ok()
                        .and_then(|f| f.call::<mlua::Value>(rc.clone()).ok())
                })
                .and_then(|v| match v {
                    mlua::Value::Table(t) => t.raw_get::<u32>("GUID").ok(),
                    _ => None,
                })
                .is_some_and(|tguid| tguid == p_inst.raw_get::<u32>("GUID").unwrap_or(0))
        } else {
            false
        };

        // F-004: Record client-witnessed POI ONLY for currently visible entities standing on a
        // seeable tile. Static non-mobile POIs are optionally persisted in `WitnessedPoiMemory`.
        if !prefab.is_empty() {
            let (tx, ty) = st.map.point_to_tile_xy(pos.x, pos.z);
            if st.map_explorer.is_tile_seeable(tx, ty) {
                let tx_u16 = tx as u16;
                let ty_u16 = ty as u16;
                witnessed_poi_set.insert((tx_u16, ty_u16, prefab.clone()));
                let is_mobile_actor = has_combat
                    || is_known_mob_prefab(&prefab)
                    || is_shadow_prefab(&prefab)
                    || is_tentacle_prefab(&prefab);
                if !is_mobile_actor {
                    if let Some(mem) = poi_memory.as_deref_mut() {
                        mem.record(tx_u16, ty_u16, prefab.clone());
                    }
                }
            }
        }

        // F-014: Preserve canonical client-observable tags including `noattack`, `invisible`,
        // `hiding`, `shell`, `sleeping`, and variant flags, and enforce `!noattack && !invisible`
        // when deriving `can_attack` (matching `combat_lua_runtime.lua:2191-2195`).
        let has_noattack = has_tag_fast(&st, &rec.tags, "noattack");
        let has_invisible = has_tag_fast(&st, &rec.tags, "invisible");
        let mut public_tags = Vec::new();
        for t in [
            "hostile",
            "monster",
            "epic",
            "shadowcreature",
            "pillar",
            "workable",
            "noattack",
            "invisible",
            "hiding",
            "shell",
            "sleeping",
            "scarytoprey",
            "vampire_bunny",
            "nightmare",
            "werepig",
            "beardlord",
            "charged",
            "electricdamageimmune",
            "phase2",
            "p2",
        ] {
            if has_tag_fast(&st, &rec.tags, t) {
                public_tags.push(t.to_owned());
            }
        }

        let make_entity_snap = || ClientEntitySnap {
            guid: g,
            prefab: prefab.clone(),
            x: pos.x,
            y: pos.y,
            z: pos.z,
            vx: vel.x,
            vz: vel.z,
            rot_rad: rec.rotation_deg.to_radians(),
            phys_radius,
            anim: anim.clone(),
            anim_frame,
            tags: public_tags.clone(),
            light_radius,
            is_hostile,
            is_targeting_player,
            is_attacking,
            is_burning,
            is_sleeping,
            is_dead,
            can_see: visible,
            can_attack: !is_dead
                && !has_noattack
                && !has_invisible
                && (has_combat || is_hostile || is_known_mob_prefab(&prefab)),
        };

        if is_pillar_prefab(&prefab) {
            pillars.push(make_entity_snap());
        } else if is_shadow_prefab(&prefab) {
            let snap = make_entity_snap();
            shadows.push(snap.clone());
            mobs.push(snap);
        } else if is_tentacle_prefab(&prefab) {
            let snap = make_entity_snap();
            tentacles.push(snap.clone());
            mobs.push(snap);
        } else if is_known_mob_prefab(&prefab) || (is_hostile && has_combat) {
            mobs.push(make_entity_snap());
        } else if is_light_or_hazard_prefab(&prefab)
            || light_radius > 0.5
            || (is_verified_light_owner_prefab(&prefab) && light_radius > 0.0)
        {
            let hazard_radius = if light_radius > 0.0 || is_verified_light_owner_prefab(&prefab) {
                // F-111: Preserve actual emitted light radius (`0.0` when emitter is disabled or
                // absent) instead of falling back to `phys_radius.max(1.0)`, preventing unlit
                // elevated lanterns from injecting phantom illumination into AG/Combat Lua frames.
                light_radius
            } else {
                phys_radius.max(1.0)
            };
            hazards.push(ClientHazardSnap {
                guid: g,
                prefab: prefab.clone(),
                x: pos.x,
                y: pos.y,
                z: pos.z,
                vx: vel.x,
                vz: vel.z,
                radius: hazard_radius,
                is_damaging: matches!(prefab.as_str(), "sporecloud" | "shadowmeteor" | "groundpoundring_fx"),
                is_light_source: light_radius > 0.0,
                is_active_or_landed: pos.y <= 0.5,
                is_interactable: is_inv_item || matches!(prefab.as_str(), "lantern" | "torch"),
                is_destructible: false,
                can_see: visible,
            });
            if is_inv_item {
                let stack_size = ents_tbl
                    .raw_get::<Table>(g.0)
                    .ok()
                    .map(|t| read_stack_size(&t))
                    .unwrap_or(1);
                loot.push(ClientLootSnap {
                    guid: g,
                    prefab,
                    x: pos.x,
                    y: pos.y,
                    z: pos.z,
                    stack_size,
                    can_see: visible,
                });
            }
        } else if is_inv_item {
            let stack_size = ents_tbl
                .raw_get::<Table>(g.0)
                .ok()
                .map(|t| read_stack_size(&t))
                .unwrap_or(1);
            loot.push(ClientLootSnap {
                guid: g,
                prefab,
                x: pos.x,
                y: pos.y,
                z: pos.z,
                stack_size,
                can_see: visible,
            });
        }
    }

    // Fog-gated MapExplorer revealed tiles (ZERO unrevealed leakage, ZERO raw hydrated_entities,
    // ZERO out-of-vision live positions — `F-004`).
    let (revealed_tiles, _) = ZeroCheatView::collect_fog_gated_map_state(
        &st.map,
        &st.roads,
        &st.map_explorer,
        &[],
    );
    if let Some(mem) = poi_memory.as_deref() {
        for &(tx, ty, ref pf) in &mem.static_pois {
            if st.map_explorer.is_tile_seeable(i32::from(tx), i32::from(ty)) {
                witnessed_poi_set.insert((tx, ty, pf.clone()));
            }
        }
    }
    let witnessed_pois: Vec<ClientWitnessedPoi> = witnessed_poi_set
        .into_iter()
        .map(|(tx, ty, prefab)| ClientWitnessedPoi { tx, ty, prefab })
        .collect();

    let clr16 = ZeroCheatView::compute_clr16(&st.map, player_pos.x, player_pos.z, &local_obstacles);
    let clr8 = ZeroCheatView::clr8_from_clr16(&clr16);

    Ok(ZeroCheatView {
        world: world_env,
        player,
        clr16,
        clr8,
        mobs,
        hazards,
        loot,
        pillars,
        shadows,
        tentacles,
        revealed_tiles,
        witnessed_pois,
    })
}

/// Converts a client-originated [`ClientRpc`] into an authoritative [`dst_sim::SimRpc`],
/// enforcing DST's `64.0u` client click clamp relative to `player_pos`.
pub fn client_rpc_to_sim_rpc(rpc: &ClientRpc, player_pos: Vec3) -> SimRpc {
    match rpc {
        ClientRpc::DirectWalking { dx, dz } => SimRpc::DirectWalking { dx: *dx, dz: *dz },
        ClientRpc::StopWalking | ClientRpc::StopControl { .. } => SimRpc::StopWalking,
        ClientRpc::LeftClick {
            action,
            x,
            z,
            target,
            ..
        } => {
            let (cx, cz) = clamp_click_to_range(player_pos.x, player_pos.z, *x, *z);
            SimRpc::LeftClick {
                action_name: action.clone(),
                x: cx,
                z: cz,
                target: *target,
            }
        }
        ClientRpc::RightClick {
            action,
            x,
            z,
            target,
            ..
        } => {
            let (cx, cz) = clamp_click_to_range(player_pos.x, player_pos.z, *x, *z);
            SimRpc::RightClick {
                action_name: action.clone(),
                x: cx,
                z: cz,
                target: *target,
            }
        }
        ClientRpc::AttackButton { target, force, .. } => SimRpc::AttackButton {
            target: *target,
            force: *force,
        },
        ClientRpc::UseItemFromInvTile {
            action,
            item_prefab,
            item_guid,
        } => {
            if let Some(ig) = *item_guid {
                SimRpc::UseItemFromInvTile {
                    action_name: action.clone(),
                    item: ig,
                }
            } else {
                SimRpc::EvalLua(format!(
                    "if ThePlayer and ThePlayer.components and ThePlayer.components.inventory then \
                     local inv = ThePlayer.components.inventory; \
                     local item = inv:FindItem(function(it) return it.prefab == {:?} end); \
                     local act = ACTIONS and ACTIONS[{:?}]; \
                     if item and act then \
                       if act == ACTIONS.EQUIP then inv:Equip(item) \
                       elseif act == ACTIONS.UNEQUIP then inv:Unequip(item.components.equippable and item.components.equippable.equipslot or EQUIPSLOTS.HANDS) \
                       elseif ThePlayer.components.locomotor then ThePlayer.components.locomotor:PushAction(BufferedAction(ThePlayer, nil, act, item), true) end \
                     end end",
                    item_prefab, action
                ))
            }
        }
        ClientRpc::DropItemFromInvTile {
            item_prefab,
            item_guid,
            single,
        } => {
            if let Some(ig) = *item_guid {
                SimRpc::DropItemFromInvTile {
                    item: ig,
                    single: *single,
                }
            } else {
                let whole_stack = !single;
                SimRpc::EvalLua(format!(
                    "if ThePlayer and ThePlayer.components and ThePlayer.components.inventory then \
                     local inv = ThePlayer.components.inventory; \
                     local item = inv:FindItem(function(it) return it.prefab == {:?} end); \
                     if not item then \
                       for _, eq in pairs(inv.equipslots) do if eq and eq.prefab == {:?} then item = eq; break end end \
                     end; \
                     if item then inv:DropItem(item, {whole_stack}) end end",
                    item_prefab, item_prefab
                ))
            }
        }
        ClientRpc::EquipActiveItem => SimRpc::EvalLua(
            "if ThePlayer and ThePlayer.components and ThePlayer.components.inventory then \
             local inv = ThePlayer.components.inventory; \
             if inv.activeitem then inv:Equip(inv.activeitem) end end"
                .to_owned(),
        ),
        ClientRpc::ReturnActiveItem => SimRpc::EvalLua(
            "if ThePlayer and ThePlayer.components and ThePlayer.components.inventory then \
             ThePlayer.components.inventory:ReturnActiveItem() end"
                .to_owned(),
        ),
        ClientRpc::MakeRecipeFromMenu { recipe } => SimRpc::MakeRecipeFromMenu {
            recipe_name: recipe.clone(),
        },
        ClientRpc::ControllerUseItemOnSelfFromInvTile {
            action,
            item_prefab,
        } => SimRpc::EvalLua(format!(
            "if ThePlayer and ThePlayer.components and ThePlayer.components.inventory then \
             local inv = ThePlayer.components.inventory; \
             local item = inv:FindItem(function(it) return it.prefab == {:?} end); \
             local act = ACTIONS and ACTIONS[{:?}]; \
             if item and act then \
               if act == ACTIONS.EQUIP then inv:Equip(item) \
               elseif ThePlayer.components.locomotor then ThePlayer.components.locomotor:PushAction(BufferedAction(ThePlayer, nil, act, item), true) end \
             end end",
            item_prefab, action
        )),
        ClientRpc::ControllerUseItemOnItemFromInvTile {
            action,
            item_prefab,
            active_prefab,
        } => SimRpc::EvalLua(format!(
            "if ThePlayer and ThePlayer.components and ThePlayer.components.inventory then \
             local inv = ThePlayer.components.inventory; \
             local tgt = inv:FindItem(function(it) return it.prefab == {:?} end); \
             if not tgt then for _, eq in pairs(inv.equipslots) do if eq and eq.prefab == {:?} then tgt = eq; break end end end; \
             local act_item = inv:FindItem(function(it) return it.prefab == {:?} end); \
             local act = ACTIONS and ACTIONS[{:?}]; \
             if tgt and act_item and act and ThePlayer.components.locomotor then \
               ThePlayer.components.locomotor:PushAction(BufferedAction(ThePlayer, tgt, act, act_item), true) \
             end end",
            item_prefab, item_prefab, active_prefab, action
        )),
        ClientRpc::ControllerUseItemOnSceneFromInvTile {
            action,
            item_prefab,
            target,
        } => {
            let tguid = target.map(|g| g.0).unwrap_or(0);
            SimRpc::EvalLua(format!(
                "if ThePlayer and ThePlayer.components and ThePlayer.components.inventory then \
                 local inv = ThePlayer.components.inventory; \
                 local item = inv:FindItem(function(it) return it.prefab == {:?} end); \
                 local tgt = ({tguid} > 0) and Ents[{tguid}] or nil; \
                 local act = ACTIONS and ACTIONS[{:?}]; \
                 if item and act and ThePlayer.components.locomotor then \
                   ThePlayer.components.locomotor:PushAction(BufferedAction(ThePlayer, tgt, act, item), true) \
                 end end",
                item_prefab, action
            ))
        }
        ClientRpc::SetMovementPredictionEnabled { .. } => SimRpc::EvalLua(String::new()),
    }
}

/// Immediately dispatches a due [`ClientRpc`] onto `sim` for its active `player_guid`.
pub fn dispatch_client_rpc(sim: &mut Simulation, rpc: &ClientRpc) -> Result<(), RlError> {
    let player_pos = sim
        .player_guid()
        .map(|pg| sim.host().state().borrow().entities.world_position(pg))
        .unwrap_or(Vec3::ZERO);
    let sim_rpc = client_rpc_to_sim_rpc(rpc, player_pos);
    sim.dispatch_rpc_now(&sim_rpc)
        .map_err(|e| RlError::Sim(e.to_string()))
}

/// Drives an authoritative `dst_sim::Simulation` with unmodified `dst-mcp` `combat_lua_runtime.lua`
/// through strict [`ZeroCheatView`] observation, [`ObsDelayRing`], and Lag-Comp-OFF FIFO
/// [`RpcDelayQueue`] delivery.
pub fn run_combat_sim_trial(
    sim: &mut Simulation,
    player_guid: Guid,
    policy: &CombatLuaPolicy,
    latency: LatencyConfig,
    seed: u64,
    steps: u32,
    ticks_per_step: u64,
) -> Result<SimTrialSummary, RlError> {
    sim.set_player_guid(Some(player_guid));
    policy.reset()?;

    let ticks_per_step = ticks_per_step.max(1);
    let mut rpc_queue = RpcDelayQueue::new(latency, seed);
    let mut obs_ring = ObsDelayRing::new(latency.obs_delay_ticks);

    let init_view = extract_zero_cheat_view(sim, player_guid)?;
    let player_start_hp = init_view.player.hp;
    let player_start_pos = [init_view.player.x, init_view.player.z];
    let visible_mobs_start = init_view.mobs.len();
    obs_ring.push(sim.tick(), init_view.clone());
    let mut latest_live_view = init_view;

    let mut rpcs_enqueued = 0usize;
    let mut rpcs_delivered = 0usize;
    let mut steps_run = 0u32;
    let mut ticks_run = 0u64;
    let mut lat_sum = 0.0f64;
    let mut recent_rpcs: Vec<JsonValue> = Vec::new();
    let mut due_buf = Vec::new();

    for _ in 0..steps {
        if !latest_live_view.player.alive || latest_live_view.player.is_ghost {
            break;
        }
        let cur_tick = sim.tick();
        let obs = obs_ring
            .read_at(cur_tick)
            .cloned()
            .unwrap_or_else(|| latest_live_view.clone());
        let dec = policy.step_frame(&obs, &recent_rpcs)?;
        lat_sum += dec.latency_ms;
        steps_run += 1;

        // F-014: Preserve policy-selected `target_id`/`loot_target_id` verified against `obs`.
        let rpc_batch = try_translate_combat_action(
            dec.move_dir,
            dec.verb,
            dec.target_id.as_deref(),
            dec.loot_target_id.as_deref(),
            &obs,
        )?;
        recent_rpcs.clear();
        for rpc in rpc_batch {
            let _dt = rpc_queue.enqueue(cur_tick, rpc.clone());
            recent_rpcs.push(rpc.to_trace_json(obs.world.sim_t));
            rpcs_enqueued += 1;
        }

        for _ in 0..ticks_per_step {
            let t = sim.tick();
            due_buf.clear();
            rpc_queue.drain_due(t, &mut due_buf);
            for queued in due_buf.drain(..) {
                dispatch_client_rpc(sim, &queued.rpc)?;
                rpcs_delivered += 1;
            }
            sim.step_tick().map_err(|e| RlError::Sim(e.to_string()))?;
            ticks_run += 1;
            // F-009: Timestamp and record snapshots on EVERY simulation tick.
            latest_live_view = extract_zero_cheat_view(sim, player_guid)?;
            obs_ring.push(sim.tick(), latest_live_view.clone());
        }
    }

    let end_view = extract_zero_cheat_view(sim, player_guid)?;
    let replay_path = sim.config().record_replay.clone();
    sim.finish_replay().map_err(|e| RlError::Sim(e.to_string()))?;

    Ok(SimTrialSummary {
        policy_schema: policy.info().schema_version.clone(),
        steps_run,
        ticks_run,
        rpcs_enqueued,
        rpcs_delivered,
        player_start_hp,
        player_end_hp: end_view.player.hp,
        player_start_pos,
        player_end_pos: [end_view.player.x, end_view.player.z],
        player_alive: end_view.player.alive && !end_view.player.is_ghost,
        visible_mobs_start,
        visible_mobs_end: end_view.mobs.len(),
        overlap_threat_steps: 0,
        mean_policy_ms: if steps_run > 0 {
            lat_sum / f64::from(steps_run)
        } else {
            0.0
        },
        replay_path,
    })
}

/// Drives an authoritative Caves/Ruins `dst_sim::Simulation` with unmodified `dst-mcp`
/// `ag_lua_runtime.lua` through strict [`ZeroCheatView`], [`ObsDelayRing`], and Lag-Comp-OFF FIFO
/// [`RpcDelayQueue`] delivery.
pub fn run_ag_sim_trial(
    sim: &mut Simulation,
    player_guid: Guid,
    policy: &AgLuaPolicy,
    latency: LatencyConfig,
    seed: u64,
    steps: u32,
    ticks_per_step: u64,
) -> Result<SimTrialSummary, RlError> {
    sim.set_player_guid(Some(player_guid));
    policy.reset()?;

    let ticks_per_step = ticks_per_step.max(1);
    let mut rpc_queue = RpcDelayQueue::new(latency, seed);
    let mut obs_ring = ObsDelayRing::new(latency.obs_delay_ticks);

    let init_view = extract_zero_cheat_view(sim, player_guid)?;
    let player_start_hp = init_view.player.hp;
    let player_start_pos = [init_view.player.x, init_view.player.z];
    let visible_mobs_start = init_view.mobs.len();
    obs_ring.push(sim.tick(), init_view.clone());
    let mut latest_live_view = init_view;

    let mut rpcs_enqueued = 0usize;
    let mut rpcs_delivered = 0usize;
    let mut steps_run = 0u32;
    let mut ticks_run = 0u64;
    let mut overlap_threat_steps = 0u32;
    let mut lat_sum = 0.0f64;
    let mut recent_rpcs: Vec<JsonValue> = Vec::new();
    let mut due_buf = Vec::new();

    for _ in 0..steps {
        if !latest_live_view.player.alive || latest_live_view.player.is_ghost {
            break;
        }
        let cur_tick = sim.tick();
        let obs = obs_ring
            .read_at(cur_tick)
            .cloned()
            .unwrap_or_else(|| latest_live_view.clone());
        if AgLuaPolicy::check_overlap_threat(&obs) {
            overlap_threat_steps += 1;
        }
        let dec = policy.step_frame(&obs, &recent_rpcs)?;
        lat_sum += dec.latency_ms;
        steps_run += 1;

        let mut rpc_batch = try_translate_ag_action(dec.move_dir, dec.verb, &obs)?;
        // #79: Do not send a cancelling `DirectWalking` while Wilson is still inside his pre-hit
        // swing window (`atk_pre` or `atk` frame < 8), matching `ag_host.lua` attack-hold semantics.
        let in_pre_hit_swing = obs.player.attacking
            && dec.verb == 0
            && (obs.player.anim == "atk_pre"
                || (obs.player.anim == "atk" && obs.player.anim_frame < 8));
        if in_pre_hit_swing {
            rpc_batch.retain(|rpc| !matches!(rpc, ClientRpc::DirectWalking { .. }));
        }
        recent_rpcs.clear();
        for rpc in rpc_batch {
            let _dt = rpc_queue.enqueue(cur_tick, rpc.clone());
            recent_rpcs.push(rpc.to_trace_json(obs.world.sim_t));
            rpcs_enqueued += 1;
        }

        for _ in 0..ticks_per_step {
            let t = sim.tick();
            due_buf.clear();
            rpc_queue.drain_due(t, &mut due_buf);
            for queued in due_buf.drain(..) {
                dispatch_client_rpc(sim, &queued.rpc)?;
                rpcs_delivered += 1;
            }
            sim.step_tick().map_err(|e| RlError::Sim(e.to_string()))?;
            ticks_run += 1;
            // F-009: Timestamp and record snapshots on EVERY simulation tick.
            latest_live_view = extract_zero_cheat_view(sim, player_guid)?;
            obs_ring.push(sim.tick(), latest_live_view.clone());
        }
    }

    let end_view = extract_zero_cheat_view(sim, player_guid)?;
    let replay_path = sim.config().record_replay.clone();
    sim.finish_replay().map_err(|e| RlError::Sim(e.to_string()))?;

    Ok(SimTrialSummary {
        policy_schema: policy.info().schema_version.clone(),
        steps_run,
        ticks_run,
        rpcs_enqueued,
        rpcs_delivered,
        player_start_hp,
        player_end_hp: end_view.player.hp,
        player_start_pos,
        player_end_pos: [end_view.player.x, end_view.player.z],
        player_alive: end_view.player.alive && !end_view.player.is_ghost,
        visible_mobs_start,
        visible_mobs_end: end_view.mobs.len(),
        overlap_threat_steps,
        mean_policy_ms: if steps_run > 0 {
            lat_sum / f64::from(steps_run)
        } else {
            0.0
        },
        replay_path,
    })
}

/// Drives Wilson through a real `dst_sim::Simulation` Overworld or Caves shard using strictly
/// fog-gated [`MapOracle`] frontier predictions (`LuaMobileUNetOracle` / `HttpMapUNetOracle` /
/// `HeuristicFrontierOracle`), steering solely via [`ClientRpc::DirectWalking`] through the
/// Lag-Comp-OFF [`RpcDelayQueue`] and letting DST's native `locomotor` + `MapExplorer` reveal fog.
#[allow(clippy::too_many_arguments)]
pub fn run_mapunet_sim_trial(
    sim: &mut Simulation,
    player_guid: Guid,
    oracle: &mut dyn MapOracle,
    target: &str,
    latency: LatencyConfig,
    seed: u64,
    steps: u32,
    ticks_per_step: u64,
    replan_every_steps: u32,
) -> Result<MapUNetSimSummary, RlError> {
    sim.set_player_guid(Some(player_guid));
    let ticks_per_step = ticks_per_step.max(1);
    let replan_every = replan_every_steps.max(1);
    let shard = sim.world_summary().shard;

    let (map_w, map_h) = {
        let st = sim.host().state().borrow();
        (st.map.width, st.map.height)
    };

    // Step 1 initial tick so `MapExplorer::reveal_area(spawn, 30.0)` populates Wilson's spawn vision.
    sim.step_tick().map_err(|e| RlError::Sim(e.to_string()))?;

    let mut poi_memory = WitnessedPoiMemory::default();
    let init_view = extract_zero_cheat_view_with_memory(sim, player_guid, Some(&mut poi_memory))?;
    let revealed_tiles_start = init_view.revealed_tiles.len();
    let player_start_pos = [init_view.player.x, init_view.player.z];

    let mut rpc_queue = RpcDelayQueue::new(latency, seed);
    let mut obs_ring = ObsDelayRing::new(latency.obs_delay_ticks);
    obs_ring.push(sim.tick(), init_view.clone());
    let mut latest_live_view = init_view;
    let mut visited_branches: Vec<VisitedBranch> = Vec::new();
    let mut last_backend = String::new();
    let mut last_shard = String::new();
    let mut last_top_frontier: Option<[f32; 2]> = None;
    let mut walking_to_frontier = false;
    let mut oracle_queries = 0u32;
    let mut ticks_run = 1u64;
    let mut due_buf = Vec::new();

    for step in 0..steps {
        let cur_tick = sim.tick();
        // F-009: Deliver sim-tick-delayed observation for exploration too!
        let obs = obs_ring
            .read_at(cur_tick)
            .cloned()
            .unwrap_or_else(|| latest_live_view.clone());
        if step % replan_every == 0 || last_top_frontier.is_none() {
            let req = MapPredictRequest::from_delayed_view(
                shard,
                map_w,
                map_h,
                &obs,
                vec![target.to_owned()],
            )
            .with_visited_branches(visited_branches.clone())
            .with_top_k(5);
            let resp = oracle.predict(&req)?;
            oracle_queries += 1;
            last_backend = resp.backend.clone();
            last_shard = resp.shard.clone();
            // F-044: Require the requested target prediction to be present and never retain a
            // stale frontier when the fresh prediction yields no frontier or peak.
            let pred = resp.predictions.get(target).ok_or_else(|| {
                RlError::MapOracle(format!(
                    "oracle response missing requested target '{target}'"
                ))
            })?;
            last_top_frontier = if let Some(best) = pred.ranked_frontiers.first() {
                Some([best.x, best.z])
            } else {
                pred.peaks.first().map(|peak| [peak.x, peak.z])
            };
        }

        if let Some([fx, fz]) = last_top_frontier {
            let dx = fx - obs.player.x;
            let dz = fz - obs.player.z;
            let dist = dx.hypot(dz);
            if dist > 1.5 {
                rpc_queue.enqueue(
                    cur_tick,
                    ClientRpc::DirectWalking {
                        dx: dx / dist,
                        dz: dz / dist,
                    },
                );
                walking_to_frontier = true;
            } else {
                visited_branches.push(VisitedBranch {
                    branch_id: None,
                    x: Some(fx),
                    z: Some(fz),
                    visits: Some(1.0),
                    radius: Some(12.0),
                });
                last_top_frontier = None;
                walking_to_frontier = false;
                rpc_queue.enqueue(cur_tick, ClientRpc::StopWalking);
            }
        } else if walking_to_frontier {
            // F-069: An empty replan cleared the active destination; stop locomotion immediately
            // so Wilson does not keep walking indefinitely toward a discarded waypoint.
            walking_to_frontier = false;
            rpc_queue.enqueue(cur_tick, ClientRpc::StopWalking);
        }

        for _ in 0..ticks_per_step {
            let t = sim.tick();
            due_buf.clear();
            rpc_queue.drain_due(t, &mut due_buf);
            for queued in due_buf.drain(..) {
                dispatch_client_rpc(sim, &queued.rpc)?;
            }
            sim.step_tick().map_err(|e| RlError::Sim(e.to_string()))?;
            ticks_run += 1;
            latest_live_view =
                extract_zero_cheat_view_with_memory(sim, player_guid, Some(&mut poi_memory))?;
            obs_ring.push(sim.tick(), latest_live_view.clone());
        }
    }

    let end_view = extract_zero_cheat_view_with_memory(sim, player_guid, Some(&mut poi_memory))?;
    let player_end_pos = [end_view.player.x, end_view.player.z];
    let travel_distance_u = (player_end_pos[0] - player_start_pos[0])
        .hypot(player_end_pos[1] - player_start_pos[1]);
    let replay_path = sim.config().record_replay.clone();
    sim.finish_replay().map_err(|e| RlError::Sim(e.to_string()))?;

    Ok(MapUNetSimSummary {
        backend: last_backend,
        shard: last_shard,
        target: target.to_owned(),
        steps_run: steps,
        ticks_run,
        oracle_queries,
        revealed_tiles_start,
        revealed_tiles_end: end_view.revealed_tiles.len(),
        witnessed_pois_end: end_view.witnessed_pois.len(),
        player_start_pos,
        player_end_pos,
        travel_distance_u,
        last_top_frontier,
        replay_path,
    })
}

/// Clean-room synthetic `anim.bin` v4 builder encoding exact build-`768999` clip durations
/// (no Klei assets or textures) for real `dst_sim::Simulation` rollouts without Steam data dirs.
pub fn build_synthetic_anim_bin(bank: &str, clips: &[(&str, u8, f32, u32)]) -> Vec<u8> {
    let bank_hash = klei_hash(bank);
    let total_frames: u32 = clips.iter().map(|c| c.3).sum();
    let mut buf = Vec::new();
    buf.extend_from_slice(b"ANIM");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&total_frames.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&(clips.len() as u32).to_le_bytes());
    for &(name, facing_mask, fps, num_frames) in clips {
        let nb = name.as_bytes();
        buf.extend_from_slice(&(nb.len() as u32).to_le_bytes());
        buf.extend_from_slice(nb);
        buf.push(facing_mask);
        buf.extend_from_slice(&bank_hash.to_le_bytes());
        buf.extend_from_slice(&fps.to_le_bytes());
        buf.extend_from_slice(&num_frames.to_le_bytes());
        for _ in 0..num_frames {
            buf.extend_from_slice(&0.0f32.to_le_bytes());
            buf.extend_from_slice(&0.0f32.to_le_bytes());
            buf.extend_from_slice(&100.0f32.to_le_bytes());
            buf.extend_from_slice(&100.0f32.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
        }
    }
    buf.extend_from_slice(&1u32.to_le_bytes());
    buf.extend_from_slice(&bank_hash.to_le_bytes());
    buf.extend_from_slice(&(bank.len() as u32).to_le_bytes());
    buf.extend_from_slice(bank.as_bytes());
    buf
}

fn populate_default_gameplay_anims(
    host_state: &mut HostState,
) -> Result<(), RlError> {
    let cat = Arc::get_mut(&mut host_state.anim_catalog)
        .ok_or_else(|| RlError::Sim("unique AnimCatalog expected".to_owned()))?;
    type ClipDef = (&'static str, u8, f32, u32);
    // Clean-room build-768999 clip durations covering SGwilson, SGwilsonghost, SGspider,
    // SGminotaur, and ground items/FX for offline mode without Steam `data/anim/` (#104).
    let banks: &[(&str, &[ClipDef])] = &[
        (
            "wilson",
            &[
                ("idle_loop", 0xff, 30.0, 66),
                ("idle_wilson", 0xff, 30.0, 66),
                ("hungry", 0xff, 30.0, 42),
                ("idle_sanity_pre", 0xff, 30.0, 16),
                ("idle_sanity_loop", 0xff, 30.0, 77),
                ("idle_sanity_pst", 0xff, 30.0, 14),
                ("idle_inaction", 0xff, 30.0, 77),
                ("idle_inaction_sanity", 0xff, 30.0, 77),
                ("idle_inaction_lunacy", 0xff, 30.0, 77),
                ("idle_shiver_pre", 0xff, 30.0, 10),
                ("idle_shiver_loop", 0xff, 30.0, 40),
                ("idle_shiver_pst", 0xff, 30.0, 10),
                ("idle_hot_pre", 0xff, 30.0, 10),
                ("idle_hot_loop", 0xff, 30.0, 40),
                ("idle_hot_pst", 0xff, 30.0, 10),
                ("idle_groggy01_pre", 0xff, 30.0, 10),
                ("idle_groggy01_loop", 0xff, 30.0, 40),
                ("idle_groggy01_pst", 0xff, 30.0, 10),
                ("yawn", 0xff, 30.0, 30),
                ("spooked", 0xff, 30.0, 20),
                ("shudder", 0xff, 30.0, 20),
                ("run_pre", 0xff, 30.0, 4),
                ("run_loop", 0xff, 30.0, 16),
                ("run_pst", 0xff, 30.0, 8),
                ("walk_pre", 0xff, 30.0, 4),
                ("walk_loop", 0xff, 30.0, 16),
                ("walk_pst", 0xff, 30.0, 8),
                ("atk_pre", 0xff, 30.0, 6),
                ("atk", 0xff, 30.0, 19),
                ("atk_recoil", 0xff, 30.0, 12),
                ("punch", 0xff, 30.0, 31),
                ("punch_a", 0xff, 30.0, 18),
                ("punch_b", 0xff, 30.0, 18),
                ("punch_c", 0xff, 30.0, 18),
                ("toolpunch", 0xff, 30.0, 18),
                ("chop_pre", 0xff, 30.0, 14),
                ("chop_loop", 0xff, 30.0, 26),
                ("pickaxe_pre", 0xff, 30.0, 14),
                ("pickaxe_loop", 0xff, 30.0, 20),
                ("pickaxe_pst", 0xff, 30.0, 10),
                ("pickaxe_recoil", 0xff, 30.0, 12),
                ("shovel_pre", 0xff, 30.0, 12),
                ("shovel_loop", 0xff, 30.0, 20),
                ("shovel_pst", 0xff, 30.0, 10),
                ("whip_pre", 0xff, 30.0, 6),
                ("whip", 0xff, 30.0, 20),
                ("quick_eat_pre", 0xff, 30.0, 12),
                ("quick_eat", 0xff, 30.0, 12),
                ("eat_pre", 0xff, 30.0, 8),
                ("eat", 0xff, 30.0, 98),
                ("item_hat", 0xff, 30.0, 16),
                ("item_in", 0xff, 30.0, 16),
                ("item_out", 0xff, 30.0, 16),
                ("pickup", 0xff, 30.0, 5),
                ("pickup_pst", 0xff, 30.0, 10),
                ("give", 0xff, 30.0, 10),
                ("give_pst", 0xff, 30.0, 10),
                ("give_equipped", 0xff, 30.0, 10),
                ("give_equipped_pst", 0xff, 30.0, 10),
                ("doshortaction", 0xff, 30.0, 12),
                ("dolongaction", 0xff, 30.0, 24),
                ("action_uniqueitem_pre", 0xff, 30.0, 8),
                ("useitem_pre", 0xff, 30.0, 8),
                ("useitem_pst", 0xff, 30.0, 10),
                ("useitem_dir_pre", 0xff, 30.0, 8),
                ("useitem_dir_pst", 0xff, 30.0, 10),
                ("build_pre", 0xff, 30.0, 10),
                ("build_loop", 0xff, 30.0, 24),
                ("build_pst", 0xff, 30.0, 12),
                ("dial_loop", 0xff, 30.0, 52),
                ("flute", 0xff, 30.0, 36),
                ("throw_pre", 0xff, 30.0, 8),
                ("throw", 0xff, 30.0, 16),
                ("deploytoss_pre", 0xff, 30.0, 8),
                ("deploytoss", 0xff, 30.0, 16),
                ("light_fire", 0xff, 30.0, 16),
                ("light_fire_pst", 0xff, 30.0, 12),
                ("research", 0xff, 30.0, 24),
                ("hit", 0xff, 30.0, 21),
                ("hit_darkness", 0xff, 30.0, 21),
                ("hit_goo", 0xff, 30.0, 20),
                ("frozen", 0xff, 30.0, 20),
                ("frozen_loop_pst", 0xff, 30.0, 12),
                ("shock", 0xff, 30.0, 16),
                ("shock_pst", 0xff, 30.0, 12),
                ("death", 0xff, 30.0, 55),
                ("death2", 0xff, 30.0, 55),
                ("death2_idle", 0xff, 30.0, 20),
                ("corpse", 0xff, 30.0, 20),
                ("corpse_hit", 0xff, 30.0, 12),
                ("corpse_revive", 0xff, 30.0, 24),
                ("wakeup", 0xff, 30.0, 24),
                ("rebirth", 0xff, 30.0, 30),
            ],
        ),
        (
            "ghost",
            &[
                ("appear", 0xff, 30.0, 22),
                ("idle", 0xff, 30.0, 40),
                ("hit", 0xff, 30.0, 14),
                ("dissipate", 0xff, 30.0, 20),
            ],
        ),
        (
            "spider",
            &[
                ("idle", 0xff, 30.0, 2),
                ("walk_pre", 0xff, 30.0, 6),
                ("walk_loop", 0xff, 30.0, 17),
                ("walk_pst", 0xff, 30.0, 7),
                ("atk", 0xff, 30.0, 43),
                ("warrior_atk", 0xff, 30.0, 43),
                ("jump", 0xff, 30.0, 20),
                ("hit", 0xff, 30.0, 16),
                ("death", 0xff, 30.0, 27),
                ("taunt", 0xff, 30.0, 31),
                ("cower", 0xff, 30.0, 20),
                ("cower_pre", 0xff, 30.0, 8),
                ("cower_loop", 0xff, 30.0, 20),
                ("cower_pst", 0xff, 30.0, 8),
                ("hide", 0xff, 30.0, 12),
                ("hide_loop", 0xff, 30.0, 20),
                ("unhide", 0xff, 30.0, 12),
                ("hit_shield", 0xff, 30.0, 10),
                ("heal", 0xff, 30.0, 20),
                ("sleep_pre", 0xff, 30.0, 12),
                ("sleep_loop", 0xff, 30.0, 24),
                ("sleep_pst", 0xff, 30.0, 12),
                ("eat", 0xff, 30.0, 12),
                ("eat_pre", 0xff, 30.0, 8),
                ("eat_loop", 0xff, 30.0, 18),
                ("eat_pst", 0xff, 30.0, 8),
            ],
        ),
        (
            "rook",
            &[
                ("idle", 0xff, 30.0, 68),
                ("walk_pre", 0xff, 30.0, 4),
                ("walk_loop", 0xff, 30.0, 20),
                ("walk_pst", 0xff, 30.0, 9),
                ("run_pre", 0xff, 30.0, 4),
                ("run_loop", 0xff, 30.0, 16),
                ("run_pst", 0xff, 30.0, 8),
                ("atk_pre", 0xff, 30.0, 7),
                ("paw_loop", 0xff, 30.0, 19),
                ("atk", 0xff, 30.0, 7),
                ("gore", 0xff, 30.0, 18),
                ("bite", 0xff, 30.0, 31),
                ("hit", 0xff, 30.0, 11),
                ("taunt", 0xff, 30.0, 40),
                ("jump_atk_pre", 0xff, 30.0, 44),
                ("jump_atk_loop", 0xff, 30.0, 15),
                ("jump_atk_pst", 0xff, 30.0, 22),
                ("stun_pre", 0xff, 30.0, 15),
                ("stun_jump_pre", 0xff, 30.0, 14),
                ("stun_loop", 0xff, 30.0, 28),
                ("stun_hit", 0xff, 30.0, 11),
                ("stun_pst", 0xff, 30.0, 74),
                ("sleep_pre", 0xff, 30.0, 12),
                ("sleep_loop", 0xff, 30.0, 24),
                ("sleep_pst", 0xff, 30.0, 12),
                ("death", 0xff, 30.0, 18),
            ],
        ),
        (
            "pillar_ruins",
            &[("idle", 0xff, 30.0, 3), ("hit", 0xff, 30.0, 40)],
        ),
        (
            "pillar_cave",
            &[("idle", 0xff, 30.0, 3), ("hit", 0xff, 30.0, 40)],
        ),
        (
            "pillar_cave_rock",
            &[("idle", 0xff, 30.0, 3), ("hit", 0xff, 30.0, 40)],
        ),
        (
            "pillar_algae",
            &[("idle", 0xff, 30.0, 3), ("hit", 0xff, 30.0, 40)],
        ),
        (
            "pillar_stalactite",
            &[("idle", 0xff, 30.0, 3), ("hit", 0xff, 30.0, 40)],
        ),
        (
            "evergreen_short",
            &[
                ("sway1_loop_short", 0xff, 30.0, 79),
                ("sway2_loop_short", 0xff, 30.0, 79),
                ("chop_short", 0xff, 30.0, 14),
                ("fallleft_short", 0xff, 30.0, 37),
                ("fallright_short", 0xff, 30.0, 37),
                ("stump_short", 0xff, 30.0, 5),
                ("sway1_loop_normal", 0xff, 30.0, 79),
                ("sway2_loop_normal", 0xff, 30.0, 79),
                ("sway1_loop_tall", 0xff, 30.0, 79),
                ("sway2_loop_tall", 0xff, 30.0, 79),
                ("idle_old", 0xff, 30.0, 10),
            ],
        ),
        (
            "evergreen_new",
            &[
                ("sway1_loop_short", 0xff, 30.0, 79),
                ("sway2_loop_short", 0xff, 30.0, 79),
                ("sway1_loop_normal", 0xff, 30.0, 79),
                ("sway2_loop_normal", 0xff, 30.0, 79),
                ("sway1_loop_tall", 0xff, 30.0, 79),
                ("sway2_loop_tall", 0xff, 30.0, 79),
                ("idle_old", 0xff, 30.0, 10),
            ],
        ),
        (
            "evergreen_new_2",
            &[
                ("sway1_loop_short", 0xff, 30.0, 79),
                ("sway2_loop_short", 0xff, 30.0, 79),
                ("sway1_loop_normal", 0xff, 30.0, 79),
                ("sway2_loop_normal", 0xff, 30.0, 79),
                ("sway1_loop_tall", 0xff, 30.0, 79),
                ("sway2_loop_tall", 0xff, 30.0, 79),
                ("idle_old", 0xff, 30.0, 10),
            ],
        ),
        ("lantern", &[("idle_off", 0xff, 30.0, 2), ("idle_on", 0xff, 30.0, 10)]),
        ("axe", &[("idle", 0xff, 30.0, 2)]),
        ("spear", &[("idle", 0xff, 30.0, 2)]),
        ("ham_bat", &[("idle", 0xff, 30.0, 2)]),
        ("armor_wood", &[("anim", 0xff, 30.0, 2), ("idle", 0xff, 30.0, 2)]),
        ("footballhat", &[("anim", 0xff, 30.0, 2), ("idle", 0xff, 30.0, 2)]),
        ("torch", &[("idle", 0xff, 30.0, 2)]),
        ("log", &[("idle", 0xff, 30.0, 4)]),
        ("carrot", &[("idle", 0xff, 30.0, 4)]),
        ("monstermeat", &[("idle", 0xff, 30.0, 4)]),
        ("monster_meat", &[("idle", 0xff, 30.0, 4)]),
        ("meat_monster", &[("idle", 0xff, 30.0, 4)]),
        ("silk", &[("idle", 0xff, 30.0, 4)]),
        ("spider_gland", &[("idle", 0xff, 30.0, 4)]),
        ("pinecone", &[("idle", 0xff, 30.0, 4)]),
        ("twigs", &[("idle", 0xff, 30.0, 4)]),
        ("cutgrass", &[("idle", 0xff, 30.0, 4)]),
        ("goldnugget", &[("idle", 0xff, 30.0, 4), ("sparkle", 0xff, 30.0, 12)]),
        ("groundpound_fx", &[("idle", 0xff, 30.0, 16)]),
        ("bearger_ring_fx", &[("idle", 0xff, 30.0, 16)]),
        ("bearger_ground_fx", &[("idle", 0xff, 30.0, 12)]),
        ("rook_rhino_blood_big_fx", &[("blood_drop", 0xff, 30.0, 12)]),
        ("pine_needles", &[("chop", 0xff, 30.0, 12)]),
        ("small_puff", &[("puff", 0xff, 30.0, 12)]),
        ("minotaur_horn", &[("idle", 0xff, 30.0, 4)]),
        ("chest", &[("closed", 0xff, 30.0, 4), ("open", 0xff, 30.0, 4)]),
        ("grass", &[("idle", 0xff, 30.0, 30), ("picked", 0xff, 30.0, 4)]),
        ("sapling", &[("sway", 0xff, 30.0, 30), ("empty", 0xff, 30.0, 4)]),
        ("flint", &[("idle", 0xff, 30.0, 4), ("sparkle", 0xff, 30.0, 12)]),
        ("rocks", &[("f1", 0xff, 30.0, 4), ("f2", 0xff, 30.0, 4), ("f3", 0xff, 30.0, 4), ("idle", 0xff, 30.0, 4)]),
        ("rock", &[("full", 0xff, 30.0, 4), ("med", 0xff, 30.0, 4), ("low", 0xff, 30.0, 4), ("f1", 0xff, 30.0, 4), ("f2", 0xff, 30.0, 4), ("f3", 0xff, 30.0, 4), ("idle", 0xff, 30.0, 4)]),
        ("pig_house", &[("idle", 0xff, 30.0, 4), ("lit", 0xff, 30.0, 4)]),
        ("pig_king", &[("idle", 0xff, 30.0, 40), ("sleep_loop", 0xff, 30.0, 40)]),
    ];
    for &(bank, clips) in banks {
        let bin = build_synthetic_anim_bin(bank, clips);
        cat.insert_anim_bin(&bin)
            .map_err(|e| RlError::Sim(e.to_string()))?;
    }
    Ok(())
}

fn load_real_anim_catalog_from_dir(dir: &Path, label: &str) -> Result<Arc<AnimCatalog>, RlError> {
    if !dir.is_dir() {
        return Err(RlError::Sim(format!(
            "{label} ({}) does not exist or is not a directory",
            dir.display()
        )));
    }
    let cat = AnimCatalog::load_from_dst_data_dir(dir, false).map_err(|e| {
        RlError::Sim(format!(
            "failed loading real DST anim catalog from {label} ({}): {e}",
            dir.display()
        ))
    })?;
    if cat.stats().total_clips == 0 {
        return Err(RlError::Sim(format!(
            "no DST animation clips found under {label} ({}) — expected <data_dir>/anim/*.zip or databundles/anim_dynamic.zip",
            dir.display()
        )));
    }
    Ok(Arc::new(cat))
}

/// Resolves an [`AnimCatalog`] for `dst-rl` simulation trials (`#104`, `F-053`).
///
/// Priority:
/// 1. Explicit `data_dir` (`--data-dir`) — loads real Steam `data/anim/` and fails loudly on error
///    or if zero animation clips are found.
/// 2. `DST_DATA_DIR` environment variable — loads real Steam `data/anim/` and fails loudly on error
///    or if zero animation clips are found.
/// 3. If `require_real_anims` is `true` (e.g., `DST_REQUIRE_LIVE_TESTS=1`), tries the standard
///    macOS Steam install directory under `HOME`, and returns `Err` instead of falling back to
///    synthetic fixtures if no readable `data/anim/` directory is available.
/// 4. Offline clean-room fixture catalog covering `SGwilson`, `SGwilsonghost`, `SGspider`,
///    `SGminotaur`, and common items/FX.
pub fn load_rl_anim_catalog(
    data_dir: Option<&Path>,
    require_real_anims: bool,
    seed: u64,
    shard: ShardKind,
) -> Result<Arc<AnimCatalog>, RlError> {
    if let Some(dir) = data_dir {
        return load_real_anim_catalog_from_dir(dir, "--data-dir");
    }
    if let Some(env_dir) = std::env::var_os("DST_DATA_DIR").filter(|s| !s.is_empty()) {
        let pb = PathBuf::from(env_dir);
        return load_real_anim_catalog_from_dir(&pb, "DST_DATA_DIR");
    }
    if require_real_anims {
        if let Some(home) = std::env::var_os("HOME").filter(|s| !s.is_empty()) {
            let mac_data = PathBuf::from(home).join(
                "Library/Application Support/Steam/steamapps/common/Don't Starve Together/dontstarve_steam.app/Contents/data",
            );
            if mac_data.join("anim").is_dir() {
                return load_real_anim_catalog_from_dir(
                    &mac_data,
                    "DST_REQUIRE_LIVE_TESTS Steam data dir",
                );
            }
        }
        return Err(RlError::Sim(
            "DST_REQUIRE_LIVE_TESTS=1 requires a readable DST data/anim directory (set DST_DATA_DIR); refusing synthetic anim fallback"
                .to_owned(),
        ));
    }
    let mut anim_holder = HostState::new(seed, shard);
    populate_default_gameplay_anims(&mut anim_holder)?;
    Ok(anim_holder.anim_catalog)
}

/// Boots a real Overworld combat `dst_sim::Simulation` (`wilson` with `axe` + `armorwood` +
/// `footballhat` vs aggroed `spider`) from unmodified `scripts.zip`.
pub fn spawn_combat_sim_world(
    scripts_zip: &Path,
    seed: u64,
    replay_path: Option<PathBuf>,
) -> Result<(Simulation, Guid), RlError> {
    spawn_combat_sim_world_with_options(scripts_zip, None, false, seed, replay_path)
}

/// Same as [`spawn_combat_sim_world`], accepting an optional real DST `data/` directory and
/// strict `require_real_anims` flag (`#104`, `F-053`).
pub fn spawn_combat_sim_world_with_options(
    scripts_zip: &Path,
    data_dir: Option<&Path>,
    require_real_anims: bool,
    seed: u64,
    replay_path: Option<PathBuf>,
) -> Result<(Simulation, Guid), RlError> {
    let scripts = Arc::new(
        ScriptsArchive::load_zip(scripts_zip).map_err(|e| RlError::Sim(e.to_string()))?,
    );
    let anim_catalog = load_rl_anim_catalog(data_dir, require_real_anims, seed, ShardKind::Surface)?;

    let cfg = SimConfig {
        world: WorldInput::EmptyFlat {
            shard: ShardKind::Surface,
            width: 128,
            height: 128,
            default_tile: world_tiles::GRASS,
        },
        seed,
        physics_backend: PhysicsBackendKind::FastDst,
        ambient_rgb: Some([0.84524, 0.84524, 0.84524]),
        record_replay: replay_path,
        replay_label: "rl_combat_surface".to_owned(),
        scenario_id: "combat_v2_spider".to_owned(),
        ..SimConfig::default()
    };

    let mut sim = Simulation::new(cfg, scripts, anim_catalog)?;
    let (wilson_guid, spider_guid): (u32, u32) = sim
        .host()
        .lua()
        .load(
            r#"
            local w = SpawnPrefab("wilson")
            assert(w, "failed to spawn wilson")
            w.Transform:SetPosition(0, 0, 0)
            w.components.health:SetCurrentHealth(150)
            w.components.hunger:SetCurrent(150)
            w.components.sanity:SetCurrent(200)
            table.insert(AllPlayers, w)
            ThePlayer = w

            local axe = SpawnPrefab("axe")
            local armor = SpawnPrefab("armorwood")
            local hat = SpawnPrefab("footballhat")
            if axe then w.components.inventory:GiveItem(axe); w.components.inventory:Equip(axe) end
            if armor then w.components.inventory:GiveItem(armor); w.components.inventory:Equip(armor) end
            if hat then w.components.inventory:GiveItem(hat); w.components.inventory:Equip(hat) end

            local spider = SpawnPrefab("spider")
            assert(spider, "failed to spawn spider")
            spider.Transform:SetPosition(7.0, 0, 0.5)
            spider.components.combat:SetTarget(w)

            w:ListenForEvent("attacked", function(_, data)
                _DST_SIM_TRACE_EVENT(w.GUID, "wilson", "attacked", string.format("hp=%.1f", w.components.health.currenthealth))
            end)
            spider:ListenForEvent("attacked", function(_, data)
                _DST_SIM_TRACE_EVENT(spider.GUID, "spider", "attacked", string.format("hp=%.1f", spider.components.health.currenthealth))
            end)
            spider:ListenForEvent("death", function()
                _DST_SIM_TRACE_EVENT(spider.GUID, "spider", "death", "")
            end)

            return w.GUID, spider.GUID
            "#,
        )
        .call(())?;

    let pg = Guid(wilson_guid);
    sim.set_player_guid(Some(pg));
    sim.wake_entity(pg)?;
    sim.wake_entity(Guid(spider_guid))?;
    Ok((sim, pg))
}

/// Boots a real Caves/Ruins Ancient Guardian `dst_sim::Simulation` (`wilson` with `hambat` +
/// `footballhat` + ground `lantern` vs real `minotaur` + 4 `pillar_ruins`) from unmodified
/// `scripts.zip`.
pub fn spawn_ag_sim_world(
    scripts_zip: &Path,
    seed: u64,
    replay_path: Option<PathBuf>,
) -> Result<(Simulation, Guid), RlError> {
    spawn_ag_sim_world_with_options(scripts_zip, None, false, seed, replay_path)
}

/// Same as [`spawn_ag_sim_world`], accepting an optional real DST `data/` directory and strict
/// `require_real_anims` flag (`#104`, `F-053`).
pub fn spawn_ag_sim_world_with_options(
    scripts_zip: &Path,
    data_dir: Option<&Path>,
    require_real_anims: bool,
    seed: u64,
    replay_path: Option<PathBuf>,
) -> Result<(Simulation, Guid), RlError> {
    let scripts = Arc::new(
        ScriptsArchive::load_zip(scripts_zip).map_err(|e| RlError::Sim(e.to_string()))?,
    );
    let anim_catalog = load_rl_anim_catalog(data_dir, require_real_anims, seed, ShardKind::Caves)?;

    let cfg = SimConfig {
        world: WorldInput::EmptyFlat {
            shard: ShardKind::Caves,
            width: 128,
            height: 128,
            default_tile: world_tiles::TILES,
        },
        seed,
        physics_backend: PhysicsBackendKind::FastDst,
        ambient_rgb: Some([0.0, 0.0, 0.0]),
        record_replay: replay_path,
        replay_label: "rl_ag_caves".to_owned(),
        scenario_id: "ag_v2_minotaur".to_owned(),
        ..SimConfig::default()
    };

    let mut sim = Simulation::new(cfg, scripts, anim_catalog)?;
    let (wilson_guid, ag_guid, pillar_guids): (u32, u32, Vec<u32>) = sim
        .host()
        .lua()
        .load(
            r#"
            local w = SpawnPrefab("wilson")
            assert(w, "failed to spawn wilson")
            w.Transform:SetPosition(0, 0, 0)
            w.components.health:SetCurrentHealth(150)
            w.components.hunger:SetCurrent(150)
            w.components.sanity:SetCurrent(200)
            table.insert(AllPlayers, w)
            ThePlayer = w

            local hambat = SpawnPrefab("hambat")
            local hat = SpawnPrefab("footballhat")
            local lantern_inv = SpawnPrefab("lantern")
            if hambat then w.components.inventory:GiveItem(hambat); w.components.inventory:Equip(hambat) end
            if hat then w.components.inventory:GiveItem(hat); w.components.inventory:Equip(hat) end
            if lantern_inv then w.components.inventory:GiveItem(lantern_inv) end

            -- Lit ground lantern illuminating the Ruins arena around Wilson (standard AG strategy).
            local ground_lantern = SpawnPrefab("lantern")
            if ground_lantern then
                ground_lantern.Transform:SetPosition(-2.0, 0, 0)
                if ground_lantern.components.machine and not ground_lantern.components.machine:IsOn() then
                    ground_lantern.components.machine:TurnOn()
                end
            end

            local ag = SpawnPrefab("minotaur")
            assert(ag, "failed to spawn minotaur")
            ag.Transform:SetPosition(11.0, 0, 0)
            ag.components.combat:SetTarget(w)

            local p_coords = { {8, 8}, {8, -8}, {-8, 8}, {-8, -8} }
            local p_guids = {}
            for i = 1, #p_coords do
                local p = SpawnPrefab("pillar_ruins")
                if p then
                    p.Transform:SetPosition(p_coords[i][1], 0, p_coords[i][2])
                    p_guids[#p_guids + 1] = p.GUID
                end
            end

            w:ListenForEvent("attacked", function()
                _DST_SIM_TRACE_EVENT(w.GUID, "wilson", "attacked", string.format("hp=%.1f", w.components.health.currenthealth))
            end)
            ag:ListenForEvent("attacked", function()
                _DST_SIM_TRACE_EVENT(ag.GUID, "minotaur", "attacked", string.format("hp=%.1f", ag.components.health.currenthealth))
            end)

            return w.GUID, ag.GUID, p_guids
            "#,
        )
        .call(())?;

    let pg = Guid(wilson_guid);
    sim.set_player_guid(Some(pg));
    sim.wake_entity(pg)?;
    sim.wake_entity(Guid(ag_guid))?;
    for p in pillar_guids {
        sim.wake_entity(Guid(p))?;
    }
    Ok((sim, pg))
}

/// Boots a real Overworld/Caves `.npz` `dst_sim::Simulation` with `wilson` at world spawn and
/// `auto_reveal_minimap = true` for fog-gated MapUNet exploration trials.
pub fn spawn_mapunet_sim_world(
    scripts_zip: &Path,
    npz_path: &Path,
    seed: u64,
    replay_path: Option<PathBuf>,
) -> Result<(Simulation, Guid), RlError> {
    spawn_mapunet_sim_world_with_options(scripts_zip, None, false, npz_path, seed, replay_path)
}

/// Same as [`spawn_mapunet_sim_world`], accepting an optional real DST `data/` directory and
/// strict `require_real_anims` flag (`#104`, `F-053`).
pub fn spawn_mapunet_sim_world_with_options(
    scripts_zip: &Path,
    data_dir: Option<&Path>,
    require_real_anims: bool,
    npz_path: &Path,
    seed: u64,
    replay_path: Option<PathBuf>,
) -> Result<(Simulation, Guid), RlError> {
    let scripts = Arc::new(
        ScriptsArchive::load_zip(scripts_zip).map_err(|e| RlError::Sim(e.to_string()))?,
    );
    let anim_catalog = load_rl_anim_catalog(data_dir, require_real_anims, seed, ShardKind::Surface)?;

    let cfg = SimConfig {
        world: WorldInput::Source(WorldSource::MapDatasetNpz {
            npz_path: npz_path.to_path_buf(),
            seed,
        }),
        seed,
        physics_backend: PhysicsBackendKind::FastDst,
        population_mode: SimPopulationMode::FullShard,
        auto_reveal_minimap: true,
        record_replay: replay_path,
        replay_label: "rl_mapunet_explore".to_owned(),
        scenario_id: "mapunet_frontier".to_owned(),
        ..SimConfig::default()
    };

    let mut sim = Simulation::new(cfg, scripts, anim_catalog)?;
    let spawn = sim.world_summary().spawn_pos;
    let is_caves = matches!(sim.world_summary().shard, ShardKind::Caves);
    let wilson_guid: u32 = sim
        .host()
        .lua()
        .load(
            r#"
            local sx, sz, is_caves = ...
            local w = SpawnPrefab("wilson")
            assert(w, "failed to spawn wilson")
            w.Transform:SetPosition(sx, 0, sz)
            table.insert(AllPlayers, w)
            ThePlayer = w
            -- #61 Bug #2: Equip a lit lantern in Caves exploration so Charlie does not kill Wilson.
            if is_caves then
                local lantern = SpawnPrefab("lantern")
                if lantern then
                    w.components.inventory:GiveItem(lantern)
                    w.components.inventory:Equip(lantern)
                    if lantern.components.machine and not lantern.components.machine:IsOn() then
                        lantern.components.machine:TurnOn()
                    end
                end
            end
            return w.GUID
            "#,
        )
        .call((spawn.x as f64, spawn.z as f64, is_caves))?;

    let pg = Guid(wilson_guid);
    sim.set_player_guid(Some(pg));
    sim.wake_entity(pg)?;
    Ok((sim, pg))
}

/// Entity hydration scope when loading a real DST Overworld or Caves session save.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SavePopulationMode {
    /// Crop saved entities to a circular bubble of `roi_radius` around the spawn/player anchor.
    Roi,
    /// Hydrate all saved entities across the entire shard.
    Full,
}

/// Configuration for [`run_dst_save_session`], opening a real DST world snapshot (and optional
/// `SerializeUserSession` player file) strictly read-only inside `dst_sim::Simulation`.
#[derive(Clone, Debug)]
pub struct DstSaveRunConfig {
    pub save_path: PathBuf,
    pub player_path: Option<PathBuf>,
    pub shard: ShardKind,
    pub scripts_zip: PathBuf,
    pub data_dir: Option<PathBuf>,
    pub require_real_anims: bool,
    pub population: SavePopulationMode,
    pub roi_radius: f32,
    pub steps: u32,
    pub seed: u64,
    pub equip_lantern: bool,
    pub replay_path: Option<PathBuf>,
}

/// Structured report returned by [`run_dst_save_session`].
#[derive(Clone, Debug)]
pub struct DstSaveRunSummary {
    pub shard: ShardKind,
    pub width: u32,
    pub height: u32,
    pub session_identifier: String,
    pub world_cycles: u32,
    pub world_phase: String,
    pub world_season: String,
    pub total_source_entities: usize,
    pub cropped_source_entities: usize,
    pub hydrated_entities: usize,
    pub full_prefabs: usize,
    pub lightweight_records: usize,
    pub player_session_loaded: bool,
    /// `true` only when the world snapshot has a non-empty `session_identifier` AND at least one
    /// `MapExplorer` record in the player file matched it (`F-003`, `F-004`).
    pub player_session_identity_verified: bool,
    /// Decoded source prefab from the player session Lua record (e.g. `"wilson"`, `"wendy"`).
    pub player_prefab: Option<String>,
    /// Actual actor prefab spawned in `Simulation` for read-only inspection (currently `"wilson"`).
    pub spawned_prefab: String,
    /// Finite `data.health.health` value decoded from the player session, if present.
    pub player_saved_hp: Option<f32>,
    /// `true` when the player session indicates a dead/ghost survivor (`is_ghost == true` or
    /// `player_saved_hp <= 0.0`). Inspection falls back to a fresh alive Wilson and sets
    /// `player_hp_restored = false` (`F-012`).
    pub player_saved_is_ghost: bool,
    /// `true` when a positive finite saved HP was applied to Wilson (clamped to `maxhealth`).
    pub player_hp_restored: bool,
    pub recorded_maps_total: usize,
    pub recorded_maps_matched: usize,
    pub recorded_maps_unmatched: usize,
    pub recorded_map_inflated_bytes: usize,
    pub restored_fog_tiles: u32,
    pub seeable_tiles_start: u32,
    pub seeable_tiles_end: u32,
    pub player_start_pos: [f32; 3],
    pub player_end_pos: [f32; 3],
    pub player_start_hp: f32,
    pub player_end_hp: f32,
    /// Final observed state at the end of the run: `true` iff Wilson's `EQUIPSLOTS.HANDS` holds a
    /// valid `"lantern"` AND an enabled Rust light emitter with positive radius is attached to
    /// that lantern (`F-009`).
    pub lantern_equipped: bool,
    /// Final observed GUID of Wilson's active lantern light emitter (the lantern itself or its
    /// attached `_light` child), if active (`F-009`).
    pub lantern_light_guid: Option<Guid>,
    pub ticks_run: u32,
    pub replay_path: Option<PathBuf>,
}

struct ParsedPlayerMeta {
    prefab: String,
    pos: Option<Vec3>,
    health: Option<f32>,
    is_ghost: bool,
}

fn parse_strict_finite_lua_f32(val: &str, field: &str) -> Result<f32, RlError> {
    let parsed = lua_table::parse_lua_f32(val)
        .filter(|v| v.is_finite())
        .ok_or_else(|| {
            RlError::InvalidArg(format!(
                "player session field '{field}' must be a finite number, got {val:?}"
            ))
        })?;
    Ok(parsed)
}

/// Strips Lua line (`-- ...`) and long-bracket (`--[[ ... ]]`, `--[=[ ... ]=]`) comments outside
/// string literals while rejecting unterminated block comments (`F-006`).
fn strip_lua_comments(src: &str) -> Result<String, RlError> {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    let mut in_str = false;
    let mut quote = b'"';
    let mut esc = false;

    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            let ch = src[i..].chars().next().unwrap();
            out.push(ch);
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == quote {
                in_str = false;
            }
            i += ch.len_utf8();
            continue;
        }
        if b == b'"' || b == b'\'' {
            in_str = true;
            quote = b;
            out.push(b as char);
            i += 1;
            continue;
        }
        if b == b'-' && bytes.get(i + 1) == Some(&b'-') {
            let after_dashes = i + 2;
            // Check for long-bracket block comment `--[=[ ... ]=]`.
            if bytes.get(after_dashes) == Some(&b'[') {
                let mut eq_count = 0usize;
                let mut k = after_dashes + 1;
                while bytes.get(k) == Some(&b'=') {
                    eq_count += 1;
                    k += 1;
                }
                if bytes.get(k) == Some(&b'[') {
                    let close_pat = format!("]{}]", "=".repeat(eq_count));
                    let body_start = k + 1;
                    let Some(rel_end) = src[body_start..].find(&close_pat) else {
                        return Err(RlError::InvalidArg(
                            "player session Lua payload contains an unterminated block comment"
                                .to_owned(),
                        ));
                    };
                    out.push(' ');
                    i = body_start + rel_end + close_pat.len();
                    continue;
                }
            }
            // Single-line comment: consume until newline (preserving `\n`).
            i = after_dashes;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let ch = src[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    Ok(out)
}

/// Strictly parses a single quoted Lua string literal (`"..."` or `'...'`), handling standard
/// escapes and rejecting unclosed quotes, unescaped newlines, or ANY trailing tokens such as
/// concatenation (`"wilson" .. "extra"`) (`F-006`).
fn parse_strict_lua_string(val: &str, field: &str) -> Result<String, RlError> {
    let t = val.trim();
    let bytes = t.as_bytes();
    let Some(&quote) = bytes.first() else {
        return Err(RlError::InvalidArg(format!(
            "{field} must be a quoted string literal, got empty value"
        )));
    };
    if quote != b'"' && quote != b'\'' {
        return Err(RlError::InvalidArg(format!(
            "{field} must be a quoted string literal, got {val:?}"
        )));
    }
    let mut out = String::new();
    let mut i = 1usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' || b == b'\r' {
            return Err(RlError::InvalidArg(format!(
                "{field} string literal contains an unescaped newline"
            )));
        }
        if b == b'\\' {
            i += 1;
            let Some(&next_b) = bytes.get(i) else {
                return Err(RlError::InvalidArg(format!(
                    "{field} string literal has a dangling escape"
                )));
            };
            match next_b {
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'\\' => out.push('\\'),
                b'"' => out.push('"'),
                b'\'' => out.push('\''),
                b'a' => out.push('\x07'),
                b'b' => out.push('\x08'),
                b'f' => out.push('\x0c'),
                b'v' => out.push('\x0b'),
                b'0' => out.push('\0'),
                _ => {
                    return Err(RlError::InvalidArg(format!(
                        "{field} string literal contains unsupported escape '\\{}'",
                        next_b as char
                    )));
                }
            }
            i += 1;
            continue;
        }
        if b == quote {
            let trailing = t[i + 1..].trim();
            if !trailing.is_empty() {
                return Err(RlError::InvalidArg(format!(
                    "{field} has unexpected trailing tokens after string literal: {trailing:?}"
                )));
            }
            return Ok(out);
        }
        let ch = t[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    Err(RlError::InvalidArg(format!(
        "{field} contains an unterminated string literal"
    )))
}

/// Extracts the inner body of a single balanced `{ ... }` table literal, rejecting trailing tokens
/// (e.g. `{} + {}` or `{} .. "x"`) (`F-006`).
fn strip_balanced_table_exact<'a>(val: &'a str, ctx: &str) -> Result<&'a str, RlError> {
    let t = val.trim();
    if !t.starts_with('{') {
        return Err(RlError::InvalidArg(format!(
            "{ctx} must be a table literal"
        )));
    }
    let (inner, close_idx) = lua_table::extract_balanced_braces(t, 0).ok_or_else(|| {
        RlError::InvalidArg(format!("{ctx} has unbalanced table braces"))
    })?;
    let trailing = t[close_idx + 1..].trim();
    if !trailing.is_empty() {
        return Err(RlError::InvalidArg(format!(
            "{ctx} has unexpected trailing tokens after table literal: {trailing:?}"
        )));
    }
    Ok(inner)
}

fn is_valid_lua_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Strictly splits a Lua key-value table body into `(key, value)` pairs without silently dropping
/// malformed entries, positional entries without `=`, or empty separators (`F-006`).
fn parse_strict_kv_table<'a>(
    table_inner: &'a str,
    ctx: &str,
) -> Result<Vec<(String, &'a str)>, RlError> {
    let trimmed = table_inner.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let bytes = trimmed.as_bytes();
    let mut entries: Vec<&'a str> = Vec::new();
    let mut brace_depth = 0usize;
    let mut bracket_depth = 0usize;
    let mut paren_depth = 0usize;
    let mut in_str = false;
    let mut quote = b'"';
    let mut esc = false;
    let mut start = 0usize;

    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == quote {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' | b'\'' => {
                in_str = true;
                quote = b;
            }
            b'{' => brace_depth += 1,
            b'}' => {
                if brace_depth == 0 {
                    return Err(RlError::InvalidArg(format!(
                        "{ctx}: unexpected closing brace"
                    )));
                }
                brace_depth -= 1;
            }
            b'[' => bracket_depth += 1,
            b']' => {
                if bracket_depth == 0 {
                    return Err(RlError::InvalidArg(format!(
                        "{ctx}: unexpected closing bracket"
                    )));
                }
                bracket_depth -= 1;
            }
            b'(' => paren_depth += 1,
            b')' => {
                if paren_depth == 0 {
                    return Err(RlError::InvalidArg(format!(
                        "{ctx}: unexpected closing parenthesis"
                    )));
                }
                paren_depth -= 1;
            }
            b',' | b';' if brace_depth == 0 && bracket_depth == 0 && paren_depth == 0 => {
                let seg = trimmed[start..i].trim();
                if seg.is_empty() {
                    return Err(RlError::InvalidArg(format!(
                        "{ctx}: malformed empty table entry near separator"
                    )));
                }
                entries.push(seg);
                start = i + 1;
            }
            _ => {}
        }
    }
    if in_str || brace_depth != 0 || bracket_depth != 0 || paren_depth != 0 {
        return Err(RlError::InvalidArg(format!(
            "{ctx}: unbalanced delimiters or unterminated string literal"
        )));
    }
    let last = trimmed[start..].trim();
    if !last.is_empty() {
        entries.push(last);
    }

    let mut out = Vec::with_capacity(entries.len());
    for entry in entries {
        // Find the first top-level `=` (not `==`).
        let eb = entry.as_bytes();
        let mut bd = 0usize;
        let mut brd = 0usize;
        let mut pd = 0usize;
        let mut instr = false;
        let mut q = b'"';
        let mut es = false;
        let mut eq_pos: Option<usize> = None;

        for (i, &b) in eb.iter().enumerate() {
            if instr {
                if es {
                    es = false;
                } else if b == b'\\' {
                    es = true;
                } else if b == q {
                    instr = false;
                }
                continue;
            }
            match b {
                b'"' | b'\'' => {
                    instr = true;
                    q = b;
                }
                b'{' => bd += 1,
                b'}' => bd = bd.saturating_sub(1),
                b'[' => brd += 1,
                b']' => brd = brd.saturating_sub(1),
                b'(' => pd += 1,
                b')' => pd = pd.saturating_sub(1),
                b'=' if bd == 0 && brd == 0 && pd == 0 => {
                    if eb.get(i + 1) == Some(&b'=') {
                        return Err(RlError::InvalidArg(format!(
                            "{ctx}: malformed entry {entry:?} (expected key=value)"
                        )));
                    }
                    eq_pos = Some(i);
                    break;
                }
                _ => {}
            }
        }
        let Some(eq_idx) = eq_pos else {
            return Err(RlError::InvalidArg(format!(
                "{ctx}: malformed entry {entry:?} (expected key=value)"
            )));
        };
        let raw_k = entry[..eq_idx].trim();
        let raw_v = entry[eq_idx + 1..].trim();
        if raw_v.is_empty() {
            return Err(RlError::InvalidArg(format!(
                "{ctx}: missing value for key {raw_k:?}"
            )));
        }
        let key = if raw_k.starts_with('[') && raw_k.ends_with(']') && raw_k.len() >= 2 {
            let inner_k = raw_k[1..raw_k.len() - 1].trim();
            if inner_k.starts_with('"') || inner_k.starts_with('\'') {
                parse_strict_lua_string(inner_k, ctx)?
            } else if inner_k.parse::<i64>().is_ok() {
                inner_k.to_owned()
            } else {
                return Err(RlError::InvalidArg(format!(
                    "{ctx}: unsupported bracketed key {raw_k:?}"
                )));
            }
        } else if is_valid_lua_ident(raw_k) {
            raw_k.to_owned()
        } else {
            return Err(RlError::InvalidArg(format!(
                "{ctx}: invalid table key {raw_k:?}"
            )));
        };
        out.push((key, raw_v));
    }
    Ok(out)
}

/// Strictly validates a `SerializeUserSession` Lua player record WITHOUT executing Lua (`F-006`).
///
/// Strips Lua comments cleanly outside string literals, requires a single top-level
/// `return { ... }` key-value table with no unexpected trailing tokens, strictly parses nested
/// `data` and `data.health` tables without dropping malformed entries, requires a non-empty
/// complete string literal `prefab`, paired finite `(x, z)` (and optional `y`), optional boolean
/// `is_ghost`, and optional finite `data.health.health`.
fn parse_and_validate_player_lua(lua_src: &str) -> Result<ParsedPlayerMeta, RlError> {
    if lua_src.trim().is_empty() {
        return Err(RlError::InvalidArg(
            "player session file contains an empty Lua payload".to_owned(),
        ));
    }
    let cleaned = strip_lua_comments(lua_src)?;
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return Err(RlError::InvalidArg(
            "player session file contains an empty Lua payload".to_owned(),
        ));
    }
    let Some(after_kw) = trimmed.strip_prefix("return") else {
        return Err(RlError::InvalidArg(
            "player session Lua payload must start with 'return { ... }'".to_owned(),
        ));
    };
    if !after_kw
        .as_bytes()
        .first()
        .is_some_and(|b| b.is_ascii_whitespace() || *b == b'{')
    {
        return Err(RlError::InvalidArg(
            "player session Lua payload must start with 'return { ... }'".to_owned(),
        ));
    }
    let table_src = after_kw.trim_start();
    if !table_src.starts_with('{') {
        return Err(RlError::InvalidArg(
            "player session Lua payload must return a table literal".to_owned(),
        ));
    }
    let (inner, close_idx) = lua_table::extract_balanced_braces(table_src, 0).ok_or_else(|| {
        RlError::InvalidArg(
            "player session Lua payload has unbalanced table braces".to_owned(),
        )
    })?;
    let trailing = table_src[close_idx + 1..].trim();
    if !trailing.is_empty() && trailing != ";" {
        return Err(RlError::InvalidArg(
            "player session Lua payload contains unexpected trailing tokens after return table"
                .to_owned(),
        ));
    }

    let fields = parse_strict_kv_table(inner, "player session Lua table")?;
    if fields.is_empty() {
        return Err(RlError::InvalidArg(
            "player session Lua table is empty".to_owned(),
        ));
    }

    let mut prefab: Option<String> = None;
    let mut x_val: Option<f32> = None;
    let mut y_val: Option<f32> = None;
    let mut z_val: Option<f32> = None;
    let mut health: Option<f32> = None;
    let mut is_ghost = false;

    for (k, v) in fields {
        match k.as_str() {
            "prefab" => {
                let s = parse_strict_lua_string(v, "player session field 'prefab'")?;
                if s.is_empty() {
                    return Err(RlError::InvalidArg(
                        "player session field 'prefab' must be a non-empty string literal"
                            .to_owned(),
                    ));
                }
                prefab = Some(s);
            }
            "x" => x_val = Some(parse_strict_finite_lua_f32(v, "x")?),
            "y" => y_val = Some(parse_strict_finite_lua_f32(v, "y")?),
            "z" => z_val = Some(parse_strict_finite_lua_f32(v, "z")?),
            "is_ghost" => {
                is_ghost = lua_table::parse_lua_bool(v).ok_or_else(|| {
                    RlError::InvalidArg(format!(
                        "player session field 'is_ghost' must be a boolean, got {v:?}"
                    ))
                })?;
            }
            "data" if v.trim() != "nil" => {
                let data_inner =
                    strip_balanced_table_exact(v, "player session field 'data'")?;
                let data_fields =
                    parse_strict_kv_table(data_inner, "player session field 'data'")?;
                for (dk, dv) in data_fields {
                    if dk == "health" && dv.trim() != "nil" {
                        let hp_inner = strip_balanced_table_exact(
                            dv,
                            "player session field 'data.health'",
                        )?;
                        let hp_fields = parse_strict_kv_table(
                            hp_inner,
                            "player session field 'data.health'",
                        )?;
                        for (hk, hv) in hp_fields {
                            if hk == "health" && hv.trim() != "nil" {
                                health =
                                    Some(parse_strict_finite_lua_f32(hv, "data.health.health")?);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let prefab = prefab.ok_or_else(|| {
        RlError::InvalidArg(
            "player session Lua table is missing required string field 'prefab'".to_owned(),
        )
    })?;

    let pos = match (x_val, y_val, z_val) {
        (Some(x), y, Some(z)) => Some(Vec3::new(x, y.unwrap_or(0.0), z)),
        (None, None, None) => None,
        _ => {
            return Err(RlError::InvalidArg(
                "player session must supply both 'x' and 'z' coordinates together (and never 'y' alone)"
                    .to_owned(),
            ));
        }
    };

    let is_ghost = is_ghost || health.is_some_and(|h| h <= 0.0);
    Ok(ParsedPlayerMeta {
        prefab,
        pos,
        health,
        is_ghost,
    })
}

/// Validates that a world spawn position has finite `(x, y, z)` and lies within the map's
/// `[0..width) × [0..height)` tile bounds via the shared [`dst_world::WorldMap::point_to_tile_xy_checked`]
/// transform (`F-002`, `F-017`).
fn validate_spawn_pos_in_map(
    pos: Vec3,
    map: &dst_world::WorldMap,
    origin: &str,
) -> Result<(), RlError> {
    if !pos.x.is_finite() || !pos.y.is_finite() || !pos.z.is_finite() {
        return Err(RlError::InvalidArg(format!(
            "{origin} spawn position has non-finite coordinate(s): ({}, {}, {})",
            pos.x, pos.y, pos.z
        )));
    }
    if map.point_to_tile_xy_checked(pos.x, pos.z).is_none() {
        return Err(RlError::InvalidArg(format!(
            "{origin} spawn position ({:.3}, {:.3}, {:.3}) lies outside {}x{} world map bounds",
            pos.x, pos.y, pos.z, map.width, map.height
        )));
    }
    Ok(())
}

fn paths_alias_existing_file(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    if let (Ok(ca), Ok(cb)) = (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        if ca == cb {
            return true;
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let (Ok(ma), Ok(mb)) = (std::fs::metadata(a), std::fs::metadata(b)) {
            if ma.dev() == mb.dev() && ma.ino() == mb.ino() {
                return true;
            }
        }
    }
    false
}

/// Pre-flight no-clobber & read-only input alias protection for `--replay` (`F-001`).
fn check_replay_destination_no_clobber(
    dest: &Path,
    protected_inputs: &[(&str, &Path)],
) -> Result<(), RlError> {
    if dest.as_os_str().is_empty() {
        return Err(RlError::InvalidArg(
            "replay output path must not be empty".to_owned(),
        ));
    }
    match std::fs::symlink_metadata(dest) {
        Ok(_) => {
            for &(label, inp) in protected_inputs {
                if paths_alias_existing_file(dest, inp) {
                    return Err(RlError::InvalidArg(format!(
                        "replay output path {} aliases read-only input {label} ({}); refusing to overwrite",
                        dest.display(),
                        inp.display()
                    )));
                }
            }
            Err(RlError::InvalidArg(format!(
                "replay output path {} already exists (refusing to overwrite; choose a new path)",
                dest.display()
            )))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(RlError::io(dest, e)),
    }
}

/// Exclusively created private staging directory for failure-safe, atomic, no-clobber replay
/// publishing (`F-001`, `F-005`). Always deletes itself + any unfinalized staged replay on `Drop`.
struct ReplayStagingGuard {
    dir: PathBuf,
    staged_file: PathBuf,
}

impl ReplayStagingGuard {
    fn create_for_dest(dest: &Path) -> Result<Self, RlError> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static STAGE_SEQ: AtomicU64 = AtomicU64::new(0);

        let parent = dest
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        if !parent.exists() {
            std::fs::create_dir_all(parent).map_err(|e| RlError::io(parent, e))?;
        }
        let pid = std::process::id();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);

        for _ in 0..64 {
            let seq = STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
            let candidate = parent.join(format!(".dst_replay_stage_{pid}_{nanos}_{seq}"));
            let mut builder = std::fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            match builder.create(&candidate) {
                Ok(()) => {
                    let staged_file = candidate.join("replay.dstreplay");
                    return Ok(Self {
                        dir: candidate,
                        staged_file,
                    });
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(RlError::io(candidate, e)),
            }
        }
        Err(RlError::InvalidArg(format!(
            "exhausted unique staging directory names under {}",
            parent.display()
        )))
    }

    fn staged_path(&self) -> &Path {
        &self.staged_file
    }

    /// Publishes the finalized staged replay at `dest` atomically without clobbering any existing
    /// file, directory, symlink, or dangling symlink (`hard_link` returns `AlreadyExists`).
    fn publish_no_clobber(self, dest: &Path) -> Result<(), RlError> {
        std::fs::hard_link(&self.staged_file, dest).map_err(|e| {
            if e.kind() == std::io::ErrorKind::AlreadyExists {
                RlError::InvalidArg(format!(
                    "replay output path {} already exists (refusing to overwrite)",
                    dest.display()
                ))
            } else {
                RlError::io(dest, e)
            }
        })
        // `self` drops here and deletes `self.dir` + `self.staged_file`, leaving only `dest`.
    }
}

impl Drop for ReplayStagingGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn read_sim_player_pos_and_hp(sim: &Simulation, pg: Guid) -> Result<([f32; 3], f32), RlError> {
    let pos = sim.host().state().borrow().entities.world_position(pg);
    let hp: f64 = sim
        .host()
        .lua()
        .load(
            r#"
            local g = ...
            local p = Ents[g]
            if p and p.components and p.components.health and p.components.health.currenthealth then
                return tonumber(p.components.health.currenthealth) or 0.0
            end
            return 0.0
            "#,
        )
        .call(pg.0)?;
    Ok(([pos.x, pos.y, pos.z], hp as f32))
}

/// Observes Wilson's real equipped `"lantern"` in `EQUIPSLOTS.HANDS` AND verifies an enabled Rust
/// light emitter with positive radius belongs to that lantern (either `lantern.Light`, its
/// `lantern._light` entity which DST reparents onto `owner` while equipped, or any valid child of
/// `lantern`) (`F-009`).
fn observe_wilson_lantern_state(
    sim: &Simulation,
    pg: Guid,
) -> Result<(bool, Option<Guid>), RlError> {
    let (lantern_guid_raw, child_light_guid_raw): (u32, u32) = sim
        .host()
        .lua()
        .load(
            r#"
            local g = ...
            local p = Ents[g]
            if not (p and p:IsValid() and p.components and p.components.inventory) then
                return 0, 0
            end
            local eq = p.components.inventory:GetEquippedItem(EQUIPSLOTS.HANDS)
            if eq and eq:IsValid() and eq.prefab == "lantern" then
                local lg = (eq._light and eq._light:IsValid() and eq._light.GUID) or 0
                return eq.GUID, lg
            end
            return 0, 0
            "#,
        )
        .call(pg.0)?;
    if lantern_guid_raw == 0 {
        return Ok((false, None));
    }
    let lantern_guid = Guid(lantern_guid_raw);
    let child_light_guid = (child_light_guid_raw != 0).then_some(Guid(child_light_guid_raw));
    let st = sim.host().state().borrow();
    let light_guid = st
        .lights
        .emitters()
        .iter()
        .find(|em| {
            em.enabled
                && em.calculated_radius() > 0.0
                && (em.guid == lantern_guid
                    || child_light_guid == Some(em.guid)
                    || st
                        .entities
                        .get(em.guid)
                        .is_some_and(|r| r.valid && r.parent == Some(lantern_guid)))
        })
        .map(|em| em.guid);
    Ok((light_guid.is_some(), light_guid))
}

fn sync_enabled_light_emitters(sim: &Simulation) {
    let mut st = sim.host().state().borrow_mut();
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

/// Opens a real DST Overworld or Caves save snapshot (and optional `SerializeUserSession` player
/// file) strictly read-only, validates player & session identity, restores session- and
/// dimension-matching `MapExplorer` fog tiles, hydrates the world inside `dst_sim::Simulation`,
/// spawns Wilson (with optional verified lit lantern), advances `cfg.steps` 30 Hz ticks (with
/// `--steps 0` capturing the initial tick-0 snapshot frame), and atomically publishes any
/// `DSTRPL01` v2 `.dstreplay` without clobbering existing files or inputs.
pub fn run_dst_save_session(cfg: &DstSaveRunConfig) -> Result<DstSaveRunSummary, RlError> {
    run_dst_save_session_inner(cfg, None, None)
}

type StagingHook<'a> = &'a dyn Fn(&mut Simulation, Option<&Path>) -> Result<(), RlError>;

fn run_dst_save_session_inner(
    cfg: &DstSaveRunConfig,
    post_boot_hook: Option<StagingHook<'_>>,
    post_observe_hook: Option<StagingHook<'_>>,
) -> Result<DstSaveRunSummary, RlError> {
    if !matches!(cfg.shard, ShardKind::Surface | ShardKind::Caves) {
        return Err(RlError::InvalidArg(format!(
            "load-save only supports surface or caves shards, got {:?}",
            cfg.shard
        )));
    }
    if !cfg.roi_radius.is_finite() || cfg.roi_radius <= 0.0 {
        return Err(RlError::InvalidArg(format!(
            "roi_radius must be finite and > 0.0, got {}",
            cfg.roi_radius
        )));
    }

    // F-001: Enforce no-clobber & read-only input alias protection BEFORE opening/creating anything.
    if let Some(ref replay_dest) = cfg.replay_path {
        let mut protected: Vec<(&str, &Path)> = vec![
            ("--save", cfg.save_path.as_path()),
            ("--scripts-zip", cfg.scripts_zip.as_path()),
        ];
        if let Some(ref p) = cfg.player_path {
            protected.push(("--player", p.as_path()));
        }
        check_replay_destination_no_clobber(replay_dest, &protected)?;
    }

    // Read snapshot (+ optional player save) strictly read-only once to obtain exact pre-crop
    // entity count, spawn/player anchor position, and validated player session metadata.
    let mut parsed = load_dst_save(
        &cfg.save_path,
        cfg.player_path.as_deref(),
        Some(cfg.shard),
        PopulationMode::FullWorld,
    )
    .map_err(RlError::World)?;

    let session_identifier = parsed.meta.session_identifier.trim().to_owned();
    let has_snap_sid = !session_identifier.is_empty();

    let mut player_prefab: Option<String> = None;
    let mut player_saved_hp: Option<f32> = None;
    let mut player_saved_is_ghost = false;
    let mut player_session_identity_verified = false;
    let mut player_supplied_pos = false;

    if cfg.player_path.is_some() {
        let ps = parsed.player_session.as_ref().ok_or_else(|| {
            RlError::InvalidArg("player session could not be decoded".to_owned())
        })?;
        // F-006: Strict non-executing validation of player Lua structure & fields.
        let meta = parse_and_validate_player_lua(&ps.lua_source)?;
        if ps.raw_tail.is_some() && ps.recorded_maps.is_empty() {
            return Err(RlError::InvalidArg(
                "player session contains an unreadable MapExplorer tail".to_owned(),
            ));
        }
        for rec in &ps.recorded_maps {
            if rec.inflated_payload.is_none() {
                return Err(RlError::InvalidArg(format!(
                    "player session MapExplorer record {:?} failed Klei zlib decompression",
                    rec.session_id
                )));
            }
        }

        // F-003 / F-004: Strict session identity check BEFORE accepting player pos/HP/fog!
        // Never treat an empty snapshot `session_identifier` as matching any fog record.
        let matched_count = if has_snap_sid {
            ps.recorded_maps
                .iter()
                .filter(|r| !r.session_id.is_empty() && r.session_id == session_identifier)
                .count()
        } else {
            0
        };
        if has_snap_sid && !ps.recorded_maps.is_empty() && matched_count == 0 {
            let found_ids: Vec<&str> = ps
                .recorded_maps
                .iter()
                .map(|r| r.session_id.as_str())
                .collect();
            return Err(RlError::InvalidArg(format!(
                "player session mismatch: snapshot session_identifier is {:?}, but player MapExplorer records belong to {:?} (0 matching records)",
                session_identifier, found_ids
            )));
        }
        player_session_identity_verified = has_snap_sid && matched_count > 0;
        player_prefab = Some(meta.prefab);
        player_saved_hp = meta.health;
        player_saved_is_ghost = meta.is_ghost;
        if let Some(ppos) = meta.pos {
            parsed.spawn_pos = ppos;
            player_supplied_pos = true;
        }
    }

    // F-002: Validate final spawn position (player-supplied OR fallback portal/world anchor) for
    // finiteness and XZ tile bounds BEFORE cropping, loading scripts, or creating staging dirs.
    let anchor_pos = parsed.spawn_pos;
    let spawn_origin = if player_supplied_pos {
        "player session"
    } else {
        "world snapshot anchor"
    };
    validate_spawn_pos_in_map(anchor_pos, &parsed.map, spawn_origin)?;

    let total_source_entities = parsed.entities.len();
    let sim_population_mode = match cfg.population {
        SavePopulationMode::Roi => {
            let r2 = f64::from(cfg.roi_radius) * f64::from(cfg.roi_radius);
            parsed.entities.retain(|e| {
                let dx = f64::from(e.x) - f64::from(anchor_pos.x);
                let dz = f64::from(e.z) - f64::from(anchor_pos.z);
                dx.is_finite() && dz.is_finite() && dx * dx + dz * dz <= r2
            });
            SimPopulationMode::RoiCrop {
                center: anchor_pos,
                radius: cfg.roi_radius,
            }
        }
        SavePopulationMode::Full => SimPopulationMode::FullShard,
    };
    let cropped_source_entities = parsed.entities.len();

    let mut loaded = parsed.into_loaded_world();

    // F-003: Import a `MapExplorer` fog record ONLY when snapshot `session_identifier` is
    // non-empty AND strictly equals `rec.session_id` AND dimensions match. Clear `dirty_revealed`
    // after restoration so initial fog lives solely in `ReplayStaticWorld.initial_fog_bitset`
    // (never duplicated in tick-0 or tick-1 `fog_deltas`).
    let mut recorded_maps_total = 0usize;
    let mut recorded_maps_matched = 0usize;
    let mut recorded_maps_unmatched = 0usize;
    let mut recorded_map_inflated_bytes = 0usize;
    if let Some(ref ps) = loaded.player_session {
        recorded_maps_total = ps.recorded_maps.len();
        for rec in &ps.recorded_maps {
            let session_matches =
                has_snap_sid && !rec.session_id.is_empty() && rec.session_id == session_identifier;
            if !session_matches {
                recorded_maps_unmatched += 1;
                continue;
            }
            recorded_maps_matched += 1;
            if let Some(ref inf) = rec.inflated_payload {
                recorded_map_inflated_bytes =
                    recorded_map_inflated_bytes.saturating_add(inf.len());
            }
            let _learned = loaded
                .map_explorer
                .learn_recorded_map(&rec.raw_payload)
                .map_err(RlError::World)?;
        }
        loaded.map_explorer.dirty_revealed.clear();
    }
    let restored_fog_tiles = loaded.map_explorer.get_seeable_tile_count();

    let scripts = Arc::new(
        ScriptsArchive::load_zip(&cfg.scripts_zip).map_err(|e| RlError::Sim(e.to_string()))?,
    );
    let anim_catalog = load_rl_anim_catalog(
        cfg.data_dir.as_deref(),
        cfg.require_real_anims,
        cfg.seed,
        cfg.shard,
    )?;

    // F-001 / F-005: Create exclusively owned private staging directory ONLY after all input
    // validations & script/anim loads pass; publish atomically with no-clobber ONLY after full
    // simulation + replay finalization succeeds.
    let staging_guard = match cfg.replay_path {
        Some(ref dest) => Some(ReplayStagingGuard::create_for_dest(dest)?),
        None => None,
    };

    let world_source = WorldSource::DstSave {
        snapshot_path: cfg.save_path.clone(),
        user_session_path: cfg.player_path.clone(),
        shard: cfg.shard,
    };
    // F-008: Path-free descriptor safe to store in replay metadata (zero paths / usernames / KU_ IDs).
    let world_source_desc = world_source.sanitized_desc();
    let world_input = WorldInput::Source(world_source);
    let replay_label = match cfg.shard {
        ShardKind::Caves => "dst_save_caves".to_owned(),
        _ => "dst_save_surface".to_owned(),
    };
    let scenario_id = "load_save".to_owned();

    let sim_cfg = SimConfig {
        world: world_input,
        seed: cfg.seed,
        physics_backend: PhysicsBackendKind::FastDst,
        population_mode: sim_population_mode,
        ambient_rgb: None,
        auto_reveal_minimap: true,
        // For `steps > 0`, stream into the private staged file via Simulation's native
        // ReplayWriter; for `steps == 0`, snapshot tick 0 into the staged file after Wilson spawn.
        record_replay: if cfg.steps > 0 {
            staging_guard.as_ref().map(|g| g.staged_path().to_path_buf())
        } else {
            None
        },
        replay_label: replay_label.clone(),
        scenario_id: scenario_id.clone(),
        ..SimConfig::default()
    };

    let mut sim = Simulation::from_loaded_world(sim_cfg, loaded, scripts, anim_catalog)?;
    if let Some(hook) = post_boot_hook {
        hook(&mut sim, staging_guard.as_ref().map(|g| g.staged_path()))?;
    }

    let initial_static_world = if cfg.steps == 0 && staging_guard.is_some() {
        Some(build_static_world(&sim.host().state().borrow()))
    } else {
        None
    };

    let spawn = sim.world_summary().spawn_pos;
    // F-012: Only restore positive saved HP for alive survivors; dead/ghost saves fall back cleanly
    // to fresh Wilson (150 HP) while transparently reporting `player_saved_is_ghost = true` and
    // `player_hp_restored = false`.
    let apply_saved_hp = if !player_saved_is_ghost {
        player_saved_hp.filter(|h| h.is_finite() && *h > 0.0)
    } else {
        None
    };
    let saved_hp_arg: f64 = apply_saved_hp.map(f64::from).unwrap_or(-1.0);

    let (wilson_guid, hp_applied): (u32, bool) = sim
        .host()
        .lua()
        .load(
            r#"
            local sx, sy, sz, saved_hp, equip_lantern = ...
            local w = SpawnPrefab("wilson")
            assert(w, "failed to spawn wilson")
            w.Transform:SetPosition(sx, sy, sz)
            local hp_applied = false
            if saved_hp > 0 and w.components and w.components.health then
                local max_hp = w.components.health.maxhealth or 150
                w.components.health:SetCurrentHealth(math.min(saved_hp, max_hp))
                hp_applied = true
            end
            table.insert(AllPlayers, w)
            ThePlayer = w
            if equip_lantern then
                local lantern = SpawnPrefab("lantern")
                assert(lantern, "failed to spawn lantern")
                assert(w.components.inventory:GiveItem(lantern), "failed to add lantern to Wilson inventory")
                w.components.inventory:Equip(lantern)
                local eq = w.components.inventory:GetEquippedItem(EQUIPSLOTS.HANDS)
                assert(eq == lantern and eq.prefab == "lantern", "failed to equip lantern in Wilson hands slot")
                if lantern.components.machine and not lantern.components.machine:IsOn() then
                    lantern.components.machine:TurnOn()
                end
                local lit = (lantern.Light and lantern.Light:IsEnabled())
                    or (lantern._light and lantern._light:IsValid() and lantern._light.Light and lantern._light.Light:IsEnabled())
                assert(lit, "equipped lantern failed to enable its light emitter")
            end
            return w.GUID, hp_applied
            "#,
        )
        .call((
            spawn.x as f64,
            spawn.y as f64,
            spawn.z as f64,
            saved_hp_arg,
            cfg.equip_lantern,
        ))?;

    let pg = Guid(wilson_guid);
    sim.set_player_guid(Some(pg));
    sim.wake_entity(pg)?;
    sync_enabled_light_emitters(&sim);

    // F-009: Independently verify equipped lantern + active Rust light emitter right after init.
    if cfg.equip_lantern {
        let (init_lit, init_guid) = observe_wilson_lantern_state(&sim, pg)?;
        if !init_lit || init_guid.is_none() {
            return Err(RlError::Sim(
                "equipped lantern does not have an active enabled Rust light emitter after initialization"
                    .to_owned(),
            ));
        }
    }

    let (player_start_pos, player_start_hp) = read_sim_player_pos_and_hp(&sim, pg)?;
    let seeable_tiles_start = sim.host().state().borrow().map_explorer.get_seeable_tile_count();

    if cfg.steps == 0 {
        // Reveal Wilson's initial vision radius at tick 0 so inspection + initial snapshot match
        // live spawn visibility even without advancing simulation ticks.
        {
            let mut st = sim.host().state().borrow_mut();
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
        if let (Some(guard), Some(static_world)) = (staging_guard.as_ref(), initial_static_world) {
            let frame0 = sim.capture_replay_frame()?;
            let meta = ReplayMetadata {
                label: replay_label,
                world_source: world_source_desc,
                shard: shard_to_replay(cfg.shard),
                scenario_id,
                seed: cfg.seed,
                ..ReplayMetadata::default()
            };
            let mut writer = ReplayWriter::create(guard.staged_path(), meta, static_world)?;
            writer.push_frame(&frame0)?;
            writer.finish()?;
        }
    } else {
        for _ in 0..cfg.steps {
            sim.step_tick()?;
        }
        sim.finish_replay()?;
    }

    // F-018: Keep `staging_guard` alive through ALL fallible final observations & summary prep
    // and publish ONCE at the very end only after every fallible operation has succeeded.
    let (player_end_pos, player_end_hp) = read_sim_player_pos_and_hp(&sim, pg)?;
    let (lantern_equipped, lantern_light_guid) = observe_wilson_lantern_state(&sim, pg)?;
    let seeable_tiles_end = sim.host().state().borrow().map_explorer.get_seeable_tile_count();
    let ws = sim.world_summary().clone();
    if let Some(hook) = post_observe_hook {
        hook(&mut sim, staging_guard.as_ref().map(|g| g.staged_path()))?;
    }

    let summary = DstSaveRunSummary {
        shard: ws.shard,
        width: ws.width,
        height: ws.height,
        session_identifier,
        world_cycles: ws.world_cycles,
        world_phase: ws.world_phase,
        world_season: ws.world_season,
        total_source_entities,
        cropped_source_entities,
        hydrated_entities: ws.hydrated_entity_count,
        full_prefabs: ws.hydrated_prefab_count,
        lightweight_records: ws.hydrated_record_count,
        player_session_loaded: cfg.player_path.is_some(),
        player_session_identity_verified,
        player_prefab,
        spawned_prefab: "wilson".to_owned(),
        player_saved_hp,
        player_saved_is_ghost,
        player_hp_restored: hp_applied,
        recorded_maps_total,
        recorded_maps_matched,
        recorded_maps_unmatched,
        recorded_map_inflated_bytes,
        restored_fog_tiles,
        seeable_tiles_start,
        seeable_tiles_end,
        player_start_pos,
        player_end_pos,
        player_start_hp,
        player_end_hp,
        lantern_equipped,
        lantern_light_guid,
        ticks_run: cfg.steps,
        replay_path: cfg.replay_path.clone(),
    };

    if let (Some(guard), Some(dest)) = (staging_guard, cfg.replay_path.as_deref()) {
        guard.publish_no_clobber(dest)?;
    }

    Ok(summary)
}

#[cfg(test)]
mod load_save_unit_tests {
    use super::*;

    struct UnitTempDir(PathBuf);

    impl UnitTempDir {
        fn create(prefix: &str) -> Self {
            use std::sync::atomic::{AtomicU64, Ordering};
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let pid = std::process::id();
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            for _ in 0..64 {
                let s = SEQ.fetch_add(1, Ordering::Relaxed);
                let p = std::env::temp_dir().join(format!("{prefix}_{pid}_{nanos}_{s}"));
                match std::fs::create_dir(&p) {
                    Ok(()) => return Self(p),
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(e) => panic!("failed creating unit temp dir {}: {e}", p.display()),
                }
            }
            panic!("exhausted unit temp dir names");
        }
    }

    impl Drop for UnitTempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// F-019: Matches `rl_tests.rs` strict live-test policy (`DST_REQUIRE_LIVE_TESTS=1` forbids skip).
    fn require_live_tests() -> bool {
        std::env::var("DST_REQUIRE_LIVE_TESTS")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    }

    fn find_scripts_zip() -> Option<PathBuf> {
        if let Ok(p) = std::env::var("DST_SCRIPTS_ZIP") {
            let pb = PathBuf::from(p);
            if pb.is_file() {
                return Some(pb);
            }
        }
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()?
            .parent()?
            .to_path_buf();
        [
            root.join(".local/scripts.zip"),
            root.join("../dst-mcp/.local/scripts.zip"),
        ]
        .into_iter()
        .find(|p| p.is_file())
    }

    fn write_minimal_synth_save(dir: &Path, name: &str, sid: &str) -> PathBuf {
        let tiles = vec![world_tiles::GRASS; 16 * 16];
        let tiles_b64 = dst_world::save_codec::encode_vrsn_u16_grid(&tiles);
        let td_b64 = dst_world::save_codec::encode_vrsn_u16_grid(&vec![0u16; 16 * 16]);
        let lua = format!(
            r#"local tablefunctions = {{}}
tablefunctions["meta_fn"] = function() return {{ session_identifier="{sid}" }} end
tablefunctions["map_fn"] = function() return {{
    prefab="forest", width=16, height=16, has_ocean=true, hideminimap=false,
    tiles="{tiles_b64}", tiledata="{td_b64}", roads={{}},
    topology={{ ids={{}}, nodes={{}}, edges={{}}, overrides={{}} }},
}} end
tablefunctions["ents_multiplayer_portal_fn"] = function() return {{ {{ x=0.0, y=0.0, z=0.0, id=1 }} }} end
return {{ meta=tablefunctions["meta_fn"](), map=tablefunctions["map_fn"]() }}
"#
        );
        let save_path = dir.join(name);
        std::fs::write(
            &save_path,
            dst_world::save_codec::encode_envelope(lua.as_bytes()).unwrap(),
        )
        .unwrap();
        save_path
    }

    fn assert_no_leftover_staging_dirs(dir: &Path, context: &str) {
        let leftover: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| {
                e.file_name()
                    .to_string_lossy()
                    .starts_with(".dst_replay_stage_")
            })
            .collect();
        assert!(
            leftover.is_empty(),
            "{context}: staging directory must be cleaned up on failure, found: {leftover:?}"
        );
    }

    /// Regression for `F-005` + `F-019`: an error occurring AFTER `Simulation::from_loaded_world`
    /// opens and flushes the streaming replay header MUST NOT create `dest` or leave staging dirs.
    #[test]
    fn f005_streaming_failure_after_recorder_open_publishes_nothing_and_cleans_staging() {
        let tmp = UnitTempDir::create("dst_rl_f005_stage");
        let dest = tmp.0.join("must_not_be_published.dstreplay");

        // 1. Offline staging guard drop-on-error / panic check (always runs).
        {
            let guard = ReplayStagingGuard::create_for_dest(&dest).unwrap();
            let stage_dir = guard.dir.clone();
            std::fs::write(guard.staged_path(), b"partial unfinalized header").unwrap();
            assert!(stage_dir.is_dir());
            drop(guard);
            assert!(
                !stage_dir.exists(),
                "ReplayStagingGuard Drop must remove staging directory"
            );
            assert!(
                !dest.exists(),
                "dropping ReplayStagingGuard without publish must not create dest"
            );
        }

        // 2. Full streaming `Simulation::from_loaded_world` failure right after ReplayWriter::create!
        let Some(zip_path) = find_scripts_zip() else {
            if require_live_tests() {
                panic!("DST_REQUIRE_LIVE_TESTS=1 forbids skipping F-005 streaming failure test: scripts.zip not found");
            }
            return;
        };
        let save_path = write_minimal_synth_save(&tmp.0, "f005_save", "F005TESTSID00001");
        let cfg = DstSaveRunConfig {
            save_path,
            player_path: None,
            shard: ShardKind::Surface,
            scripts_zip: zip_path,
            data_dir: None,
            require_real_anims: require_live_tests(),
            population: SavePopulationMode::Roi,
            roi_radius: 32.0,
            steps: 5,
            seed: 42,
            equip_lantern: false,
            replay_path: Some(dest.clone()),
        };

        let hook = |_sim: &mut Simulation, staged: Option<&Path>| -> Result<(), RlError> {
            let sp = staged.expect("F-019: staged replay path must be present");
            let meta = std::fs::metadata(sp)
                .expect("F-019: streaming ReplayWriter must create staged file before hook");
            assert!(
                meta.is_file() && meta.len() >= 64,
                "F-019: staged streaming replay must contain flushed header (>=64B), got {}B",
                meta.len()
            );
            Err(RlError::Sim(
                "injected post-recorder streaming init failure".to_owned(),
            ))
        };
        let err = run_dst_save_session_inner(&cfg, Some(&hook), None).unwrap_err();
        assert!(
            matches!(err, RlError::Sim(ref m) if m.contains("injected post-recorder")),
            "expected injected failure, got {err:?}"
        );
        assert!(
            !dest.exists(),
            "F-005: destination replay must NOT exist after post-recorder streaming failure"
        );
        assert_no_leftover_staging_dirs(&tmp.0, "F-005");
    }

    /// Regression for `F-018` + `F-019`: a failure during final player/lantern observation AFTER
    /// replay finalization MUST leave `dest` absent and clean up the staging dir for BOTH
    /// streaming (`steps > 0`) and tick-0 (`steps == 0`) branches so retries stay no-clobber!
    #[test]
    fn f018_final_observation_failure_after_replay_finalize_publishes_nothing_and_cleans_staging() {
        let Some(zip_path) = find_scripts_zip() else {
            if require_live_tests() {
                panic!("DST_REQUIRE_LIVE_TESTS=1 forbids skipping F-018 final observation test: scripts.zip not found");
            }
            return;
        };
        let tmp = UnitTempDir::create("dst_rl_f018_final_obs");
        let save_path = write_minimal_synth_save(&tmp.0, "f018_save", "F018TESTSID00001");

        for steps in [0u32, 3u32] {
            let dest = tmp.0.join(format!("f018_steps_{steps}.dstreplay"));
            let dest_for_hook = dest.clone();
            let cfg = DstSaveRunConfig {
                save_path: save_path.clone(),
                player_path: None,
                shard: ShardKind::Surface,
                scripts_zip: zip_path.clone(),
                data_dir: None,
                require_real_anims: require_live_tests(),
                population: SavePopulationMode::Roi,
                roi_radius: 32.0,
                steps,
                seed: 42,
                equip_lantern: false,
                replay_path: Some(dest.clone()),
            };

            let obs_hook = |_sim: &mut Simulation, staged: Option<&Path>| -> Result<(), RlError> {
                let sp = staged.expect("F-018: staged path must remain alive until after final observations");
                let rdr = dst_replay::ReplayReader::open(sp)
                    .expect("F-018: staged replay must already be finalized before final observation hook");
                assert!(rdr.total_ticks() >= 1);
                assert!(
                    !dest_for_hook.exists(),
                    "F-018 (steps={steps}): dest must NOT be published before final observations finish"
                );
                Err(RlError::Lua(format!(
                    "injected final observation failure at steps={steps}"
                )))
            };

            let err = run_dst_save_session_inner(&cfg, None, Some(&obs_hook)).unwrap_err();
            assert!(
                matches!(err, RlError::Lua(ref m) if m.contains("injected final observation failure")),
                "F-018 (steps={steps}): expected injected final observation error, got {err:?}"
            );
            assert!(
                !dest.exists(),
                "F-018 (steps={steps}): destination replay must NOT exist after final observation failure"
            );
            assert_no_leftover_staging_dirs(&tmp.0, &format!("F-018 steps={steps}"));
        }
    }
}
