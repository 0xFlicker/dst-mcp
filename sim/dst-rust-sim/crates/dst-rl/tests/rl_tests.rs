use std::ffi::OsString;
use std::io::{Read, Write};
use std::mem::MaybeUninit;
use std::net::TcpListener;
use std::path::PathBuf;
use std::thread;

use dst_core::{klei_hash, Guid, Vec3, PLAYER_REVEAL_RADIUS};
use dst_replay::ReplayReader;
use dst_rl::{
    clamp_click_to_range, client_rpc_to_sim_rpc, compute_geodesic_tiles,
    create_isolated_client_lua, dispatch_client_rpc, dst_pool_create, dst_pool_destroy,
    dst_pool_id_ptr, dst_pool_mask_ptr, dst_pool_obs_ptr, dst_pool_obs_spec, dst_pool_reset,
    dst_pool_step, encode_native_v1, encode_native_v1_into, extract_frontiers_from_explorer,
    extract_native_zero_cheat_view, is_loopback_http_url, parse_map_predict_response,
    resolve_explicit_scripts_zip, run_dst_save_session, run_mapunet_sim_trial, run_native_sim_trial,
    spawn_mapunet_sim_world_with_options, spawn_native_sim_world, translate_native_action,
    validate_native_masks, ClientEntitySnap, ClientInvSlot, ClientRecipeSnap, ClientRpc,
    DstPoolObsSpec, DstSaveRunConfig, EquipSlotKind, FoodTypeKind, FuelTypeKind,
    HeuristicFrontierOracle, HttpMapUNetOracle, InvSlotKind, LatencyConfig, LocalObstacle,
    LuaMobileUNetOracle, MapOracle, MapPredictRequest, MapPredictResponse, NativeAction,
    NativeScenario, NativeVerb, ObsDelayRing, PoolScenario, PrimaryActionKind, RankedFrontier,
    RlError, RpcDelayQueue, SavePopulationMode, SimPool, SimPoolConfig, TargetPrediction,
    TaskConditioning, TaskMode, VisitedBranch, WitnessedPoiMemory, ZeroCheatView,
    DEFAULT_ENTITY_OBS_RANGE, MAX_CLICK_RANGE, MAX_POOL_ENVS, NATIVE_V1_ENT_FEAT_DIM,
    NATIVE_V1_FLAT_ID_DIM, NATIVE_V1_FLAT_MASK_DIM, NATIVE_V1_FLAT_OBS_DIM,
    NATIVE_V1_ID_ENT_ANIM_OFFSET, NATIVE_V1_ID_ENT_PREFAB_OFFSET, NATIVE_V1_ID_INV_PREFAB_OFFSET,
    NATIVE_V1_ID_REC_NAME_OFFSET, NATIVE_V1_INV_FEAT_DIM, NATIVE_V1_MASK_CRAFT_OFFSET, NATIVE_V1_MASK_INV_APPLY_INV_OFFSET,
    NATIVE_V1_MASK_INV_APPLY_WORLD_OFFSET, NATIVE_V1_MASK_INV_DROP_OFFSET,
    NATIVE_V1_MASK_INV_EQUIP_OFFSET, NATIVE_V1_MASK_INV_USE_OFFSET, NATIVE_V1_MASK_MOVE_OFFSET,
    NATIVE_V1_MASK_VERB_OFFSET, NATIVE_V1_MASK_WORLD_PRIMARY_OFFSET,
    NATIVE_V1_MASK_WORLD_SECONDARY_OFFSET, NATIVE_V1_MAX_ENT_SLOTS, NATIVE_V1_MAX_INV_SLOTS,
    NATIVE_V1_OBS_ENT_OFFSET, NATIVE_V1_OBS_INV_OFFSET, NATIVE_V1_OBS_REC_OFFSET,
    NATIVE_V1_RAY_RANGE, NATIVE_V1_REC_FEAT_DIM, NATIVE_V1_SCHEMA_VERSION,
};
use dst_world::{
    world_tiles, GroundCreep, LightEmitter, LightWorld, MapExplorer, NpzMapData, RoadManager,
    RoadPolyline, ShardKind, WorldMap, TAXONOMY_HASH,
};

/// F-053: Honors `DST_REQUIRE_LIVE_TESTS=1` (or `true`) consistently with `dst-sim/tests/parity_suite.rs`
/// so required-live verification fails loudly instead of silently skipping when prerequisites are missing.
fn require_live_tests() -> bool {
    std::env::var("DST_REQUIRE_LIVE_TESTS")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

fn skip_or_fail_live(reason: &str) {
    if require_live_tests() {
        panic!("DST_REQUIRE_LIVE_TESTS=1 forbids skipping: {reason}");
    }
    eprintln!("SKIP {reason}");
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn resolve_dst_mcp_root_from(root: &std::path::Path) -> PathBuf {
    if let Some(enclosing) = root.parent().and_then(|p| p.parent()) {
        if enclosing.join("mod/scripts/dst_mcp").is_dir() {
            return enclosing.to_path_buf();
        }
    }
    root.parent().unwrap().join("dst-mcp")
}

fn sibling_dst_mcp_root() -> PathBuf {
    resolve_dst_mcp_root_from(&repo_root())
}

#[test]
fn test_resolve_dst_mcp_root_handles_colocated_and_standalone_with_grandparent_dot_local() {
    let tmp = OwnedTempDir::create_unique("dst-rl-root-resolve");
    let home = tmp.path().join("home");
    std::fs::create_dir_all(home.join(".local")).unwrap();
    let standalone_root = home.join("dev/dst-rust-sim");
    let sibling_mcp = home.join("dev/dst-mcp");
    std::fs::create_dir_all(&standalone_root).unwrap();
    std::fs::create_dir_all(sibling_mcp.join("mod/scripts/dst_mcp")).unwrap();
    assert_eq!(resolve_dst_mcp_root_from(&standalone_root), sibling_mcp);

    let colocated_root = sibling_mcp.join("sim/dst-rust-sim");
    std::fs::create_dir_all(&colocated_root).unwrap();
    assert_eq!(resolve_dst_mcp_root_from(&colocated_root), sibling_mcp);
}

fn find_scripts_zip() -> Option<PathBuf> {
    let explicit = std::env::var_os("DST_SCRIPTS_ZIP");
    let root = repo_root();
    let fb0 = root.join(".local/scripts.zip");
    let fb1 = sibling_dst_mcp_root().join(".local/scripts.zip");
    resolve_explicit_scripts_zip(explicit, &[fb0.as_path(), fb1.as_path()])
        .unwrap_or_else(|e| panic!("{e}"))
}

/// Exclusively created temporary directory owned solely by a single test (`F-071`).
/// Uses atomic `std::fs::create_dir` (never `create_dir_all`), panicking if creation fails,
/// so `Drop` can only ever remove the exact directory created by this guard.
struct OwnedTempDir(PathBuf);

impl OwnedTempDir {
    fn create_unique(prefix: &str) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let pid = std::process::id();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        for _ in 0..64 {
            let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
            let candidate = std::env::temp_dir().join(format!("{prefix}_{pid}_{nanos}_{seq}"));
            match std::fs::create_dir(&candidate) {
                Ok(()) => return Self(candidate),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!(
                    "failed to exclusively create unique temp dir {}: {e}",
                    candidate.display()
                ),
            }
        }
        panic!("exhausted unique temp dir attempts for prefix {prefix}");
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for OwnedTempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

// =========================================================================
// 1. ZeroCheatView: Fog Gating, Darkness/NV, 20u Rays & v1.0 Final Encoding
// =========================================================================

#[test]
fn test_zero_cheat_fog_gating_darkness_nv_and_20u_rays() {
    let map = WorldMap::new(32, 32, world_tiles::GRASS);
    let roads = RoadManager::new();
    let creep = GroundCreep::new(32, 32);
    let mut lights = LightWorld::new_dark();
    lights.upsert_emitter(LightEmitter {
        guid: Guid(1),
        enabled: true,
        pos: Vec3::new(10.0, 0.0, 0.0),
        radius: 2.0,
        intensity: 0.65,
        falloff: 0.7,
        colour: [1.0, 1.0, 1.0],
        disable_on_scene_removal: true,
    });

    // Reveal ONLY around (0, 0) with radius 12u (3 tiles).
    let mut explorer = MapExplorer::new(32, 32);
    explorer.reveal_area(&map, Vec3::ZERO, 12.0);
    let pois = vec![
        (Vec3::new(4.0, 0.0, 0.0), "pighouse"),
        (Vec3::new(40.0, 0.0, 0.0), "pigking"),
    ];
    let (rev_tiles, wit_pois) =
        ZeroCheatView::collect_fog_gated_map_state(&map, &roads, &explorer, &pois);
    assert!(!rev_tiles.is_empty());
    assert!(rev_tiles
        .iter()
        .all(|t| explorer.is_tile_seeable(t.tx as i32, t.ty as i32)));
    assert_eq!(wit_pois.len(), 1);
    assert_eq!(wit_pois[0].prefab, "pighouse");

    // Darkness vs molehat nightvision visibility (`F-004`: NO 2u dark proximity exception; `F-024`: 34u cap).
    let pitch_dark = LightWorld::new_dark();
    assert!(!ZeroCheatView::can_see_point(
        &pitch_dark,
        Vec3::ZERO,
        Vec3::new(1.0, 0.0, 0.0)
    ));
    assert!(ZeroCheatView::can_see_point(
        &lights,
        Vec3::ZERO,
        Vec3::new(6.0, 0.0, 0.0)
    ));
    assert!(!ZeroCheatView::can_see_point(
        &lights,
        Vec3::ZERO,
        Vec3::new(-20.0, 0.0, 0.0)
    ));
    assert!(ZeroCheatView::can_see_point_with_nv(
        &lights,
        Vec3::ZERO,
        Vec3::new(-25.0, 0.0, 0.0),
        true
    ));
    assert!(!ZeroCheatView::can_see_point_with_nv(
        &lights,
        Vec3::ZERO,
        Vec3::new(-(DEFAULT_ENTITY_OBS_RANGE + 2.0), 0.0, 0.0),
        true
    ));

    // 20u clr8: E blocked by obstacle at (3,0,r=1), W clear to 20.0u.
    let obstacles = [LocalObstacle {
        x: 3.0,
        z: 0.0,
        radius: 1.0,
    }];
    let clr8 = ZeroCheatView::compute_clr8(&map, 0.0, 0.0, &obstacles);
    assert!(clr8[0] <= 2.0);
    assert!((clr8[4] - NATIVE_V1_RAY_RANGE).abs() < 1e-4);

    // 20u light8: emitter at (+6, 0) illuminates E ray far more than W ray; nightvision sets all 1.0!
    let l8 = ZeroCheatView::compute_light8(&lights, 0.0, 0.0, false);
    assert!(l8[0] > 0.25 && l8[4] < 0.05 && l8[0] > l8[4]);
    let l8_nv = ZeroCheatView::compute_light8(&lights, 0.0, 0.0, true);
    assert!(l8_nv.iter().all(|&v| (v - 1.0).abs() < 1e-5));

    // 20u web8: hazard circle `(10, 0, r=5)` blocks E ray near 5/20 = 0.25 while W stays 1.0!
    let w8 = ZeroCheatView::compute_web8(&map, &creep, 0.0, 0.0, &[(10.0, 0.0, 5.0)]);
    assert!(w8[0] < 0.30 && (w8[4] - 1.0).abs() < 1e-5);
}

#[test]
fn test_native_v1_engine_derived_inventory_task_mode_and_ent_features() {
    let mut view = ZeroCheatView::default();
    view.player.has_overflow_container = true;
    view.player.free_main_slots = 11;
    view.player.free_overflow_slots = 13;
    view.player.has_nightvision = true;
    view.player.task = TaskConditioning {
        mode: TaskMode::EvadeEscape,
        waypoint: Some([16.0, -16.0]),
    };
    view.env.season_index = 2; // spring
    view.env.is_raining = true;
    view.env.clr8 = [20.0; 8];
    view.env.light8 = [0.5; 8];
    view.env.web8 = [0.75; 8];

    // Hands: axe (CHOP bit 0), Head: molehat (`has_nightvision == true`), Main: blue_cap_cooked (-3 HP),
    // perogies (meat + aggro), lightbulb (Cave), log (Burnable), Overflow[18]: dragonpie!
    view.inv[0] = Some(ClientInvSlot {
        guid: Guid(10),
        slot_kind: InvSlotKind::Hands,
        prefab: "axe".to_owned(),
        prefab_hash: klei_hash("axe"),
        count: 1,
        max_stack: 1,
        pct: 0.8,
        is_equippable: true,
        equip_slot: EquipSlotKind::Hands,
        weapon_dmg: 27.2,
        weapon_range: 2.0,
        speed_mult: 1.0,
        tool_mask: 0x01,
        equip_action: Some("UNEQUIP".to_owned()),
        ..ClientInvSlot::default()
    });
    view.inv[1] = Some(ClientInvSlot {
        guid: Guid(11),
        slot_kind: InvSlotKind::Head,
        prefab: "molehat".to_owned(),
        prefab_hash: klei_hash("molehat"),
        count: 1,
        max_stack: 1,
        pct: 0.7,
        is_equippable: true,
        equip_slot: EquipSlotKind::Head,
        has_nightvision: true,
        speed_mult: 1.0,
        equip_action: Some("UNEQUIP".to_owned()),
        ..ClientInvSlot::default()
    });
    view.inv[3] = Some(ClientInvSlot {
        guid: Guid(12),
        slot_kind: InvSlotKind::Main,
        prefab: "blue_cap_cooked".to_owned(),
        prefab_hash: klei_hash("blue_cap_cooked"),
        count: 2,
        max_stack: 40,
        pct: 0.9,
        is_edible: true,
        food_type: FoodTypeKind::Veggie,
        eat_hp: -3.0,
        eat_sanity: 10.0,
        speed_mult: 1.0,
        use_action: Some("EAT".to_owned()),
        ..ClientInvSlot::default()
    });
    view.inv[4] = Some(ClientInvSlot {
        guid: Guid(13),
        slot_kind: InvSlotKind::Main,
        prefab: "perogies".to_owned(),
        prefab_hash: klei_hash("perogies"),
        count: 3,
        max_stack: 40,
        pct: 0.75,
        is_edible: true,
        food_type: FoodTypeKind::Meat,
        is_meat_aggro: true,
        eat_hp: 40.0,
        eat_hunger: 37.5,
        eat_sanity: 5.0,
        speed_mult: 1.0,
        use_action: Some("EAT".to_owned()),
        ..ClientInvSlot::default()
    });
    view.inv[5] = Some(ClientInvSlot {
        guid: Guid(14),
        slot_kind: InvSlotKind::Main,
        prefab: "lightbulb".to_owned(),
        prefab_hash: klei_hash("lightbulb"),
        count: 4,
        max_stack: 40,
        pct: 1.0,
        fuel_type: FuelTypeKind::Cave,
        fuel_value: 90.0,
        speed_mult: 1.0,
        ..ClientInvSlot::default()
    });
    view.inv[6] = Some(ClientInvSlot {
        guid: Guid(15),
        slot_kind: InvSlotKind::Main,
        prefab: "log".to_owned(),
        prefab_hash: klei_hash("log"),
        count: 5,
        max_stack: 20,
        pct: 1.0,
        fuel_type: FuelTypeKind::Burnable,
        fuel_value: 45.0,
        speed_mult: 1.0,
        ..ClientInvSlot::default()
    });
    view.inv[18] = Some(ClientInvSlot {
        guid: Guid(16),
        slot_kind: InvSlotKind::Overflow,
        prefab: "dragonpie".to_owned(),
        prefab_hash: klei_hash("dragonpie"),
        count: 1,
        max_stack: 40,
        pct: 1.0,
        is_edible: true,
        food_type: FoodTypeKind::Veggie,
        eat_hp: 40.0,
        eat_hunger: 75.0,
        eat_sanity: 5.0,
        speed_mult: 1.0,
        use_action: Some("EAT".to_owned()),
        ..ClientInvSlot::default()
    });

    // World entities: aggroed spider + dormant spiderden with effect_radius = 9.0u!
    view.entities.push(ClientEntitySnap {
        guid: Guid(200),
        prefab: "spider".to_owned(),
        prefab_hash: klei_hash("spider"),
        anim: "walk_loop".to_owned(),
        anim_hash: klei_hash("walk_loop"),
        anim_frame: 6,
        x: 4.0,
        z: -3.0,
        phys_radius: 0.5,
        effect_radius: 0.5,
        moving: true,
        is_hostile: true,
        is_aggroed: true,
        has_combat: true,
        is_monster: true,
        primary_action: Some("ATTACK".to_owned()),
        primary_kind: PrimaryActionKind::Attack,
        ..ClientEntitySnap::default()
    });
    view.entities.push(ClientEntitySnap {
        guid: Guid(201),
        prefab: "spiderden_2".to_owned(),
        prefab_hash: klei_hash("spiderden_2"),
        x: 8.0,
        z: 0.0,
        phys_radius: 1.0,
        effect_radius: 9.0,
        is_hostile: true,
        is_aggroed: false,
        is_hazard_or_web: true,
        ..ClientEntitySnap::default()
    });
    view.recipes.push(ClientRecipeSnap {
        name: "torch".to_owned(),
        name_hash: klei_hash("torch"),
        can_build: true,
        knows_recipe: true,
        num_ingredients: 2,
        is_light_or_fire: true,
        ..ClientRecipeSnap::default()
    });

    view.masks.world_primary_mask[0] = 1;
    view.masks.inv_equip_mask[0] = 1;
    view.masks.inv_equip_actions[0] = Some("UNEQUIP".to_owned());
    view.masks.inv_equip_mask[1] = 1;
    view.masks.inv_equip_actions[1] = Some("UNEQUIP".to_owned());
    view.masks.inv_use_mask[3] = 1;
    view.masks.inv_use_actions[3] = Some("EAT".to_owned());
    view.masks.inv_use_mask[4] = 1;
    view.masks.inv_use_actions[4] = Some("EAT".to_owned());
    view.masks.inv_use_mask[18] = 1;
    view.masks.inv_use_actions[18] = Some("EAT".to_owned());
    view.masks.inv_drop_mask[0] = 1;
    view.masks.craft_mask[0] = 1;
    view.masks.recompute_verb_mask();

    let enc = encode_native_v1(&view);
    assert_eq!(enc.obs.len(), NATIVE_V1_FLAT_OBS_DIM);
    assert_eq!(enc.ids.len(), NATIVE_V1_FLAT_ID_DIM);
    assert_eq!(enc.masks.len(), NATIVE_V1_FLAT_MASK_DIM);
    assert!(enc.obs.iter().all(|v| v.is_finite()));
    assert!(enc.masks.iter().all(|&b| b <= 1));

    // self_obs[29] = has_nightvision, [38] = spring, [40] = raining, [43] = EvadeEscape,
    // [46..50] = waypoint (1.0, 0.5, -0.5, hypot(16,-16)/32), [50] = has_torch_toss, [51..75] = clr8/light8/web8!
    assert_eq!(enc.obs[29], 1.0);
    assert_eq!(enc.obs[38], 1.0);
    assert_eq!(enc.obs[40], 1.0);
    assert_eq!(enc.obs[43], 1.0);
    assert_eq!(enc.obs[46], 1.0);
    assert!((enc.obs[47] - 0.5).abs() < 1e-5);
    assert!((enc.obs[48] - (-0.5)).abs() < 1e-5);
    assert!((enc.obs[49] - (16.0f32.hypot(-16.0) / 32.0)).abs() < 1e-5);
    assert_eq!(enc.obs[50], 0.0); // has_torch_toss
    assert!((enc.obs[51] - 1.0).abs() < 1e-5); // clr8[0]
    assert!((enc.obs[59] - 0.5).abs() < 1e-5); // light8[0]
    assert!((enc.obs[67] - 0.75).abs() < 1e-5); // web8[0]

    let inv_row = |slot: usize| -> &[f32] {
        let off = NATIVE_V1_OBS_INV_OFFSET + slot * NATIVE_V1_INV_FEAT_DIM;
        &enc.obs[off..off + NATIVE_V1_INV_FEAT_DIM]
    };
    assert_eq!(inv_row(0)[1], 1.0);
    assert!((inv_row(0)[25] - (1.0 / 31.0)).abs() < 1e-5); // tool_mask / 31
    assert_eq!(inv_row(1)[31], 1.0); // molehat has_nightvision!
    assert!((inv_row(3)[15] - (-3.0 / 50.0)).abs() < 1e-5); // blue_cap_cooked negative eat_hp!
    assert_eq!(inv_row(4)[10], 1.0); // Meat
    assert_eq!(inv_row(4)[13], 1.0); // is_meat_aggro
    assert!((inv_row(5)[28] - 0.50).abs() < 1e-5); // Cave fuel
    assert!((inv_row(6)[28] - 0.25).abs() < 1e-5); // Burnable fuel
    assert_eq!(inv_row(18)[5], 1.0); // Overflow slot
    assert!((inv_row(18)[15] - 0.8).abs() < 1e-5); // dragonpie +40 HP

    assert_eq!(enc.ids[NATIVE_V1_ID_INV_PREFAB_OFFSET + 1], klei_hash("molehat"));
    assert_eq!(enc.ids[NATIVE_V1_ID_INV_PREFAB_OFFSET + 18], klei_hash("dragonpie"));
    assert_eq!(enc.ids[NATIVE_V1_ID_ENT_PREFAB_OFFSET], klei_hash("spider"));
    assert_eq!(enc.ids[NATIVE_V1_ID_ENT_ANIM_OFFSET], klei_hash("walk_loop"));
    assert_eq!(enc.ids[NATIVE_V1_ID_REC_NAME_OFFSET], klei_hash("torch"));

    // Entity 0 (aggroed spider) vs Entity 1 (dormant spiderden_2 with effect_radius 9.0u).
    let ent0 = &enc.obs[NATIVE_V1_OBS_ENT_OFFSET..NATIVE_V1_OBS_ENT_OFFSET + NATIVE_V1_ENT_FEAT_DIM];
    let ent1 = &enc.obs[NATIVE_V1_OBS_ENT_OFFSET + NATIVE_V1_ENT_FEAT_DIM
        ..NATIVE_V1_OBS_ENT_OFFSET + 2 * NATIVE_V1_ENT_FEAT_DIM];
    assert_eq!(ent0[13], 1.0); // is_hostile
    assert_eq!(ent0[14], 1.0); // is_aggroed
    assert_eq!(ent0[30], 1.0); // can_primary_or_secondary
    assert!((ent0[31] - 0.2).abs() < 1e-5); // Attack
    assert_eq!(ent1[13], 1.0); // is_hostile
    assert_eq!(ent1[14], 0.0); // NOT aggroed
    assert!((ent1[27] - 0.9).abs() < 1e-5); // effect_radius 9.0 / 10.0 = 0.9!
    assert_eq!(ent1[29], 1.0); // is_hazard_or_web

    let rec0 = &enc.obs[NATIVE_V1_OBS_REC_OFFSET..NATIVE_V1_OBS_REC_OFFSET + NATIVE_V1_REC_FEAT_DIM];
    assert_eq!(rec0[0], 1.0);
    assert_eq!(rec0[1], 1.0);
    assert_eq!(rec0[4], 1.0);

    let mut short_obs = vec![0.0f32; NATIVE_V1_FLAT_OBS_DIM - 1];
    let mut ids = vec![0u32; NATIVE_V1_FLAT_ID_DIM];
    let mut masks = vec![0u8; NATIVE_V1_FLAT_MASK_DIM];
    assert!(matches!(
        encode_native_v1_into(&view, &mut short_obs, &mut ids, &mut masks),
        Err(RlError::InvalidArg(_))
    ));
}

// =========================================================================
// 2. Lag-Comp-OFF FIFO Queue, ObsDelayRing & Native 9-Verb Translator
// =========================================================================

#[test]
fn test_lag_comp_off_fifo_queue_obs_ring_and_native_9_verb_translator() {
    let mut q0 = RpcDelayQueue::new(LatencyConfig::headless_zero(), 7);
    assert_eq!(q0.enqueue(10, ClientRpc::StopWalking), 10);
    let mut due = Vec::new();
    q0.drain_due(10, &mut due);
    assert_eq!(due.len(), 1);
    assert_eq!(due[0].rpc, ClientRpc::StopWalking);

    let cfg = LatencyConfig {
        rtt_mean_ms: 180.0,
        rtt_jitter_ms: 60.0,
        obs_delay_ticks: 3,
    };
    let mut q = RpcDelayQueue::new(cfg, 12345);
    let mut prev_deliver = 0u64;
    for t in 0..100u64 {
        let d = q.enqueue(t, ClientRpc::DirectWalking { dx: 1.0, dz: 0.0 });
        assert!(d >= prev_deliver && d >= t);
        prev_deliver = d;
    }
    let mut drained = Vec::new();
    for t in 0..=(prev_deliver + 5) {
        q.drain_due(t, &mut drained);
    }
    assert_eq!(drained.len(), 100);
    for w in drained.windows(2) {
        assert!(w[0].enqueued_tick < w[1].enqueued_tick);
        assert!(w[0].deliver_tick <= w[1].deliver_tick);
    }

    let mut ring = ObsDelayRing::new(3);
    for t in 0..=10u64 {
        ring.push(t, t);
        if t % 2 == 0 {
            assert_eq!(*ring.read_at(t).unwrap(), t.saturating_sub(3));
        }
    }

    let (cx, cz) = clamp_click_to_range(0.0, 0.0, 200.0, 0.0);
    assert!(cx <= MAX_CLICK_RANGE && cz == 0.0);

    // Build view with ALL 9 verbs enabled cleanly.
    let mut view = ZeroCheatView::default();
    view.inv[0] = Some(ClientInvSlot {
        guid: Guid(100),
        slot_kind: InvSlotKind::Hands,
        prefab: "lantern".to_owned(),
        accepts_fuel_type: FuelTypeKind::Cave,
        accepts_fuel_tags: vec!["CAVE".to_owned()],
        pct: 0.5,
        is_equippable: true,
        equip_slot: EquipSlotKind::Hands,
        equip_action: Some("UNEQUIP".to_owned()),
        ..ClientInvSlot::default()
    });
    view.inv[1] = Some(ClientInvSlot {
        guid: Guid(101),
        slot_kind: InvSlotKind::Head,
        prefab: "minerhat".to_owned(),
        accepts_fuel_type: FuelTypeKind::Cave,
        accepts_fuel_tags: vec!["CAVE".to_owned()],
        pct: 0.5,
        is_equippable: true,
        equip_slot: EquipSlotKind::Head,
        equip_action: Some("UNEQUIP".to_owned()),
        ..ClientInvSlot::default()
    });
    view.inv[3] = Some(ClientInvSlot {
        guid: Guid(103),
        slot_kind: InvSlotKind::Main,
        prefab: "lightbulb".to_owned(),
        fuel_type: FuelTypeKind::Cave,
        fuel_tag: Some("CAVE".to_owned()),
        is_edible: true,
        use_action: Some("EAT".to_owned()),
        ..ClientInvSlot::default()
    });
    view.inv[4] = Some(ClientInvSlot {
        guid: Guid(104),
        slot_kind: InvSlotKind::Main,
        prefab: "log".to_owned(),
        fuel_type: FuelTypeKind::Burnable,
        fuel_tag: Some("BURNABLE".to_owned()),
        ..ClientInvSlot::default()
    });
    view.inv[5] = Some(ClientInvSlot {
        guid: Guid(105),
        slot_kind: InvSlotKind::Main,
        prefab: "axe".to_owned(),
        is_equippable: true,
        equip_slot: EquipSlotKind::Hands,
        equip_action: Some("EQUIP".to_owned()),
        ..ClientInvSlot::default()
    });
    view.entities.push(ClientEntitySnap {
        guid: Guid(200),
        prefab: "lantern".to_owned(),
        x: 2.0,
        z: 0.0,
        accepts_fuel_type: FuelTypeKind::Cave,
        accepts_fuel_tags: vec!["CAVE".to_owned()],
        light_radius: 5.5,
        primary_action: Some("PICKUP".to_owned()),
        primary_kind: PrimaryActionKind::Pickup,
        secondary_action: Some("TURNOFF".to_owned()),
        ..ClientEntitySnap::default()
    });
    view.entities.push(ClientEntitySnap {
        guid: Guid(201),
        prefab: "campfire".to_owned(),
        x: -2.0,
        z: 0.0,
        accepts_fuel_type: FuelTypeKind::Burnable,
        accepts_fuel_tags: vec!["BURNABLE".to_owned()],
        light_radius: 4.5,
        ..ClientEntitySnap::default()
    });
    view.recipes.push(ClientRecipeSnap {
        name: "torch".to_owned(),
        name_hash: klei_hash("torch"),
        can_build: true,
        knows_recipe: true,
        num_ingredients: 2,
        is_light_or_fire: true,
        ..ClientRecipeSnap::default()
    });

    view.masks.world_primary_mask[0] = 1;
    view.masks.world_secondary_mask[0] = 1;
    view.masks.inv_equip_mask[0] = 1;
    view.masks.inv_equip_actions[0] = Some("UNEQUIP".to_owned());
    view.masks.inv_equip_mask[5] = 1;
    view.masks.inv_equip_actions[5] = Some("EQUIP".to_owned());
    view.masks.inv_use_mask[3] = 1;
    view.masks.inv_use_actions[3] = Some("EAT".to_owned());
    view.masks.inv_drop_mask[0] = 1;
    view.masks.inv_apply_inv_mask[3 * 32] = 1;
    view.masks.inv_apply_inv_actions.insert((3, 0), "ADDFUEL".to_owned());
    view.masks.inv_apply_inv_mask[3 * 32 + 1] = 1;
    view.masks.inv_apply_inv_actions.insert((3, 1), "ADDFUEL".to_owned());
    view.masks.inv_apply_world_mask[3 * 32] = 1;
    view.masks.inv_apply_world_actions.insert((3, 0), "ADDFUEL".to_owned());
    view.masks.inv_apply_world_mask[4 * 32 + 1] = 1;
    view.masks.inv_apply_world_actions.insert((4, 1), "ADDFUEL".to_owned());
    view.masks.craft_mask[0] = 1;
    view.masks.recompute_verb_mask();

    // Verb 0: NONE (move active)
    assert!(NativeVerb::None.is_move_active());
    assert_eq!(
        translate_native_action(&NativeAction::move_only(1), &view).unwrap(),
        vec![ClientRpc::DirectWalking { dx: 1.0, dz: 0.0 }]
    );

    // Verb 1: WORLD_PRIMARY (buffered -> move inactive)
    assert!(!NativeVerb::WorldPrimary.is_move_active());
    assert_eq!(
        translate_native_action(
            &NativeAction {
                move_dir: 1,
                verb: NativeVerb::WorldPrimary as u8,
                arg1: 0,
                arg2: 0
            },
            &view
        )
        .unwrap(),
        vec![ClientRpc::LeftClick {
            action: "PICKUP".to_owned(),
            x: 2.0,
            z: 0.0,
            target: Some(Guid(200)),
        }]
    );

    // Verb 2: WORLD_SECONDARY (buffered -> move inactive)
    assert!(!NativeVerb::WorldSecondary.is_move_active());
    assert_eq!(
        translate_native_action(
            &NativeAction {
                move_dir: 3,
                verb: NativeVerb::WorldSecondary as u8,
                arg1: 0,
                arg2: 0
            },
            &view
        )
        .unwrap(),
        vec![ClientRpc::RightClick {
            action: "TURNOFF".to_owned(),
            x: 2.0,
            z: 0.0,
            target: Some(Guid(200)),
        }]
    );

    // Verb 3: INV_EQUIP (INSTANT -> move active: emits DirectWalking + UseItemFromInvTile!)
    assert!(NativeVerb::InvEquip.is_move_active());
    assert_eq!(
        translate_native_action(
            &NativeAction {
                move_dir: 1,
                verb: NativeVerb::InvEquip as u8,
                arg1: 5,
                arg2: 0
            },
            &view
        )
        .unwrap(),
        vec![
            ClientRpc::DirectWalking { dx: 1.0, dz: 0.0 },
            ClientRpc::UseItemFromInvTile {
                action: "EQUIP".to_owned(),
                item_guid: Guid(105)
            }
        ]
    );

    // Verb 4: INV_USE (BUFFERED -> move inactive: suppresses DirectWalking!)
    assert!(!NativeVerb::InvUse.is_move_active());
    assert_eq!(
        translate_native_action(
            &NativeAction {
                move_dir: 1,
                verb: NativeVerb::InvUse as u8,
                arg1: 3,
                arg2: 0
            },
            &view
        )
        .unwrap(),
        vec![ClientRpc::UseItemFromInvTile {
            action: "EAT".to_owned(),
            item_guid: Guid(103)
        }]
    );

    // Verb 5: INV_DROP (INSTANT -> move active!)
    assert!(NativeVerb::InvDrop.is_move_active());
    assert_eq!(
        translate_native_action(
            &NativeAction {
                move_dir: 0,
                verb: NativeVerb::InvDrop as u8,
                arg1: 0,
                arg2: 0
            },
            &view
        )
        .unwrap(),
        vec![
            ClientRpc::StopWalking,
            ClientRpc::DropItemFromInvTile {
                item_guid: Guid(100),
                single: true
            }
        ]
    );

    // Verb 6: INV_APPLY_INV (buffered -> dst first, src second!)
    assert!(!NativeVerb::InvApplyInv.is_move_active());
    assert_eq!(
        translate_native_action(
            &NativeAction {
                move_dir: 2,
                verb: NativeVerb::InvApplyInv as u8,
                arg1: 3,
                arg2: 0
            },
            &view
        )
        .unwrap(),
        vec![ClientRpc::ControllerUseItemOnItemFromInvTile {
            action: "ADDFUEL".to_owned(),
            dst_guid: Guid(100),
            src_guid: Guid(103),
        }]
    );
    assert_eq!(
        translate_native_action(
            &NativeAction {
                move_dir: 2,
                verb: NativeVerb::InvApplyInv as u8,
                arg1: 3,
                arg2: 1
            },
            &view
        )
        .unwrap(),
        vec![ClientRpc::ControllerUseItemOnItemFromInvTile {
            action: "ADDFUEL".to_owned(),
            dst_guid: Guid(101),
            src_guid: Guid(103),
        }]
    );

    // Verb 7: INV_APPLY_WORLD (buffered)
    assert!(!NativeVerb::InvApplyWorld.is_move_active());
    assert_eq!(
        translate_native_action(
            &NativeAction {
                move_dir: 0,
                verb: NativeVerb::InvApplyWorld as u8,
                arg1: 3,
                arg2: 0
            },
            &view
        )
        .unwrap(),
        vec![ClientRpc::ControllerUseItemOnSceneFromInvTile {
            action: "ADDFUEL".to_owned(),
            src_guid: Guid(103),
            target_guid: Guid(200),
        }]
    );
    assert_eq!(
        translate_native_action(
            &NativeAction {
                move_dir: 0,
                verb: NativeVerb::InvApplyWorld as u8,
                arg1: 4,
                arg2: 1
            },
            &view
        )
        .unwrap(),
        vec![ClientRpc::ControllerUseItemOnSceneFromInvTile {
            action: "ADDFUEL".to_owned(),
            src_guid: Guid(104),
            target_guid: Guid(201),
        }]
    );

    // Verb 8: CRAFT (buffered)
    assert!(!NativeVerb::Craft.is_move_active());
    assert_eq!(
        translate_native_action(
            &NativeAction {
                move_dir: 1,
                verb: NativeVerb::Craft as u8,
                arg1: 0,
                arg2: 0
            },
            &view
        )
        .unwrap(),
        vec![ClientRpc::MakeRecipeFromMenu {
            recipe: "torch".to_owned()
        }]
    );

    // Reject illegal move_dir, verb 9, cross-verb misuse, diagonal self-apply, AND `F-017` nonzero unused bytes!
    for bad in [
        NativeAction::move_only(9),
        NativeAction {
            move_dir: 0,
            verb: 9,
            arg1: 0,
            arg2: 0,
        },
        NativeAction {
            move_dir: 1,
            verb: NativeVerb::None as u8,
            arg1: 1, // F-017: unused arg1 must be 0
            arg2: 0,
        },
        NativeAction {
            move_dir: 1,
            verb: NativeVerb::None as u8,
            arg1: 0,
            arg2: 2, // F-017: unused arg2 must be 0
        },
        NativeAction {
            move_dir: 0,
            verb: NativeVerb::WorldPrimary as u8,
            arg1: 0,
            arg2: 1, // F-017: unused arg2 must be 0
        },
        NativeAction {
            move_dir: 0,
            verb: NativeVerb::InvEquip as u8,
            arg1: 5,
            arg2: 3, // F-017: unused arg2 must be 0
        },
        NativeAction {
            move_dir: 0,
            verb: NativeVerb::Craft as u8,
            arg1: 0,
            arg2: 1, // F-017: unused arg2 must be 0
        },
        NativeAction {
            move_dir: 0,
            verb: NativeVerb::InvUse as u8,
            arg1: 5, // axe is INV_EQUIP, not INV_USE!
            arg2: 0,
        },
        NativeAction {
            move_dir: 0,
            verb: NativeVerb::InvEquip as u8,
            arg1: 3, // lightbulb is INV_USE, not INV_EQUIP!
            arg2: 0,
        },
        NativeAction {
            move_dir: 0,
            verb: NativeVerb::InvApplyInv as u8,
            arg1: 3,
            arg2: 3,
        },
        NativeAction {
            move_dir: 0,
            verb: NativeVerb::Craft as u8,
            arg1: 1,
            arg2: 0,
        },
    ] {
        assert!(
            matches!(translate_native_action(&bad, &view), Err(RlError::InvalidArg(_))),
            "expected illegal action {bad:?} to fail fast"
        );
    }

    // `F-016` & `F-008`: strict mask validation rejects bytes > 1, verb/submask mismatch, empty action strings, and dead/busy violations!
    assert!(validate_native_masks(&view).is_ok());
    let mut bad_byte_view = view.clone();
    bad_byte_view.masks.world_primary_mask[0] = 2;
    assert!(validate_native_masks(&bad_byte_view).is_err());
    let mut obs = vec![0.0f32; NATIVE_V1_FLAT_OBS_DIM];
    let mut ids = vec![0u32; NATIVE_V1_FLAT_ID_DIM];
    let mut msk = vec![0u8; NATIVE_V1_FLAT_MASK_DIM];
    assert!(encode_native_v1_into(&bad_byte_view, &mut obs, &mut ids, &mut msk).is_err());

    let mut mismatch_view = view.clone();
    mismatch_view.masks.verb_mask[NativeVerb::WorldPrimary as usize] = 0;
    assert!(validate_native_masks(&mismatch_view).is_err());

    let mut empty_act_view = view.clone();
    empty_act_view.masks.inv_use_actions[3] = Some(String::new());
    assert!(validate_native_masks(&empty_act_view).is_err());

    let mut dead_view = view.clone();
    dead_view.player.alive = false;
    assert!(validate_native_masks(&dead_view).is_err());
    dead_view.masks.apply_player_state_gates(&dead_view.player);
    dead_view.masks.recompute_verb_mask();
    assert!(validate_native_masks(&dead_view).is_ok());
    assert_eq!(dead_view.masks.move_mask, [1, 0, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(dead_view.masks.verb_mask, [1, 0, 0, 0, 0, 0, 0, 0, 0]);
}

// =========================================================================
// 3. Multi-Threaded SimPool & Flat C-ABI (`dst_pool_*`) Verification
// =========================================================================

#[test]
fn test_sim_pool_and_c_abi_lifecycle_all_scenarios() {
    unsafe {
        let mut spec_uninit = MaybeUninit::<DstPoolObsSpec>::uninit();
        assert_eq!(dst_pool_obs_spec(spec_uninit.as_mut_ptr()), 0);
        let spec = spec_uninit.assume_init();
        assert_eq!(spec.schema_version, 3);
        assert_eq!(spec.move_actions, 9);
        assert_eq!(spec.verb_actions, 9);
        assert_eq!(spec.self_dim, 75);
        assert_eq!(spec.max_inv_slots, 32);
        assert_eq!(spec.inv_feat_dim, 32);
        assert_eq!(spec.max_ent_slots, 32);
        assert_eq!(spec.ent_feat_dim, 33);
        assert_eq!(spec.max_rec_slots, 24);
        assert_eq!(spec.rec_feat_dim, 8);
        assert_eq!(spec.flat_obs_dim, 2347);
        assert_eq!(spec.flat_id_dim, 120);
        assert_eq!(spec.flat_mask_dim, 2250);

        assert_eq!(dst_pool_obs_spec(std::ptr::null_mut()), -1);
        let mut raw_buf = [0u8; 64];
        let bad_spec_ptr = raw_buf.as_mut_ptr().add(1).cast::<DstPoolObsSpec>();
        assert_eq!(dst_pool_obs_spec(bad_spec_ptr), -1);
        assert!(dst_pool_create(2, 99, 1).is_null());

        for scenario_id in 0..4u32 {
            let h = dst_pool_create(4, scenario_id, 100 + u64::from(scenario_id));
            assert!(!h.is_null());
            assert_eq!(dst_pool_reset(h, std::ptr::null(), std::ptr::null()), 0);

            let obs_p = dst_pool_obs_ptr(h);
            let id_p = dst_pool_id_ptr(h);
            let mask_p = dst_pool_mask_ptr(h);
            assert!(!obs_p.is_null() && !id_p.is_null() && !mask_p.is_null());

            let actions = [
                NativeAction::move_only(1),
                NativeAction::move_only(2),
                NativeAction::move_only(3),
                NativeAction::move_only(0),
            ];
            let mut rews = [MaybeUninit::<f32>::uninit(); 4];
            let mut dones = [MaybeUninit::<u8>::uninit(); 4];
            assert_eq!(
                dst_pool_step(
                    h,
                    actions.as_ptr(),
                    rews.as_mut_ptr().cast(),
                    dones.as_mut_ptr().cast()
                ),
                0
            );
            for i in 0..4 {
                assert!(rews[i].assume_init().is_finite());
                assert!(dones[i].assume_init() <= 1);
            }

            let obs = std::slice::from_raw_parts(obs_p, 4 * NATIVE_V1_FLAT_OBS_DIM);
            let ids = std::slice::from_raw_parts(id_p, 4 * NATIVE_V1_FLAT_ID_DIM);
            let masks = std::slice::from_raw_parts(mask_p, 4 * NATIVE_V1_FLAT_MASK_DIM);
            assert!(obs.iter().all(|v| v.is_finite()));
            assert!(masks.iter().all(|&b| b <= 1));
            assert!(ids.iter().any(|&hval| hval != 0));
            assert_eq!(masks[NATIVE_V1_MASK_MOVE_OFFSET], 1);
            assert_eq!(masks[NATIVE_V1_MASK_VERB_OFFSET], 1);
            assert_eq!(
                masks[NATIVE_V1_MASK_WORLD_PRIMARY_OFFSET..NATIVE_V1_MASK_WORLD_SECONDARY_OFFSET]
                    .len(),
                NATIVE_V1_MAX_ENT_SLOTS
            );
            assert_eq!(
                masks[NATIVE_V1_MASK_INV_EQUIP_OFFSET..NATIVE_V1_MASK_INV_USE_OFFSET].len(),
                NATIVE_V1_MAX_INV_SLOTS
            );
            assert_eq!(
                masks[NATIVE_V1_MASK_INV_USE_OFFSET..NATIVE_V1_MASK_INV_DROP_OFFSET].len(),
                NATIVE_V1_MAX_INV_SLOTS
            );
            if scenario_id == 0 {
                assert_eq!(masks[NATIVE_V1_MASK_CRAFT_OFFSET], 1);
            } else if scenario_id == 2 {
                assert!(masks[NATIVE_V1_MASK_INV_APPLY_INV_OFFSET
                    ..NATIVE_V1_MASK_INV_APPLY_INV_OFFSET + 1024]
                    .contains(&1));
            } else if scenario_id == 3 {
                assert!(masks[NATIVE_V1_MASK_INV_APPLY_WORLD_OFFSET
                    ..NATIVE_V1_MASK_INV_APPLY_WORLD_OFFSET + 1024]
                    .contains(&1));
            }
            dst_pool_destroy(h);
        }
    }

    // Verify auto-reset on episode horizon (`done == 1` + fresh alive obs on next step).
    let mut pool = SimPool::new(SimPoolConfig {
        num_envs: 2,
        scenario: PoolScenario::OverworldSurvival,
        base_seed: 77,
        ticks_per_step: 2,
        max_episode_steps: 3,
        latency: LatencyConfig::headless_zero(),
    })
    .unwrap();
    let mut rews = [0.0f32; 2];
    let mut dones = [0u8; 2];
    let walk = [NativeAction::move_only(1), NativeAction::move_only(5)];
    for step_idx in 0..4 {
        pool.step(&walk, &mut rews, &mut dones).unwrap();
        if step_idx == 2 {
            assert_eq!(dones, [1, 1]);
            assert_eq!(pool.eval_player_pos(0), Some((0.0, 0.0)));
        } else {
            assert_eq!(dones, [0, 0]);
        }
    }
}

#[test]
fn test_f006_f007_f008_f009_f010_pool_darkness_auth_separation_and_tick_boundaries() {
    // F-006: AncientGuardian dark pool hides unlit minotaur at 8u while ground lantern lights Wilson.
    let pool_ag = SimPool::new(SimPoolConfig {
        num_envs: 1,
        scenario: PoolScenario::AncientGuardian,
        base_seed: 9,
        ticks_per_step: 2,
        max_episode_steps: 50,
        latency: LatencyConfig::headless_zero(),
    })
    .unwrap();
    let v_ag = pool_ag.env_view(0).unwrap();
    assert!(v_ag.player.in_light);
    assert!(!v_ag.entities.iter().any(|e| e.prefab == "minotaur"));
    assert_eq!(pool_ag.eval_alive_mob_count(0), Some(1));

    // CavesSurvival: equipping molehat (slot 5) via INV_EQUIP (verb 3) activates nightvision & reveals dark spider!
    let mut pool_caves = SimPool::new(SimPoolConfig {
        num_envs: 1,
        scenario: PoolScenario::CavesSurvival,
        base_seed: 9,
        ticks_per_step: 2,
        max_episode_steps: 50,
        latency: LatencyConfig::headless_zero(),
    })
    .unwrap();
    assert!(!pool_caves.env_view(0).unwrap().player.has_nightvision);
    let mut r = [0.0f32; 1];
    let mut d = [0u8; 1];
    pool_caves
        .step(
            &[NativeAction {
                move_dir: 0,
                verb: NativeVerb::InvEquip as u8,
                arg1: 5, // molehat
                arg2: 0,
            }],
            &mut r,
            &mut d,
        )
        .unwrap();
    let vc = pool_caves.env_view(0).unwrap();
    assert!(vc.player.has_nightvision);
    assert!(vc.env.light8.iter().all(|&v| (v - 1.0).abs() < 1e-5));
    assert!(vc.entities.iter().any(|e| e.prefab == "spider_hider"));

    // F-007: Walking > 48u hides living spider from delivered_view without prematurely terminating.
    let mut pool_far = SimPool::new(SimPoolConfig {
        num_envs: 1,
        scenario: PoolScenario::SpiderCombat,
        base_seed: 11,
        ticks_per_step: 2,
        max_episode_steps: 300,
        latency: LatencyConfig::headless_zero(),
    })
    .unwrap();
    for _ in 0..160 {
        pool_far
            .step(&[NativeAction::move_only(1)], &mut r, &mut d)
            .unwrap();
        assert_eq!(d[0], 0);
    }
    assert!(!pool_far
        .env_view(0)
        .unwrap()
        .entities
        .iter()
        .any(|e| e.prefab == "spider"));
    assert_eq!(pool_far.eval_alive_mob_count(0), Some(1));

    // F-008/F-009: Fixed command stream produces identical authoritative trajectory for obs_delay=0 vs 3.
    let mut p0 = SimPool::new(SimPoolConfig {
        num_envs: 1,
        scenario: PoolScenario::SpiderCombat,
        base_seed: 22,
        ticks_per_step: 2,
        max_episode_steps: 50,
        latency: LatencyConfig {
            rtt_mean_ms: 0.0,
            rtt_jitter_ms: 0.0,
            obs_delay_ticks: 0,
        },
    })
    .unwrap();
    let mut p3 = SimPool::new(SimPoolConfig {
        num_envs: 1,
        scenario: PoolScenario::SpiderCombat,
        base_seed: 22,
        ticks_per_step: 2,
        max_episode_steps: 50,
        latency: LatencyConfig {
            rtt_mean_ms: 0.0,
            rtt_jitter_ms: 0.0,
            obs_delay_ticks: 3,
        },
    })
    .unwrap();
    for step in 0..10u8 {
        let act = [NativeAction::move_only(1 + (step % 4))];
        p0.step(&act, &mut r, &mut d).unwrap();
        p3.step(&act, &mut r, &mut d).unwrap();
        let pos0 = p0.eval_player_pos(0).unwrap();
        let pos3 = p3.eval_player_pos(0).unwrap();
        assert!((pos0.0 - pos3.0).abs() < 1e-5 && (pos0.1 - pos3.1).abs() < 1e-5);
    }

    // F-010 & F-035: Exact tick-boundary delivery for delays 0, 1, 2 ticks (Option sentinel catches non-movement!).
    let mut first_move_tick: [Option<usize>; 3] = [None; 3];
    for (delay_ticks, slot) in first_move_tick.iter_mut().enumerate() {
        let rtt_ms = (delay_ticks as f32) * (1000.0 / 30.0);
        let mut p = SimPool::new(SimPoolConfig {
            num_envs: 1,
            scenario: PoolScenario::OverworldSurvival,
            base_seed: 33,
            ticks_per_step: 1,
            max_episode_steps: 20,
            latency: LatencyConfig {
                rtt_mean_ms: rtt_ms,
                rtt_jitter_ms: 0.0,
                obs_delay_ticks: 0,
            },
        })
        .unwrap();
        for s in 0..5usize {
            p.step(&[NativeAction::move_only(1)], &mut r, &mut d)
                .unwrap();
            if p.eval_player_pos(0).unwrap().0 > 1e-4 {
                *slot = Some(s);
                break;
            }
        }
    }
    assert_eq!(first_move_tick, [Some(0), Some(1), Some(2)]);
}

#[test]
fn test_f041_f042_f072_c_abi_safety_uninit_atomic_reject_and_masked_reset() {
    assert!(matches!(
        SimPool::new(SimPoolConfig {
            num_envs: MAX_POOL_ENVS + 1,
            ..SimPoolConfig::default()
        }),
        Err(RlError::Pool(_))
    ));
    assert!(dst_pool_create(1_000_000, 0, 1).is_null());

    unsafe {
        let h = dst_pool_create(2, 0, 5150);
        assert!(!h.is_null());

        let valid_acts = [NativeAction::move_only(1), NativeAction::move_only(5)];
        let mut rews = [0.0f32; 2];
        let mut dones = [0u8; 2];

        // F-041: Misaligned rewards_out pointer rejected with -1.
        let mut unaligned_buf = [0u8; 32];
        let bad_rew_ptr = unaligned_buf.as_mut_ptr().add(1).cast::<f32>();
        assert_eq!(
            dst_pool_step(h, valid_acts.as_ptr(), bad_rew_ptr, dones.as_mut_ptr()),
            -1
        );

        // F-041: Overlapping outputs rejected with -1.
        let overlap_dones = rews.as_mut_ptr().cast::<u8>();
        assert_eq!(
            dst_pool_step(h, valid_acts.as_ptr(), rews.as_mut_ptr(), overlap_dones),
            -1
        );

        // F-041: Overlapping actions and dones_out rejected with -1.
        let mut shared_acts = valid_acts;
        assert_eq!(
            dst_pool_step(
                h,
                shared_acts.as_ptr(),
                rews.as_mut_ptr(),
                shared_acts.as_mut_ptr().cast::<u8>()
            ),
            -1
        );

        // F-041: Aliasing internal obs/id/mask buffers rejected with -1.
        assert_eq!(
            dst_pool_step(
                h,
                valid_acts.as_ptr(),
                dst_pool_obs_ptr(h).cast_mut(),
                dones.as_mut_ptr()
            ),
            -1
        );
        assert_eq!(
            dst_pool_step(
                h,
                valid_acts.as_ptr(),
                dst_pool_id_ptr(h).cast_mut().cast::<f32>(),
                dones.as_mut_ptr()
            ),
            -1
        );
        assert_eq!(
            dst_pool_step(
                h,
                valid_acts.as_ptr(),
                rews.as_mut_ptr(),
                dst_pool_mask_ptr(h).cast_mut()
            ),
            -1
        );

        // F-041: Genuine uninitialized output buffers succeed without UB!
        let mut uninit_rews = [MaybeUninit::<f32>::uninit(); 2];
        let mut uninit_dones = [MaybeUninit::<u8>::uninit(); 2];
        assert_eq!(
            dst_pool_step(
                h,
                valid_acts.as_ptr(),
                uninit_rews.as_mut_ptr().cast::<f32>(),
                uninit_dones.as_mut_ptr().cast::<u8>()
            ),
            0
        );

        // F-013: Atomic invalid-action rejection leaves env 0's buffers untouched!
        let obs_before =
            std::slice::from_raw_parts(dst_pool_obs_ptr(h), 2 * NATIVE_V1_FLAT_OBS_DIM).to_vec();
        let bad_acts = [
            NativeAction::move_only(1),
            NativeAction {
                move_dir: 0,
                verb: 9,
                arg1: 0,
                arg2: 0,
            },
        ];
        assert_eq!(
            dst_pool_step(h, bad_acts.as_ptr(), rews.as_mut_ptr(), dones.as_mut_ptr()),
            -1
        );
        let obs_after =
            std::slice::from_raw_parts(dst_pool_obs_ptr(h), 2 * NATIVE_V1_FLAT_OBS_DIM).to_vec();
        assert_eq!(obs_before, obs_after);

        // F-072: Masked reset `[1, 0]` resets env 0 while preserving env 1 bit-for-bit!
        let env1_obs_before = std::slice::from_raw_parts(
            dst_pool_obs_ptr(h).add(NATIVE_V1_FLAT_OBS_DIM),
            NATIVE_V1_FLAT_OBS_DIM,
        )
        .to_vec();
        let env1_ids_before = std::slice::from_raw_parts(
            dst_pool_id_ptr(h).add(NATIVE_V1_FLAT_ID_DIM),
            NATIVE_V1_FLAT_ID_DIM,
        )
        .to_vec();
        let env1_masks_before = std::slice::from_raw_parts(
            dst_pool_mask_ptr(h).add(NATIVE_V1_FLAT_MASK_DIM),
            NATIVE_V1_FLAT_MASK_DIM,
        )
        .to_vec();
        let mask_only_0 = [1u8, 0u8];
        let new_seeds = [9999u64, 1111u64];
        assert_eq!(dst_pool_reset(h, mask_only_0.as_ptr(), new_seeds.as_ptr()), 0);
        let env1_obs_after = std::slice::from_raw_parts(
            dst_pool_obs_ptr(h).add(NATIVE_V1_FLAT_OBS_DIM),
            NATIVE_V1_FLAT_OBS_DIM,
        )
        .to_vec();
        let env1_ids_after = std::slice::from_raw_parts(
            dst_pool_id_ptr(h).add(NATIVE_V1_FLAT_ID_DIM),
            NATIVE_V1_FLAT_ID_DIM,
        )
        .to_vec();
        let env1_masks_after = std::slice::from_raw_parts(
            dst_pool_mask_ptr(h).add(NATIVE_V1_FLAT_MASK_DIM),
            NATIVE_V1_FLAT_MASK_DIM,
        )
        .to_vec();
        assert_eq!(env1_obs_before, env1_obs_after);
        assert_eq!(env1_ids_before, env1_ids_after);
        assert_eq!(env1_masks_before, env1_masks_after);

        dst_pool_destroy(h);
    }
}

// =========================================================================
// 4. MapOracle, Loopback Security, Isolated Lua Sandbox & CLI Guards
// =========================================================================

#[test]
fn test_map_oracle_loopback_http_frontiers_and_geodesic() {
    assert!(is_loopback_http_url("http://127.0.0.1:8768"));
    assert!(is_loopback_http_url("http://localhost:8768"));
    assert!(!is_loopback_http_url("http://example.com:8768"));
    assert!(!is_loopback_http_url("https://127.0.0.1:8768"));
    assert!(matches!(
        HttpMapUNetOracle::new("http://10.0.0.5:8768", 2),
        Err(RlError::NonLoopbackEndpoint(_))
    ));

    let map = WorldMap::new(32, 32, world_tiles::GRASS);
    let mut roads = RoadManager::new();
    roads.load_polylines(&[RoadPolyline {
        weight: 3,
        control_points: vec![(-20.0, 0.0), (0.0, 0.0), (20.0, 0.0)],
    }]);
    let mut explorer = MapExplorer::new(32, 32);
    explorer.reveal_area(&map, Vec3::ZERO, 20.0);

    let frontiers = extract_frontiers_from_explorer(&map, &explorer, 32);
    assert!(!frontiers.is_empty());

    let geo = compute_geodesic_tiles(&map, &roads, &explorer, Vec3::ZERO);
    let (tx_road, ty_road) = map.point_to_tile_xy(12.0, 0.0);
    let (tx_grass, ty_grass) = map.point_to_tile_xy(0.0, 12.0);
    let (tx_fog, ty_fog) = map.point_to_tile_xy(48.0, 48.0);
    let d_road = geo[map.tile_index(tx_road, ty_road).unwrap()];
    let d_grass = geo[map.tile_index(tx_grass, ty_grass).unwrap()];
    let d_fog = geo[map.tile_index(tx_fog, ty_fog).unwrap()];
    assert!(d_road < d_grass);
    assert!(d_fog.is_infinite());

    let (rev_tiles, wit_pois) =
        ZeroCheatView::collect_fog_gated_map_state(&map, &roads, &explorer, &[]);
    let view = ZeroCheatView {
        revealed_tiles: rev_tiles,
        witnessed_pois: wit_pois,
        ..Default::default()
    };
    let req = MapPredictRequest::from_zero_cheat(
        ShardKind::Surface,
        &map,
        &explorer,
        &view,
        vec!["poi_pigking".to_string()],
    )
    .with_visited_branches(vec![VisitedBranch {
        branch_id: None,
        x: Some(16.0),
        z: Some(0.0),
        visits: Some(2.0),
        radius: Some(10.0),
    }])
    .with_top_k(5)
    .with_oracle_overlay(true);

    let mut heur = HeuristicFrontierOracle;
    let h_resp = heur.predict(&req).unwrap();
    assert_eq!(h_resp.taxonomy_hash, TAXONOMY_HASH);
    assert!(!h_resp.predictions["poi_pigking"].ranked_frontiers.is_empty());

    let sample_predict_body = format!(
        r#"{{"backend":"pytorch_1to1","shard":"surface","taxonomy_hash":"{TAXONOMY_HASH}","revealed_tiles":42,"latency_ms":12.5,"predictions":{{"poi_pigking":{{"channel":"poi_pigking","kind":"poi","max_fog_prob":0.87,"peaks":[{{"x":100.0,"z":-50.0,"tile_x":238,"tile_y":200,"probability":0.87}}],"ranked_frontiers":[{{"x":20.0,"z":0.0,"score":0.91,"travel_tiles":5.0,"branch_id":"f_1"}}],"oracle_overlay":{{"heat":[[100.0,-50.0,0.87]]}}}}}}}}"#
    );
    let parsed_wire = parse_map_predict_response(
        &serde_json::from_str(&sample_predict_body).unwrap(),
        "http_1to1",
        "surface",
        req.revealed_tiles.len(),
    )
    .unwrap();
    assert_eq!(parsed_wire.backend, "pytorch_1to1");
    assert_eq!(parsed_wire.taxonomy_hash, TAXONOMY_HASH);
    assert_eq!(parsed_wire.predictions["poi_pigking"].peaks.len(), 1);
    assert_eq!(
        parsed_wire.predictions["poi_pigking"].ranked_frontiers.len(),
        1
    );
    assert!(
        (parsed_wire.predictions["poi_pigking"].heat_cells[0].probability - 0.87).abs() < 1e-4
    );

    let listener = match TcpListener::bind("127.0.0.1:0") {
        Ok(l) => l,
        Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
            eprintln!("SKIP loopback HTTP socket check: bind blocked by sandbox ({e})");
            return;
        }
        Err(e) => panic!("unexpected TcpListener::bind failure: {e}"),
    };
    let addr = listener.local_addr().unwrap();
    let probe_allowed = match std::net::TcpStream::connect(addr) {
        Ok(_s) => {
            let _ = listener.accept();
            true
        }
        Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
            eprintln!("SKIP loopback HTTP socket check: connect blocked by sandbox ({e})");
            false
        }
        Err(e) => panic!("unexpected loopback probe error: {e}"),
    };
    if !probe_allowed {
        return;
    }
    let body_for_server = sample_predict_body.clone();
    let server_handle = thread::spawn(move || {
        for _ in 0..2 {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 65536];
            let n = stream.read(&mut buf).unwrap();
            let req_text = String::from_utf8_lossy(&buf[..n]);
            let body = if req_text.starts_with("GET /health") {
                format!(
                    r#"{{"ok":true,"taxonomy_hash":"{TAXONOMY_HASH}","loaded_shards":["surface","caves"]}}"#
                )
            } else {
                body_for_server.clone()
            };
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(resp.as_bytes()).unwrap();
        }
    });

    let mut http = HttpMapUNetOracle::new(format!("http://{addr}"), 3).unwrap();
    let health = http.health().unwrap();
    assert_eq!(health["ok"], true);
    let pred = http.predict(&req).unwrap();
    assert_eq!(pred.backend, "pytorch_1to1");
    assert_eq!(pred.taxonomy_hash, TAXONOMY_HASH);
    let pk = &pred.predictions["poi_pigking"];
    assert_eq!(pk.peaks.len(), 1);
    assert_eq!(pk.ranked_frontiers.len(), 1);
    assert_eq!(pk.heat_cells.len(), 1);
    assert!((pk.heat_cells[0].probability - 0.87).abs() < 1e-4);

    server_handle.join().unwrap();
}

#[test]
fn test_f002_f044_loopback_url_and_oracle_response_validation() {
    for ok_url in [
        "http://127.0.0.1:8768",
        "http://127.0.0.2:8768",
        "http://localhost:8768",
        "http://[::1]:8768",
        "http://127.0.0.1:8768/predict",
    ] {
        assert!(is_loopback_http_url(ok_url));
    }

    for bad_url in [
        "http://127.0.0.1@evil.example:8768",
        "http://localhost:80@1.2.3.4:8768",
        "http://user:pass@127.0.0.1:8768",
        "http://127.0.0.1:0",
        "http://[::1/",
        "http://[::1]]:8768",
        "http://[2001:db8::1]:8768",
        "http://127.0.0.1:8768?next=http://evil.example",
        "http://127.0.0.1\\evil.example",
        "https://127.0.0.1:8768",
        "http://0.0.0.0:8768",
        "http://10.0.0.5:8768",
        "http://192.168.1.1:8768",
    ] {
        assert!(!is_loopback_http_url(bad_url));
        assert!(matches!(
            HttpMapUNetOracle::new(bad_url, 2),
            Err(RlError::NonLoopbackEndpoint(_))
        ));
    }

    let missing_hash = serde_json::json!({
        "backend": "pytorch_1to1",
        "shard": "surface",
        "predictions": { "poi_pigking": { "peaks": [], "ranked_frontiers": [] } }
    });
    assert!(parse_map_predict_response(&missing_hash, "http", "surface", 10).is_err());

    let wrong_hash = serde_json::json!({
        "backend": "pytorch_1to1",
        "shard": "surface",
        "taxonomy_hash": "BAD_HASH",
        "predictions": { "poi_pigking": { "peaks": [], "ranked_frontiers": [] } }
    });
    assert!(parse_map_predict_response(&wrong_hash, "http", "surface", 10).is_err());

    let wrong_shard = serde_json::json!({
        "backend": "pytorch_1to1",
        "shard": "caves",
        "taxonomy_hash": TAXONOMY_HASH,
        "predictions": { "poi_pigking": { "peaks": [], "ranked_frontiers": [] } }
    });
    assert!(parse_map_predict_response(&wrong_shard, "http", "surface", 10).is_err());

    let empty_preds = serde_json::json!({
        "backend": "pytorch_1to1",
        "shard": "surface",
        "taxonomy_hash": TAXONOMY_HASH,
        "predictions": {}
    });
    assert!(parse_map_predict_response(&empty_preds, "http", "surface", 10).is_err());

    let overflow_peak = serde_json::json!({
        "backend": "pytorch_1to1",
        "shard": "surface",
        "taxonomy_hash": TAXONOMY_HASH,
        "predictions": {
            "poi_pigking": {
                "channel": "poi_pigking",
                "kind": "poi",
                "max_fog_prob": 0.5,
                "peaks": [{"x": 1e300, "z": 0.0, "tile_x": 1, "tile_y": 1, "probability": 0.5}],
                "ranked_frontiers": []
            }
        }
    });
    assert!(parse_map_predict_response(&overflow_peak, "http", "surface", 10).is_err());
}

#[test]
fn test_f044_r2_oracle_strict_schema_and_missing_target_rejection() {
    let empty_target_obj = serde_json::json!({
        "backend": "pytorch_1to1",
        "shard": "surface",
        "taxonomy_hash": TAXONOMY_HASH,
        "predictions": { "poi_pigking": {} }
    });
    assert!(parse_map_predict_response(&empty_target_obj, "http", "surface", 10).is_err());

    let bad_peaks_type = serde_json::json!({
        "backend": "pytorch_1to1",
        "shard": "surface",
        "taxonomy_hash": TAXONOMY_HASH,
        "predictions": {
            "poi_pigking": { "peaks": "not_an_array", "ranked_frontiers": [] }
        }
    });
    assert!(parse_map_predict_response(&bad_peaks_type, "http", "surface", 10).is_err());

    let bad_frontiers_type = serde_json::json!({
        "backend": "pytorch_1to1",
        "shard": "surface",
        "taxonomy_hash": TAXONOMY_HASH,
        "predictions": {
            "poi_pigking": { "peaks": [], "ranked_frontiers": 123 }
        }
    });
    assert!(parse_map_predict_response(&bad_frontiers_type, "http", "surface", 10).is_err());

    let bad_heat_cell = serde_json::json!({
        "backend": "pytorch_1to1",
        "shard": "surface",
        "taxonomy_hash": TAXONOMY_HASH,
        "predictions": {
            "poi_pigking": {
                "peaks": [],
                "ranked_frontiers": [],
                "oracle_overlay": { "heat": [[10.0, 20.0]] }
            }
        }
    });
    assert!(parse_map_predict_response(&bad_heat_cell, "http", "surface", 10).is_err());

    let other_target_only = serde_json::json!({
        "backend": "pytorch_1to1",
        "shard": "surface",
        "taxonomy_hash": TAXONOMY_HASH,
        "predictions": {
            "poi_walrus_camp": { "peaks": [], "ranked_frontiers": [] }
        }
    });
    let parsed = parse_map_predict_response(&other_target_only, "http", "surface", 10).unwrap();
    assert!(parsed
        .validate_requested_targets(&["poi_pigking".to_owned()])
        .is_err());
    assert!(parsed
        .validate_requested_targets(&["poi_walrus_camp".to_owned()])
        .is_ok());
}

#[test]
fn test_f043_isolated_client_lua_sandbox_blocks_fs_and_bytecode() {
    let lua = create_isolated_client_lua().unwrap();
    for forbidden in [
        "loadfile",
        "dofile",
        "io",
        "os",
        "package",
        "debug",
        "require",
        "module",
        "setfenv",
        "getfenv",
        "load",
    ] {
        let is_nil: bool = lua.load(format!("return {forbidden} == nil")).eval().unwrap();
        assert!(is_nil);
        let is_global_nil: bool = lua
            .load(format!("return GLOBAL.{forbidden} == nil"))
            .eval()
            .unwrap();
        assert!(is_global_nil);
    }

    let lua51_ok: bool = lua
        .load("local f, err = loadstring('\\27LuaQ\\0'); return f ~= nil")
        .eval()
        .unwrap();
    assert!(!lua51_ok);
    let luajit_ok: bool = lua
        .load("local f, err = loadstring('\\27LJ\\2\\0'); return f ~= nil")
        .eval()
        .unwrap();
    assert!(!luajit_ok);

    let ok_val: i64 = lua
        .load("local f = assert(loadstring('return 40 + 2')); return f()")
        .eval()
        .unwrap();
    assert_eq!(ok_val, 42);
}

#[test]
fn test_unmodified_dst_mcp_lua_mobile_unet64_on_real_npz_when_present() {
    let dst_mcp = sibling_dst_mcp_root();
    let mod_dir = dst_mcp.join("mod/scripts/dst_mcp");
    let npz_path = dst_mcp.join(".local/map_dataset/surface/map_00000.npz");
    if !mod_dir.join("map_unet_client.lua").is_file()
        || !mod_dir.join("map_unet_surface.lua").is_file()
        || !npz_path.is_file()
    {
        skip_or_fail_live("unmodified MobileUNet-64 test (sibling files not present)");
        return;
    }

    let data = NpzMapData::load(&npz_path).unwrap();
    let mut world = data.hydrate(42);
    world
        .map_explorer
        .reveal_area(&world.map, world.spawn_pos, PLAYER_REVEAL_RADIUS);

    let pois_ref: Vec<(Vec3, &str)> = world
        .entities
        .iter()
        .map(|e| (e.pos, e.prefab.as_str()))
        .collect();
    let (rev_tiles, wit_pois) = ZeroCheatView::collect_fog_gated_map_state(
        &world.map,
        &world.roads,
        &world.map_explorer,
        &pois_ref,
    );
    let mut view = ZeroCheatView::default();
    view.player.x = world.spawn_pos.x;
    view.player.z = world.spawn_pos.z;
    view.revealed_tiles = rev_tiles;
    view.witnessed_pois = wit_pois;

    let req = MapPredictRequest::from_zero_cheat(
        ShardKind::Surface,
        &world.map,
        &world.map_explorer,
        &view,
        vec!["poi_pigking".to_string(), "biome_pig_king".to_string()],
    )
    .with_top_k(5);

    let mut oracle = LuaMobileUNetOracle::load(&mod_dir).unwrap();
    let resp = oracle.predict(&req).unwrap();
    assert_eq!(resp.taxonomy_hash, TAXONOMY_HASH);
    assert_eq!(resp.shard, "surface");
    assert!(resp.revealed_tiles > 100);
    let pk = &resp.predictions["poi_pigking"];
    assert!(!pk.peaks.is_empty());
    assert!(!pk.ranked_frontiers.is_empty());
}

#[test]
fn test_f053_and_104_anim_catalog_rejects_missing_or_empty_data_dir_and_covers_offline_wilson() {
    use dst_anim::Facing;
    use dst_rl::load_rl_anim_catalog;

    let owned_dir = OwnedTempDir::create_unique("dst_rl_empty_data_dir");
    let missing = owned_dir.path().join("definitely_missing_subdir");
    let err = load_rl_anim_catalog(Some(&missing), false, 1, ShardKind::Surface).unwrap_err();
    assert!(err.to_string().contains("does not exist"));

    let err_empty =
        load_rl_anim_catalog(Some(owned_dir.path()), false, 1, ShardKind::Surface).unwrap_err();
    assert!(err_empty.to_string().contains("no DST animation clips found"));

    let cat = load_rl_anim_catalog(None, false, 1, ShardKind::Caves).unwrap();
    for (bank, clip) in [
        ("wilson", "item_in"),
        ("wilson", "idle_wilson"),
        ("wilson", "hit_darkness"),
        ("wilson", "corpse"),
        ("wilson", "pickup"),
        ("wilson", "give"),
        ("wilson", "build_pre"),
        ("ghost", "appear"),
        ("ghost", "idle"),
        ("rook", "jump_atk_pre"),
    ] {
        assert!(cat
            .resolve_clip(klei_hash(bank), klei_hash(clip), Facing::Down)
            .is_some());
    }
}

#[test]
fn test_f076_r4_cli_rejects_data_dir_without_scripts_zip() {
    let bin = env!("CARGO_BIN_EXE_dst-sim-cli");
    for args in [
        &[
            "native-trial",
            "--scenario",
            "spider-combat",
            "--data-dir",
            "/nonexistent",
        ][..],
        &["mapunet-trial", "--npz", "map.npz", "--data-dir", "/nonexistent"][..],
        // `F-028`: `--replay` without `--scripts-zip` must also fail fast!
        &[
            "native-trial",
            "--scenario",
            "overworld-survival",
            "--replay",
            "out.dstreplay",
        ][..],
        &["mapunet-trial", "--npz", "map.npz", "--replay", "out.dstreplay"][..],
    ] {
        let out = std::process::Command::new(bin).args(args).output().unwrap();
        assert!(
            !out.status.success(),
            "expected CLI rejection for {args:?}"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains("--scripts-zip"), "stderr={stderr}");
    }

    // `F-029`: non-finite and negative latencies rejected cleanly by CLI subprocess!
    for args in [
        &["native-trial", "--latency-ms", "NaN"][..],
        &["native-trial", "--latency-ms", "inf"][..],
        &["native-trial", "--latency-ms", "-5.0"][..],
        &["mapunet-trial", "--npz", "map.npz", "--rtt-ms", "NaN"][..],
        &["mapunet-trial", "--npz", "map.npz", "--rtt-ms", "inf"][..],
        &["mapunet-trial", "--npz", "map.npz", "--rtt-ms", "-1.0"][..],
    ] {
        let out = std::process::Command::new(bin).args(args).output().unwrap();
        assert!(
            !out.status.success(),
            "F-029: expected CLI rejection for {args:?}"
        );
    }
}

// =========================================================================
// 5. Real `dst_sim::Simulation` End-to-End DST Native RL v1 (v1.0 Final) Tests
// =========================================================================

#[test]
fn test_native_v1_real_dst_component_inventory_overflow_and_molehat_nv() {
    let Some(zip_path) = find_scripts_zip() else {
        skip_or_fail_live("native_v1 component inventory extraction: scripts.zip not found");
        return;
    };
    let mut world = spawn_native_sim_world(
        NativeScenario::OverworldSurvival,
        &zip_path,
        None,
        require_live_tests(),
        768999,
        None,
    )
    .unwrap();
    let pg = world.player_guid();
    let sim = world.sim_mut().expect("non-recording world exposes sim_mut");

    sim.host()
        .lua()
        .load(
            r#"
            local p = Ents[...]
            LoadPrefabFile("mushrooms")
            LoadPrefabFile("preparedfoods")
            LoadPrefabFile("hats")
            LoadPrefabFile("meats")
            LoadPrefabFile("veggies")
            local inv = p.components.inventory
            for k = 1, inv.maxslots do
                local it = inv.itemslots[k]
                if it then inv:RemoveItemBySlot(k); it:Remove() end
            end
            local bp = SpawnPrefab("backpack")
            assert(bp, "spawn backpack")
            inv:GiveItem(bp); inv:Equip(bp)

            local function give(pref)
                local e = SpawnPrefab(pref)
                assert(e, "spawn " .. pref)
                inv:GiveItem(e)
                return e
            end
            give("carrot")
            give("berries")
            give("blue_cap_cooked")
            give("perogies")
            give("meat")
            give("armorwood")
            give("molehat")
            local lan = give("lantern")
            if lan.components.fueled then lan.components.fueled:SetPercent(0.5) end
            local hat = give("minerhat")
            if hat.components.fueled then hat.components.fueled:SetPercent(0.5) end
            give("lightbulb")
            give("log")

            local pie = SpawnPrefab("dragonpie")
            assert(pie, "spawn dragonpie")
            assert(bp.components.container:GiveItem(pie), "put dragonpie in backpack")
            "#,
        )
        .call::<()>(pg.0)
        .unwrap();
    sim.step_tick().unwrap();

    let view = extract_native_zero_cheat_view(
        sim,
        pg,
        None,
        0,
        TaskConditioning {
            mode: TaskMode::ForageSurvive,
            waypoint: Some([10.0, -5.0]),
        },
    )
    .unwrap();
    assert!(view.player.has_overflow_container);
    assert!(!view.player.has_nightvision);
    assert_eq!(view.inv[0].as_ref().map(|s| s.prefab.as_str()), Some("axe"));
    assert_eq!(
        view.inv[2].as_ref().map(|s| s.prefab.as_str()),
        Some("backpack")
    );

    let find_inv = |prefab: &str| -> (usize, &ClientInvSlot) {
        view.inv
            .iter()
            .enumerate()
            .find_map(|(i, o)| o.as_ref().filter(|s| s.prefab == prefab).map(|s| (i, s)))
            .unwrap_or_else(|| panic!("expected {prefab} in extracted 32-slot inventory"))
    };

    let (_, carrot) = find_inv("carrot");
    assert!(carrot.is_edible && carrot.food_type == FoodTypeKind::Veggie && carrot.eat_hp > 0.0);
    let (_, berries) = find_inv("berries");
    assert!(berries.is_edible && berries.food_type == FoodTypeKind::Veggie);
    let (bc_idx, blue_cap) = find_inv("blue_cap_cooked");
    assert!(blue_cap.is_edible && blue_cap.food_type == FoodTypeKind::Veggie);
    assert!(blue_cap.eat_hp < 0.0 && blue_cap.eat_sanity > 0.0);
    let (_, perogies) = find_inv("perogies");
    assert!(
        perogies.is_edible
            && perogies.food_type == FoodTypeKind::Meat
            && perogies.is_meat_aggro
            && perogies.eat_hp >= 39.0
    );
    let (_, meat) = find_inv("meat");
    assert!(meat.is_edible && meat.food_type == FoodTypeKind::Meat && meat.is_meat_aggro);
    let (_, armorwood) = find_inv("armorwood");
    assert!(armorwood.is_equippable && armorwood.armor_absorb >= 0.79);
    let (mh_idx, molehat) = find_inv("molehat");
    assert!(molehat.is_equippable && molehat.has_nightvision);
    assert_eq!(view.masks.inv_equip_mask[mh_idx], 1);
    let (lan_idx, lantern) = find_inv("lantern");
    assert_eq!(lantern.accepts_fuel_type, FuelTypeKind::Cave);
    let (hat_idx, minerhat) = find_inv("minerhat");
    assert_eq!(minerhat.accepts_fuel_type, FuelTypeKind::Cave);
    let (bulb_idx, bulb) = find_inv("lightbulb");
    assert_eq!(bulb.fuel_type, FuelTypeKind::Cave);
    let (_, log) = find_inv("log");
    assert_eq!(log.fuel_type, FuelTypeKind::Burnable);

    let (pie_idx, pie) = find_inv("dragonpie");
    assert!((18..32).contains(&pie_idx));
    assert_eq!(pie.slot_kind, InvSlotKind::Overflow);
    assert!(pie.is_edible && pie.food_type == FoodTypeKind::Veggie && pie.eat_hp >= 39.0);

    // `INV_APPLY_INV` automatically unlocks BOTH lightbulb->lantern AND lightbulb->minerhat!
    assert_eq!(
        view.masks.inv_apply_inv_mask[bulb_idx * NATIVE_V1_MAX_INV_SLOTS + lan_idx],
        1
    );
    assert_eq!(
        view.masks.inv_apply_inv_mask[bulb_idx * NATIVE_V1_MAX_INV_SLOTS + hat_idx],
        1
    );

    let enc = encode_native_v1(&view);
    assert!(enc.obs.iter().all(|v| v.is_finite()));
    assert!(enc.obs[NATIVE_V1_OBS_INV_OFFSET + bc_idx * NATIVE_V1_INV_FEAT_DIM + 15] < 0.0);
    assert_eq!(
        enc.obs[NATIVE_V1_OBS_INV_OFFSET + mh_idx * NATIVE_V1_INV_FEAT_DIM + 31],
        1.0
    );
    assert_eq!(enc.ids[pie_idx], klei_hash("dragonpie"));
}

#[test]
fn test_native_v1_real_dst_all_9_verbs_end_to_end() {
    let Some(zip_path) = find_scripts_zip() else {
        skip_or_fail_live("native_v1 all 9 verbs real DST Lua test: scripts.zip not found");
        return;
    };
    let mut world = spawn_native_sim_world(
        NativeScenario::OverworldSurvival,
        &zip_path,
        None,
        require_live_tests(),
        768999,
        None,
    )
    .unwrap();
    let pg = world.player_guid();
    let sim = world.sim_mut().expect("non-recording world exposes sim_mut");

    let (lan_guid, hat_guid, fire_guid, flint_guid): (u32, u32, u32, u32) = sim
        .host()
        .lua()
        .load(
            r#"
            local p = Ents[...]
            LoadPrefabFile("preparedfoods")
            LoadPrefabFile("hats")
            local inv = p.components.inventory
            p.components.health:SetCurrentHealth(100)

            local function give(pref, count)
                local e = SpawnPrefab(pref)
                assert(e, "spawn " .. pref)
                if count and e.components.stackable then e.components.stackable:SetStackSize(count) end
                inv:GiveItem(e)
                return e
            end
            give("twigs", 2)
            give("cutgrass", 2)
            give("perogies", 2)
            local lan = give("lantern")
            lan.components.fueled:SetPercent(0.4)
            local hat = give("minerhat")
            hat.components.fueled:SetPercent(0.4)
            give("lightbulb", 4)
            give("log", 2)

            local fire = SpawnPrefab("campfire")
            fire.Transform:SetPosition(1.5, 0, 0.0)
            fire.components.fueled:SetPercent(0.4)

            local fl = SpawnPrefab("flint")
            fl.Transform:SetPosition(0.0, 0, 1.5)

            return lan.GUID, hat.GUID, fire.GUID, fl.GUID
            "#,
        )
        .call(pg.0)
        .unwrap();
    sim.step_tick().unwrap();

    let exec_native = |sim: &mut dst_sim::Simulation, action: NativeAction, ticks: u32| {
        let v = extract_native_zero_cheat_view(sim, pg, None, 0, TaskConditioning::default())
            .unwrap();
        let rpcs = translate_native_action(&action, &v)
            .unwrap_or_else(|e| panic!("translate_native_action({action:?}) failed: {e}"));
        for rpc in &rpcs {
            let _typed_check = client_rpc_to_sim_rpc(rpc);
            dispatch_client_rpc(sim, rpc).unwrap();
        }
        for _ in 0..ticks {
            sim.step_tick().unwrap();
        }
    };

    // Verb 0: NONE — DirectWalking East moves Wilson +X!
    let x0 = extract_native_zero_cheat_view(sim, pg, None, 0, TaskConditioning::default())
        .unwrap()
        .player
        .x;
    exec_native(sim, NativeAction::move_only(1), 6);
    exec_native(sim, NativeAction::move_only(0), 2);
    let x1 = extract_native_zero_cheat_view(sim, pg, None, 0, TaskConditioning::default())
        .unwrap()
        .player
        .x;
    assert!(x1 > x0 + 0.5);

    // Verb 3: INV_EQUIP (instant, move-active!) — UNEQUIP axe + EQUIP axe!
    exec_native(
        sim,
        NativeAction {
            move_dir: 0,
            verb: NativeVerb::InvEquip as u8,
            arg1: 0,
            arg2: 0,
        },
        2,
    );
    let v_un =
        extract_native_zero_cheat_view(sim, pg, None, 0, TaskConditioning::default()).unwrap();
    assert!(v_un.inv[0].is_none());
    let axe_slot = v_un
        .inv
        .iter()
        .position(|o| o.as_ref().is_some_and(|s| s.prefab == "axe"))
        .expect("unequipped axe must stay in inventory") as u8;
    exec_native(
        sim,
        NativeAction {
            move_dir: 0,
            verb: NativeVerb::InvEquip as u8,
            arg1: axe_slot,
            arg2: 0,
        },
        2,
    );
    let v_eq =
        extract_native_zero_cheat_view(sim, pg, None, 0, TaskConditioning::default()).unwrap();
    assert_eq!(v_eq.inv[0].as_ref().map(|s| s.prefab.as_str()), Some("axe"));

    // Verb 4: INV_USE (buffered, move-inactive!) — EAT perogies restores HP > 100!
    let food_slot = v_eq
        .inv
        .iter()
        .position(|o| o.as_ref().is_some_and(|s| s.prefab == "perogies"))
        .unwrap() as u8;
    let hp_before = v_eq.player.hp;
    exec_native(
        sim,
        NativeAction {
            move_dir: 1, // ignored because INV_USE is buffered!
            verb: NativeVerb::InvUse as u8,
            arg1: food_slot,
            arg2: 0,
        },
        35,
    );
    let hp_after = extract_native_zero_cheat_view(sim, pg, None, 0, TaskConditioning::default())
        .unwrap()
        .player
        .hp;
    assert!(hp_after > hp_before + 10.0);

    // Verb 6: INV_APPLY_INV — refuel BOTH carried lantern AND minerhat with lightbulb!
    for (label, target_guid) in [("lantern", lan_guid), ("minerhat", hat_guid)] {
        let v = extract_native_zero_cheat_view(sim, pg, None, 0, TaskConditioning::default())
            .unwrap();
        let src = v
            .inv
            .iter()
            .position(|o| o.as_ref().is_some_and(|s| s.prefab == "lightbulb"))
            .unwrap() as u8;
        let dst = v
            .inv
            .iter()
            .position(|o| o.as_ref().is_some_and(|s| s.guid == Guid(target_guid)))
            .unwrap() as u8;
        let pct_before = v.inv[usize::from(dst)].as_ref().unwrap().pct;
        exec_native(
            sim,
            NativeAction {
                move_dir: 0,
                verb: NativeVerb::InvApplyInv as u8,
                arg1: src,
                arg2: dst,
            },
            10,
        );
        let pct_after: f64 = sim
            .host()
            .lua()
            .load("local g = ...; return Ents[g].components.fueled:GetPercent()")
            .call(target_guid)
            .unwrap();
        assert!(
            pct_after > f64::from(pct_before) + 0.05,
            "Verb 6 INV_APPLY_INV failed to refuel {label}: {pct_before:.3} -> {pct_after:.3}"
        );
    }

    // Verb 5: INV_DROP (instant, move-active!) — drop carried lantern onto the ground!
    let v_pre_drop =
        extract_native_zero_cheat_view(sim, pg, None, 0, TaskConditioning::default()).unwrap();
    let lan_slot = v_pre_drop
        .inv
        .iter()
        .position(|o| o.as_ref().is_some_and(|s| s.guid == Guid(lan_guid)))
        .unwrap() as u8;
    exec_native(
        sim,
        NativeAction {
            move_dir: 0,
            verb: NativeVerb::InvDrop as u8,
            arg1: lan_slot,
            arg2: 0,
        },
        5,
    );
    sim.host()
        .lua()
        .load("local g = ...; Ents[g].components.fueled:SetPercent(0.4)")
        .call::<()>(lan_guid)
        .unwrap();
    sim.step_tick().unwrap();
    let v_post_drop =
        extract_native_zero_cheat_view(sim, pg, None, 0, TaskConditioning::default()).unwrap();
    assert!(v_post_drop.entities.iter().any(|e| e.guid == Guid(lan_guid)));

    // Verb 7: INV_APPLY_WORLD — refuel dropped ground lantern (lightbulb) AND campfire (log)!
    // Gated strictly on replicated `<FUELTYPE>_fueled` tags (NO ground `fuel_pct` leak)!
    for (label, fuel_prefab, target_guid) in [
        ("ground_lantern", "lightbulb", lan_guid),
        ("campfire", "log", fire_guid),
    ] {
        let pct_before: f64 = sim
            .host()
            .lua()
            .load("local g = ...; return Ents[g].components.fueled:GetPercent()")
            .call(target_guid)
            .unwrap();
        let v = extract_native_zero_cheat_view(sim, pg, None, 0, TaskConditioning::default())
            .unwrap();
        let src = v
            .inv
            .iter()
            .position(|o| o.as_ref().is_some_and(|s| s.prefab == fuel_prefab))
            .unwrap() as u8;
        let ent_idx = v
            .entities
            .iter()
            .position(|e| e.guid == Guid(target_guid))
            .unwrap_or_else(|| panic!("expected {label} visible in world")) as u8;
        exec_native(
            sim,
            NativeAction {
                move_dir: 0,
                verb: NativeVerb::InvApplyWorld as u8,
                arg1: src,
                arg2: ent_idx,
            },
            35,
        );
        let pct_after: f64 = sim
            .host()
            .lua()
            .load("local g = ...; return Ents[g].components.fueled:GetPercent()")
            .call(target_guid)
            .unwrap();
        assert!(
            pct_after > pct_before + 0.05,
            "Verb 7 INV_APPLY_WORLD failed to refuel {label}: {pct_before:.3} -> {pct_after:.3}"
        );
    }

    // Verb 2: WORLD_SECONDARY — toggle ground lantern machine state (`TURNON`/`TURNOFF`)!
    let v_sec =
        extract_native_zero_cheat_view(sim, pg, None, 0, TaskConditioning::default()).unwrap();
    let lan_ent_idx = v_sec
        .entities
        .iter()
        .position(|e| e.guid == Guid(lan_guid))
        .unwrap() as u8;
    let was_on: bool = sim
        .host()
        .lua()
        .load("local g = ...; return Ents[g].components.machine:IsOn()")
        .call(lan_guid)
        .unwrap();
    exec_native(
        sim,
        NativeAction {
            move_dir: 0,
            verb: NativeVerb::WorldSecondary as u8,
            arg1: lan_ent_idx,
            arg2: 0,
        },
        30,
    );
    let now_on: bool = sim
        .host()
        .lua()
        .load("local g = ...; return Ents[g].components.machine:IsOn()")
        .call(lan_guid)
        .unwrap();
    assert_ne!(was_on, now_on);

    // Verb 1: WORLD_PRIMARY — PICKUP flint AND ATTACK spider!
    let v_pick =
        extract_native_zero_cheat_view(sim, pg, None, 0, TaskConditioning::default()).unwrap();
    let fl_idx = v_pick
        .entities
        .iter()
        .position(|e| e.guid == Guid(flint_guid))
        .unwrap() as u8;
    exec_native(
        sim,
        NativeAction {
            move_dir: 0,
            verb: NativeVerb::WorldPrimary as u8,
            arg1: fl_idx,
            arg2: 0,
        },
        45,
    );
    let v_after_pick =
        extract_native_zero_cheat_view(sim, pg, None, 0, TaskConditioning::default()).unwrap();
    assert!(v_after_pick
        .inv
        .iter()
        .any(|o| o.as_ref().is_some_and(|s| s.prefab == "flint")));

    // Spawn a fresh spider directly adjacent to Wilson before testing WORLD_PRIMARY ATTACK
    // (avoiding mid-bite hit-stagger from an earlier encounter during the previous verb checks).
    let spider_guid: u32 = sim
        .host()
        .lua()
        .load(
            r#"
            local pguid = ...
            local px, _, pz = Ents[pguid].Transform:GetWorldPosition()
            local sp = SpawnPrefab("spider")
            sp.Transform:SetPosition(px + 1.6, 0, pz)
            return sp.GUID
            "#,
        )
        .call(pg.0)
        .unwrap();
    sim.step_tick().unwrap();
    let v_pre_atk =
        extract_native_zero_cheat_view(sim, pg, None, 0, TaskConditioning::default()).unwrap();
    let sp_hp_before: f64 = sim
        .host()
        .lua()
        .load("local g = ...; return Ents[g].components.health.currenthealth")
        .call(spider_guid)
        .unwrap();
    let sp_idx = v_pre_atk
        .entities
        .iter()
        .position(|e| e.guid == Guid(spider_guid))
        .unwrap() as u8;
    let sp_snap = v_pre_atk.entities[usize::from(sp_idx)].clone();
    exec_native(
        sim,
        NativeAction {
            move_dir: 0,
            verb: NativeVerb::WorldPrimary as u8,
            arg1: sp_idx,
            arg2: 0,
        },
        45,
    );
    let (sp_hp_after, dbg_info): (f64, String) = sim
        .host()
        .lua()
        .load(
            r#"
            local pguid, sguid = ...
            local p, sp = Ents[pguid], Ents[sguid]
            local px, _, pz = p.Transform:GetWorldPosition()
            local sx, _, sz = sp.Transform:GetWorldPosition()
            local psg = p.sg and p.sg.currentstate and p.sg.currentstate.name or "nil"
            local ssg = sp.sg and sp.sg.currentstate and sp.sg.currentstate.name or "nil"
            local ba = p.bufferedaction and tostring(p.bufferedaction) or "nil"
            local w = p.components.combat and p.components.combat:GetWeapon()
            local wname = w and w.prefab or "nil"
            return sp.components.health.currenthealth,
                string.format("p=(%.2f,%.2f) sg=%s ba=%s weapon=%s sp=(%.2f,%.2f) ssg=%s alive=%s",
                    px, pz, psg, ba, wname, sx, sz, ssg, tostring(not p.components.health:IsDead()))
            "#,
        )
        .call((pg.0, spider_guid))
        .unwrap();
    assert!(
        sp_hp_after < sp_hp_before,
        "Verb 1 WORLD_PRIMARY ATTACK failed: hp {sp_hp_before} -> {sp_hp_after}; pre_snap={sp_snap:?}; post={dbg_info}"
    );
    // Remove the aggroed test spider before Verb 8 CRAFT so a spider bite cannot hit-stagger
    // Wilson out of the 30-tick `dolongaction` build state.
    sim.host()
        .lua()
        .load("local sp = Ents[...]; if sp and sp:IsValid() then sp:Remove() end")
        .call::<()>(spider_guid)
        .unwrap();
    for _ in 0..15 {
        sim.step_tick().unwrap();
    }

    // Verb 8: CRAFT — build dynamic `torch` recipe from `AllRecipes`!
    let v_craft =
        extract_native_zero_cheat_view(sim, pg, None, 0, TaskConditioning::default()).unwrap();
    let torch_rec_slot = v_craft
        .recipes
        .iter()
        .position(|r| r.name == "torch" && r.can_build)
        .expect("expected buildable 'torch' recipe in dynamic rec_obs") as u8;
    exec_native(
        sim,
        NativeAction {
            move_dir: 0,
            verb: NativeVerb::Craft as u8,
            arg1: torch_rec_slot,
            arg2: 0,
        },
        35,
    );
    let v_after_craft =
        extract_native_zero_cheat_view(sim, pg, None, 0, TaskConditioning::default()).unwrap();
    let craft_dbg: String = sim
        .host()
        .lua()
        .load(
            r#"
            local p = Ents[...]
            local inv = p.components.inventory
            local sg = p.sg and p.sg.currentstate and p.sg.currentstate.name or "nil"
            local rec = AllRecipes and AllRecipes["torch"]
            return string.format("isopen=%s isvis=%s sg=%s ba=%s has_ing=%s knows=%s hp=%.1f",
                tostring(inv and inv.isopen), tostring(inv and inv.isvisible), sg,
                tostring(p.bufferedaction),
                tostring(rec and p.components.builder:HasIngredients(rec)),
                tostring(rec and p.components.builder:KnowsRecipe(rec)),
                p.components.health.currenthealth)
            "#,
        )
        .call(pg.0)
        .unwrap();
    assert!(
        v_after_craft
            .inv
            .iter()
            .any(|o| o.as_ref().is_some_and(|s| s.prefab == "torch")),
        "Verb 8 CRAFT torch failed: {craft_dbg}; inv={:?}",
        v_after_craft
            .inv
            .iter()
            .filter_map(|o| o.as_ref().map(|s| s.prefab.as_str()))
            .collect::<Vec<_>>()
    );
}

#[test]
fn test_native_v1_real_dst_7_trap_fixes_2tier_aggro_molehat_and_zero_ground_fuel_leak() {
    let Some(zip_path) = find_scripts_zip() else {
        skip_or_fail_live("native_v1 v1.0 Final 7-trap real DST Lua test: scripts.zip not found");
        return;
    };

    // -------------------------------------------------------------------------
    // A. 2-Tier Ruins Entity Eviction Immunity + `is_aggroed` vs dormant `is_hostile`
    //    + `effect_radius` + Zero Ground `fuel_pct` Leak!
    // -------------------------------------------------------------------------
    let mut world = spawn_native_sim_world(
        NativeScenario::OverworldSurvival,
        &zip_path,
        None,
        require_live_tests(),
        768999,
        None,
    )
    .unwrap();
    let pg = world.player_guid();
    let sim = world.sim_mut().expect("non-recording world exposes sim_mut");

    let (aggro_sp_guid, dormant_sp_guid, far_lan_guid, den_guid, fire_guid): (
        u32,
        u32,
        u32,
        u32,
        u32,
    ) = sim
        .host()
        .lua()
        .load(
            r#"
            local p = Ents[...]
            -- Spawn 40 close Tier-1 background saplings/trees at 2..6u to saturate K_ENT=32!
            for i = 1, 40 do
                local ang = (i / 40.0) * math.pi * 2.0
                local r = 2.0 + (i % 5) * 0.7
                local f = SpawnPrefab("sapling")
                assert(f, "spawn sapling")
                f.Transform:SetPosition(math.cos(ang) * r, 0, math.sin(ang) * r)
            end
            -- Spawn TWO spiders at ~14u: one aggroed on Wilson, one dormant!
            local sp_aggro = SpawnPrefab("spider")
            sp_aggro.Transform:SetPosition(14.0, 0, 0.0)
            sp_aggro.components.combat:SetTarget(p)

            local sp_dormant = SpawnPrefab("spider")
            sp_dormant.Transform:SetPosition(-14.0, 0, 0.0)
            sp_dormant.components.combat:SetTarget(nil)

            -- Distant lit ground lantern at 16u (Tier 0 because light + inventoryitem + CAVE_fueled)
            local lan = SpawnPrefab("lantern")
            lan.Transform:SetPosition(0.0, 0, 16.0)
            if lan.components.machine then lan.components.machine:TurnOn() end

            -- Spiderden at (0, -10) to verify `effect_radius` >= 5.0u & `web8`!
            local den = SpawnPrefab("spiderden")
            den.Transform:SetPosition(0.0, 0, -10.0)

            -- Campfire at (3, 3) for zero ground `fuel_pct` anti-cheat verification
            local fire = SpawnPrefab("campfire")
            fire.Transform:SetPosition(3.0, 0, 3.0)
            fire.components.fueled:SetPercent(0.95)
            local log = SpawnPrefab("log")
            p.components.inventory:GiveItem(log)
            return sp_aggro.GUID, sp_dormant.GUID, lan.GUID, den.GUID, fire.GUID
            "#,
        )
        .call(pg.0)
        .unwrap();
    sim.step_tick().unwrap();

    let v = extract_native_zero_cheat_view(sim, pg, None, 0, TaskConditioning::default()).unwrap();
    assert_eq!(v.entities.len(), NATIVE_V1_MAX_ENT_SLOTS);
    // Trap 2: ALL Tier-0 distant threats/lights/dens MUST survive despite 40 closer Tier-1 saplings!
    let e_aggro = v
        .entities
        .iter()
        .find(|e| e.guid == Guid(aggro_sp_guid))
        .expect("2-tier priority must prevent 40 closer saplings from evicting aggroed spider!");
    let e_dormant = v
        .entities
        .iter()
        .find(|e| e.guid == Guid(dormant_sp_guid))
        .expect("2-tier priority must prevent 40 closer saplings from evicting dormant spider!");
    assert!(
        v.entities.iter().any(|e| e.guid == Guid(far_lan_guid)),
        "2-tier priority must prevent 40 closer saplings from evicting distant lantern!"
    );
    let e_den = v
        .entities
        .iter()
        .find(|e| e.guid == Guid(den_guid))
        .expect("2-tier priority must preserve spiderden!");

    // Trap 4: Replicated `is_aggroed` distinguishes aggroed vs dormant hostile!
    assert!(e_aggro.is_hostile && e_aggro.is_aggroed);
    assert!(e_dormant.is_hostile && !e_dormant.is_aggroed);

    // Trap 3: `spiderden` reports `effect_radius >= 5.0` and blocks South (`web8[6] < 0.7`)!
    assert!(
        e_den.effect_radius >= 5.0,
        "expected spiderden effect_radius >= 5.0, got {}",
        e_den.effect_radius
    );
    assert!(
        v.env.web8[6] < 0.75,
        "expected South web8 ray shortened by spiderden at (0, -10), got {}",
        v.env.web8[6]
    );

    // Trap 5 & `F-034` (Zero ground `fuel_pct` leak): observe the SAME campfire at BOTH 95% AND
    // 15% fuel with identical replicated `BURNABLE_fueled` tag — MUST produce identical `ADDFUEL`
    // mask, registered action, and identical `accepts_fuel_type` / `accepts_fuel_tags`!
    let log_slot_95 = v
        .inv
        .iter()
        .position(|o| o.as_ref().is_some_and(|s| s.prefab == "log"))
        .unwrap();
    let fire_idx_95 = v
        .entities
        .iter()
        .position(|e| e.guid == Guid(fire_guid))
        .unwrap();
    assert_eq!(
        v.entities[fire_idx_95].accepts_fuel_type,
        FuelTypeKind::Burnable
    );
    assert_eq!(
        v.entities[fire_idx_95].accepts_fuel_tags,
        vec!["BURNABLE".to_owned()]
    );
    assert_eq!(
        v.masks.inv_apply_world_mask[log_slot_95 * NATIVE_V1_MAX_ENT_SLOTS + fire_idx_95],
        1
    );
    assert_eq!(
        v.masks
            .inv_apply_world_actions
            .get(&(log_slot_95 as u8, fire_idx_95 as u8))
            .map(String::as_str),
        Some("ADDFUEL")
    );

    // Now drop the SAME campfire down to 15% fuel and re-extract!
    sim.host()
        .lua()
        .load("local g = ...; Ents[g].components.fueled:SetPercent(0.15)")
        .call::<()>(fire_guid)
        .unwrap();
    sim.step_tick().unwrap();
    let v_15 =
        extract_native_zero_cheat_view(sim, pg, None, 0, TaskConditioning::default()).unwrap();
    let log_slot_15 = v_15
        .inv
        .iter()
        .position(|o| o.as_ref().is_some_and(|s| s.prefab == "log"))
        .unwrap();
    let fire_idx_15 = v_15
        .entities
        .iter()
        .position(|e| e.guid == Guid(fire_guid))
        .unwrap();
    assert_eq!(
        v_15.entities[fire_idx_15].accepts_fuel_type,
        v.entities[fire_idx_95].accepts_fuel_type
    );
    assert_eq!(
        v_15.entities[fire_idx_15].accepts_fuel_tags,
        v.entities[fire_idx_95].accepts_fuel_tags
    );
    assert_eq!(
        v_15.masks.inv_apply_world_mask[log_slot_15 * NATIVE_V1_MAX_ENT_SLOTS + fire_idx_15],
        1
    );
    assert_eq!(
        v_15.masks
            .inv_apply_world_actions
            .get(&(log_slot_15 as u8, fire_idx_15 as u8))
            .map(String::as_str),
        Some("ADDFUEL")
    );

    // -------------------------------------------------------------------------
    // B. Caves Darkness + `molehat` `has_nightvision` + `light8` + Non-Networked/Limbo/Classified/NOCLICK (`F-033`)
    // -------------------------------------------------------------------------
    let mut cave_world = spawn_native_sim_world(
        NativeScenario::CavesSurvival,
        &zip_path,
        None,
        require_live_tests(),
        768999,
        None,
    )
    .unwrap();
    let cpg = cave_world.player_guid();
    let cave_sim = cave_world
        .sim_mut()
        .expect("non-recording cave_world exposes sim_mut");
    let (pos_ctrl_guid, non_net_guid, cls_guid, limbo_guid, noclick_guid): (u32, u32, u32, u32, u32) =
        cave_sim
            .host()
            .lua()
            .load(
                r#"
                local p = Ents[...]
                LoadPrefabFile("hats")
                local sp = SpawnPrefab("spider_warrior")
                assert(sp, "spawn dark spider_warrior")
                sp.Transform:SetPosition(24.0, 0, 0)

                local mh = SpawnPrefab("molehat")
                assert(mh, "spawn molehat")
                p.components.inventory:GiveItem(mh)

                -- `F-033`: Explicitly set native Rust entity prefab names AND spawn a positive visible
                -- control entity with identical setup BEFORE adding exclusion flags/tags!
                local function make_probe(name, x, with_net)
                    local e = CreateEntity()
                    e.prefab = name
                    e.entity:SetPrefabName(name)
                    e.entity:AddTransform()
                    if with_net then e.entity:AddNetwork() end
                    e.Transform:SetPosition(x, 0, 0)
                    return e
                end
                local e_pos = make_probe("visible_probe_ctrl", 1.0, true)
                local e1 = make_probe("secret_server_ctrl", 1.1, false)
                local e2 = make_probe("secret_classified", 1.2, true)
                e2:AddTag("CLASSIFIED")
                local e3 = make_probe("secret_limbo", 1.3, true)
                e3:AddTag("INLIMBO")
                local e4 = make_probe("secret_noclick", 1.4, true)
                e4:AddTag("NOCLICK")
                return e_pos.GUID, e1.GUID, e2.GUID, e3.GUID, e4.GUID
                "#,
            )
            .call(cpg.0)
            .unwrap();
    cave_sim.step_tick().unwrap();

    let mut mem = WitnessedPoiMemory::default();
    let vc_dark = extract_native_zero_cheat_view(
        cave_sim,
        cpg,
        Some(&mut mem),
        0,
        TaskConditioning::default(),
    )
    .unwrap();
    assert!(vc_dark.env.is_caves);
    assert!(!vc_dark.player.has_nightvision);
    // `F-033` positive control MUST appear in BOTH `entities` AND `witnessed_pois`!
    assert!(
        vc_dark.entities.iter().any(|e| e.guid == Guid(pos_ctrl_guid) && e.prefab == "visible_probe_ctrl"),
        "F-033 positive visible control must appear in extracted entities"
    );
    assert!(
        vc_dark.witnessed_pois.iter().any(|p| p.prefab == "visible_probe_ctrl"),
        "F-033 positive visible control must appear in witnessed_pois"
    );
    for (forbidden_guid, forbidden) in [
        (non_net_guid, "secret_server_ctrl"),
        (cls_guid, "secret_classified"),
        (limbo_guid, "secret_limbo"),
        (noclick_guid, "secret_noclick"),
    ] {
        assert!(
            !vc_dark.entities.iter().any(|e| e.guid == Guid(forbidden_guid) || e.prefab == forbidden),
            "F-033/F-024: {forbidden} must be excluded from entities"
        );
        assert!(
            !vc_dark.witnessed_pois.iter().any(|p| p.prefab == forbidden),
            "F-033/F-024: {forbidden} must be excluded from witnessed_pois"
        );
    }
    assert!(
        !vc_dark.entities.iter().any(|e| e.prefab == "spider_warrior"),
        "without molehat, unlit spider_warrior at 24u in Caves darkness MUST be hidden"
    );

    // Equip molehat via native `InvEquip` (verb 3) -> nightvision turns ON, dark spider becomes visible, light8 == 1.0!
    let mh_slot = vc_dark
        .inv
        .iter()
        .position(|o| o.as_ref().is_some_and(|s| s.prefab == "molehat"))
        .unwrap() as u8;
    let rpcs = translate_native_action(
        &NativeAction {
            move_dir: 0,
            verb: NativeVerb::InvEquip as u8,
            arg1: mh_slot,
            arg2: 0,
        },
        &vc_dark,
    )
    .unwrap();
    for rpc in &rpcs {
        dispatch_client_rpc(cave_sim, rpc).unwrap();
    }
    cave_sim.step_tick().unwrap();
    let vc_nv =
        extract_native_zero_cheat_view(cave_sim, cpg, None, 0, TaskConditioning::default())
            .unwrap();
    assert!(
        vc_nv.player.has_nightvision,
        "equipping molehat must set player.has_nightvision == true"
    );
    assert!(vc_nv.env.light8.iter().all(|&x| (x - 1.0).abs() < 1e-5));
    assert!(
        vc_nv.entities.iter().any(|e| e.prefab == "spider_warrior"),
        "with molehat nightvision, spider_warrior at 24u in Caves darkness MUST become visible!"
    );
}

#[test]
fn record_policy_protocol_and_replay_alignment() {
    use std::process::{Command, Stdio};
    let Some(zip) = find_scripts_zip() else {
        skip_or_fail_live("policy recording requires scripts.zip");
        return;
    };
    let dir = OwnedTempDir::create_unique("dst_rl_policy");
    let replay = dir.path().join("episode.dstreplay");
    let mut child = Command::new(env!("CARGO_BIN_EXE_dst-sim-cli"))
        .args(["record-policy", "--scenario", "spider_combat", "--max-steps", "2",
               "--checkpoint-step", "123", "--scripts-zip"])
        .arg(zip)
        .arg("--replay")
        .arg(&replay)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let stop = serde_json::json!({
        "move_dir":0, "verb":0, "arg1":0, "arg2":0, "value":0.25,
        "entropy":0.0, "log_prob":0.0, "move_probs":[1,0,0,0,0,0,0,0,0],
        "verb_probs":[1,0,0,0,0,0,0,0,0],
    });
    writeln!(child.stdin.take().unwrap(), "{stop}\n{stop}").unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    let parse = |line: &str| serde_json::from_str::<serde_json::Value>(line).unwrap();
    let lines: Vec<_> = std::str::from_utf8(&output.stdout).unwrap().lines().map(parse).collect();
    assert_eq!(lines.len(), 3);
    for (i, obs) in lines[..2].iter().enumerate() {
        assert_eq!(obs["type"], "obs");
        assert_eq!(obs["tick"], 2 * i);
        for (key, n) in [("obs", 2347), ("ids", 120), ("masks", 2250)] {
            assert_eq!(obs[key].as_array().unwrap().len(), n);
        }
    }
    assert_eq!(lines[2]["outcome"], "truncated");
    let mut reader = ReplayReader::open(&replay).unwrap();
    assert_eq!(reader.meta().checkpoint_step, Some(123));
    assert_eq!(reader.total_ticks(), 5);
    let frame = reader.frame_at(2).unwrap();
    let snap = frame.rl_step.as_ref().unwrap();
    assert!(frame.entities.iter().any(|e| e.slot == Some(0)));
    let zst_path = replay.with_extension("rl.jsonl.zst");
    let text = if zst_path.exists() {
        let compressed = std::fs::read(&zst_path).unwrap();
        String::from_utf8(zstd::decode_all(compressed.as_slice()).unwrap()).unwrap()
    } else {
        std::fs::read_to_string(replay.with_extension("rl.jsonl")).unwrap()
    };
    let row = parse(text.lines().nth(2).unwrap());
    assert_eq!(row["tick"], 2);
    assert_eq!(row["policy"]["value"], 0.25);
    assert_eq!(row["policy"]["reward"].as_f64().unwrap() as f32, snap.reward);
}

#[test]
fn test_native_v1_real_sim_trial_and_replay_export() {
    let Some(zip_path) = find_scripts_zip() else {
        skip_or_fail_live("native_v1 real sim trial: scripts.zip not found");
        return;
    };
    let owned_dir = OwnedTempDir::create_unique("dst_rl_native_v1_trial");
    let replay_out = owned_dir.path().join("native_v1_spider.dstreplay");
    let world = spawn_native_sim_world(
        NativeScenario::SpiderCombat,
        &zip_path,
        None,
        require_live_tests(),
        768999,
        Some(replay_out.clone()),
    )
    .unwrap();

    let sum = run_native_sim_trial(
        world,
        LatencyConfig::live_lag_comp_off(),
        768999,
        30,
        2,
        TaskConditioning {
            mode: NativeScenario::SpiderCombat.default_task_mode(),
            waypoint: None,
        },
        |view| {
            if let Some((idx, ent)) = view
                .entities
                .iter()
                .enumerate()
                .find(|(i, e)| e.is_hostile && view.masks.world_primary_mask[*i] != 0)
            {
                let d = (ent.x - view.player.x).hypot(ent.z - view.player.z);
                if d <= 2.5 {
                    return NativeAction {
                        move_dir: 0,
                        verb: NativeVerb::WorldPrimary as u8,
                        arg1: idx as u8,
                        arg2: 0,
                    };
                }
            }
            NativeAction::move_only(1)
        },
    )
    .unwrap();
    assert_eq!(sum.schema_version, NATIVE_V1_SCHEMA_VERSION);
    assert_eq!(sum.steps_run, 30);
    assert_eq!(sum.ticks_run, 60);
    assert!(sum.rpcs_enqueued > 0 && sum.rpcs_delivered > 0);
    let moved = (sum.player_end_pos[0] - sum.player_start_pos[0])
        .hypot(sum.player_end_pos[1] - sum.player_start_pos[1]);
    assert!(moved > 0.5);

    let mut reader = ReplayReader::open(&replay_out).unwrap();
    assert_eq!(reader.total_ticks(), 60);
    let first = reader.frame_by_index(0).unwrap();
    assert!(first.rl_step.is_some());
    assert!(first.entities.iter().any(|e| e.slot.is_some()));
    assert!(reader.frame_by_index(1).unwrap().rl_step.is_none());
    let (_t0, t1) = reader.tick_range().unwrap();
    assert!(reader.frame_at(t1).unwrap().player.is_some());
}

#[test]
fn test_gate_t6_real_sim_mapunet_exploration_end_to_end() {
    let Some(zip_path) = find_scripts_zip() else {
        skip_or_fail_live("Gate T6 MapUNet: scripts.zip not found locally");
        return;
    };
    let dst_mcp = sibling_dst_mcp_root();
    let mod_dir = dst_mcp.join("mod/scripts/dst_mcp");
    let npz_path = dst_mcp.join(".local/map_dataset/surface/map_00000.npz");
    if !mod_dir.join("map_unet_client.lua").is_file()
        || !mod_dir.join("map_unet_surface.lua").is_file()
        || !npz_path.is_file()
    {
        skip_or_fail_live("Gate T6 MapUNet: sibling MobileUNet-64 or map_00000.npz not present");
        return;
    }

    let owned_dir = OwnedTempDir::create_unique("dst_rl_t6_mapunet");
    let replay_out = owned_dir.path().join("rl_t6_mapunet_surface.dstreplay");
    let world = spawn_mapunet_sim_world_with_options(
        &zip_path,
        None,
        require_live_tests(),
        &npz_path,
        42,
        Some(replay_out.clone()),
    )
    .unwrap();
    let mut oracle = LuaMobileUNetOracle::load(&mod_dir).unwrap();

    let sum = run_mapunet_sim_trial(
        world,
        &mut oracle,
        "poi_pigking",
        LatencyConfig::live_lag_comp_off(),
        42,
        20,
        6,
        10,
    )
    .unwrap();
    assert_eq!(sum.oracle_queries, 2);
    assert!(sum.revealed_tiles_end > sum.revealed_tiles_start);
    assert!(sum.travel_distance_u > 8.0);

    let mut reader = ReplayReader::open(&replay_out).unwrap();
    assert_eq!(reader.total_ticks(), sum.ticks_run as u32);
    let (_t0, t1) = reader.tick_range().unwrap();
    assert!(reader.frame_at(t1).unwrap().player.is_some());
}

#[test]
fn test_bug2_caves_mapunet_equips_lit_lantern_and_honors_obs_delay_when_present() {
    let Some(zip_path) = find_scripts_zip() else {
        skip_or_fail_live("#61-Bug2 Caves MapUNet test: scripts.zip not found locally");
        return;
    };
    let npz_path = sibling_dst_mcp_root().join(".local/map_dataset/caves/map_00000.npz");
    if !npz_path.is_file() {
        skip_or_fail_live("#61-Bug2 Caves MapUNet test: caves/map_00000.npz not present");
        return;
    }

    let mut world = spawn_mapunet_sim_world_with_options(
        &zip_path,
        None,
        require_live_tests(),
        &npz_path,
        42,
        None,
    )
    .unwrap();
    let pg = world.player_guid();
    for _ in 0..5 {
        world
            .sim_mut()
            .expect("non-recording world exposes sim_mut")
            .step_tick()
            .unwrap();
    }
    let v = extract_native_zero_cheat_view(
        world.sim(),
        pg,
        None,
        0,
        TaskConditioning::default(),
    )
    .unwrap();
    assert!(v.env.is_caves);
    assert_eq!(
        v.inv[0].as_ref().map(|s| s.prefab.as_str()),
        Some("lantern")
    );
    assert!(v.player.in_light);
    assert!(v.player.alive);

    let mut heur = HeuristicFrontierOracle;
    let sum = run_mapunet_sim_trial(
        world,
        &mut heur,
        "poi_ruins_sacred",
        LatencyConfig {
            rtt_mean_ms: 85.0,
            rtt_jitter_ms: 15.0,
            obs_delay_ticks: 3,
        },
        42,
        10,
        6,
        5,
    )
    .unwrap();
    assert!(sum.oracle_queries >= 2);
    assert!(sum.revealed_tiles_end >= sum.revealed_tiles_start);
}

#[test]
fn test_f069_r3_empty_mapunet_replan_enqueues_stop_walking() {
    let Some(zip_path) = find_scripts_zip() else {
        skip_or_fail_live("F-069 empty MapUNet replan test: scripts.zip not found locally");
        return;
    };
    let owned_dir = OwnedTempDir::create_unique("dst_rl_f069_stop_walk");
    let replay_out = owned_dir.path().join("f069_empty_replan.dstreplay");
    let world = spawn_native_sim_world(
        NativeScenario::OverworldSurvival,
        &zip_path,
        None,
        require_live_tests(),
        768999,
        Some(replay_out.clone()),
    )
    .unwrap();

    struct OneShotThenEmptyOracle {
        calls: u32,
    }
    impl MapOracle for OneShotThenEmptyOracle {
        fn predict(&mut self, req: &MapPredictRequest) -> Result<MapPredictResponse, RlError> {
            self.calls += 1;
            let mut preds = std::collections::HashMap::new();
            let frontiers = if self.calls == 1 {
                vec![RankedFrontier {
                    x: 40.0,
                    z: 0.0,
                    score: 1.0,
                    travel_tiles: 10.0,
                    branch_id: Some("f_east".to_owned()),
                }]
            } else {
                Vec::new()
            };
            for t in &req.targets {
                preds.insert(
                    t.clone(),
                    TargetPrediction {
                        channel: t.clone(),
                        kind: "poi".to_owned(),
                        max_fog_prob: 0.5,
                        peaks: Vec::new(),
                        ranked_frontiers: frontiers.clone(),
                        heat_cells: Vec::new(),
                    },
                );
            }
            Ok(MapPredictResponse {
                backend: "mock_empty_replan".to_owned(),
                shard: req.shard.clone(),
                taxonomy_hash: TAXONOMY_HASH.to_owned(),
                revealed_tiles: req.revealed_tiles.len(),
                latency_ms: 0.0,
                predictions: preds,
            })
        }
    }

    let mut oracle = OneShotThenEmptyOracle { calls: 0 };
    let sum = run_mapunet_sim_trial(
        world,
        &mut oracle,
        "poi_pigking",
        LatencyConfig::headless_zero(),
        77,
        10,
        4,
        5,
    )
    .unwrap();
    assert!(sum.oracle_queries >= 2);
    assert!(sum.last_top_frontier.is_none());
    let mut rdr = ReplayReader::open(&replay_out).unwrap();
    let (_t0, t1) = rdr.tick_range().unwrap();
    let frame_end = rdr.frame_at(t1).unwrap();
    let end_p = frame_end.player.as_ref().unwrap();
    assert!(
        end_p.vel.x.abs() < 0.05 && end_p.vel.z.abs() < 0.05,
        "F-069: empty replan must stop Wilson, got vel={:?}",
        end_p.vel
    );
    assert!(sum.travel_distance_u > 2.0 && sum.travel_distance_u < 6.0);
}

// =========================================================================
// 13b. Round 1 Codex Regression Suite (Pool Dynamics, Anti-Farm, Backpack,
//      Lights, Split-Stack Craft, Yaw, F-001/F-004/F-005/F-007/F-008/F-018/F-019/F-020)
// =========================================================================

fn step_compass_toward(dx: f32, dz: f32) -> u8 {
    if dx.hypot(dz) < 1e-4 {
        return 0;
    }
    let mut ang = dz.atan2(dx);
    if ang < 0.0 {
        ang += std::f32::consts::TAU;
    }
    (((ang / std::f32::consts::FRAC_PI_4).round() as usize) % 8) as u8 + 1
}

#[test]
fn test_r1_pool_combat_survival_antifarm_backpack_lights_craft_yaw_and_atomic_unused_bytes() {
    let mut r = [0.0f32; 1];
    let mut d = [0u8; 1];

    // -------------------------------------------------------------------------
    // A. `F-009`: SpiderCombat — aggroed spider chases Wilson, telegraphs attack,
    //    deals armor-mitigated damage, degrades armor; killing spider triggers `done == 1`!
    // -------------------------------------------------------------------------
    let mut sp_pool = SimPool::new(SimPoolConfig {
        num_envs: 1,
        scenario: PoolScenario::SpiderCombat,
        base_seed: 42,
        ticks_per_step: 1,
        max_episode_steps: 400,
        latency: LatencyConfig::headless_zero(),
    })
    .unwrap();
    let armor_pct_0 = sp_pool.env_view(0).unwrap().inv[1].as_ref().unwrap().pct;
    let mut saw_telegraph = false;
    let mut took_damage = false;
    for _ in 0..160 {
        sp_pool
            .step(&[NativeAction::move_only(0)], &mut r, &mut d)
            .unwrap();
        let v = sp_pool.env_view(0).unwrap();
        if v.entities.iter().any(|e| e.prefab == "spider" && e.attacking) {
            saw_telegraph = true;
        }
        if sp_pool.eval_player_hp(0).unwrap() < 150.0 {
            took_damage = true;
            break;
        }
    }
    assert!(saw_telegraph, "F-009: aggroed spider must telegraph attack in ent_obs");
    assert!(took_damage, "F-009: aggroed spider must deal real damage to standing Wilson");
    // `F-039`: Build 768999 2-piece 80% armor stacking on 20 dmg -> exact 4.0 HP dmg (`150 -> 146`)
    // and proportional 8.0 durability wear each (`8/315 ≈ 0.0254`, quantized to `<= 0.98`)!
    let hp_after_bite = sp_pool.eval_player_hp(0).unwrap();
    assert!(
        (hp_after_bite - 146.0).abs() < 1e-3,
        "F-039: 2x80% armor on 20-dmg spider bite must deal exact 4.0 HP dmg (146.0), got {hp_after_bite}"
    );
    let armor_pct_after = sp_pool.env_view(0).unwrap().inv[1].as_ref().unwrap().pct;
    let body_pct_after = sp_pool.env_view(0).unwrap().inv[2].as_ref().unwrap().pct;
    assert!(
        armor_pct_after < armor_pct_0 && (armor_pct_after - body_pct_after).abs() < 1e-5,
        "F-039: both 80% armor pieces must lose equal proportional durability ({armor_pct_0} -> head={armor_pct_after}, body={body_pct_after})"
    );

    // Fight spider to death -> SpiderCombat terminates on combat victory (`done == 1`)!
    // `F-009`: Build 768999 `SGwilson` normal weapon attack: 12-tick cooldown, 8-tick impact,
    // 13-tick `attack` state (`attacking == true`, NO `busy` tag -> `busy == false`!), so 4 axe swings take >= 40 ticks!
    let mut combat_won = false;
    let mut kill_ticks = 0u32;
    let mut saw_player_attack_state = false;
    for _ in 0..240 {
        let v = sp_pool.env_view(0).unwrap();
        if v.player.attacking {
            assert!(
                !v.player.busy,
                "F-009: normal weapon attack state must NOT set busy tag (`SGwilson.lua:10801`)"
            );
            saw_player_attack_state = true;
        }
        let act = if let Some((idx, ent)) = v
            .entities
            .iter()
            .enumerate()
            .find(|(i, e)| e.prefab == "spider" && v.masks.world_primary_mask[*i] != 0)
        {
            let dist = (ent.x - v.player.x).hypot(ent.z - v.player.z);
            if dist <= 2.8 {
                NativeAction {
                    move_dir: 0,
                    verb: NativeVerb::WorldPrimary as u8,
                    arg1: idx as u8,
                    arg2: 0,
                }
            } else {
                NativeAction::move_only(step_compass_toward(ent.x - v.player.x, ent.z - v.player.z))
            }
        } else {
            NativeAction::move_only(0)
        };
        sp_pool.step(&[act], &mut r, &mut d).unwrap();
        kill_ticks += 1;
        if d[0] == 1 {
            combat_won = true;
            break;
        }
    }
    assert!(combat_won, "F-009: killing encounter spider must terminate SpiderCombat");
    assert!(
        saw_player_attack_state,
        "F-009: Wilson must enter visible attacking (!busy) swing state"
    );
    assert!(
        kill_ticks >= 40,
        "F-009: 4 axe swings with 13-tick attack state / 8-tick impact must take >= 40 ticks, took {kill_ticks}"
    );

    // -------------------------------------------------------------------------
    // B. `F-009` + `F-013`: AncientGuardian — stowed lantern & picked-up ground lantern BOTH
    //    illuminate Wilson; turning off light in pitch dark triggers Charlie strike at 120 ticks!
    // -------------------------------------------------------------------------
    let mut ag_pool = SimPool::new(SimPoolConfig {
        num_envs: 1,
        scenario: PoolScenario::AncientGuardian,
        base_seed: 9,
        ticks_per_step: 1,
        max_episode_steps: 500,
        latency: LatencyConfig::headless_zero(),
    })
    .unwrap();
    // Equip stowed lantern (slot 3 -> hands slot 0), then turn off ground lantern -> STILL lit!
    ag_pool
        .step(
            &[NativeAction {
                move_dir: 0,
                verb: NativeVerb::InvEquip as u8,
                arg1: 3, // stowed lantern
                arg2: 0,
            }],
            &mut r,
            &mut d,
        )
        .unwrap();
    assert!(
        ag_pool.env_view(0).unwrap().inv[0]
            .as_ref()
            .is_some_and(|s| s.prefab == "lantern" && s.light_active && s.light_radius > 0.0),
        "F-013: equipping stowed Guardian lantern must activate light with positive radius"
    );
    let gl_idx = ag_pool
        .env_view(0)
        .unwrap()
        .entities
        .iter()
        .position(|e| e.prefab == "lantern")
        .unwrap() as u8;
    ag_pool
        .step(
            &[NativeAction {
                move_dir: 0,
                verb: NativeVerb::WorldSecondary as u8,
                arg1: gl_idx,
                arg2: 0,
            }],
            &mut r,
            &mut d,
        )
        .unwrap();
    assert!(
        ag_pool.env_view(0).unwrap().player.in_light,
        "F-013: Wilson wearing stowed Guardian lantern must remain in_light after turning off ground lantern"
    );

    // `F-041` & `F-051`: Ground lantern `RightClick` (`TURNON`/`TURNOFF`) MUST require `<= 3.5u` at
    // arrival! Every lookup uses `.expect(...)` (NEVER `if let Some` silently skipping!), with
    // explicit distance assertions and positive controls at `<= 3.5u` for BOTH `TURNOFF` and `TURNON`!
    {
        // Positive control 1: `TURNOFF` above at `dist = 1.0u <= 3.5u` already turned ground lantern OFF.
        let v_off = ag_pool.env_view(0).unwrap();
        let gl_off = v_off
            .entities
            .iter()
            .find(|e| e.prefab == "lantern")
            .expect("F-051: ground lantern must remain visible after TURNOFF under carried lantern");
        assert!(
            gl_off.light_radius == 0.0 && gl_off.secondary_action.as_deref() == Some("TURNON"),
            "F-051 positive control: in-range TURNOFF must extinguish ground lantern"
        );
    }

    // Immediate out-of-range `TURNON` rejection: walk East 16 ticks (`x = 3.2`, `dist = 4.2u > 3.5u`,
    // still strictly inside Wilson's `~6.01u` carried lantern light so unlit ground lantern stays visible!).
    for _ in 0..16 {
        ag_pool
            .step(&[NativeAction::move_only(1)], &mut r, &mut d)
            .unwrap();
    }
    let far_gl_idx = {
        let v = ag_pool.env_view(0).unwrap();
        let (idx, gl) = v
            .entities
            .iter()
            .enumerate()
            .find(|(_, e)| e.prefab == "lantern")
            .expect("F-051: unlit ground lantern at ~4.2u must remain visible under carried lantern");
        let dist = (gl.x - v.player.x).hypot(gl.z - v.player.z);
        assert!(
            dist > 3.5 && dist < 5.5,
            "F-051: expected ground lantern distance in (3.5, 5.5), got {dist:.2}"
        );
        assert_eq!(gl.light_radius, 0.0);
        assert_eq!(gl.secondary_action.as_deref(), Some("TURNON"));
        idx as u8
    };
    ag_pool
        .step(
            &[NativeAction {
                move_dir: 0,
                verb: NativeVerb::WorldSecondary as u8,
                arg1: far_gl_idx,
                arg2: 0,
            }],
            &mut r,
            &mut d,
        )
        .unwrap();
    {
        let v = ag_pool.env_view(0).unwrap();
        let gl = v
            .entities
            .iter()
            .find(|e| e.prefab == "lantern")
            .expect("F-051: unlit ground lantern must remain visible after rejected remote TURNON");
        assert!(
            gl.light_radius == 0.0 && gl.secondary_action.as_deref() == Some("TURNON"),
            "F-041/F-051: distant ground lantern (>3.5u) must NOT toggle ON remotely via RightClick"
        );
    }

    // Positive control 2 (`TURNON` at `<= 3.5u`): walk West 8 ticks (`x = 1.6`, `dist = 2.6u <= 3.5u`).
    for _ in 0..8 {
        ag_pool
            .step(&[NativeAction::move_only(5)], &mut r, &mut d)
            .unwrap();
    }
    let near_gl_idx = {
        let v = ag_pool.env_view(0).unwrap();
        let (idx, gl) = v
            .entities
            .iter()
            .enumerate()
            .find(|(_, e)| e.prefab == "lantern")
            .expect("F-051: ground lantern must be visible at ~2.6u");
        let dist = (gl.x - v.player.x).hypot(gl.z - v.player.z);
        assert!(
            dist <= 3.5,
            "F-051 positive control: expected dist <= 3.5 before TURNON, got {dist:.2}"
        );
        idx as u8
    };
    ag_pool
        .step(
            &[NativeAction {
                move_dir: 0,
                verb: NativeVerb::WorldSecondary as u8,
                arg1: near_gl_idx,
                arg2: 0,
            }],
            &mut r,
            &mut d,
        )
        .unwrap();
    {
        let v = ag_pool.env_view(0).unwrap();
        let gl = v
            .entities
            .iter()
            .find(|e| e.prefab == "lantern")
            .expect("F-051: ground lantern must be visible after in-range TURNON");
        assert!(
            gl.light_radius > 0.0 && gl.secondary_action.as_deref() == Some("TURNOFF"),
            "F-051 positive control: in-range TURNON (<=3.5u) must ignite ground lantern"
        );
    }

    // Immediate out-of-range `TURNOFF` rejection: walk East 8 ticks back to `dist ≈ 4.2u > 3.5u`.
    for _ in 0..8 {
        ag_pool
            .step(&[NativeAction::move_only(1)], &mut r, &mut d)
            .unwrap();
    }
    let far_lit_idx = {
        let v = ag_pool.env_view(0).unwrap();
        let (idx, gl) = v
            .entities
            .iter()
            .enumerate()
            .find(|(_, e)| e.prefab == "lantern")
            .expect("F-051: lit ground lantern at ~4.2u must be visible");
        let dist = (gl.x - v.player.x).hypot(gl.z - v.player.z);
        assert!(
            dist > 3.5 && dist < 5.5,
            "F-051: expected dist in (3.5, 5.5) before remote TURNOFF, got {dist:.2}"
        );
        assert!(gl.light_radius > 0.0 && gl.secondary_action.as_deref() == Some("TURNOFF"));
        idx as u8
    };
    ag_pool
        .step(
            &[NativeAction {
                move_dir: 0,
                verb: NativeVerb::WorldSecondary as u8,
                arg1: far_lit_idx,
                arg2: 0,
            }],
            &mut r,
            &mut d,
        )
        .unwrap();
    {
        let v = ag_pool.env_view(0).unwrap();
        let gl = v
            .entities
            .iter()
            .find(|e| e.prefab == "lantern")
            .expect("F-051: lit ground lantern must remain visible after rejected remote TURNOFF");
        assert!(
            gl.light_radius > 0.0 && gl.secondary_action.as_deref() == Some("TURNOFF"),
            "F-041/F-051: distant ground lantern (>3.5u) must NOT toggle OFF remotely via RightClick"
        );
    }

    // `F-041` & `F-051` delayed arrival check: assert `dist <= 3.5u` strictly BEFORE enqueuing
    // `TURNOFF` while walking East, then assert `dist > 3.5u` AT arrival (3 ticks later) -> stays ON!
    let mut ag_delay = SimPool::new(SimPoolConfig {
        num_envs: 1,
        scenario: PoolScenario::AncientGuardian,
        base_seed: 9,
        ticks_per_step: 1,
        max_episode_steps: 200,
        latency: LatencyConfig {
            rtt_mean_ms: 100.0, // exact 3-tick RPC delay
            rtt_jitter_ms: 0.0,
            obs_delay_ticks: 0,
        },
    })
    .unwrap();
    // Equip stowed lantern and let delayed InvEquip arrive before walking.
    ag_delay
        .step(
            &[NativeAction {
                move_dir: 0,
                verb: NativeVerb::InvEquip as u8,
                arg1: 3,
                arg2: 0,
            }],
            &mut r,
            &mut d,
        )
        .unwrap();
    for _ in 0..4 {
        ag_delay
            .step(&[NativeAction::move_only(0)], &mut r, &mut d)
            .unwrap();
    }
    // Walk East until measured distance reaches `[2.95, 3.35]` (strictly `<= 3.5u` BEFORE enqueue!).
    for _ in 0..24 {
        let v = ag_delay.env_view(0).unwrap();
        let gl = v
            .entities
            .iter()
            .find(|e| e.prefab == "lantern")
            .expect("F-051 delayed: ground lantern must be visible while approaching threshold");
        if (gl.x - v.player.x).hypot(gl.z - v.player.z) >= 2.95 {
            break;
        }
        ag_delay
            .step(&[NativeAction::move_only(1)], &mut r, &mut d)
            .unwrap();
    }
    let gl_delay_idx = {
        let v = ag_delay.env_view(0).unwrap();
        let (idx, gl) = v
            .entities
            .iter()
            .enumerate()
            .find(|(_, e)| e.prefab == "lantern")
            .expect("F-051 delayed: ground lantern must be visible immediately before enqueuing TURNOFF");
        let dist_before = (gl.x - v.player.x).hypot(gl.z - v.player.z);
        assert!(
            (2.95..=3.5).contains(&dist_before),
            "F-051 delayed: MUST enqueue TURNOFF while strictly <= 3.5u (got {dist_before:.2}u)"
        );
        assert!(gl.light_radius > 0.0 && gl.secondary_action.as_deref() == Some("TURNOFF"));
        idx as u8
    };
    // Enqueue TURNOFF (delivers in 3 ticks); Wilson's active East walk carries him past 3.5u before arrival!
    ag_delay
        .step(
            &[NativeAction {
                move_dir: 0,
                verb: NativeVerb::WorldSecondary as u8,
                arg1: gl_delay_idx,
                arg2: 0,
            }],
            &mut r,
            &mut d,
        )
        .unwrap();
    for _ in 0..2 {
        ag_delay
            .step(&[NativeAction::move_only(1)], &mut r, &mut d)
            .unwrap();
    }
    // Right at arrival boundary (3 ticks elapsed): confirm Wilson crossed `> 3.5u` BEFORE `TURNOFF` delivers!
    {
        let v = ag_delay.env_view(0).unwrap();
        let gl = v
            .entities
            .iter()
            .find(|e| e.prefab == "lantern")
            .expect("F-051 delayed: ground lantern must remain visible at arrival tick");
        let dist_at_arrival = (gl.x - v.player.x).hypot(gl.z - v.player.z);
        assert!(
            dist_at_arrival > 3.5 && dist_at_arrival < 5.5,
            "F-051 delayed: expected dist > 3.5u at TURNOFF arrival tick, got {dist_at_arrival:.2}u"
        );
    }
    // Step 2 more ticks so delayed `TURNOFF` is guaranteed delivered & settled.
    for _ in 0..2 {
        ag_delay
            .step(&[NativeAction::move_only(0)], &mut r, &mut d)
            .unwrap();
    }
    {
        let v = ag_delay.env_view(0).unwrap();
        let gl_after = v
            .entities
            .iter()
            .find(|e| e.prefab == "lantern")
            .expect("F-051 delayed: ground lantern must remain visible after delayed TURNOFF delivery");
        let dist_after = (gl_after.x - v.player.x).hypot(gl_after.z - v.player.z);
        assert!(dist_after > 3.5 && dist_after < 5.5);
        assert!(
            gl_after.light_radius > 0.0 && gl_after.secondary_action.as_deref() == Some("TURNOFF"),
            "F-041/F-051: delayed TURNOFF arriving after moving beyond 3.5u must leave lantern ON"
        );
    }

    // Positive delayed control: identical 3-tick RTT, Wilson stops at `<= 3.5u` before enqueuing
    // `TURNOFF` and stays `<= 3.5u` at arrival -> ground lantern MUST turn OFF!
    let mut ag_delay_ok = SimPool::new(SimPoolConfig {
        num_envs: 1,
        scenario: PoolScenario::AncientGuardian,
        base_seed: 9,
        ticks_per_step: 1,
        max_episode_steps: 200,
        latency: LatencyConfig {
            rtt_mean_ms: 100.0,
            rtt_jitter_ms: 0.0,
            obs_delay_ticks: 0,
        },
    })
    .unwrap();
    ag_delay_ok
        .step(
            &[NativeAction {
                move_dir: 0,
                verb: NativeVerb::InvEquip as u8,
                arg1: 3,
                arg2: 0,
            }],
            &mut r,
            &mut d,
        )
        .unwrap();
    for _ in 0..4 {
        ag_delay_ok
            .step(&[NativeAction::move_only(0)], &mut r, &mut d)
            .unwrap();
    }
    let gl_ok_idx = {
        let v = ag_delay_ok.env_view(0).unwrap();
        let (idx, gl) = v
            .entities
            .iter()
            .enumerate()
            .find(|(_, e)| e.prefab == "lantern")
            .expect("F-051 positive delayed control: ground lantern must be visible");
        let dist = (gl.x - v.player.x).hypot(gl.z - v.player.z);
        assert!(dist <= 3.5);
        idx as u8
    };
    ag_delay_ok
        .step(
            &[NativeAction {
                move_dir: 0,
                verb: NativeVerb::WorldSecondary as u8,
                arg1: gl_ok_idx,
                arg2: 0,
            }],
            &mut r,
            &mut d,
        )
        .unwrap();
    for _ in 0..4 {
        ag_delay_ok
            .step(&[NativeAction::move_only(0)], &mut r, &mut d)
            .unwrap();
    }
    {
        let v = ag_delay_ok.env_view(0).unwrap();
        let gl_ok = v
            .entities
            .iter()
            .find(|e| e.prefab == "lantern")
            .expect("F-051 positive delayed control: ground lantern must remain visible after TURNOFF");
        assert!(
            gl_ok.light_radius == 0.0 && gl_ok.secondary_action.as_deref() == Some("TURNON"),
            "F-051 positive delayed control: delayed TURNOFF arriving at <= 3.5u must extinguish lantern"
        );
    }

    // Now test picking up the ground lantern on a fresh AG env & equipping it (`F-013`)!
    let mut ag_pick = SimPool::new(SimPoolConfig {
        num_envs: 1,
        scenario: PoolScenario::AncientGuardian,
        base_seed: 9,
        ticks_per_step: 1,
        max_episode_steps: 500,
        latency: LatencyConfig::headless_zero(),
    })
    .unwrap();
    let gl_idx2 = ag_pick
        .env_view(0)
        .unwrap()
        .entities
        .iter()
        .position(|e| e.prefab == "lantern")
        .unwrap() as u8;
    ag_pick
        .step(
            &[NativeAction {
                move_dir: 0,
                verb: NativeVerb::WorldPrimary as u8,
                arg1: gl_idx2,
                arg2: 0,
            }],
            &mut r,
            &mut d,
        )
        .unwrap();
    // Picked-up lantern landed in a main slot (distinct from stowed lantern in slot 3).
    let picked_slot = ag_pick
        .env_view(0)
        .unwrap()
        .inv
        .iter()
        .enumerate()
        .find(|(i, o)| *i > 3 && o.as_ref().is_some_and(|s| s.prefab == "lantern"))
        .map(|(i, _)| i as u8)
        .expect("picked up ground lantern must be in main slot > 3");
    ag_pick
        .step(
            &[NativeAction {
                move_dir: 0,
                verb: NativeVerb::InvEquip as u8,
                arg1: picked_slot,
                arg2: 0,
            }],
            &mut r,
            &mut d,
        )
        .unwrap();
    assert!(
        ag_pick.env_view(0).unwrap().player.in_light,
        "F-013: equipping picked-up Guardian ground lantern must illuminate Wilson"
    );

    // `F-010` (CavesSurvival single-harvest `flower_cave` extinguishes light & removes `PICK` mask)
    // + `F-009` (Charlie darkness strike after 120 continuous pitch-dark ticks)!
    let mut cave_dark = SimPool::new(SimPoolConfig {
        num_envs: 1,
        scenario: PoolScenario::CavesSurvival,
        base_seed: 19,
        ticks_per_step: 1,
        max_episode_steps: 400,
        latency: LatencyConfig::headless_zero(),
    })
    .unwrap();
    // Walk close to flower_cave (3.5, 1.5) and PICK it once -> gains +0.15, yields lightbulb, extinguishes light!
    for _ in 0..40 {
        let v = cave_dark.env_view(0).unwrap();
        let Some(flw) = v.entities.iter().find(|e| e.prefab == "flower_cave") else {
            break;
        };
        if (flw.x - v.player.x).hypot(flw.z - v.player.z) <= 2.5 {
            break;
        }
        cave_dark
            .step(
                &[NativeAction::move_only(step_compass_toward(
                    flw.x - v.player.x,
                    flw.z - v.player.z,
                ))],
                &mut r,
                &mut d,
            )
            .unwrap();
    }
    let flw_idx = cave_dark
        .env_view(0)
        .unwrap()
        .entities
        .iter()
        .position(|e| e.prefab == "flower_cave")
        .unwrap() as u8;
    cave_dark
        .step(
            &[NativeAction {
                move_dir: 0,
                verb: NativeVerb::WorldPrimary as u8,
                arg1: flw_idx,
                arg2: 0,
            }],
            &mut r,
            &mut d,
        )
        .unwrap();
    assert!((r[0] - 0.15).abs() < 1e-4, "F-010: first PICK flower_cave should grant +0.15");
    // Repeat PICK must be masked illegal!
    if let Some(flw_after_idx) = cave_dark
        .env_view(0)
        .unwrap()
        .entities
        .iter()
        .position(|e| e.prefab == "flower_cave")
    {
        assert_eq!(
            cave_dark.env_view(0).unwrap().masks.world_primary_mask[flw_after_idx],
            0,
            "F-010: already-picked flower_cave must mask out PICK"
        );
    }

    // Unequip lantern (slot 0) -> instant pitch darkness (`!in_light`) -> wait 125 ticks for Charlie!
    cave_dark
        .step(
            &[NativeAction {
                move_dir: 0,
                verb: NativeVerb::InvEquip as u8,
                arg1: 0, // UNEQUIP lantern
                arg2: 0,
            }],
            &mut r,
            &mut d,
        )
        .unwrap();
    assert!(!cave_dark.env_view(0).unwrap().player.in_light);
    let mut charlie_hit = false;
    for _ in 0..130 {
        cave_dark
            .step(&[NativeAction::move_only(0)], &mut r, &mut d)
            .unwrap();
        if cave_dark.eval_player_hp(0).unwrap() <= 55.0 {
            charlie_hit = true;
            break;
        }
    }
    assert!(
        charlie_hit,
        "F-009: standing in continuous pitch darkness >= 120 ticks must trigger Charlie 100-dmg hit (hp={:?})",
        cave_dark.eval_player_hp(0)
    );
    // `F-040`: Continuous `observed_darkness_ticks` (`self_obs[28]`) MUST stay saturated (`1.0`)
    // even right AFTER Charlie's strike (NOT reset to 0!) AND also keep advancing under molehat!
    assert!(
        cave_dark.env_view(0).unwrap().player.darkness_ticks >= 120
            && (cave_dark.obs_flat()[28] - 1.0).abs() < 1e-5,
        "F-040: self_obs[28] must remain saturated at 1.0 after surviving Charlie strike (got ticks={}, obs={})",
        cave_dark.env_view(0).unwrap().player.darkness_ticks,
        cave_dark.obs_flat()[28]
    );
    // Equip molehat (nightvision ON) in pitch darkness: Wilson stays safe from Charlie, while
    // `observed_darkness_ticks` (`self_obs[28]`) remains continuously saturated (`1.0`)!
    let mh_slot_c = cave_dark
        .env_view(0)
        .unwrap()
        .inv
        .iter()
        .position(|o| o.as_ref().is_some_and(|s| s.prefab == "molehat"))
        .unwrap() as u8;
    let hp_before_nv = cave_dark.eval_player_hp(0).unwrap();
    cave_dark
        .step(
            &[NativeAction {
                move_dir: 0,
                verb: NativeVerb::InvEquip as u8,
                arg1: mh_slot_c,
                arg2: 0,
            }],
            &mut r,
            &mut d,
        )
        .unwrap();
    for _ in 0..130 {
        cave_dark
            .step(&[NativeAction::move_only(0)], &mut r, &mut d)
            .unwrap();
    }
    assert!(cave_dark.env_view(0).unwrap().player.has_nightvision);
    assert!(
        (cave_dark.eval_player_hp(0).unwrap() - hp_before_nv).abs() < 1e-3,
        "F-040: molehat nightvision must prevent Charlie strikes"
    );
    assert!(
        cave_dark.env_view(0).unwrap().player.darkness_ticks >= 250
            && (cave_dark.obs_flat()[28] - 1.0).abs() < 1e-5,
        "F-040: unlit molehat wearer must preserve continuous observed_darkness_ticks (got {})",
        cave_dark.env_view(0).unwrap().player.darkness_ticks
    );

    // -------------------------------------------------------------------------
    // C. `F-009` (Hunger + survival non-termination on mob clear) + `F-010` (anti-farming)
    //    + `F-011` (GUID-bound backpack) + `F-012` (buffered stop) + `F-013` (crafted torch)
    //    + `F-021` (split-stack craft) + `F-022` (native yaw) + `F-023` (obstacle radius)
    //    + `F-047` (exact 8-slot backpack capacity)
    // -------------------------------------------------------------------------
    let mut ow = SimPool::new(SimPoolConfig {
        num_envs: 1,
        scenario: PoolScenario::OverworldSurvival,
        base_seed: 7,
        ticks_per_step: 1,
        max_episode_steps: 500,
        latency: LatencyConfig::headless_zero(),
    })
    .unwrap();

    // `F-047`: Build 768999 8-slot backpack with 1 dragonpie MUST report exact `7` free overflow slots!
    assert_eq!(
        ow.env_view(0).unwrap().player.free_overflow_slots,
        7,
        "F-047: 8-slot backpack with 1 dragonpie must report 7 free overflow slots"
    );

    // `F-023`: evergreen (`phys_radius = 0.5`) has `local_obstacles` radius == `0.5` (NOT `1.0`).
    assert!(
        ow.env_view(0)
            .unwrap()
            .local_obstacles
            .iter()
            .all(|o| (o.radius - 0.5).abs() < 1e-4),
        "F-023: pool obstacle radius must use max(phys_radius, 0.5), got {:?}",
        ow.env_view(0).unwrap().local_obstacles
    );

    // `F-022`: Native yaw parity (`atan2(-dz, dx)` matching `simulation.rs:527`) across all 8 dirs!
    for dir in 1..=8u8 {
        ow.step(&[NativeAction::move_only(dir)], &mut r, &mut d)
            .unwrap();
        let (dx, dz) = dst_rl::move_dir_to_vec(dir);
        let expected_deg = (-dz).atan2(dx).to_degrees();
        let got_deg = ow.env_view(0).unwrap().player.rot_deg;
        let diff = (got_deg - expected_deg).abs();
        assert!(
            diff < 1e-3 || (diff - 360.0).abs() < 1e-3,
            "F-022: dir {dir} expected rot_deg={expected_deg}, got={got_deg}"
        );
    }

    // `F-009`: Hunger drains steadily every tick!
    assert!(
        ow.eval_player_hunger(0).unwrap() < 150.0,
        "F-009: Wilson hunger must drain over ticks"
    );

    // `F-012`: DirectWalking East, then buffered INV_USE (EAT carrot) MUST zero player velocity!
    ow.step(&[NativeAction::move_only(1)], &mut r, &mut d)
        .unwrap();
    assert!(ow.env_view(0).unwrap().player.vx > 1.0);
    let carrot_slot = ow
        .env_view(0)
        .unwrap()
        .inv
        .iter()
        .position(|o| o.as_ref().is_some_and(|s| s.prefab == "carrot"))
        .unwrap() as u8;
    ow.step(
        &[NativeAction {
            move_dir: 1, // ignored on buffered INV_USE
            verb: NativeVerb::InvUse as u8,
            arg1: carrot_slot,
            arg2: 0,
        }],
        &mut r,
        &mut d,
    )
    .unwrap();
    let v_after_eat = ow.env_view(0).unwrap();
    assert!(
        v_after_eat.player.vx.abs() < 1e-5
            && v_after_eat.player.vz.abs() < 1e-5
            && !v_after_eat.player.moving,
        "F-012: buffered INV_USE must stop prior direct walking velocity"
    );

    // `F-011`: Backpack GUID-bound overflow storage!
    assert_eq!(
        ow.env_view(0).unwrap().inv[18]
            .as_ref()
            .map(|s| s.prefab.as_str()),
        Some("dragonpie")
    );
    // 1. Unequip backpack (slot 2) -> slot 18 dragonpie becomes inaccessible!
    ow.step(
        &[NativeAction {
            move_dir: 0,
            verb: NativeVerb::InvEquip as u8,
            arg1: 2,
            arg2: 0,
        }],
        &mut r,
        &mut d,
    )
    .unwrap();
    assert!(
        ow.env_view(0).unwrap().inv[18].is_none()
            && ow.env_view(0).unwrap().masks.inv_use_mask[18] == 0,
        "F-011: unequipping backpack must hide overflow slot 18 dragonpie"
    );
    // 2. Drop backpack from main slot -> pick up -> re-equip -> dragonpie RESTORED!
    let bp_main_slot = ow
        .env_view(0)
        .unwrap()
        .inv
        .iter()
        .position(|o| o.as_ref().is_some_and(|s| s.prefab == "backpack"))
        .unwrap() as u8;
    ow.step(
        &[NativeAction {
            move_dir: 0,
            verb: NativeVerb::InvDrop as u8,
            arg1: bp_main_slot,
            arg2: 0,
        }],
        &mut r,
        &mut d,
    )
    .unwrap();
    let bp_ent_idx = ow
        .env_view(0)
        .unwrap()
        .entities
        .iter()
        .position(|e| e.prefab == "backpack")
        .unwrap() as u8;
    ow.step(
        &[NativeAction {
            move_dir: 0,
            verb: NativeVerb::WorldPrimary as u8,
            arg1: bp_ent_idx,
            arg2: 0,
        }],
        &mut r,
        &mut d,
    )
    .unwrap();
    // `F-010`: picking up player-dropped backpack MUST yield 0.0 reward!
    assert_eq!(
        r[0], 0.0,
        "F-010: picking up a player-dropped item must grant 0.0 reward, got {}",
        r[0]
    );
    let bp_main_slot2 = ow
        .env_view(0)
        .unwrap()
        .inv
        .iter()
        .position(|o| o.as_ref().is_some_and(|s| s.prefab == "backpack"))
        .unwrap() as u8;
    ow.step(
        &[NativeAction {
            move_dir: 0,
            verb: NativeVerb::InvEquip as u8,
            arg1: bp_main_slot2,
            arg2: 0,
        }],
        &mut r,
        &mut d,
    )
    .unwrap();
    assert_eq!(
        ow.env_view(0).unwrap().inv[18]
            .as_ref()
            .map(|s| s.prefab.as_str()),
        Some("dragonpie"),
        "F-011: re-equipping dropped backpack must restore dragonpie"
    );
    // 3. Drop backpack DIRECTLY from body slot 2 -> pick up -> re-equip -> STILL restored!
    ow.step(
        &[NativeAction {
            move_dir: 0,
            verb: NativeVerb::InvDrop as u8,
            arg1: 2,
            arg2: 0,
        }],
        &mut r,
        &mut d,
    )
    .unwrap();
    assert!(ow.env_view(0).unwrap().inv[18].is_none());
    let bp_ent_idx2 = ow
        .env_view(0)
        .unwrap()
        .entities
        .iter()
        .position(|e| e.prefab == "backpack")
        .unwrap() as u8;
    ow.step(
        &[NativeAction {
            move_dir: 0,
            verb: NativeVerb::WorldPrimary as u8,
            arg1: bp_ent_idx2,
            arg2: 0,
        }],
        &mut r,
        &mut d,
    )
    .unwrap();
    let bp_main_slot3 = ow
        .env_view(0)
        .unwrap()
        .inv
        .iter()
        .position(|o| o.as_ref().is_some_and(|s| s.prefab == "backpack"))
        .unwrap() as u8;
    ow.step(
        &[NativeAction {
            move_dir: 0,
            verb: NativeVerb::InvEquip as u8,
            arg1: bp_main_slot3,
            arg2: 0,
        }],
        &mut r,
        &mut d,
    )
    .unwrap();
    assert_eq!(
        ow.env_view(0).unwrap().inv[18]
            .as_ref()
            .map(|s| s.prefab.as_str()),
        Some("dragonpie"),
        "F-011: dropping equipped backpack directly from slot 2 must preserve contents"
    );

    // `F-021` + `F-013`: Split twigs(2) into two twigs(1) stacks via single drop + pickup, then CRAFT torch + EQUIP!
    let twigs_slot = ow
        .env_view(0)
        .unwrap()
        .inv
        .iter()
        .position(|o| o.as_ref().is_some_and(|s| s.prefab == "twigs"))
        .unwrap() as u8;
    ow.step(
        &[NativeAction {
            move_dir: 0,
            verb: NativeVerb::InvDrop as u8,
            arg1: twigs_slot,
            arg2: 0,
        }],
        &mut r,
        &mut d,
    )
    .unwrap();
    let twigs_ent = ow
        .env_view(0)
        .unwrap()
        .entities
        .iter()
        .position(|e| e.prefab == "twigs")
        .unwrap() as u8;
    ow.step(
        &[NativeAction {
            move_dir: 0,
            verb: NativeVerb::WorldPrimary as u8,
            arg1: twigs_ent,
            arg2: 0,
        }],
        &mut r,
        &mut d,
    )
    .unwrap();
    // Confirm we truly have 2 separate single-item twig stacks AND craft_mask[0] == 1!
    let twig_stacks: Vec<u32> = ow
        .env_view(0)
        .unwrap()
        .inv
        .iter()
        .flatten()
        .filter(|s| s.prefab == "twigs")
        .map(|s| s.count)
        .collect();
    assert_eq!(twig_stacks, vec![1, 1], "expected two split single-twig stacks");
    assert_eq!(ow.env_view(0).unwrap().masks.craft_mask[0], 1);
    ow.step(
        &[NativeAction {
            move_dir: 0,
            verb: NativeVerb::Craft as u8,
            arg1: 0,
            arg2: 0,
        }],
        &mut r,
        &mut d,
    )
    .unwrap();
    let torch_slot = ow
        .env_view(0)
        .unwrap()
        .inv
        .iter()
        .position(|o| o.as_ref().is_some_and(|s| s.prefab == "torch"))
        .expect("F-021: crafting torch across split twig stacks must succeed") as u8;
    ow.step(
        &[NativeAction {
            move_dir: 0,
            verb: NativeVerb::InvEquip as u8,
            arg1: torch_slot,
            arg2: 0,
        }],
        &mut r,
        &mut d,
    )
    .unwrap();
    assert!(
        ow.env_view(0).unwrap().inv[0]
            .as_ref()
            .is_some_and(|s| s.prefab == "torch" && s.light_active && s.light_radius >= 2.5),
        "F-013: equipping crafted torch must activate light (radius >= 2.5)"
    );
    // Re-equip axe for chopping test!
    let axe_slot = ow
        .env_view(0)
        .unwrap()
        .inv
        .iter()
        .position(|o| o.as_ref().is_some_and(|s| s.prefab == "axe"))
        .unwrap() as u8;
    ow.step(
        &[NativeAction {
            move_dir: 0,
            verb: NativeVerb::InvEquip as u8,
            arg1: axe_slot,
            arg2: 0,
        }],
        &mut r,
        &mut d,
    )
    .unwrap();

    // `F-010`: Walk to evergreen, chop until depleted -> intermediate swings yield 0.0, final hit
    // removes tree (+0.2) and spawns log; unequipping axe hides CHOP action!
    for _ in 0..80 {
        let v = ow.env_view(0).unwrap();
        let Some(tree) = v.entities.iter().find(|e| e.prefab == "evergreen") else {
            break;
        };
        let dist = (tree.x - v.player.x).hypot(tree.z - v.player.z);
        if dist <= 2.5 {
            break;
        }
        ow.step(
            &[NativeAction::move_only(step_compass_toward(
                tree.x - v.player.x,
                tree.z - v.player.z,
            ))],
            &mut r,
            &mut d,
        )
        .unwrap();
    }
    let mut tree_chops = 0u32;
    let mut tree_completion_reward = 0.0f32;
    while let Some(tree_idx) = ow
        .env_view(0)
        .unwrap()
        .entities
        .iter()
        .position(|e| e.prefab == "evergreen")
    {
        ow.step(
            &[NativeAction {
                move_dir: 0,
                verb: NativeVerb::WorldPrimary as u8,
                arg1: tree_idx as u8,
                arg2: 0,
            }],
            &mut r,
            &mut d,
        )
        .unwrap();
        tree_chops += 1;
        tree_completion_reward += r[0];
        if tree_chops < 5 {
            assert_eq!(r[0], 0.0, "F-010: partial chop swing must not farm reward");
        }
        assert!(tree_chops <= 6, "F-010: evergreen must deplete in finite hits");
    }
    assert_eq!(tree_chops, 5);
    assert!((tree_completion_reward - 0.2).abs() < 1e-4);
    assert!(ow
        .env_view(0)
        .unwrap()
        .entities
        .iter()
        .any(|e| e.prefab == "log"));

    // `F-009`: Kill spider in OverworldSurvival -> MUST NOT terminate survival episode (`d[0] == 0`)!
    let mut killed_ow_spider = false;
    for _ in 0..320 {
        let v = ow.env_view(0).unwrap();
        if ow.eval_alive_mob_count(0) == Some(0) {
            killed_ow_spider = true;
            break;
        }
        let act = if let Some((idx, sp)) = v
            .entities
            .iter()
            .enumerate()
            .find(|(i, e)| e.prefab == "spider" && v.masks.world_primary_mask[*i] != 0)
        {
            let dist = (sp.x - v.player.x).hypot(sp.z - v.player.z);
            if dist <= 2.8 {
                NativeAction {
                    move_dir: 0,
                    verb: NativeVerb::WorldPrimary as u8,
                    arg1: idx as u8,
                    arg2: 0,
                }
            } else {
                NativeAction::move_only(step_compass_toward(sp.x - v.player.x, sp.z - v.player.z))
            }
        } else {
            NativeAction::move_only(0)
        };
        ow.step(&[act], &mut r, &mut d).unwrap();
        assert_eq!(
            d[0], 0,
            "F-009: OverworldSurvival must NOT terminate when all mobs die!"
        );
    }
    assert!(killed_ow_spider && ow.eval_alive_mob_count(0) == Some(0));

    // `F-017`: Atomic batch rejection on nonzero unused action byte leaves env 0 unmutated!
    let mut batch_pool = SimPool::new(SimPoolConfig {
        num_envs: 2,
        scenario: PoolScenario::OverworldSurvival,
        base_seed: 101,
        ticks_per_step: 1,
        max_episode_steps: 50,
        latency: LatencyConfig::headless_zero(),
    })
    .unwrap();
    let pos0_before = batch_pool.eval_player_pos(0);
    let mut br = [0.0f32; 2];
    let mut bd = [0u8; 2];
    let bad_batch = [
        NativeAction::move_only(1),
        NativeAction {
            move_dir: 1,
            verb: NativeVerb::None as u8,
            arg1: 1, // illegal nonzero unused arg1
            arg2: 0,
        },
    ];
    assert!(batch_pool.step(&bad_batch, &mut br, &mut bd).is_err());
    assert_eq!(batch_pool.eval_player_pos(0), pos0_before);
}

#[test]
fn test_r1_real_dst_f001_f004_f005_f007_f008_f018_f019_f020_regressions() {
    let Some(zip_path) = find_scripts_zip() else {
        skip_or_fail_live("R1 real DST regressions: scripts.zip not found");
        return;
    };

    // -------------------------------------------------------------------------
    // 1. `F-001` & `F-044`: `native-trial` & `mapunet-trial` replay no-clobber protection
    //    strictly using DISPOSABLE copies inside `OwnedTempDir` (NEVER passing real operator
    //    `scripts.zip` or real sibling `.npz` as `--replay` destinations!), with full byte-equality checks!
    // -------------------------------------------------------------------------
    let owned_dir = OwnedTempDir::create_unique("dst_rl_f001_f044_noclobber");
    let disposable_zip = owned_dir.path().join("disposable_scripts.zip");
    std::fs::copy(&zip_path, &disposable_zip).unwrap();
    let zip_bytes_before = std::fs::read(&disposable_zip).unwrap();
    let zip_hardlink = owned_dir.path().join("zip_hardlink.dstreplay");
    std::fs::hard_link(&disposable_zip, &zip_hardlink).unwrap();

    for forbidden in [&disposable_zip, &zip_hardlink] {
        assert!(
            spawn_native_sim_world(
                NativeScenario::OverworldSurvival,
                &disposable_zip,
                None,
                require_live_tests(),
                42,
                Some(forbidden.clone()),
            )
            .is_err(),
            "F-001/F-044: --replay aliasing disposable scripts.zip or hardlink must fail"
        );
        assert_eq!(std::fs::read(&disposable_zip).unwrap(), zip_bytes_before);
    }

    let existing = owned_dir.path().join("existing.dstreplay");
    let sentinel = b"DO_NOT_TRUNCATE_SENTINEL_BYTES";
    std::fs::write(&existing, sentinel).unwrap();
    let hardlink = owned_dir.path().join("hardlink.dstreplay");
    std::fs::hard_link(&existing, &hardlink).unwrap();

    for forbidden in [&existing, &hardlink] {
        assert!(
            spawn_native_sim_world(
                NativeScenario::OverworldSurvival,
                &disposable_zip,
                None,
                require_live_tests(),
                42,
                Some(forbidden.clone()),
            )
            .is_err(),
            "F-001: --replay pointing to existing file/hardlink must fail"
        );
        assert_eq!(std::fs::read(&existing).unwrap(), sentinel);
    }

    #[cfg(unix)]
    {
        let symlink_dst = owned_dir.path().join("symlink_out.dstreplay");
        std::os::unix::fs::symlink(&disposable_zip, &symlink_dst).unwrap();
        assert!(
            spawn_native_sim_world(
                NativeScenario::OverworldSurvival,
                &disposable_zip,
                None,
                require_live_tests(),
                42,
                Some(symlink_dst),
            )
            .is_err(),
            "F-001/F-044: --replay symlink to disposable scripts.zip must fail"
        );
        assert_eq!(std::fs::read(&disposable_zip).unwrap(), zip_bytes_before);
    }

    // Drop StagedTrialWorld without running/publishing -> destination must NOT exist!
    let unpublished = owned_dir.path().join("unpublished.dstreplay");
    {
        let _world = spawn_native_sim_world(
            NativeScenario::OverworldSurvival,
            &disposable_zip,
            None,
            require_live_tests(),
            42,
            Some(unpublished.clone()),
        )
        .unwrap();
    }
    assert!(
        !unpublished.exists(),
        "F-001: dropping StagedTrialWorld without completion must leave destination absent"
    );

    // `F-044`: `mapunet-trial` replay no-clobber using disposable NPZ copy (required in strict mode!).
    let src_npz = sibling_dst_mcp_root().join(".local/map_dataset/surface/map_00000.npz");
    if src_npz.is_file() {
        let disposable_npz = owned_dir.path().join("disposable_map.npz");
        std::fs::copy(&src_npz, &disposable_npz).unwrap();
        let npz_bytes_before = std::fs::read(&disposable_npz).unwrap();
        let npz_hardlink = owned_dir.path().join("npz_hardlink.dstreplay");
        std::fs::hard_link(&disposable_npz, &npz_hardlink).unwrap();
        for forbidden in [&disposable_npz, &npz_hardlink, &existing] {
            assert!(
                spawn_mapunet_sim_world_with_options(
                    &disposable_zip,
                    None,
                    require_live_tests(),
                    &disposable_npz,
                    42,
                    Some(forbidden.clone()),
                )
                .is_err(),
                "F-001/F-044: mapunet-trial --replay alias/existing must fail"
            );
            assert_eq!(std::fs::read(&disposable_npz).unwrap(), npz_bytes_before);
            assert_eq!(std::fs::read(&existing).unwrap(), sentinel);
        }
        #[cfg(unix)]
        {
            let npz_symlink = owned_dir.path().join("npz_symlink.dstreplay");
            std::os::unix::fs::symlink(&disposable_npz, &npz_symlink).unwrap();
            assert!(
                spawn_mapunet_sim_world_with_options(
                    &disposable_zip,
                    None,
                    require_live_tests(),
                    &disposable_npz,
                    42,
                    Some(npz_symlink),
                )
                .is_err(),
                "F-001/F-044: mapunet-trial --replay symlink to disposable .npz must fail"
            );
            assert_eq!(std::fs::read(&disposable_npz).unwrap(), npz_bytes_before);
        }
    } else {
        skip_or_fail_live("F-044 mapunet-trial NPZ alias check: surface/map_00000.npz not found");
    }

    // -------------------------------------------------------------------------
    // 2. `F-004`: Pitch dark 1.0u spider is INVISIBLE without nightvision (NO 2u dark exception!)
    // -------------------------------------------------------------------------
    let mut cave_world = spawn_native_sim_world(
        NativeScenario::CavesSurvival,
        &zip_path,
        None,
        require_live_tests(),
        768999,
        None,
    )
    .unwrap();
    let cpg = cave_world.player_guid();
    let cave_sim = cave_world
        .sim_mut()
        .expect("non-recording cave_world exposes sim_mut");
    let dark_sp_guid: u32 = cave_sim
        .host()
        .lua()
        .load(
            r#"
            local p = Ents[...]
            LoadPrefabFile("hats")
            -- Remove all carried lights and world lights so Wilson stands in pitch darkness!
            local eq = p.components.inventory:Unequip(EQUIPSLOTS.HANDS)
            if eq then eq:Remove() end
            for _, e in pairs(Ents) do
                if e ~= p and e:IsValid() and (e.prefab == "flower_cave" or e.prefab == "lantern") then
                    e:Remove()
                end
            end
            local px, _, pz = p.Transform:GetWorldPosition()
            local sp = SpawnPrefab("spider")
            assert(sp, "spawn close dark spider")
            sp.Transform:SetPosition(px + 1.0, 0, pz)
            local mh = SpawnPrefab("molehat")
            assert(mh, "spawn molehat")
            p.components.inventory:GiveItem(mh)
            return sp.GUID
            "#,
        )
        .call(cpg.0)
        .unwrap();
    cave_sim.step_tick().unwrap();
    let mut dark_mem = WitnessedPoiMemory::default();
    let v_pitch_dark = extract_native_zero_cheat_view(
        cave_sim,
        cpg,
        Some(&mut dark_mem),
        0,
        TaskConditioning::default(),
    )
    .unwrap();
    assert!(!v_pitch_dark.player.in_light);
    assert!(
        !v_pitch_dark.entities.iter().any(|e| e.guid == Guid(dark_sp_guid)),
        "F-004: unlit spider at 1.0u in pitch darkness MUST NOT be visible without nightvision!"
    );
    assert!(
        !v_pitch_dark.witnessed_pois.iter().any(|p| p.prefab == "spider"),
        "F-004: unlit spider at 1.0u in pitch darkness MUST NOT leak into witnessed_pois!"
    );
    // Equip molehat -> 1.0u spider becomes visible!
    let mh_slot = v_pitch_dark
        .inv
        .iter()
        .position(|o| o.as_ref().is_some_and(|s| s.prefab == "molehat"))
        .unwrap() as u8;
    let eq_rpcs = translate_native_action(
        &NativeAction {
            move_dir: 0,
            verb: NativeVerb::InvEquip as u8,
            arg1: mh_slot,
            arg2: 0,
        },
        &v_pitch_dark,
    )
    .unwrap();
    for rpc in &eq_rpcs {
        dispatch_client_rpc(cave_sim, rpc).unwrap();
    }
    cave_sim.step_tick().unwrap();
    let v_nv =
        extract_native_zero_cheat_view(cave_sim, cpg, None, 0, TaskConditioning::default())
            .unwrap();
    assert!(v_nv.player.has_nightvision);
    assert!(
        v_nv.entities.iter().any(|e| e.guid == Guid(dark_sp_guid)),
        "F-004: equipping molehat must reveal 1.0u spider in Caves darkness"
    );

    // -------------------------------------------------------------------------
    // 3. `F-005` (100-bucket quantization), `F-007` & `F-020` (CRAFT menu + CRAFTING_FILTERS),
    //    `F-008` (`cannotdrop` & `busy`), `F-018` (`CHEMICAL` vs `BURNABLE`), `F-019` (no COMBINESTACK)
    // -------------------------------------------------------------------------
    let mut world = spawn_native_sim_world(
        NativeScenario::OverworldSurvival,
        &zip_path,
        None,
        require_live_tests(),
        768999,
        None,
    )
    .unwrap();
    let pg = world.player_guid();
    let sim = world.sim_mut().expect("non-recording world exposes sim_mut");
    let (lan_guid, fire_guid, nodrop_guid): (u32, u32, u32) = sim
        .host()
        .lua()
        .load(
            r#"
            local p = Ents[...]
            local inv = p.components.inventory
            for k = 1, inv.maxslots do
                local it = inv.itemslots[k]
                if it then inv:RemoveItemBySlot(k); it:Remove() end
            end
            local function give(pref, count)
                local e = SpawnPrefab(pref)
                assert(e, "spawn " .. pref)
                if count and e.components.stackable then e.components.stackable:SetStackSize(count) end
                inv:GiveItem(e)
                return e
            end
            -- Two separate twigs stacks (`F-019`: must NOT advertise held-to-held COMBINESTACK)
            -- + cutgrass + flint + rope ingredients (enough for torch, campfire, AND locked spear!)
            local t1 = SpawnPrefab("twigs"); inv.itemslots[1] = t1; t1.components.inventoryitem:OnPutInInventory(p)
            local t2 = SpawnPrefab("twigs"); inv.itemslots[2] = t2; t2.components.inventoryitem:OnPutInInventory(p)
            give("cutgrass", 4)
            give("flint", 4)
            give("rope", 2)
            give("log", 3)
            give("lightbulb", 2)
            give("nitre", 2) -- CHEMICAL fuel (`F-018`: must NOT fuel BURNABLE campfire!)
            local lan = give("lantern")
            lan.components.fueled:SetPercent(0.998)
            local nd = give("pickaxe")
            nd:AddTag("cannotdrop")
            local fire = SpawnPrefab("campfire")
            fire.Transform:SetPosition(2.0, 0, 0.0)
            return lan.GUID, fire.GUID, nd.GUID
            "#,
        )
        .call(pg.0)
        .unwrap();
    sim.step_tick().unwrap();

    let v_998 =
        extract_native_zero_cheat_view(sim, pg, None, 0, TaskConditioning::default()).unwrap();
    let enc_998 = encode_native_v1(&v_998);

    // Update the SAME lantern from 0.998 to 0.9995 (both quantize to bucket 100 = 1.00 -> `F-005`!)
    sim.host()
        .lua()
        .load("local g = ...; Ents[g].components.fueled:SetPercent(0.9995)")
        .call::<()>(lan_guid)
        .unwrap();
    let v_9995 =
        extract_native_zero_cheat_view(sim, pg, None, 0, TaskConditioning::default()).unwrap();
    let enc_9995 = encode_native_v1(&v_9995);
    assert_eq!(
        enc_998.obs, enc_9995.obs,
        "F-005: 0.998 vs 0.9995 lantern fuel must quantize identically in encoded obs"
    );
    assert_eq!(
        enc_998.masks, enc_9995.masks,
        "F-005: 0.998 vs 0.9995 lantern fuel must produce identical ADDFUEL masks"
    );
    let lan_slot = v_998
        .inv
        .iter()
        .position(|o| o.as_ref().is_some_and(|s| s.guid == Guid(lan_guid)))
        .unwrap();
    let bulb_slot = v_998
        .inv
        .iter()
        .position(|o| o.as_ref().is_some_and(|s| s.prefab == "lightbulb"))
        .unwrap();
    assert_eq!(
        v_998.masks.inv_apply_inv_mask[bulb_slot * NATIVE_V1_MAX_INV_SLOTS + lan_slot],
        0,
        "F-005: 0.998 quantized to 1.00 must NOT advertise ADDFUEL"
    );

    // `F-007` & `F-020`: `torch` is menu-buildable with `is_light_or_fire == true` from `CRAFTING_FILTERS`,
    // whereas placement-only `campfire` and locked `spear` (requires Science Machine) MUST NOT have craft_mask=1!
    let torch_idx = v_998
        .recipes
        .iter()
        .position(|r| r.name == "torch")
        .expect("expected torch in dynamic recipes");
    assert!(v_998.recipes[torch_idx].can_build);
    assert!(
        v_998.recipes[torch_idx].is_light_or_fire,
        "F-020: Recipe2 `torch` must have `is_light_or_fire == true` from Build 768999 CRAFTING_FILTERS"
    );
    assert_eq!(v_998.masks.craft_mask[torch_idx], 1);
    for forbidden_craft in ["campfire", "spear"] {
        if let Some(idx) = v_998.recipes.iter().position(|r| r.name == forbidden_craft) {
            assert_eq!(
                v_998.masks.craft_mask[idx], 0,
                "F-007: {forbidden_craft} must NOT be menu-craftable"
            );
        }
    }

    // `F-018`: `nitre` (CHEMICAL fuel) MUST NOT fuel `campfire` (BURNABLE_fueled), while `log` DOES!
    let nitre_slot = v_998
        .inv
        .iter()
        .position(|o| o.as_ref().is_some_and(|s| s.prefab == "nitre"))
        .unwrap();
    let log_slot = v_998
        .inv
        .iter()
        .position(|o| o.as_ref().is_some_and(|s| s.prefab == "log"))
        .unwrap();
    let fire_idx = v_998
        .entities
        .iter()
        .position(|e| e.guid == Guid(fire_guid))
        .unwrap();
    assert_eq!(
        v_998.masks.inv_apply_world_mask[nitre_slot * NATIVE_V1_MAX_ENT_SLOTS + fire_idx],
        0,
        "F-018: CHEMICAL fuel (nitre) must NOT advertise ADDFUEL on BURNABLE campfire"
    );
    assert_eq!(
        v_998.masks.inv_apply_world_mask[log_slot * NATIVE_V1_MAX_ENT_SLOTS + fire_idx],
        1
    );

    // `F-019`: No held-to-held `COMBINESTACK` advertised anywhere in `inv_apply_inv_actions`!
    assert!(
        !v_998
            .masks
            .inv_apply_inv_actions
            .values()
            .any(|a| a == "COMBINESTACK"),
        "F-019: unsupported held-to-held COMBINESTACK must not be advertised"
    );

    // `F-008`: `cannotdrop` item has `inv_drop_mask == 0`; `busy` player disables all verbs `1..=8`!
    let nd_slot = v_998
        .inv
        .iter()
        .position(|o| o.as_ref().is_some_and(|s| s.guid == Guid(nodrop_guid)))
        .unwrap();
    assert_eq!(
        v_998.masks.inv_drop_mask[nd_slot], 0,
        "F-008: item tagged cannotdrop must have inv_drop_mask == 0"
    );

    sim.host()
        .lua()
        .load("local p = Ents[...]; p:AddTag('busy')")
        .call::<()>(pg.0)
        .unwrap();
    let v_busy =
        extract_native_zero_cheat_view(sim, pg, None, 0, TaskConditioning::default()).unwrap();
    assert_eq!(
        v_busy.masks.verb_mask,
        [1, 0, 0, 0, 0, 0, 0, 0, 0],
        "F-008: busy player must have verbs 1..=8 masked out"
    );
    // `F-007`: while busy, BOTH `rec.can_build` (`rec_obs[:, 1]`) AND `craft_mask` MUST be false/0!
    assert!(
        v_busy.recipes.iter().all(|r| !r.can_build),
        "F-007: busy player must have rec.can_build == false on every recipe"
    );
    assert!(v_busy.masks.craft_mask.iter().all(|&b| b == 0));
}

#[test]
fn test_r2_f004_f005_f007_f008_f016_f018_f020_f023_f042_f043_f048_regressions() {
    // -------------------------------------------------------------------------
    // 1. `F-043`: Explicit invalid/empty/padded/non-Unicode `DST_SCRIPTS_ZIP` MUST fail fast
    //    via exported `resolve_explicit_scripts_zip` even when a valid fallback exists!
    // -------------------------------------------------------------------------
    let owned_dir = OwnedTempDir::create_unique("dst_rl_r2_f043_f042");
    let valid_fallback = owned_dir.path().join("fallback_scripts.zip");
    std::fs::write(&valid_fallback, b"PK\x05\x06").unwrap();
    let missing_explicit = owned_dir.path().join("does_not_exist.zip");
    let padded_explicit = OsString::from(format!(" {} ", valid_fallback.display()));
    let fallbacks = [valid_fallback.as_path()];
    for (label, bad_explicit) in [
        ("empty", OsString::from("")),
        ("whitespace-padded", padded_explicit),
        ("missing UTF-8", missing_explicit.into_os_string()),
    ] {
        assert!(
            resolve_explicit_scripts_zip(Some(bad_explicit), &fallbacks).is_err(),
            "F-043: {label} explicit DST_SCRIPTS_ZIP must fail fast instead of falling back"
        );
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStringExt;
        let non_utf8 = OsString::from_vec(vec![0xff, b'/', b's', b'c', b'r', b'i', b'p', b't', b's']);
        assert!(
            resolve_explicit_scripts_zip(Some(non_utf8), &fallbacks).is_err(),
            "F-043: non-Unicode explicit DST_SCRIPTS_ZIP must fail fast instead of falling back"
        );
    }
    assert_eq!(
        resolve_explicit_scripts_zip(Some(valid_fallback.clone().into_os_string()), &fallbacks)
            .unwrap(),
        Some(valid_fallback.clone())
    );
    assert_eq!(
        resolve_explicit_scripts_zip(None, &fallbacks).unwrap(),
        Some(valid_fallback)
    );

    // -------------------------------------------------------------------------
    // 2. `F-004` & `F-023`: Dim `0.02` light visible (`NATIVE_V1_LIGHT_CUTOFF = 0.0`), `0.0` dark
    //    invisible, `inked` hides targets & zeros `light8`, `in_storm_without_vision` caps at `< 5.0u`,
    //    and unified ghost / daytime / dim `light8` agreement!
    // -------------------------------------------------------------------------
    let mut dim_world = LightWorld::new_dark();
    dim_world.set_ambient_colour(0.02, 0.02, 0.02);
    let mut p_vis = dst_rl::ClientPlayerSnap {
        x: 0.0,
        z: 0.0,
        ..Default::default()
    };
    assert!(
        ZeroCheatView::can_see_point_for_player(&dim_world, &p_vis, Vec3::new(10.0, 0.0, 0.0)),
        "F-004: dim 0.02 light (> 0.0 DARK_CUTOFF) must be visible"
    );
    let dim_l8 = ZeroCheatView::compute_light8_for_player(&dim_world, &p_vis);
    assert!(
        dim_l8.iter().all(|&v| (v - 1.0).abs() < 1e-5),
        "F-023: uniform dim 0.02 ambient light must illuminate all light8 rays"
    );

    // Inked player sees NOTHING even in daylight and gets all-0 light8!
    let day_world = LightWorld::new();
    p_vis.inked = true;
    p_vis.has_nightvision = true;
    assert!(!ZeroCheatView::can_see_point_for_player(
        &day_world,
        &p_vis,
        Vec3::new(1.0, 0.0, 0.0)
    ));
    assert!(ZeroCheatView::compute_light8_for_player(&day_world, &p_vis)
        .iter()
        .all(|&v| v == 0.0));

    // Storm without goggles: Build 768999 `simutil.lua:549` -> `GetDistanceSqToPoint` uses
    // horizontal XZ `f64` (`dx^2 + dz^2 < 25.0`, `F-054`): visible at `(4, 0, 0)` AND elevated
    // `(4, 3, 0)` (`XZ^2 = 16 < 25`, even though `3D^2 = 25`), hidden at `(5.0, 0, 0)` & `(5.5, 0, 0)`!
    p_vis.inked = false;
    p_vis.has_nightvision = false;
    p_vis.in_storm_without_vision = true;
    assert!(ZeroCheatView::can_see_point_for_player(
        &day_world,
        &p_vis,
        Vec3::new(4.0, 0.0, 0.0)
    ));
    assert!(
        ZeroCheatView::can_see_point_for_player(&day_world, &p_vis, Vec3::new(4.0, 3.0, 0.0)),
        "F-054: elevated lit target (4, 3, 0) has XZ^2 = 16 < 25 and must remain visible in storm"
    );
    assert!(!ZeroCheatView::can_see_point_for_player(
        &day_world,
        &p_vis,
        Vec3::new(5.0, 0.0, 0.0)
    ));
    assert!(!ZeroCheatView::can_see_point_for_player(
        &day_world,
        &p_vis,
        Vec3::new(5.5, 0.0, 0.0)
    ));

    // `F-024`: Shared `f64` 3D sphere boundary (`(0, 0, -20)` vs `(0.008f32, 0, 13.999999f32)` has
    // `f64` `dist_sq = 1155.999999 <= 1156.0` even though `f32` rounds to `1156.000122 > 1156.0`)!
    let p_f24 = dst_rl::ClientPlayerSnap {
        x: 0.0,
        z: -20.0,
        ..Default::default()
    };
    assert!(
        ZeroCheatView::can_see_point_for_player(
            &day_world,
            &p_f24,
            Vec3::new(0.008f32, 0.0, 13.999999f32)
        ),
        "F-024: f64 34u boundary point (0.008, 0, 13.999999) from (0, 0, -20) must be accepted"
    );

    // `F-004` & `F-050`: Ghost WITHOUT `has_nightvision` gets ZERO dark sight in pitch darkness
    // (`can_see_point == false`, `light8 == [0.0; 8]`, `vis_radius == 0.0`); dark sight requires
    // `has_nightvision == true` (which restores 34.0u vision radius & `light8 == [1.0; 8]`)!
    let pitch_dark = LightWorld::new_dark();
    p_vis.in_storm_without_vision = false;
    p_vis.in_light = false;
    p_vis.light_val = 0.0;
    p_vis.is_ghost = true;
    p_vis.has_nightvision = false;
    assert!(
        !ZeroCheatView::can_see_point_for_player(&pitch_dark, &p_vis, Vec3::new(20.0, 0.0, 0.0)),
        "F-004: ghost without nightvision must NOT see unlit point in pitch darkness"
    );
    assert_eq!(
        ZeroCheatView::compute_light8_for_player(&pitch_dark, &p_vis),
        [0.0; 8],
        "F-004: ghost without nightvision must get zero light8 in pitch darkness"
    );
    assert_eq!(ZeroCheatView::compute_vis_radius_for_player(&p_vis), 0.0);

    p_vis.has_nightvision = true;
    assert!(ZeroCheatView::can_see_point_for_player(
        &pitch_dark,
        &p_vis,
        Vec3::new(20.0, 0.0, 0.0)
    ));
    assert!(
        ZeroCheatView::compute_light8_for_player(&pitch_dark, &p_vis)
            .iter()
            .all(|&v| (v - 1.0).abs() < 1e-5)
    );
    assert_eq!(
        ZeroCheatView::compute_vis_radius_for_player(&p_vis),
        DEFAULT_ENTITY_OBS_RANGE
    );
    assert_eq!(
        ZeroCheatView::compute_vis_radius(true, false, true, true, 1.0),
        0.0,
        "F-050: inked vision radius must be 0.0 even in daylight with nightvision"
    );
    assert_eq!(
        ZeroCheatView::compute_vis_radius(false, true, true, true, 1.0),
        5.0,
        "F-050: storm vision radius must cap at 5.0u"
    );

    // -------------------------------------------------------------------------
    // 3. `F-016`: Strict `validate_native_masks` rejects cross-verb action overrides,
    //    whitespace-padded strings, unsupported INV_USE/INV_APPLY_* actions, stowed equippable
    //    TURNON/TURNOFF, and incompatible/full `ADDFUEL` pairs!
    // -------------------------------------------------------------------------
    let mut base_view = ZeroCheatView::default();
    base_view.inv[0] = Some(ClientInvSlot {
        guid: Guid(1),
        slot_kind: InvSlotKind::Hands,
        prefab: "lantern".to_owned(),
        accepts_fuel_type: FuelTypeKind::Cave,
        accepts_fuel_tags: vec!["CAVE".to_owned()],
        pct: 1.0, // full!
        is_equippable: true,
        equip_slot: EquipSlotKind::Hands,
        equip_action: Some("UNEQUIP".to_owned()),
        ..ClientInvSlot::default()
    });
    base_view.inv[3] = Some(ClientInvSlot {
        guid: Guid(2),
        slot_kind: InvSlotKind::Main,
        prefab: "lightbulb".to_owned(),
        fuel_type: FuelTypeKind::Cave,
        fuel_tag: Some("CAVE".to_owned()),
        is_edible: true,
        use_action: Some("EAT".to_owned()),
        ..ClientInvSlot::default()
    });
    base_view.inv[4] = Some(ClientInvSlot {
        guid: Guid(3),
        slot_kind: InvSlotKind::Main,
        prefab: "log".to_owned(),
        fuel_type: FuelTypeKind::Burnable,
        fuel_tag: Some("BURNABLE".to_owned()),
        ..ClientInvSlot::default()
    });
    base_view.inv[5] = Some(ClientInvSlot {
        guid: Guid(4),
        slot_kind: InvSlotKind::Main,
        prefab: "lantern".to_owned(),
        is_equippable: true,
        equip_slot: EquipSlotKind::Hands,
        equip_action: Some("EQUIP".to_owned()),
        pct: 0.5,
        ..ClientInvSlot::default()
    });
    base_view.entities.push(ClientEntitySnap {
        guid: Guid(50),
        prefab: "campfire".to_owned(),
        accepts_fuel_type: FuelTypeKind::Burnable,
        accepts_fuel_tags: vec!["BURNABLE".to_owned()],
        x: 1.0,
        z: 0.0,
        ..ClientEntitySnap::default()
    });
    base_view.entities.push(ClientEntitySnap {
        guid: Guid(51),
        prefab: "treasurechest".to_owned(),
        is_container: true,
        x: 1.5,
        z: 0.0,
        ..ClientEntitySnap::default()
    });

    let mut bad_eq_eat = base_view.clone();
    bad_eq_eat.masks.inv_equip_mask[3] = 1;
    bad_eq_eat.masks.inv_equip_actions[3] = Some("EAT".to_owned());
    bad_eq_eat.masks.recompute_verb_mask();
    assert!(
        validate_native_masks(&bad_eq_eat).is_err(),
        "F-016: INV_EQUIP carrying EAT must be rejected"
    );

    let mut bad_eq_ws = base_view.clone();
    bad_eq_ws.masks.inv_equip_mask[5] = 1;
    bad_eq_ws.masks.inv_equip_actions[5] = Some(" EQUIP ".to_owned());
    bad_eq_ws.masks.recompute_verb_mask();
    assert!(
        validate_native_masks(&bad_eq_ws).is_err(),
        "F-016: whitespace-padded INV_EQUIP action must be rejected"
    );

    let mut bad_use_uneq = base_view.clone();
    bad_use_uneq.masks.inv_use_mask[0] = 1;
    bad_use_uneq.masks.inv_use_actions[0] = Some("UNEQUIP".to_owned());
    bad_use_uneq.masks.recompute_verb_mask();
    assert!(
        validate_native_masks(&bad_use_uneq).is_err(),
        "F-016: INV_USE carrying UNEQUIP must be rejected"
    );

    for bad_use_act in [" EAT ", "FEED", "ACTIVATE", "PLAY"] {
        let mut bad_use = base_view.clone();
        bad_use.masks.inv_use_mask[3] = 1;
        bad_use.masks.inv_use_actions[3] = Some(bad_use_act.to_owned());
        bad_use.masks.recompute_verb_mask();
        assert!(
            validate_native_masks(&bad_use).is_err(),
            "F-016: INV_USE carrying {bad_use_act:?} on EAT slot must be rejected"
        );
    }

    // `F-016`, `F-056`, `F-057` (R5): Isolated single-mutation source & destination capability
    // predicates (positive control + disabling ONLY source OR ONLY destination) for held REPAIR/SEW,
    // world STORE/DEPLOY/REPAIR/SEW, material-tag parity (`log` vs `ice` on damaged `icehat`), and
    // strict finite `(0.0..1.0)` destination condition bounds (`NaN`, `±inf`, negative, `0.9995`, `1.0`)!
    {
        // 1. Held `REPAIR` (`INV_APPLY_INV`): `ice` -> damaged `icehat` (`freshen_ice`)
        let mut repair_view = base_view.clone();
        repair_view.inv[6] = Some(ClientInvSlot {
            guid: Guid(60),
            slot_kind: InvSlotKind::Main,
            prefab: "ice".to_owned(),
            can_repair: true,
            repair_source_tags: vec!["freshen_ice".to_owned()],
            ..ClientInvSlot::default()
        });
        repair_view.inv[7] = Some(ClientInvSlot {
            guid: Guid(61),
            slot_kind: InvSlotKind::Main,
            prefab: "icehat".to_owned(),
            is_equippable: true,
            equip_slot: EquipSlotKind::Head,
            is_repairable: true,
            repair_target_tags: vec!["freshen_ice".to_owned()],
            pct: 0.5,
            ..ClientInvSlot::default()
        });
        repair_view.masks.inv_apply_inv_mask[6 * 32 + 7] = 1;
        repair_view
            .masks
            .inv_apply_inv_actions
            .insert((6, 7), "REPAIR".to_owned());
        repair_view.masks.recompute_verb_mask();
        assert!(
            validate_native_masks(&repair_view).is_ok(),
            "F-016/F-057 positive control: matching ice -> damaged icehat REPAIR must pass"
        );

        // Disable ONLY source `can_repair`
        let mut no_src_rep = repair_view.clone();
        no_src_rep.inv[6].as_mut().unwrap().can_repair = false;
        assert!(validate_native_masks(&no_src_rep).is_err());

        // Mismatch ONLY source material tag (`work_wood` log vs `freshen_ice` icehat!)
        let mut wrong_mat = repair_view.clone();
        wrong_mat.inv[6].as_mut().unwrap().repair_source_tags = vec!["work_wood".to_owned()];
        assert!(
            validate_native_masks(&wrong_mat).is_err(),
            "F-016/F-057: WOOD repairer must be rejected against ICE icehat"
        );

        // Disable ONLY destination `is_repairable`
        let mut no_dst_rep = repair_view.clone();
        no_dst_rep.inv[7].as_mut().unwrap().is_repairable = false;
        assert!(validate_native_masks(&no_dst_rep).is_err());

        // Empty ONLY destination `repair_target_tags`
        let mut no_dst_tags = repair_view.clone();
        no_dst_tags.inv[7].as_mut().unwrap().repair_target_tags.clear();
        assert!(validate_native_masks(&no_dst_tags).is_err());

        // `F-056`: Destination `pct` strict finite `[0.0, 1.0)` check on `REPAIR`!
        for (pct, expect_ok) in [
            (0.0f32, true),
            (0.9995, true),
            (1.0, false),
            (-0.01, false),
            (f32::NAN, false),
            (f32::INFINITY, false),
            (f32::NEG_INFINITY, false),
        ] {
            let mut v_pct = repair_view.clone();
            v_pct.inv[7].as_mut().unwrap().pct = pct;
            assert_eq!(
                validate_native_masks(&v_pct).is_ok(),
                expect_ok,
                "F-056: REPAIR dst pct={pct:?} expected is_ok={expect_ok}"
            );
        }

        // 2. Held `SEW` (`INV_APPLY_INV`): `sewing_kit` -> damaged `beefalohat`
        let mut sew_view = base_view.clone();
        sew_view.inv[6] = Some(ClientInvSlot {
            guid: Guid(62),
            slot_kind: InvSlotKind::Main,
            prefab: "sewing_kit".to_owned(),
            can_sew: true,
            ..ClientInvSlot::default()
        });
        sew_view.inv[7] = Some(ClientInvSlot {
            guid: Guid(63),
            slot_kind: InvSlotKind::Main,
            prefab: "beefalohat".to_owned(),
            is_sewable: true,
            pct: 0.4,
            ..ClientInvSlot::default()
        });
        sew_view.masks.inv_apply_inv_mask[6 * 32 + 7] = 1;
        sew_view
            .masks
            .inv_apply_inv_actions
            .insert((6, 7), "SEW".to_owned());
        sew_view.masks.recompute_verb_mask();
        assert!(validate_native_masks(&sew_view).is_ok());
        let mut no_src_sew = sew_view.clone();
        no_src_sew.inv[6].as_mut().unwrap().can_sew = false;
        assert!(validate_native_masks(&no_src_sew).is_err());
        let mut no_dst_sew = sew_view.clone();
        no_dst_sew.inv[7].as_mut().unwrap().is_sewable = false;
        assert!(validate_native_masks(&no_dst_sew).is_err());
        let mut full_sew = sew_view.clone();
        full_sew.inv[7].as_mut().unwrap().pct = 1.0;
        assert!(validate_native_masks(&full_sew).is_err());

        // 3. World `STORE`: stowed `src >= 3` positive vs equipped `src < 3` & non-container target
        let mut store_ok = base_view.clone();
        store_ok.masks.inv_apply_world_mask[4 * 32 + 1] = 1; // stowed log -> treasurechest
        store_ok
            .masks
            .inv_apply_world_actions
            .insert((4, 1), "STORE".to_owned());
        store_ok.masks.recompute_verb_mask();
        assert!(validate_native_masks(&store_ok).is_ok());
        let mut store_non_container = base_view.clone();
        store_non_container.masks.inv_apply_world_mask[4 * 32] = 1; // stowed log -> campfire
        store_non_container
            .masks
            .inv_apply_world_actions
            .insert((4, 0), "STORE".to_owned());
        store_non_container.masks.recompute_verb_mask();
        assert!(validate_native_masks(&store_non_container).is_err());
        let mut store_equipped = base_view.clone();
        store_equipped.masks.inv_apply_world_mask[1] = 1; // equipped slot 0 -> treasurechest
        store_equipped
            .masks
            .inv_apply_world_actions
            .insert((0, 1), "STORE".to_owned());
        store_equipped.masks.recompute_verb_mask();
        assert!(validate_native_masks(&store_equipped).is_err());

        // 4. World `DEPLOY`: stowed deployable positive vs non-deployable & equipped `src < 3`
        let mut deploy_ok = base_view.clone();
        deploy_ok.inv[6] = Some(ClientInvSlot {
            guid: Guid(64),
            slot_kind: InvSlotKind::Main,
            prefab: "pinecone".to_owned(),
            can_deploy: true,
            ..ClientInvSlot::default()
        });
        deploy_ok.masks.inv_apply_world_mask[6 * 32] = 1;
        deploy_ok
            .masks
            .inv_apply_world_actions
            .insert((6, 0), "DEPLOY".to_owned());
        deploy_ok.masks.recompute_verb_mask();
        assert!(validate_native_masks(&deploy_ok).is_ok());
        let mut deploy_no_cap = deploy_ok.clone();
        deploy_no_cap.inv[6].as_mut().unwrap().can_deploy = false;
        assert!(validate_native_masks(&deploy_no_cap).is_err());
        let mut deploy_equipped = base_view.clone();
        deploy_equipped.inv[0].as_mut().unwrap().can_deploy = true;
        deploy_equipped.masks.inv_apply_world_mask[0] = 1;
        deploy_equipped
            .masks
            .inv_apply_world_actions
            .insert((0, 0), "DEPLOY".to_owned());
        deploy_equipped.masks.recompute_verb_mask();
        assert!(validate_native_masks(&deploy_equipped).is_err());

        // 5. World `REPAIR` & `SEW`: positive controls + isolated source & world-target mutations
        let mut world_rep_ok = base_view.clone();
        world_rep_ok.inv[6] = Some(ClientInvSlot {
            guid: Guid(65),
            slot_kind: InvSlotKind::Main,
            prefab: "boards".to_owned(),
            can_repair: true,
            repair_source_tags: vec!["health_wood".to_owned()],
            ..ClientInvSlot::default()
        });
        world_rep_ok.entities.push(ClientEntitySnap {
            guid: Guid(52),
            prefab: "wall_wood".to_owned(),
            repair_target_tags: vec!["health_wood".to_owned()],
            is_sewable: false,
            x: 2.0,
            z: 0.0,
            ..ClientEntitySnap::default()
        });
        world_rep_ok.masks.inv_apply_world_mask[6 * 32 + 2] = 1;
        world_rep_ok
            .masks
            .inv_apply_world_actions
            .insert((6, 2), "REPAIR".to_owned());
        world_rep_ok.masks.recompute_verb_mask();
        assert!(validate_native_masks(&world_rep_ok).is_ok());
        let mut world_rep_no_src = world_rep_ok.clone();
        world_rep_no_src.inv[6].as_mut().unwrap().can_repair = false;
        assert!(validate_native_masks(&world_rep_no_src).is_err());
        let mut world_rep_wrong_dst = world_rep_ok.clone();
        world_rep_wrong_dst.entities[2].repair_target_tags = vec!["health_stone".to_owned()];
        assert!(validate_native_masks(&world_rep_wrong_dst).is_err());

        let mut world_sew_ok = base_view.clone();
        world_sew_ok.inv[6] = Some(ClientInvSlot {
            guid: Guid(66),
            slot_kind: InvSlotKind::Main,
            prefab: "sewing_kit".to_owned(),
            can_sew: true,
            ..ClientInvSlot::default()
        });
        world_sew_ok.entities.push(ClientEntitySnap {
            guid: Guid(53),
            prefab: "beefalohat".to_owned(),
            is_sewable: true,
            x: 2.0,
            z: 0.0,
            ..ClientEntitySnap::default()
        });
        world_sew_ok.masks.inv_apply_world_mask[6 * 32 + 2] = 1;
        world_sew_ok
            .masks
            .inv_apply_world_actions
            .insert((6, 2), "SEW".to_owned());
        world_sew_ok.masks.recompute_verb_mask();
        assert!(validate_native_masks(&world_sew_ok).is_ok());
        let mut world_sew_no_src = world_sew_ok.clone();
        world_sew_no_src.inv[6].as_mut().unwrap().can_sew = false;
        assert!(validate_native_masks(&world_sew_no_src).is_err());
        let mut world_sew_no_dst = world_sew_ok.clone();
        world_sew_no_dst.entities[2].is_sewable = false;
        assert!(validate_native_masks(&world_sew_no_dst).is_err());

        // 6. `F-056`: Held `ADDFUEL` strict finite `[0.0, 1.0)` destination pct bounds
        for (pct, expect_ok) in [
            (0.0f32, true),
            (0.9995, true),
            (1.0, false),
            (-0.01, false),
            (f32::NAN, false),
            (f32::INFINITY, false),
            (f32::NEG_INFINITY, false),
        ] {
            let mut fuel_pct_v = base_view.clone();
            fuel_pct_v.inv[0].as_mut().unwrap().pct = pct;
            fuel_pct_v.masks.inv_apply_inv_mask[3 * 32] = 1;
            fuel_pct_v
                .masks
                .inv_apply_inv_actions
                .insert((3, 0), "ADDFUEL".to_owned());
            fuel_pct_v.masks.recompute_verb_mask();
            assert_eq!(
                validate_native_masks(&fuel_pct_v).is_ok(),
                expect_ok,
                "F-056: ADDFUEL dst pct={pct:?} expected is_ok={expect_ok}"
            );
        }
    }

    let mut bad_stowed_turnon = base_view.clone();
    bad_stowed_turnon.masks.inv_use_mask[5] = 1;
    bad_stowed_turnon.masks.inv_use_actions[5] = Some("TURNON".to_owned());
    bad_stowed_turnon.masks.recompute_verb_mask();
    assert!(
        validate_native_masks(&bad_stowed_turnon).is_err(),
        "F-016: stowed equippable lantern TURNON on INV_USE must be rejected"
    );

    let mut bad_full_fuel = base_view.clone();
    bad_full_fuel.masks.inv_apply_inv_mask[3 * 32] = 1;
    bad_full_fuel
        .masks
        .inv_apply_inv_actions
        .insert((3, 0), "ADDFUEL".to_owned());
    bad_full_fuel.masks.recompute_verb_mask();
    assert!(
        validate_native_masks(&bad_full_fuel).is_err(),
        "F-016: ADDFUEL targeting full (pct == 1.0) held lantern must be rejected"
    );

    let mut bad_mismatch_fuel = base_view.clone();
    bad_mismatch_fuel.inv[0].as_mut().unwrap().pct = 0.5;
    bad_mismatch_fuel.masks.inv_apply_inv_mask[4 * 32] = 1;
    bad_mismatch_fuel
        .masks
        .inv_apply_inv_actions
        .insert((4, 0), "ADDFUEL".to_owned());
    bad_mismatch_fuel.masks.recompute_verb_mask();
    assert!(
        validate_native_masks(&bad_mismatch_fuel).is_err(),
        "F-016: BURNABLE log ADDFUEL targeting CAVE lantern must be rejected"
    );

    for bad_pair_act in [" ADDFUEL ", "EQUIP", "COMBINESTACK"] {
        let mut bad_inv_pair = base_view.clone();
        bad_inv_pair.inv[0].as_mut().unwrap().pct = 0.5;
        bad_inv_pair.masks.inv_apply_inv_mask[3 * 32] = 1;
        bad_inv_pair
            .masks
            .inv_apply_inv_actions
            .insert((3, 0), bad_pair_act.to_owned());
        bad_inv_pair.masks.recompute_verb_mask();
        assert!(
            validate_native_masks(&bad_inv_pair).is_err(),
            "F-016: INV_APPLY_INV carrying {bad_pair_act:?} must be rejected"
        );

        let mut bad_world_pair = base_view.clone();
        bad_world_pair.masks.inv_apply_world_mask[4 * 32] = 1;
        bad_world_pair
            .masks
            .inv_apply_world_actions
            .insert((4, 0), bad_pair_act.to_owned());
        bad_world_pair.masks.recompute_verb_mask();
        assert!(
            validate_native_masks(&bad_world_pair).is_err(),
            "F-016: INV_APPLY_WORLD carrying {bad_pair_act:?} must be rejected"
        );
    }

    // -------------------------------------------------------------------------
    // 4. Real DST Lua regressions: `F-005` (hambat 62-bucket perish), `F-008` (protected-slot
    //    replacement + equip_restricted), `F-018` (wet ADDWETFUEL end-to-end), `F-020` (ARMOUR
    //    filter excludes grass_umbrella/heatrock), `F-042` (simultaneous StagedTrialWorld), `F-048`!
    // -------------------------------------------------------------------------
    let Some(zip_path) = find_scripts_zip() else {
        skip_or_fail_live("R2 real DST regressions: scripts.zip not found");
        return;
    };

    // `F-005`: Two hambats in the SAME 62-bucket perish bin (`0.701` vs `0.704`) produce
    // BIT-FOR-BIT IDENTICAL complete `NativeV1Encoded` (including `inv_obs[21]` `weapon_dmg`)!
    let mut world = spawn_native_sim_world(
        NativeScenario::OverworldSurvival,
        &zip_path,
        None,
        require_live_tests(),
        768999,
        None,
    )
    .unwrap();
    let pg = world.player_guid();
    let sim = world.sim_mut().expect("non-recording world exposes sim_mut");
    let (hambat_guid, wet_log_guid, fire_guid, spear_guid, restricted_guid, unknown_anim_guid): (
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
    ) = sim
        .host()
        .lua()
        .load(
            r#"
            local p = Ents[...]
            LoadPrefabFile("hambat")
            LoadPrefabFile("spear")
            LoadPrefabFile("armor_wood")
            local inv = p.components.inventory
            for k = 1, inv.maxslots do
                local it = inv.itemslots[k]
                if it then inv:RemoveItemBySlot(k); it:Remove() end
            end
            local hb = SpawnPrefab("hambat")
            assert(hb and hb.components.perishable, "spawn hambat")
            -- Both 0.705 and 0.714 map strictly into 62-bucket bin 44/62 (`[0.7016, 0.7177)`).
            hb.components.perishable:SetPercent(0.705)
            inv:GiveItem(hb)

            local wlog = SpawnPrefab("boards")
            assert(wlog, "spawn wet boards")
            inv:GiveItem(wlog)
            if wlog.components.inventoryitem and wlog.components.inventoryitem.InheritMoisture then
                wlog.components.inventoryitem:InheritMoisture(100, true)
            end
            wlog:AddTag("wet")

            local fire = SpawnPrefab("campfire")
            assert(fire, "spawn campfire")
            fire.Transform:SetPosition(1.5, 0, 0)
            fire.components.fueled:SetPercent(0.35)

            local sp = SpawnPrefab("spear")
            assert(sp, "spawn spear")
            inv:GiveItem(sp)

            local r_hat = SpawnPrefab("footballhat")
            assert(r_hat, "spawn restricted footballhat")
            r_hat.components.equippable.restrictedtag = "not_wilson_restricted_tag"
            inv:GiveItem(r_hat)

            -- `F-048`: Networked visible entity with unresolved/empty anim name must yield anim_hash == 0!
            local e_noanim = CreateEntity()
            e_noanim.prefab = "probe_noanim"
            e_noanim.entity:SetPrefabName("probe_noanim")
            e_noanim.entity:AddTransform()
            e_noanim.entity:AddNetwork()
            e_noanim.Transform:SetPosition(1.2, 0, 1.2)

            -- Add ingredients for torch, axe, armorwood, grass_umbrella, and heatrock (`F-020`)!
            local function give(pref, n)
                local e = SpawnPrefab(pref)
                if e then
                    if n and e.components.stackable then e.components.stackable:SetStackSize(n) end
                    inv:GiveItem(e)
                end
            end
            give("twigs", 4); give("cutgrass", 4); give("flint", 4); give("log", 8); give("rope", 4)
            return hb.GUID, wlog.GUID, fire.GUID, sp.GUID, r_hat.GUID, e_noanim.GUID
            "#,
        )
        .call(pg.0)
        .unwrap();
    sim.step_tick().unwrap();

    let v_hb1 =
        extract_native_zero_cheat_view(sim, pg, None, 0, TaskConditioning::default()).unwrap();
    let enc_hb1 = encode_native_v1(&v_hb1);

    sim.host()
        .lua()
        .load("local g = ...; Ents[g].components.perishable:SetPercent(0.714)")
        .call::<()>(hambat_guid)
        .unwrap();
    let v_hb2 =
        extract_native_zero_cheat_view(sim, pg, None, 0, TaskConditioning::default()).unwrap();
    let enc_hb2 = encode_native_v1(&v_hb2);
    assert_eq!(
        enc_hb1.obs, enc_hb2.obs,
        "F-005: two hambats in the same 62-bucket perish bin MUST produce identical obs (zero weapon_dmg sub-bucket leak!)"
    );
    assert_eq!(enc_hb1.masks, enc_hb2.masks);

    // `F-048`: Entity with unresolved/empty anim name MUST have `anim_hash == 0`!
    let noanim_idx = v_hb1
        .entities
        .iter()
        .position(|e| e.guid == Guid(unknown_anim_guid))
        .expect("probe_noanim must be visible");
    assert_eq!(
        v_hb1.entities[noanim_idx].anim_hash, 0,
        "F-048: unresolved empty anim must produce anim_hash == 0"
    );
    assert_eq!(
        enc_hb1.ids[NATIVE_V1_ID_ENT_ANIM_OFFSET + noanim_idx], 0,
        "F-048: encoded ent_anim_id must be 0 when anim name is unresolved"
    );

    // `F-008`: `restrictedtag` item MUST NOT advertise `EQUIP` (`inv_equip_mask == 0`)!
    let r_slot = v_hb1
        .inv
        .iter()
        .position(|o| o.as_ref().is_some_and(|s| s.guid == Guid(restricted_guid)))
        .unwrap();
    assert!(v_hb1.inv[r_slot].as_ref().unwrap().equip_restricted);
    assert_eq!(
        v_hb1.masks.inv_equip_mask[r_slot], 0,
        "F-008: restrictedtag equippable must have inv_equip_mask == 0"
    );

    // `F-008`: Locking currently equipped hands item (`ShouldPreventUnequipping`) MUST block stowed `spear` EQUIP!
    let sp_slot_before = v_hb1
        .inv
        .iter()
        .position(|o| o.as_ref().is_some_and(|s| s.guid == Guid(spear_guid)))
        .unwrap();
    assert_eq!(v_hb1.masks.inv_equip_mask[sp_slot_before], 1);
    sim.host()
        .lua()
        .load(
            r#"
            local p = Ents[...]
            local eq = p.components.inventory:GetEquippedItem(EQUIPSLOTS.HANDS)
            assert(eq and eq.components.equippable, "expected equipped hands item")
            eq.components.equippable.preventunequipping = true
            "#,
        )
        .call::<()>(pg.0)
        .unwrap();
    let v_locked_hand =
        extract_native_zero_cheat_view(sim, pg, None, 0, TaskConditioning::default()).unwrap();
    let sp_slot_locked = v_locked_hand
        .inv
        .iter()
        .position(|o| o.as_ref().is_some_and(|s| s.guid == Guid(spear_guid)))
        .unwrap();
    assert_eq!(
        v_locked_hand.masks.inv_equip_mask[0], 0,
        "F-008: locked hands item must block UNEQUIP"
    );
    assert_eq!(
        v_locked_hand.masks.inv_equip_mask[sp_slot_locked], 0,
        "F-008: locked hands slot must block replacing it via stowed spear EQUIP"
    );

    // `F-020`: Unlock `armorwood`, `grass_umbrella`, `heatrock` in builder -> verify `CRAFTING_FILTERS`:
    // `torch` light, `axe` tool, `armorwood` armor, AND `!is_armor` on `grass_umbrella` & `heatrock`!
    sim.host()
        .lua()
        .load(
            r#"
            local p = Ents[...]
            for _, rname in ipairs({"torch", "axe", "armorwood", "grass_umbrella", "heatrock"}) do
                if AllRecipes and AllRecipes[rname] then
                    p.components.builder:AddRecipe(rname)
                end
            end
            "#,
        )
        .call::<()>(pg.0)
        .unwrap();
    let v_rec =
        extract_native_zero_cheat_view(sim, pg, None, 0, TaskConditioning::default()).unwrap();
    let find_rec = |name: &str| {
        v_rec
            .recipes
            .iter()
            .find(|r| r.name == name)
            .unwrap_or_else(|| panic!("F-020: expected recipe {name} in dynamic recipes"))
    };
    assert!(find_rec("torch").is_light_or_fire);
    assert!(find_rec("axe").is_tool_or_weapon);
    assert!(find_rec("armorwood").is_armor);
    assert!(
        !find_rec("grass_umbrella").is_armor,
        "F-020: grass_umbrella must NOT be misclassified as armor"
    );
    if let Some(hr) = v_rec.recipes.iter().find(|r| r.name == "heatrock") {
        assert!(!hr.is_armor, "F-020: heatrock must NOT be misclassified as armor");
    }

    // `F-018`: Real-DST wet fuel `ADDWETFUEL` end-to-end refuels campfire!
    let wlog_slot = v_rec
        .inv
        .iter()
        .position(|o| o.as_ref().is_some_and(|s| s.guid == Guid(wet_log_guid)))
        .unwrap();
    let fire_idx = v_rec
        .entities
        .iter()
        .position(|e| e.guid == Guid(fire_guid))
        .unwrap();
    assert!(v_rec.inv[wlog_slot].as_ref().unwrap().is_wet_fuel);
    assert_eq!(
        v_rec
            .masks
            .inv_apply_world_actions
            .get(&(wlog_slot as u8, fire_idx as u8))
            .map(String::as_str),
        Some("ADDWETFUEL"),
        "F-018: wet log must advertise ADDWETFUEL on campfire"
    );
    let fire_pct_before: f64 = sim
        .host()
        .lua()
        .load("local g = ...; return Ents[g].components.fueled:GetPercent()")
        .call(fire_guid)
        .unwrap();
    let wet_rpcs = translate_native_action(
        &NativeAction {
            move_dir: 0,
            verb: NativeVerb::InvApplyWorld as u8,
            arg1: wlog_slot as u8,
            arg2: fire_idx as u8,
        },
        &v_rec,
    )
    .unwrap();
    for rpc in &wet_rpcs {
        dispatch_client_rpc(sim, rpc).unwrap();
    }
    for _ in 0..35 {
        sim.step_tick().unwrap();
    }
    let fire_pct_after: f64 = sim
        .host()
        .lua()
        .load("local g = ...; return Ents[g].components.fueled:GetPercent()")
        .call(fire_guid)
        .unwrap();
    assert!(
        fire_pct_after > fire_pct_before + 0.05,
        "F-018: real-DST ADDWETFUEL must refuel campfire ({fire_pct_before:.3} -> {fire_pct_after:.3})"
    );

    // `F-018` (R3): Real-DST end-to-end conflicting tag-vs-replica wetness execution:
    // - Dry replica (`SetIsWet(false)`) + `"wet"` tag -> `ADDWETFUEL` refuels campfire!
    // - Wet replica (`SetIsWet(true)`) + `"moistureimmunity"` tag -> `ADDFUEL` refuels campfire!
    for (label, rep_wet, add_wet_tag, add_immune_tag, expected_wet, expected_act) in [
        ("dry replica + wet tag", false, true, false, true, "ADDWETFUEL"),
        (
            "wet replica + moistureimmunity tag",
            true,
            false,
            true,
            false,
            "ADDFUEL",
        ),
    ] {
        let fuel_guid: u32 = sim
            .host()
            .lua()
            .load(
                r#"
                local pguid, fguid, rep_wet, add_wet, add_imm, exp_wet = ...
                local p = Ents[pguid]
                local inv = p.components.inventory
                Ents[fguid].components.fueled:SetPercent(0.20)
                -- Remove any leftover boards so the fresh test item cannot auto-stack!
                for k = 1, inv.maxslots do
                    local it = inv.itemslots[k]
                    if it and it.prefab == "boards" then
                        inv:RemoveItemBySlot(k)
                        it:Remove()
                    end
                end
                local item = SpawnPrefab("boards")
                assert(item, "spawn conflicting-wetness boards")
                inv:GiveItem(item)
                assert(
                    item.replica and item.replica.inventoryitem
                        and item.replica.inventoryitem.SetIsWet
                        and item.replica.inventoryitem.IsWet,
                    "F-055: boards must expose replica.inventoryitem:SetIsWet and :IsWet"
                )
                item.replica.inventoryitem:SetIsWet(rep_wet)
                item:RemoveTag("wet")
                item:RemoveTag("moistureimmunity")
                if add_wet then item:AddTag("wet") end
                if add_imm then item:AddTag("moistureimmunity") end
                local raw_rep_wet = (item.replica.inventoryitem:IsWet() == true)
                local eff_wet = (item:GetIsWet() == true)
                assert(
                    raw_rep_wet == rep_wet,
                    "F-055: raw replica.inventoryitem:IsWet() must match forced rep_wet"
                )
                assert(
                    eff_wet == exp_wet and raw_rep_wet ~= eff_wet,
                    "F-055: raw replica.inventoryitem:IsWet() must strictly oppose item:GetIsWet() before extraction"
                )
                return item.GUID
                "#,
            )
            .call((pg.0, fire_guid, rep_wet, add_wet_tag, add_immune_tag, expected_wet))
            .unwrap();
        let v_c =
            extract_native_zero_cheat_view(sim, pg, None, 0, TaskConditioning::default()).unwrap();
        validate_native_masks(&v_c).unwrap();
        let slot_i = v_c
            .inv
            .iter()
            .position(|o| o.as_ref().is_some_and(|s| s.guid == Guid(fuel_guid)))
            .unwrap_or_else(|| panic!("F-018 ({label}): spawned boards not found in view.inv"));
        let f_i = v_c
            .entities
            .iter()
            .position(|e| e.guid == Guid(fire_guid))
            .unwrap();
        assert_eq!(
            v_c.inv[slot_i].as_ref().unwrap().is_wet_fuel,
            expected_wet,
            "F-018 ({label}): unexpected is_wet_fuel"
        );
        assert_eq!(
            v_c.masks
                .inv_apply_world_actions
                .get(&(slot_i as u8, f_i as u8))
                .map(String::as_str),
            Some(expected_act),
            "F-018 ({label}): expected {expected_act}"
        );
        let pct0: f64 = sim
            .host()
            .lua()
            .load("local g = ...; return Ents[g].components.fueled:GetPercent()")
            .call(fire_guid)
            .unwrap();
        let rpcs_c = translate_native_action(
            &NativeAction {
                move_dir: 0,
                verb: NativeVerb::InvApplyWorld as u8,
                arg1: slot_i as u8,
                arg2: f_i as u8,
            },
            &v_c,
        )
        .unwrap();
        for rpc in &rpcs_c {
            dispatch_client_rpc(sim, rpc).unwrap();
        }
        for _ in 0..35 {
            sim.step_tick().unwrap();
        }
        let pct1: f64 = sim
            .host()
            .lua()
            .load("local g = ...; return Ents[g].components.fueled:GetPercent()")
            .call(fire_guid)
            .unwrap();
        assert!(
            pct1 > pct0 + 0.05,
            "F-018 ({label}): real-DST {expected_act} must refuel campfire ({pct0:.3} -> {pct1:.3})"
        );
    }

    // `F-050`: Paired daylight `inked` test on real-DST bridge asserting `self_obs[27] == 0.0`,
    // `vis_radius == 0.0`, 0 visible entities, and `light8 == [0.0; 8]` (paired with `pool::tests`)!
    let v_pre_ink =
        extract_native_zero_cheat_view(sim, pg, None, 0, TaskConditioning::default()).unwrap();
    let enc_pre_ink = encode_native_v1(&v_pre_ink);
    assert!(
        v_pre_ink.player.vis_radius > 0.0 && enc_pre_ink.obs[27] > 0.0 && !v_pre_ink.entities.is_empty(),
        "F-050 precondition: daylight un-inked bridge must have positive vis_radius and visible entities"
    );
    sim.host()
        .lua()
        .load(r#"local g = ...; Ents[g]:AddTag("inked")"#)
        .call::<()>(pg.0)
        .unwrap();
    let v_inked_bridge =
        extract_native_zero_cheat_view(sim, pg, None, 0, TaskConditioning::default()).unwrap();
    let enc_inked_bridge = encode_native_v1(&v_inked_bridge);
    assert_eq!(
        v_inked_bridge.player.vis_radius, 0.0,
        "F-050: daylight inked bridge vis_radius must be 0.0"
    );
    assert_eq!(
        enc_inked_bridge.obs[27], 0.0,
        "F-050: daylight inked bridge self_obs[27] must be 0.0"
    );
    assert!(v_inked_bridge.entities.is_empty());
    assert_eq!(v_inked_bridge.env.light8, [0.0; 8]);

    // `F-042`: Recording `StagedTrialWorld` returns `sim_mut().is_none()` (preventing safe-Rust
    // `std::mem::swap` or premature `finish_replay()`), while non-recording returns `Some`; two
    // simultaneous recording worlds own their own bound replay destinations!
    assert!(world.sim_mut().is_some());
    let r_a = owned_dir.path().join("trial_a.dstreplay");
    let r_b = owned_dir.path().join("trial_b.dstreplay");
    let mut w_a = spawn_native_sim_world(
        NativeScenario::OverworldSurvival,
        &zip_path,
        None,
        require_live_tests(),
        101,
        Some(r_a.clone()),
    )
    .unwrap();
    let mut w_b = spawn_native_sim_world(
        NativeScenario::SpiderCombat,
        &zip_path,
        None,
        require_live_tests(),
        202,
        Some(r_b.clone()),
    )
    .unwrap();
    assert!(
        w_a.sim_mut().is_none() && w_b.sim_mut().is_none(),
        "F-042: recording StagedTrialWorld must disable sim_mut() to protect replay ownership"
    );
    assert_eq!(w_a.replay_dest(), Some(r_a.as_path()));
    assert_eq!(w_b.replay_dest(), Some(r_b.as_path()));
    let sum_a = run_native_sim_trial(
        w_a,
        LatencyConfig::headless_zero(),
        101,
        5,
        2,
        TaskConditioning::default(),
        |_| NativeAction::move_only(0),
    )
    .unwrap();
    assert_eq!(sum_a.replay_path.as_deref(), Some(r_a.as_path()));
    assert!(r_a.is_file() && !r_b.exists());
    // Dropping unfinished `w_b` cleans up staging without publishing `r_b`!
    drop(w_b);
    assert!(!r_b.exists());
}

// =========================================================================
// 14. `load-save` End-to-End Real DST Save & Fog Restoration Tests (#276, R1)
// =========================================================================

fn build_synthetic_dst_save_envelope_with_portal(
    width: u32,
    height: u32,
    session_id: Option<&str>,
    portal_x_expr: &str,
    portal_z_expr: &str,
) -> Vec<u8> {
    let tiles = vec![world_tiles::GRASS; (width * height) as usize];
    let tiles_b64 = dst_world::save_codec::encode_vrsn_u16_grid(&tiles);
    let tiledata = vec![0u16; (width * height) as usize];
    let tiledata_b64 = dst_world::save_codec::encode_vrsn_u16_grid(&tiledata);
    let meta_block = match session_id {
        Some(sid) => format!(
            r#"tablefunctions["meta_fn"] = function() return {{
    build_version="768999",
    level_id="SURVIVAL_TOGETHER",
    session_identifier="{sid}",
    seed=12345,
    saveversion=5.125,
}} end"#
        ),
        None => String::new(),
    };
    let lua = format!(
        r#"local tablefunctions = {{}}
{meta_block}
tablefunctions["map_fn"] = function() return {{
    prefab="forest",
    width={width},
    height={height},
    has_ocean=true,
    hideminimap=false,
    tiles="{tiles_b64}",
    tiledata="{tiledata_b64}",
    roads={{}},
    topology={{ ids={{}}, nodes={{}}, edges={{}}, overrides={{}} }},
}} end
tablefunctions["world_network_fn"] = function() return {{
    persistdata={{
        clock={{ cycles=3, phase="day", totaltimeinphase=240, remainingtimeinphase=180, segs={{day=8,dusk=5,night=3}} }},
        seasons={{ season="autumn", elapseddaysinseason=3, remainingdaysinseason=17 }},
    }}
}} end
tablefunctions["ents_multiplayer_portal_fn"] = function() return {{
    {{ x={portal_x_expr}, y=0.0, z={portal_z_expr}, id=1001 }},
}} end
tablefunctions["ents_evergreen_fn"] = function() return {{
    {{ x=16.0, y=0.0, z=-8.0, id=1002 }},
    {{ x=220.0, y=0.0, z=220.0, id=1003 }},
}} end
tablefunctions["ents_rocks_fn"] = function() return {{
    {{ x=8.0, y=0.0, z=-10.0, id=1004 }},
}} end
return {{ map=tablefunctions["map_fn"]() }}
"#
    );
    dst_world::save_codec::encode_envelope(lua.as_bytes()).unwrap()
}

fn build_synthetic_dst_save_envelope(width: u32, height: u32, session_id: &str) -> Vec<u8> {
    build_synthetic_dst_save_envelope_with_portal(width, height, Some(session_id), "0.0", "0.0")
}

fn build_synthetic_user_session_with_recorded_maps(
    lua_source: &str,
    records: &[(&str, &[u8])],
) -> Vec<u8> {
    if records.is_empty() {
        return dst_world::save_codec::encode_user_session(lua_source, None).unwrap();
    }
    let mut tail = vec![0x01, 0x00];
    for &(sid, blob) in records {
        let sid_bytes = sid.as_bytes();
        tail.push(sid_bytes.len() as u8);
        tail.extend_from_slice(sid_bytes);
        tail.extend_from_slice(&(blob.len() as u32).to_be_bytes());
        tail.extend_from_slice(blob);
    }
    dst_world::save_codec::encode_user_session(lua_source, Some(&tail)).unwrap()
}

fn build_synthetic_user_session_with_recorded_map(
    session_id: &str,
    lua_source: &str,
    recorded_map_blob: &[u8],
) -> Vec<u8> {
    build_synthetic_user_session_with_recorded_maps(lua_source, &[(session_id, recorded_map_blob)])
}

#[test]
fn test_load_save_fail_fast_validation_and_player_fog_restoration() {
    // F-010: Exclusively owned RAII temporary directory (panic-safe cleanup, zero manual remove).
    let owned_dir = OwnedTempDir::create_unique("dst_rl_load_save_synth");
    // F-008: Place inputs inside a sentinel host-user + KU_ directory to prove replay metadata
    // never discloses filesystem paths or account-like identifiers.
    let sentinel_dir = owned_dir.path().join("secret_host_user_KU_99887766");
    std::fs::create_dir(&sentinel_dir).unwrap();

    let synth_save = sentinel_dir.join("synth_master_save");
    let session_id = "TESTSYNTH0000001";
    let save_bytes = build_synthetic_dst_save_envelope(32, 32, session_id);
    std::fs::write(&synth_save, &save_bytes).unwrap();

    // Build a 32x32 recorded MapExplorer fog bitset with 7 distinct tiles far from spawn
    // `(12, -8)` -> tile `(19, 14)` so NONE overlap Wilson's 30u spawn reveal disk!
    let mut expected_fog = MapExplorer::new(32, 32);
    let restored_coords: &[(i32, i32)] = &[
        (0, 0),
        (1, 0),
        (0, 1),
        (29, 29),
        (30, 29),
        (29, 30),
        (30, 30),
    ];
    for &(tx, ty) in restored_coords {
        assert!(expected_fog.reveal_tile(tx, ty));
    }
    assert_eq!(expected_fog.get_seeable_tile_count(), 7);
    let fog_blob = expected_fog.record_map().unwrap();

    // Second foreign-session 32x32 fog blob with completely disjoint tiles for F-003 / F-004 / F-011.
    let mut foreign_fog = MapExplorer::new(32, 32);
    for &(tx, ty) in &[(2, 29), (3, 29), (2, 30)] {
        assert!(foreign_fog.reveal_tile(tx, ty));
    }
    let foreign_fog_blob = foreign_fog.record_map().unwrap();

    let player_lua =
        r#"return { prefab="wilson", x=12.0, y=0.0, z=-8.0, data={ health={ health=97 } } }"#;
    let synth_player = sentinel_dir.join("synth_wilson_session");
    let player_bytes =
        build_synthetic_user_session_with_recorded_map(session_id, player_lua, &fog_blob);
    std::fs::write(&synth_player, &player_bytes).unwrap();

    let dummy_zip = sentinel_dir.join("missing_scripts.zip");
    std::fs::write(&dummy_zip, b"not a real zip").unwrap();

    let base_cfg = DstSaveRunConfig {
        save_path: synth_save.clone(),
        player_path: Some(synth_player.clone()),
        shard: ShardKind::Surface,
        scripts_zip: dummy_zip.clone(),
        data_dir: None,
        require_real_anims: false,
        population: SavePopulationMode::Roi,
        roi_radius: 64.0,
        steps: 0,
        seed: 42,
        equip_lantern: false,
        replay_path: None,
    };

    // -------------------------------------------------------------------------
    // 1. Offline fail-fast validation checks (ALWAYS run even without scripts.zip)
    // -------------------------------------------------------------------------

    // Reject Arena shard
    let mut bad_shard = base_cfg.clone();
    bad_shard.shard = ShardKind::Arena;
    assert!(matches!(
        run_dst_save_session(&bad_shard),
        Err(RlError::InvalidArg(ref m)) if m.contains("surface or caves")
    ));

    // Reject non-positive / NaN / inf roi_radius (even under Full population)
    for bad_r in [0.0f32, -10.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut bad_rad = base_cfg.clone();
        bad_rad.population = SavePopulationMode::Full;
        bad_rad.roi_radius = bad_r;
        assert!(
            matches!(
                run_dst_save_session(&bad_rad),
                Err(RlError::InvalidArg(ref m)) if m.contains("roi_radius")
            ),
            "expected roi_radius InvalidArg for {bad_r}"
        );
    }

    // F-001: No-clobber & read-only input alias protection (direct paths, hard link, symlink,
    // dangling symlink, and pre-existing unrelated file) — verify byte-for-byte unchanged!
    let existing_replay = owned_dir.path().join("existing_replay.dstreplay");
    std::fs::write(&existing_replay, b"precious prior replay").unwrap();
    let hardlink_save = owned_dir.path().join("hardlink_to_save.dstreplay");
    std::fs::hard_link(&synth_save, &hardlink_save).unwrap();

    for (label, dest, expected_substr) in [
        ("direct --save", synth_save.clone(), "aliases read-only input --save"),
        ("direct --player", synth_player.clone(), "aliases read-only input --player"),
        ("direct --scripts-zip", dummy_zip.clone(), "aliases read-only input --scripts-zip"),
        ("existing replay", existing_replay.clone(), "already exists"),
    ] {
        let mut cfg = base_cfg.clone();
        cfg.replay_path = Some(dest);
        let err = run_dst_save_session(&cfg).unwrap_err();
        assert!(
            matches!(err, RlError::InvalidArg(ref m) if m.contains(expected_substr)),
            "F-001 ({label}): expected InvalidArg containing {expected_substr:?}, got {err:?}"
        );
    }

    // F-001 / F-020: Hard-link destination MUST always reject with no-clobber & preserve input
    // bytes cross-platform; Unix additionally detects the (dev, ino) input alias diagnostic.
    {
        let mut cfg_hl = base_cfg.clone();
        cfg_hl.replay_path = Some(hardlink_save.clone());
        let err_hl = run_dst_save_session(&cfg_hl).unwrap_err();
        #[cfg(unix)]
        assert!(
            matches!(err_hl, RlError::InvalidArg(ref m) if m.contains("aliases read-only input --save")),
            "F-001/F-020 hardlink (unix): expected alias diagnostic, got {err_hl:?}"
        );
        #[cfg(not(unix))]
        assert!(
            matches!(err_hl, RlError::InvalidArg(ref m) if m.contains("already exists") || m.contains("aliases read-only input --save")),
            "F-001/F-020 hardlink (non-unix): expected no-clobber rejection, got {err_hl:?}"
        );
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let symlink_save = owned_dir.path().join("symlink_to_save.dstreplay");
        symlink(&synth_save, &symlink_save).unwrap();
        let mut cfg_sym = base_cfg.clone();
        cfg_sym.replay_path = Some(symlink_save);
        let err_sym = run_dst_save_session(&cfg_sym).unwrap_err();
        assert!(
            matches!(err_sym, RlError::InvalidArg(ref m) if m.contains("aliases read-only input --save")),
            "F-001 symlink alias: expected save alias error, got {err_sym:?}"
        );

        let dangling_sym = owned_dir.path().join("dangling_symlink.dstreplay");
        symlink(owned_dir.path().join("nonexistent_target"), &dangling_sym).unwrap();
        let mut cfg_dang = base_cfg.clone();
        cfg_dang.replay_path = Some(dangling_sym);
        let err_dang = run_dst_save_session(&cfg_dang).unwrap_err();
        assert!(
            matches!(err_dang, RlError::InvalidArg(ref m) if m.contains("already exists")),
            "F-001 dangling symlink: expected already-exists error, got {err_dang:?}"
        );
    }

    assert_eq!(std::fs::read(&synth_save).unwrap(), save_bytes);
    assert_eq!(std::fs::read(&synth_player).unwrap(), player_bytes);
    assert_eq!(std::fs::read(&dummy_zip).unwrap(), b"not a real zip");
    assert_eq!(std::fs::read(&existing_replay).unwrap(), b"precious prior replay");

    // Reject missing --save & shard mismatch with specific WorldError variants
    let mut missing_save = base_cfg.clone();
    missing_save.save_path = owned_dir.path().join("does_not_exist");
    assert!(matches!(
        run_dst_save_session(&missing_save),
        Err(RlError::World(dst_world::WorldError::Io { .. }))
    ));

    let mut wrong_shard = base_cfg.clone();
    wrong_shard.shard = ShardKind::Caves;
    assert!(matches!(
        run_dst_save_session(&wrong_shard),
        Err(RlError::World(dst_world::WorldError::SaveParse(ref m))) if m.contains("shard mismatch")
    ));

    // F-014: Empty player file MUST fail with specific `WorldError::InvalidUserSession`, never
    // accidentally passing due to dummy `scripts.zip`.
    let empty_player = owned_dir.path().join("empty_player");
    std::fs::write(&empty_player, b"").unwrap();
    let mut bad_player_empty = base_cfg.clone();
    bad_player_empty.player_path = Some(empty_player);
    assert!(matches!(
        run_dst_save_session(&bad_player_empty),
        Err(RlError::World(dst_world::WorldError::InvalidUserSession(ref m))) if m.contains("too small")
    ));

    // F-006 + F-014: Strict player Lua structural validation (all fail BEFORE scripts loading!)
    let malformed_player_cases: &[(&str, &str, &str)] = &[
        ("blank lua", "   ", "empty Lua payload"),
        ("comment only", "-- only a comment\n--[[ block ]]", "empty Lua payload"),
        ("unterminated block comment", r#"return { prefab="wilson" --[[ unclosed }"#, "block comment"),
        ("empty table", "return {}", "Lua table is empty"),
        ("unrelated braces", "hello { prefab=\"wilson\" }", "must start with 'return { ... }'"),
        ("trailing tokens", r#"return { prefab="wilson" } extra()"#, "unexpected trailing tokens"),
        ("positional array", r#"return { "wilson", 1, 2 }"#, "malformed entry"),
        ("concatenated prefab string", r#"return { prefab="wilson" .. "extra", x=0, z=0 }"#, "unexpected trailing tokens after string literal"),
        ("concatenated prefab with comment", r#"return { prefab="wilson" --[[c]] .. "extra" }"#, "unexpected trailing tokens after string literal"),
        ("missing prefab", "return { x=0, z=0 }", "missing required string field 'prefab'"),
        ("non-string prefab", "return { prefab=123, x=0, z=0 }", "must be a quoted string literal"),
        ("empty prefab string", r#"return { prefab="", x=0, z=0 }"#, "non-empty string literal"),
        ("partial x without z", r#"return { prefab="wilson", x=4.0 }"#, "both 'x' and 'z'"),
        ("y without x/z", r#"return { prefab="wilson", y=1.0 }"#, "both 'x' and 'z'"),
        ("non-numeric x", r#"return { prefab="wilson", x="bad", z=0 }"#, "'x' must be a finite number"),
        ("table z", r#"return { prefab="wilson", x=0, z={} }"#, "'z' must be a finite number"),
        ("non-table data", r#"return { prefab="wilson", data=42 }"#, "'data' must be a table"),
        ("data trailing expr", r#"return { prefab="wilson", data={} + {} }"#, "unexpected trailing tokens after table literal"),
        ("malformed nested data entry", r#"return { prefab="wilson", data={ bogus_entry, health={ health=97 } } }"#, "malformed"),
        ("non-table data.health", r#"return { prefab="wilson", data={ health=42 } }"#, "'data.health' must be a table"),
        ("malformed nested health entry", r#"return { prefab="wilson", data={ health={ health } } }"#, "malformed"),
        ("data.health trailing expr", r#"return { prefab="wilson", data={ health={} + {} } }"#, "unexpected trailing tokens after table literal"),
        ("non-numeric health", r#"return { prefab="wilson", data={ health={ health="bad" } } }"#, "'data.health.health' must be a finite number"),
        ("overflow health 1e100", r#"return { prefab="wilson", data={ health={ health=1e100 } } }"#, "'data.health.health' must be a finite number"),
        ("NaN health", r#"return { prefab="wilson", data={ health={ health=NaN } } }"#, "malformed or non-literal Lua value"),
        ("inf health", r#"return { prefab="wilson", data={ health={ health=inf } } }"#, "malformed or non-literal Lua value"),
        ("non-bool is_ghost", r#"return { prefab="wilson", is_ghost="yes" }"#, "'is_ghost' must be a boolean"),
    ];
    for (idx, &(label, lua_src, expect_msg)) in malformed_player_cases.iter().enumerate() {
        let p = owned_dir.path().join(format!("malformed_player_{idx}"));
        std::fs::write(&p, dst_world::save_codec::encode_user_session(lua_src, None).unwrap())
            .unwrap();
        let mut cfg = base_cfg.clone();
        cfg.player_path = Some(p);
        let err = run_dst_save_session(&cfg).unwrap_err();
        assert!(
            matches!(err, RlError::InvalidArg(ref m) if m.contains(expect_msg)),
            "F-006 ({label}): expected InvalidArg containing {expect_msg:?}, got {err:?}"
        );
    }

    // F-006 (R2): Valid Lua comments & escaped quotes in player Lua pass validation cleanly
    // (failing later on dummy scripts.zip rather than player validation!).
    for (idx, &(label, lua_src)) in [
        (
            "escaped quote in prefab",
            r#"return { prefab="wil\"son", x=4.0, z=4.0, data={ health={ health=90 } } }"#,
        ),
        (
            "line and block comments",
            "-- saved survivor\nreturn { prefab=\"wilson\", --[[ pos ]] x=4.0, z=4.0 -- ok\n, data={ health={ health=90 } } }",
        ),
    ]
    .iter()
    .enumerate()
    {
        let p = owned_dir.path().join(format!("valid_lex_player_{idx}"));
        std::fs::write(
            &p,
            build_synthetic_user_session_with_recorded_map(session_id, lua_src, &fog_blob),
        )
        .unwrap();
        let mut cfg = base_cfg.clone();
        cfg.player_path = Some(p);
        let err = run_dst_save_session(&cfg).unwrap_err();
        assert!(
            matches!(err, RlError::Sim(_)),
            "F-006 ({label}): valid player Lua should pass validation and reach scripts.zip load, got {err:?}"
        );
    }

    // F-007: Truncated / corrupt MapExplorer tail cases (including valid record 0 + truncated record 1!)
    {
        let mut tail_bad_hdr = vec![0x01, 0x00, 0x04, b'A'];
        let p_hdr = owned_dir.path().join("corrupt_tail_hdr");
        std::fs::write(
            &p_hdr,
            dst_world::save_codec::encode_user_session(player_lua, Some(&tail_bad_hdr)).unwrap(),
        )
        .unwrap();
        let mut cfg = base_cfg.clone();
        cfg.player_path = Some(p_hdr);
        assert!(matches!(
            run_dst_save_session(&cfg),
            Err(RlError::World(dst_world::WorldError::InvalidUserSession(_)))
        ));

        // Valid record 0 followed by truncated record 1 session-ID header
        tail_bad_hdr.clear();
        tail_bad_hdr.extend_from_slice(&[0x01, 0x00, session_id.len() as u8]);
        tail_bad_hdr.extend_from_slice(session_id.as_bytes());
        tail_bad_hdr.extend_from_slice(&(fog_blob.len() as u32).to_be_bytes());
        tail_bad_hdr.extend_from_slice(&fog_blob);
        let mut tail_trunc_rec1 = tail_bad_hdr.clone();
        tail_trunc_rec1.extend_from_slice(&[16u8, b'X', b'Y']);
        let p_rec1 = owned_dir.path().join("corrupt_tail_rec1");
        std::fs::write(
            &p_rec1,
            dst_world::save_codec::encode_user_session(player_lua, Some(&tail_trunc_rec1)).unwrap(),
        )
        .unwrap();
        cfg.player_path = Some(p_rec1);
        assert!(matches!(
            run_dst_save_session(&cfg),
            Err(RlError::World(dst_world::WorldError::InvalidUserSession(ref m))) if m.contains("truncated MapExplorer record 1")
        ));

        // Valid record 0 followed by trailing garbage byte
        let mut tail_extra = tail_bad_hdr;
        tail_extra.push(0x00);
        let p_extra = owned_dir.path().join("corrupt_tail_extra");
        std::fs::write(
            &p_extra,
            dst_world::save_codec::encode_user_session(player_lua, Some(&tail_extra)).unwrap(),
        )
        .unwrap();
        cfg.player_path = Some(p_extra);
        assert!(matches!(
            run_dst_save_session(&cfg),
            Err(RlError::World(dst_world::WorldError::InvalidUserSession(_)))
        ));
    }

    // Corrupt Klei zlib inside otherwise valid MapExplorer tail frame (`F-007`: rejected directly
    // during strict MapExplorer tail decoding!).
    let corrupt_zlib_player = owned_dir.path().join("corrupt_zlib_player");
    std::fs::write(
        &corrupt_zlib_player,
        build_synthetic_user_session_with_recorded_map(
            session_id,
            player_lua,
            &[0xDE, 0xAD, 0xBE, 0xEF, 0x00, 0x01, 0x02, 0x03],
        ),
    )
    .unwrap();
    let mut bad_player_zlib = base_cfg.clone();
    bad_player_zlib.player_path = Some(corrupt_zlib_player);
    assert!(matches!(
        run_dst_save_session(&bad_player_zlib),
        Err(RlError::World(dst_world::WorldError::InvalidUserSession(ref m))) if m.contains("Klei zlib")
    ));

    // F-007 (R2): Valid Klei zlib record with extra unconsumed trailing junk inside its declared
    // outer payload length MUST ALSO fail fast during user-session decode!
    let mut padded_fog_blob = fog_blob.clone();
    padded_fog_blob.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
    let junk_inside_player = owned_dir.path().join("junk_inside_record_player");
    std::fs::write(
        &junk_inside_player,
        build_synthetic_user_session_with_recorded_map(session_id, player_lua, &padded_fog_blob),
    )
    .unwrap();
    let mut bad_player_junk = base_cfg.clone();
    bad_player_junk.player_path = Some(junk_inside_player);
    assert!(matches!(
        run_dst_save_session(&bad_player_junk),
        Err(RlError::World(dst_world::WorldError::InvalidUserSession(ref m))) if m.contains("unconsumed trailing byte")
    ));

    // F-004: Definite player session mismatch MUST fail fast BEFORE accepting pos/HP/scripts!
    let mismatch_player = owned_dir.path().join("mismatch_session_player");
    std::fs::write(
        &mismatch_player,
        build_synthetic_user_session_with_recorded_map(
            "OTHER_SESSION_99",
            player_lua,
            &foreign_fog_blob,
        ),
    )
    .unwrap();
    let mut cfg_mismatch = base_cfg.clone();
    cfg_mismatch.player_path = Some(mismatch_player);
    let err_mm = run_dst_save_session(&cfg_mismatch).unwrap_err();
    assert!(
        matches!(err_mm, RlError::InvalidArg(ref m) if m.contains("player session mismatch")),
        "F-004: expected player session mismatch error, got {err_mm:?}"
    );

    // F-002: Reject non-finite, numeric-overflow (`1e100`), extreme finite (`1e30`), and ordinary
    // out-of-bounds XZ spawn coordinates for BOTH player-supplied coords AND fallback portal anchors!
    for (idx, &(label, x_expr, z_expr, expect_substr)) in [
        ("player 1e100 overflow", "1e100", "0.0", "finite number"),
        ("player NaN", "NaN", "0.0", "malformed or non-literal Lua value"),
        ("player inf", "inf", "0.0", "malformed or non-literal Lua value"),
        ("player extreme finite 1e30", "1e30", "-1e30", "outside 32x32 world map bounds"),
        ("player ordinary OOB", "200.0", "0.0", "outside 32x32 world map bounds"),
    ]
    .iter()
    .enumerate()
    {
        let p = owned_dir.path().join(format!("oob_player_{idx}"));
        let src = format!(r#"return {{ prefab="wilson", x={x_expr}, z={z_expr} }}"#);
        std::fs::write(
            &p,
            build_synthetic_user_session_with_recorded_map(session_id, &src, &fog_blob),
        )
        .unwrap();
        let mut cfg = base_cfg.clone();
        cfg.player_path = Some(p);
        let err = run_dst_save_session(&cfg).unwrap_err();
        assert!(
            matches!(err, RlError::InvalidArg(ref m) if m.contains(expect_substr)),
            "F-002 ({label}): expected InvalidArg containing {expect_substr:?}, got {err:?}"
        );
    }

    for (idx, &(label, px, pz, expect_substr)) in [
        ("portal 1e100 overflow", "1e100", "0.0", "non-finite"),
        ("portal NaN", "NaN", "0.0", "non-finite"),
        ("portal extreme finite 1e30", "1e30", "-1e30", "outside 32x32 world map bounds"),
        ("portal ordinary OOB", "200.0", "-200.0", "outside 32x32 world map bounds"),
    ]
    .iter()
    .enumerate()
    {
        let s = owned_dir.path().join(format!("oob_portal_save_{idx}"));
        std::fs::write(
            &s,
            build_synthetic_dst_save_envelope_with_portal(32, 32, Some(session_id), px, pz),
        )
        .unwrap();
        let mut cfg = base_cfg.clone();
        cfg.save_path = s;
        cfg.player_path = None;
        let err = run_dst_save_session(&cfg).unwrap_err();
        assert!(
            matches!(err, RlError::InvalidArg(ref m) if m.contains(expect_substr)),
            "F-002 ({label}): expected InvalidArg containing {expect_substr:?}, got {err:?}"
        );
    }

    // -------------------------------------------------------------------------
    // 2. Real Simulation checks (fog restoration, tick sequence, F-008/F-009/F-011/F-012)
    // -------------------------------------------------------------------------
    let Some(zip_path) = find_scripts_zip() else {
        skip_or_fail_live("load-save synthetic Simulation check: DST scripts.zip not found");
        return;
    };

    // Invalid explicit --data-dir must fail fast BEFORE creating any replay file!
    let bad_data_dir = owned_dir.path().join("empty_data_dir");
    std::fs::create_dir(&bad_data_dir).unwrap();
    let aborted_replay = owned_dir.path().join("must_not_exist.dstreplay");
    let mut bad_data_cfg = base_cfg.clone();
    bad_data_cfg.scripts_zip = zip_path.clone();
    bad_data_cfg.data_dir = Some(bad_data_dir);
    bad_data_cfg.replay_path = Some(aborted_replay.clone());
    assert!(matches!(
        run_dst_save_session(&bad_data_cfg),
        Err(RlError::Sim(ref m)) if m.contains("no DST animation clips found")
    ));
    assert!(
        !aborted_replay.exists(),
        "failed --data-dir validation must not leave a partial replay file"
    );

    // Precompute exact expected cumulative fog union: restored 7 distant tiles U Wilson's 30u disk.
    let synth_map = WorldMap::new(32, 32, world_tiles::GRASS);
    let mut expected_union_explorer = expected_fog.clone();
    expected_union_explorer.reveal_area(
        &synth_map,
        Vec3::new(12.0, 0.0, -8.0),
        PLAYER_REVEAL_RADIUS,
    );
    let restored_u16: Vec<(u16, u16)> = restored_coords
        .iter()
        .map(|&(tx, ty)| (tx as u16, ty as u16))
        .collect();

    // Run `--steps 0` initial snapshot with bit-exact restored MapExplorer fog + lantern ON!
    let replay0 = owned_dir.path().join("synth_steps0.dstreplay");
    let cfg0 = DstSaveRunConfig {
        save_path: synth_save.clone(),
        player_path: Some(synth_player.clone()),
        shard: ShardKind::Surface,
        scripts_zip: zip_path.clone(),
        data_dir: None,
        require_real_anims: require_live_tests(),
        population: SavePopulationMode::Roi,
        roi_radius: 64.0,
        steps: 0,
        seed: 42,
        equip_lantern: true,
        replay_path: Some(replay0.clone()),
    };
    let sum0 = run_dst_save_session(&cfg0).expect("load-save synthetic steps=0 must succeed");
    assert_eq!(sum0.shard, ShardKind::Surface);
    assert_eq!((sum0.width, sum0.height), (32, 32));
    assert_eq!(sum0.session_identifier, session_id);
    assert_eq!(sum0.world_cycles, 3);
    assert_eq!(sum0.world_phase, "day");
    assert_eq!(sum0.world_season, "autumn");
    assert_eq!(sum0.total_source_entities, 4);
    assert_eq!(sum0.cropped_source_entities, 3, "distant evergreen(220,220) must be ROI-cropped");
    assert_eq!(sum0.hydrated_entities, 3);
    assert_eq!(sum0.full_prefabs, 2, "evergreen + rocks hydrate as full prefabs");
    assert_eq!(sum0.lightweight_records, 1, "multiplayer_portal hydrates as lightweight record");
    assert!(sum0.player_session_loaded);
    assert!(sum0.player_session_identity_verified);
    assert_eq!(sum0.player_prefab.as_deref(), Some("wilson"));
    assert_eq!(sum0.spawned_prefab, "wilson");
    assert_eq!(sum0.player_saved_hp, Some(97.0));
    assert!(!sum0.player_saved_is_ghost);
    assert!(sum0.player_hp_restored);
    assert_eq!(sum0.recorded_maps_total, 1);
    assert_eq!(sum0.recorded_maps_matched, 1);
    assert_eq!(sum0.recorded_maps_unmatched, 0);
    assert_eq!(sum0.restored_fog_tiles, 7);
    assert_eq!(sum0.seeable_tiles_start, 7);
    assert_eq!(sum0.seeable_tiles_end, expected_union_explorer.get_seeable_tile_count());
    assert!((sum0.player_start_pos[0] - 12.0).abs() < 1e-3);
    assert!((sum0.player_start_pos[2] - (-8.0)).abs() < 1e-3);
    assert!((sum0.player_start_hp - 97.0).abs() < 1e-2);
    assert!(sum0.lantern_equipped);
    let lg0 = sum0
        .lantern_light_guid
        .expect("F-009: lantern_light_guid must be observed when lantern is equipped");
    assert_eq!(sum0.ticks_run, 0);

    let mut rdr0 = ReplayReader::open(&replay0).expect("steps=0 replay must open cleanly");
    assert_eq!(rdr0.total_ticks(), 1, "steps=0 replay must contain tick-0 initial snapshot");
    // F-008: Tick-0 replay metadata must NEVER contain private paths or KU_ identifiers!
    let meta0_json = serde_json::to_string(rdr0.meta()).unwrap();
    for forbidden in ["secret_host_user", "KU_99887766", "synth_master_save", "synth_wilson_session"] {
        assert!(
            !meta0_json.contains(forbidden),
            "F-008: tick-0 replay metadata leaked {forbidden:?}: {meta0_json}"
        );
    }
    assert_eq!(
        rdr0.meta().world_source,
        "dst_save(shard=surface,has_player_session=true)"
    );
    let sw0 = rdr0.static_world();
    assert_eq!((sw0.width, sw0.height), (32, 32));
    assert_eq!(
        sw0.initial_fog_bitset, expected_fog.seeable,
        "static_world.initial_fog_bitset must preserve exact restored player fog bits"
    );
    let f0 = rdr0.frame_at(0).expect("tick 0 frame must exist");
    assert_eq!(f0.tick, 0);
    // F-011: Restored tiles must NOT be duplicated in tick-0 fog_deltas!
    for &rc in &restored_u16 {
        assert!(
            !f0.fog_deltas.contains(&rc),
            "F-011: restored tile {rc:?} was redundantly emitted in tick-0 fog_deltas"
        );
    }
    let p0 = f0.player.as_ref().expect("tick 0 frame must contain Wilson");
    assert!((p0.pos.x - 12.0).abs() < 1e-3 && (p0.pos.z - (-8.0)).abs() < 1e-3);
    assert!((p0.hp - 97.0).abs() < 1e-2);
    assert_eq!(
        p0.equip[0].as_ref().map(|e| e.prefab.as_str()),
        Some("lantern"),
        "F-009: Wilson hands slot must show equipped lantern in replay"
    );
    assert!(
        f0.lights.iter().any(|l| l.guid == lg0 && l.radius > 0.0),
        "F-009: tick-0 replay must contain Wilson's exact lantern light emitter {lg0:?}"
    );
    let fog0 = rdr0.fog_at(0).expect("fog_at(0) must decode");
    assert_eq!(
        fog0, expected_union_explorer.seeable,
        "F-011: tick-0 reconstructed fog bitset must exactly equal restored U spawn vision union"
    );

    // Run `--steps 5` (lantern ON) and verify F-008, F-009, F-011 thoroughly!
    let replay5_on = owned_dir.path().join("synth_steps5_lantern_on.dstreplay");
    let cfg5_on = DstSaveRunConfig {
        steps: 5,
        replay_path: Some(replay5_on.clone()),
        ..cfg0.clone()
    };
    let sum5_on = run_dst_save_session(&cfg5_on).expect("load-save synthetic steps=5 must succeed");
    assert_eq!(sum5_on.ticks_run, 5);
    assert_eq!(sum5_on.restored_fog_tiles, 7);
    assert_eq!(sum5_on.seeable_tiles_start, 7);
    assert_eq!(
        sum5_on.seeable_tiles_end,
        expected_union_explorer.get_seeable_tile_count()
    );
    assert!(sum5_on.lantern_equipped);
    let lg5 = sum5_on
        .lantern_light_guid
        .expect("F-009: observed lantern_light_guid must exist on steps=5 lantern-on run");

    let mut rdr5 = ReplayReader::open(&replay5_on).expect("steps=5 replay must open cleanly");
    assert_eq!(rdr5.total_ticks(), 5);
    let meta5_json = serde_json::to_string(rdr5.meta()).unwrap();
    assert_eq!(rdr5.static_world().initial_fog_bitset, expected_fog.seeable);
    // F-011: Verify EVERY tick 1..=5 exists with exact tick number!
    for t in 1u32..=5 {
        let ft = rdr5
            .frame_at(t)
            .unwrap_or_else(|e| panic!("tick {t} frame missing: {e}"));
        assert_eq!(ft.tick, t, "F-011: frame_at({t}) must return exact tick {t}");
        if t == 1 {
            for &rc in &restored_u16 {
                assert!(
                    !ft.fog_deltas.contains(&rc),
                    "F-011: restored tile {rc:?} must NOT be re-emitted in tick-1 fog_deltas"
                );
            }
            assert!(
                !ft.fog_deltas.is_empty(),
                "tick-1 fog_deltas must record Wilson's newly revealed spawn vision"
            );
        }
    }
    let f5 = rdr5.frame_at(5).expect("tick 5 frame must exist");
    let p5 = f5.player.as_ref().expect("tick 5 frame must contain Wilson");
    assert_eq!(
        p5.equip[0].as_ref().map(|e| e.prefab.as_str()),
        Some("lantern")
    );
    assert!(
        f5.lights
            .iter()
            .any(|l| l.guid == lg5 && l.radius > 0.0 && (l.x - p5.pos.x).hypot(l.z - p5.pos.z) < 1.0),
        "F-009: tick-5 replay must contain Wilson's exact lantern emitter {lg5:?} at Wilson's position"
    );
    // F-011: Verify representative hydrated entities appear in frame 5!
    assert!(
        f5.entities.iter().any(|e| e.prefab == "evergreen" && (e.pos.x - 16.0).abs() < 0.1),
        "F-011: hydrated evergreen must appear in streaming replay entities"
    );
    assert!(
        f5.entities.iter().any(|e| e.prefab == "rocks" && (e.pos.x - 8.0).abs() < 0.1),
        "F-011: hydrated rocks must appear in streaming replay entities"
    );
    assert!(
        f5.entities.iter().any(|e| e.prefab == "multiplayer_portal"),
        "F-011: hydrated multiplayer_portal must appear in streaming replay entities"
    );
    let fog5 = rdr5.fog_at(5).expect("fog_at(5) must decode");
    assert_eq!(
        fog5, expected_union_explorer.seeable,
        "F-011: streaming tick-5 fog bitset must equal exact restored U spawn vision union"
    );

    // F-009: Same fixture with `equip_lantern: false` MUST report `lantern_equipped == false`,
    // `lantern_light_guid == None`, empty hands slot, and NO lantern light in replay!
    let replay5_off = owned_dir.path().join("synth_steps5_lantern_off.dstreplay");
    let cfg5_off = DstSaveRunConfig {
        equip_lantern: false,
        replay_path: Some(replay5_off.clone()),
        ..cfg5_on.clone()
    };
    let sum5_off = run_dst_save_session(&cfg5_off).expect("lantern-off run must succeed");
    assert!(!sum5_off.lantern_equipped);
    assert_eq!(sum5_off.lantern_light_guid, None);
    let mut rdr5_off = ReplayReader::open(&replay5_off).unwrap();
    let f5_off = rdr5_off.frame_at(5).unwrap();
    assert!(f5_off.player.as_ref().unwrap().equip[0].is_none());
    assert!(
        !f5_off
            .lights
            .iter()
            .any(|l| l.prefab == "lantern" || l.prefab == "lanternlight"),
        "F-009: lantern-off run must not emit a lantern light"
    );

    // F-003: Snapshot with MISSING/EMPTY `session_identifier` + player file containing TWO
    // same-sized 32x32 maps from different sessions MUST import 0 fog and report both unmatched!
    let no_sid_save = owned_dir.path().join("no_sid_save");
    std::fs::write(
        &no_sid_save,
        build_synthetic_dst_save_envelope_with_portal(32, 32, None, "0.0", "0.0"),
    )
    .unwrap();
    let two_map_player = owned_dir.path().join("two_map_player");
    std::fs::write(
        &two_map_player,
        build_synthetic_user_session_with_recorded_maps(
            player_lua,
            &[("SESSION_A", &fog_blob), ("SESSION_B", &foreign_fog_blob)],
        ),
    )
    .unwrap();
    let sum_nosid = run_dst_save_session(&DstSaveRunConfig {
        save_path: no_sid_save,
        player_path: Some(two_map_player),
        steps: 0,
        equip_lantern: false,
        replay_path: None,
        ..cfg0.clone()
    })
    .expect("missing snapshot session_identifier with no-ID-evidence fallback must succeed");
    assert!(sum_nosid.player_session_loaded);
    assert!(!sum_nosid.player_session_identity_verified);
    assert_eq!(sum_nosid.recorded_maps_total, 2);
    assert_eq!(sum_nosid.recorded_maps_matched, 0);
    assert_eq!(sum_nosid.recorded_maps_unmatched, 2);
    assert_eq!(
        sum_nosid.restored_fog_tiles, 0,
        "F-003: empty snapshot session_identifier must import ZERO fog maps"
    );

    // F-011: Multi-session player file (1 matching + 1 foreign) restores ONLY matching tiles!
    let multi_map_player = owned_dir.path().join("multi_map_player");
    std::fs::write(
        &multi_map_player,
        build_synthetic_user_session_with_recorded_maps(
            player_lua,
            &[(session_id, &fog_blob), ("FOREIGN_SESSION", &foreign_fog_blob)],
        ),
    )
    .unwrap();
    let sum_multi = run_dst_save_session(&DstSaveRunConfig {
        player_path: Some(multi_map_player),
        steps: 0,
        equip_lantern: false,
        replay_path: None,
        ..cfg0.clone()
    })
    .expect("multi-session partial match must succeed");
    assert!(sum_multi.player_session_identity_verified);
    assert_eq!(sum_multi.recorded_maps_total, 2);
    assert_eq!(sum_multi.recorded_maps_matched, 1);
    assert_eq!(sum_multi.recorded_maps_unmatched, 1);
    assert_eq!(
        sum_multi.restored_fog_tiles, 7,
        "F-011: only the matching session's 7 tiles may be restored (excluding 3 foreign tiles)"
    );

    // F-011: Dimension-mismatched MapExplorer record (16x16 blob on 32x32 map) with matching SID
    // succeeds cleanly with 0 restored fog tiles.
    let mut small_fog = MapExplorer::new(16, 16);
    small_fog.reveal_tile(1, 1);
    let small_blob = small_fog.record_map().unwrap();
    let dim_mismatch_player = owned_dir.path().join("dim_mismatch_player");
    std::fs::write(
        &dim_mismatch_player,
        build_synthetic_user_session_with_recorded_map(session_id, player_lua, &small_blob),
    )
    .unwrap();
    let sum_dim = run_dst_save_session(&DstSaveRunConfig {
        player_path: Some(dim_mismatch_player),
        steps: 0,
        equip_lantern: false,
        replay_path: None,
        ..cfg0.clone()
    })
    .expect("dimension-mismatched fog blob must not panic");
    assert!(sum_dim.player_session_identity_verified);
    assert_eq!(sum_dim.recorded_maps_matched, 1);
    assert_eq!(sum_dim.restored_fog_tiles, 0);

    // F-012: Table-driven player restoration edge cases (maxhealth clamping, <=0 HP, explicit
    // ghost save, and non-Wilson source prefab).
    struct PlayerEdgeCase {
        label: &'static str,
        lua: &'static str,
        exp_prefab: &'static str,
        exp_saved_hp: Option<f32>,
        exp_ghost: bool,
        exp_hp_restored: bool,
        exp_start_hp: f32,
    }
    let player_edge_cases = [
        PlayerEdgeCase {
            label: "hp_over_max_clamps",
            lua: r#"return { prefab="wilson", x=4.0, z=4.0, data={ health={ health=250 } } }"#,
            exp_prefab: "wilson",
            exp_saved_hp: Some(250.0),
            exp_ghost: false,
            exp_hp_restored: true,
            exp_start_hp: 150.0,
        },
        PlayerEdgeCase {
            label: "hp_zero_ghost_fallback",
            lua: r#"return { prefab="wilson", x=4.0, z=4.0, data={ health={ health=0 } } }"#,
            exp_prefab: "wilson",
            exp_saved_hp: Some(0.0),
            exp_ghost: true,
            exp_hp_restored: false,
            exp_start_hp: 150.0,
        },
        PlayerEdgeCase {
            label: "hp_negative_ghost_fallback",
            lua: r#"return { prefab="wilson", x=4.0, z=4.0, data={ health={ health=-12 } } }"#,
            exp_prefab: "wilson",
            exp_saved_hp: Some(-12.0),
            exp_ghost: true,
            exp_hp_restored: false,
            exp_start_hp: 150.0,
        },
        PlayerEdgeCase {
            label: "explicit_is_ghost_fallback",
            lua: r#"return { prefab="wilson", is_ghost=true, x=4.0, z=4.0, data={ health={ health=120 } } }"#,
            exp_prefab: "wilson",
            exp_saved_hp: Some(120.0),
            exp_ghost: true,
            exp_hp_restored: false,
            exp_start_hp: 150.0,
        },
        PlayerEdgeCase {
            label: "non_wilson_prefab_wendy",
            lua: r#"return { prefab="wendy", x=4.0, z=4.0, data={ health={ health=110 } } }"#,
            exp_prefab: "wendy",
            exp_saved_hp: Some(110.0),
            exp_ghost: false,
            exp_hp_restored: true,
            exp_start_hp: 110.0,
        },
    ];
    for case in &player_edge_cases {
        let p_path = owned_dir.path().join(format!("edge_player_{}", case.label));
        std::fs::write(
            &p_path,
            build_synthetic_user_session_with_recorded_map(session_id, case.lua, &fog_blob),
        )
        .unwrap();
        let r_path = owned_dir
            .path()
            .join(format!("edge_replay_{}.dstreplay", case.label));
        let s = run_dst_save_session(&DstSaveRunConfig {
            player_path: Some(p_path),
            steps: 0,
            equip_lantern: false,
            replay_path: Some(r_path.clone()),
            ..cfg0.clone()
        })
        .unwrap_or_else(|e| panic!("F-012 ({}) failed: {e}", case.label));
        assert_eq!(s.player_prefab.as_deref(), Some(case.exp_prefab), "{}", case.label);
        assert_eq!(s.spawned_prefab, "wilson", "{}", case.label);
        assert_eq!(s.player_saved_hp, case.exp_saved_hp, "{}", case.label);
        assert_eq!(s.player_saved_is_ghost, case.exp_ghost, "{}", case.label);
        assert_eq!(s.player_hp_restored, case.exp_hp_restored, "{}", case.label);
        assert!((s.player_start_hp - case.exp_start_hp).abs() < 1e-2, "{}", case.label);
        let mut rdr = ReplayReader::open(&r_path).unwrap();
        let f = rdr.frame_at(0).unwrap();
        let p = f.player.as_ref().unwrap();
        assert_eq!(p.prefab, "wilson", "{}", case.label);
        assert!((p.hp - case.exp_start_hp).abs() < 1e-2, "{}", case.label);
    }

    // Run `--population full` and verify distant entity `(220, 220)` is NOT cropped!
    let cfg_full = DstSaveRunConfig {
        population: SavePopulationMode::Full,
        steps: 1,
        replay_path: None,
        ..cfg5_on
    };
    let sum_full = run_dst_save_session(&cfg_full).expect("load-save synthetic full must succeed");
    assert_eq!(sum_full.total_source_entities, 4);
    assert_eq!(sum_full.cropped_source_entities, 4);
    assert_eq!(sum_full.hydrated_entities, 4);
    assert_eq!(sum_full.restored_fog_tiles, 7);

    // Verify input files were never mutated.
    assert_eq!(std::fs::read(&synth_save).unwrap(), save_bytes);
    assert_eq!(std::fs::read(&synth_player).unwrap(), player_bytes);

    // F-008: Streaming replay metadata must ALSO never disclose private paths or KU_ IDs!
    // (Verified via `WorldSource::sanitized_desc()` in `dst-sim/src/simulation.rs`.)
    for forbidden in ["secret_host_user", "KU_99887766", "synth_master_save", "synth_wilson_session"] {
        assert!(
            !meta5_json.contains(forbidden),
            "F-008: streaming replay metadata leaked {forbidden:?}: {meta5_json}"
        );
    }
}

#[test]
fn test_load_save_real_overworld_and_caves_saves_end_to_end() {
    let Some(zip_path) = find_scripts_zip() else {
        skip_or_fail_live("load-save live saves check: DST scripts.zip not found");
        return;
    };
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let master_save = repo_root.join(".local/live_harness/references/saves/master/0000000012");
    let player_save = repo_root.join(".local/live_harness/references/saves/player/wilson_session");
    let caves_save = repo_root.join(".local/live_harness/references/saves/caves/0000000004");

    if !master_save.exists() || !player_save.exists() || !caves_save.exists() {
        skip_or_fail_live(
            "load-save live saves check: reference master/player/caves saves not found",
        );
        return;
    }

    // F-010: Exclusively owned RAII temporary directory (panic-safe cleanup).
    let owned_dir = OwnedTempDir::create_unique("dst_rl_load_save_live");

    // Snapshot input file contents to guarantee strictly read-only behavior.
    let master_before = std::fs::read(&master_save).unwrap();
    let player_before = std::fs::read(&player_save).unwrap();
    let caves_before = std::fs::read(&caves_save).unwrap();

    // F-004: Cross-shard mismatch (Overworld `wilson_session` supplied to Caves `0000000004`)
    // MUST fail fast with an explicit session-mismatch diagnostic!
    let cross_shard_err = run_dst_save_session(&DstSaveRunConfig {
        save_path: caves_save.clone(),
        player_path: Some(player_save.clone()),
        shard: ShardKind::Caves,
        scripts_zip: zip_path.clone(),
        data_dir: None,
        require_real_anims: require_live_tests(),
        population: SavePopulationMode::Roi,
        roi_radius: 64.0,
        steps: 0,
        seed: 768999,
        equip_lantern: false,
        replay_path: None,
    })
    .unwrap_err();
    assert!(
        matches!(cross_shard_err, RlError::InvalidArg(ref m) if m.contains("player session mismatch")),
        "F-004 cross-shard: expected player session mismatch error, got {cross_shard_err:?}"
    );

    // 1. Overworld `0000000012` + `wilson_session` (ROI r=64u, steps=10, replay)
    let master_replay = owned_dir.path().join("master_roi_10.dstreplay");
    let sum_m = run_dst_save_session(&DstSaveRunConfig {
        save_path: master_save.clone(),
        player_path: Some(player_save.clone()),
        shard: ShardKind::Surface,
        scripts_zip: zip_path.clone(),
        data_dir: None,
        require_real_anims: require_live_tests(),
        population: SavePopulationMode::Roi,
        roi_radius: 64.0,
        steps: 10,
        seed: 768999,
        equip_lantern: false,
        replay_path: Some(master_replay.clone()),
    })
    .expect("load-save Overworld 0000000012 + wilson_session must succeed");

    assert_eq!(sum_m.shard, ShardKind::Surface);
    assert_eq!((sum_m.width, sum_m.height), (426, 426));
    assert!(!sum_m.session_identifier.is_empty());
    assert!(sum_m.total_source_entities > 10_000);
    assert!(
        sum_m.cropped_source_entities > 20
            && sum_m.cropped_source_entities < sum_m.total_source_entities
    );
    assert_eq!(sum_m.hydrated_entities, sum_m.cropped_source_entities);
    assert!(sum_m.full_prefabs > 0, "Overworld ROI should hydrate real full prefabs");
    assert!(
        sum_m.lightweight_records > 0,
        "Overworld ROI should hydrate lightweight records"
    );
    assert!(sum_m.player_session_loaded);
    assert!(sum_m.player_session_identity_verified);
    assert_eq!(sum_m.player_prefab.as_deref(), Some("wilson"));
    assert_eq!(sum_m.spawned_prefab, "wilson");
    // F-012: Verify real saved 121 HP restoration!
    assert_eq!(sum_m.player_saved_hp, Some(121.0));
    assert!(!sum_m.player_saved_is_ghost);
    assert!(sum_m.player_hp_restored);
    assert!((sum_m.player_start_hp - 121.0).abs() < 1e-2);
    assert_eq!(sum_m.recorded_maps_total, 1);
    assert_eq!(sum_m.recorded_maps_matched, 1);
    assert_eq!(sum_m.recorded_maps_unmatched, 0);
    assert!(sum_m.recorded_map_inflated_bytes > 20_000);
    assert!(sum_m.seeable_tiles_end > 0);
    assert!((sum_m.player_start_pos[0] - (-49.562)).abs() < 0.05);
    assert!((sum_m.player_start_pos[2] - 45.0).abs() < 0.05);
    assert!(!sum_m.lantern_equipped);
    assert_eq!(sum_m.lantern_light_guid, None);
    assert_eq!(sum_m.ticks_run, 10);

    let mut rdr_m = ReplayReader::open(&master_replay).expect("Overworld replay must open");
    assert_eq!(rdr_m.total_ticks(), 10);
    assert_eq!(
        (rdr_m.static_world().width, rdr_m.static_world().height),
        (426, 426)
    );
    let fm10 = rdr_m.frame_at(10).expect("Overworld tick 10 frame");
    assert_eq!(fm10.tick, 10);
    assert!((fm10.player.as_ref().unwrap().hp - 121.0).abs() < 1e-2);
    assert!(!fm10.entities.is_empty());

    // 2. Overworld `0000000012` + `wilson_session` with `--steps 0` initial snapshot
    let master_replay0 = owned_dir.path().join("master_roi_0.dstreplay");
    let sum_m0 = run_dst_save_session(&DstSaveRunConfig {
        save_path: master_save.clone(),
        player_path: Some(player_save.clone()),
        shard: ShardKind::Surface,
        scripts_zip: zip_path.clone(),
        data_dir: None,
        require_real_anims: require_live_tests(),
        population: SavePopulationMode::Roi,
        roi_radius: 64.0,
        steps: 0,
        seed: 768999,
        equip_lantern: false,
        replay_path: Some(master_replay0.clone()),
    })
    .expect("load-save Overworld steps=0 must succeed");
    assert_eq!(sum_m0.ticks_run, 0);
    let mut rdr_m0 = ReplayReader::open(&master_replay0).expect("Overworld steps=0 replay");
    assert_eq!(rdr_m0.total_ticks(), 1);
    let fm0 = rdr_m0.frame_at(0).unwrap();
    assert_eq!(fm0.tick, 0);
    assert!((fm0.player.as_ref().unwrap().hp - 121.0).abs() < 1e-2);

    // 3. Caves `0000000004` (ROI r=64u, steps=10, --equip-lantern, replay)
    let caves_replay = owned_dir.path().join("caves_roi_10.dstreplay");
    let sum_c = run_dst_save_session(&DstSaveRunConfig {
        save_path: caves_save.clone(),
        player_path: None,
        shard: ShardKind::Caves,
        scripts_zip: zip_path.clone(),
        data_dir: None,
        require_real_anims: require_live_tests(),
        population: SavePopulationMode::Roi,
        roi_radius: 64.0,
        steps: 10,
        seed: 768999,
        equip_lantern: true,
        replay_path: Some(caves_replay.clone()),
    })
    .expect("load-save Caves 0000000004 must succeed");

    assert_eq!(sum_c.shard, ShardKind::Caves);
    assert_eq!((sum_c.width, sum_c.height), (425, 425));
    assert!(sum_c.total_source_entities > 5_000);
    assert!(
        sum_c.hydrated_entities > 0 && sum_c.hydrated_entities < sum_c.total_source_entities
    );
    assert!(sum_c.lantern_equipped);
    let lg_c = sum_c
        .lantern_light_guid
        .expect("F-009: Caves --equip-lantern must report observed lantern light emitter GUID");
    assert!(
        (sum_c.player_end_hp - sum_c.player_start_hp).abs() < 1e-3,
        "equipped lit lantern must keep Wilson safe in Caves: hp {} -> {}",
        sum_c.player_start_hp,
        sum_c.player_end_hp
    );
    assert_eq!(sum_c.ticks_run, 10);

    let mut rdr_c = ReplayReader::open(&caves_replay).expect("Caves replay must open");
    assert_eq!(rdr_c.total_ticks(), 10);
    assert_eq!(
        (rdr_c.static_world().width, rdr_c.static_world().height),
        (425, 425)
    );
    let fc10 = rdr_c.frame_at(10).expect("Caves tick 10 frame");
    assert_eq!(fc10.tick, 10);
    let pc10 = fc10.player.as_ref().expect("Caves tick 10 player");
    assert_eq!(
        pc10.equip[0].as_ref().map(|e| e.prefab.as_str()),
        Some("lantern")
    );
    assert!(
        fc10.lights
            .iter()
            .any(|l| l.guid == lg_c && l.radius > 0.0 && (l.x - pc10.pos.x).hypot(l.z - pc10.pos.z) < 1.0),
        "F-009: Caves replay must contain Wilson's exact lantern light emitter {lg_c:?} at Wilson's position"
    );

    // 4. Verify real reference save files were strictly read-only (0 bytes mutated).
    assert_eq!(std::fs::read(&master_save).unwrap(), master_before);
    assert_eq!(std::fs::read(&player_save).unwrap(), player_before);
    assert_eq!(std::fs::read(&caves_save).unwrap(), caves_before);
}
