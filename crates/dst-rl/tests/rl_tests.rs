use std::io::{Read, Write};
use std::mem::MaybeUninit;
use std::net::TcpListener;
use std::path::PathBuf;
use std::thread;

use dst_core::{Guid, Vec3, PLAYER_REVEAL_RADIUS};
use dst_replay::ReplayReader;
use dst_rl::{
    clamp_click_to_range, combat_verb, compute_geodesic_tiles, create_isolated_client_lua,
    dst_pool_create, dst_pool_destroy, dst_pool_mask_ptr, dst_pool_move_mask_ptr, dst_pool_obs_dim,
    dst_pool_obs_ptr, dst_pool_reset, dst_pool_step, extract_frontiers_from_explorer,
    extract_zero_cheat_view, is_loopback_http_url, parse_map_predict_response, run_ag_sim_trial,
    run_combat_sim_trial, run_dst_save_session, run_mapunet_sim_trial,
    spawn_ag_sim_world_with_options, spawn_combat_sim_world_with_options,
    spawn_mapunet_sim_world_with_options, translate_ag_action, translate_combat_action,
    try_translate_ag_action, try_translate_combat_action, AgLuaPolicy, AgV2ObsTracker,
    ClientEntitySnap, ClientHazardSnap, ClientLootSnap, ClientPlayerSnap, ClientRpc,
    CombatLuaPolicy, CombatV2ObsTracker, DstSaveRunConfig, HeuristicFrontierOracle,
    HttpMapUNetOracle, LatencyConfig, LocalObstacle, LuaMobileUNetOracle, MapOracle,
    MapPredictRequest, MapPredictResponse, ObsDelayRing, PoolMode, RankedFrontier, RlError,
    RpcDelayQueue, SavePopulationMode, SimPool, SimPoolConfig, TargetPrediction, VisitedBranch,
    ZeroCheatView, AG_V2_MOVE_ACTIONS, AG_V2_OBS_DIM, AG_V2_VERB_ACTIONS,
    COMBAT_V2_MOVE_ACTIONS, COMBAT_V2_OBS_DIM, COMBAT_V2_VERB_ACTIONS, MAX_CLICK_RANGE,
    MAX_POOL_ENVS,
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

fn sibling_dst_mcp_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("dst-mcp")
}

// =========================================================================
// 1. ZeroCheatView: Fog Gating, Darkness Vision, Clearance & Encoders
// =========================================================================

#[test]
fn test_zero_cheat_fog_gating_and_darkness_filtering() {
    let map = WorldMap::new(32, 32, world_tiles::GRASS);
    let roads = RoadManager::new();
    let creep = GroundCreep::new(32, 32);
    let mut lights = LightWorld::new_dark();
    lights.upsert_emitter(LightEmitter {
        guid: Guid(1),
        enabled: true,
        pos: Vec3::ZERO,
        radius: 3.0,
        intensity: 0.75,
        falloff: 0.5,
        colour: [1.0, 1.0, 1.0],
        disable_on_scene_removal: true,
    });

    // Reveal ONLY around (0, 0) with radius 12u (3 tiles).
    let mut explorer = MapExplorer::new(32, 32);
    explorer.reveal_area(&map, Vec3::ZERO, 12.0);
    let pois = vec![
        (Vec3::new(4.0, 0.0, 0.0), "pighouse"),  // revealed
        (Vec3::new(40.0, 0.0, 0.0), "pigking"),  // unrevealed fog -> MUST NOT leak!
    ];
    let (rev_tiles, wit_pois) =
        ZeroCheatView::collect_fog_gated_map_state(&map, &roads, &explorer, &pois);
    assert!(!rev_tiles.is_empty());
    assert!(rev_tiles
        .iter()
        .all(|t| explorer.is_tile_seeable(t.tx as i32, t.ty as i32)));
    assert_eq!(wit_pois.len(), 1, "unrevealed pigking must be strictly withheld");
    assert_eq!(wit_pois[0].prefab, "pighouse");

    // Refresh world sensors in darkness: mob at x=4 is lit (can_see=true), mob at x=25 is in dark (can_see=false),
    // loot at x=25 in dark is filtered out completely, mob at x=40 (>34u) is dropped.
    let mut view = ZeroCheatView::default();
    view.mobs.push(ClientEntitySnap {
        guid: Guid(10),
        prefab: "spider".to_string(),
        x: 4.0,
        y: 0.0,
        z: 0.0,
        vx: 0.0,
        vz: 0.0,
        rot_rad: 0.0,
        phys_radius: 0.5,
        anim: "idle".to_string(),
        anim_frame: 0,
        tags: vec!["hostile".to_string()],
        light_radius: 0.0,
        is_hostile: true,
        is_targeting_player: true,
        is_attacking: false,
        is_burning: false,
        is_sleeping: false,
        is_dead: false,
        can_see: false,
        can_attack: false,
    });
    view.mobs.push(ClientEntitySnap {
        guid: Guid(11),
        prefab: "spider_warrior".to_string(),
        x: 25.0,
        y: 0.0,
        z: 0.0,
        vx: 0.0,
        vz: 0.0,
        rot_rad: 0.0,
        phys_radius: 0.5,
        anim: "idle".to_string(),
        anim_frame: 0,
        tags: vec!["hostile".to_string()],
        light_radius: 0.0,
        is_hostile: true,
        is_targeting_player: false,
        is_attacking: false,
        is_burning: false,
        is_sleeping: false,
        is_dead: false,
        can_see: true,
        can_attack: true,
    });
    view.mobs.push(ClientEntitySnap {
        guid: Guid(12),
        prefab: "beefalo".to_string(),
        x: 40.0,
        y: 0.0,
        z: 0.0,
        vx: 0.0,
        vz: 0.0,
        rot_rad: 0.0,
        phys_radius: 0.75,
        anim: "idle".to_string(),
        anim_frame: 0,
        tags: vec![],
        light_radius: 0.0,
        is_hostile: false,
        is_targeting_player: false,
        is_attacking: false,
        is_burning: false,
        is_sleeping: false,
        is_dead: false,
        can_see: true,
        can_attack: true,
    });
    view.loot.push(ClientLootSnap {
        guid: Guid(20),
        prefab: "pigskin".to_string(),
        x: 25.0,
        y: 0.0,
        z: 0.0,
        stack_size: 1,
        can_see: true,
    });

    let obstacles = [LocalObstacle {
        x: 3.0,
        z: 0.0,
        radius: 1.0,
    }];
    view.refresh_world_sensors(ShardKind::Caves, &map, &roads, &creep, &lights, &obstacles);

    // Ray 0 (+X) must hit obstacle at x=3.0, r=1.0 -> clearance ~ 1.5u.
    assert!(view.clr16[0] <= 2.0, "expected +X clearance blocked by obstacle, got {}", view.clr16[0]);
    assert!((view.clr16[8] - 12.0).abs() < 1e-4, "expected -X clearance open");
    // F-006: BOTH the out-of-range 40u beefalo AND the unlit 25u spider_warrior must be dropped!
    assert_eq!(view.mobs.len(), 1, "only lit in-range mob may remain in actor projection");
    assert_eq!(view.mobs[0].guid, Guid(10));
    assert!(view.mobs[0].can_see && view.mobs[0].can_attack);
    assert!(view.loot.is_empty(), "unlit dark loot must be withheld");

    // Verify fast combat_v2 & ag_v2 encoders produce finite values and valid legality masks.
    let mut obs_c = [0.0f32; COMBAT_V2_OBS_DIM];
    let mut mm_c = [0u8; COMBAT_V2_MOVE_ACTIONS];
    let mut vm_c = [0u8; COMBAT_V2_VERB_ACTIONS];
    view.encode_combat_v2(&mut obs_c, &mut mm_c, &mut vm_c);
    assert!(obs_c.iter().all(|v| v.is_finite()));
    assert_eq!(mm_c[0], 1);
    assert_eq!(vm_c[0], 1);
    assert_eq!(vm_c[20], 1, "lit mob slot 0 must be attackable");
    assert_eq!(vm_c[21], 0, "no second mob slot should be attackable");
    // Slot 1 (offset 85 + 33 = 118..151) MUST be completely zeroed!
    assert!(obs_c[118..151].iter().all(|&v| v == 0.0));

    let mut obs_a = [0.0f32; AG_V2_OBS_DIM];
    let mut mm_a = [0u8; AG_V2_MOVE_ACTIONS];
    let mut vm_a = [0u8; AG_V2_VERB_ACTIONS];
    view.encode_ag_v2(&mut obs_a, &mut mm_a, &mut vm_a);
    assert!(obs_a.iter().all(|v| v.is_finite()));
    assert_eq!(mm_a[0], 1);
    assert_eq!(vm_a[0], 1);
}

// =========================================================================
// 2. Lag-Comp-OFF FIFO Latency Queue & DST ClientRpc Translator
// =========================================================================

#[test]
fn test_lag_comp_off_fifo_queue_obs_ring_and_rpc_translation() {
    // Zero-latency mode delivers immediately on the enqueue tick.
    let mut q0 = RpcDelayQueue::new(LatencyConfig::headless_zero(), 7);
    assert_eq!(q0.enqueue(10, ClientRpc::StopWalking), 10);
    let mut due = Vec::new();
    q0.drain_due(10, &mut due);
    assert_eq!(due.len(), 1);
    assert_eq!(due[0].rpc, ClientRpc::StopWalking);

    // High-jitter Lag-Comp-OFF queue MUST preserve strict monotonic FIFO delivery!
    let cfg = LatencyConfig {
        rtt_mean_ms: 180.0,
        rtt_jitter_ms: 60.0,
        obs_delay_ticks: 3,
    };
    let mut q = RpcDelayQueue::new(cfg, 12345);
    let mut prev_deliver = 0u64;
    for t in 0..100u64 {
        let d = q.enqueue(t, ClientRpc::DirectWalking { dx: 1.0, dz: 0.0 });
        assert!(
            d >= prev_deliver,
            "FIFO violation at tick {t}: deliver {d} < prev {prev_deliver}"
        );
        assert!(d >= t);
        prev_deliver = d;
    }

    // Drain monotonically and verify order & exact count.
    let mut drained = Vec::new();
    for t in 0..=(prev_deliver + 5) {
        q.drain_due(t, &mut drained);
    }
    assert_eq!(drained.len(), 100);
    for w in drained.windows(2) {
        assert!(w[0].enqueued_tick < w[1].enqueued_tick);
        assert!(w[0].deliver_tick <= w[1].deliver_tick);
    }

    // ObsDelayRing delays observations by exact `obs_delay_ticks`.
    let mut ring = ObsDelayRing::new(3);
    assert_eq!(ring.push_and_read(10), 10);
    assert_eq!(ring.push_and_read(20), 10);
    assert_eq!(ring.push_and_read(30), 10);
    assert_eq!(ring.push_and_read(40), 10);
    assert_eq!(ring.push_and_read(50), 20);

    // Click clamping respects DST's 64.0u IsPointInRange limit.
    let (cx, cz) = clamp_click_to_range(0.0, 0.0, 200.0, 0.0);
    assert!(cx <= MAX_CLICK_RANGE && cz == 0.0);

    // Combat & AG action translators emit real DST RPCs.
    let mut view = ZeroCheatView::default();
    view.player.craft.torch = true;
    view.mobs.push(ClientEntitySnap {
        guid: Guid(77),
        prefab: "spider".to_string(),
        x: 5.0,
        y: 0.0,
        z: 0.0,
        vx: 0.0,
        vz: 0.0,
        rot_rad: 0.0,
        phys_radius: 0.5,
        anim: "idle".to_string(),
        anim_frame: 0,
        tags: vec!["hostile".to_string()],
        light_radius: 0.0,
        is_hostile: true,
        is_targeting_player: true,
        is_attacking: false,
        is_burning: false,
        is_sleeping: false,
        is_dead: false,
        can_see: true,
        can_attack: true,
    });
    let c_rpcs = translate_combat_action(1, 20, &view).unwrap();
    assert_eq!(c_rpcs.len(), 2);
    assert_eq!(c_rpcs[0].rpc_name(), "DirectWalking");
    assert_eq!(c_rpcs[1].rpc_name(), "LeftClick");

    let ag_rpcs = translate_ag_action(0, 12, &view).unwrap();
    assert_eq!(ag_rpcs.len(), 2);
    assert_eq!(ag_rpcs[0].rpc_name(), "StopWalking");
    assert_eq!(
        ag_rpcs[1],
        ClientRpc::MakeRecipeFromMenu {
            recipe: "torch".to_string()
        }
    );
}

// =========================================================================
// 3. MapOracle: Loopback Guard, Mock HTTP, Frontier Extractor & Geodesic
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

    // Frontier extraction + road-weighted geodesic Dijkstra on revealed tiles.
    let map = WorldMap::new(32, 32, world_tiles::GRASS);
    let mut roads = RoadManager::new();
    roads.load_polylines(&[RoadPolyline {
        weight: 3,
        control_points: vec![(-20.0, 0.0), (0.0, 0.0), (20.0, 0.0)],
    }]);
    let mut explorer = MapExplorer::new(32, 32);
    explorer.reveal_area(&map, Vec3::ZERO, 20.0);

    let frontiers = extract_frontiers_from_explorer(&map, &explorer, 32);
    assert!(!frontiers.is_empty(), "expected boundary frontiers around revealed circle");

    let geo = compute_geodesic_tiles(&map, &roads, &explorer, Vec3::ZERO);
    let (tx_road, ty_road) = map.point_to_tile_xy(12.0, 0.0);
    let (tx_grass, ty_grass) = map.point_to_tile_xy(0.0, 12.0);
    let (tx_fog, ty_fog) = map.point_to_tile_xy(48.0, 48.0);
    let d_road = geo[map.tile_index(tx_road, ty_road).unwrap()];
    let d_grass = geo[map.tile_index(tx_grass, ty_grass).unwrap()];
    let d_fog = geo[map.tile_index(tx_fog, ty_fog).unwrap()];
    assert!(d_road < d_grass, "road geodesic ({d_road}) must be faster than grass ({d_grass})");
    assert!(d_fog.is_infinite(), "unrevealed fog tile must remain unreachable");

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

    // Heuristic fallback oracle ranks frontiers cleanly.
    let mut heur = HeuristicFrontierOracle;
    let h_resp = heur.predict(&req).unwrap();
    assert_eq!(h_resp.taxonomy_hash, TAXONOMY_HASH);
    assert!(!h_resp.predictions["poi_pigking"].ranked_frontiers.is_empty());

    // Verify wire JSON response parser unconditionally (even in socket-restricted sandboxes).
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

    // Local loopback mock HTTP server verifying HttpMapUNetOracle /health & /predict wire contract!
    // In strict network-isolated sandboxes where loopback connect returns EPERM, skip only the socket step.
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

// =========================================================================
// 4. Multi-Threaded SimPool & Flat C-ABI Verification
// =========================================================================

#[test]
fn test_sim_pool_and_c_abi_lifecycle() {
    let mut pool = SimPool::new(SimPoolConfig {
        num_envs: 4,
        mode: PoolMode::CombatV2,
        base_seed: 100,
        ticks_per_step: 2,
        max_episode_steps: 20,
        latency: LatencyConfig::headless_zero(),
    })
    .unwrap();

    assert_eq!(pool.obs_dim(), COMBAT_V2_OBS_DIM);
    assert_eq!(pool.obs_buffer().len(), 4 * COMBAT_V2_OBS_DIM);
    let moves = [1u8, 2, 3, 4];
    let verbs = [0u8, 0, 0, 0];
    let mut rews = [0.0f32; 4];
    let mut dones = [0u8; 4];
    pool.step(&moves, &verbs, &mut rews, &mut dones).unwrap();
    assert!(pool.env_view(0).unwrap().player.x > 0.0);

    // Partial reset env 0 only.
    pool.reset(Some(&[1, 0, 0, 0]), Some(&[999, 0, 0, 0])).unwrap();
    assert_eq!(pool.env_view(0).unwrap().player.x, 0.0);
    assert!(pool.env_view(1).unwrap().player.x != 0.0 || pool.env_view(1).unwrap().player.z != 0.0);

    // Flat C-ABI end-to-end verification (AG mode):
    unsafe {
        let h = dst_pool_create(2, 1, 777);
        assert!(!h.is_null());
        assert_eq!(dst_pool_obs_dim(h), AG_V2_OBS_DIM as u32);
        assert!(!dst_pool_obs_ptr(h).is_null());
        assert!(!dst_pool_mask_ptr(h).is_null());
        assert!(!dst_pool_move_mask_ptr(h).is_null());
        assert_eq!(dst_pool_reset(h, std::ptr::null(), std::ptr::null()), 0);
        let m = [1u8, 5];
        let v = [0u8, 0];
        let mut r = [0.0f32; 2];
        let mut d = [0u8; 2];
        assert_eq!(
            dst_pool_step(h, m.as_ptr(), v.as_ptr(), r.as_mut_ptr(), d.as_mut_ptr()),
            0
        );
        let first_obs = *dst_pool_obs_ptr(h);
        assert!(first_obs.is_finite() && first_obs > 0.0);
        dst_pool_destroy(h);
    }
}

// =========================================================================
// 5. Unmodified `dst-mcp` Lua Policies & MobileUNet-64 Live Forward Tests
//    (Auto-skip cleanly if sibling `dst-mcp` is absent)
// =========================================================================

#[test]
fn test_unmodified_dst_mcp_combat_lua_runtime_surface_and_caves_when_present() {
    let dir = sibling_dst_mcp_root().join("mod/scripts/dst_mcp");
    let rt = dir.join("combat_lua_runtime.lua");
    let wt_surf = dir.join("combat_surface_weights.lua");
    let wt_caves = dir.join("combat_caves_weights.lua");
    if !rt.is_file() || !wt_surf.is_file() || !wt_caves.is_file() {
        skip_or_fail_live("unmodified combat_lua_runtime.lua test (sibling scripts not present)");
        return;
    }

    let mut view = ZeroCheatView {
        player: ClientPlayerSnap {
            x: 0.0,
            z: 0.0,
            hands: Some("axe".to_string()),
            head: Some("footballhat".to_string()),
            head_pct: 1.0,
            body: Some("armorwood".to_string()),
            body_pct: 1.0,
            ..Default::default()
        },
        clr16: [12.0; 16],
        ..Default::default()
    };
    view.mobs.push(ClientEntitySnap {
        guid: Guid(201),
        prefab: "spider".to_string(),
        x: 4.5,
        y: 0.0,
        z: 1.0,
        vx: -1.5,
        vz: 0.0,
        rot_rad: std::f32::consts::PI,
        phys_radius: 0.5,
        anim: "run_loop".to_string(),
        anim_frame: 3,
        tags: vec!["hostile".to_string(), "monster".to_string()],
        light_radius: 0.0,
        is_hostile: true,
        is_targeting_player: true,
        is_attacking: false,
        is_burning: false,
        is_sleeping: false,
        is_dead: false,
        can_see: true,
        can_attack: true,
    });

    for (label, wt_path) in [("surface", &wt_surf), ("caves", &wt_caves)] {
        let policy = CombatLuaPolicy::load(&rt, wt_path).unwrap();
        assert_eq!(policy.info().schema_version, "combat_v2");
        assert_eq!(policy.info().schema_hash, "0xa80246017155474f");
        policy.reset().unwrap();
        for step in 0..5 {
            view.world.sim_t = (step as f32) * (2.0 / 30.0);
            view.world.tick = (step as u64) * 2;
            let dec = policy.step_frame(&view, &[]).unwrap();
            assert!(dec.active);
            assert!((dec.move_dir as usize) < COMBAT_V2_MOVE_ACTIONS);
            assert!((dec.verb as usize) < COMBAT_V2_VERB_ACTIONS);
            if step == 0 {
                println!(
                    "combat_lua_runtime [{label}]: step1 move={} verb={} ({}) lat={:.3}ms",
                    dec.move_dir, dec.verb, dec.verb_name, dec.latency_ms
                );
            }
        }
    }
}

#[test]
fn test_unmodified_dst_mcp_ag_lua_runtime_when_present() {
    let dir = sibling_dst_mcp_root().join("mod/scripts/dst_mcp");
    let rt = dir.join("ag_lua_runtime.lua");
    let wt = dir.join("ag_lua_weights.lua");
    if !rt.is_file() || !wt.is_file() {
        skip_or_fail_live("unmodified ag_lua_runtime.lua test (sibling scripts not present)");
        return;
    }

    let policy = AgLuaPolicy::load(&rt, &wt).unwrap();
    assert_eq!(policy.info().schema_version, "ag_v2");
    assert_eq!(policy.info().schema_hash, "0x14506574103c945d");
    policy.reset().unwrap();

    let mut view = ZeroCheatView::default();
    view.world.is_caves = true;
    view.world.shard = "caves".to_string();
    view.player.hands = Some("hambat".to_string());
    view.player.head = Some("footballhat".to_string());
    view.player.head_pct = 1.0;
    view.player.inv.hambat_pct = 0.95;
    view.player.inv.lantern_pct = 0.85;
    view.player.inv.has_lantern_carried = true;
    view.clr16 = [12.0; 16];
    view.clr8 = [12.0; 8];
    view.mobs.push(ClientEntitySnap {
        guid: Guid(301),
        prefab: "minotaur".to_string(),
        x: 9.0,
        y: 0.0,
        z: 0.0,
        vx: -5.0,
        vz: 0.0,
        rot_rad: std::f32::consts::PI,
        phys_radius: 1.75,
        anim: "walk_loop".to_string(),
        anim_frame: 2,
        tags: vec!["epic".to_string(), "hostile".to_string()],
        light_radius: 0.0,
        is_hostile: true,
        is_targeting_player: true,
        is_attacking: false,
        is_burning: false,
        is_sleeping: false,
        is_dead: false,
        can_see: true,
        can_attack: true,
    });
    view.hazards.push(ClientHazardSnap {
        guid: Guid(302),
        prefab: "lantern".to_string(),
        x: -2.0,
        y: 0.0,
        z: 0.0,
        vx: 0.0,
        vz: 0.0,
        radius: 5.5,
        is_damaging: false,
        is_light_source: true,
        is_active_or_landed: true,
        is_interactable: true,
        is_destructible: false,
        can_see: true,
    });

    assert!(!AgLuaPolicy::check_overlap_threat(&view));
    for step in 0..5 {
        view.world.sim_t = (step as f32) * (2.0 / 30.0);
        let dec = policy.step_frame(&view, &[]).unwrap();
        assert!(dec.active);
        assert!((dec.move_dir as usize) < AG_V2_MOVE_ACTIONS);
        assert!((dec.verb as usize) < AG_V2_VERB_ACTIONS);
        if step == 0 {
            println!(
                "ag_lua_runtime: step1 move={} verb={} ({}) lat={:.3}ms",
                dec.move_dir, dec.verb, dec.verb_name, dec.latency_ms
            );
        }
    }

    // Verify overlap threat guard triggers on rook_nightmare <= 14u.
    view.mobs.push(ClientEntitySnap {
        guid: Guid(303),
        prefab: "rook_nightmare".to_string(),
        x: 10.0,
        y: 0.0,
        z: 0.0,
        vx: 0.0,
        vz: 0.0,
        rot_rad: 0.0,
        phys_radius: 1.5,
        anim: "idle".to_string(),
        anim_frame: 0,
        tags: vec!["hostile".to_string()],
        light_radius: 0.0,
        is_hostile: true,
        is_targeting_player: true,
        is_attacking: false,
        is_burning: false,
        is_sleeping: false,
        is_dead: false,
        can_see: true,
        can_attack: true,
    });
    assert!(AgLuaPolicy::check_overlap_threat(&view));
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
    assert!(!pk.peaks.is_empty(), "expected MobileUNet-64 peaks");
    assert!(!pk.ranked_frontiers.is_empty(), "expected ranked frontiers");
    println!(
        "LuaMobileUNet-64 [surface]: revealed={} peaks={} frontiers={} max_p={:.3} lat={:.1}ms",
        resp.revealed_tiles,
        pk.peaks.len(),
        pk.ranked_frontiers.len(),
        pk.max_fog_prob,
        resp.latency_ms
    );
}

// =========================================================================
// 6. Gate T6: End-to-End Real `dst_sim::Simulation` Combat, AG & MapUNet Trials
// =========================================================================

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn find_scripts_zip() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("DST_SCRIPTS_ZIP") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    let root = repo_root();
    [
        root.join(".local/scripts.zip"),
        sibling_dst_mcp_root().join(".local/scripts.zip"),
    ]
    .into_iter()
    .find(|cand| cand.is_file())
}

#[test]
fn test_gate_t6_real_sim_combat_lua_runtime_end_to_end() {
    let Some(zip_path) = find_scripts_zip() else {
        skip_or_fail_live("Gate T6 combat: scripts.zip not found locally");
        return;
    };
    let mod_dir = sibling_dst_mcp_root().join("mod/scripts/dst_mcp");
    let rt = mod_dir.join("combat_lua_runtime.lua");
    let wt = mod_dir.join("combat_surface_weights.lua");
    if !rt.is_file() || !wt.is_file() {
        skip_or_fail_live("Gate T6 combat: sibling combat_lua_runtime.lua/weights not present");
        return;
    }

    let replay_out = repo_root().join(".local/replays/rl_t6_combat_surface.dstreplay");
    let policy = CombatLuaPolicy::load(&rt, &wt).unwrap();
    let (mut sim, pg) = spawn_combat_sim_world_with_options(
        &zip_path,
        None,
        require_live_tests(),
        768999,
        Some(replay_out.clone()),
    )
    .unwrap();

    // Verify zero-cheat view sees the spider in daylight and does NOT expose mob HP/cooldowns.
    let v0 = extract_zero_cheat_view(&sim, pg).unwrap();
    assert_eq!(v0.player.hands.as_deref(), Some("axe"));
    assert_eq!(v0.player.body.as_deref(), Some("armorwood"));
    assert_eq!(v0.player.head.as_deref(), Some("footballhat"));
    assert_eq!(v0.mobs.len(), 1);
    assert_eq!(v0.mobs[0].prefab, "spider");
    assert!(v0.mobs[0].can_see);
    let frame_json = v0.to_combat_frame_json(&[]);
    let mob_obj = frame_json["mobs"][0].as_object().unwrap();
    assert!(!mob_obj.contains_key("hp"));
    assert!(!mob_obj.contains_key("cooldown"));
    assert!(!mob_obj.contains_key("sg_state"));

    let sum = run_combat_sim_trial(
        &mut sim,
        pg,
        &policy,
        LatencyConfig::live_lag_comp_off(),
        768999,
        60,
        2,
    )
    .unwrap();
    println!(
        "Gate T6 Combat [dst-sim + LagCompOFF 85ms]: steps={} ticks={} rpcs={}/{} hp={:.1}->{:.1} pos=({:.2},{:.2}) mean_policy={:.2}ms",
        sum.steps_run,
        sum.ticks_run,
        sum.rpcs_delivered,
        sum.rpcs_enqueued,
        sum.player_start_hp,
        sum.player_end_hp,
        sum.player_end_pos[0],
        sum.player_end_pos[1],
        sum.mean_policy_ms
    );
    assert_eq!(sum.steps_run, 60);
    assert_eq!(sum.ticks_run, 120);
    assert!(sum.rpcs_enqueued > 0);
    assert!(sum.rpcs_delivered > 0);
    let moved = (sum.player_end_pos[0] - sum.player_start_pos[0])
        .hypot(sum.player_end_pos[1] - sum.player_start_pos[1]);
    assert!(moved > 0.5, "Wilson should move under real locomotor, moved={moved:.3}u");

    // Verify exported `.dstreplay` opens cleanly via ReplayReader!
    let mut reader = ReplayReader::open(&replay_out).unwrap();
    assert_eq!(reader.total_ticks(), 120);
    let (_t0, t1) = reader.tick_range().unwrap();
    let f_end = reader.frame_at(t1).unwrap();
    assert!(f_end.player.is_some());
}

#[test]
fn test_gate_t6_real_sim_ag_lua_runtime_end_to_end() {
    let Some(zip_path) = find_scripts_zip() else {
        skip_or_fail_live("Gate T6 AG: scripts.zip not found locally");
        return;
    };
    let mod_dir = sibling_dst_mcp_root().join("mod/scripts/dst_mcp");
    let rt = mod_dir.join("ag_lua_runtime.lua");
    let wt = mod_dir.join("ag_lua_weights.lua");
    if !rt.is_file() || !wt.is_file() {
        skip_or_fail_live("Gate T6 AG: sibling ag_lua_runtime.lua/weights not present");
        return;
    }

    let replay_out = repo_root().join(".local/replays/rl_t6_ag_caves.dstreplay");
    let policy = AgLuaPolicy::load(&rt, &wt).unwrap();
    let (mut sim, pg) = spawn_ag_sim_world_with_options(
        &zip_path,
        None,
        require_live_tests(),
        768999,
        Some(replay_out.clone()),
    )
    .unwrap();

    // Advance 1 tick so ground lantern light syncs into LightWorld.
    sim.step_tick().unwrap();
    let v0 = extract_zero_cheat_view(&sim, pg).unwrap();
    assert!(v0.world.is_caves);
    assert_eq!(v0.player.hands.as_deref(), Some("hambat"));
    assert_eq!(v0.player.head.as_deref(), Some("footballhat"));
    assert!(v0.player.in_light, "ground lantern must illuminate Wilson in Caves");
    assert!(
        v0.mobs.iter().any(|m| m.prefab == "minotaur"),
        "expected visible minotaur in AG Caves arena"
    );
    assert!(
        !v0.pillars.is_empty(),
        "expected visible pillar_ruins in AG Caves arena"
    );

    let sum = run_ag_sim_trial(
        &mut sim,
        pg,
        &policy,
        LatencyConfig::live_lag_comp_off(),
        768999,
        60,
        2,
    )
    .unwrap();
    println!(
        "Gate T6 AG [dst-sim + LagCompOFF 85ms]: steps={} ticks={} rpcs={}/{} hp={:.1}->{:.1} pos=({:.2},{:.2}) mean_policy={:.2}ms",
        sum.steps_run,
        sum.ticks_run,
        sum.rpcs_delivered,
        sum.rpcs_enqueued,
        sum.player_start_hp,
        sum.player_end_hp,
        sum.player_end_pos[0],
        sum.player_end_pos[1],
        sum.mean_policy_ms
    );
    assert!(sum.steps_run > 0);
    assert!(sum.rpcs_delivered > 0);

    let mut reader = ReplayReader::open(&replay_out).unwrap();
    assert!(reader.total_ticks() >= sum.ticks_run as u32);
    let (t0, _t1) = reader.tick_range().unwrap();
    let f0 = reader.frame_at(t0).unwrap();
    assert!(f0.player.is_some());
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

    let replay_out = repo_root().join(".local/replays/rl_t6_mapunet_surface.dstreplay");
    let (mut sim, pg) = spawn_mapunet_sim_world_with_options(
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
        &mut sim,
        pg,
        &mut oracle,
        "poi_pigking",
        LatencyConfig::live_lag_comp_off(),
        42,
        20,
        6,
        10,
    )
    .unwrap();
    println!(
        "Gate T6 MapUNet [dst-sim + MobileUNet-64 + LagCompOFF 85ms]: queries={} revealed={}->{} travel={:.2}u top_frontier={:?}",
        sum.oracle_queries,
        sum.revealed_tiles_start,
        sum.revealed_tiles_end,
        sum.travel_distance_u,
        sum.last_top_frontier
    );
    assert_eq!(sum.oracle_queries, 2);
    assert!(
        sum.revealed_tiles_end > sum.revealed_tiles_start,
        "walking along ranked frontier must grow fog-gated revealed tiles ({} -> {})",
        sum.revealed_tiles_start,
        sum.revealed_tiles_end
    );
    assert!(
        sum.travel_distance_u > 8.0,
        "Wilson should walk >8u via real locomotor, walked {:.2}u",
        sum.travel_distance_u
    );

    let mut reader = ReplayReader::open(&replay_out).unwrap();
    assert_eq!(reader.total_ticks(), sum.ticks_run as u32);
    let (_t0, t1) = reader.tick_range().unwrap();
    let f_end = reader.frame_at(t1).unwrap();
    assert!(f_end.player.is_some());
}

// =========================================================================
// 7. Round 1 Codex Regression Suite (F-002, F-004..F-014, F-041..F-044, #61)
// =========================================================================

#[test]
fn test_f002_f044_loopback_url_and_oracle_response_validation() {
    for ok_url in [
        "http://127.0.0.1:8768",
        "http://127.0.0.2:8768",
        "http://localhost:8768",
        "http://[::1]:8768",
        "http://127.0.0.1:8768/predict",
    ] {
        assert!(
            is_loopback_http_url(ok_url),
            "expected loopback URL to be accepted: {ok_url}"
        );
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
        assert!(
            !is_loopback_http_url(bad_url),
            "forbidden URL must be rejected: {bad_url}"
        );
        assert!(
            matches!(
                HttpMapUNetOracle::new(bad_url, 2),
                Err(RlError::NonLoopbackEndpoint(_))
            ),
            "HttpMapUNetOracle::new must reject {bad_url}"
        );
    }

    // F-044: Missing/mismatched taxonomy_hash, shard, empty predictions, and f32 overflow rejected.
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
fn test_f004_f005_real_sim_hidden_entities_remote_pois_and_replica_target_only() {
    let Some(zip_path) = find_scripts_zip() else {
        skip_or_fail_live("F-004/F-005 real-sim test: scripts.zip not found locally");
        return;
    };

    let (mut sim, pg) =
        spawn_combat_sim_world_with_options(&zip_path, None, require_live_tests(), 768999, None)
            .unwrap();
    sim.step_tick().unwrap();

    // Baseline: spider at (7, 0.5) is visible and targeting Wilson via replica.combat.
    let v0 = extract_zero_cheat_view(&sim, pg).unwrap();
    assert_eq!(v0.mobs.len(), 1);
    assert_eq!(v0.mobs[0].prefab, "spider");
    assert!(
        v0.mobs[0].is_targeting_player,
        "expected replica.combat:GetTarget() to replicate spider target"
    );

    // F-004: Entity:Hide() MUST exclude the spider from BOTH mobs AND witnessed_pois!
    sim.host()
        .lua()
        .load(
            r#"
            for _, e in pairs(Ents) do
                if e.prefab == "spider" then e.entity:Hide() end
            end
            "#,
        )
        .exec()
        .unwrap();
    let v_hidden = extract_zero_cheat_view(&sim, pg).unwrap();
    assert!(
        v_hidden.mobs.is_empty(),
        "F-004: Entity:Hide() spider must not leak into mobs"
    );
    assert!(
        !v_hidden.witnessed_pois.iter().any(|p| p.prefab == "spider"),
        "F-004: Entity:Hide() spider must not leak into witnessed_pois"
    );

    // Show spider again and verify F-005: when replica.combat withholds target (returns nil)
    // while authoritative `components.combat.target` IS Wilson, `is_targeting_player` MUST be false!
    sim.host()
        .lua()
        .load(
            r#"
            for _, e in pairs(Ents) do
                if e.prefab == "spider" then
                    e.entity:Show()
                    e.components.combat.target = ThePlayer
                    e.replica._.combat = { GetTarget = function() return nil end }
                end
            end
            "#,
        )
        .exec()
        .unwrap();
    let v_no_rep = extract_zero_cheat_view(&sim, pg).unwrap();
    assert_eq!(v_no_rep.mobs.len(), 1);
    assert!(
        !v_no_rep.mobs[0].is_targeting_player,
        "F-005: must NEVER fall back to authoritative components.combat.target"
    );

    // F-004: Remote entity standing on a previously revealed tile outside 48u vision MUST NOT leak!
    {
        let mut st = sim.host().state().borrow_mut();
        let map_copy = st.map.clone();
        st.map_explorer
            .reveal_area(&map_copy, Vec3::new(120.0, 0.0, 0.0), 12.0);
    }
    sim.host()
        .lua()
        .load(
            r#"
            for _, e in pairs(Ents) do
                if e.prefab == "spider" then
                    e.Transform:SetPosition(120.0, 0, 0)
                end
            end
            "#,
        )
        .exec()
        .unwrap();
    let v_remote = extract_zero_cheat_view(&sim, pg).unwrap();
    assert!(
        v_remote.mobs.is_empty(),
        "F-004: remote 120u spider must not appear in mobs"
    );
    assert!(
        !v_remote.witnessed_pois.iter().any(|p| p.prefab == "spider"),
        "F-004: remote moving spider on previously revealed tile must not leak into witnessed_pois"
    );
}

#[test]
fn test_f006_f007_f008_f009_f010_pool_darkness_auth_separation_and_tick_boundaries() {
    // F-006: Dark AgV2 pool world must NOT expose unlit Guardian in obs[36..147] or env_view.mobs
    // (only the visible camp ground lantern at obs[147..150] may be encoded).
    let ag_pool = SimPool::new(SimPoolConfig {
        num_envs: 1,
        mode: PoolMode::AgV2,
        base_seed: 55,
        ticks_per_step: 2,
        max_episode_steps: 20,
        latency: LatencyConfig::headless_zero(),
    })
    .unwrap();
    let ag_view = ag_pool.env_view(0).unwrap();
    assert!(
        ag_view.mobs.is_empty(),
        "F-006: dark Caves AgV2 world must hide unlit AG from actor projection"
    );
    let ag_obs = ag_pool.obs_buffer();
    assert!(
        ag_obs[36..147].iter().all(|&v| v == 0.0) && ag_obs[150..194].iter().all(|&v| v == 0.0),
        "F-006: unlit AG/pillars/entities must produce zeroed obs slots"
    );
    assert!(
        (ag_obs[147] - 1.0).abs() < 1e-4,
        "lit ground camp lantern must remain visible at obs[147]"
    );

    // F-007: Walking > 34u away from living mob hides it without falsely terminating the episode,
    // and walking back restores visibility.
    let mut pool = SimPool::new(SimPoolConfig {
        num_envs: 1,
        mode: PoolMode::CombatV2,
        base_seed: 101,
        ticks_per_step: 2,
        max_episode_steps: 300,
        latency: LatencyConfig::headless_zero(),
    })
    .unwrap();
    let mut r = [0.0f32; 1];
    let mut d = [0u8; 1];
    for _ in 0..105 {
        // move_dir=9 walks along -X (away from mob at +X)
        pool.step(&[9], &[0], &mut r, &mut d).unwrap();
        assert_eq!(d[0], 0, "F-007: walking out of sight must not end episode");
    }
    assert!(pool.env_view(0).unwrap().mobs.is_empty());
    assert_eq!(pool.eval_alive_mob_count(0), Some(1));
    // Walk back (+X, move_dir=1) and confirm mob reappears in actor view.
    for _ in 0..105 {
        pool.step(&[1], &[0], &mut r, &mut d).unwrap();
        assert_eq!(d[0], 0);
    }
    assert!(
        !pool.env_view(0).unwrap().mobs.is_empty(),
        "F-007: returning within 34u must restore mob visibility"
    );

    // F-008 & F-009: Fixed command stream yields identical authoritative player trajectory under
    // obs_delay_ticks = 0 vs 3, while delivered env_view tick lags by exact 3 simulation ticks
    // even when ticks_per_step = 2 (odd delay across decision boundary!).
    let mut p0 = SimPool::new(SimPoolConfig {
        num_envs: 1,
        mode: PoolMode::CombatV2,
        base_seed: 202,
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
        mode: PoolMode::CombatV2,
        base_seed: 202,
        ticks_per_step: 2,
        max_episode_steps: 50,
        latency: LatencyConfig {
            rtt_mean_ms: 0.0,
            rtt_jitter_ms: 0.0,
            obs_delay_ticks: 3,
        },
    })
    .unwrap();
    for step in 1..=10u64 {
        let mv = [1 + ((step as u8) % 4)];
        p0.step(&mv, &[0], &mut r, &mut d).unwrap();
        p3.step(&mv, &[0], &mut r, &mut d).unwrap();
        let pos0 = p0.eval_player_pos(0).unwrap();
        let pos3 = p3.eval_player_pos(0).unwrap();
        assert!(
            (pos0.0 - pos3.0).abs() < 1e-5 && (pos0.1 - pos3.1).abs() < 1e-5,
            "F-008: obs delay must not perturb authoritative state at step {step}: {pos0:?} vs {pos3:?}"
        );
        let sim_tick = step * 2;
        assert_eq!(
            p3.env_view(0).unwrap().world.tick,
            sim_tick.saturating_sub(3),
            "F-009: expected exact sim_tick - 3 at sim_tick={sim_tick}"
        );
    }

    // F-010: Exact tick-boundary delivery for RPC delays 0, 1, 2 ticks (1 tick per step).
    let mut first_move_step = [usize::MAX; 3];
    for (delay_ticks, slot) in first_move_step.iter_mut().enumerate() {
        let mut p = SimPool::new(SimPoolConfig {
            num_envs: 1,
            mode: PoolMode::CombatV2,
            base_seed: 303,
            ticks_per_step: 1,
            max_episode_steps: 20,
            latency: LatencyConfig {
                rtt_mean_ms: (delay_ticks as f32) * (1000.0 / 30.0),
                rtt_jitter_ms: 0.0,
                obs_delay_ticks: 0,
            },
        })
        .unwrap();
        for s in 0..6usize {
            p.step(&[1], &[0], &mut r, &mut d).unwrap();
            if p.eval_player_pos(0).unwrap().0 > 1e-4 {
                *slot = s;
                break;
            }
        }
    }
    assert_eq!(
        first_move_step,
        [0, 1, 2],
        "F-010: RPC delivery tick boundary mismatch"
    );
}

#[test]
fn test_f013_f014_canonical_verbs_and_policy_target_id_resolution() {
    let mut view = ZeroCheatView::default();
    view.player.hands = Some("axe".to_owned());
    view.player.inv.has_lantern_carried = true;
    view.player.inv.lantern_pct = 0.85;
    view.player.inv.quick_heal_cnt = 2;
    view.player.inv.meat_heal_cnt = 1;
    view.player.inv.panflute_uses = 4;
    view.player.craft.torch = true;
    view.player.craft.hat = true;
    view.player.craft.spear = true;

    // Put 2 mobs where GUID order (10 < 20) is OPPOSITE to priority/distance order:
    // mob 10 is far (20u), non-targeting; mob 20 is close (3u), targeting Wilson!
    view.mobs.push(ClientEntitySnap {
        guid: Guid(10),
        prefab: "beefalo".to_owned(),
        x: 20.0,
        y: 0.0,
        z: 0.0,
        vx: 0.0,
        vz: 0.0,
        rot_rad: 0.0,
        phys_radius: 0.75,
        anim: "idle".to_owned(),
        anim_frame: 0,
        tags: vec![],
        light_radius: 0.0,
        is_hostile: false,
        is_targeting_player: false,
        is_attacking: false,
        is_burning: false,
        is_sleeping: false,
        is_dead: false,
        can_see: true,
        can_attack: true,
    });
    view.mobs.push(ClientEntitySnap {
        guid: Guid(20),
        prefab: "spider".to_owned(),
        x: 3.0,
        y: 0.0,
        z: 0.0,
        vx: 0.0,
        vz: 0.0,
        rot_rad: 0.0,
        phys_radius: 0.5,
        anim: "run_loop".to_owned(),
        anim_frame: 1,
        tags: vec!["hostile".to_owned()],
        light_radius: 0.0,
        is_hostile: true,
        is_targeting_player: true,
        is_attacking: false,
        is_burning: false,
        is_sleeping: false,
        is_dead: false,
        can_see: true,
        can_attack: true,
    });
    view.mobs.push(ClientEntitySnap {
        guid: Guid(30),
        prefab: "spider_warrior".to_owned(),
        x: 5.0,
        y: 0.0,
        z: 0.0,
        vx: 0.0,
        vz: 0.0,
        rot_rad: 0.0,
        phys_radius: 0.5,
        anim: "idle".to_owned(),
        anim_frame: 0,
        tags: vec!["hostile".to_owned()],
        light_radius: 0.0,
        is_hostile: true,
        is_targeting_player: true,
        is_attacking: false,
        is_burning: false,
        is_sleeping: false,
        is_dead: false,
        can_see: false, // invisible -> ineligible!
        can_attack: true,
    });

    // Loot where GUID order (50 < 60) is opposite to priority order (dropped footballhat > twigs).
    view.loot.push(ClientLootSnap {
        guid: Guid(50),
        prefab: "twigs".to_owned(),
        x: 2.0,
        y: 0.0,
        z: 0.0,
        stack_size: 1,
        can_see: true,
    });
    view.loot.push(ClientLootSnap {
        guid: Guid(60),
        prefab: "footballhat".to_owned(),
        x: 4.0,
        y: 0.0,
        z: 0.0,
        stack_size: 1,
        can_see: true,
    });

    // F-013: Canonical verb dispatch verification.
    let v6 = try_translate_combat_action(0, combat_verb::EQUIP_LANTERN, None, None, &view).unwrap();
    assert!(matches!(
        &v6[1],
        ClientRpc::UseItemFromInvTile { action, item_prefab, .. }
            if action == "EQUIP" && item_prefab == "lantern"
    ));
    let v8 = try_translate_combat_action(0, combat_verb::DROP_LANTERN, None, None, &view).unwrap();
    assert!(matches!(
        &v8[1],
        ClientRpc::DropItemFromInvTile { item_prefab, .. } if item_prefab == "lantern"
    ));
    let v14 =
        try_translate_combat_action(0, combat_verb::EAT_HEAL_QUICK, None, None, &view).unwrap();
    assert!(matches!(
        &v14[1],
        ClientRpc::UseItemFromInvTile { action, .. } if action == "EAT"
    ));
    let v16 =
        try_translate_combat_action(0, combat_verb::PLAY_PANFLUTE, None, None, &view).unwrap();
    assert!(matches!(
        &v16[1],
        ClientRpc::UseItemFromInvTile { action, item_prefab, .. }
            if action == "PLAY" && item_prefab == "panflute"
    ));
    let v17 = try_translate_combat_action(0, combat_verb::CRAFT_TORCH, None, None, &view).unwrap();
    assert_eq!(
        v17[1],
        ClientRpc::MakeRecipeFromMenu {
            recipe: "torch".to_owned()
        }
    );
    let v18 = try_translate_combat_action(0, combat_verb::CRAFT_ARMOR, None, None, &view).unwrap();
    assert_eq!(
        v18[1],
        ClientRpc::MakeRecipeFromMenu {
            recipe: "footballhat".to_owned()
        }
    );
    let v19 =
        try_translate_combat_action(0, combat_verb::CRAFT_WEAPON, None, None, &view).unwrap();
    assert_eq!(
        v19[1],
        ClientRpc::MakeRecipeFromMenu {
            recipe: "spear".to_owned()
        }
    );

    // Unsupported verb/move indices explicitly rejected.
    assert!(try_translate_combat_action(0, 44, None, None, &view).is_err());
    assert!(try_translate_combat_action(17, 0, None, None, &view).is_err());
    assert!(try_translate_ag_action(0, 18, &view).is_err());
    assert!(try_translate_ag_action(17, 0, &view).is_err());

    // F-014: Canonical slot 0 resolves Guid(20) (targeting/closer), NOT Guid(10) (lower GUID)!
    let slot0 = try_translate_combat_action(0, 20, None, None, &view).unwrap();
    assert!(matches!(
        &slot0[1],
        ClientRpc::LeftClick {
            action,
            target: Some(Guid(20)),
            ..
        } if action == "ATTACK"
    ));
    // Explicit policy target_id selects Guid(10) cleanly.
    let explicit_10 = try_translate_combat_action(0, 20, Some("10"), None, &view).unwrap();
    assert!(matches!(
        &explicit_10[1],
        ClientRpc::LeftClick {
            action,
            target: Some(Guid(10)),
            ..
        } if action == "ATTACK"
    ));
    // Invisible (Guid 30) or nonexistent (Guid 999) target_id MUST be rejected!
    assert!(try_translate_combat_action(0, 20, Some("30"), None, &view).is_err());
    assert!(try_translate_combat_action(0, 20, Some("999"), None, &view).is_err());

    // Loot priority & strict F-014 eligibility:
    // - Guid(60) footballhat at 4u (kind=0) IS eligible;
    // - Guid(50) twigs at 2u (kind=3) MUST be rejected by F-014 eligibility predicate!
    // - Adding Guid(61) hambat at 6u (kind=0) IS eligible via explicit loot_target_id!
    // - Adding Guid(62) spear at 15u (kind=0, out of 8u pickup range) MUST be rejected!
    view.loot.push(ClientLootSnap {
        guid: Guid(61),
        prefab: "hambat".to_owned(),
        x: 6.0,
        y: 0.0,
        z: 0.0,
        stack_size: 1,
        can_see: true,
    });
    view.loot.push(ClientLootSnap {
        guid: Guid(62),
        prefab: "spear".to_owned(),
        x: 15.0,
        y: 0.0,
        z: 0.0,
        stack_size: 1,
        can_see: true,
    });
    let loot0 = try_translate_combat_action(0, 36, None, None, &view).unwrap();
    assert!(matches!(
        &loot0[1],
        ClientRpc::LeftClick {
            action,
            target: Some(Guid(60)),
            ..
        } if action == "PICKUP"
    ));
    let explicit_loot = try_translate_combat_action(0, 36, None, Some("61"), &view).unwrap();
    assert!(matches!(
        &explicit_loot[1],
        ClientRpc::LeftClick {
            action,
            target: Some(Guid(61)),
            ..
        } if action == "PICKUP"
    ));
    // Ineligible kind (twigs), out-of-range (15u spear), full inventory, and unseen ID MUST error!
    assert!(try_translate_combat_action(0, 36, None, Some("50"), &view).is_err());
    assert!(try_translate_combat_action(0, 36, None, Some("62"), &view).is_err());
    assert!(try_translate_combat_action(0, 36, None, Some("999"), &view).is_err());
    let mut full_inv_view = view.clone();
    full_inv_view.player.inv.free_slots = 0;
    assert!(try_translate_combat_action(0, 36, None, Some("60"), &full_inv_view).is_err());
}

#[test]
fn test_f011_combat_v2_full_vector_differential_against_sibling_lua_when_present() {
    let rt = sibling_dst_mcp_root().join("mod/scripts/dst_mcp/combat_lua_runtime.lua");
    if !rt.is_file() {
        skip_or_fail_live("F-011 differential test: sibling combat_lua_runtime.lua not present");
        return;
    }

    let mut view = ZeroCheatView::default();
    view.world.sim_t = 1.0;
    view.world.tick = 30;
    view.world.day = 3.0;
    view.world.phase = "day".to_owned();
    view.player.x = 2.5;
    view.player.z = -1.5;
    view.player.vx = 3.0;
    view.player.vz = -1.5;
    view.player.hp = 120.0;
    view.player.hp_max = 150.0;
    view.player.hunger = 100.0;
    view.player.sanity = 160.0;
    view.player.sanity_max = 200.0;
    view.player.in_light = true;
    view.player.light_val = 0.85;
    view.player.hands = Some("axe".to_owned());
    view.player.hands_pct = 0.8;
    view.player.head = Some("footballhat".to_owned());
    view.player.head_pct = 0.75;
    view.player.body = Some("armorwood".to_owned());
    view.player.body_pct = 0.6;
    view.player.inv.free_slots = 10;
    view.player.inv.has_lantern_carried = true;
    view.player.inv.lantern_pct = 0.9;
    view.player.inv.torch_cnt = 1;
    view.player.inv.quick_heal_cnt = 2;
    view.player.inv.meat_heal_cnt = 1;
    view.player.inv.panflute_uses = 3;
    view.player.inv.items = vec![
        dst_rl::ClientInvItem {
            guid: Some(1),
            prefab: "spear".to_owned(),
            count: 1,
            pct: 0.9,
        },
        dst_rl::ClientInvItem {
            guid: Some(2),
            prefab: "lantern".to_owned(),
            count: 1,
            pct: 0.9,
        },
        dst_rl::ClientInvItem {
            guid: Some(3),
            prefab: "blue_cap".to_owned(),
            count: 2,
            pct: 1.0,
        },
        dst_rl::ClientInvItem {
            guid: Some(4),
            prefab: "perogies".to_owned(),
            count: 1,
            pct: 1.0,
        },
    ];
    view.player.craft.torch = true;
    view.clr16 = [12.0; 16];
    view.clr8 = [12.0; 8];
    view.mobs.push(ClientEntitySnap {
        guid: Guid(401),
        prefab: "spider".to_owned(),
        x: 6.5,
        y: 0.0,
        z: -1.5,
        vx: -2.0,
        vz: 0.5,
        rot_rad: 0.5,
        phys_radius: 0.5,
        anim: "walk_loop".to_owned(),
        anim_frame: 4,
        tags: vec!["hostile".to_owned(), "monster".to_owned()],
        light_radius: 0.0,
        is_hostile: true,
        is_targeting_player: true,
        is_attacking: false,
        is_burning: false,
        is_sleeping: false,
        is_dead: false,
        can_see: true,
        can_attack: true,
    });
    view.mobs.push(ClientEntitySnap {
        guid: Guid(402),
        prefab: "tallbird".to_owned(),
        x: 11.5,
        y: 0.0,
        z: 2.5,
        vx: 0.0,
        vz: 0.0,
        rot_rad: 0.0,
        phys_radius: 0.6,
        anim: "idle".to_owned(),
        anim_frame: 0,
        tags: vec!["hostile".to_owned()],
        light_radius: 0.0,
        is_hostile: true,
        is_targeting_player: false,
        is_attacking: false,
        is_burning: false,
        is_sleeping: false,
        is_dead: false,
        can_see: true,
        can_attack: true,
    });
    view.hazards.push(ClientHazardSnap {
        guid: Guid(410),
        prefab: "lantern".to_owned(),
        x: 0.5,
        y: 0.0,
        z: -1.5,
        vx: 0.0,
        vz: 0.0,
        radius: 4.5,
        is_damaging: false,
        is_light_source: true,
        is_active_or_landed: true,
        is_interactable: true,
        is_destructible: false,
        can_see: true,
    });
    view.loot.push(ClientLootSnap {
        guid: Guid(420),
        prefab: "pigskin".to_owned(),
        x: 4.5,
        y: 0.0,
        z: -1.5,
        stack_size: 1,
        can_see: true,
    });

    let mut obs_r = [0.0f32; COMBAT_V2_OBS_DIM];
    let mut mm_r = [0u8; COMBAT_V2_MOVE_ACTIONS];
    let mut vm_r = [0u8; COMBAT_V2_VERB_ACTIONS];
    view.encode_combat_v2(&mut obs_r, &mut mm_r, &mut vm_r);

    // Run unmodified sibling `combat_lua_runtime.lua::create_encoder` on the exact same view!
    let lua = create_isolated_client_lua().unwrap();
    let rt_bytes = std::fs::read(&rt).unwrap();
    let rt_mod: mlua::Table = lua
        .load(&rt_bytes)
        .set_name("combat_lua_runtime.lua")
        .set_mode(mlua::ChunkMode::Text)
        .eval()
        .unwrap();
    let create_enc: mlua::Function = rt_mod.get("create_encoder").unwrap();
    let opts = lua.create_table().unwrap();
    opts.set("live_craft_guard", false).unwrap();
    let enc: mlua::Table = create_enc.call((lua.globals(), opts)).unwrap();
    let extract_fn: mlua::Function = enc.get("extract_frame").unwrap();
    let frame_json = view.to_combat_frame_json(&[]);
    let frame_lua = dst_rl::lua_policy::json_to_lua(&lua, &frame_json).unwrap();
    let res: mlua::Table = extract_fn.call(frame_lua).unwrap();
    let obs_l_tbl: mlua::Table = res.get("obs").unwrap();
    let mm_l_tbl: mlua::Table = res.get("move_mask").unwrap();
    let vm_l_tbl: mlua::Table = res.get("verb_mask").unwrap();

    let mut diffs = Vec::new();
    for (i, &r_val) in obs_r.iter().enumerate() {
        let lv: f64 = obs_l_tbl.raw_get(i + 1).unwrap();
        let rv = f64::from(r_val);
        if (lv - rv).abs() > 1e-3 {
            diffs.push(format!("obs[{i}]: rust={rv:.5} lua={lv:.5}"));
        }
    }
    for (i, &r_val) in mm_r.iter().enumerate() {
        let lv: u8 = mm_l_tbl.raw_get(i + 1).unwrap();
        if lv != r_val {
            diffs.push(format!("move_mask[{i}]: rust={r_val} lua={lv}"));
        }
    }
    for (i, &r_val) in vm_r.iter().enumerate() {
        let lv: u8 = vm_l_tbl.raw_get(i + 1).unwrap();
        if lv != r_val {
            diffs.push(format!("verb_mask[{i}]: rust={r_val} lua={lv}"));
        }
    }
    assert!(
        diffs.is_empty(),
        "F-011 CombatV2 full-vector mismatches vs sibling Lua ({}):\n{}",
        diffs.len(),
        diffs.join("\n")
    );
}

#[test]
fn test_f012_ag_v2_full_vector_differential_against_sibling_lua_when_present() {
    let rt = sibling_dst_mcp_root().join("mod/scripts/dst_mcp/ag_lua_runtime.lua");
    if !rt.is_file() {
        skip_or_fail_live("F-012 differential test: sibling ag_lua_runtime.lua not present");
        return;
    }

    let mut view = ZeroCheatView::default();
    view.world.sim_t = 2.0;
    view.world.tick = 60;
    view.world.is_caves = true;
    view.world.shard = "caves".to_owned();
    view.player.x = 1.0;
    view.player.z = -1.0;
    view.player.vx = 1.5;
    view.player.vz = 0.0;
    view.player.hp = 135.0;
    view.player.hunger = 120.0;
    view.player.sanity = 140.0;
    view.player.in_light = true;
    view.player.light_val = 0.65;
    view.player.hands = Some("hambat".to_owned());
    view.player.hands_pct = 0.9;
    view.player.head = Some("footballhat".to_owned());
    view.player.head_pct = 0.85;
    view.player.inv.hambat_pct = 0.9;
    view.player.inv.hat_cnt = 1;
    view.player.inv.has_lantern_carried = true;
    view.player.inv.lantern_pct = 0.7;
    view.player.inv.torch_cnt = 1;
    view.player.inv.glow_cnt = 1;
    view.player.inv.quick_heal_cnt = 2;
    view.player.inv.bulb_cnt = 4;
    view.player.inv.grass_cnt = 6;
    view.player.inv.twigs_cnt = 6;
    view.player.inv.skin_cnt = 2;
    view.clr16 = [10.0; 16];
    view.clr8 = [10.0; 8];
    view.mobs.push(ClientEntitySnap {
        guid: Guid(501),
        prefab: "minotaur".to_owned(),
        x: 9.0,
        y: 0.0,
        z: 1.0,
        vx: 0.0,
        vz: 0.0,
        rot_rad: 0.4,
        phys_radius: 1.75,
        anim: "walk_loop".to_owned(),
        anim_frame: 2,
        tags: vec!["epic".to_owned(), "hostile".to_owned()],
        light_radius: 0.0,
        is_hostile: true,
        is_targeting_player: true,
        is_attacking: false,
        is_burning: false,
        is_sleeping: false,
        is_dead: false,
        can_see: true,
        can_attack: true,
    });
    view.pillars.push(ClientEntitySnap {
        guid: Guid(502),
        prefab: "pillar_ruins".to_owned(),
        x: 6.0,
        y: 0.0,
        z: 5.0,
        vx: 0.0,
        vz: 0.0,
        rot_rad: 0.0,
        phys_radius: 1.5,
        anim: "idle".to_owned(),
        anim_frame: 0,
        tags: vec!["pillar".to_owned()],
        light_radius: 0.0,
        is_hostile: false,
        is_targeting_player: false,
        is_attacking: false,
        is_burning: false,
        is_sleeping: false,
        is_dead: false,
        can_see: true,
        can_attack: false,
    });
    view.shadows.push(ClientEntitySnap {
        guid: Guid(503),
        prefab: "terrorbeak".to_owned(),
        x: -5.0,
        y: 0.0,
        z: 2.0,
        vx: 0.0,
        vz: 0.0,
        rot_rad: 0.0,
        phys_radius: 0.5,
        anim: "idle".to_owned(),
        anim_frame: 0,
        tags: vec!["hostile".to_owned()],
        light_radius: 0.0,
        is_hostile: true,
        is_targeting_player: true,
        is_attacking: true,
        is_burning: false,
        is_sleeping: false,
        is_dead: false,
        can_see: true,
        can_attack: true,
    });
    view.tentacles.push(ClientEntitySnap {
        guid: Guid(504),
        prefab: "bigshadowtentacle".to_owned(),
        x: 3.0,
        y: 0.0,
        z: 3.0,
        vx: 0.0,
        vz: 0.0,
        rot_rad: 0.0,
        phys_radius: 0.5,
        anim: "atk_loop".to_owned(),
        anim_frame: 0,
        tags: vec!["hostile".to_owned()],
        light_radius: 0.0,
        is_hostile: true,
        is_targeting_player: false,
        is_attacking: true,
        is_burning: false,
        is_sleeping: false,
        is_dead: false,
        can_see: true,
        can_attack: false,
    });
    view.hazards.push(ClientHazardSnap {
        guid: Guid(505),
        prefab: "lantern".to_owned(),
        x: -1.0,
        y: 0.0,
        z: -1.0,
        vx: 0.0,
        vz: 0.0,
        radius: 4.5,
        is_damaging: false,
        is_light_source: true,
        is_active_or_landed: true,
        is_interactable: true,
        is_destructible: false,
        can_see: true,
    });
    view.hazards.push(ClientHazardSnap {
        guid: Guid(506),
        prefab: "flower_cave".to_owned(),
        x: 5.0,
        y: 0.0,
        z: -6.0,
        vx: 0.0,
        vz: 0.0,
        radius: 3.0,
        is_damaging: false,
        is_light_source: true,
        is_active_or_landed: true,
        is_interactable: false,
        is_destructible: false,
        can_see: true,
    });

    // Feed identical 2-frame sequence into BOTH Rust AgV2ObsTracker and sibling Lua encoder!
    let mut prev_view = view.clone();
    let dt = 2.0 / 30.0;
    prev_view.world.sim_t -= dt;
    prev_view.player.x -= view.player.vx * dt;
    prev_view.player.z -= view.player.vz * dt;
    prev_view.mobs[0].anim = "idle".to_owned();
    prev_view.shadows[0].is_attacking = false;

    let mut obs_r = [0.0f32; AG_V2_OBS_DIM];
    let mut mm_r = [0u8; AG_V2_MOVE_ACTIONS];
    let mut vm_r = [0u8; AG_V2_VERB_ACTIONS];
    let mut tracker = AgV2ObsTracker::new();
    tracker.encode_frame(&prev_view, &mut obs_r, &mut mm_r, &mut vm_r);
    tracker.encode_frame(&view, &mut obs_r, &mut mm_r, &mut vm_r);

    let lua = create_isolated_client_lua().unwrap();
    let rt_bytes = std::fs::read(&rt).unwrap();
    let rt_mod: mlua::Table = lua
        .load(&rt_bytes)
        .set_name("ag_lua_runtime.lua")
        .set_mode(mlua::ChunkMode::Text)
        .eval()
        .unwrap();
    let create_enc: mlua::Function = rt_mod.get("create_encoder").unwrap();
    let enc: mlua::Table = create_enc.call(lua.globals()).unwrap();
    let extract_fn: mlua::Function = enc.get("extract_frame").unwrap();
    let prev_json = prev_view.to_ag_frame_json("diff", &[]);
    let prev_lua = dst_rl::lua_policy::json_to_lua(&lua, &prev_json).unwrap();
    let _: mlua::Table = extract_fn.call(prev_lua).unwrap();

    let frame_json = view.to_ag_frame_json("diff", &[]);
    let frame_lua = dst_rl::lua_policy::json_to_lua(&lua, &frame_json).unwrap();
    let res: mlua::Table = extract_fn.call(frame_lua).unwrap();
    let obs_l_tbl: mlua::Table = res.get("obs").unwrap();
    let mm_l_tbl: mlua::Table = res.get("move_mask").unwrap();
    let vm_l_tbl: mlua::Table = res.get("verb_mask").unwrap();

    let mut diffs = Vec::new();
    for (i, &r_val) in obs_r.iter().enumerate() {
        let lv: f64 = obs_l_tbl.raw_get(i + 1).unwrap();
        let rv = f64::from(r_val);
        if (lv - rv).abs() > 1e-3 {
            diffs.push(format!("obs[{i}]: rust={rv:.5} lua={lv:.5}"));
        }
    }
    for (i, &r_val) in mm_r.iter().enumerate() {
        let lv: u8 = mm_l_tbl.raw_get(i + 1).unwrap();
        if lv != r_val {
            diffs.push(format!("move_mask[{i}]: rust={r_val} lua={lv}"));
        }
    }
    for (i, &r_val) in vm_r.iter().enumerate() {
        let lv: u8 = vm_l_tbl.raw_get(i + 1).unwrap();
        if lv != r_val {
            diffs.push(format!("verb_mask[{i}]: rust={r_val} lua={lv}"));
        }
    }
    assert!(
        diffs.is_empty(),
        "F-012 AgV2 full-vector mismatches vs sibling Lua ({}):\n{}",
        diffs.len(),
        diffs.join("\n")
    );
}

#[test]
fn test_f041_f042_c_abi_safety_checks_and_pool_bounds() {
    // F-042: Excessive environment counts rejected cleanly without OOM abort.
    assert!(matches!(
        SimPool::new(SimPoolConfig {
            num_envs: MAX_POOL_ENVS + 1,
            ..SimPoolConfig::default()
        }),
        Err(RlError::Pool(_))
    ));
    let huge = dst_pool_create(1_000_000, 0, 1);
    assert!(huge.is_null(), "F-042: C-ABI must reject excessive env count");

    // F-041: C-ABI rejects misaligned pointers, overlapping slices, and internal buffer aliasing.
    unsafe {
        let h = dst_pool_create(2, 0, 123);
        assert!(!h.is_null());

        let moves = [1u8, 2u8];
        let verbs = [0u8, 0u8];
        let mut rews = [0.0f32; 2];
        let mut dones = [0u8; 2];

        // Misaligned rewards_out pointer (offset +1 byte inside aligned buffer) must fail with -1.
        let mut unaligned_buf = [0u8; 32];
        let bad_rew_ptr = unaligned_buf.as_mut_ptr().add(1).cast::<f32>();
        assert_eq!(
            dst_pool_step(h, moves.as_ptr(), verbs.as_ptr(), bad_rew_ptr, dones.as_mut_ptr()),
            -1,
            "F-041: misaligned f32* must return -1"
        );

        // Overlapping rewards_out and dones_out must fail with -1.
        let overlap_dones = rews.as_mut_ptr().cast::<u8>();
        assert_eq!(
            dst_pool_step(h, moves.as_ptr(), verbs.as_ptr(), rews.as_mut_ptr(), overlap_dones),
            -1,
            "F-041: overlapping output buffers must return -1"
        );

        // Overlapping input `moves` and output `dones_out` must fail with -1.
        let mut shared = [1u8, 2u8];
        assert_eq!(
            dst_pool_step(h, shared.as_ptr(), verbs.as_ptr(), rews.as_mut_ptr(), shared.as_mut_ptr()),
            -1,
            "F-041: overlapping input/output buffers must return -1"
        );

        // Aliasing pool's own internal obs buffer as rewards_out must fail with -1.
        let internal_obs = dst_pool_obs_ptr(h).cast_mut();
        assert_eq!(
            dst_pool_step(h, moves.as_ptr(), verbs.as_ptr(), internal_obs, dones.as_mut_ptr()),
            -1,
            "F-041: aliasing internal obs buffer must return -1"
        );

        // Valid disjoint aligned call succeeds.
        assert_eq!(
            dst_pool_step(h, moves.as_ptr(), verbs.as_ptr(), rews.as_mut_ptr(), dones.as_mut_ptr()),
            0
        );
        dst_pool_destroy(h);
    }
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
        assert!(is_nil, "F-043: forbidden global '{forbidden}' must be nil");
        let is_global_nil: bool = lua
            .load(format!("return GLOBAL.{forbidden} == nil"))
            .eval()
            .unwrap();
        assert!(
            is_global_nil,
            "F-043: forbidden GLOBAL.{forbidden} must be nil"
        );
    }

    // Both Lua 5.1 (\x1bLua) and LuaJIT (\x1bLJ) bytecode chunks must be rejected by loadstring!
    let lua51_ok: bool = lua
        .load("local f, err = loadstring('\\27LuaQ\\0'); return f ~= nil")
        .eval()
        .unwrap();
    assert!(!lua51_ok, "F-043: Lua 5.1 bytecode must be rejected");
    let luajit_ok: bool = lua
        .load("local f, err = loadstring('\\27LJ\\2\\0'); return f ~= nil")
        .eval()
        .unwrap();
    assert!(!luajit_ok, "F-043: LuaJIT bytecode must be rejected");

    // Plain source text in loadstring still works (used by MobileUNet / policy loaders).
    let ok_val: i64 = lua
        .load("local f = assert(loadstring('return 40 + 2')); return f()")
        .eval()
        .unwrap();
    assert_eq!(ok_val, 42);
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

    let (mut sim, pg) = spawn_mapunet_sim_world_with_options(
        &zip_path,
        None,
        require_live_tests(),
        &npz_path,
        42,
        None,
    )
    .unwrap();
    for _ in 0..5 {
        sim.step_tick().unwrap();
    }
    let v = extract_zero_cheat_view(&sim, pg).unwrap();
    assert!(v.world.is_caves);
    assert_eq!(
        v.player.hands.as_deref(),
        Some("lantern"),
        "#61-Bug2: Caves exploration must equip a lantern"
    );
    assert!(
        v.player.in_light,
        "#61-Bug2: equipped Caves lantern must illuminate Wilson against Charlie"
    );
    assert!(v.player.alive);

    // Also exercise run_mapunet_sim_trial with odd obs_delay_ticks = 3 (F-009).
    let mut heur = HeuristicFrontierOracle;
    let sum = run_mapunet_sim_trial(
        &mut sim,
        pg,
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


// =========================================================================
// 8. Round 2 Codex Regression Suite (F-041, F-004, F-011..F-014, F-044, #79)
// =========================================================================

#[test]
fn test_f041_r2_c_abi_uninit_output_buffers_and_atomic_invalid_verb_rejection() {
    unsafe {
        let h = dst_pool_create(2, 0, 5150);
        assert!(!h.is_null());

        let moves = [1u8, 5u8];
        let verbs = [0u8, 0u8];
        let mut uninit_rews = [MaybeUninit::<f32>::uninit(); 2];
        let mut uninit_dones = [MaybeUninit::<u8>::uninit(); 2];

        // Genuine uninitialized output buffers (matching C malloc) MUST succeed without UB!
        assert_eq!(
            dst_pool_step(
                h,
                moves.as_ptr(),
                verbs.as_ptr(),
                uninit_rews.as_mut_ptr().cast::<f32>(),
                uninit_dones.as_mut_ptr().cast::<u8>(),
            ),
            0
        );
        for r in &uninit_rews {
            assert!(r.assume_init().is_finite());
        }
        for d in &uninit_dones {
            assert!(d.assume_init() <= 1);
        }

        // Snapshot env 0's first observation float before issuing an invalid verb on env 1.
        let obs_before: Vec<f32> =
            std::slice::from_raw_parts(dst_pool_obs_ptr(h), 2 * COMBAT_V2_OBS_DIM).to_vec();
        let bad_verbs = [0u8, 44u8]; // env 1 verb out of range!
        let mut uninit_rews2 = [MaybeUninit::<f32>::uninit(); 2];
        let mut uninit_dones2 = [MaybeUninit::<u8>::uninit(); 2];
        assert_eq!(
            dst_pool_step(
                h,
                moves.as_ptr(),
                bad_verbs.as_ptr(),
                uninit_rews2.as_mut_ptr().cast::<f32>(),
                uninit_dones2.as_mut_ptr().cast::<u8>(),
            ),
            -1,
            "F-013/F-041: invalid verb on env 1 must return -1"
        );
        let obs_after: Vec<f32> =
            std::slice::from_raw_parts(dst_pool_obs_ptr(h), 2 * COMBAT_V2_OBS_DIM).to_vec();
        assert_eq!(
            obs_before, obs_after,
            "F-013: failed step must not mutate any worker's observation buffer"
        );

        dst_pool_destroy(h);
    }
}

#[test]
fn test_f004_r2_server_only_non_network_entity_and_standalone_witnessed_poi_gating() {
    // Part 1: Standalone `collect_witnessed_map_state` gates by vision range AND light AND fog.
    let map = WorldMap::new(64, 64, world_tiles::TILES);
    let roads = RoadManager::new();
    let mut explorer = MapExplorer::new(64, 64);
    // Reveal a huge area including both (4, 0) and (40, 0) and (-12, 0).
    explorer.reveal_area(&map, Vec3::ZERO, 60.0);

    let mut dark_lights = LightWorld::new_dark();
    // Small lantern illuminating (0, 0) + (4, 0), NOT (-12, 0) or (40, 0).
    dark_lights.upsert_emitter(LightEmitter {
        guid: Guid(1),
        enabled: true,
        pos: Vec3::ZERO,
        radius: 2.0,
        intensity: 0.75,
        falloff: 0.7,
        colour: [1.0, 0.9, 0.75],
        disable_on_scene_removal: true,
    });

    let all_pois = vec![
        (Vec3::new(4.0, 0.0, 0.0), "pighouse"),    // lit + within vision + revealed -> INCLUDED
        (Vec3::new(-12.0, 0.0, 0.0), "pigking"),   // revealed + within 30u, but DARK -> WITHHELD
        (Vec3::new(40.0, 0.0, 0.0), "walrus_camp"), // revealed, but > 30u -> WITHHELD
    ];
    let (_rev, wit) = ZeroCheatView::collect_witnessed_map_state(
        &map,
        &roads,
        &explorer,
        &dark_lights,
        Vec3::ZERO,
        PLAYER_REVEAL_RADIUS,
        &all_pois,
    );
    assert_eq!(
        wit.len(),
        1,
        "F-004: standalone witnessed projection must exclude dark & distant POIs on revealed tiles: {wit:?}"
    );
    assert_eq!(wit[0].prefab, "pighouse");

    // Part 2: Real `dst_sim::Simulation` excludes non-networked server-only records (`has_network == false`).
    let Some(zip_path) = find_scripts_zip() else {
        skip_or_fail_live("F-004 R2 server-only entity test: scripts.zip not found locally");
        return;
    };
    let (mut sim, pg) =
        spawn_combat_sim_world_with_options(&zip_path, None, require_live_tests(), 768999, None)
            .unwrap();
    sim.step_tick().unwrap();

    // Create a server-only entity right next to Wilson (`visible=true`, `has_network=false`).
    sim.host()
        .lua()
        .load(
            r#"
            local e = CreateEntity()
            e.prefab = "secret_server_ctrl"
            e.entity:AddTransform()
            e.Transform:SetPosition(1.0, 0, 0)
            e:AddTag("hostile")
            e:AddTag("_combat")
            "#,
        )
        .exec()
        .unwrap();

    let v = extract_zero_cheat_view(&sim, pg).unwrap();
    assert!(
        !v.mobs.iter().any(|m| m.prefab == "secret_server_ctrl"),
        "F-004: non-networked server-only entity must not leak into mobs"
    );
    assert!(
        !v.hazards.iter().any(|h| h.prefab == "secret_server_ctrl"),
        "F-004: non-networked server-only entity must not leak into hazards"
    );
    assert!(
        !v.loot.iter().any(|l| l.prefab == "secret_server_ctrl"),
        "F-004: non-networked server-only entity must not leak into loot"
    );
    assert!(
        !v.witnessed_pois
            .iter()
            .any(|p| p.prefab == "secret_server_ctrl"),
        "F-004: non-networked server-only entity must not leak into witnessed_pois"
    );
    // Networked spider MUST still be visible!
    assert!(
        v.mobs.iter().any(|m| m.prefab == "spider"),
        "networked spider must remain visible"
    );
}

#[test]
fn test_f011_r2_combat_v2_multi_frame_stateful_differential_against_sibling_lua() {
    let rt = sibling_dst_mcp_root().join("mod/scripts/dst_mcp/combat_lua_runtime.lua");
    if !rt.is_file() {
        skip_or_fail_live("F-011 R2 multi-frame differential test: combat_lua_runtime.lua absent");
        return;
    }

    let lua = create_isolated_client_lua().unwrap();
    let rt_bytes = std::fs::read(&rt).unwrap();
    let rt_mod: mlua::Table = lua
        .load(&rt_bytes)
        .set_name("combat_lua_runtime.lua")
        .set_mode(mlua::ChunkMode::Text)
        .eval()
        .unwrap();
    let create_enc: mlua::Function = rt_mod.get("create_encoder").unwrap();
    let opts = lua.create_table().unwrap();
    opts.set("live_craft_guard", false).unwrap();
    let enc: mlua::Table = create_enc.call((lua.globals(), opts)).unwrap();
    let extract_fn: mlua::Function = enc.get("extract_frame").unwrap();

    let mut tracker = CombatV2ObsTracker::new();

    let mut view = ZeroCheatView::default();
    view.world.phase = "night".to_owned();
    view.world.day = 4.0;
    view.player.x = 0.0;
    view.player.z = 0.0;
    view.player.hp = 125.0;
    view.player.hunger = 110.0;
    view.player.sanity = 160.0;
    view.player.hands = Some("axe".to_owned());
    view.player.hands_pct = 0.8;
    view.player.head = Some("footballhat".to_owned());
    view.player.head_pct = 0.7;
    view.player.inv.free_slots = 8;
    view.player.inv.bulb_cnt = 4;
    view.clr16 = [12.0; 16];
    view.clr8 = [12.0; 8];

    // Mobs: spider (slot 0, transitions walk -> atk_pre -> atk -> idle),
    // rook (slot 1, enters atk_pre -> atk -> synthesizes derived `rook_lane_*`),
    // burning slurtle (slot 2, synthesizes derived `burn_shell_*` fire hazard),
    // monkey (slot 3, non-goal sp_id=24 -> verb_mask MUST be 0!),
    // minotaur (excluded completely from combat_v2!).
    view.mobs = vec![
        ClientEntitySnap {
            guid: Guid(601),
            prefab: "spider".to_owned(),
            x: 3.0,
            y: 0.0,
            z: 0.0,
            vx: -1.0,
            vz: 0.0,
            rot_rad: 0.0,
            phys_radius: 0.5,
            anim: "walk_loop".to_owned(),
            anim_frame: 1,
            tags: vec!["hostile".to_owned(), "monster".to_owned()],
            light_radius: 0.0,
            is_hostile: true,
            is_targeting_player: true,
            is_attacking: false,
            is_burning: false,
            is_sleeping: false,
            is_dead: false,
            can_see: true,
            can_attack: true,
        },
        ClientEntitySnap {
            guid: Guid(602),
            prefab: "rook".to_owned(),
            x: 10.0,
            y: 0.0,
            z: 0.0,
            vx: 0.0,
            vz: 0.0,
            rot_rad: std::f32::consts::PI,
            phys_radius: 1.5,
            anim: "idle".to_owned(),
            anim_frame: 0,
            tags: vec!["hostile".to_owned()],
            light_radius: 0.0,
            is_hostile: true,
            is_targeting_player: true,
            is_attacking: false,
            is_burning: false,
            is_sleeping: false,
            is_dead: false,
            can_see: true,
            can_attack: true,
        },
        ClientEntitySnap {
            guid: Guid(603),
            prefab: "slurtle".to_owned(),
            x: 5.0,
            y: 0.0,
            z: 4.0,
            vx: 0.0,
            vz: 0.0,
            rot_rad: 0.0,
            phys_radius: 0.7,
            anim: "idle".to_owned(),
            anim_frame: 0,
            tags: vec!["fire".to_owned()],
            light_radius: 0.0,
            is_hostile: false,
            is_targeting_player: false,
            is_attacking: false,
            is_burning: true,
            is_sleeping: false,
            is_dead: false,
            can_see: true,
            can_attack: true,
        },
        ClientEntitySnap {
            guid: Guid(604),
            prefab: "monkey".to_owned(),
            x: 6.0,
            y: 0.0,
            z: -3.0,
            vx: 0.0,
            vz: 0.0,
            rot_rad: 0.0,
            phys_radius: 0.5,
            anim: "idle".to_owned(),
            anim_frame: 0,
            tags: vec![],
            light_radius: 0.0,
            is_hostile: false,
            is_targeting_player: false,
            is_attacking: false,
            is_burning: false,
            is_sleeping: false,
            is_dead: false,
            can_see: true,
            can_attack: true,
        },
        ClientEntitySnap {
            guid: Guid(605),
            prefab: "minotaur".to_owned(),
            x: 4.0,
            y: 0.0,
            z: 1.0,
            vx: 0.0,
            vz: 0.0,
            rot_rad: 0.0,
            phys_radius: 1.75,
            anim: "walk_loop".to_owned(),
            anim_frame: 0,
            tags: vec!["epic".to_owned(), "hostile".to_owned()],
            light_radius: 0.0,
            is_hostile: true,
            is_targeting_player: true,
            is_attacking: false,
            is_burning: false,
            is_sleeping: false,
            is_dead: false,
            can_see: true,
            can_attack: true,
        },
    ];
    // Ground lantern at 2.0u needing fuel (`gl_pct = (4.0 - 3.0)/2.0 = 0.5`)
    view.hazards.push(ClientHazardSnap {
        guid: Guid(610),
        prefab: "lantern".to_owned(),
        x: -2.0,
        y: 0.0,
        z: 0.0,
        vx: 0.0,
        vz: 0.0,
        radius: 4.0,
        is_damaging: false,
        is_light_source: true,
        is_active_or_landed: true,
        is_interactable: true,
        is_destructible: false,
        can_see: true,
    });
    // Meat near burning slurtle (4.0, 4.0 -> within 3.5u of burn_shell at (5, 4) -> in_fire_danger=1!)
    // and contested by non-targeting monkey (within 10u of (6, -3) -> wait, dist(4,4 to 6,-3)=7.28 <= 10 -> contested=1!).
    view.loot.push(ClientLootSnap {
        guid: Guid(620),
        prefab: "meat".to_owned(),
        x: 4.0,
        y: 0.0,
        z: 4.0,
        stack_size: 1,
        can_see: true,
    });
    // Dropped footballhat in pickup range (kind=0).
    view.loot.push(ClientLootSnap {
        guid: Guid(621),
        prefab: "footballhat".to_owned(),
        x: 2.0,
        y: 0.0,
        z: 1.0,
        stack_size: 1,
        can_see: true,
    });

    let frames: [(f32, bool, bool, &str, bool, &str); 5] = [
        (0.0, false, true, "walk_loop", false, "idle"),
        (0.2, true, false, "walk_loop", false, "atk_pre"),
        (0.5, true, false, "atk_pre", true, "atk"),
        (0.9, false, false, "atk", true, "atk"),
        (1.5, false, true, "idle", false, "idle"),
    ];

    let mut obs_r = [0.0f32; COMBAT_V2_OBS_DIM];
    let mut mm_r = [0u8; COMBAT_V2_MOVE_ACTIONS];
    let mut vm_r = [0u8; COMBAT_V2_VERB_ACTIONS];

    for (f_idx, &(sim_t, p_atk, p_lit, sp_anim, sp_is_atk, rook_anim)) in frames.iter().enumerate() {
        view.world.sim_t = sim_t;
        view.world.tick = (sim_t * 30.0).round() as u64;
        view.player.attacking = p_atk;
        view.player.in_light = p_lit;
        view.player.light_val = if p_lit { 0.8 } else { 0.0 };
        view.mobs[0].anim = sp_anim.to_owned();
        view.mobs[0].is_attacking = sp_is_atk;
        view.mobs[1].anim = rook_anim.to_owned();

        tracker.encode_frame(&view, &mut obs_r, &mut mm_r, &mut vm_r);

        let frame_json = view.to_combat_frame_json(&[]);
        let frame_lua = dst_rl::lua_policy::json_to_lua(&lua, &frame_json).unwrap();
        let res: mlua::Table = extract_fn.call(frame_lua).unwrap();
        let obs_l_tbl: mlua::Table = res.get("obs").unwrap();
        let mm_l_tbl: mlua::Table = res.get("move_mask").unwrap();
        let vm_l_tbl: mlua::Table = res.get("verb_mask").unwrap();

        let mut diffs = Vec::new();
        for (i, &r_val) in obs_r.iter().enumerate() {
            let lv: f64 = obs_l_tbl.raw_get(i + 1).unwrap();
            let rv = f64::from(r_val);
            if (lv - rv).abs() > 1e-3 {
                diffs.push(format!("frame {f_idx} obs[{i}]: rust={rv:.5} lua={lv:.5}"));
            }
        }
        for (i, &r_val) in mm_r.iter().enumerate() {
            let lv: u8 = mm_l_tbl.raw_get(i + 1).unwrap();
            if lv != r_val {
                diffs.push(format!("frame {f_idx} move_mask[{i}]: rust={r_val} lua={lv}"));
            }
        }
        for (i, &r_val) in vm_r.iter().enumerate() {
            let lv: u8 = vm_l_tbl.raw_get(i + 1).unwrap();
            if lv != r_val {
                diffs.push(format!("frame {f_idx} verb_mask[{i}]: rust={r_val} lua={lv}"));
            }
        }
        assert!(
            diffs.is_empty(),
            "F-011 R2 multi-frame CombatV2 mismatches on frame {f_idx} ({}):\n{}",
            diffs.len(),
            diffs.join("\n")
        );
    }

    // Confirm non-trivial stateful features actually evolved (not stuck at 0.0!).
    // Frame 4: spider entered idle at 1.5 (state_elapsed=0), last attack rising edge at 0.5 -> 1.0s elapsed -> 1.0/6.0!
    assert!((obs_r[85 + 32] - (1.0 / 6.0)).abs() < 1e-3);
    // Meat loot (slot 1, offset 805 + 12 = 817): contested=1, edible=1, in_fire=1, age=1.5/10=0.15!
    assert_eq!(obs_r[817 + 8], 1.0, "meat contested_by_mob must be 1.0");
    assert_eq!(obs_r[817 + 9], 1.0, "meat edible_by_mobs must be 1.0");
    assert_eq!(obs_r[817 + 10], 1.0, "meat near burn_shell must have in_fire_danger=1.0");
    assert!((obs_r[817 + 11] - 0.15).abs() < 1e-3, "meat age_s/10 must be 0.15");
    // Monkey at mob slot 3 -> attack verb mask[23] MUST be 0!
    assert_eq!(vm_r[23], 0, "non-goal monkey sp_id=24 must not be attackable");
    // Minotaur excluded -> only 4 mob slots occupied (slot 4 empty)!
    assert_eq!(obs_r[85 + 4 * 33], 0.0, "minotaur must be excluded from combat_v2");
}

#[test]
fn test_f012_r2_ag_v2_multi_frame_leap_lock_and_equipment_differential_against_sibling_lua() {
    let rt = sibling_dst_mcp_root().join("mod/scripts/dst_mcp/ag_lua_runtime.lua");
    if !rt.is_file() {
        skip_or_fail_live("F-012 R2 multi-frame differential test: ag_lua_runtime.lua absent");
        return;
    }

    let lua = create_isolated_client_lua().unwrap();
    let rt_bytes = std::fs::read(&rt).unwrap();
    let rt_mod: mlua::Table = lua
        .load(&rt_bytes)
        .set_name("ag_lua_runtime.lua")
        .set_mode(mlua::ChunkMode::Text)
        .eval()
        .unwrap();
    let create_enc: mlua::Function = rt_mod.get("create_encoder").unwrap();
    let enc: mlua::Table = create_enc.call(lua.globals()).unwrap();
    let extract_fn: mlua::Function = enc.get("extract_frame").unwrap();

    let mut tracker = AgV2ObsTracker::new();

    let mut view = ZeroCheatView::default();
    view.world.is_caves = true;
    view.world.shard = "caves".to_owned();
    view.player.x = 0.0;
    view.player.z = 0.0;
    view.player.hp = 140.0;
    view.player.hunger = 130.0;
    view.player.sanity = 120.0;
    view.player.in_light = true;
    view.player.light_val = 0.7;
    // Non-footballhat equipment: empty hands + stowed `ruins_bat` + equipped `ruinshat` & `armorwood` + stowed `armorruins`!
    view.player.hands = None;
    view.player.hands_pct = 0.0;
    view.player.head = Some("ruinshat".to_owned());
    view.player.head_pct = 0.90;
    view.player.body = Some("armorwood".to_owned());
    view.player.body_pct = 0.75;
    view.player.inv.items = vec![
        dst_rl::ClientInvItem {
            guid: Some(10),
            prefab: "ruins_bat".to_owned(),
            count: 1,
            pct: 0.80,
        },
        dst_rl::ClientInvItem {
            guid: Some(11),
            prefab: "armorruins".to_owned(),
            count: 1,
            pct: 0.95,
        },
    ];
    view.player.inv.bulb_cnt = 3;
    view.clr16 = [10.0; 16];
    view.clr8 = [10.0; 8];

    view.mobs.push(ClientEntitySnap {
        guid: Guid(701),
        prefab: "minotaur".to_owned(),
        x: 8.0,
        y: 0.0,
        z: 0.0,
        vx: 0.0,
        vz: 0.0,
        rot_rad: std::f32::consts::PI,
        phys_radius: 1.75,
        anim: "jump_atk_pre".to_owned(),
        anim_frame: 0,
        tags: vec!["epic".to_owned(), "hostile".to_owned(), "phase2".to_owned()],
        light_radius: 0.0,
        is_hostile: true,
        is_targeting_player: true,
        is_attacking: false,
        is_burning: false,
        is_sleeping: false,
        is_dead: false,
        can_see: true,
        can_attack: true,
    });
    view.shadows.push(ClientEntitySnap {
        guid: Guid(702),
        prefab: "terrorbeak".to_owned(),
        x: -4.0,
        y: 0.0,
        z: 3.0,
        vx: 0.0,
        vz: 0.0,
        rot_rad: 0.0,
        phys_radius: 0.5,
        anim: "atk".to_owned(),
        anim_frame: 2,
        tags: vec!["hostile".to_owned()],
        light_radius: 0.0,
        is_hostile: true,
        is_targeting_player: true,
        is_attacking: true,
        is_burning: false,
        is_sleeping: false,
        is_dead: false,
        can_see: true,
        can_attack: true,
    });
    view.hazards.push(ClientHazardSnap {
        guid: Guid(703),
        prefab: "lantern".to_owned(),
        x: -1.5,
        y: 0.0,
        z: 0.0,
        vx: 0.0,
        vz: 0.0,
        radius: 4.0,
        is_damaging: false,
        is_light_source: true,
        is_active_or_landed: true,
        is_interactable: true,
        is_destructible: false,
        can_see: true,
    });
    view.hazards.push(ClientHazardSnap {
        guid: Guid(704),
        prefab: "dropperweb".to_owned(),
        x: 0.0,
        y: 0.0,
        z: 10.0,
        vx: 0.0,
        vz: 0.0,
        radius: 2.5,
        is_damaging: false,
        is_light_source: false,
        is_active_or_landed: true,
        is_interactable: false,
        is_destructible: false,
        can_see: true,
    });

    // 6 frames covering leap windup -> 1.00s lock -> leap flight with Wilson moving -> stun_loop -> stun_hit (unified timer!).
    let seq: [(f32, f32, f32, &str, bool); 6] = [
        (0.00, 0.0, 0.0, "jump_atk_pre", true),
        (0.60, 0.0, 0.0, "jump_atk_pre", true),
        (1.05, 0.0, 0.0, "jump_atk_pre", true),  // triggers leap_lock at (-2.0, 0.0)!
        (1.30, 0.0, 1.5, "jump_atk_loop", true), // Wilson dodges +Z; leap target stays (-2.0, 0.0)!
        (1.60, 0.0, 1.5, "stun_loop", false),    // leap unlocks, stun timer starts at 1.60
        (2.00, 0.0, 1.5, "stun_hit", false),     // unified with stun_loop -> ag_el = 0.40!
    ];

    let mut obs_r = [0.0f32; AG_V2_OBS_DIM];
    let mut mm_r = [0u8; AG_V2_MOVE_ACTIONS];
    let mut vm_r = [0u8; AG_V2_VERB_ACTIONS];

    let mut prev_t = 0.0f32;
    let mut prev_px = 0.0f32;
    let mut prev_pz = 0.0f32;

    for (f_idx, &(sim_t, px, pz, ag_anim, sh_atk)) in seq.iter().enumerate() {
        let dt = (sim_t - prev_t).max(0.0);
        view.world.sim_t = sim_t;
        view.player.vx = if f_idx > 0 && dt > 1e-3 {
            (px - prev_px) / dt
        } else {
            0.0
        };
        view.player.vz = if f_idx > 0 && dt > 1e-3 {
            (pz - prev_pz) / dt
        } else {
            0.0
        };
        view.player.x = px;
        view.player.z = pz;
        view.mobs[0].anim = ag_anim.to_owned();
        view.shadows[0].is_attacking = sh_atk;

        tracker.encode_frame(&view, &mut obs_r, &mut mm_r, &mut vm_r);

        let frame_json = view.to_ag_frame_json("r2_diff", &[]);
        let frame_lua = dst_rl::lua_policy::json_to_lua(&lua, &frame_json).unwrap();
        let res: mlua::Table = extract_fn.call(frame_lua).unwrap();
        let obs_l_tbl: mlua::Table = res.get("obs").unwrap();
        let mm_l_tbl: mlua::Table = res.get("move_mask").unwrap();
        let vm_l_tbl: mlua::Table = res.get("verb_mask").unwrap();

        let mut diffs = Vec::new();
        for (i, &r_val) in obs_r.iter().enumerate() {
            let lv: f64 = obs_l_tbl.raw_get(i + 1).unwrap();
            let rv = f64::from(r_val);
            if (lv - rv).abs() > 1e-3 {
                diffs.push(format!("frame {f_idx} obs[{i}]: rust={rv:.5} lua={lv:.5}"));
            }
        }
        for (i, &r_val) in mm_r.iter().enumerate() {
            let lv: u8 = mm_l_tbl.raw_get(i + 1).unwrap();
            if lv != r_val {
                diffs.push(format!("frame {f_idx} move_mask[{i}]: rust={r_val} lua={lv}"));
            }
        }
        for (i, &r_val) in vm_r.iter().enumerate() {
            let lv: u8 = vm_l_tbl.raw_get(i + 1).unwrap();
            if lv != r_val {
                diffs.push(format!("frame {f_idx} verb_mask[{i}]: rust={r_val} lua={lv}"));
            }
        }
        assert!(
            diffs.is_empty(),
            "F-012 R2 multi-frame AgV2 mismatches on frame {f_idx} ({}):\n{}",
            diffs.len(),
            diffs.join("\n")
        );

        // Explicit assertions on critical frames:
        if f_idx == 2 {
            assert!((obs_r[56] - 0.105).abs() < 1e-3, "ag_el at 1.05s");
            assert!((obs_r[57] - (-2.0 / 25.0)).abs() < 1e-3, "leap_tx locked at -2.0u");
            assert!((obs_r[95 + 6] - (1.05 / 2.0)).abs() < 1e-3, "shadow atk_el at 1.05s");
        } else if f_idx == 3 {
            // Leap locked target (-2.0, 0.0) relative to Wilson at (0.0, 1.5): (-2.0/25, -1.5/25)
            assert!((obs_r[57] - (-2.0 / 25.0)).abs() < 1e-3);
            assert!((obs_r[58] - (-1.5 / 25.0)).abs() < 1e-3);
        } else if f_idx == 5 {
            // Unified stun_loop -> stun_hit timer continuity: 2.00 - 1.60 = 0.40s -> 0.04!
            assert!((obs_r[56] - 0.04).abs() < 1e-3, "unified stun timer must continue");
            assert_eq!(obs_r[57], 0.0, "leap lock must clear after leaving jump_atk");
            assert_eq!(obs_r[58], 0.0);
        }

        prev_t = sim_t;
        prev_px = px;
        prev_pz = pz;
    }

    // Verify equipment normalization (ruins_bat 0.80, ruinshat 0.90, 3 total armor pieces = 0.75,
    // dropperweb at (0, 10) vs Wilson at (0, 1.5) -> 8.5/25 = 0.34).
    assert!((obs_r[14] - 0.80).abs() < 1e-3);
    assert!((obs_r[16] - 0.90).abs() < 1e-3);
    assert!((obs_r[17] - 0.75).abs() < 1e-3);
    assert!((obs_r[195] - (8.5 / 25.0)).abs() < 1e-3);
}

#[test]
fn test_f013_f014_r2_ground_lantern_refuel_pool_error_propagation_and_ag_attack_no_cancel() {
    let mut view = ZeroCheatView::default();
    view.player.inv.has_lantern_carried = false;
    view.player.inv.bulb_cnt = 3;
    view.hazards.push(ClientHazardSnap {
        guid: Guid(888),
        prefab: "lantern".to_owned(),
        x: 1.5,
        y: 0.0,
        z: 0.0,
        vx: 0.0,
        vz: 0.0,
        radius: 4.0, // gl_pct = (4.0 - 3.0) / 2.0 = 0.5 -> needs fuel!
        is_damaging: false,
        is_light_source: true,
        is_active_or_landed: true,
        is_interactable: true,
        is_destructible: false,
        can_see: true,
    });
    view.mobs.push(ClientEntitySnap {
        guid: Guid(889),
        prefab: "minotaur".to_owned(),
        x: 6.0,
        y: 0.0,
        z: 0.0,
        vx: 0.0,
        vz: 0.0,
        rot_rad: 0.0,
        phys_radius: 1.75,
        anim: "idle".to_owned(),
        anim_frame: 0,
        tags: vec!["epic".to_owned(), "hostile".to_owned()],
        light_radius: 0.0,
        is_hostile: true,
        is_targeting_player: true,
        is_attacking: false,
        is_burning: false,
        is_sleeping: false,
        is_dead: false,
        can_see: true,
        can_attack: true,
    });

    // F-013: Ground-lantern refuel emits `ControllerUseItemOnSceneFromInvTile` targeting Guid(888)
    // in BOTH `combat_v2` (verb 12) and `ag_v2` (verb 13)!
    let c_refuel =
        try_translate_combat_action(0, combat_verb::REFUEL_LANTERN, None, None, &view).unwrap();
    assert_eq!(
        c_refuel[1],
        ClientRpc::ControllerUseItemOnSceneFromInvTile {
            action: "ADDFUEL".to_owned(),
            item_prefab: "lightbulb".to_owned(),
            target: Some(Guid(888)),
        }
    );
    let ag_refuel = try_translate_ag_action(0, 13, &view).unwrap();
    assert_eq!(
        ag_refuel[1],
        ClientRpc::ControllerUseItemOnSceneFromInvTile {
            action: "ADDFUEL".to_owned(),
            item_prefab: "lightbulb".to_owned(),
            target: Some(Guid(888)),
        }
    );

    // Without any carried or nearby ground lantern needing fuel, REFUEL_LANTERN MUST return Err!
    let mut no_lantern_view = view.clone();
    no_lantern_view.hazards.clear();
    assert!(
        try_translate_combat_action(0, combat_verb::REFUEL_LANTERN, None, None, &no_lantern_view)
            .is_err()
    );
    assert!(try_translate_ag_action(0, 13, &no_lantern_view).is_err());

    // #79: AG attack verb 1 with visible minotaur MUST NOT emit a competing DirectWalking RPC!
    let ag_atk = try_translate_ag_action(1, 1, &view).unwrap();
    assert_eq!(ag_atk.len(), 1);
    assert!(matches!(
        &ag_atk[0],
        ClientRpc::LeftClick {
            action,
            target: Some(Guid(889)),
            ..
        } if action == "ATTACK"
    ));

    // F-013: SimPool::step propagates invalid verb error BEFORE mutating ANY worker!
    let mut pool = SimPool::new(SimPoolConfig {
        num_envs: 2,
        mode: PoolMode::CombatV2,
        base_seed: 42,
        ticks_per_step: 2,
        max_episode_steps: 20,
        latency: LatencyConfig::headless_zero(),
    })
    .unwrap();
    let pos0_before = pool.eval_player_pos(0).unwrap();
    let mut rews = [0.0f32; 2];
    let mut dones = [0u8; 2];
    assert!(pool.step(&[1, 1], &[0, 44], &mut rews, &mut dones).is_err());
    assert_eq!(
        pool.eval_player_pos(0).unwrap(),
        pos0_before,
        "F-013: env 0 must remain unmutated when env 1 has invalid verb"
    );
}

#[test]
fn test_f044_r2_oracle_strict_schema_and_missing_target_rejection() {
    // Empty per-target prediction `{}` MUST be rejected!
    let empty_target_obj = serde_json::json!({
        "backend": "pytorch_1to1",
        "shard": "surface",
        "taxonomy_hash": TAXONOMY_HASH,
        "predictions": { "poi_pigking": {} }
    });
    assert!(parse_map_predict_response(&empty_target_obj, "http", "surface", 10).is_err());

    // Non-array `peaks` MUST be rejected!
    let bad_peaks_type = serde_json::json!({
        "backend": "pytorch_1to1",
        "shard": "surface",
        "taxonomy_hash": TAXONOMY_HASH,
        "predictions": {
            "poi_pigking": { "peaks": "not_an_array", "ranked_frontiers": [] }
        }
    });
    assert!(parse_map_predict_response(&bad_peaks_type, "http", "surface", 10).is_err());

    // Non-array `ranked_frontiers` MUST be rejected!
    let bad_frontiers_type = serde_json::json!({
        "backend": "pytorch_1to1",
        "shard": "surface",
        "taxonomy_hash": TAXONOMY_HASH,
        "predictions": {
            "poi_pigking": { "peaks": [], "ranked_frontiers": 123 }
        }
    });
    assert!(parse_map_predict_response(&bad_frontiers_type, "http", "surface", 10).is_err());

    // Malformed 2-element heat cell MUST be rejected!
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

    // Valid response missing a requested target MUST fail `validate_requested_targets`!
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


// =========================================================================
// 9. Round 3 Codex Regression Suite (F-011, F-012, F-013, F-014, F-069)
// =========================================================================

#[test]
fn test_f011_r3_flight_sleeping_and_tag_precedence_differential_vs_sibling_lua() {
    let rt = sibling_dst_mcp_root().join("mod/scripts/dst_mcp/combat_lua_runtime.lua");
    if !rt.is_file() {
        skip_or_fail_live("F-011 R3 flight/sleeping differential test: combat_lua_runtime.lua absent");
        return;
    }

    let lua = create_isolated_client_lua().unwrap();
    let rt_bytes = std::fs::read(&rt).unwrap();
    let rt_mod: mlua::Table = lua
        .load(&rt_bytes)
        .set_name("combat_lua_runtime.lua")
        .set_mode(mlua::ChunkMode::Text)
        .eval()
        .unwrap();
    let create_enc: mlua::Function = rt_mod.get("create_encoder").unwrap();
    let opts = lua.create_table().unwrap();
    opts.set("live_craft_guard", false).unwrap();
    let enc: mlua::Table = create_enc.call((lua.globals(), opts)).unwrap();
    let extract_fn: mlua::Function = enc.get("extract_frame").unwrap();

    let mut tracker = CombatV2ObsTracker::new();
    let mut view = ZeroCheatView::default();
    view.player.hands = Some("axe".to_owned());
    view.player.inv.panflute_uses = 2;
    view.clr16 = [12.0; 16];

    // Mob 0: Bee transitioning walk_loop -> fly_loop -> flight_cycle -> idle_flight_loop (movement
    //        elapsed MUST NOT reset on walk_loop -> fly_loop -> flight_cycle!).
    // Mob 1: Sleeping spider (`is_sleeping = true` WITHOUT `"sleeping"` tag -> unified anim 6!).
    // Mob 2: Slurtle with `"hiding"` tag playing `"unhide"` -> unified anim 4 beats hiding (7)!
    // Mob 3: Mole (`sp_id = 18`) with `"noattack"` tag -> unified anim 8 and can_attack = 0!
    // Mob 4: Spider with `"invisible"` tag switching `"idle"` (8) -> `"atk_pre"` (2)!
    view.mobs = vec![
        ClientEntitySnap {
            guid: Guid(901),
            prefab: "bee".to_owned(),
            x: 3.0,
            y: 0.0,
            z: 0.0,
            vx: 2.0,
            vz: 0.0,
            rot_rad: 0.0,
            phys_radius: 0.3,
            anim: "walk_loop".to_owned(),
            anim_frame: 0,
            tags: vec!["hostile".to_owned()],
            light_radius: 0.0,
            is_hostile: true,
            is_targeting_player: true,
            is_attacking: false,
            is_burning: false,
            is_sleeping: false,
            is_dead: false,
            can_see: true,
            can_attack: true,
        },
        ClientEntitySnap {
            guid: Guid(902),
            prefab: "spider".to_owned(),
            x: 5.0,
            y: 0.0,
            z: 0.0,
            vx: 0.0,
            vz: 0.0,
            rot_rad: 0.0,
            phys_radius: 0.5,
            anim: "walk_loop".to_owned(),
            anim_frame: 0,
            tags: vec!["hostile".to_owned()],
            light_radius: 0.0,
            is_hostile: true,
            is_targeting_player: false,
            is_attacking: false,
            is_burning: false,
            is_sleeping: true,
            is_dead: false,
            can_see: true,
            can_attack: true,
        },
        ClientEntitySnap {
            guid: Guid(903),
            prefab: "slurtle".to_owned(),
            x: 7.0,
            y: 0.0,
            z: 0.0,
            vx: 0.0,
            vz: 0.0,
            rot_rad: 0.0,
            phys_radius: 0.7,
            anim: "unhide".to_owned(),
            anim_frame: 0,
            tags: vec!["hiding".to_owned()],
            light_radius: 0.0,
            is_hostile: false,
            is_targeting_player: false,
            is_attacking: false,
            is_burning: false,
            is_sleeping: false,
            is_dead: false,
            can_see: true,
            can_attack: true,
        },
        ClientEntitySnap {
            guid: Guid(904),
            prefab: "mole".to_owned(),
            x: 9.0,
            y: 0.0,
            z: 0.0,
            vx: 0.0,
            vz: 0.0,
            rot_rad: 0.0,
            phys_radius: 0.4,
            anim: "walk_loop".to_owned(),
            anim_frame: 0,
            tags: vec!["noattack".to_owned()],
            light_radius: 0.0,
            is_hostile: false,
            is_targeting_player: false,
            is_attacking: false,
            is_burning: false,
            is_sleeping: false,
            is_dead: false,
            can_see: true,
            can_attack: true,
        },
        ClientEntitySnap {
            guid: Guid(905),
            prefab: "spider".to_owned(),
            x: 11.0,
            y: 0.0,
            z: 0.0,
            vx: 0.0,
            vz: 0.0,
            rot_rad: 0.0,
            phys_radius: 0.5,
            anim: "idle".to_owned(),
            anim_frame: 0,
            tags: vec!["invisible".to_owned()],
            light_radius: 0.0,
            is_hostile: false,
            is_targeting_player: false,
            is_attacking: false,
            is_burning: false,
            is_sleeping: false,
            is_dead: false,
            can_see: true,
            can_attack: true,
        },
    ];

    let steps: [(f32, &str, &str); 4] = [
        (0.0, "walk_loop", "idle"),
        (0.5, "fly_loop", "idle"),
        (1.0, "flight_cycle", "atk_pre"),
        (1.5, "idle_flight_loop", "idle"),
    ];

    let mut obs_r = [0.0f32; COMBAT_V2_OBS_DIM];
    let mut mm_r = [0u8; COMBAT_V2_MOVE_ACTIONS];
    let mut vm_r = [0u8; COMBAT_V2_VERB_ACTIONS];

    for (idx, &(t, bee_anim, inv_anim)) in steps.iter().enumerate() {
        view.world.sim_t = t;
        view.mobs[0].anim = bee_anim.to_owned();
        view.mobs[4].anim = inv_anim.to_owned();

        tracker.encode_frame(&view, &mut obs_r, &mut mm_r, &mut vm_r);

        let frame_json = view.to_combat_frame_json(&[]);
        let frame_lua = dst_rl::lua_policy::json_to_lua(&lua, &frame_json).unwrap();
        let res: mlua::Table = extract_fn.call(frame_lua).unwrap();
        let obs_l_tbl: mlua::Table = res.get("obs").unwrap();
        let mm_l_tbl: mlua::Table = res.get("move_mask").unwrap();
        let vm_l_tbl: mlua::Table = res.get("verb_mask").unwrap();

        let mut diffs = Vec::new();
        for (i, &rv) in obs_r.iter().enumerate() {
            let lv: f64 = obs_l_tbl.raw_get(i + 1).unwrap();
            if (lv - f64::from(rv)).abs() > 1e-3 {
                diffs.push(format!("frame {idx} obs[{i}]: rust={rv:.5} lua={lv:.5}"));
            }
        }
        for (i, &rv) in mm_r.iter().enumerate() {
            let lv: u8 = mm_l_tbl.raw_get(i + 1).unwrap();
            if lv != rv {
                diffs.push(format!("frame {idx} mm[{i}]: rust={rv} lua={lv}"));
            }
        }
        for (i, &rv) in vm_r.iter().enumerate() {
            let lv: u8 = vm_l_tbl.raw_get(i + 1).unwrap();
            if lv != rv {
                diffs.push(format!("frame {idx} vm[{i}]: rust={rv} lua={lv}"));
            }
        }
        assert!(
            diffs.is_empty(),
            "F-011 R3 mismatches on frame {idx} ({}):\n{}",
            diffs.len(),
            diffs.join("\n")
        );

        if idx == 2 {
            // Bee moved continuously through walk_loop -> fly_loop -> flight_cycle for 1.0s (1.0/4.0 = 0.25)!
            assert_eq!(obs_r[85 + 16 + 1], 1.0, "flight_cycle must map to u_anim=1");
            assert!(
                (obs_r[85 + 26] - 0.25).abs() < 1e-3,
                "walk_loop->fly_loop->flight_cycle must NOT reset movement state_elapsed!"
            );
            // Sleeping spider (slot 1, base=118): u_anim=6 override even though anim='walk_loop'!
            assert_eq!(obs_r[118 + 16 + 6], 1.0);
            // Slurtle unhide (slot 2, base=151): u_anim=4 beats hiding tag!
            assert_eq!(obs_r[151 + 16 + 4], 1.0);
            // Mole noattack (slot 3, base=184): u_anim=8 and can_attack=0!
            assert_eq!(obs_r[184 + 16 + 8], 1.0);
            assert_eq!(obs_r[184 + 14], 0.0);
            // Invisible spider atk_pre (slot 4, base=217): u_anim=2 and can_attack=0!
            assert_eq!(obs_r[217 + 16 + 2], 1.0);
            assert_eq!(obs_r[217 + 14], 0.0);
        }
    }
}

#[test]
fn test_f012_r3_ag_v2_finite_diff_velocities_and_spider_dropper_parity_vs_sibling_lua() {
    let rt = sibling_dst_mcp_root().join("mod/scripts/dst_mcp/ag_lua_runtime.lua");
    if !rt.is_file() {
        skip_or_fail_live("F-012 R3 velocity/dropper differential test: ag_lua_runtime.lua absent");
        return;
    }

    let lua = create_isolated_client_lua().unwrap();
    let rt_bytes = std::fs::read(&rt).unwrap();
    let rt_mod: mlua::Table = lua
        .load(&rt_bytes)
        .set_name("ag_lua_runtime.lua")
        .set_mode(mlua::ChunkMode::Text)
        .eval()
        .unwrap();
    let create_enc: mlua::Function = rt_mod.get("create_encoder").unwrap();
    let enc: mlua::Table = create_enc.call(lua.globals()).unwrap();
    let extract_fn: mlua::Function = enc.get("extract_frame").unwrap();

    let mut tracker = AgV2ObsTracker::new();
    let mut view = ZeroCheatView::default();
    view.world.is_caves = true;
    view.world.shard = "caves".to_owned();
    view.player.hands = Some("hambat".to_owned());
    view.player.hands_pct = 0.9;
    view.clr8 = [10.0; 8];

    // Deliberately populate instantaneous vx/vz fields DIFFERENT from finite-difference deltas,
    // and put `spider_dropper` ONLY in `view.mobs` (matching `sim_bridge.rs`)!
    view.player.vx = 99.0;
    view.player.vz = -99.0;
    view.mobs.push(ClientEntitySnap {
        guid: Guid(951),
        prefab: "minotaur".to_owned(),
        x: 10.0,
        y: 0.0,
        z: 0.0,
        vx: -15.0,
        vz: 12.0,
        rot_rad: std::f32::consts::PI,
        phys_radius: 1.75,
        anim: "walk_loop".to_owned(),
        anim_frame: 0,
        tags: vec!["epic".to_owned(), "hostile".to_owned()],
        light_radius: 0.0,
        is_hostile: true,
        is_targeting_player: true,
        is_attacking: false,
        is_burning: false,
        is_sleeping: false,
        is_dead: false,
        can_see: true,
        can_attack: true,
    });
    view.mobs.push(ClientEntitySnap {
        guid: Guid(952),
        prefab: "spider_dropper".to_owned(),
        x: 4.0,
        y: 0.0,
        z: 3.0,
        vx: 0.0,
        vz: 0.0,
        rot_rad: 0.5,
        phys_radius: 0.5,
        anim: "walk_loop".to_owned(),
        anim_frame: 0,
        tags: vec!["hostile".to_owned()],
        light_radius: 0.0,
        is_hostile: true,
        is_targeting_player: true,
        is_attacking: false,
        is_burning: false,
        is_sleeping: false,
        is_dead: false,
        can_see: true,
        can_attack: true,
    });

    let mut obs_r = [0.0f32; AG_V2_OBS_DIM];
    let mut mm_r = [0u8; AG_V2_MOVE_ACTIONS];
    let mut vm_r = [0u8; AG_V2_VERB_ACTIONS];

    let frames: [(f32, f32, f32, f32, f32); 3] = [
        (1.00, 0.0, 0.0, 10.0, 0.0),   // first sight: BOTH player & AG velocities MUST be 0.0!
        (1.25, 1.0, -0.5, 7.0, 1.5),   // dt=0.25 -> pvx=4.0, pvz=-2.0, ag_vx=-12.0, ag_vz=6.0!
        (1.50, 4.0, -3.5, 0.0, 9.0),   // clamped: pvx=6.0, pvz=-6.0, ag_vx=-18.0, ag_vz=18.0!
    ];

    for (idx, &(sim_t, px, pz, agx, agz)) in frames.iter().enumerate() {
        view.world.sim_t = sim_t;
        view.player.x = px;
        view.player.z = pz;
        view.mobs[0].x = agx;
        view.mobs[0].z = agz;

        tracker.encode_frame(&view, &mut obs_r, &mut mm_r, &mut vm_r);

        let frame_json = view.to_ag_frame_json("r3_fd", &[]);
        let frame_lua = dst_rl::lua_policy::json_to_lua(&lua, &frame_json).unwrap();
        let res: mlua::Table = extract_fn.call(frame_lua).unwrap();
        let obs_l_tbl: mlua::Table = res.get("obs").unwrap();
        let mm_l_tbl: mlua::Table = res.get("move_mask").unwrap();
        let vm_l_tbl: mlua::Table = res.get("verb_mask").unwrap();

        let mut diffs = Vec::new();
        for (i, &rv) in obs_r.iter().enumerate() {
            let lv: f64 = obs_l_tbl.raw_get(i + 1).unwrap();
            if (lv - f64::from(rv)).abs() > 1e-3 {
                diffs.push(format!("frame {idx} obs[{i}]: rust={rv:.5} lua={lv:.5}"));
            }
        }
        for (i, &rv) in mm_r.iter().enumerate() {
            let lv: u8 = mm_l_tbl.raw_get(i + 1).unwrap();
            if lv != rv {
                diffs.push(format!("frame {idx} mm[{i}]: rust={rv} lua={lv}"));
            }
        }
        for (i, &rv) in vm_r.iter().enumerate() {
            let lv: u8 = vm_l_tbl.raw_get(i + 1).unwrap();
            if lv != rv {
                diffs.push(format!("frame {idx} vm[{i}]: rust={rv} lua={lv}"));
            }
        }
        assert!(
            diffs.is_empty(),
            "F-012 R3 mismatches on frame {idx} ({}):\n{}",
            diffs.len(),
            diffs.join("\n")
        );

        // Verify spider_dropper is encoded in BOTH native obs[172] & verb_mask[16] & JSON!
        assert_eq!(obs_r[172], 1.0, "spider_dropper must populate obs[172]");
        assert_eq!(vm_r[16], 1, "ATTACK_SPIDER verb mask must be 1");
        if idx == 0 {
            assert_eq!(obs_r[3], 0.0, "first-sight player vx must be 0.0");
            assert_eq!(obs_r[42], 0.0, "first-sight Guardian vx must be 0.0");
        } else if idx == 1 {
            assert!((obs_r[3] - (4.0 / 6.0)).abs() < 1e-3);
            assert!((obs_r[4] - (-2.0 / 6.0)).abs() < 1e-3);
            assert!((obs_r[42] - (-12.0 / 18.0)).abs() < 1e-3);
            assert!((obs_r[43] - (6.0 / 18.0)).abs() < 1e-3);
        }
    }
}

#[test]
fn test_f013_r3_airborne_landed_and_multi_lantern_refuel_mask_translator_agreement() {
    let mut view = ZeroCheatView::default();
    view.player.inv.has_lantern_carried = false;
    view.player.inv.bulb_cnt = 3;

    let mut obs_c = [0.0f32; COMBAT_V2_OBS_DIM];
    let mut mm_c = [0u8; COMBAT_V2_MOVE_ACTIONS];
    let mut vm_c = [0u8; COMBAT_V2_VERB_ACTIONS];
    let mut obs_a = [0.0f32; AG_V2_OBS_DIM];
    let mut mm_a = [0u8; AG_V2_MOVE_ACTIONS];
    let mut vm_a = [0u8; AG_V2_VERB_ACTIONS];

    // Case 1: Airborne lantern (`is_active_or_landed = false`, dist=2u, radius=4.0)
    // BOTH encoders MUST set refuel mask = 0 AND BOTH translators MUST return Err!
    view.hazards = vec![ClientHazardSnap {
        guid: Guid(961),
        prefab: "lantern".to_owned(),
        x: 2.0,
        y: 0.0,
        z: 0.0,
        vx: 0.0,
        vz: 0.0,
        radius: 4.0,
        is_damaging: false,
        is_light_source: true,
        is_active_or_landed: false,
        is_interactable: true,
        is_destructible: false,
        can_see: true,
    }];
    view.encode_combat_v2(&mut obs_c, &mut mm_c, &mut vm_c);
    view.encode_ag_v2(&mut obs_a, &mut mm_a, &mut vm_a);
    assert_eq!(vm_c[combat_verb::REFUEL_LANTERN as usize], 0);
    assert_eq!(vm_a[13], 0);
    assert!(try_translate_combat_action(0, combat_verb::REFUEL_LANTERN, None, None, &view).is_err());
    assert!(try_translate_ag_action(0, 13, &view).is_err());

    // Case 2: Landed lantern (`is_active_or_landed = true`, dist=2u, radius=4.0)
    // BOTH encoders MUST set refuel mask = 1 AND BOTH translators MUST target Guid(961)!
    view.hazards[0].is_active_or_landed = true;
    view.encode_combat_v2(&mut obs_c, &mut mm_c, &mut vm_c);
    view.encode_ag_v2(&mut obs_a, &mut mm_a, &mut vm_a);
    assert_eq!(vm_c[combat_verb::REFUEL_LANTERN as usize], 1);
    assert_eq!(vm_a[13], 1);
    let rc = try_translate_combat_action(0, combat_verb::REFUEL_LANTERN, None, None, &view).unwrap();
    let ra = try_translate_ag_action(0, 13, &view).unwrap();
    assert_eq!(
        rc[1],
        ClientRpc::ControllerUseItemOnSceneFromInvTile {
            action: "ADDFUEL".to_owned(),
            item_prefab: "lightbulb".to_owned(),
            target: Some(Guid(961)),
        }
    );
    assert_eq!(ra[1], rc[1]);

    // Case 3: Two landed lanterns — nearest (1.0u, Guid 962) is FULL (`radius = 5.0 -> pct = 1.0`),
    // second (2.5u, Guid 963) needs fuel (`radius = 4.0 -> pct = 0.5`).
    // CombatV2 scans all nearby lanterns -> mask=1 & targets Guid(963).
    // AgV2 checks primary (nearest) lantern -> mask=0 & translator returns Err (100% agreement!).
    view.hazards = vec![
        ClientHazardSnap {
            guid: Guid(962),
            prefab: "lantern".to_owned(),
            x: 1.0,
            y: 0.0,
            z: 0.0,
            vx: 0.0,
            vz: 0.0,
            radius: 5.0,
            is_damaging: false,
            is_light_source: true,
            is_active_or_landed: true,
            is_interactable: true,
            is_destructible: false,
            can_see: true,
        },
        ClientHazardSnap {
            guid: Guid(963),
            prefab: "lantern".to_owned(),
            x: 2.5,
            y: 0.0,
            z: 0.0,
            vx: 0.0,
            vz: 0.0,
            radius: 4.0,
            is_damaging: false,
            is_light_source: true,
            is_active_or_landed: true,
            is_interactable: true,
            is_destructible: false,
            can_see: true,
        },
    ];
    view.encode_combat_v2(&mut obs_c, &mut mm_c, &mut vm_c);
    view.encode_ag_v2(&mut obs_a, &mut mm_a, &mut vm_a);
    assert_eq!(vm_c[combat_verb::REFUEL_LANTERN as usize], 1);
    let rc2 = try_translate_combat_action(0, combat_verb::REFUEL_LANTERN, None, None, &view).unwrap();
    assert_eq!(
        rc2[1],
        ClientRpc::ControllerUseItemOnSceneFromInvTile {
            action: "ADDFUEL".to_owned(),
            item_prefab: "lightbulb".to_owned(),
            target: Some(Guid(963)),
        }
    );
    assert_eq!(vm_a[13], 0);
    assert!(try_translate_ag_action(0, 13, &view).is_err());
}

#[test]
fn test_f014_r3_noattack_and_invisible_mobs_rejected_across_bridge_masks_and_target_id() {
    let view = ZeroCheatView {
        mobs: vec![
            ClientEntitySnap {
                guid: Guid(971),
                prefab: "spider".to_owned(),
                x: 3.0,
                y: 0.0,
                z: 0.0,
                vx: 0.0,
                vz: 0.0,
                rot_rad: 0.0,
                phys_radius: 0.5,
                anim: "idle".to_owned(),
                anim_frame: 0,
                tags: vec!["hostile".to_owned(), "noattack".to_owned()],
                light_radius: 0.0,
                is_hostile: true,
                is_targeting_player: true,
                is_attacking: false,
                is_burning: false,
                is_sleeping: false,
                is_dead: false,
                can_see: true,
                can_attack: true, // even if caller sets true, canonical predicate MUST reject `noattack`!
            },
            ClientEntitySnap {
                guid: Guid(972),
                prefab: "spider".to_owned(),
                x: 4.0,
                y: 0.0,
                z: 0.0,
                vx: 0.0,
                vz: 0.0,
                rot_rad: 0.0,
                phys_radius: 0.5,
                anim: "idle".to_owned(),
                anim_frame: 0,
                tags: vec!["hostile".to_owned(), "invisible".to_owned()],
                light_radius: 0.0,
                is_hostile: true,
                is_targeting_player: true,
                is_attacking: false,
                is_burning: false,
                is_sleeping: false,
                is_dead: false,
                can_see: true,
                can_attack: true,
            },
        ],
        ..ZeroCheatView::default()
    };

    assert!(!view.is_combat_v2_attack_eligible(Guid(971)));
    assert!(!view.is_combat_v2_attack_eligible(Guid(972)));
    assert!(try_translate_combat_action(0, 20, Some("971"), None, &view).is_err());
    assert!(try_translate_combat_action(0, 20, Some("972"), None, &view).is_err());

    let mut obs_c = [0.0f32; COMBAT_V2_OBS_DIM];
    let mut mm_c = [0u8; COMBAT_V2_MOVE_ACTIONS];
    let mut vm_c = [0u8; COMBAT_V2_VERB_ACTIONS];
    view.encode_combat_v2(&mut obs_c, &mut mm_c, &mut vm_c);
    assert_eq!(vm_c[20], 0);
    assert_eq!(vm_c[21], 0);
    let fj = view.to_combat_frame_json(&[]);
    assert_eq!(fj["mobs"][0]["can_attack"], false);
    assert_eq!(fj["mobs"][1]["can_attack"], false);

    // Real Simulation bridge: adding `noattack` tag to live spider clears `can_attack` and rejects target_id.
    let Some(zip_path) = find_scripts_zip() else {
        skip_or_fail_live("F-014 R3 real-sim noattack test: scripts.zip not found locally");
        return;
    };
    let (mut sim, pg) =
        spawn_combat_sim_world_with_options(&zip_path, None, require_live_tests(), 768999, None)
            .unwrap();
    sim.step_tick().unwrap();
    let spider_guid: u32 = sim
        .host()
        .lua()
        .load(
            r#"
            for _, e in pairs(Ents) do
                if e.prefab == "spider" then
                    e:AddTag("noattack")
                    return e.GUID
                end
            end
            return 0
            "#,
        )
        .eval()
        .unwrap();
    assert!(spider_guid > 0);
    let v = extract_zero_cheat_view(&sim, pg).unwrap();
    let sp = v.mobs.iter().find(|m| m.guid == Guid(spider_guid)).unwrap();
    assert!(sp.tags.iter().any(|t| t == "noattack"));
    assert!(!sp.can_attack, "F-014: bridge must clear can_attack on noattack tag");
    assert!(try_translate_combat_action(0, 20, Some(&spider_guid.to_string()), None, &v).is_err());
}

#[test]
fn test_f069_r3_empty_mapunet_replan_enqueues_stop_walking() {
    let Some(zip_path) = find_scripts_zip() else {
        skip_or_fail_live("F-069 empty MapUNet replan test: scripts.zip not found locally");
        return;
    };
    let (mut sim, pg) =
        spawn_combat_sim_world_with_options(&zip_path, None, require_live_tests(), 768999, None)
            .unwrap();

    // Scripted oracle: query 1 returns a valid waypoint at (+40, 0), queries 2+ return empty predictions!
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
        &mut sim,
        pg,
        &mut oracle,
        "poi_pigking",
        LatencyConfig::headless_zero(),
        77,
        10, // steps 0..4 walk east (5 steps * 4 ticks = 20 ticks ~ 4.0u), step 5 replans empty -> StopWalking!
        4,
        5,
    )
    .unwrap();
    assert!(sum.oracle_queries >= 2);
    assert!(sum.last_top_frontier.is_none());
    let end_view = extract_zero_cheat_view(&sim, pg).unwrap();
    assert!(
        !end_view.player.moving && end_view.player.vx.abs() < 0.05 && end_view.player.vz.abs() < 0.05,
        "F-069: Wilson must stop walking after an empty replan clears last_top_frontier (moving={}, vel=({}, {}))",
        end_view.player.moving,
        end_view.player.vx,
        end_view.player.vz
    );
    // Confirm Wilson walked during steps 0..4 (around ~4u) and did NOT keep drifting all 10 steps (~8u)!
    assert!(
        sum.travel_distance_u > 2.0 && sum.travel_distance_u < 6.0,
        "F-069: expected Wilson to walk ~4u then stop on empty replan, walked {:.2}u",
        sum.travel_distance_u
    );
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

#[test]
fn test_f053_and_104_anim_catalog_rejects_missing_or_empty_data_dir_and_covers_offline_wilson() {
    use dst_anim::Facing;
    use dst_core::klei_hash;
    use dst_rl::load_rl_anim_catalog;
    use dst_world::ShardKind;

    // F-071: Exclusively created unique temp dir with scoped RAII cleanup; never touches any
    // shared/pre-existing temp directory.
    let owned_dir = OwnedTempDir::create_unique("dst_rl_empty_data_dir");

    // Missing directory (nonexistent child inside exclusively owned parent) must fail loudly.
    let missing = owned_dir.path().join("definitely_missing_subdir");
    let err = load_rl_anim_catalog(Some(&missing), false, 1, ShardKind::Surface).unwrap_err();
    assert!(
        err.to_string().contains("does not exist"),
        "expected missing dir error, got: {err}"
    );

    // Existing empty directory (0 anim zips) must also fail loudly.
    let err_empty =
        load_rl_anim_catalog(Some(owned_dir.path()), false, 1, ShardKind::Surface).unwrap_err();
    assert!(
        err_empty.to_string().contains("no DST animation clips found"),
        "expected empty anim catalog error, got: {err_empty}"
    );

    // Loaded catalog (real Steam `data/anim/` when `DST_DATA_DIR` is set, or offline fallback
    // otherwise) covers key `#104` clips (`item_in`, `idle_wilson`, `hit_darkness`, `corpse`,
    // `pickup`, `give`, `build_pre`, `ghost/appear`, `rook/jump_atk_pre`).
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
        assert!(
            cat.resolve_clip(klei_hash(bank), klei_hash(clip), Facing::Down)
                .is_some(),
            "#104 anim catalog missing required clip {bank}/{clip}"
        );
    }
}

#[test]
fn test_f013_r4_refuel_requires_bulbs_item_eligibility_and_normalized_equipped_lantern_ag_lua() {
    let mut view = ZeroCheatView::default();
    view.player.inv.has_lantern_carried = false;
    view.player.inv.lantern_pct = 0.0;
    view.player.inv.bulb_cnt = 0;
    view.hazards.push(ClientHazardSnap {
        guid: Guid(981),
        prefab: "lantern".to_owned(),
        x: 2.0,
        y: 0.0,
        z: 0.0,
        vx: 0.0,
        vz: 0.0,
        radius: 4.0, // gl_pct = 0.5 -> needs fuel, landed, within 3.2u
        is_damaging: false,
        is_light_source: true,
        is_active_or_landed: true,
        is_interactable: true,
        is_destructible: false,
        can_see: true,
    });

    let mut obs_c = [0.0f32; COMBAT_V2_OBS_DIM];
    let mut mm_c = [0u8; COMBAT_V2_MOVE_ACTIONS];
    let mut vm_c = [0u8; COMBAT_V2_VERB_ACTIONS];
    let mut obs_a = [0.0f32; AG_V2_OBS_DIM];
    let mut mm_a = [0u8; AG_V2_MOVE_ACTIONS];
    let mut vm_a = [0u8; AG_V2_VERB_ACTIONS];

    // 1. Zero bulbs: BOTH masks == 0 AND BOTH translators MUST fail loudly!
    view.encode_combat_v2(&mut obs_c, &mut mm_c, &mut vm_c);
    view.encode_ag_v2(&mut obs_a, &mut mm_a, &mut vm_a);
    assert_eq!(vm_c[combat_verb::REFUEL_LANTERN as usize], 0);
    assert_eq!(vm_a[13], 0);
    assert!(try_translate_combat_action(0, combat_verb::REFUEL_LANTERN, None, None, &view).is_err());
    assert!(try_translate_ag_action(0, 13, &view).is_err());

    // 2. With bulbs, blocked player item-use states (busy, attacking, crafting, dead) MUST also
    // disable BOTH masks and fail BOTH translators!
    view.player.inv.bulb_cnt = 2;
    for mutate in [
        (|v: &mut ZeroCheatView| v.player.busy = true) as fn(&mut ZeroCheatView),
        |v| v.player.attacking = true,
        |v| v.player.anim = "build_pre".to_owned(),
        |v| v.player.alive = false,
    ] {
        let mut blocked = view.clone();
        mutate(&mut blocked);
        blocked.encode_combat_v2(&mut obs_c, &mut mm_c, &mut vm_c);
        blocked.encode_ag_v2(&mut obs_a, &mut mm_a, &mut vm_a);
        assert_eq!(vm_c[combat_verb::REFUEL_LANTERN as usize], 0);
        assert_eq!(vm_a[13], 0);
        assert!(
            try_translate_combat_action(0, combat_verb::REFUEL_LANTERN, None, None, &blocked)
                .is_err()
        );
        assert!(try_translate_ag_action(0, 13, &blocked).is_err());
    }

    // 3. Full equipped lantern (`hands = "lantern"`, `hands_pct = 1.0`) with raw `inv.lantern_pct = 0.0`
    // and no ground lantern: carried state normalizes to `(true, 1.0)` across native encoder,
    // translator, AND `to_ag_frame_json` + unmodified sibling `ag_lua_runtime.lua`!
    let mut eq_full = ZeroCheatView::default();
    eq_full.world.sim_t = 1.0;
    eq_full.world.tick = 30;
    eq_full.player.hands = Some("lantern".to_owned());
    eq_full.player.hands_pct = 1.0;
    eq_full.player.inv.has_lantern_carried = false;
    eq_full.player.inv.lantern_pct = 0.0;
    eq_full.player.inv.bulb_cnt = 3;

    assert_eq!(eq_full.carried_lantern_state(), (true, 1.0));
    eq_full.encode_ag_v2(&mut obs_a, &mut mm_a, &mut vm_a);
    assert!((obs_a[15] - 1.0).abs() < 1e-6);
    assert_eq!(vm_a[13], 0);
    assert!(try_translate_ag_action(0, 13, &eq_full).is_err());

    let fj = eq_full.to_ag_frame_json("f013_r4", &[]);
    assert_eq!(fj["p"]["has_lantern"], true);
    assert!((fj["p"]["lantern_pct"].as_f64().unwrap() - 1.0).abs() < 1e-6);

    let rt_path = sibling_dst_mcp_root().join("mod/scripts/dst_mcp/ag_lua_runtime.lua");
    if rt_path.is_file() {
        let lua = dst_rl::create_isolated_client_lua().unwrap();
        let src = std::fs::read_to_string(&rt_path).unwrap();
        let rt: mlua::Table = lua.load(&src).set_name("ag_lua_runtime.lua").eval().unwrap();
        let create_enc: mlua::Function = rt.get("create_encoder").unwrap();
        let enc: mlua::Table = create_enc.call(lua.globals()).unwrap();
        dst_rl::lua_policy::install_ag_3d_chest_mask_gate(&lua, &enc).unwrap();
        let extract_fn: mlua::Function = enc.get("extract_frame").unwrap();
        let frame_lua = dst_rl::lua_policy::json_to_lua(&lua, &fj).unwrap();
        let res: mlua::Table = extract_fn.call(frame_lua).unwrap();
        let obs_l: mlua::Table = res.get("obs").unwrap();
        let vm_l: mlua::Table = res.get("verb_mask").unwrap();
        let lua_vm13: u8 = vm_l.raw_get(14).unwrap();
        assert_eq!(
            lua_vm13, 0,
            "F-013: sibling ag_lua_runtime.lua must NOT advertise REFUEL_LANTERN for full equipped lantern"
        );
        for (i, &rv) in obs_a.iter().enumerate() {
            let lv: f64 = obs_l.raw_get(i + 1).unwrap();
            assert!(
                (lv - f64::from(rv)).abs() < 1e-3,
                "F-013 obs[{i}] mismatch: rust={rv} lua={lv}"
            );
        }
        for (i, &rv) in vm_a.iter().enumerate() {
            let lv: u8 = vm_l.raw_get(i + 1).unwrap();
            assert_eq!(lv, rv, "F-013 vm[{i}] mismatch: rust={rv} lua={lv}");
        }
    } else {
        skip_or_fail_live("F-013 R4 AG Lua check: sibling ag_lua_runtime.lua not found");
    }
}

#[test]
fn test_f014_r4_ag_lua_and_native_reject_noattack_and_invisible_guardian() {
    for blocked_tag in ["noattack", "invisible"] {
        let mut view = ZeroCheatView::default();
        view.world.sim_t = 2.0;
        view.world.tick = 60;
        view.player.in_light = true;
        view.player.hands = Some("hambat".to_owned());
        view.player.hands_pct = 1.0;
        view.player.inv.hambat_cnt = 1;
        view.player.inv.hambat_pct = 1.0;
        view.mobs.push(ClientEntitySnap {
            guid: Guid(991),
            prefab: "minotaur".to_owned(),
            x: 5.0,
            y: 0.0,
            z: 0.0,
            vx: 0.0,
            vz: 0.0,
            rot_rad: 0.0,
            phys_radius: 1.75,
            anim: "idle".to_owned(),
            anim_frame: 0,
            tags: vec!["epic".to_owned(), "hostile".to_owned(), blocked_tag.to_owned()],
            light_radius: 0.0,
            is_hostile: true,
            is_targeting_player: true,
            is_attacking: false,
            is_burning: false,
            is_sleeping: false,
            is_dead: false,
            can_see: true,
            can_attack: true, // canonical predicate MUST override on noattack/invisible!
        });

        let mut obs_r = [0.0f32; AG_V2_OBS_DIM];
        let mut mm_r = [0u8; AG_V2_MOVE_ACTIONS];
        let mut vm_r = [0u8; AG_V2_VERB_ACTIONS];
        let mut tracker = AgV2ObsTracker::new();
        tracker.encode_frame(&view, &mut obs_r, &mut mm_r, &mut vm_r);

        // Guardian stays visible in obs[36..59], while ATTACK_AG (verb 1) is masked off!
        assert_eq!(obs_r[36], 1.0, "visible {blocked_tag} Guardian remains in obs[36]");
        assert_eq!(vm_r[1], 0, "F-014: native ATTACK_AG must be 0 for {blocked_tag} Guardian");

        // Translator must never emit LeftClick(ATTACK) for verb 1.
        let rpcs = try_translate_ag_action(0, 1, &view).unwrap();
        assert!(
            !rpcs.iter().any(|r| matches!(r, ClientRpc::LeftClick { action, .. } if action == "ATTACK")),
            "F-014: translator emitted ATTACK for {blocked_tag} Guardian: {rpcs:?}"
        );

        let fj = view.to_ag_frame_json("f014_r4", &[]);
        assert_eq!(fj["ag"]["can_see"], false);
        assert_eq!(fj["ag"]["can_hit"], false);

        let rt_path = sibling_dst_mcp_root().join("mod/scripts/dst_mcp/ag_lua_runtime.lua");
        if rt_path.is_file() {
            let lua = dst_rl::create_isolated_client_lua().unwrap();
            let src = std::fs::read_to_string(&rt_path).unwrap();
            let rt: mlua::Table = lua.load(&src).set_name("ag_lua_runtime.lua").eval().unwrap();
            let create_enc: mlua::Function = rt.get("create_encoder").unwrap();
            let enc: mlua::Table = create_enc.call(lua.globals()).unwrap();
            let extract_fn: mlua::Function = enc.get("extract_frame").unwrap();
            let frame_lua = dst_rl::lua_policy::json_to_lua(&lua, &fj).unwrap();
            let res: mlua::Table = extract_fn.call(frame_lua).unwrap();
            let obs_l: mlua::Table = res.get("obs").unwrap();
            let vm_l: mlua::Table = res.get("verb_mask").unwrap();
            let lua_attack_ag: u8 = vm_l.raw_get(2).unwrap();
            assert_eq!(
                lua_attack_ag, 0,
                "F-014: sibling ag_lua_runtime.lua must disable ATTACK_AG for {blocked_tag} Guardian"
            );
            for (i, &rv) in obs_r.iter().enumerate() {
                let lv: f64 = obs_l.raw_get(i + 1).unwrap();
                assert!(
                    (lv - f64::from(rv)).abs() < 1e-3,
                    "F-014 ({blocked_tag}) obs[{i}] mismatch: rust={rv} lua={lv}"
                );
            }
            for (i, &rv) in vm_r.iter().enumerate() {
                let lv: u8 = vm_l.raw_get(i + 1).unwrap();
                assert_eq!(lv, rv, "F-014 ({blocked_tag}) vm[{i}] mismatch: rust={rv} lua={lv}");
            }
        } else {
            skip_or_fail_live("F-014 R4 AG Lua check: sibling ag_lua_runtime.lua not found");
        }
    }
}

#[test]
fn test_f072_r4_ag_tracker_same_frame_idempotent_and_masked_pool_reset_preserves_untouched_envs() {
    // Part 1: Direct AgV2ObsTracker same-frame re-encode idempotency.
    let mut tracker = AgV2ObsTracker::new();
    let mut view = ZeroCheatView::default();
    view.world.tick = 0;
    view.world.sim_t = 0.0;
    view.player.x = 0.0;
    view.player.z = 0.0;
    view.mobs.push(ClientEntitySnap {
        guid: Guid(500),
        prefab: "minotaur".to_owned(),
        x: 10.0,
        y: 0.0,
        z: 0.0,
        vx: 0.0,
        vz: 0.0,
        rot_rad: 0.0,
        phys_radius: 1.75,
        anim: "run_loop".to_owned(),
        anim_frame: 0,
        tags: vec!["epic".to_owned(), "hostile".to_owned()],
        light_radius: 0.0,
        is_hostile: true,
        is_targeting_player: true,
        is_attacking: false,
        is_burning: false,
        is_sleeping: false,
        is_dead: false,
        can_see: true,
        can_attack: true,
    });
    let mut obs1 = [0.0f32; AG_V2_OBS_DIM];
    let mut mm1 = [0u8; AG_V2_MOVE_ACTIONS];
    let mut vm1 = [0u8; AG_V2_VERB_ACTIONS];
    tracker.encode_frame(&view, &mut obs1, &mut mm1, &mut vm1);

    // Advance one delivered frame (`dt = 0.1s`): player moves +0.5u in X (vx=+5.0), AG moves -1.0u (vx=-10.0).
    view.world.tick = 3;
    view.world.sim_t = 0.1;
    view.player.x = 0.5;
    view.mobs[0].x = 9.0;
    tracker.encode_frame(&view, &mut obs1, &mut mm1, &mut vm1);
    assert!((obs1[3] - (5.0 / 6.0)).abs() < 1e-4);
    assert!((obs1[42] - (-10.0 / 18.0)).abs() < 1e-4);

    // Re-encoding the exact same delivered frame MUST be bit-for-bit identical (no velocity zeroing!).
    let mut obs2 = [0.0f32; AG_V2_OBS_DIM];
    let mut mm2 = [0u8; AG_V2_MOVE_ACTIONS];
    let mut vm2 = [0u8; AG_V2_VERB_ACTIONS];
    tracker.encode_frame(&view, &mut obs2, &mut mm2, &mut vm2);
    assert_eq!(obs1, obs2, "F-072: re-encoding same delivered frame mutated obs");
    assert_eq!(mm1, mm2);
    assert_eq!(vm1, vm2);

    // Part 2: Rust SimPool::reset with partial mask [1, 0] preserves worker 1 bit-for-bit.
    let mut pool = SimPool::new(SimPoolConfig {
        num_envs: 2,
        mode: PoolMode::AgV2,
        base_seed: 123,
        ticks_per_step: 2,
        max_episode_steps: 200,
        latency: LatencyConfig::headless_zero(),
    })
    .unwrap();
    let mut rews = [0.0f32; 2];
    let mut dones = [0u8; 2];
    for _ in 0..3 {
        pool.step(&[1, 1], &[0, 0], &mut rews, &mut dones).unwrap();
    }
    let obs_dim = pool.obs_dim();
    let move_dim = pool.move_dim();
    let verb_dim = pool.verb_dim();
    let worker1_obs_before = pool.obs_buffer()[obs_dim..2 * obs_dim].to_vec();
    let worker1_mm_before = pool.move_mask_buffer()[move_dim..2 * move_dim].to_vec();
    let worker1_vm_before = pool.verb_mask_buffer()[verb_dim..2 * verb_dim].to_vec();
    assert!(
        worker1_obs_before[3].abs() > 0.1 || worker1_obs_before[4].abs() > 0.1,
        "expected non-zero finite-diff player velocity before partial reset, got ({}, {})",
        worker1_obs_before[3],
        worker1_obs_before[4]
    );

    pool.reset(Some(&[1, 0]), None).unwrap();
    assert_eq!(pool.obs_buffer()[3], 0.0, "reset worker 0 must have zero velocity");
    assert_eq!(
        &pool.obs_buffer()[obs_dim..2 * obs_dim],
        worker1_obs_before.as_slice(),
        "F-072: partial reset altered untouched worker 1 observations!"
    );
    assert_eq!(
        &pool.move_mask_buffer()[move_dim..2 * move_dim],
        worker1_mm_before.as_slice()
    );
    assert_eq!(
        &pool.verb_mask_buffer()[verb_dim..2 * verb_dim],
        worker1_vm_before.as_slice()
    );

    // Part 3: C-ABI `dst_pool_reset` with partial mask [1, 0] preserves worker 1 bit-for-bit.
    unsafe {
        let handle = dst_pool_create(2, 1, 123);
        assert!(!handle.is_null());
        let moves = [1u8, 1u8];
        let verbs = [0u8, 0u8];
        let mut c_rews = [0.0f32; 2];
        let mut c_dones = [0u8; 2];
        for _ in 0..3 {
            assert_eq!(
                dst_pool_step(
                    handle,
                    moves.as_ptr(),
                    verbs.as_ptr(),
                    c_rews.as_mut_ptr(),
                    c_dones.as_mut_ptr(),
                ),
                0
            );
        }
        let c_obs_dim = dst_pool_obs_dim(handle) as usize;
        let obs_ptr = dst_pool_obs_ptr(handle);
        let mm_ptr = dst_pool_move_mask_ptr(handle);
        let vm_ptr = dst_pool_mask_ptr(handle);
        let w1_obs_before = std::slice::from_raw_parts(obs_ptr.add(c_obs_dim), c_obs_dim).to_vec();
        let w1_mm_before =
            std::slice::from_raw_parts(mm_ptr.add(AG_V2_MOVE_ACTIONS), AG_V2_MOVE_ACTIONS).to_vec();
        let w1_vm_before =
            std::slice::from_raw_parts(vm_ptr.add(AG_V2_VERB_ACTIONS), AG_V2_VERB_ACTIONS).to_vec();
        assert!(w1_obs_before[3].abs() > 0.1 || w1_obs_before[4].abs() > 0.1);

        let mask = [1u8, 0u8];
        assert_eq!(dst_pool_reset(handle, mask.as_ptr(), std::ptr::null()), 0);
        let w1_obs_after = std::slice::from_raw_parts(obs_ptr.add(c_obs_dim), c_obs_dim);
        let w1_mm_after =
            std::slice::from_raw_parts(mm_ptr.add(AG_V2_MOVE_ACTIONS), AG_V2_MOVE_ACTIONS);
        let w1_vm_after =
            std::slice::from_raw_parts(vm_ptr.add(AG_V2_VERB_ACTIONS), AG_V2_VERB_ACTIONS);
        assert_eq!(w1_obs_after, w1_obs_before.as_slice());
        assert_eq!(w1_mm_after, w1_mm_before.as_slice());
        assert_eq!(w1_vm_after, w1_vm_before.as_slice());
        dst_pool_destroy(handle);
    }
}

#[test]
fn test_f076_r4_cli_rejects_data_dir_without_scripts_zip() {
    let bin = env!("CARGO_BIN_EXE_dst-sim-cli");
    for args in [
        &[
            "combat-trial",
            "--runtime",
            "rt.lua",
            "--weights",
            "w.lua",
            "--data-dir",
            "/nonexistent",
        ][..],
        &[
            "ag-trial",
            "--runtime",
            "rt.lua",
            "--weights",
            "w.lua",
            "--data-dir",
            "/nonexistent",
        ][..],
        &["mapunet-trial", "--npz", "map.npz", "--data-dir", "/nonexistent"][..],
    ] {
        let out = std::process::Command::new(bin).args(args).output().unwrap();
        assert!(
            !out.status.success(),
            "F-076: dst-sim-cli {args:?} unexpectedly succeeded without --scripts-zip"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("--scripts-zip"),
            "F-076: expected --scripts-zip error in stderr for {args:?}, got: {stderr}"
        );
    }
}

#[test]
fn test_f013_r5_f64_distance_boundary_parity_around_3_2_vs_ag_lua() {
    // F-013: `3.2f32` widens in IEEE-754 `f64` (and Lua doubles) to `3.2000000476837158 > 3.2`,
    // whereas `3.1999998f32` widens to `3.1999998092651367 <= 3.2`. Native masks, RPC translation,
    // and unmodified sibling `ag_lua_runtime.lua` MUST agree 100% at every boundary value!
    let cases: [(f32, u8); 3] = [
        (3.199_999_8_f32, 1), // strictly <= 3.2_f64 -> refuel & pickup enabled
        (3.2_f32, 0),         // widens to 3.2000000476837158 > 3.2_f64 -> disabled everywhere!
        (3.200_1_f32, 0),     // strictly > 3.2_f64 -> disabled everywhere
    ];

    let rt_path = sibling_dst_mcp_root().join("mod/scripts/dst_mcp/ag_lua_runtime.lua");

    for (lx, expected_mask) in cases {
        let mut view = ZeroCheatView::default();
        view.world.sim_t = 1.0;
        view.world.tick = 30;
        view.player.inv.has_lantern_carried = false;
        view.player.inv.lantern_pct = 0.0;
        view.player.inv.bulb_cnt = 1;
        view.hazards.push(ClientHazardSnap {
            guid: Guid(995),
            prefab: "lantern".to_owned(),
            x: lx,
            y: 0.0,
            z: 0.0,
            vx: 0.0,
            vz: 0.0,
            radius: 4.0, // gl_pct = 0.5 -> needs fuel
            is_damaging: false,
            is_light_source: true,
            is_active_or_landed: true,
            is_interactable: true,
            is_destructible: false,
            can_see: true,
        });

        let mut obs_a = [0.0f32; AG_V2_OBS_DIM];
        let mut mm_a = [0u8; AG_V2_MOVE_ACTIONS];
        let mut vm_a = [0u8; AG_V2_VERB_ACTIONS];
        view.encode_ag_v2(&mut obs_a, &mut mm_a, &mut vm_a);

        assert_eq!(
            vm_a[13], expected_mask,
            "F-013 R5: native AG REFUEL_LANTERN mask mismatch at x={lx:?}"
        );
        assert_eq!(
            vm_a[8], expected_mask,
            "F-013 R5: native AG PICKUP_LANTERN mask mismatch at x={lx:?}"
        );
        let rpc_res = try_translate_ag_action(0, 13, &view);
        if expected_mask == 1 {
            let rpcs = rpc_res.expect("expected refuel RPC to succeed at x <= 3.2_f64");
            assert_eq!(
                rpcs[1],
                ClientRpc::ControllerUseItemOnSceneFromInvTile {
                    action: "ADDFUEL".to_owned(),
                    item_prefab: "lightbulb".to_owned(),
                    target: Some(Guid(995)),
                }
            );
        } else {
            assert!(
                rpc_res.is_err(),
                "F-013 R5: translator MUST reject AG refuel at x={lx:?} (widened f64={})",
                f64::from(lx)
            );
        }

        if rt_path.is_file() {
            let lua = create_isolated_client_lua().unwrap();
            let src = std::fs::read_to_string(&rt_path).unwrap();
            let rt: mlua::Table = lua
                .load(&src)
                .set_name("ag_lua_runtime.lua")
                .eval()
                .unwrap();
            let create_enc: mlua::Function = rt.get("create_encoder").unwrap();
            let enc: mlua::Table = create_enc.call(lua.globals()).unwrap();
            let extract_fn: mlua::Function = enc.get("extract_frame").unwrap();
            let fj = view.to_ag_frame_json("f013_r5", &[]);
            let frame_lua = dst_rl::lua_policy::json_to_lua(&lua, &fj).unwrap();
            let res: mlua::Table = extract_fn.call(frame_lua).unwrap();
            let obs_l: mlua::Table = res.get("obs").unwrap();
            let vm_l: mlua::Table = res.get("verb_mask").unwrap();

            for (i, &rv) in obs_a.iter().enumerate() {
                let lv: f64 = obs_l.raw_get(i + 1).unwrap();
                assert!(
                    (lv - f64::from(rv)).abs() < 1e-3,
                    "F-013 R5 (x={lx:?}) obs[{i}] mismatch: rust={rv} lua={lv}"
                );
            }
            for (i, &rv) in vm_a.iter().enumerate() {
                let lv: u8 = vm_l.raw_get(i + 1).unwrap();
                assert_eq!(
                    lv, rv,
                    "F-013 R5 (x={lx:?}) vm[{i}] mismatch between Rust ({rv}) and Lua ({lv})"
                );
            }
        } else {
            skip_or_fail_live("F-013 R5 AG boundary check: sibling ag_lua_runtime.lua not found");
        }
    }
}

#[test]
fn test_f083_r6_combat_hazard_f64_distance_interaction_token_parity_vs_combat_lua() {
    // F-083: For player at `(0.1f32, 0.0f32)` and landed lantern at `(2.1300001f32, 2.8511577f32)`,
    // exact f64 distance is `~3.5000000701 > 3.5` while narrowing to f32 rounds to `3.5f32`.
    // Interaction token `obs[623]`, pickup mask, refuel mask, translator, and unmodified sibling
    // `combat_lua_runtime.lua` MUST all agree (`0` outside, `1` strictly inside)!
    let cases: [(f32, f32, u8); 2] = [
        (2.13_f32, 2.851_157_7_f32, 0),    // f64 dist ~3.5000000701 > 3.5 (f32 rounds to 3.5!)
        (2.129_9_f32, 2.851_157_7_f32, 1), // f64 dist < 3.5 -> strictly interactable/pickup/refuel
    ];
    let exact_edge_d = ((f64::from(2.13_f32) - f64::from(0.1_f32)).powi(2)
        + f64::from(2.851_157_7_f32).powi(2))
    .sqrt();
    assert!(
        exact_edge_d > 3.5_f64 && (exact_edge_d as f32) <= 3.5_f32,
        "F-083 fixture must sit strictly in the f64>3.5 / f32<=3.5 gap, got {exact_edge_d}"
    );

    let rt_path = sibling_dst_mcp_root().join("mod/scripts/dst_mcp/combat_lua_runtime.lua");

    for (hx, hz, expected) in cases {
        let mut view = ZeroCheatView::default();
        view.world.sim_t = 1.0;
        view.world.tick = 30;
        view.player.x = 0.1_f32;
        view.player.z = 0.0_f32;
        view.player.hands = Some("axe".to_owned());
        view.player.inv.free_slots = 10;
        view.player.inv.has_lantern_carried = false;
        view.player.inv.lantern_pct = 0.0;
        view.player.inv.bulb_cnt = 1;
        view.clr16 = [12.0; 16];
        view.hazards.push(ClientHazardSnap {
            guid: Guid(996),
            prefab: "lantern".to_owned(),
            x: hx,
            y: 0.0,
            z: hz,
            vx: 0.0,
            vz: 0.0,
            radius: 4.0, // gl_pct = 0.5 -> needs fuel
            is_damaging: false,
            is_light_source: true,
            is_active_or_landed: true,
            is_interactable: true,
            is_destructible: false,
            can_see: true,
        });

        let mut obs_r = [0.0f32; COMBAT_V2_OBS_DIM];
        let mut mm_r = [0u8; COMBAT_V2_MOVE_ACTIONS];
        let mut vm_r = [0u8; COMBAT_V2_VERB_ACTIONS];
        view.encode_combat_v2(&mut obs_r, &mut mm_r, &mut vm_r);

        assert_eq!(
            obs_r[613 + 10],
            f32::from(expected),
            "F-083: obs[623] interaction token mismatch at ({hx:?}, {hz:?})"
        );
        assert_eq!(
            vm_r[combat_verb::PICKUP_LANTERN as usize], expected,
            "F-083: PICKUP_LANTERN mask mismatch at ({hx:?}, {hz:?})"
        );
        assert_eq!(
            vm_r[combat_verb::REFUEL_LANTERN as usize], expected,
            "F-083: REFUEL_LANTERN mask mismatch at ({hx:?}, {hz:?})"
        );
        let rpc_res =
            try_translate_combat_action(0, combat_verb::REFUEL_LANTERN, None, None, &view);
        assert_eq!(rpc_res.is_ok(), expected == 1);

        if rt_path.is_file() {
            let lua = create_isolated_client_lua().unwrap();
            let rt_bytes = std::fs::read(&rt_path).unwrap();
            let rt_mod: mlua::Table = lua
                .load(&rt_bytes)
                .set_name("combat_lua_runtime.lua")
                .set_mode(mlua::ChunkMode::Text)
                .eval()
                .unwrap();
            let create_enc: mlua::Function = rt_mod.get("create_encoder").unwrap();
            let opts = lua.create_table().unwrap();
            opts.set("live_craft_guard", false).unwrap();
            opts.set("live_glowberry_guard", false).unwrap();
            let enc: mlua::Table = create_enc.call((lua.globals(), opts)).unwrap();
            let extract_fn: mlua::Function = enc.get("extract_frame").unwrap();
            let fj = view.to_combat_frame_json(&[]);
            let frame_lua = dst_rl::lua_policy::json_to_lua(&lua, &fj).unwrap();
            let res: mlua::Table = extract_fn.call(frame_lua).unwrap();
            let obs_l: mlua::Table = res.get("obs").unwrap();
            let vm_l: mlua::Table = res.get("verb_mask").unwrap();

            let lua_inter: f64 = obs_l.raw_get(613 + 10 + 1).unwrap();
            assert_eq!(
                lua_inter,
                f64::from(expected),
                "F-083: sibling combat_lua_runtime.lua obs[623] mismatch at ({hx:?}, {hz:?})"
            );
            for (i, &rv) in obs_r.iter().enumerate() {
                let lv: f64 = obs_l.raw_get(i + 1).unwrap();
                assert!(
                    (lv - f64::from(rv)).abs() < 1e-3,
                    "F-083 ({hx:?},{hz:?}) obs[{i}] mismatch: rust={rv} lua={lv}"
                );
            }
            for (i, &rv) in vm_r.iter().enumerate() {
                let lv: u8 = vm_l.raw_get(i + 1).unwrap();
                assert_eq!(
                    lv, rv,
                    "F-083 ({hx:?},{hz:?}) vm[{i}] mismatch: rust={rv} lua={lv}"
                );
            }
        } else {
            skip_or_fail_live("F-083 R6 combat hazard check: sibling combat_lua_runtime.lua absent");
        }
    }
}

#[test]
fn test_f087_r7_rook_charge_lane_f64_boundary_parity_vs_combat_lua() {
    // F-087: Attacking rook facing 0 rad at `x = 26.0000057220459` vs player at
    // `x = 0.0000057220458984375` (both z = 0). Adding `6.0` in `f32` rounds up to
    // `32.00000762939453`, producing `f64` dist `32.00000190734863 > 32.0` and dropping the
    // derived `rook_lane_*` hazard, whereas exact `f64` projection gives `dist == 32.0` matching
    // sibling `combat_lua_runtime.lua:2287-2293,2335-2358`!
    let player_x: f32 = 0.000_005_722_045_898_437_5_f64 as f32;
    let rook_x: f32 = 26.000_005_722_045_9_f64 as f32;
    // Confirm the exact rounding trap exists when computed in f32 vs f64:
    let f32_rounded_hx: f32 = rook_x + 6.0_f32;
    assert!(
        f64::from(f32_rounded_hx) - f64::from(player_x) > 32.0_f64,
        "expected f32 projection to round past 32.0"
    );
    assert_eq!(
        (f64::from(rook_x) + 6.0_f64) - f64::from(player_x),
        32.0_f64,
        "expected exact f64 projection distance == 32.0"
    );

    let mut view = ZeroCheatView::default();
    view.world.sim_t = 1.0;
    view.world.tick = 30;
    view.player.x = player_x;
    view.player.z = 0.0;
    view.player.hands = Some("axe".to_owned());
    view.clr16 = [12.0; 16];
    view.mobs.push(ClientEntitySnap {
        guid: Guid(997),
        prefab: "rook".to_owned(),
        x: rook_x,
        y: 0.0,
        z: 0.0,
        vx: 0.0,
        vz: 0.0,
        rot_rad: 0.0,
        phys_radius: 1.0,
        anim: "atk".to_owned(), // unified anim 3 -> active rook_lane hazard (kid == 5)
        anim_frame: 0,
        tags: vec!["hostile".to_owned()],
        light_radius: 0.0,
        is_hostile: true,
        is_targeting_player: true,
        is_attacking: true,
        is_burning: false,
        is_sleeping: false,
        is_dead: false,
        can_see: true,
        can_attack: true,
    });

    let mut obs_r = [0.0f32; COMBAT_V2_OBS_DIM];
    let mut mm_r = [0u8; COMBAT_V2_MOVE_ACTIONS];
    let mut vm_r = [0u8; COMBAT_V2_VERB_ACTIONS];
    view.encode_combat_v2(&mut obs_r, &mut mm_r, &mut vm_r);

    // Hazard slot 0 (`613..629`) MUST contain the active `rook_lane_997` (`kid == 5`, `dist == 32`).
    assert_eq!(obs_r[613], 1.0, "F-087: rook_lane hazard at exact dist=32.0 must be included");
    assert_eq!(obs_r[613 + 1], 5.0, "F-087: expected rook_lane hazard kid == 5");
    assert!((obs_r[613 + 4] - (32.0 / 25.0)).abs() < 1e-5);

    let rt_path = sibling_dst_mcp_root().join("mod/scripts/dst_mcp/combat_lua_runtime.lua");
    if rt_path.is_file() {
        let lua = create_isolated_client_lua().unwrap();
        let rt_bytes = std::fs::read(&rt_path).unwrap();
        let rt_mod: mlua::Table = lua
            .load(&rt_bytes)
            .set_name("combat_lua_runtime.lua")
            .set_mode(mlua::ChunkMode::Text)
            .eval()
            .unwrap();
        let create_enc: mlua::Function = rt_mod.get("create_encoder").unwrap();
        let opts = lua.create_table().unwrap();
        opts.set("live_craft_guard", false).unwrap();
        opts.set("live_glowberry_guard", false).unwrap();
        let enc: mlua::Table = create_enc.call((lua.globals(), opts)).unwrap();
        let extract_fn: mlua::Function = enc.get("extract_frame").unwrap();
        let fj = view.to_combat_frame_json(&[]);
        let frame_lua = dst_rl::lua_policy::json_to_lua(&lua, &fj).unwrap();
        let res: mlua::Table = extract_fn.call(frame_lua).unwrap();
        let obs_l: mlua::Table = res.get("obs").unwrap();
        let vm_l: mlua::Table = res.get("verb_mask").unwrap();

        let mut max_diff = 0.0_f64;
        for (i, &rv) in obs_r.iter().enumerate() {
            let lv: f64 = obs_l.raw_get(i + 1).unwrap();
            let d = (lv - f64::from(rv)).abs();
            if d > max_diff {
                max_diff = d;
            }
            assert!(
                d < 1e-4,
                "F-087 obs[{i}] mismatch: rust={rv} lua={lv} (diff={d})"
            );
        }
        assert!(max_diff < 1e-4, "F-087 max_diff={max_diff}");
        for (i, &rv) in vm_r.iter().enumerate() {
            let lv: u8 = vm_l.raw_get(i + 1).unwrap();
            assert_eq!(lv, rv, "F-087 vm[{i}] mismatch: rust={rv} lua={lv}");
        }
    } else {
        skip_or_fail_live("F-087 R7 rook boundary check: sibling combat_lua_runtime.lua absent");
    }
}

#[test]
fn test_f092_r8_source_mob_f64_cutoff_excludes_rook_and_derived_lane_vs_combat_lua() {
    // F-092: Player at `x = -0.000000476837158203125` (-2^-21) and attacking rook at `x = 32.0`,
    // `rot_rad = 1.6646842956542969`. Exact `f64` source distance is `32.00000047683716 > 32.0`
    // (whereas `f32` rounds to `32.0`), so BOTH Rust and sibling `combat_lua_runtime.lua:2161-2169`
    // MUST exclude the rook (emitting NEITHER a mob token NOR a derived `rook_lane_*` hazard!).
    let player_x: f32 = -0.000_000_476_837_158_203_125_f64 as f32;
    let rook_x: f32 = 32.0_f32;
    let rook_rot: f32 = 1.664_684_295_654_296_9_f64 as f32;
    assert_eq!(rook_x - player_x, 32.0_f32, "f32 subtraction rounds to 32.0");
    assert!(
        f64::from(rook_x) - f64::from(player_x) > 32.0_f64,
        "f64 distance must exceed 32.0"
    );

    let mut view = ZeroCheatView::default();
    view.world.sim_t = 1.0;
    view.world.tick = 30;
    view.player.x = player_x;
    view.player.z = 0.0;
    view.player.hands = Some("axe".to_owned());
    view.clr16 = [12.0; 16];
    view.mobs.push(ClientEntitySnap {
        guid: Guid(998),
        prefab: "rook".to_owned(),
        x: rook_x,
        y: 0.0,
        z: 0.0,
        vx: 0.0,
        vz: 0.0,
        rot_rad: rook_rot,
        phys_radius: 1.0,
        anim: "atk".to_owned(),
        anim_frame: 0,
        tags: vec!["hostile".to_owned()],
        light_radius: 0.0,
        is_hostile: true,
        is_targeting_player: true,
        is_attacking: true,
        is_burning: false,
        is_sleeping: false,
        is_dead: false,
        can_see: true,
        can_attack: true,
    });

    let mut obs_r = [0.0f32; COMBAT_V2_OBS_DIM];
    let mut mm_r = [0u8; COMBAT_V2_MOVE_ACTIONS];
    let mut vm_r = [0u8; COMBAT_V2_VERB_ACTIONS];
    view.encode_combat_v2(&mut obs_r, &mut mm_r, &mut vm_r);

    // Neither mob token (`obs[85]`) nor derived rook_lane hazard (`obs[613]`) may be emitted!
    assert_eq!(obs_r[85], 0.0, "F-092: out-of-range rook must NOT emit mob token");
    assert_eq!(obs_r[613], 0.0, "F-092: out-of-range rook must NOT emit derived rook_lane hazard");
    assert_eq!(vm_r[20], 0, "F-092: out-of-range rook must NOT enable ATTACK_SLOT_0");

    let rt_path = sibling_dst_mcp_root().join("mod/scripts/dst_mcp/combat_lua_runtime.lua");
    if rt_path.is_file() {
        let lua = create_isolated_client_lua().unwrap();
        let rt_bytes = std::fs::read(&rt_path).unwrap();
        let rt_mod: mlua::Table = lua
            .load(&rt_bytes)
            .set_name("combat_lua_runtime.lua")
            .set_mode(mlua::ChunkMode::Text)
            .eval()
            .unwrap();
        let create_enc: mlua::Function = rt_mod.get("create_encoder").unwrap();
        let opts = lua.create_table().unwrap();
        opts.set("live_craft_guard", false).unwrap();
        opts.set("live_glowberry_guard", false).unwrap();
        let enc: mlua::Table = create_enc.call((lua.globals(), opts)).unwrap();
        let extract_fn: mlua::Function = enc.get("extract_frame").unwrap();
        let fj = view.to_combat_frame_json(&[]);
        let frame_lua = dst_rl::lua_policy::json_to_lua(&lua, &fj).unwrap();
        let res: mlua::Table = extract_fn.call(frame_lua).unwrap();
        let obs_l: mlua::Table = res.get("obs").unwrap();
        let vm_l: mlua::Table = res.get("verb_mask").unwrap();

        for (i, &rv) in obs_r.iter().enumerate() {
            let lv: f64 = obs_l.raw_get(i + 1).unwrap();
            assert!(
                (lv - f64::from(rv)).abs() < 1e-4,
                "F-092 obs[{i}] mismatch: rust={rv} lua={lv}"
            );
        }
        for (i, &rv) in vm_r.iter().enumerate() {
            let lv: u8 = vm_l.raw_get(i + 1).unwrap();
            assert_eq!(lv, rv, "F-092 vm[{i}] mismatch: rust={rv} lua={lv}");
        }
    } else {
        skip_or_fail_live("F-092 R8 source-mob cutoff check: sibling combat_lua_runtime.lua absent");
    }
}

#[test]
fn test_f098_r9_ag_attack_selectors_share_f64_30u_cutoff_with_obs_masks_and_lua() {
    // F-098: Player at `x = -2^-21` (`-0.000000476837158203125`), GUID 1 at `x = 30.0` (f64 dist
    // `30.00000047683716 > 30.0` -> excluded!), GUID 2 at `x = -30.0` (f64 dist
    // `29.99999952316284 <= 30.0` -> included!). In `f32`, BOTH distances round to `30.0f32`!
    // Verify across ALL three 30u AG attack verbs (`16` spider_dropper, `2` terrorbeak, `3`
    // crawlinghorror) that native AG obs/mask, unmodified sibling `ag_lua_runtime.lua`, AND
    // `try_translate_ag_action` all exclude GUID 1 and target GUID 2!
    let player_x: f32 = -2.0_f32.powi(-21);
    assert_eq!(30.0_f32 - player_x, 30.0_f32);
    assert_eq!((-30.0_f32 - player_x).abs(), 30.0_f32);
    assert!(f64::from(30.0_f32) - f64::from(player_x) > 30.0_f64);
    assert!((f64::from(-30.0_f32) - f64::from(player_x)).abs() <= 30.0_f64);

    let rt_path = sibling_dst_mcp_root().join("mod/scripts/dst_mcp/ag_lua_runtime.lua");

    let cases: [(&str, u8, usize, bool); 3] = [
        ("spider_dropper", 16, 172, true), // placed in `view.mobs` matching `sim_bridge.rs`
        ("terrorbeak", 2, 95, false),
        ("crawlinghorror", 3, 95, false),
    ];

    for (prefab, verb, slot0_obs_idx, in_mobs) in cases {
        let make_ent = |guid: u32, x: f32| ClientEntitySnap {
            guid: Guid(guid),
            prefab: prefab.to_owned(),
            x,
            y: 0.0,
            z: 0.0,
            vx: 0.0,
            vz: 0.0,
            rot_rad: 0.0,
            phys_radius: 0.5,
            anim: "idle".to_owned(),
            anim_frame: 0,
            tags: vec!["hostile".to_owned()],
            light_radius: 0.0,
            is_hostile: true,
            is_targeting_player: true,
            is_attacking: false,
            is_burning: false,
            is_sleeping: false,
            is_dead: false,
            can_see: true,
            can_attack: true,
        };

        let mut view = ZeroCheatView::default();
        view.world.sim_t = 1.0;
        view.world.tick = 30;
        view.player.x = player_x;
        view.player.z = 0.0;
        view.player.hands = Some("hambat".to_owned());
        view.player.hands_pct = 1.0;
        view.player.inv.hambat_cnt = 1;
        view.player.inv.hambat_pct = 1.0;
        if in_mobs {
            view.mobs = vec![make_ent(1, 30.0), make_ent(2, -30.0)];
        } else {
            view.shadows = vec![make_ent(1, 30.0), make_ent(2, -30.0)];
        }

        let mut obs_r = [0.0f32; AG_V2_OBS_DIM];
        let mut mm_r = [0u8; AG_V2_MOVE_ACTIONS];
        let mut vm_r = [0u8; AG_V2_VERB_ACTIONS];
        view.encode_ag_v2(&mut obs_r, &mut mm_r, &mut vm_r);

        // Only GUID 2 (`x = -30.0`, dx < 0) may populate slot 0, and verb mask MUST be 1.
        assert_eq!(obs_r[slot0_obs_idx], 1.0, "F-098 ({prefab}): slot 0 must be occupied");
        assert!(
            obs_r[slot0_obs_idx + 1] < 0.0,
            "F-098 ({prefab}): slot 0 must be GUID 2 at x=-30, got dx_norm={}",
            obs_r[slot0_obs_idx + 1]
        );
        let slot1_stride = if verb == 16 { 6 } else { 9 };
        assert_eq!(
            obs_r[slot0_obs_idx + slot1_stride],
            0.0,
            "F-098 ({prefab}): excluded GUID 1 at x=+30 must NOT populate slot 1"
        );
        assert_eq!(vm_r[verb as usize], 1);

        // Translator MUST attack GUID 2 (NEVER excluded GUID 1)!
        let rpcs = try_translate_ag_action(0, verb, &view).unwrap();
        assert_eq!(rpcs.len(), 1);
        assert!(
            matches!(
                &rpcs[0],
                ClientRpc::LeftClick { action, target: Some(Guid(2)), .. } if action == "ATTACK"
            ),
            "F-098 ({prefab}): expected ATTACK targeting Guid(2), got {rpcs:?}"
        );

        // Unmodified sibling `ag_lua_runtime.lua` must match 196D obs & 18v mask identically.
        if rt_path.is_file() {
            let lua = create_isolated_client_lua().unwrap();
            let src = std::fs::read_to_string(&rt_path).unwrap();
            let rt: mlua::Table = lua
                .load(&src)
                .set_name("ag_lua_runtime.lua")
                .eval()
                .unwrap();
            let create_enc: mlua::Function = rt.get("create_encoder").unwrap();
            let enc: mlua::Table = create_enc.call(lua.globals()).unwrap();
            let extract_fn: mlua::Function = enc.get("extract_frame").unwrap();
            let fj = view.to_ag_frame_json("f098_r9", &[]);
            let frame_lua = dst_rl::lua_policy::json_to_lua(&lua, &fj).unwrap();
            let res: mlua::Table = extract_fn.call(frame_lua).unwrap();
            let obs_l: mlua::Table = res.get("obs").unwrap();
            let vm_l: mlua::Table = res.get("verb_mask").unwrap();
            for (i, &rv) in obs_r.iter().enumerate() {
                let lv: f64 = obs_l.raw_get(i + 1).unwrap();
                assert!(
                    (lv - f64::from(rv)).abs() < 1e-4,
                    "F-098 ({prefab}) obs[{i}] mismatch: rust={rv} lua={lv}"
                );
            }
            for (i, &rv) in vm_r.iter().enumerate() {
                let lv: u8 = vm_l.raw_get(i + 1).unwrap();
                assert_eq!(lv, rv, "F-098 ({prefab}) vm[{i}] mismatch: rust={rv} lua={lv}");
            }
        } else {
            skip_or_fail_live("F-098 R9 AG selector check: sibling ag_lua_runtime.lua absent");
        }

        // Remove GUID 2 leaving ONLY out-of-range GUID 1 (`x = 30.0`): mask == 0 and NO ATTACK RPC!
        if in_mobs {
            view.mobs.retain(|e| e.guid == Guid(1));
        } else {
            view.shadows.retain(|e| e.guid == Guid(1));
        }
        view.encode_ag_v2(&mut obs_r, &mut mm_r, &mut vm_r);
        assert_eq!(obs_r[slot0_obs_idx], 0.0);
        assert_eq!(vm_r[verb as usize], 0);
        let rpcs_oob = try_translate_ag_action(0, verb, &view).unwrap();
        assert!(
            !rpcs_oob
                .iter()
                .any(|r| matches!(r, ClientRpc::LeftClick { action, .. } if action == "ATTACK")),
            "F-098 ({prefab}): out-of-range Guid(1) must NOT produce ATTACK RPC: {rpcs_oob:?}"
        );
    }
}

#[test]
fn test_f100_and_f101_r10_ag_rpc_d2_near_tie_and_stable_distance_obs_slot_parity_vs_lua() {
    let make_ent = |prefab: &str, guid: u32, x: f32| ClientEntitySnap {
        guid: Guid(guid),
        prefab: prefab.to_owned(),
        x,
        y: 0.0,
        z: 0.0,
        vx: 0.0,
        vz: 0.0,
        rot_rad: 0.0,
        phys_radius: 0.5,
        anim: "idle".to_owned(),
        anim_frame: 0,
        tags: vec!["hostile".to_owned()],
        light_radius: 0.0,
        is_hostile: true,
        is_targeting_player: true,
        is_attacking: false,
        is_burning: false,
        is_sleeping: false,
        is_dead: false,
        can_see: true,
        can_attack: true,
    };

    // Part 1 (F-100): Player at `x = -2^-25`, GUID 1 at `x = +1`, GUID 2 at `x = -1`.
    // `|d2(1) - d2(2)| ≈ 1.19209e-7 <= 1e-6` -> sibling `ag_host.lua:219-223,599-610` treats them
    // as tied and selects lower GUID (`Guid(1)`) regardless of input order across verbs 2, 3, 16!
    let near_tie_px: f32 = -2.0_f32.powi(-25);
    let d2_pos = (1.0_f64 - f64::from(near_tie_px)).powi(2);
    let d2_neg = (-1.0_f64 - f64::from(near_tie_px)).powi(2);
    assert!(
        d2_neg < d2_pos && (d2_pos - d2_neg) <= 1e-6_f64,
        "expected near-tie within 1e-6 squared distance, got diff={}",
        d2_pos - d2_neg
    );

    for (prefab, verb, in_mobs) in [
        ("spider_dropper", 16u8, true),
        ("terrorbeak", 2u8, false),
        ("crawlinghorror", 3u8, false),
    ] {
        for reversed in [false, true] {
            let mut view = ZeroCheatView::default();
            view.player.x = near_tie_px;
            view.player.z = 0.0;
            let ents = if reversed {
                vec![make_ent(prefab, 2, -1.0), make_ent(prefab, 1, 1.0)]
            } else {
                vec![make_ent(prefab, 1, 1.0), make_ent(prefab, 2, -1.0)]
            };
            if in_mobs {
                view.mobs = ents;
            } else {
                view.shadows = ents;
            }
            let rpcs = try_translate_ag_action(0, verb, &view).unwrap();
            assert_eq!(rpcs.len(), 1);
            assert!(
                matches!(
                    &rpcs[0],
                    ClientRpc::LeftClick { action, target: Some(Guid(1)), .. } if action == "ATTACK"
                ),
                "F-100 ({prefab}, reversed={reversed}): expected Guid(1) under 1e-6 d2 near-tie, got {rpcs:?}"
            );
        }
    }

    // Part 2 (F-101): Equal-distance reversed-GUID shadows & spiders (`Guid(2)` at `x = +1` before
    // `Guid(1)` at `x = -1`, player at origin): observation sorting MUST stay stable distance-only
    // so slot 0 keeps `+0.04` (`+1/25`) and slot 1 keeps `-0.04` (`-1/25`), matching unmodified
    // sibling `ag_lua_runtime.lua:1717-1723,2119-2125` 100%, while RPC still selects `Guid(1)`!
    let rt_path = sibling_dst_mcp_root().join("mod/scripts/dst_mcp/ag_lua_runtime.lua");
    for (prefab, verb, slot0_idx, stride, in_mobs) in [
        ("terrorbeak", 2u8, 95usize, 9usize, false),
        ("spider_dropper", 16u8, 172usize, 6usize, true),
    ] {
        let mut view = ZeroCheatView::default();
        view.world.sim_t = 1.0;
        view.world.tick = 30;
        view.player.x = 0.0;
        view.player.z = 0.0;
        view.player.hands = Some("hambat".to_owned());
        view.player.hands_pct = 1.0;
        view.player.inv.hambat_cnt = 1;
        view.player.inv.hambat_pct = 1.0;
        let ents = vec![make_ent(prefab, 2, 1.0), make_ent(prefab, 1, -1.0)];
        if in_mobs {
            view.mobs = ents;
        } else {
            view.shadows = ents;
        }

        let mut obs_r = [0.0f32; AG_V2_OBS_DIM];
        let mut mm_r = [0u8; AG_V2_MOVE_ACTIONS];
        let mut vm_r = [0u8; AG_V2_VERB_ACTIONS];
        view.encode_ag_v2(&mut obs_r, &mut mm_r, &mut vm_r);

        assert!(
            (obs_r[slot0_idx + 1] - 0.04).abs() < 1e-6,
            "F-101 ({prefab}): slot 0 must preserve input order (+0.04), got {}",
            obs_r[slot0_idx + 1]
        );
        assert!(
            (obs_r[slot0_idx + stride + 1] + 0.04).abs() < 1e-6,
            "F-101 ({prefab}): slot 1 must preserve input order (-0.04), got {}",
            obs_r[slot0_idx + stride + 1]
        );

        // RPC tie-breaking remains independent and picks lower GUID (`Guid(1)`).
        let rpcs = try_translate_ag_action(0, verb, &view).unwrap();
        assert!(matches!(
            &rpcs[0],
            ClientRpc::LeftClick { action, target: Some(Guid(1)), .. } if action == "ATTACK"
        ));

        if rt_path.is_file() {
            let lua = create_isolated_client_lua().unwrap();
            let src = std::fs::read_to_string(&rt_path).unwrap();
            let rt: mlua::Table = lua
                .load(&src)
                .set_name("ag_lua_runtime.lua")
                .eval()
                .unwrap();
            let create_enc: mlua::Function = rt.get("create_encoder").unwrap();
            let enc: mlua::Table = create_enc.call(lua.globals()).unwrap();
            let extract_fn: mlua::Function = enc.get("extract_frame").unwrap();
            let fj = view.to_ag_frame_json("f101_r10", &[]);
            let frame_lua = dst_rl::lua_policy::json_to_lua(&lua, &fj).unwrap();
            let res: mlua::Table = extract_fn.call(frame_lua).unwrap();
            let obs_l: mlua::Table = res.get("obs").unwrap();
            let vm_l: mlua::Table = res.get("verb_mask").unwrap();
            for (i, &rv) in obs_r.iter().enumerate() {
                let lv: f64 = obs_l.raw_get(i + 1).unwrap();
                assert!(
                    (lv - f64::from(rv)).abs() < 1e-4,
                    "F-101 ({prefab}) obs[{i}] mismatch: rust={rv} lua={lv}"
                );
            }
            for (i, &rv) in vm_r.iter().enumerate() {
                let lv: u8 = vm_l.raw_get(i + 1).unwrap();
                assert_eq!(lv, rv, "F-101 ({prefab}) vm[{i}] mismatch: rust={rv} lua={lv}");
            }
        } else {
            skip_or_fail_live("F-101 R10 stable obs sort check: sibling ag_lua_runtime.lua absent");
        }
    }

    // Part 3 (F-100 R11): Three-candidate chained near-tie matching `ag_host.lua:219-223,599-610`
    // sequential winner-update scan (`x = 1, 1+3*2^-23, 1+6*2^-23` with GUIDs `3, 2, 1`):
    // each consecutive squared-distance step is `~7.15e-7 <= 1e-6`, while the cumulative diff is
    // `~1.43e-6 > 1e-6`. Sequential replacement picks `3 -> 2 -> 1` (selecting `Guid(1)`) across
    // ALL three AG attack verbs (2, 3, 16) AND ground pickup selectors, in both input orders!
    let step3 = 3.0_f32 * 2.0_f32.powi(-23);
    let x_a: f32 = 1.0_f32;
    let x_b: f32 = 1.0_f32 + step3;
    let x_c: f32 = 1.0_f32 + 2.0_f32 * step3;
    let d2_a = f64::from(x_a).powi(2);
    let d2_b = f64::from(x_b).powi(2);
    let d2_c = f64::from(x_c).powi(2);
    assert!((d2_b - d2_a) <= 1e-6_f64 && (d2_c - d2_b) <= 1e-6_f64 && (d2_c - d2_a) > 1e-6_f64);

    for (prefab, verb, in_mobs) in [
        ("spider_dropper", 16u8, true),
        ("terrorbeak", 2u8, false),
        ("crawlinghorror", 3u8, false),
    ] {
        for reversed in [false, true] {
            let mut view = ZeroCheatView::default();
            let ents = if reversed {
                vec![
                    make_ent(prefab, 1, x_c),
                    make_ent(prefab, 2, x_b),
                    make_ent(prefab, 3, x_a),
                ]
            } else {
                vec![
                    make_ent(prefab, 3, x_a),
                    make_ent(prefab, 2, x_b),
                    make_ent(prefab, 1, x_c),
                ]
            };
            if in_mobs {
                view.mobs = ents;
            } else {
                view.shadows = ents;
            }
            let rpcs = try_translate_ag_action(0, verb, &view).unwrap();
            assert!(
                matches!(
                    &rpcs[0],
                    ClientRpc::LeftClick { action, target: Some(Guid(1)), .. } if action == "ATTACK"
                ),
                "F-100 R11 ({prefab}, reversed={reversed}): chained near-tie must pick Guid(1), got {rpcs:?}"
            );
        }
    }

    let make_haz = |prefab: &str, guid: u32, x: f32| ClientHazardSnap {
        guid: Guid(guid),
        prefab: prefab.to_owned(),
        x,
        y: 0.0,
        z: 0.0,
        vx: 0.0,
        vz: 0.0,
        radius: 4.0,
        is_damaging: false,
        is_light_source: true,
        is_active_or_landed: true,
        is_interactable: true,
        is_destructible: false,
        can_see: true,
    };
    for (prefab, ag_verb, combat_v) in [
        ("lantern", 8u8, combat_verb::PICKUP_LANTERN),
        ("torch", 15u8, combat_verb::PICKUP_TORCH),
    ] {
        for reversed in [false, true] {
            let view = ZeroCheatView {
                hazards: if reversed {
                    vec![
                        make_haz(prefab, 1, x_c),
                        make_haz(prefab, 2, x_b),
                        make_haz(prefab, 3, x_a),
                    ]
                } else {
                    vec![
                        make_haz(prefab, 3, x_a),
                        make_haz(prefab, 2, x_b),
                        make_haz(prefab, 1, x_c),
                    ]
                },
                ..ZeroCheatView::default()
            };
            let ag_rpcs = try_translate_ag_action(0, ag_verb, &view).unwrap();
            assert!(
                matches!(
                    &ag_rpcs[1],
                    ClientRpc::LeftClick { action, target: Some(Guid(1)), .. } if action == "PICKUP"
                ),
                "F-100 R11 AG pickup ({prefab}, reversed={reversed}): chained near-tie must pick Guid(1), got {ag_rpcs:?}"
            );
            let c_rpcs = try_translate_combat_action(0, combat_v, None, None, &view).unwrap();
            assert!(
                matches!(
                    &c_rpcs[1],
                    ClientRpc::LeftClick { action, target: Some(Guid(1)), .. } if action == "PICKUP"
                ),
                "F-100 R11 Combat pickup ({prefab}, reversed={reversed}): chained near-tie must pick Guid(1), got {c_rpcs:?}"
            );
        }
    }

    // Part 4 (F-100 R11): Pair strictly outside `1e-6` squared-distance tolerance
    // (`x = 1.0` with `Guid(2)` vs `x = 1.0 + 5*2^-23` with `Guid(1)`, `d2_diff ≈ 1.192e-6 > 1e-6`):
    // strictly closer `Guid(2)` MUST win in both input orders for BOTH attack and pickup!
    let x_far: f32 = 1.0_f32 + 5.0_f32 * 2.0_f32.powi(-23);
    assert!(f64::from(x_far).powi(2) - 1.0_f64 > 1e-6_f64);
    for (prefab, verb, in_mobs) in [
        ("spider_dropper", 16u8, true),
        ("terrorbeak", 2u8, false),
        ("crawlinghorror", 3u8, false),
    ] {
        for reversed in [false, true] {
            let mut view = ZeroCheatView::default();
            let ents = if reversed {
                vec![make_ent(prefab, 1, x_far), make_ent(prefab, 2, 1.0)]
            } else {
                vec![make_ent(prefab, 2, 1.0), make_ent(prefab, 1, x_far)]
            };
            if in_mobs {
                view.mobs = ents;
            } else {
                view.shadows = ents;
            }
            let rpcs = try_translate_ag_action(0, verb, &view).unwrap();
            assert!(
                matches!(
                    &rpcs[0],
                    ClientRpc::LeftClick { action, target: Some(Guid(2)), .. } if action == "ATTACK"
                ),
                "F-100 R11 ({prefab}, reversed={reversed}): outside 1e-6 tolerance must pick closer Guid(2), got {rpcs:?}"
            );
        }
    }
    // F-103: Cover ALL 4 pickup selectors (AG lantern/torch + Combat lantern/torch) in BOTH orders.
    for (prefab, ag_verb, combat_v) in [
        ("lantern", 8u8, combat_verb::PICKUP_LANTERN),
        ("torch", 15u8, combat_verb::PICKUP_TORCH),
    ] {
        for reversed in [false, true] {
            let haz_view = ZeroCheatView {
                hazards: if reversed {
                    vec![make_haz(prefab, 2, 1.0), make_haz(prefab, 1, x_far)]
                } else {
                    vec![make_haz(prefab, 1, x_far), make_haz(prefab, 2, 1.0)]
                },
                ..ZeroCheatView::default()
            };
            let ag_rpcs = try_translate_ag_action(0, ag_verb, &haz_view).unwrap();
            assert!(
                matches!(
                    &ag_rpcs[1],
                    ClientRpc::LeftClick { action, target: Some(Guid(2)), .. } if action == "PICKUP"
                ),
                "F-103 AG pickup ({prefab}, reversed={reversed}): outside 1e-6 must pick Guid(2), got {ag_rpcs:?}"
            );
            let c_rpcs = try_translate_combat_action(0, combat_v, None, None, &haz_view).unwrap();
            assert!(
                matches!(
                    &c_rpcs[1],
                    ClientRpc::LeftClick { action, target: Some(Guid(2)), .. } if action == "PICKUP"
                ),
                "F-103 Combat pickup ({prefab}, reversed={reversed}): outside 1e-6 must pick Guid(2), got {c_rpcs:?}"
            );
        }
    }

    // Part 5 (F-100 R12): Reversed `f32` vs `f64` squared-distance ordering matching simulator
    // `SpatialHash::find_entities` (`player = (0,0)`, `G3=(2.1000001,1.2)`, `G2=(2.1000001,1.2000004)`,
    // `G1=(2.1,1.2000009)` -> `FindEntities` order `3, 1, 2` vs `f64` order `3, 2, 1`).
    // Sequential scan in `FindEntities` order `3, 1, 2` rejects `G1` (`diff ≈ 1.0014e-6 > 1e-6`)
    // then replaces `G3` with `G2` (`diff ≈ 8.583e-7 <= 1e-6`), selecting `Guid(2)`!
    let make_ent_xz = |prefab: &str, guid: u32, x: f32, z: f32| {
        let mut e = make_ent(prefab, guid, x);
        e.z = z;
        e
    };
    let make_haz_xz = |prefab: &str, guid: u32, x: f32, z: f32| {
        let mut h = make_haz(prefab, guid, x);
        h.z = z;
        h
    };
    let (x3, z3) = (2.100_000_1_f64 as f32, 1.2_f32);
    let (x2, z2) = (2.100_000_1_f64 as f32, 1.200_000_4_f64 as f32);
    let (x1, z1) = (2.1_f32, 1.200_000_9_f64 as f32);
    let d2_32 = |x: f32, z: f32| dst_core::Vec3::new(x, 0.0, z).dist_sq(dst_core::Vec3::ZERO);
    let d2_64 = |x: f32, z: f32| f64::from(x).powi(2) + f64::from(z).powi(2);
    assert!(d2_32(x3, z3) < d2_32(x1, z1) && d2_32(x1, z1) < d2_32(x2, z2));
    assert!(d2_64(x3, z3) < d2_64(x2, z2) && d2_64(x2, z2) < d2_64(x1, z1));

    for (prefab, verb, in_mobs) in [
        ("spider_dropper", 16u8, true),
        ("terrorbeak", 2u8, false),
        ("crawlinghorror", 3u8, false),
    ] {
        for reversed in [false, true] {
            let mut view = ZeroCheatView::default();
            let ents = if reversed {
                vec![
                    make_ent_xz(prefab, 1, x1, z1),
                    make_ent_xz(prefab, 2, x2, z2),
                    make_ent_xz(prefab, 3, x3, z3),
                ]
            } else {
                vec![
                    make_ent_xz(prefab, 3, x3, z3),
                    make_ent_xz(prefab, 2, x2, z2),
                    make_ent_xz(prefab, 1, x1, z1),
                ]
            };
            if in_mobs {
                view.mobs = ents;
            } else {
                view.shadows = ents;
            }
            let rpcs = try_translate_ag_action(0, verb, &view).unwrap();
            assert!(
                matches!(
                    &rpcs[0],
                    ClientRpc::LeftClick { action, target: Some(Guid(2)), .. } if action == "ATTACK"
                ),
                "F-100 R12 ({prefab}, reversed={reversed}): FindEntities f32 order 3,1,2 must select Guid(2), got {rpcs:?}"
            );
        }
    }
    for (prefab, ag_verb, combat_v) in [
        ("lantern", 8u8, combat_verb::PICKUP_LANTERN),
        ("torch", 15u8, combat_verb::PICKUP_TORCH),
    ] {
        let haz_view = ZeroCheatView {
            hazards: vec![
                make_haz_xz(prefab, 3, x3, z3),
                make_haz_xz(prefab, 2, x2, z2),
                make_haz_xz(prefab, 1, x1, z1),
            ],
            ..ZeroCheatView::default()
        };
        let ag_rpcs = try_translate_ag_action(0, ag_verb, &haz_view).unwrap();
        assert!(matches!(
            &ag_rpcs[1],
            ClientRpc::LeftClick { action, target: Some(Guid(2)), .. } if action == "PICKUP"
        ));
        let c_rpcs = try_translate_combat_action(0, combat_v, None, None, &haz_view).unwrap();
        assert!(matches!(
            &c_rpcs[1],
            ClientRpc::LeftClick { action, target: Some(Guid(2)), .. } if action == "PICKUP"
        ));
    }

    // Part 6 (F-100 R12): Exact `f32` squared-distance collision (`d2_f32 == 16.0` for all 3)
    // with differing spatial-bucket sequence order:
    // - bucket order `[G3, G2, G1]` chains `3 -> 2 -> 1` and selects `Guid(1)`.
    // - bucket order `[G3, G1, G2]` rejects `G1` (`1.26e-6 > 1e-6`), then picks `Guid(2)`.
    let (cx3, cz3) = (f32::from_bits(0x4040_0003), f32::from_bits(0x4029_53f9));
    let (cx2, cz2) = (f32::from_bits(0x403f_ffff), f32::from_bits(0x4029_53fe));
    let (cx1, cz1) = (f32::from_bits(0x4040_0003), f32::from_bits(0x4029_53fa));
    assert_eq!(d2_32(cx3, cz3), 16.0_f32);
    assert_eq!(d2_32(cx2, cz2), 16.0_f32);
    assert_eq!(d2_32(cx1, cz1), 16.0_f32);
    assert!(d2_64(cx2, cz2) - d2_64(cx3, cz3) <= 1e-6_f64);
    assert!(d2_64(cx1, cz1) - d2_64(cx2, cz2) <= 1e-6_f64);
    assert!(d2_64(cx1, cz1) - d2_64(cx3, cz3) > 1e-6_f64);

    for (prefab, verb, in_mobs) in [
        ("spider_dropper", 16u8, true),
        ("terrorbeak", 2u8, false),
        ("crawlinghorror", 3u8, false),
    ] {
        for (order_312, expected_guid) in [(false, Guid(1)), (true, Guid(2))] {
            let mut view = ZeroCheatView::default();
            let ents = if order_312 {
                vec![
                    make_ent_xz(prefab, 3, cx3, cz3),
                    make_ent_xz(prefab, 1, cx1, cz1),
                    make_ent_xz(prefab, 2, cx2, cz2),
                ]
            } else {
                vec![
                    make_ent_xz(prefab, 3, cx3, cz3),
                    make_ent_xz(prefab, 2, cx2, cz2),
                    make_ent_xz(prefab, 1, cx1, cz1),
                ]
            };
            if in_mobs {
                view.mobs = ents;
            } else {
                view.shadows = ents;
            }
            let rpcs = try_translate_ag_action(0, verb, &view).unwrap();
            assert!(
                matches!(
                    &rpcs[0],
                    ClientRpc::LeftClick { action, target: Some(g), .. }
                    if action == "ATTACK" && *g == expected_guid
                ),
                "F-100 R12 f32-collision ({prefab}, order_312={order_312}): expected {expected_guid:?}, got {rpcs:?}"
            );
        }
    }
}

#[test]
fn test_f100_and_f104_r13_3d_hazard_height_3d_radius_and_multi_guardian_near_tie() {
    let make_ent = |prefab: &str, guid: u32, x: f32, y: f32, z: f32| ClientEntitySnap {
        guid: Guid(guid),
        prefab: prefab.to_owned(),
        x,
        y,
        z,
        vx: 0.0,
        vz: 0.0,
        rot_rad: 0.0,
        phys_radius: 1.0,
        anim: "idle".to_owned(),
        anim_frame: 0,
        tags: vec!["hostile".to_owned()],
        light_radius: 0.0,
        is_hostile: true,
        is_targeting_player: true,
        is_attacking: false,
        is_burning: false,
        is_sleeping: false,
        is_dead: false,
        can_see: true,
        can_attack: true,
    };

    // Part 1 (F-100): 3D query-radius exclusion matching `SpatialHash::find_entities` (`d2_f32 <= r^2`).
    // Visible targets at `(30, 1, 0)` (901 > 900), `(48, 1, 0)` (2305 > 2304), and `(3.5, 0.5, 0)`
    // (12.5 > 12.25) pass 2D XZ range checks but MUST be excluded by the 3D query radius!
    for (prefab, verb, in_mobs) in [
        ("terrorbeak", 2u8, false),
        ("crawlinghorror", 3u8, false),
        ("spider_dropper", 16u8, true),
    ] {
        let mut view = ZeroCheatView::default();
        let ent = make_ent(prefab, 10, 30.0, 1.0, 0.0);
        if in_mobs {
            view.mobs.push(ent);
        } else {
            view.shadows.push(ent);
        }
        assert!(
            view.resolve_ag_attack_target(verb).is_none(),
            "F-100 ({prefab}): (30, 1, 0) exceeds 30u 3D query radius (901 > 900)"
        );
        let rpcs = try_translate_ag_action(0, verb, &view).unwrap();
        assert!(!rpcs
            .iter()
            .any(|r| matches!(r, ClientRpc::LeftClick { action, .. } if action == "ATTACK")));
    }

    let ag_3d_oob = ZeroCheatView {
        mobs: vec![make_ent("minotaur", 11, 48.0, 1.0, 0.0)],
        ..ZeroCheatView::default()
    };
    assert!(
        ag_3d_oob.resolve_ag_attack_target(1).is_none(),
        "F-100: minotaur at (48, 1, 0) exceeds 48u 3D query radius (2305 > 2304)"
    );

    let haz_3d_oob = ZeroCheatView {
        hazards: vec![ClientHazardSnap {
            guid: Guid(12),
            prefab: "lantern".to_owned(),
            x: 3.5,
            y: 0.5,
            z: 0.0,
            vx: 0.0,
            vz: 0.0,
            radius: 4.0,
            is_damaging: false,
            is_light_source: true,
            is_active_or_landed: true,
            is_interactable: true,
            is_destructible: false,
            can_see: true,
        }],
        ..ZeroCheatView::default()
    };
    assert!(
        haz_3d_oob
            .resolve_pickup_hazard("lantern", 3.5_f64, 3.5_f32, true)
            .is_none(),
        "F-100: lantern at (3.5, 0.5, 0) exceeds 3.5u 3D query radius (12.5 > 12.25)"
    );

    // Part 2 (F-104): Multi-Guardian near-tie (`Guid(1) = -2.000000238418579`, `Guid(2) = 2.0`,
    // `d2_diff ≈ 9.537e-7 <= 1e-6`). Even when spatial order puts closer `Guid(2)` first,
    // `resolve_ag_attack_target(1)` MUST follow `ag_host.lua:1069` and select lower `Guid(1)`!
    let x_g1: f32 = -2.000_000_238_418_579_f64 as f32;
    let d2_diff_ag = f64::from(x_g1).powi(2) - 4.0_f64;
    assert!(d2_diff_ag > 0.0 && d2_diff_ag <= 1e-6_f64);
    for reversed in [false, true] {
        let view = ZeroCheatView {
            mobs: if reversed {
                vec![
                    make_ent("minotaur", 2, 2.0, 0.0, 0.0),
                    make_ent("minotaur", 1, x_g1, 0.0, 0.0),
                ]
            } else {
                vec![
                    make_ent("minotaur", 1, x_g1, 0.0, 0.0),
                    make_ent("minotaur", 2, 2.0, 0.0, 0.0),
                ]
            },
            ..ZeroCheatView::default()
        };
        let rpcs = try_translate_ag_action(0, 1, &view).unwrap();
        assert!(
            matches!(
                &rpcs[0],
                ClientRpc::LeftClick { action, target: Some(Guid(1)), .. } if action == "ATTACK"
            ),
            "F-104 (reversed={reversed}): Guardian near-tie must select Guid(1), got {rpcs:?}"
        );
    }

    // Part 3 (F-100 & F-104 real Simulation bridge end-to-end):
    // Verify `extract_zero_cheat_view` preserves `ClientHazardSnap.y` AND spatial order:
    // (a) Elevated landed lantern `G1.y = 0.1` (`<= 0.5`) reverses 3D `FindEntities` order to
    //     `3, 2, 1`, so sequential tie-break selects `G1` (`3 -> 2 -> 1`), whereas `G1.y = 0.0`
    //     visits `3, 1, 2` and selects `G2`!
    // (b) Two real `minotaur` Guardians with higher GUID closer by `9.54e-7` still select lower GUID!
    let Some(zip_path) = find_scripts_zip() else {
        skip_or_fail_live("F-100/F-104 R13 bridge test: scripts.zip not found locally");
        return;
    };
    let (mut sim, pg) =
        spawn_combat_sim_world_with_options(&zip_path, None, require_live_tests(), 768999, None)
            .unwrap();
    sim.step_tick().unwrap();

    let (x3, z3) = (2.100_000_1_f64 as f32, 1.2_f32);
    let (x2, z2) = (2.100_000_1_f64 as f32, 1.200_000_4_f64 as f32);
    let (x1, z1) = (2.1_f32, 1.200_000_9_f64 as f32);

    // Spawn lanterns in ascending GUID order `l1 < l2 < l3` so `l1` plays the `G1` role (`y=0.1`),
    // `l2` plays `G2`, and `l3` plays `G3`!
    let (l1_guid, l2_guid, l3_guid, ag1_guid, ag2_guid): (u32, u32, u32, u32, u32) = sim
        .host()
        .lua()
        .load(
            r#"
            local x1, z1, x2, z2, x3, z3, xg1 = ...
            ThePlayer.Transform:SetPosition(0, 0, 0)
            local l1 = SpawnPrefab("lantern")
            local l2 = SpawnPrefab("lantern")
            local l3 = SpawnPrefab("lantern")
            assert(l1.GUID < l2.GUID and l2.GUID < l3.GUID)
            l1.Transform:SetPosition(x1, 0.1, z1)
            l2.Transform:SetPosition(x2, 0.0, z2)
            l3.Transform:SetPosition(x3, 0.0, z3)
            for _, l in ipairs({l1, l2, l3}) do
                if l.components.machine and not l.components.machine:IsOn() then
                    l.components.machine:TurnOn()
                end
            end
            local ag1 = SpawnPrefab("minotaur")
            local ag2 = SpawnPrefab("minotaur")
            assert(ag1.GUID < ag2.GUID)
            ag1.Transform:SetPosition(xg1, 0.0, 0.0)
            ag2.Transform:SetPosition(2.0, 0.0, 0.0)
            return l1.GUID, l2.GUID, l3.GUID, ag1.GUID, ag2.GUID
            "#,
        )
        .call((
            f64::from(x1),
            f64::from(z1),
            f64::from(x2),
            f64::from(z2),
            f64::from(x3),
            f64::from(z3),
            f64::from(x_g1),
        ))
        .unwrap();

    let view_elev = extract_zero_cheat_view(&sim, pg).unwrap();
    let l1_snap = view_elev
        .hazards
        .iter()
        .find(|h| h.guid == Guid(l1_guid))
        .expect("l1 lantern must be extracted");
    assert!(
        (l1_snap.y - 0.1_f32).abs() < 1e-4 && l1_snap.is_active_or_landed,
        "F-100 bridge: l1 must preserve y=0.1 and landed=true, got y={} landed={}",
        l1_snap.y,
        l1_snap.is_active_or_landed
    );
    let ag_pick_elev = try_translate_ag_action(0, 8, &view_elev).unwrap();
    assert!(
        matches!(
            &ag_pick_elev[1],
            ClientRpc::LeftClick { action, target: Some(g), .. }
            if action == "PICKUP" && *g == Guid(l1_guid)
        ),
        "F-100 bridge (l1.y=0.1 -> 3D order l3,l2,l1): expected Guid({l1_guid}), got {ag_pick_elev:?}"
    );
    let c_pick_elev =
        try_translate_combat_action(0, combat_verb::PICKUP_LANTERN, None, None, &view_elev)
            .unwrap();
    assert!(
        matches!(
            &c_pick_elev[1],
            ClientRpc::LeftClick { action, target: Some(g), .. }
            if action == "PICKUP" && *g == Guid(l1_guid)
        ),
        "F-100 bridge combat pickup (l1.y=0.1): expected Guid({l1_guid}), got {c_pick_elev:?}"
    );

    // F-104 bridge check: spatial order puts closer `ag2` before `ag1`, yet verb 1 MUST select
    // lower-GUID `ag1` via sequential `1e-6` tie-break!
    let ag_mobs: Vec<Guid> = view_elev
        .mobs
        .iter()
        .filter(|m| m.prefab == "minotaur")
        .map(|m| m.guid)
        .collect();
    assert_eq!(
        ag_mobs,
        vec![Guid(ag2_guid), Guid(ag1_guid)],
        "expected spatial rank to order closer ag2 before ag1"
    );
    let ag_atk = try_translate_ag_action(0, 1, &view_elev).unwrap();
    assert!(
        matches!(
            &ag_atk[0],
            ClientRpc::LeftClick { action, target: Some(g), .. }
            if action == "ATTACK" && *g == Guid(ag1_guid)
        ),
        "F-104 bridge: Guardian near-tie must select lower Guid({ag1_guid}), got {ag_atk:?}"
    );

    // Drop `l1` back to `y = 0.0`: 3D `FindEntities` order reverts to `l3, l1, l2` -> selects `l2`!
    sim.host()
        .lua()
        .load("local g, x, z = ...; Ents[g].Transform:SetPosition(x, 0.0, z)")
        .call::<()>((l1_guid, f64::from(x1), f64::from(z1)))
        .unwrap();
    let view_flat = extract_zero_cheat_view(&sim, pg).unwrap();
    let ag_pick_flat = try_translate_ag_action(0, 8, &view_flat).unwrap();
    assert!(
        matches!(
            &ag_pick_flat[1],
            ClientRpc::LeftClick { action, target: Some(g), .. }
            if action == "PICKUP" && *g == Guid(l2_guid)
        ),
        "F-100 bridge (l1.y=0.0 -> 3D order l3,l1,l2): expected Guid({l2_guid}), got {ag_pick_flat:?}"
    );
    let _ = l3_guid;
}

#[test]
fn test_f105_and_f106_r14_3d_mask_lua_rpc_parity_and_strict_snapshot_y_deserialization() {
    let make_ent = |prefab: &str, guid: u32, x: f32, y: f32, z: f32| ClientEntitySnap {
        guid: Guid(guid),
        prefab: prefab.to_owned(),
        x,
        y,
        z,
        vx: 0.0,
        vz: 0.0,
        rot_rad: 0.0,
        phys_radius: 1.5,
        anim: "idle".to_owned(),
        anim_frame: 0,
        tags: vec!["epic".to_owned(), "hostile".to_owned()],
        light_radius: 0.0,
        is_hostile: true,
        is_targeting_player: true,
        is_attacking: false,
        is_burning: false,
        is_sleeping: false,
        is_dead: false,
        can_see: true,
        can_attack: true,
    };

    let rt_path = sibling_dst_mcp_root().join("mod/scripts/dst_mcp/ag_lua_runtime.lua");

    // Part 1 (F-105): Elevated Guardians outside the 48u 3D sphere (`(48, 1, 0)` -> 2305 > 2304,
    // `(30, 40, 0)` -> 2500 > 2304) MUST be excluded across native obs/mask, `to_ag_frame_json`,
    // unmodified sibling `ag_lua_runtime.lua`, AND RPC verb 1, while boundary control `(48, 0, 0)`
    // (2304 <= 2304) MUST be included identically across all four!
    for (gx, gy, expected_present) in [(48.0_f32, 1.0_f32, false), (30.0, 40.0, false), (48.0, 0.0, true)] {
        let mut view = ZeroCheatView::default();
        view.world.sim_t = 1.0;
        view.world.tick = 30;
        view.player.hands = Some("hambat".to_owned());
        view.player.hands_pct = 1.0;
        view.player.inv.hambat_cnt = 1;
        view.player.inv.hambat_pct = 1.0;
        view.mobs.push(make_ent("minotaur", 501, gx, gy, 0.0));

        let mut obs_r = [0.0f32; AG_V2_OBS_DIM];
        let mut mm_r = [0u8; AG_V2_MOVE_ACTIONS];
        let mut vm_r = [0u8; AG_V2_VERB_ACTIONS];
        view.encode_ag_v2(&mut obs_r, &mut mm_r, &mut vm_r);

        let exp_f = f32::from(expected_present);
        let exp_u = u8::from(expected_present);
        assert_eq!(obs_r[36], exp_f, "F-105: Guardian obs[36] mismatch at ({gx}, {gy}, 0)");
        assert_eq!(vm_r[1], exp_u, "F-105: Guardian ATTACK_AG mask mismatch at ({gx}, {gy}, 0)");

        let fj = view.to_ag_frame_json("f105_r14", &[]);
        assert_eq!(
            !fj["ag"].is_null(),
            expected_present,
            "F-105: to_ag_frame_json ag presence mismatch at ({gx}, {gy}, 0)"
        );

        let rpcs = try_translate_ag_action(0, 1, &view).unwrap();
        let has_atk = rpcs
            .iter()
            .any(|r| matches!(r, ClientRpc::LeftClick { action, .. } if action == "ATTACK"));
        assert_eq!(has_atk, expected_present, "F-105: Guardian RPC mismatch at ({gx}, {gy}, 0)");

        if rt_path.is_file() {
            let lua = create_isolated_client_lua().unwrap();
            let src = std::fs::read_to_string(&rt_path).unwrap();
            let rt: mlua::Table = lua
                .load(&src)
                .set_name("ag_lua_runtime.lua")
                .eval()
                .unwrap();
            let create_enc: mlua::Function = rt.get("create_encoder").unwrap();
            let enc: mlua::Table = create_enc.call(lua.globals()).unwrap();
            let extract_fn: mlua::Function = enc.get("extract_frame").unwrap();
            let frame_lua = dst_rl::lua_policy::json_to_lua(&lua, &fj).unwrap();
            let res: mlua::Table = extract_fn.call(frame_lua).unwrap();
            let obs_l: mlua::Table = res.get("obs").unwrap();
            let vm_l: mlua::Table = res.get("verb_mask").unwrap();
            for (i, &rv) in obs_r.iter().enumerate() {
                let lv: f64 = obs_l.raw_get(i + 1).unwrap();
                assert!(
                    (lv - f64::from(rv)).abs() < 1e-4,
                    "F-105 ({gx},{gy}) obs[{i}] mismatch: rust={rv} lua={lv}"
                );
            }
            for (i, &rv) in vm_r.iter().enumerate() {
                let lv: u8 = vm_l.raw_get(i + 1).unwrap();
                assert_eq!(lv, rv, "F-105 ({gx},{gy}) vm[{i}] mismatch: rust={rv} lua={lv}");
            }
        } else {
            skip_or_fail_live("F-105 R14 AG Lua check: sibling ag_lua_runtime.lua absent");
        }
    }

    // Part 2 (F-105): Elevated shadow `(30, 1, 0)` (901 > 900) vs boundary control `(30, 0, 0)`
    // and elevated Combat lantern `(3.5, 0.5, 0)` (12.5 > 12.25) MUST keep masks, Lua frame, and
    // RPC translation in lockstep!
    for (sy, expected_sh) in [(1.0_f32, false), (0.0_f32, true)] {
        let mut sh_view = ZeroCheatView::default();
        sh_view.world.sim_t = 1.0;
        sh_view.world.tick = 30;
        sh_view.shadows.push(make_ent("terrorbeak", 502, 30.0, sy, 0.0));
        let mut obs_a = [0.0f32; AG_V2_OBS_DIM];
        let mut mm_a = [0u8; AG_V2_MOVE_ACTIONS];
        let mut vm_a = [0u8; AG_V2_VERB_ACTIONS];
        sh_view.encode_ag_v2(&mut obs_a, &mut mm_a, &mut vm_a);
        assert_eq!(obs_a[95], f32::from(expected_sh));
        assert_eq!(vm_a[2], u8::from(expected_sh));
        let sh_fj = sh_view.to_ag_frame_json("f105_sh", &[]);
        assert_eq!(sh_fj["shadows"].as_array().unwrap().len(), usize::from(expected_sh));
        assert_eq!(sh_view.resolve_ag_attack_target(2).is_some(), expected_sh);
        if rt_path.is_file() {
            let lua = create_isolated_client_lua().unwrap();
            let src = std::fs::read_to_string(&rt_path).unwrap();
            let rt: mlua::Table = lua
                .load(&src)
                .set_name("ag_lua_runtime.lua")
                .eval()
                .unwrap();
            let create_enc: mlua::Function = rt.get("create_encoder").unwrap();
            let enc: mlua::Table = create_enc.call(lua.globals()).unwrap();
            let extract_fn: mlua::Function = enc.get("extract_frame").unwrap();
            let frame_lua = dst_rl::lua_policy::json_to_lua(&lua, &sh_fj).unwrap();
            let res: mlua::Table = extract_fn.call(frame_lua).unwrap();
            let vm_l: mlua::Table = res.get("verb_mask").unwrap();
            assert_eq!(vm_l.raw_get::<u8>(3).unwrap(), u8::from(expected_sh));
        }
    }

    // Multi-Guardian `noattack` + attackable priority: native, Lua frame, and RPC MUST agree.
    let mut mg_view = ZeroCheatView::default();
    mg_view.world.sim_t = 1.0;
    mg_view.world.tick = 30;
    let mut noatk_ag = make_ent("minotaur", 601, 10.0, 0.0, 0.0);
    noatk_ag.tags.push("noattack".to_owned());
    noatk_ag.can_attack = false;
    mg_view.mobs.push(noatk_ag);
    mg_view.mobs.push(make_ent("minotaur", 602, 20.0, 0.0, 0.0));
    let mut obs_mg = [0.0f32; AG_V2_OBS_DIM];
    let mut mm_mg = [0u8; AG_V2_MOVE_ACTIONS];
    let mut vm_mg = [0u8; AG_V2_VERB_ACTIONS];
    mg_view.encode_ag_v2(&mut obs_mg, &mut mm_mg, &mut vm_mg);
    assert_eq!(vm_mg[1], 1);
    let mg_fj = mg_view.to_ag_frame_json("f105_mg", &[]);
    assert_eq!(mg_fj["ag"]["id"], "602");
    assert_eq!(mg_fj["ag"]["can_see"], true);
    assert_eq!(mg_view.resolve_ag_attack_target(1).unwrap().guid, Guid(602));

    let mut c_haz = ZeroCheatView::default();
    c_haz.player.inv.free_slots = 10;
    c_haz.player.inv.bulb_cnt = 1;
    c_haz.hazards.push(ClientHazardSnap {
        guid: Guid(503),
        prefab: "lantern".to_owned(),
        x: 3.5,
        y: 0.5,
        z: 0.0,
        vx: 0.0,
        vz: 0.0,
        radius: 4.0,
        is_damaging: false,
        is_light_source: true,
        is_active_or_landed: true,
        is_interactable: true,
        is_destructible: false,
        can_see: true,
    });
    let mut obs_c = [0.0f32; COMBAT_V2_OBS_DIM];
    let mut mm_c = [0u8; COMBAT_V2_MOVE_ACTIONS];
    let mut vm_c = [0u8; COMBAT_V2_VERB_ACTIONS];
    c_haz.encode_combat_v2(&mut obs_c, &mut mm_c, &mut vm_c);
    assert_eq!(obs_c[613 + 10], 0.0, "F-105: elevated (3.5,0.5,0) lantern is_inter must be 0");
    assert_eq!(vm_c[combat_verb::PICKUP_LANTERN as usize], 0);
    assert_eq!(vm_c[combat_verb::REFUEL_LANTERN as usize], 0);
    assert!(c_haz.resolve_pickup_hazard("lantern", 3.5_f64, 3.5_f32, false).is_none());
    assert!(c_haz.resolve_refuelable_lantern(3.5, 0.2, false).is_none());

    // Part 3 (F-106): Missing `y` field MUST fail fast during JSON deserialization of both
    // `ClientHazardSnap` and `ClientLootSnap` (no silent default to `0.0`).
    let missing_y_hazard = r#"{
        "guid": 1, "prefab": "lantern", "x": 1.0, "z": 0.0,
        "vx": 0.0, "vz": 0.0, "radius": 4.0,
        "is_damaging": false, "is_light_source": true,
        "is_active_or_landed": true, "is_interactable": true,
        "is_destructible": false, "can_see": true
    }"#;
    let err_h = serde_json::from_str::<ClientHazardSnap>(missing_y_hazard).unwrap_err();
    assert!(
        err_h.to_string().contains("missing field `y`"),
        "F-106: expected missing field `y` error for ClientHazardSnap, got: {err_h}"
    );

    let missing_y_loot = r#"{
        "guid": 2, "prefab": "pigskin", "x": 1.0, "z": 0.0,
        "stack_size": 1, "can_see": true
    }"#;
    let err_l = serde_json::from_str::<ClientLootSnap>(missing_y_loot).unwrap_err();
    assert!(
        err_l.to_string().contains("missing field `y`"),
        "F-106: expected missing field `y` error for ClientLootSnap, got: {err_l}"
    );
}

#[test]
fn test_f107_f108_f109_r15_elevated_lua_mask_parity_torch_slots_and_multi_chest() {
    let combat_rt_path = sibling_dst_mcp_root().join("mod/scripts/dst_mcp/combat_lua_runtime.lua");
    let ag_rt_path = sibling_dst_mcp_root().join("mod/scripts/dst_mcp/ag_lua_runtime.lua");

    let assert_combat_lua_parity = |label: &str,
                                    view: &ZeroCheatView,
                                    obs_r: &[f32; COMBAT_V2_OBS_DIM],
                                    vm_r: &[u8; COMBAT_V2_VERB_ACTIONS]| {
        if !combat_rt_path.is_file() {
            skip_or_fail_live("F-107 Combat Lua parity: sibling combat_lua_runtime.lua absent");
            return;
        }
        let lua = create_isolated_client_lua().unwrap();
        let rt_bytes = std::fs::read(&combat_rt_path).unwrap();
        let rt_mod: mlua::Table = lua
            .load(&rt_bytes)
            .set_name("combat_lua_runtime.lua")
            .set_mode(mlua::ChunkMode::Text)
            .eval()
            .unwrap();
        let create_enc: mlua::Function = rt_mod.get("create_encoder").unwrap();
        let opts = lua.create_table().unwrap();
        opts.set("live_craft_guard", false).unwrap();
        let enc: mlua::Table = create_enc.call((lua.globals(), opts)).unwrap();
        let extract_fn: mlua::Function = enc.get("extract_frame").unwrap();
        let fj = view.to_combat_frame_json(&[]);
        let frame_lua = dst_rl::lua_policy::json_to_lua(&lua, &fj).unwrap();
        let res: mlua::Table = extract_fn.call(frame_lua).unwrap();
        let obs_l: mlua::Table = res.get("obs").unwrap();
        let vm_l: mlua::Table = res.get("verb_mask").unwrap();
        for (i, &rv) in obs_r.iter().enumerate() {
            let lv: f64 = obs_l.raw_get(i + 1).unwrap();
            assert!(
                (lv - f64::from(rv)).abs() < 1e-4,
                "{label} Combat obs[{i}] mismatch: rust={rv} lua={lv}"
            );
        }
        for (i, &rv) in vm_r.iter().enumerate() {
            let lv: u8 = vm_l.raw_get(i + 1).unwrap();
            assert_eq!(lv, rv, "{label} Combat vm[{i}] mismatch: rust={rv} lua={lv}");
        }
    };

    let assert_ag_lua_parity = |label: &str,
                                view: &ZeroCheatView,
                                obs_r: &[f32; AG_V2_OBS_DIM],
                                vm_r: &[u8; AG_V2_VERB_ACTIONS]| {
        if !ag_rt_path.is_file() {
            skip_or_fail_live("F-107/F-108/F-109 AG Lua parity: sibling ag_lua_runtime.lua absent");
            return;
        }
        let lua = create_isolated_client_lua().unwrap();
        let src = std::fs::read_to_string(&ag_rt_path).unwrap();
        let rt: mlua::Table = lua
            .load(&src)
            .set_name("ag_lua_runtime.lua")
            .eval()
            .unwrap();
        let create_enc: mlua::Function = rt.get("create_encoder").unwrap();
        let enc: mlua::Table = create_enc.call(lua.globals()).unwrap();
        dst_rl::lua_policy::install_ag_3d_chest_mask_gate(&lua, &enc).unwrap();
        let extract_fn: mlua::Function = enc.get("extract_frame").unwrap();
        let fj = view.to_ag_frame_json(label, &[]);
        let frame_lua = dst_rl::lua_policy::json_to_lua(&lua, &fj).unwrap();
        let res: mlua::Table = extract_fn.call(frame_lua).unwrap();
        let obs_l: mlua::Table = res.get("obs").unwrap();
        let vm_l: mlua::Table = res.get("verb_mask").unwrap();
        for (i, &rv) in obs_r.iter().enumerate() {
            let lv: f64 = obs_l.raw_get(i + 1).unwrap();
            assert!(
                (lv - f64::from(rv)).abs() < 1e-4,
                "{label} AG obs[{i}] mismatch: rust={rv} lua={lv}"
            );
        }
        for (i, &rv) in vm_r.iter().enumerate() {
            let lv: u8 = vm_l.raw_get(i + 1).unwrap();
            assert_eq!(lv, rv, "{label} AG vm[{i}] mismatch: rust={rv} lua={lv}");
        }
    };

    let make_haz = |guid: u32, prefab: &str, x: f32, y: f32, z: f32, r: f32, landed: bool| {
        ClientHazardSnap {
            guid: Guid(guid),
            prefab: prefab.to_owned(),
            x,
            y,
            z,
            vx: 0.0,
            vz: 0.0,
            radius: r,
            is_damaging: false,
            is_light_source: true,
            is_active_or_landed: landed,
            is_interactable: true,
            is_destructible: false,
            can_see: true,
        }
    };

    // -------------------------------------------------------------------------
    // 1. F-107 (Combat): Elevated `(3.5, 0.5, 0)` vs boundary `(3.5, 0.0, 0)`
    //    lantern & torch — full 965-float obs, 44-verb mask (native == sibling Lua),
    //    observable lighting preserved, AND actual `try_translate_combat_action` RPC parity!
    // -------------------------------------------------------------------------
    for (ly, expected_inter) in [(0.5_f32, false), (0.0_f32, true)] {
        let mut view = ZeroCheatView::default();
        view.world.sim_t = 1.0;
        view.world.tick = 30;
        view.player.in_light = true;
        view.player.light_val = 0.8;
        view.player.inv.free_slots = 10;
        view.player.inv.bulb_cnt = 1;
        view.hazards
            .push(make_haz(701, "lantern", 3.5, ly, 0.0, 4.0, true));

        let mut obs_r = [0.0f32; COMBAT_V2_OBS_DIM];
        let mut mm_r = [0u8; COMBAT_V2_MOVE_ACTIONS];
        let mut vm_r = [0u8; COMBAT_V2_VERB_ACTIONS];
        view.encode_combat_v2(&mut obs_r, &mut mm_r, &mut vm_r);

        // Observable light source and position MUST remain intact even when elevated!
        assert_eq!(obs_r[613], 1.0);
        assert_eq!(obs_r[613 + 9], 1.0, "F-107: lantern is_light_source must stay 1");
        assert_eq!(obs_r[613 + 10], f32::from(expected_inter));
        assert_eq!(vm_r[combat_verb::PICKUP_LANTERN as usize], u8::from(expected_inter));
        assert_eq!(vm_r[combat_verb::REFUEL_LANTERN as usize], u8::from(expected_inter));
        assert_combat_lua_parity(&format!("f107_combat_lantern_y_{ly}"), &view, &obs_r, &vm_r);

        let pick_rpcs =
            try_translate_combat_action(0, combat_verb::PICKUP_LANTERN, None, None, &view).unwrap();
        let has_pick = pick_rpcs
            .iter()
            .any(|r| matches!(r, ClientRpc::LeftClick { action, target: Some(g), .. } if action == "PICKUP" && *g == Guid(701)));
        assert_eq!(has_pick, expected_inter);

        let refuel_res =
            try_translate_combat_action(0, combat_verb::REFUEL_LANTERN, None, None, &view);
        if expected_inter {
            let rpcs = refuel_res.expect("boundary grounded lantern refuel must succeed");
            assert!(rpcs.iter().any(|r| matches!(
                r,
                ClientRpc::ControllerUseItemOnSceneFromInvTile { action, target: Some(g), .. }
                if action == "ADDFUEL" && *g == Guid(701)
            )));
        } else {
            assert!(
                refuel_res.is_err(),
                "F-107: elevated (3.5,0.5,0) lantern refuel must be rejected (and masked 0 in both native & Lua)"
            );
        }
    }

    for (ty, expected_inter) in [(0.5_f32, false), (0.0_f32, true)] {
        let mut view = ZeroCheatView::default();
        view.world.sim_t = 1.0;
        view.world.tick = 30;
        view.player.in_light = true;
        view.player.light_val = 0.8;
        view.player.inv.free_slots = 10;
        view.hazards
            .push(make_haz(702, "torch", 3.5, ty, 0.0, 3.0, true));

        let mut obs_r = [0.0f32; COMBAT_V2_OBS_DIM];
        let mut mm_r = [0u8; COMBAT_V2_MOVE_ACTIONS];
        let mut vm_r = [0u8; COMBAT_V2_VERB_ACTIONS];
        view.encode_combat_v2(&mut obs_r, &mut mm_r, &mut vm_r);

        assert_eq!(obs_r[613 + 9], 1.0, "F-107: Combat torch light source preserved");
        assert_eq!(obs_r[613 + 10], f32::from(expected_inter));
        assert_eq!(vm_r[combat_verb::PICKUP_TORCH as usize], u8::from(expected_inter));
        assert_combat_lua_parity(&format!("f107_combat_torch_y_{ty}"), &view, &obs_r, &vm_r);

        let pick_rpcs =
            try_translate_combat_action(0, combat_verb::PICKUP_TORCH, None, None, &view).unwrap();
        let has_pick = pick_rpcs
            .iter()
            .any(|r| matches!(r, ClientRpc::LeftClick { action, target: Some(g), .. } if action == "PICKUP" && *g == Guid(702)));
        assert_eq!(has_pick, expected_inter);
    }

    // -------------------------------------------------------------------------
    // 2. F-107 (AG): Elevated vs boundary ground lantern — including bridge-derived
    //    `is_active_or_landed = (y <= 0.5)` (`false` at `y = 2.0` from `sim_bridge.rs:805`),
    //    chest illumination preservation, multi-lantern selection, ground torch, and chest (`F-110`)!
    // -------------------------------------------------------------------------
    for (ly, landed_flag, expected_inter) in [
        (2.0_f32, false, false), // exact bridge-derived `sim_bridge.rs:805` state (`y > 0.5`)
        (2.0_f32, true, false),  // synthetic landed elevated state
        (0.0_f32, true, true),   // boundary grounded control
    ] {
        let mut view = ZeroCheatView::default();
        view.world.sim_t = 1.0;
        view.world.tick = 30;
        view.player.in_light = true;
        view.player.light_val = 0.8;
        view.player.inv.bulb_cnt = 1;
        // Exact binary `3.1875 <= 3.2`: `(3.1875, 2.0, 0)` has d2_3d = 14.16 > 12.25; `(3.1875, 0, 0)` has d2_3d = 10.16 <= 12.25.
        view.hazards
            .push(make_haz(711, "lantern", 3.1875, ly, 0.0, 4.0, landed_flag));
        // Also place a grounded chest at `(2.0, 0, 0)` illuminated ONLY by the ground lantern!
        // Even when the lantern is bridge-derived (`landed_flag = false` at `y = 2.0`), its light
        // circle MUST still illuminate the chest in unmodified sibling `ag_lua_runtime.lua`!
        view.loot.push(ClientLootSnap {
            guid: Guid(712),
            prefab: "minotaurchest".to_owned(),
            x: 2.0,
            y: 0.0,
            z: 0.0,
            stack_size: 1,
            can_see: true,
        });

        let mut obs_r = [0.0f32; AG_V2_OBS_DIM];
        let mut mm_r = [0u8; AG_V2_MOVE_ACTIONS];
        let mut vm_r = [0u8; AG_V2_VERB_ACTIONS];
        view.encode_ag_v2(&mut obs_r, &mut mm_r, &mut vm_r);

        assert_eq!(obs_r[147], 1.0, "F-107: AG lantern position obs preserved (y={ly}, landed={landed_flag})");
        assert!((obs_r[148] - 3.1875 / 25.0).abs() < 1e-5);
        assert_eq!(vm_r[8], u8::from(expected_inter), "F-107: AG PICKUP_LANTERN mask");
        assert_eq!(vm_r[13], u8::from(expected_inter), "F-107: AG REFUEL mask");
        assert_eq!(vm_r[17], 1, "F-107: chest illuminated by elevated lantern remains openable");
        assert_ag_lua_parity(
            &format!("f107_ag_lantern_y_{ly}_landed_{landed_flag}"),
            &view,
            &obs_r,
            &vm_r,
        );

        let pick_rpcs = try_translate_ag_action(0, 8, &view).unwrap();
        let has_pick = pick_rpcs
            .iter()
            .any(|r| matches!(r, ClientRpc::LeftClick { action, target: Some(g), .. } if action == "PICKUP" && *g == Guid(711)));
        assert_eq!(has_pick, expected_inter);

        let refuel_res = try_translate_ag_action(0, 13, &view);
        assert_eq!(refuel_res.is_ok(), expected_inter);

        let chest_rpcs = try_translate_ag_action(0, 17, &view).unwrap();
        assert!(chest_rpcs.iter().any(|r| matches!(
            r,
            ClientRpc::LeftClick { action, target: Some(g), .. }
            if action == "RUMMAGE" && *g == Guid(712)
        )));
    }

    // Multi-lantern AG: nearer bridge-derived elevated `(2.0, 3.0, 0)` (`landed = false`) +
    // farther grounded `(3.0, 0.0, 0)` (`landed = true`) needing fuel.
    {
        let mut view = ZeroCheatView::default();
        view.world.sim_t = 1.0;
        view.world.tick = 30;
        view.player.in_light = true;
        view.player.light_val = 0.8;
        view.player.inv.bulb_cnt = 1;
        view.hazards
            .push(make_haz(715, "lantern", 2.0, 3.0, 0.0, 4.0, false));
        view.hazards
            .push(make_haz(716, "lantern", 3.0, 0.0, 0.0, 4.0, true));

        let mut obs_r = [0.0f32; AG_V2_OBS_DIM];
        let mut mm_r = [0u8; AG_V2_MOVE_ACTIONS];
        let mut vm_r = [0u8; AG_V2_VERB_ACTIONS];
        view.encode_ag_v2(&mut obs_r, &mut mm_r, &mut vm_r);

        assert!((obs_r[148] - 3.0 / 25.0).abs() < 1e-5, "F-107: primary lantern skips elevated");
        assert_eq!(vm_r[8], 1);
        assert_eq!(vm_r[13], 1);
        assert_ag_lua_parity("f107_ag_multi_lantern", &view, &obs_r, &vm_r);
        let refuel_rpcs = try_translate_ag_action(0, 13, &view).unwrap();
        assert!(refuel_rpcs.iter().any(|r| matches!(
            r,
            ClientRpc::ControllerUseItemOnSceneFromInvTile { action, target: Some(g), .. }
            if action == "ADDFUEL" && *g == Guid(716)
        )));
    }

    // AG Torch elevated `(3.1875, 2.0, 0)` vs boundary `(3.1875, 0.0, 0)`
    for (ty, expected_inter) in [(2.0_f32, false), (0.0_f32, true)] {
        let mut view = ZeroCheatView::default();
        view.world.sim_t = 1.0;
        view.world.tick = 30;
        view.player.in_light = true;
        view.player.light_val = 0.8;
        view.hazards
            .push(make_haz(721, "torch", 3.1875, ty, 0.0, 3.0, true));

        let mut obs_r = [0.0f32; AG_V2_OBS_DIM];
        let mut mm_r = [0u8; AG_V2_MOVE_ACTIONS];
        let mut vm_r = [0u8; AG_V2_VERB_ACTIONS];
        view.encode_ag_v2(&mut obs_r, &mut mm_r, &mut vm_r);

        assert_eq!(obs_r[156], 1.0, "F-107: AG torch position preserved");
        assert_eq!(vm_r[15], u8::from(expected_inter));
        assert_ag_lua_parity(&format!("f107_ag_torch_y_{ty}"), &view, &obs_r, &vm_r);

        let pick_rpcs = try_translate_ag_action(0, 15, &view).unwrap();
        let has_pick = pick_rpcs
            .iter()
            .any(|r| matches!(r, ClientRpc::LeftClick { action, target: Some(g), .. } if action == "PICKUP" && *g == Guid(721)));
        assert_eq!(has_pick, expected_inter);
    }

    // F-110: AG Chest elevated `(2.5, 3.0, 0)` vs boundary `(2.8, 0.0, 0)` —
    // MUST preserve visible chest presence & coordinates in BOTH `obs[190..193]` and
    // `to_ag_frame_json["loot"]` while disabling verb `17` & `RUMMAGE` when outside 3.5u 3D!
    let ag_wt_path = sibling_dst_mcp_root().join("mod/scripts/dst_mcp/ag_lua_weights.lua");
    for (cx, cy, expected_open) in [(2.5_f32, 3.0_f32, false), (2.8_f32, 0.0_f32, true)] {
        let mut view = ZeroCheatView::default();
        view.world.sim_t = 1.0;
        view.world.tick = 30;
        view.player.in_light = true;
        view.player.light_val = 0.8;
        view.player.hands = Some("lantern".to_owned());
        view.player.hands_pct = 0.8;
        view.player.inv.has_lantern_carried = true;
        view.player.inv.lantern_pct = 0.8;
        view.loot.push(ClientLootSnap {
            guid: Guid(731),
            prefab: "minotaurchest".to_owned(),
            x: cx,
            y: cy,
            z: 0.0,
            stack_size: 1,
            can_see: true,
        });

        let mut obs_r = [0.0f32; AG_V2_OBS_DIM];
        let mut mm_r = [0u8; AG_V2_MOVE_ACTIONS];
        let mut vm_r = [0u8; AG_V2_VERB_ACTIONS];
        view.encode_ag_v2(&mut obs_r, &mut mm_r, &mut vm_r);

        // Visible chest presence, coordinates, and clearance MUST stay observable even when elevated!
        assert_eq!(obs_r[190], 1.0, "F-110: chest presence obs[190] preserved at ({cx}, {cy}, 0)");
        assert!((obs_r[191] - cx / 25.0).abs() < 1e-5, "F-110: chest x obs[191] preserved");
        assert_eq!(obs_r[192], 0.0, "F-110: chest z obs[192] preserved");
        assert_eq!(obs_r[193], 1.0, "F-110: chest clearance obs[193] preserved");
        assert_eq!(vm_r[17], u8::from(expected_open), "F-110: verb 17 gated by 3D sphere");

        let fj = view.to_ag_frame_json("f110_chest", &[]);
        let loot_arr = fj["loot"].as_array().unwrap();
        assert_eq!(loot_arr.len(), 1, "F-110: elevated chest preserved in Lua loot projection");
        assert_eq!(loot_arr[0]["prefab"], "minotaurchest");
        assert_eq!(loot_arr[0]["x"].as_f64().unwrap() as f32, cx);
        assert_eq!(loot_arr[0]["can_open"], expected_open);

        assert_ag_lua_parity(&format!("f110_ag_chest_{cx}_{cy}"), &view, &obs_r, &vm_r);

        if ag_rt_path.is_file() && ag_wt_path.is_file() {
            let pol = AgLuaPolicy::load(&ag_rt_path, &ag_wt_path).unwrap();
            let (dec, legal) = pol.step_frame_with_legal_verbs(&view, &[]).unwrap();
            assert_eq!(
                legal.contains(&17),
                expected_open,
                "F-110: production AgLuaPolicy legal_verbs must gate verb 17 at ({cx}, {cy}, 0): {legal:?}"
            );
            if !expected_open {
                assert_ne!(dec.verb, 17, "F-110: AgLuaPolicy must never pick verb 17 for elevated chest");
            }
        } else {
            skip_or_fail_live("F-110/F-112: sibling ag_lua_runtime.lua or ag_lua_weights.lua absent");
        }

        let chest_rpcs = try_translate_ag_action(0, 17, &view).unwrap();
        let has_rummage = chest_rpcs
            .iter()
            .any(|r| matches!(r, ClientRpc::LeftClick { action, target: Some(g), .. } if action == "RUMMAGE" && *g == Guid(731)));
        assert_eq!(has_rummage, expected_open);
    }

    // -------------------------------------------------------------------------
    // 3. F-108 (AG torch slot & 16-record cap):
    //    (a) 4 nearer airborne torches (`1.0..1.6u`) + 1 landed 5th torch (`2.0u`)
    //    (b) 16 landed torches at `3.21u` + 17th landed torch at `(3.19, 0.4, 0)` (outside vs inside
    //        Lua's `MAX_RT = 16` record limit, while keeping ambient light contribution!)
    // -------------------------------------------------------------------------
    {
        let mut view = ZeroCheatView::default();
        view.world.sim_t = 1.0;
        view.world.tick = 30;
        view.player.in_light = true;
        view.player.light_val = 0.8;
        for (idx, x) in [1.0_f32, 1.2, 1.4, 1.6].into_iter().enumerate() {
            view.hazards
                .push(make_haz(740 + idx as u32, "torch", x, 0.2, 0.0, 3.0, false));
        }
        view.hazards
            .push(make_haz(744, "torch", 2.0, 0.0, 0.0, 3.0, true));

        let mut obs_r = [0.0f32; AG_V2_OBS_DIM];
        let mut mm_r = [0u8; AG_V2_MOVE_ACTIONS];
        let mut vm_r = [0u8; AG_V2_VERB_ACTIONS];
        view.encode_ag_v2(&mut obs_r, &mut mm_r, &mut vm_r);

        assert_eq!(vm_r[15], 0, "F-108: 5th landed torch outside 4 encoded slots must disable verb 15");
        assert_ag_lua_parity("f108_ag_5_torches_blocked", &view, &obs_r, &vm_r);
        let rpcs = try_translate_ag_action(0, 15, &view).unwrap();
        assert!(
            !rpcs.iter().any(|r| matches!(r, ClientRpc::LeftClick { action, .. } if action == "PICKUP")),
            "F-108: RPC verb 15 must NOT pick up 5th torch outside 4 encoded slots"
        );

        // Moving the landed torch into the top 4 slots (`0.5u`) enables native, Lua, AND RPC!
        view.hazards.last_mut().unwrap().x = 0.5;
        view.encode_ag_v2(&mut obs_r, &mut mm_r, &mut vm_r);
        assert_eq!(vm_r[15], 1, "F-108: landed torch inside 4 encoded slots enables verb 15");
        assert_ag_lua_parity("f108_ag_5_torches_eligible", &view, &obs_r, &vm_r);
        let rpcs_ok = try_translate_ag_action(0, 15, &view).unwrap();
        assert!(rpcs_ok.iter().any(|r| matches!(
            r,
            ClientRpc::LeftClick { action, target: Some(g), .. }
            if action == "PICKUP" && *g == Guid(744)
        )));
    }

    // F-108 (17-torch `MAX_RT = 16` record cap): 16 torches at `3.21u` + 17th landed torch at
    // `(3.19, 0.4, 0.0)` (3D dist^2 = 10.3361 <= 12.25, XZ = 3.19 <= 3.2):
    // - Outside cap (index 16): disabled in native, Lua, and RPC, while ambient light still illuminates chest!
    // - Inside cap (index 15): enabled in native, Lua, and RPC targeting the 3.19u torch!
    for place_inside_cap in [false, true] {
        let mut view = ZeroCheatView::default();
        view.world.sim_t = 1.0;
        view.world.tick = 30;
        view.player.in_light = true;
        view.player.light_val = 0.8;
        for idx in 0..16u32 {
            // Small light radius (0.5u) on the 16 torches at 3.21u cannot reach chest at (2.0, 0, 0).
            view.hazards
                .push(make_haz(800 + idx, "torch", 3.21, 0.0, 0.0, 0.5, true));
        }
        // 17th torch at (3.19, 0.4, 0.0) has radius 4.0u, illuminating the chest at (2.0, 0, 0)!
        let eligible_torch = make_haz(899, "torch", 3.19, 0.4, 0.0, 4.0, true);
        if place_inside_cap {
            view.hazards.insert(15, eligible_torch);
        } else {
            view.hazards.push(eligible_torch);
        }
        view.loot.push(ClientLootSnap {
            guid: Guid(898),
            prefab: "minotaurchest".to_owned(),
            x: 2.0,
            y: 0.0,
            z: 0.0,
            stack_size: 1,
            can_see: true,
        });

        let mut obs_r = [0.0f32; AG_V2_OBS_DIM];
        let mut mm_r = [0u8; AG_V2_MOVE_ACTIONS];
        let mut vm_r = [0u8; AG_V2_VERB_ACTIONS];
        view.encode_ag_v2(&mut obs_r, &mut mm_r, &mut vm_r);

        assert_eq!(
            vm_r[15],
            u8::from(place_inside_cap),
            "F-108: 17-torch MAX_RT=16 cap (inside={place_inside_cap})"
        );
        // Chest at (2.0, 0, 0) MUST remain illuminated by the 17th torch's ambient light even when outside MAX_RT!
        assert_eq!(vm_r[17], 1, "F-108: 17th torch ambient light preserved");
        assert_ag_lua_parity(
            if place_inside_cap {
                "f108_ag_17_torches_inside_cap"
            } else {
                "f108_ag_17_torches_outside_cap"
            },
            &view,
            &obs_r,
            &vm_r,
        );

        let rpcs = try_translate_ag_action(0, 15, &view).unwrap();
        let picked = rpcs.iter().any(|r| {
            matches!(
                r,
                ClientRpc::LeftClick { action, target: Some(g), .. }
                if action == "PICKUP" && *g == Guid(899)
            )
        });
        assert_eq!(picked, place_inside_cap);
    }

    // -------------------------------------------------------------------------
    // 4. F-109 (AG multi-chest): Reversed order `(5,0,0)` before `(2,0,0)` —
    //    both unobstructed AND tentacle-obstructed, plus distant-only reversal!
    // -------------------------------------------------------------------------
    for obstruct_near_chest in [false, true] {
        let mut view = ZeroCheatView::default();
        view.world.sim_t = 1.0;
        view.world.tick = 30;
        view.player.in_light = true;
        view.player.light_val = 0.8;
        view.player.hands = Some("lantern".to_owned());
        view.player.hands_pct = 0.8;
        view.player.inv.has_lantern_carried = true;
        view.player.inv.lantern_pct = 0.8;
        // Reversed input order: distant `(5, 0, 0)` listed BEFORE reachable `(2, 0, 0)`!
        view.loot.push(ClientLootSnap {
            guid: Guid(751),
            prefab: "minotaurchest".to_owned(),
            x: 5.0,
            y: 0.0,
            z: 0.0,
            stack_size: 1,
            can_see: true,
        });
        view.loot.push(ClientLootSnap {
            guid: Guid(752),
            prefab: "minotaurchest".to_owned(),
            x: 2.0,
            y: 0.0,
            z: 0.0,
            stack_size: 1,
            can_see: true,
        });
        if obstruct_near_chest {
            view.tentacles.push(ClientEntitySnap {
                guid: Guid(753),
                prefab: "bigshadowtentacle".to_owned(),
                x: 2.5,
                y: 0.0,
                z: 0.0,
                vx: 0.0,
                vz: 0.0,
                rot_rad: 0.0,
                phys_radius: 0.5,
                anim: "atk_loop".to_owned(),
                anim_frame: 2,
                tags: vec!["hostile".to_owned()],
                light_radius: 0.0,
                is_hostile: true,
                is_targeting_player: true,
                is_attacking: true,
                is_burning: false,
                is_sleeping: false,
                is_dead: false,
                can_see: true,
                can_attack: false,
            });
        }

        let mut obs_r = [0.0f32; AG_V2_OBS_DIM];
        let mut mm_r = [0u8; AG_V2_MOVE_ACTIONS];
        let mut vm_r = [0u8; AG_V2_VERB_ACTIONS];
        view.encode_ag_v2(&mut obs_r, &mut mm_r, &mut vm_r);

        assert_eq!(obs_r[190], 1.0);
        assert!(
            (obs_r[191] - 2.0 / 25.0).abs() < 1e-5,
            "F-109: reversed multi-chest must deterministically select (2,0,0)"
        );
        assert_eq!(obs_r[193], f32::from(!obstruct_near_chest));
        assert_eq!(vm_r[17], u8::from(!obstruct_near_chest));
        assert_ag_lua_parity(
            if obstruct_near_chest {
                "f109_ag_multichest_obstructed"
            } else {
                "f109_ag_multichest_clear"
            },
            &view,
            &obs_r,
            &vm_r,
        );
        if !obstruct_near_chest {
            let rpcs = try_translate_ag_action(0, 17, &view).unwrap();
            assert!(rpcs.iter().any(|r| matches!(
                r,
                ClientRpc::LeftClick { action, target: Some(g), .. }
                if action == "RUMMAGE" && *g == Guid(752)
            )));
        }
    }

    // Distant-only reversed multi-chest `(10, 0, 0)` before `(5, 0, 0)` selects `(5, 0, 0)` cleanly!
    {
        let mut view = ZeroCheatView::default();
        view.world.sim_t = 1.0;
        view.world.tick = 30;
        view.player.in_light = true;
        view.player.light_val = 0.8;
        view.loot.push(ClientLootSnap {
            guid: Guid(761),
            prefab: "minotaurchest".to_owned(),
            x: 10.0,
            y: 0.0,
            z: 0.0,
            stack_size: 1,
            can_see: true,
        });
        view.loot.push(ClientLootSnap {
            guid: Guid(762),
            prefab: "minotaurchest".to_owned(),
            x: 5.0,
            y: 0.0,
            z: 0.0,
            stack_size: 1,
            can_see: true,
        });
        let mut obs_r = [0.0f32; AG_V2_OBS_DIM];
        let mut mm_r = [0u8; AG_V2_MOVE_ACTIONS];
        let mut vm_r = [0u8; AG_V2_VERB_ACTIONS];
        view.encode_ag_v2(&mut obs_r, &mut mm_r, &mut vm_r);
        assert!((obs_r[191] - 5.0 / 25.0).abs() < 1e-5);
        assert_eq!(vm_r[17], 0);
        assert_ag_lua_parity("f109_ag_distant_multichest", &view, &obs_r, &vm_r);
    }
}

#[test]
fn test_f111_r17_unlit_elevated_and_landed_lantern_no_phantom_light() {
    let ag_rt_path = sibling_dst_mcp_root().join("mod/scripts/dst_mcp/ag_lua_runtime.lua");

    let eval_ag_lua_vm = |label: &str, view: &ZeroCheatView| -> Option<[u8; AG_V2_VERB_ACTIONS]> {
        if !ag_rt_path.is_file() {
            skip_or_fail_live("F-111 AG Lua check: sibling ag_lua_runtime.lua absent");
            return None;
        }
        let lua = create_isolated_client_lua().unwrap();
        let src = std::fs::read_to_string(&ag_rt_path).unwrap();
        let rt: mlua::Table = lua
            .load(&src)
            .set_name("ag_lua_runtime.lua")
            .eval()
            .unwrap();
        let create_enc: mlua::Function = rt.get("create_encoder").unwrap();
        let enc: mlua::Table = create_enc.call(lua.globals()).unwrap();
        dst_rl::lua_policy::install_ag_3d_chest_mask_gate(&lua, &enc).unwrap();
        let extract_fn: mlua::Function = enc.get("extract_frame").unwrap();
        let fj = view.to_ag_frame_json(label, &[]);
        let frame_lua = dst_rl::lua_policy::json_to_lua(&lua, &fj).unwrap();
        let res: mlua::Table = extract_fn.call(frame_lua).unwrap();
        let vm_l: mlua::Table = res.get("verb_mask").unwrap();
        let mut out = [0u8; AG_V2_VERB_ACTIONS];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = vm_l.raw_get(i + 1).unwrap();
        }
        Some(out)
    };

    // Part 1: Bridge-derived unlit elevated lantern (`y = 2.0`, `radius = 0.0`,
    // `is_light_source = false`, `is_active_or_landed = false`) at `(1.0, 2.0, 0.0)` with a
    // nearby chest at `(2.0, 0.0, 0.0)` and NO other illumination MUST NOT phantom-illuminate the
    // chest in unmodified sibling `ag_lua_runtime.lua`!
    {
        let mut view = ZeroCheatView::default();
        view.world.sim_t = 1.0;
        view.world.tick = 30;
        view.player.in_light = false;
        view.player.light_val = 0.0;
        view.player.inv.bulb_cnt = 1;
        view.hazards.push(ClientHazardSnap {
            guid: Guid(910),
            prefab: "lantern".to_owned(),
            x: 1.0,
            y: 2.0,
            z: 0.0,
            vx: 0.0,
            vz: 0.0,
            radius: 0.0,
            is_damaging: false,
            is_light_source: false,
            is_active_or_landed: false,
            is_interactable: true,
            is_destructible: false,
            can_see: true,
        });
        view.loot.push(ClientLootSnap {
            guid: Guid(911),
            prefab: "minotaurchest".to_owned(),
            x: 2.0,
            y: 0.0,
            z: 0.0,
            stack_size: 1,
            can_see: true,
        });

        let fj = view.to_ag_frame_json("f111_unlit_elev", &[]);
        assert_eq!(
            fj["lights"].as_array().unwrap().len(),
            0,
            "F-111: unlit elevated lantern must not emit phantom light in AG frame"
        );
        let mut obs_r = [0.0f32; AG_V2_OBS_DIM];
        let mut mm_r = [0u8; AG_V2_MOVE_ACTIONS];
        let mut vm_r = [0u8; AG_V2_VERB_ACTIONS];
        view.encode_ag_v2(&mut obs_r, &mut mm_r, &mut vm_r);
        assert_eq!(obs_r[147], 0.0);
        assert_eq!(vm_r[8], 0);
        assert_eq!(vm_r[13], 0);
        if let Some(vm_l) = eval_ag_lua_vm("f111_unlit_elev", &view) {
            assert_eq!(vm_l[8], 0);
            assert_eq!(vm_l[13], 0);
            assert_eq!(
                vm_l[17], 0,
                "F-111: unlit elevated lantern must NOT phantom-illuminate chest at (2,0,0)"
            );
        }
    }

    // Part 2: Bridge-derived unlit LANDED lantern (`y = 0.0`, `radius = 0.0`,
    // `is_light_source = false`, `is_active_or_landed = true`) MUST remain pickupable (`vm[8]=1`)
    // without phantom-illuminating the nearby chest (`vm_lua[17]=0`) or enabling refuel (`vm[13]=0`).
    {
        let mut view = ZeroCheatView::default();
        view.world.sim_t = 1.0;
        view.world.tick = 30;
        view.player.in_light = false;
        view.player.light_val = 0.0;
        view.player.inv.bulb_cnt = 1;
        view.hazards.push(ClientHazardSnap {
            guid: Guid(912),
            prefab: "lantern".to_owned(),
            x: 1.0,
            y: 0.0,
            z: 0.0,
            vx: 0.0,
            vz: 0.0,
            radius: 0.0,
            is_damaging: false,
            is_light_source: false,
            is_active_or_landed: true,
            is_interactable: true,
            is_destructible: false,
            can_see: true,
        });
        view.loot.push(ClientLootSnap {
            guid: Guid(913),
            prefab: "minotaurchest".to_owned(),
            x: 2.0,
            y: 0.0,
            z: 0.0,
            stack_size: 1,
            can_see: true,
        });

        let fj = view.to_ag_frame_json("f111_unlit_landed", &[]);
        let lights_arr = fj["lights"].as_array().unwrap();
        assert_eq!(lights_arr.len(), 1);
        assert_eq!(lights_arr[0]["r"].as_f64().unwrap(), 0.0);
        assert_eq!(lights_arr[0]["vis"], true);

        let mut obs_r = [0.0f32; AG_V2_OBS_DIM];
        let mut mm_r = [0u8; AG_V2_MOVE_ACTIONS];
        let mut vm_r = [0u8; AG_V2_VERB_ACTIONS];
        view.encode_ag_v2(&mut obs_r, &mut mm_r, &mut vm_r);
        assert_eq!(obs_r[147], 1.0);
        assert_eq!(vm_r[8], 1, "F-111: unlit landed lantern remains pickupable");
        assert_eq!(vm_r[13], 0, "F-111: unlit landed lantern (r=0 <= 0.5) not refuelable");
        let pick_rpcs = try_translate_ag_action(0, 8, &view).unwrap();
        assert!(pick_rpcs.iter().any(|r| matches!(
            r,
            ClientRpc::LeftClick { action, target: Some(g), .. }
            if action == "PICKUP" && *g == Guid(912)
        )));
        if let Some(vm_l) = eval_ag_lua_vm("f111_unlit_landed", &view) {
            assert_eq!(vm_l[8], 1);
            assert_eq!(vm_l[13], 0);
            assert_eq!(
                vm_l[17], 0,
                "F-111: unlit landed lantern (r=0) must NOT phantom-illuminate chest at (2,0,0)"
            );
        }
    }

    // Part 3: End-to-end real `Simulation` bridge extraction (`extract_zero_cheat_view`) verifying
    // actual emitted light radii for unlit elevated, unlit landed, and lit elevated lanterns!
    let Some(zip_path) = find_scripts_zip() else {
        skip_or_fail_live("F-111 real-Simulation bridge check: DST scripts.zip not found");
        return;
    };
    let (mut sim, pg) =
        spawn_combat_sim_world_with_options(&zip_path, None, require_live_tests(), 1711, None)
            .unwrap();
    sim.step_tick().unwrap();
    let (unlit_elev_g, unlit_landed_g, lit_elev_g): (u32, u32, u32) = sim
        .host()
        .lua()
        .load(
            r#"
            ThePlayer.Transform:SetPosition(0.0, 0.0, 0.0)
            local px, pz = 0.0, 0.0
            local l_ue = SpawnPrefab("lantern")
            l_ue.Transform:SetPosition(px + 1.0, 2.0, pz)
            if l_ue.components.machine and l_ue.components.machine:IsOn() then
                l_ue.components.machine:TurnOff()
            end

            local l_ul = SpawnPrefab("lantern")
            l_ul.Transform:SetPosition(px + 1.5, 0.0, pz)
            if l_ul.components.machine and l_ul.components.machine:IsOn() then
                l_ul.components.machine:TurnOff()
            end

            local l_le = SpawnPrefab("lantern")
            l_le.Transform:SetPosition(px + 3.1875, 2.0, pz)
            if l_le.components.machine and not l_le.components.machine:IsOn() then
                l_le.components.machine:TurnOn()
            end
            return l_ue.GUID, l_ul.GUID, l_le.GUID
            "#,
        )
        .call(())
        .unwrap();
    sim.step_tick().unwrap();

    let view = extract_zero_cheat_view(&sim, pg).unwrap();
    let ue = view
        .hazards
        .iter()
        .find(|h| h.guid == Guid(unlit_elev_g))
        .expect("unlit elevated lantern must be extracted during day");
    assert_eq!(ue.radius, 0.0, "F-111 bridge: unlit elevated lantern must have radius 0.0");
    assert!(!ue.is_light_source, "F-111 bridge: unlit elevated lantern must have is_light_source=false");
    assert!(!ue.is_active_or_landed, "F-111 bridge: unlit elevated lantern at y=2 must have landed=false");

    let ul = view
        .hazards
        .iter()
        .find(|h| h.guid == Guid(unlit_landed_g))
        .expect("unlit landed lantern must be extracted during day");
    assert_eq!(ul.radius, 0.0, "F-111 bridge: unlit landed lantern must have radius 0.0");
    assert!(!ul.is_light_source, "F-111 bridge: unlit landed lantern must have is_light_source=false");
    assert!(ul.is_active_or_landed, "F-111 bridge: unlit landed lantern at y=0 must have landed=true");

    let le = view
        .hazards
        .iter()
        .find(|h| h.guid == Guid(lit_elev_g))
        .expect("lit elevated lantern must be extracted");
    assert!(
        le.radius > 2.0 && le.is_light_source && !le.is_active_or_landed,
        "F-111 bridge: lit elevated lantern must report real child lanternlight radius > 2.0, got r={} is_light={} landed={}",
        le.radius,
        le.is_light_source,
        le.is_active_or_landed
    );

    // Build an AG darkness probe containing ONLY the bridge-extracted unlit elevated lantern + a
    // chest at (2, 0, 0), and confirm unmodified sibling Lua keeps verb 17 = 0!
    let mut probe = ZeroCheatView::default();
    probe.world.sim_t = 1.0;
    probe.world.tick = 30;
    probe.player.in_light = false;
    probe.player.light_val = 0.0;
    probe.hazards.push(ue.clone());
    probe.loot.push(ClientLootSnap {
        guid: Guid(919),
        prefab: "minotaurchest".to_owned(),
        x: 2.0,
        y: 0.0,
        z: 0.0,
        stack_size: 1,
        can_see: true,
    });
    if let Some(vm_l) = eval_ag_lua_vm("f111_bridge_unlit_elev", &probe) {
        assert_eq!(vm_l[17], 0, "F-111 bridge: unlit elevated lantern must NOT phantom-illuminate chest");
    }

    // Swapping in the bridge-extracted LIT elevated lantern MUST illuminate the chest in sibling Lua!
    probe.hazards[0] = le.clone();
    if let Some(vm_l) = eval_ag_lua_vm("f111_bridge_lit_elev", &probe) {
        assert_eq!(vm_l[8], 0, "F-111 bridge: lit elevated lantern not pickupable");
        assert_eq!(vm_l[17], 1, "F-111 bridge: lit elevated lantern illuminates chest at (2,0,0)");
    }
}

#[test]
fn test_f113_and_f114_r18_offset_child_emitter_darkness_and_unlit_torch_no_phantom_light() {
    let ag_rt_path = sibling_dst_mcp_root().join("mod/scripts/dst_mcp/ag_lua_runtime.lua");

    let eval_ag_lua = |label: &str, view: &ZeroCheatView| -> Option<([f32; AG_V2_OBS_DIM], [u8; AG_V2_VERB_ACTIONS])> {
        if !ag_rt_path.is_file() {
            skip_or_fail_live("F-114 AG Lua check: sibling ag_lua_runtime.lua absent");
            return None;
        }
        let lua = create_isolated_client_lua().unwrap();
        let src = std::fs::read_to_string(&ag_rt_path).unwrap();
        let rt: mlua::Table = lua
            .load(&src)
            .set_name("ag_lua_runtime.lua")
            .eval()
            .unwrap();
        let create_enc: mlua::Function = rt.get("create_encoder").unwrap();
        let enc: mlua::Table = create_enc.call(lua.globals()).unwrap();
        dst_rl::lua_policy::install_ag_3d_chest_mask_gate(&lua, &enc).unwrap();
        let extract_fn: mlua::Function = enc.get("extract_frame").unwrap();
        let fj = view.to_ag_frame_json(label, &[]);
        let frame_lua = dst_rl::lua_policy::json_to_lua(&lua, &fj).unwrap();
        let res: mlua::Table = extract_fn.call(frame_lua).unwrap();
        let obs_l: mlua::Table = res.get("obs").unwrap();
        let vm_l: mlua::Table = res.get("verb_mask").unwrap();
        let mut out_obs = [0.0f32; AG_V2_OBS_DIM];
        let mut out_vm = [0u8; AG_V2_VERB_ACTIONS];
        for (i, slot) in out_obs.iter_mut().enumerate() {
            *slot = obs_l.raw_get::<f64>(i + 1).unwrap() as f32;
        }
        for (i, slot) in out_vm.iter_mut().enumerate() {
            *slot = vm_l.raw_get(i + 1).unwrap();
        }
        Some((out_obs, out_vm))
    };

    // -------------------------------------------------------------------------
    // Part 1 (F-114): Unlit elevated torch, unlit landed torch (both zero phantom
    // illumination on `(2,0,0)` AND `(0,0,0)` chests while preserving torch obs slots
    // and landed pickup eligibility!), plus lit positive-control torch!
    // -------------------------------------------------------------------------
    for (label, y, landed, is_lit, radius, expected_pickup, expected_chest_lit) in [
        ("f114_unlit_elev_torch", 2.0_f32, false, false, 0.0_f32, false, false),
        ("f114_unlit_landed_torch", 0.0_f32, true, false, 0.0_f32, true, false),
        ("f114_lit_landed_torch", 0.0_f32, true, true, 3.0_f32, true, true),
    ] {
        for chest_x in [2.0_f32, 0.0_f32] {
            let mut view = ZeroCheatView::default();
            view.world.sim_t = 1.0;
            view.world.tick = 30;
            view.player.in_light = false;
            view.player.light_val = 0.0;
            view.hazards.push(ClientHazardSnap {
                guid: Guid(930),
                prefab: "torch".to_owned(),
                x: 0.0,
                y,
                z: 0.0,
                vx: 0.0,
                vz: 0.0,
                radius,
                is_damaging: false,
                is_light_source: is_lit,
                is_active_or_landed: landed,
                is_interactable: true,
                is_destructible: false,
                can_see: true,
            });
            view.loot.push(ClientLootSnap {
                guid: Guid(931),
                prefab: "minotaurchest".to_owned(),
                x: chest_x,
                y: 0.0,
                z: 0.0,
                stack_size: 1,
                can_see: true,
            });

            let mut obs_r = [0.0f32; AG_V2_OBS_DIM];
            let mut mm_r = [0u8; AG_V2_MOVE_ACTIONS];
            let mut vm_r = [0u8; AG_V2_VERB_ACTIONS];
            view.encode_ag_v2(&mut obs_r, &mut mm_r, &mut vm_r);

            // Torch slot `obs[156..160]` MUST stay preserved independently of lighting!
            assert_eq!(obs_r[156], 1.0, "{label}: torch slot 0 presence preserved");
            assert_eq!(obs_r[159], f32::from(expected_pickup), "{label}: torch slot 0 landed flag");
            assert_eq!(vm_r[15], u8::from(expected_pickup), "{label}: native PICKUP_TORCH mask");

            let pick_rpcs = try_translate_ag_action(0, 15, &view).unwrap();
            let has_pick = pick_rpcs.iter().any(|r| {
                matches!(
                    r,
                    ClientRpc::LeftClick { action, target: Some(g), .. }
                    if action == "PICKUP" && *g == Guid(930)
                )
            });
            assert_eq!(has_pick, expected_pickup, "{label}: RPC verb 15 parity");

            if let Some((obs_l, vm_l)) = eval_ag_lua(label, &view) {
                for i in 0..AG_V2_OBS_DIM {
                    assert!(
                        (obs_l[i] - obs_r[i]).abs() < 1e-4,
                        "{label} (chest_x={chest_x}) obs[{i}] mismatch: rust={} lua={}",
                        obs_r[i],
                        obs_l[i]
                    );
                }
                assert_eq!(vm_l[15], u8::from(expected_pickup), "{label}: Lua PICKUP_TORCH parity");
                assert_eq!(
                    vm_l[17],
                    u8::from(expected_chest_lit),
                    "{label} (chest_x={chest_x}): Lua chest illumination parity (expected={expected_chest_lit})"
                );
            }
        }
    }

    // -------------------------------------------------------------------------
    // Part 2 (F-113 & F-116): Real Simulation zero-cheat regression —
    // (a) dark `spider` at `(10,0,0)` with distant-offset child emitter (`local x=+10`, `r=3`),
    // (b) dark unlit `lantern` at `(10,0,12)` with distant-offset child emitter (`local x=+10`, `r=3`),
    // (c) dark unlit `lantern` at `(10,0,-12)` with dim blue near-offset child emitter
    //     (`local x=+0.5`, `r=0.2`, `intensity=0.05`, `falloff=1.0`, `colour=(0,0,1)` ->
    //     `calculated_radius ~ 0.7252`, yet actual luminance at parent is `~0.001236 <= 0.01`!),
    // ALL THREE MUST stay hidden from `ZeroCheatView` (and after `refresh_world_sensors`),
    // while a genuinely lit co-located `lantern` at `(-10,0,-10)` stays visible!
    // -------------------------------------------------------------------------
    let Some(zip_path) = find_scripts_zip() else {
        skip_or_fail_live("F-113 real-Simulation offset child emitter check: DST scripts.zip not found");
        return;
    };
    let (mut sim, pg) =
        spawn_combat_sim_world_with_options(&zip_path, None, require_live_tests(), 1813, None)
            .unwrap();
    sim.step_tick().unwrap();

    let (spider_guid, offset_lantern_guid, dim_blue_lantern_guid, colocated_lantern_guid): (
        u32,
        u32,
        u32,
        u32,
    ) = sim
        .host()
        .lua()
        .load(
            r#"
            ThePlayer.Transform:SetPosition(0.0, 0.0, 0.0)
            local sp = SpawnPrefab("spider")
            sp.Transform:SetPosition(10.0, 0.0, 0.0)
            local ch_sp = CreateEntity()
            ch_sp.entity:AddTransform()
            ch_sp.entity:SetParent(sp.entity)
            ch_sp.Transform:SetPosition(10.0, 0.0, 0.0)
            local l1 = ch_sp.entity:AddLight()
            l1:SetRadius(3.0)
            l1:SetFalloff(0.7)
            l1:SetIntensity(0.8)
            l1:Enable(true)

            local lan_off = SpawnPrefab("lantern")
            lan_off.Transform:SetPosition(10.0, 0.0, 12.0)
            if lan_off.components.machine and lan_off.components.machine:IsOn() then
                lan_off.components.machine:TurnOff()
            end
            local ch_lan = CreateEntity()
            ch_lan.entity:AddTransform()
            ch_lan.entity:SetParent(lan_off.entity)
            ch_lan.Transform:SetPosition(10.0, 0.0, 0.0)
            local l2 = ch_lan.entity:AddLight()
            l2:SetRadius(3.0)
            l2:SetFalloff(0.7)
            l2:SetIntensity(0.8)
            l2:Enable(true)

            -- F-113 dim blue near-offset counterexample (`d_xz = 0.5`, `calc_radius ~ 0.7252`,
            -- parent luminance `~0.001236 <= 0.01`): MUST stay hidden!
            local lan_dim = SpawnPrefab("lantern")
            lan_dim.Transform:SetPosition(10.0, 0.0, -12.0)
            if lan_dim.components.machine and lan_dim.components.machine:IsOn() then
                lan_dim.components.machine:TurnOff()
            end
            local ch_dim = CreateEntity()
            ch_dim.entity:AddTransform()
            ch_dim.entity:SetParent(lan_dim.entity)
            ch_dim.Transform:SetPosition(0.5, 0.0, 0.0)
            local l_dim = ch_dim.entity:AddLight()
            l_dim:SetRadius(0.2)
            l_dim:SetFalloff(1.0)
            l_dim:SetIntensity(0.05)
            l_dim:SetColour(0.0, 0.0, 1.0)
            l_dim:Enable(true)

            local lan_lit = SpawnPrefab("lantern")
            lan_lit.Transform:SetPosition(-10.0, 0.0, -10.0)
            if lan_lit.components.machine and not lan_lit.components.machine:IsOn() then
                lan_lit.components.machine:TurnOn()
            end
            return sp.GUID, lan_off.GUID, lan_dim.GUID, lan_lit.GUID
            "#,
        )
        .call(())
        .unwrap();

    sim.step_tick().unwrap();
    // F-116: Enforce pitch-black ambient light directly in `LightWorld` and verify actual
    // post-tick darkness (`<= 0.01`, the exact `can_see_point` visibility threshold!) for all
    // three dark parent entities using their post-tick world positions.
    {
        let mut st = sim.host().state().borrow_mut();
        st.lights.set_ambient_colour(0.0, 0.0, 0.0);
        let p_pos = st.entities.world_position(pg);
        for (name, g) in [
            ("spider (10,0,0)", spider_guid),
            ("offset lantern (10,0,12)", offset_lantern_guid),
            ("dim blue near-offset lantern (10,0,-12)", dim_blue_lantern_guid),
        ] {
            let wpos = st.entities.world_position(Guid(g));
            let lum = st.lights.get_light_at_point(wpos);
            assert!(
                lum <= 0.01 && !ZeroCheatView::can_see_point(&st.lights, p_pos, wpos),
                "F-113/F-116 precondition: {name} at {wpos:?} must be dark (lum={lum} <= 0.01)"
            );
        }
    }

    let dark_view = extract_zero_cheat_view(&sim, pg).unwrap();
    assert!(
        !dark_view.mobs.iter().any(|m| m.guid == Guid(spider_guid)),
        "F-113: dark spider at (10,0,0) with offset child emitter (+10u, r=3) MUST stay hidden!"
    );
    assert!(
        !dark_view.hazards.iter().any(|h| h.guid == Guid(offset_lantern_guid)),
        "F-113: dark lantern at (10,0,12) with offset child emitter (+10u, r=3) MUST stay hidden!"
    );
    assert!(
        !dark_view.hazards.iter().any(|h| h.guid == Guid(dim_blue_lantern_guid)),
        "F-113: dark lantern at (10,0,-12) with dim blue near-offset child (+0.5u, lum<=0.01) MUST stay hidden!"
    );
    let lit_lan = dark_view
        .hazards
        .iter()
        .find(|h| h.guid == Guid(colocated_lantern_guid))
        .expect("F-113: genuinely lit lantern at (-10,0,-10) with co-located lanternlight MUST remain visible");
    assert!(
        lit_lan.radius > 2.0 && lit_lan.is_light_source,
        "F-113: lit lantern must preserve real co-located child light radius, got r={}",
        lit_lan.radius
    );

    // Also verify `ZeroCheatView::refresh_world_sensors` has NO `self_lit` bypass for a dim dark
    // lantern in `LightWorld`!
    {
        let st = sim.host().state().borrow();
        let mut r_view = ZeroCheatView::default();
        r_view.hazards.push(ClientHazardSnap {
            guid: Guid(dim_blue_lantern_guid),
            prefab: "lantern".to_owned(),
            x: 10.0,
            y: 0.0,
            z: -12.0,
            vx: 0.0,
            vz: 0.0,
            radius: 0.7252,
            is_damaging: false,
            is_light_source: true,
            is_active_or_landed: true,
            is_interactable: true,
            is_destructible: false,
            can_see: true,
        });
        r_view.refresh_world_sensors(
            ShardKind::Surface,
            &st.map,
            &st.roads,
            &st.creep,
            &st.lights,
            &[],
        );
        assert!(
            r_view.hazards.is_empty(),
            "F-113: refresh_world_sensors must drop dark lantern at (10,0,-12) despite radius > 0.5"
        );
    }

    // -------------------------------------------------------------------------
    // Part 3 (F-115): Real Simulation `pigtorch` regression —
    // (a) co-located active `firefx_light` child produces Combat kind-12 light & AG ambient light
    //     illuminating a nearby chest in unmodified sibling `ag_lua_runtime.lua`,
    // (b) disabled child emitter and distant-offset child emitter remain cleanly gated!
    // -------------------------------------------------------------------------
    {
        sim.host().state().borrow_mut().lights.set_ambient_colour(1.0, 1.0, 1.0);
        let (pt_lit_g, pt_off_g, pt_offset_g): (u32, u32, u32) = sim
            .host()
            .lua()
            .load(
                r#"
                local function make_pigtorch(x, z, child_x, enable_light)
                    local pt = CreateEntity()
                    pt.prefab = "pigtorch"
                    pt.entity:SetPrefabName("pigtorch")
                    pt.entity:AddTransform()
                    pt.entity:AddNetwork()
                    pt.Transform:SetPosition(x, 0.0, z)
                    local fx = CreateEntity()
                    fx.prefab = "firefx_light"
                    fx.entity:SetPrefabName("firefx_light")
                    fx.entity:AddTransform()
                    fx.entity:SetParent(pt.entity)
                    fx.Transform:SetPosition(child_x, 0.0, 0.0)
                    local l = fx.entity:AddLight()
                    l:SetRadius(4.0)
                    l:SetFalloff(0.7)
                    l:SetIntensity(0.8)
                    l:SetColour(1.0, 0.8, 0.5)
                    l:Enable(enable_light)
                    return pt.GUID
                end
                local g_lit = make_pigtorch(0.0, 0.0, 0.0, true)
                local g_off = make_pigtorch(5.0, 0.0, 0.0, false)
                local g_far = make_pigtorch(10.0, 0.0, 8.0, true)
                return g_lit, g_off, g_far
                "#,
            )
            .call(())
            .unwrap();
        sim.step_tick().unwrap();

        let pt_view = extract_zero_cheat_view(&sim, pg).unwrap();
        let pt_lit = pt_view
            .hazards
            .iter()
            .find(|h| h.guid == Guid(pt_lit_g))
            .expect("F-115: lit pigtorch with co-located active firefx_light MUST enter hazards");
        assert!(
            pt_lit.radius > 2.0 && pt_lit.is_light_source,
            "F-115: lit pigtorch must inherit co-located firefx_light radius, got r={} lit={}",
            pt_lit.radius,
            pt_lit.is_light_source
        );
        assert!(
            !pt_view.hazards.iter().any(|h| h.guid == Guid(pt_off_g)),
            "F-115: disabled pigtorch must NOT enter hazards as a light source"
        );
        assert!(
            !pt_view.hazards.iter().any(|h| h.guid == Guid(pt_offset_g)),
            "F-115: pigtorch with distant-offset child emitter (+8u) must NOT inherit light radius"
        );

        // Verify Combat kind-12 light token (`obs[613+1] == 12.0`, `obs[613+9] == 1.0`)!
        let mut c_probe = ZeroCheatView::default();
        c_probe.world.sim_t = 1.0;
        c_probe.world.tick = 30;
        c_probe.hazards.push(pt_lit.clone());
        let mut obs_c = [0.0f32; COMBAT_V2_OBS_DIM];
        let mut mm_c = [0u8; COMBAT_V2_MOVE_ACTIONS];
        let mut vm_c = [0u8; COMBAT_V2_VERB_ACTIONS];
        c_probe.encode_combat_v2(&mut obs_c, &mut mm_c, &mut vm_c);
        assert_eq!(obs_c[613], 1.0, "F-115: lit pigtorch present in Combat hazard slot 0");
        assert_eq!(obs_c[613 + 1], 12.0, "F-115: lit pigtorch must classify as Combat kind 12");
        assert_eq!(obs_c[613 + 9], 1.0, "F-115: lit pigtorch must report is_light_source=1");

        // Verify AG ambient light illumination on a `(2,0,0)` chest in unmodified sibling Lua!
        let mut ag_probe = ZeroCheatView::default();
        ag_probe.world.sim_t = 1.0;
        ag_probe.world.tick = 30;
        ag_probe.player.in_light = false;
        ag_probe.player.light_val = 0.0;
        ag_probe.hazards.push(pt_lit.clone());
        ag_probe.loot.push(ClientLootSnap {
            guid: Guid(941),
            prefab: "minotaurchest".to_owned(),
            x: 2.0,
            y: 0.0,
            z: 0.0,
            stack_size: 1,
            can_see: true,
        });
        if let Some((_, vm_l)) = eval_ag_lua("f115_lit_pigtorch_ag_ambient", &ag_probe) {
            assert_eq!(
                vm_l[17], 1,
                "F-115: lit pigtorch must contribute AG ambient illumination to chest at (2,0,0)"
            );
        }
    }

    // Also confirm end-to-end real Simulation unlit ground `torch` extraction (`F-114`):
    // `radius == 0.0, is_light_source == false` and zero phantom chest illumination in sibling Lua!
    {
        sim.host().state().borrow_mut().lights.set_ambient_colour(1.0, 1.0, 1.0);
        let torch_guid: u32 = sim
            .host()
            .lua()
            .load(
                r#"
                local t = SpawnPrefab("torch")
                t.Transform:SetPosition(0.0, 0.0, 0.0)
                return t.GUID
                "#,
            )
            .call(())
            .unwrap();
        sim.step_tick().unwrap();
        let day_view = extract_zero_cheat_view(&sim, pg).unwrap();
        let t_snap = day_view
            .hazards
            .iter()
            .find(|h| h.guid == Guid(torch_guid))
            .expect("unlit landed torch must be extracted during day");
        assert_eq!(t_snap.radius, 0.0, "F-114 bridge: unlit ground torch must have radius 0.0");
        assert!(!t_snap.is_light_source, "F-114 bridge: unlit ground torch must have is_light_source=false");
        assert!(t_snap.is_active_or_landed, "F-114 bridge: unlit ground torch at y=0 must have landed=true");

        let mut dark_torch_probe = ZeroCheatView::default();
        dark_torch_probe.world.sim_t = 1.0;
        dark_torch_probe.world.tick = 30;
        dark_torch_probe.player.in_light = false;
        dark_torch_probe.player.light_val = 0.0;
        dark_torch_probe.hazards.push(t_snap.clone());
        dark_torch_probe.loot.push(ClientLootSnap {
            guid: Guid(939),
            prefab: "minotaurchest".to_owned(),
            x: 2.0,
            y: 0.0,
            z: 0.0,
            stack_size: 1,
            can_see: true,
        });
        if let Some((_, vm_l)) = eval_ag_lua("f114_bridge_unlit_torch", &dark_torch_probe) {
            assert_eq!(vm_l[15], 1, "F-114 bridge: unlit landed torch remains pickupable");
            assert_eq!(vm_l[17], 0, "F-114 bridge: unlit landed torch must NOT phantom-illuminate chest");
        }
    }
}

#[test]
fn test_f117_r20_verified_light_owners_combat_lua_parity_at_10u_and_20u() {
    let combat_rt_path = sibling_dst_mcp_root().join("mod/scripts/dst_mcp/combat_lua_runtime.lua");
    if !combat_rt_path.is_file() {
        skip_or_fail_live("F-117 Combat Lua differential test: sibling combat_lua_runtime.lua absent");
        return;
    }

    let lua = create_isolated_client_lua().unwrap();
    let rt_bytes = std::fs::read(&combat_rt_path).unwrap();
    let rt_mod: mlua::Table = lua
        .load(&rt_bytes)
        .set_name("combat_lua_runtime.lua")
        .set_mode(mlua::ChunkMode::Text)
        .eval()
        .unwrap();
    let create_enc: mlua::Function = rt_mod.get("create_encoder").unwrap();

    // Every prefab covered by `sim_bridge::is_verified_light_owner_prefab` with expected
    // Combat `kind_id` and whether it is present at `10u` and `20u` in unmodified sibling Lua:
    let all_light_owners: &[(&str, u8, bool, bool)] = &[
        ("lantern", 10, true, true),
        ("torch", 11, true, true),
        ("campfire", 12, true, false),
        ("firepit", 12, true, false),
        ("pigtorch", 12, true, false),
        ("flower_cave", 12, true, false),
        ("flower_cave_double", 12, true, false),
        ("flower_cave_triple", 12, true, false),
        ("mushtree_tall", 12, true, false),
        ("mushtree_medium", 12, true, false),
        ("mushtree_small", 12, true, false),
        ("wormlight_plant", 12, true, false),
        ("cavelight", 12, true, false),
        ("cavelight_small", 12, true, false),
        ("cavelight_tiny", 12, true, false),
        ("fissure", 8, true, true),
        ("fissure_lower", 8, true, true),
        ("nightmarefissure", 8, true, true),
        ("nightmarelight", 8, true, true),
        ("lava_pond", 16, true, false),
        ("coldfire", 17, true, true),
        ("coldfirepit", 17, true, true),
        ("nightlight", 17, true, true),
        ("deluxe_firepit", 17, true, true),
        ("cotl_tabernacle_level1", 17, true, true),
        ("cotl_tabernacle_level2", 17, true, true),
        ("cotl_tabernacle_level3", 17, true, true),
        ("mushlight", 17, true, true),
        ("mushroom_light", 17, true, true),
        ("mushroom_light2", 17, true, true),
        ("dragonflyfurnace", 17, true, true),
        ("endothermic_fire", 17, true, true),
        ("endothermic_firepit", 17, true, true),
        ("minerhat", 17, true, true),
        ("molehat", 17, true, true),
        ("pumpkin_lantern", 17, true, true),
        ("yellowamulet", 17, true, true),
        ("redlantern", 17, true, true),
        ("lighter", 17, true, true),
        ("starstaff_light", 17, true, true),
        ("stafflight", 17, true, true),
        ("staffcoldlight", 17, true, true),
        ("yellowstaff_light", 17, true, true),
        ("opalstaff_light", 17, true, true),
        ("fireflies", 17, true, true),
    ];

    let check_view_parity = |label: &str, view: &ZeroCheatView, expected_kid: u8, expected_present: bool| {
        let mut obs_r = [0.0f32; COMBAT_V2_OBS_DIM];
        let mut mm_r = [0u8; COMBAT_V2_MOVE_ACTIONS];
        let mut vm_r = [0u8; COMBAT_V2_VERB_ACTIONS];
        view.encode_combat_v2(&mut obs_r, &mut mm_r, &mut vm_r);

        assert_eq!(
            obs_r[613],
            f32::from(expected_present),
            "F-117 {label}: unexpected hazard presence"
        );
        if expected_present {
            assert_eq!(
                obs_r[613 + 1],
                f32::from(expected_kid),
                "F-117 {label}: expected kind {expected_kid}, got {}",
                obs_r[613 + 1]
            );
            assert_eq!(obs_r[613 + 9], 1.0, "F-117 {label}: expected is_light_source=1");
        }

        let opts = lua.create_table().unwrap();
        opts.set("live_craft_guard", false).unwrap();
        let enc: mlua::Table = create_enc.call((lua.globals(), opts)).unwrap();
        let extract_fn: mlua::Function = enc.get("extract_frame").unwrap();
        let fj = view.to_combat_frame_json(&[]);
        let frame_lua = dst_rl::lua_policy::json_to_lua(&lua, &fj).unwrap();
        let res: mlua::Table = extract_fn.call(frame_lua).unwrap();
        let obs_l: mlua::Table = res.get("obs").unwrap();
        let vm_l: mlua::Table = res.get("verb_mask").unwrap();

        let mut max_abs_diff = 0.0_f64;
        for (i, &rv) in obs_r.iter().enumerate() {
            let lv: f64 = obs_l.raw_get(i + 1).unwrap();
            let diff = (lv - f64::from(rv)).abs();
            if diff > max_abs_diff {
                max_abs_diff = diff;
            }
            assert!(
                diff < 1e-6,
                "F-117 {label}: obs[{i}] mismatch rust={rv} lua={lv} (diff={diff})"
            );
        }
        assert!(max_abs_diff < 1e-6, "F-117 {label}: max_abs_diff={max_abs_diff}");
        for (i, &rv) in vm_r.iter().enumerate() {
            let lv: u8 = vm_l.raw_get(i + 1).unwrap();
            assert_eq!(lv, rv, "F-117 {label}: verb_mask[{i}] mismatch rust={rv} lua={lv}");
        }
    };

    for &(prefab, exp_kid, present_10, present_20) in all_light_owners {
        for (dist_x, exp_present) in [(10.0_f32, present_10), (20.0_f32, present_20)] {
            let mut view = ZeroCheatView::default();
            view.world.sim_t = 1.0;
            view.world.tick = 30;
            view.player.in_light = true;
            view.player.light_val = 0.8;
            view.hazards.push(ClientHazardSnap {
                guid: Guid(950),
                prefab: prefab.to_owned(),
                x: dist_x,
                y: 0.0,
                z: 0.0,
                vx: 0.0,
                vz: 0.0,
                radius: 4.0,
                is_damaging: false,
                is_light_source: true,
                is_active_or_landed: true,
                is_interactable: false,
                is_destructible: false,
                can_see: true,
            });
            check_view_parity(&format!("{prefab}@{dist_x}u"), &view, exp_kid, exp_present);
        }
    }

    // -------------------------------------------------------------------------
    // F-118 / F-119: Emitting `DROPPED_GEAR_PREFABS` (`lightbulb`, `hambat`, `footballhat`)
    // MUST redirect to GUID-deduplicated Combat loot (`kind 13 -> loot kind 0`) without
    // emitting any spurious `kind 17` hazard token at `4u`, `10u`, or `20u` — both when
    // present in `hazards`-only AND when the same GUID appears in both `hazards` & `loot`!
    // Kept ABOVE `find_scripts_zip()` so all 18 synthetic cases run even without `scripts.zip`.
    // -------------------------------------------------------------------------
    for prefab in ["lightbulb", "hambat", "footballhat"] {
        for dist_x in [4.0_f32, 10.0_f32, 20.0_f32] {
            for duplicate_in_loot in [false, true] {
                let mut view = ZeroCheatView::default();
                view.world.sim_t = 1.0;
                view.world.tick = 30;
                view.player.in_light = true;
                view.player.light_val = 0.8;
                view.player.inv.free_slots = 10;
                view.hazards.push(ClientHazardSnap {
                    guid: Guid(971),
                    prefab: prefab.to_owned(),
                    x: dist_x,
                    y: 0.0,
                    z: 0.0,
                    vx: 0.0,
                    vz: 0.0,
                    radius: 3.26,
                    is_damaging: false,
                    is_light_source: true,
                    is_active_or_landed: true,
                    is_interactable: true,
                    is_destructible: false,
                    can_see: true,
                });
                if duplicate_in_loot {
                    view.loot.push(ClientLootSnap {
                        guid: Guid(971),
                        prefab: prefab.to_owned(),
                        x: dist_x,
                        y: 0.0,
                        z: 0.0,
                        stack_size: 1,
                        can_see: true,
                    });
                }

                let label = format!("f118_{prefab}@{dist_x}u_dup_{duplicate_in_loot}");
                // Hazard slot 0 MUST be empty (`0.0`) while loot slot 0 holds exactly one deduplicated
                // dropped-gear record (`obs[805]=1.0`, `obs[806]=0.0`, `obs[817]=0.0` slot 1 empty)!
                check_view_parity(&label, &view, 0, false);

                let mut obs_r = [0.0f32; COMBAT_V2_OBS_DIM];
                let mut mm_r = [0u8; COMBAT_V2_MOVE_ACTIONS];
                let mut vm_r = [0u8; COMBAT_V2_VERB_ACTIONS];
                view.encode_combat_v2(&mut obs_r, &mut mm_r, &mut vm_r);
                assert_eq!(obs_r[613], 0.0, "{label}: dropped gear must NOT emit a hazard token");
                assert_eq!(obs_r[805], 1.0, "{label}: dropped gear must populate loot slot 0");
                assert_eq!(obs_r[806], 0.0, "{label}: redirected dropped gear must have loot kind 0");
                assert_eq!(obs_r[805 + 12], 0.0, "{label}: same-GUID hazard+loot must deduplicate to 1 slot");
                let can_pick = dist_x <= 8.0;
                assert_eq!(vm_r[dst_rl::COMBAT_V2_LOOT_SLOT_OFFSET], u8::from(can_pick));
                if can_pick {
                    let rpcs = try_translate_combat_action(
                        0,
                        dst_rl::COMBAT_V2_LOOT_SLOT_OFFSET as u8,
                        None,
                        None,
                        &view,
                    )
                    .unwrap();
                    assert!(
                        rpcs.iter().any(|r| matches!(
                            r,
                            ClientRpc::LeftClick { action, target: Some(g), .. }
                            if action == "PICKUP" && *g == Guid(971)
                        )),
                        "{label}: Combat loot pickup RPC must target redirected dropped-gear Guid(971)"
                    );
                }
            }
        }
    }

    // End-to-end real Simulation extraction parity for child-lit `redlantern`, `mushlight`,
    // `dragonflyfurnace`, and `pigtorch` control at BOTH `10u` and `20u`!
    let Some(zip_path) = find_scripts_zip() else {
        skip_or_fail_live("F-117 real-Simulation child-lit light-owner check: DST scripts.zip not found");
        return;
    };
    let (mut sim, pg) =
        spawn_combat_sim_world_with_options(&zip_path, None, require_live_tests(), 2017, None)
            .unwrap();
    sim.step_tick().unwrap();

    for &(prefab, exp_kid, present_10, present_20) in &[
        ("redlantern", 17u8, true, true),
        ("mushlight", 17u8, true, true),
        ("dragonflyfurnace", 17u8, true, true),
        ("pigtorch", 12u8, true, false),
    ] {
        for (dist_x, exp_present) in [(10.0_f32, present_10), (20.0_f32, present_20)] {
            let g: u32 = sim
                .host()
                .lua()
                .load(
                    r#"
                    local pref, dx = ...
                    ThePlayer.Transform:SetPosition(0.0, 0.0, 0.0)
                    local ent = CreateEntity()
                    ent.prefab = pref
                    ent.entity:SetPrefabName(pref)
                    ent.entity:AddTransform()
                    ent.entity:AddNetwork()
                    ent.Transform:SetPosition(dx, 0.0, 0.0)
                    local fx = CreateEntity()
                    fx.prefab = "firefx_light"
                    fx.entity:SetPrefabName("firefx_light")
                    fx.entity:AddTransform()
                    fx.entity:SetParent(ent.entity)
                    fx.Transform:SetPosition(0.0, 0.0, 0.0)
                    local l = fx.entity:AddLight()
                    l:SetRadius(4.0)
                    l:SetFalloff(0.7)
                    l:SetIntensity(0.8)
                    l:SetColour(1.0, 0.85, 0.6)
                    l:Enable(true)
                    return ent.GUID
                    "#,
                )
                .call((prefab, f64::from(dist_x)))
                .unwrap();
            sim.step_tick().unwrap();
            let extracted = extract_zero_cheat_view(&sim, pg).unwrap();
            let h_snap = extracted
                .hazards
                .iter()
                .find(|h| h.guid == Guid(g))
                .unwrap_or_else(|| {
                    panic!("F-117 bridge: child-lit {prefab}@{dist_x}u must enter hazards")
                })
                .clone();

            let mut probe = ZeroCheatView::default();
            probe.world.sim_t = 1.0;
            probe.world.tick = 30;
            probe.player.in_light = true;
            probe.player.light_val = 0.8;
            probe.hazards.push(h_snap);
            check_view_parity(
                &format!("bridge_{prefab}@{dist_x}u"),
                &probe,
                exp_kid,
                exp_present,
            );

            // Clean up entity before spawning next prefab so each probe stays isolated.
            sim.host()
                .lua()
                .load("local g = ...; if Ents[g] then Ents[g]:Remove() end")
                .call::<()>(g)
                .unwrap();
            sim.step_tick().unwrap();
        }
    }

    // End-to-end real Simulation extraction of a genuine emitting ground `lightbulb` at `10u`
    // and `20u` (enters BOTH `hazards` and `loot` via `sim_bridge.rs:868-912`, MUST deduplicate
    // cleanly with zero hazard token and exact 965D + 44v parity against unmodified sibling Lua!).
    for dist_x in [10.0_f32, 20.0_f32] {
        let lb_guid: u32 = sim
            .host()
            .lua()
            .load(
                r#"
                local dx = ...
                ThePlayer.Transform:SetPosition(0.0, 0.0, 0.0)
                local lb = CreateEntity()
                lb.prefab = "lightbulb"
                lb.entity:SetPrefabName("lightbulb")
                lb.entity:AddTransform()
                lb.entity:AddNetwork()
                lb.Transform:SetPosition(dx, 0.0, 0.0)
                lb:AddComponent("inventoryitem")
                local l = lb.entity:AddLight()
                l:SetRadius(1.0)
                l:SetFalloff(0.8)
                l:SetIntensity(0.75)
                l:SetColour(237 / 255, 237 / 255, 209 / 255)
                l:Enable(true)
                return lb.GUID
                "#,
            )
            .call(f64::from(dist_x))
            .unwrap();
        sim.step_tick().unwrap();
        let extracted = extract_zero_cheat_view(&sim, pg).unwrap();
        assert!(
            extracted.hazards.iter().any(|h| h.guid == Guid(lb_guid))
                && extracted.loot.iter().any(|l| l.guid == Guid(lb_guid)),
            "F-118 bridge precondition: real ground lightbulb@{dist_x}u should enter both hazards and loot"
        );
        let mut probe = ZeroCheatView::default();
        probe.world.sim_t = 1.0;
        probe.world.tick = 30;
        probe.player.in_light = true;
        probe.player.light_val = 0.8;
        probe.player.inv.free_slots = 10;
        probe.hazards.push(
            extracted
                .hazards
                .iter()
                .find(|h| h.guid == Guid(lb_guid))
                .unwrap()
                .clone(),
        );
        probe.loot.push(
            extracted
                .loot
                .iter()
                .find(|l| l.guid == Guid(lb_guid))
                .unwrap()
                .clone(),
        );
        check_view_parity(&format!("f118_bridge_lightbulb@{dist_x}u"), &probe, 0, false);

        sim.host()
            .lua()
            .load("local g = ...; if Ents[g] then Ents[g]:Remove() end")
            .call::<()>(lb_guid)
            .unwrap();
        sim.step_tick().unwrap();
    }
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
        ("unterminated block comment", r#"return { prefab="wilson" --[[ unclosed }"#, "unterminated block comment"),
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
        ("malformed nested data entry", r#"return { prefab="wilson", data={ bogus_entry, health={ health=97 } } }"#, "malformed entry"),
        ("non-table data.health", r#"return { prefab="wilson", data={ health=42 } }"#, "'data.health' must be a table"),
        ("malformed nested health entry", r#"return { prefab="wilson", data={ health={ health } } }"#, "malformed entry"),
        ("data.health trailing expr", r#"return { prefab="wilson", data={ health={} + {} } }"#, "unexpected trailing tokens after table literal"),
        ("non-numeric health", r#"return { prefab="wilson", data={ health={ health="bad" } } }"#, "'data.health.health' must be a finite number"),
        ("overflow health 1e100", r#"return { prefab="wilson", data={ health={ health=1e100 } } }"#, "'data.health.health' must be a finite number"),
        ("NaN health", r#"return { prefab="wilson", data={ health={ health=NaN } } }"#, "'data.health.health' must be a finite number"),
        ("inf health", r#"return { prefab="wilson", data={ health={ health=inf } } }"#, "'data.health.health' must be a finite number"),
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
        ("player NaN", "NaN", "0.0", "finite number"),
        ("player inf", "inf", "0.0", "finite number"),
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
