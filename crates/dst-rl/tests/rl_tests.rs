use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::thread;

use dst_core::{Guid, Vec3, PLAYER_REVEAL_RADIUS};
use dst_replay::ReplayReader;
use dst_rl::{
    clamp_click_to_range, compute_geodesic_tiles, dst_pool_create, dst_pool_destroy,
    dst_pool_mask_ptr, dst_pool_move_mask_ptr, dst_pool_obs_dim, dst_pool_obs_ptr, dst_pool_reset,
    dst_pool_step, extract_frontiers_from_explorer, extract_zero_cheat_view, is_loopback_http_url,
    parse_map_predict_response, run_ag_sim_trial, run_combat_sim_trial, run_mapunet_sim_trial,
    spawn_ag_sim_world, spawn_combat_sim_world, spawn_mapunet_sim_world, translate_ag_action,
    translate_combat_action, AgLuaPolicy, ClientEntitySnap, ClientHazardSnap, ClientLootSnap,
    ClientPlayerSnap, ClientRpc, CombatLuaPolicy, HeuristicFrontierOracle, HttpMapUNetOracle,
    LatencyConfig, LocalObstacle, LuaMobileUNetOracle, MapOracle, MapPredictRequest, ObsDelayRing,
    PoolMode, RlError, RpcDelayQueue, SimPool, SimPoolConfig, VisitedBranch, ZeroCheatView,
    AG_V2_MOVE_ACTIONS, AG_V2_OBS_DIM, AG_V2_VERB_ACTIONS, COMBAT_V2_MOVE_ACTIONS,
    COMBAT_V2_OBS_DIM, COMBAT_V2_VERB_ACTIONS, MAX_CLICK_RANGE,
};
use dst_world::{
    world_tiles, GroundCreep, LightEmitter, LightWorld, MapExplorer, NpzMapData, RoadManager,
    RoadPolyline, ShardKind, WorldMap, TAXONOMY_HASH,
};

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
    assert_eq!(view.mobs.len(), 2, "out-of-range 40u mob must be dropped");
    assert!(view.mobs[0].can_see && view.mobs[0].can_attack);
    assert!(!view.mobs[1].can_see && !view.mobs[1].can_attack);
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
    assert_eq!(vm_c[21], 0, "dark mob slot 1 must not be attackable");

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
        prefab: "minotaur".to_string(),
        x: 5.0,
        y: 0.0,
        z: 0.0,
        vx: 0.0,
        vz: 0.0,
        rot_rad: 0.0,
        phys_radius: 1.75,
        anim: "idle".to_string(),
        anim_frame: 0,
        tags: vec!["epic".to_string()],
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
    let c_rpcs = translate_combat_action(1, 20, &view);
    assert_eq!(c_rpcs.len(), 2);
    assert_eq!(c_rpcs[0].rpc_name(), "DirectWalking");
    assert_eq!(c_rpcs[1].rpc_name(), "LeftClick");

    let ag_rpcs = translate_ag_action(0, 12, &view);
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
        eprintln!("skipping unmodified combat_lua_runtime.lua test (sibling scripts not present)");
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
        eprintln!("skipping unmodified ag_lua_runtime.lua test (sibling scripts not present)");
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
        eprintln!("skipping unmodified MobileUNet-64 test (sibling files not present)");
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
        eprintln!("SKIP Gate T6 combat: scripts.zip not found locally");
        return;
    };
    let mod_dir = sibling_dst_mcp_root().join("mod/scripts/dst_mcp");
    let rt = mod_dir.join("combat_lua_runtime.lua");
    let wt = mod_dir.join("combat_surface_weights.lua");
    if !rt.is_file() || !wt.is_file() {
        eprintln!("SKIP Gate T6 combat: sibling combat_lua_runtime.lua/weights not present");
        return;
    }

    let replay_out = repo_root().join(".local/replays/rl_t6_combat_surface.dstreplay");
    let policy = CombatLuaPolicy::load(&rt, &wt).unwrap();
    let (mut sim, pg) = spawn_combat_sim_world(&zip_path, 768999, Some(replay_out.clone())).unwrap();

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
        eprintln!("SKIP Gate T6 AG: scripts.zip not found locally");
        return;
    };
    let mod_dir = sibling_dst_mcp_root().join("mod/scripts/dst_mcp");
    let rt = mod_dir.join("ag_lua_runtime.lua");
    let wt = mod_dir.join("ag_lua_weights.lua");
    if !rt.is_file() || !wt.is_file() {
        eprintln!("SKIP Gate T6 AG: sibling ag_lua_runtime.lua/weights not present");
        return;
    }

    let replay_out = repo_root().join(".local/replays/rl_t6_ag_caves.dstreplay");
    let policy = AgLuaPolicy::load(&rt, &wt).unwrap();
    let (mut sim, pg) = spawn_ag_sim_world(&zip_path, 768999, Some(replay_out.clone())).unwrap();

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
        eprintln!("SKIP Gate T6 MapUNet: scripts.zip not found locally");
        return;
    };
    let dst_mcp = sibling_dst_mcp_root();
    let mod_dir = dst_mcp.join("mod/scripts/dst_mcp");
    let npz_path = dst_mcp.join(".local/map_dataset/surface/map_00000.npz");
    if !mod_dir.join("map_unet_client.lua").is_file()
        || !mod_dir.join("map_unet_surface.lua").is_file()
        || !npz_path.is_file()
    {
        eprintln!("SKIP Gate T6 MapUNet: sibling MobileUNet-64 or map_00000.npz not present");
        return;
    }

    let replay_out = repo_root().join(".local/replays/rl_t6_mapunet_surface.dstreplay");
    let (mut sim, pg) =
        spawn_mapunet_sim_world(&zip_path, &npz_path, 42, Some(replay_out.clone())).unwrap();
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
