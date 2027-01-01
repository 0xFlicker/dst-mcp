use std::collections::HashMap;
use std::path::PathBuf;

use dst_core::{Guid, Vec3, PLAYER_REVEAL_RADIUS};
use dst_world::save_codec;
use dst_world::{
    load_dst_save, load_world, parse_dst_save_bytes, world_tiles, ArenaJsonSpec, CombatArenaBank,
    CreepCircle, GroundCreep, LightEmitter, LightWatcher, LightWorld, MapExplorer, NpzMapData,
    PathCaps, Pathfinder, PopulationMode, RoadManager, RoadPolyline, ShardKind, TileGroupManager,
    TopologyEdge, TopologyGraph, TopologyNode, WorldMap, WorldSource, STATUS_CALCULATING,
    STATUS_FOUNDPATH, STATUS_NOPATH, TAXONOMY_HASH,
};

// =========================================================================
// 1. save_codec tests (KLEI envelope, 16B Klei zlib, VRSN, GroundCreep, RakNet UserSession)
// =========================================================================

#[test]
fn test_klei_zlib_and_envelope_roundtrip() {
    let payload = b"return { test = 42, label = \"wilson\" }";
    let encoded_z = save_codec::encode_klei_zlib(payload).unwrap();
    assert_eq!(&encoded_z[0..4], &1u32.to_le_bytes());
    assert_eq!(&encoded_z[4..8], &16u32.to_le_bytes());
    assert_eq!(&encoded_z[8..12], &(payload.len() as u32).to_le_bytes());
    let decoded_z = save_codec::decode_klei_zlib(&encoded_z).unwrap();
    assert_eq!(decoded_z, payload);

    let env = save_codec::encode_envelope(payload).unwrap();
    assert_eq!(&env[0..11], b"KLEI     1D");
    let env_dec = save_codec::decode_envelope(&env).unwrap();
    assert_eq!(env_dec, payload);

    // Plaintext passthrough preserves Latin-1 bytes unchanged.
    let latin1 = b"-- \xa9 Klei\nreturn {}";
    let plain_dec = save_codec::decode_envelope(latin1).unwrap();
    assert_eq!(plain_dec, latin1);
}

#[test]
fn test_vrsn_u16_grid_and_ground_creep_codecs() {
    let grid: Vec<u16> = vec![1, 6, 7, 201, 202, 257, 0x7FFF, 0, 18];
    let b64 = save_codec::encode_vrsn_u16_grid(&grid);
    let raw = base64::Engine::decode(&base64::engine::general_purpose::STANDARD, &b64).unwrap();
    // Exact 9-byte live build 768999 VRSN header: 5652534e 00 01000000
    assert_eq!(&raw[0..9], b"VRSN\x00\x01\x00\x00\x00");
    assert_eq!(raw.len(), 9 + 9 * 2);

    let decoded = save_codec::decode_vrsn_u16_grid(&b64, 3, 3).unwrap();
    assert_eq!(decoded, grid);

    // GroundCreep has NO VRSN header: raw 2 * W * H bytes.
    let gc_b64 = save_codec::encode_ground_creep_raw(&grid);
    let gc_raw =
        base64::Engine::decode(&base64::engine::general_purpose::STANDARD, &gc_b64).unwrap();
    assert_eq!(gc_raw.len(), 9 * 2);
    let gc_dec = save_codec::decode_ground_creep_raw(&gc_b64, 3, 3).unwrap();
    assert_eq!(gc_dec, grid);
}

#[test]
fn test_user_session_raknet_header_vectors_and_map_explorer_tail() {
    // Verify exact live #17 §8.3 length bit-packing vectors:
    //   lua_len = 650  -> b1=0x45, b2=0x02
    //   lua_len = 713  -> b1=0x64, b2=0x82
    //   lua_len = 1030 -> b1=0x03, b2=0x04
    for &(len, exp_b1, exp_b2) in &[(650usize, 0x45u8, 0x02u8), (713, 0x64, 0x82), (1030, 0x03, 0x04)] {
        let lua_src = "a".repeat(len);
        let enc = save_codec::encode_user_session(&lua_src, None).unwrap();
        assert_eq!(enc[0], 0x03);
        assert_eq!(enc[1], exp_b1, "b1 mismatch for len={len}");
        assert_eq!(enc[2], exp_b2, "b2 mismatch for len={len}");
        let (dec_lua, tail) = save_codec::decode_user_session(&enc).unwrap();
        assert_eq!(dec_lua.len(), len);
        assert!(tail.is_none());
    }

    // Build a synthetic non-empty MapExplorer tail matching live #17 §8.3:
    //   01 00 <u8 sid_len=16> <SID> <u32 BE payload_len> <16B Klei zlib hdr + zlib>
    let fake_rle = vec![0x03, 0x02, 0xFF, 0x00, 0x01, 0x02, 0x03, 0x04];
    let klei_blob = save_codec::encode_klei_zlib(&fake_rle).unwrap();
    let sid = b"0790DA0FE5A8ADAD";
    let mut tail = Vec::new();
    tail.extend_from_slice(&[0x01, 0x00, sid.len() as u8]);
    tail.extend_from_slice(sid);
    tail.extend_from_slice(&(klei_blob.len() as u32).to_be_bytes());
    tail.extend_from_slice(&klei_blob);

    let lua_src = r#"return {x=-12.5,z=8.25,prefab="wilson",data={health={health=150}}}"#;
    let enc = save_codec::encode_user_session(lua_src, Some(&tail)).unwrap();
    let det = save_codec::decode_user_session_detailed(&enc).unwrap();
    assert_eq!(det.format_version, 3);
    assert!(!det.is_compressed);
    assert_eq!(det.lua_source, lua_src);
    assert_eq!(det.recorded_maps.len(), 1);
    assert_eq!(det.recorded_maps[0].session_id, "0790DA0FE5A8ADAD");
    assert_eq!(
        det.recorded_maps[0].inflated_payload.as_deref(),
        Some(fake_rle.as_slice())
    );
}

// =========================================================================
// 2. WorldMap, TileGroupManager, Coastline Overhang & Collision Walls
// =========================================================================

#[test]
fn test_tile_group_manager_17_methods_and_inheritance() {
    let mut mgr = TileGroupManager::empty();
    let parent = mgr.add_tile_group(None);
    mgr.set_valid_tile_range(parent, 2, 10);
    mgr.add_valid_tile(parent, 42);
    mgr.add_invalid_tile(parent, 8);
    assert!(mgr.contains(parent, 6));
    assert!(mgr.contains(parent, 42));
    assert!(!mgr.contains(parent, 8));

    let child = mgr.add_tile_group(Some(parent));
    mgr.add_invalid_tile(child, 6);
    assert!(!mgr.contains(child, 6));
    assert!(mgr.contains(child, 42));
    mgr.remove_invalid_tile(child, 6);
    assert!(mgr.contains(child, 6));
    mgr.remove_valid_tile(parent, 42);
    assert!(!mgr.contains(child, 42));

    mgr.set_is_land_tile_group(parent);
    mgr.set_invalid_tile(65535);
    mgr.set_default_impassable_tile(1);
    mgr.set_fake_ground_tile(200);
    mgr.set_no_ground_overlays(10);
    mgr.set_invisible_tile(47);
    assert!(mgr.is_land_tile(6));
    assert!(mgr.is_invalid_tile(65535));
    assert!(mgr.is_no_ground_overlays(10));
    assert!(mgr.is_invisible_tile(47));
}

#[test]
fn test_world_map_coords_coast_overhang_and_walls_live_vectors() {
    // Live #17 §5.5 Overworld 426x426 exact coordinate vectors:
    let mut map = WorldMap::new(426, 426, world_tiles::OCEAN_COASTAL_SHORE);
    assert_eq!(map.point_to_tile_xy(0.0, 0.0), (213, 213));
    assert_eq!(map.point_to_tile_xy(-2.0, 0.0), (213, 213));
    assert_eq!(map.point_to_tile_xy(-2.01, 0.0), (212, 213));
    assert_eq!(map.point_to_tile_xy(1.99, 0.0), (213, 213));
    assert_eq!(map.point_to_tile_xy(2.0, 0.0), (214, 213));
    assert_eq!(map.tile_center(213, 213), Vec3::new(0.0, 0.0, 0.0));
    assert_eq!(map.tile_center(214, 213), Vec3::new(4.0, 0.0, 0.0));
    assert_eq!(map.tile_center(231, 213), Vec3::new(72.0, 0.0, 0.0));
    assert_eq!(map.tile_center(232, 213), Vec3::new(76.0, 0.0, 0.0));

    // Exact coastline scenario from #17 §5.5:
    // gx=231 (cx=72) is land (PEBBLEBEACH=42), gx=232 (cx=76) is ocean (202), tile edge x=74.0.
    for ty in 210..=216 {
        map.set_tile(231, ty, world_tiles::PEBBLEBEACH);
    }
    assert!(map.is_above_ground_at_point(73.9, 0.0, 0.0, false));
    assert!(!map.is_above_ground_at_point(74.0, 0.0, 0.0, false));
    // Exact +1.0u visual & passable overhang on x in [74.0, 75.0]:
    assert!(map.is_visual_ground_at_point(74.0, 0.0, 0.0));
    assert!(map.is_visual_ground_at_point(74.5, 0.0, 0.0));
    assert!(map.is_visual_ground_at_point(75.0, 0.0, 0.0));
    assert!(map.is_passable_at_point(75.0, 0.0, 0.0, false));
    assert!(!map.is_visual_ground_at_point(75.1, 0.0, 0.0));
    assert!(!map.is_passable_at_point(75.1, 0.0, 0.0, false));

    // Collision walls with offset=0.25 tiles (+1.0u) place the east coast wall at exact x=75.0
    // so a r=0.5 character walking +X stops at x = 75.0 - 0.5 = 74.50u (live: 74.500099)!
    let land_group = map.tile_groups.land_tile_group().unwrap();
    let walls = map.build_tile_collision_walls(land_group, false, land_group, true, 0.25, 64.0);
    let east_wall = walls
        .iter()
        .find(|s| (s.ax - 75.0).abs() < 1e-4 && (s.bx - 75.0).abs() < 1e-4);
    assert!(east_wall.is_some(), "expected merged east coast wall at x=75.0");
    let ew = east_wall.unwrap();
    assert!((ew.bz - ew.az - 7.0 * 4.0).abs() < 1e-4, "expected 7 contiguous tiles merged");

    // Dynamic tile conversion test.
    let mut remap = HashMap::new();
    remap.insert(world_tiles::PEBBLEBEACH, world_tiles::GRASS);
    map.do_dynamic_tile_conversion(&remap);
    assert_eq!(map.get_tile(231, 213), world_tiles::GRASS);

    // VirtualRoomSet test.
    let h = map.declare_virtual_room_set("atrium_vault");
    {
        let vr = map.virtual_room_mut("atrium_vault").unwrap();
        vr.origin_tx = 100;
        vr.origin_ty = 100;
        vr.width = 10;
        vr.height = 10;
    }
    assert!(map.is_tile_in_virtual_room_set("atrium_vault", 105, 105));
    assert!(!map.is_tile_in_virtual_room_set("atrium_vault", 99, 105));
    assert_eq!(
        map.get_virtual_room_set_hash_at_point(
            map.tile_center(105, 105).x,
            map.tile_center(105, 105).z
        ),
        Some(h)
    );
}

// =========================================================================
// 3. RoadManager, TopologyGraph & GroundCreep
// =========================================================================

#[test]
fn test_roads_topology_and_ground_creep() {
    let mut map = WorldMap::new(32, 32, world_tiles::GRASS);
    let mut roads = RoadManager::new();
    roads.load_polylines(&[RoadPolyline {
        weight: 3,
        control_points: vec![(-20.0, 0.0), (0.0, 0.0), (20.0, 0.0)],
    }]);
    assert!(roads.is_on_road(&map, 0.0, 0.0));
    assert!(roads.is_on_cobblestone_road(0.0, 0.0));
    assert!(roads.is_on_road(&map, 10.0, 1.0));
    assert!(!roads.is_on_road(&map, 10.0, 10.0));

    // Topology: strip LOOP_BLANK_SUB + repopulate node_id_tilemap.
    let mut topo = TopologyGraph::new();
    topo.ids = vec![
        "TaskA:0:RoomA".to_string(),
        "LOOP_BLANK_SUB_0:1:Blank".to_string(),
        "TaskB:2:RoomB".to_string(),
    ];
    topo.nodes = vec![
        TopologyNode {
            id_name: "TaskA:0:RoomA".to_string(),
            poly: vec![(-12.0, -12.0), (12.0, -12.0), (12.0, 12.0), (-12.0, 12.0)],
            tags: vec!["Nightmare".to_string()],
            ..Default::default()
        },
        TopologyNode {
            id_name: "LOOP_BLANK_SUB_0:1:Blank".to_string(),
            ..Default::default()
        },
        TopologyNode {
            id_name: "TaskB:2:RoomB".to_string(),
            poly: vec![(12.0, -12.0), (36.0, -12.0), (36.0, 12.0), (12.0, 12.0)],
            tags: vec!["lunacyarea".to_string()],
            ..Default::default()
        },
    ];
    topo.edges = vec![
        TopologyEdge { n1: 1, n2: 2, colour: 1 },
        TopologyEdge { n1: 1, n2: 3, colour: 2 },
    ];
    assert!(topo.strip_loop_blank_sub());
    assert_eq!(topo.ids.len(), 2);
    assert_eq!(topo.edges.len(), 1);
    assert_eq!((topo.edges[0].n1, topo.edges[0].n2), (1, 2));

    topo.repopulate_node_id_tilemap(&mut map);
    assert!(topo.node_at_point_has_tag(&map, 0.0, 0.0, "nightmare"));
    assert!(topo.node_at_point_has_tag(&map, 24.0, 0.0, "lunacyarea"));
    assert_eq!(topo.get_topology_id_at_point(&map, 0.0, 0.0), Some("TaskA:0:RoomA"));

    // GroundCreep circle + spawner query.
    let mut creep = GroundCreep::new(32, 32);
    creep.upsert_circle(CreepCircle {
        guid: Guid(500),
        x: 10.0,
        z: 10.0,
        radius: 5.0,
        spawner_guid: Some(Guid(501)),
    });
    assert!(creep.on_creep(&map, 13.0, 10.0));
    assert!(!creep.on_creep(&map, 20.0, 10.0));
    assert_eq!(creep.get_triggered_creep_spawners(13.0, 10.0), vec![Guid(501)]);
}

// =========================================================================
// 4. Pathfinder (Exact Live 1.0u Grid, Supercover IsClear & Octile A*)
// =========================================================================

#[test]
fn test_pathfinder_live_grid_is_clear_and_astar() {
    // Exact #17 §5.5 live pathfinder cell indices on 426x426:
    let pf_live = Pathfinder::new(426, 426);
    assert_eq!(pf_live.path_tile_index(0.0, 0.0), (854, 854));
    assert_eq!(pf_live.path_tile_index(0.5, 0.0), (854, 854));
    assert_eq!(pf_live.path_tile_index(1.0, 0.0), (855, 854));
    assert_eq!(pf_live.path_tile_index(2.0, 0.0), (856, 854));
    assert_eq!(pf_live.path_tile_index(4.0, 0.0), (858, 854));
    assert_eq!(pf_live.path_tile_index(-0.01, 0.0), (853, 854));
    assert_eq!(pf_live.path_tile_index(0.0, 1.0), (854, 855));

    // A* + wall refcount + supercover corner blocking + caps on a 16x16 land map:
    let map = WorldMap::new(16, 16, world_tiles::GRASS);
    let creep = GroundCreep::new(16, 16);
    let mut pf = Pathfinder::new(16, 16);
    let caps = PathCaps::default();

    // Build a vertical wall along x=0.5 for z in [-3.5..=3.5] with double refcount at z=0.5.
    for z in -3..=3 {
        pf.add_wall(0.5, z as f32 + 0.5);
    }
    pf.add_wall(0.5, 0.5);
    assert!(pf.has_wall(0.5, 0.5));
    pf.remove_wall(0.5, 0.5);
    assert!(pf.has_wall(0.5, 0.5), "refcounted wall should remain after first remove");

    let start = Vec3::new(-4.5, 0.0, 0.5);
    let goal = Vec3::new(4.5, 0.0, 0.5);
    assert!(!pf.is_clear(&map, &creep, start, goal, caps));
    assert!(pf.is_clear(
        &map,
        &creep,
        start,
        goal,
        PathCaps {
            ignore_walls: true,
            ..caps
        }
    ));

    // Supercover diagonal corner test: two corner-adjacent walls at (10.5, 10.5) and (11.5, 11.5)
    // must block diagonal line-of-sight from (10.5, 11.5) to (11.5, 10.5).
    pf.add_wall(10.5, 10.5);
    pf.add_wall(11.5, 11.5);
    assert!(!pf.is_clear(
        &map,
        &creep,
        Vec3::new(10.5, 0.0, 11.5),
        Vec3::new(11.5, 0.0, 10.5),
        caps
    ));

    // A* routes cleanly around the vertical barrier.
    pf.completion_delay_ticks = 1;
    let h = pf.submit_search(&map, &creep, start, goal, caps);
    assert_eq!(pf.status(h), STATUS_CALCULATING);
    pf.step_tick();
    assert_eq!(pf.status(h), STATUS_FOUNDPATH);
    let steps = pf.result(h).unwrap();
    assert!(steps.len() >= 3, "expected detour around barrier, got {steps:?}");
    assert_eq!(steps[0], start);
    assert_eq!(*steps.last().unwrap(), goal);
    // Every consecutive smoothed segment must be clear.
    for w in steps.windows(2) {
        assert!(pf.is_clear(&map, &creep, w[0], w[1], caps));
    }
    pf.kill_search(h);
    assert_eq!(pf.status(h), STATUS_NOPATH);
}

#[test]
fn test_pathfinder_all_7_pathcaps_and_nopath() {
    // 1. Creep avoidance when ignore_creep=false vs straight path when ignore_creep=true:
    let map = WorldMap::new(16, 16, world_tiles::GRASS);
    let mut creep = GroundCreep::new(16, 16);
    creep.upsert_circle(CreepCircle {
        guid: Guid(1),
        x: 0.0,
        z: 0.0,
        radius: 3.0,
        spawner_guid: None,
    });
    let mut pf = Pathfinder::new(16, 16);
    // Block direct line with a single wall at (0.5, 0.5) so A* runs instead of IsClear shortcut:
    pf.add_wall(0.5, 0.5);
    let a = Vec3::new(-5.5, 0.0, 0.5);
    let b = Vec3::new(5.5, 0.0, 0.5);
    let h_avoid = pf.submit_search(&map, &creep, a, b, PathCaps { ignore_creep: false, ..Default::default() });
    let h_ignore = pf.submit_search(&map, &creep, a, b, PathCaps { ignore_creep: true, ..Default::default() });
    assert_eq!(pf.status(h_avoid), STATUS_FOUNDPATH);
    assert_eq!(pf.status(h_ignore), STATUS_FOUNDPATH);
    let p_avoid = pf.result(h_avoid).unwrap();
    let p_ignore = pf.result(h_ignore).unwrap();
    // Avoidance path swings farther in |z| around the radius-3 web than ignore_creep path.
    let max_z_avoid = p_avoid.iter().map(|p| p.z.abs()).fold(0.0f32, f32::max);
    let max_z_ignore = p_ignore.iter().map(|p| p.z.abs()).fold(0.0f32, f32::max);
    assert!(max_z_avoid > max_z_ignore, "expected creep detour ({max_z_avoid} > {max_z_ignore})");

    // 2. Ocean-only (allow_ocean + ignore_land), bridge toggle (ignore_bridges), and hoppable platform:
    let mut ocean_map = WorldMap::new(16, 16, world_tiles::OCEAN_COASTAL);
    ocean_map.set_tile(8, 8, 257); // MONKEY_DOCK temporary bridge tile
    let c_dock = ocean_map.tile_center(8, 8);
    let pf_o = Pathfinder::new(16, 16);
    let empty_creep = GroundCreep::new(16, 16);
    assert!(pf_o.is_cell_passable(
        &ocean_map,
        &empty_creep,
        pf_o.path_tile_index(c_dock.x, c_dock.z),
        PathCaps { ignore_bridges: false, ..Default::default() }
    ));
    assert!(!pf_o.is_cell_passable(
        &ocean_map,
        &empty_creep,
        pf_o.path_tile_index(c_dock.x, c_dock.z),
        PathCaps { ignore_bridges: true, ..Default::default() }
    ));
    let ocean_pt = ocean_map.tile_center(4, 4);
    assert!(!pf_o.is_cell_passable(
        &ocean_map,
        &empty_creep,
        pf_o.path_tile_index(ocean_pt.x, ocean_pt.z),
        PathCaps::default()
    ));
    assert!(pf_o.is_cell_passable(
        &ocean_map,
        &empty_creep,
        pf_o.path_tile_index(ocean_pt.x, ocean_pt.z),
        PathCaps { allow_ocean: true, ignore_land: true, ..Default::default() }
    ));
    let mut pf_hop = Pathfinder::new(16, 16);
    pf_hop.add_static_hoppable_platform(ocean_pt.x, ocean_pt.z);
    assert!(pf_hop.has_static_hoppable_platform(ocean_pt.x, ocean_pt.z));
    assert!(pf_hop.is_cell_passable(
        &ocean_map,
        &empty_creep,
        pf_hop.path_tile_index(ocean_pt.x, ocean_pt.z),
        PathCaps { allow_platform_hopping: true, ..Default::default() }
    ));

    // 3. Enclosed box -> STATUS_NOPATH cleanly:
    let mut pf_box = Pathfinder::new(16, 16);
    for dx in -2..=2 {
        pf_box.add_wall(dx as f32 + 0.5, -2.5);
        pf_box.add_wall(dx as f32 + 0.5, 2.5);
    }
    for dz in -2..=2 {
        pf_box.add_wall(-2.5, dz as f32 + 0.5);
        pf_box.add_wall(2.5, dz as f32 + 0.5);
    }
    let h_no = pf_box.submit_search(
        &map,
        &empty_creep,
        Vec3::new(0.5, 0.0, 0.5),
        Vec3::new(8.5, 0.0, 8.5),
        PathCaps::default(),
    );
    assert_eq!(pf_box.status(h_no), STATUS_NOPATH);
    assert!(pf_box.result(h_no).is_none());
}

#[test]
fn test_world_map_odd_parity_all_4_overhangs_and_serialization() {
    // Odd 425x425 parity: tile (212, 212) centered at (-2.0, -2.0), (213, 213) at (+2.0, +2.0).
    let mut odd = WorldMap::new(425, 425, world_tiles::IMPASSABLE);
    assert_eq!(odd.tile_center(212, 212), Vec3::new(-2.0, 0.0, -2.0));
    assert_eq!(odd.tile_center(213, 213), Vec3::new(2.0, 0.0, 2.0));
    assert_eq!(odd.point_to_tile_xy(-2.0, -2.0), (212, 212));
    assert_eq!(odd.point_to_tile_xy(2.0, 2.0), (213, 213));

    // Single land tile at (212, 212) covering [-4, 0) x [-4, 0):
    // +1.0u overhang extends visual ground to [-5, +1] on cardinal edges.
    odd.set_tile(212, 212, world_tiles::CAVE);
    assert!(odd.is_visual_ground_at_point(-4.95, 0.0, -2.0)); // west
    assert!(odd.is_visual_ground_at_point(0.95, 0.0, -2.0));  // east
    assert!(odd.is_visual_ground_at_point(-2.0, 0.0, -4.95)); // south
    assert!(odd.is_visual_ground_at_point(-2.0, 0.0, 0.95));  // north
    assert!(!odd.is_visual_ground_at_point(-5.05, 0.0, -2.0));
    assert!(!odd.is_visual_ground_at_point(1.05, 0.0, -2.0));
    assert!(odd.is_not_valid_ground_at_point(1.05, 0.0, -2.0));
    assert!(!odd.is_not_valid_ground_at_point(0.95, 0.0, -2.0));

    // WorldMap VRSN string encode/decode round-trip.
    let mut small = WorldMap::new(4, 4, world_tiles::GRASS);
    small.set_tile(1, 2, world_tiles::MARSH);
    small.set_tile_node_id(1, 2, 7);
    let enc_t = small.get_string_encode();
    let enc_nid = small.get_node_id_tile_map_string_encode();
    let mut restored = WorldMap::new(4, 4, world_tiles::IMPASSABLE);
    restored.set_from_string(&enc_t).unwrap();
    restored.set_node_id_tile_map_from_string(&enc_nid).unwrap();
    assert_eq!(restored.get_tile(1, 2), world_tiles::MARSH);
    assert_eq!(restored.get_tile_node_id(1, 2), 7);
    assert_eq!(restored.tile_checksum(), small.tile_checksum());
}

// =========================================================================
// 5. LightWorld & LightWatcher — ALL 56 Live Probe Points (max_err <= 1e-6!)
// =========================================================================

#[test]
fn test_light_world_all_56_live_probe_points() {
    struct Curve {
        r: f32,
        i: f32,
        f: f32,
        col: [f32; 3],
        calc_radius: f64,
        pts: &'static [(f32, f64)],
    }

    // Exact live measurements from build 768999 probe_03.jsonl (#17 §5.6):
    const CURVES: &[Curve] = &[
        Curve {
            r: 2.0,
            i: 0.75,
            f: 0.5,
            col: [1.0, 1.0, 1.0],
            calc_radius: 9.861886,
            pts: &[
                (0.0, 1.0),
                (0.5, 0.97447813),
                (1.0, 0.91737312),
                (2.0, 0.75),
                (3.0, 0.55874848),
                (4.0, 0.38302776),
                (5.0, 0.24309348),
                (6.0, 0.14347166),
                (8.0, 0.04071387),
                (10.0, 0.0),
                (15.0, 0.0),
                (20.0, 0.0),
                (30.0, 0.0),
                (40.0, 0.0),
            ],
        },
        Curve {
            r: 5.0,
            i: 0.8,
            f: 0.33,
            col: [1.0, 1.0, 1.0],
            calc_radius: 38.719894,
            pts: &[
                (0.0, 1.0),
                (0.5, 0.9926191),
                (1.0, 0.9795627),
                (2.0, 0.94406992),
                (3.0, 0.90047467),
                (4.0, 0.85178328),
                (5.0, 0.80000001),
                (6.0, 0.74661779),
                (8.0, 0.63944948),
                (10.0, 0.53688669),
                (15.0, 0.32210416),
                (20.0, 0.1766451),
                (30.0, 0.04252433),
                (40.0, 0.0),
            ],
        },
        Curve {
            r: 5.0,
            i: 0.6,
            f: 0.9,
            col: [1.0, 1.0, 1.0],
            calc_radius: 17.417965,
            pts: &[
                (0.0, 1.0),
                (0.5, 0.99119961),
                (1.0, 0.97046775),
                (2.0, 0.90333444),
                (3.0, 0.81246197),
                (4.0, 0.70838219),
                (5.0, 0.60000002),
                (6.0, 0.49443793),
                (8.0, 0.31060413),
                (10.0, 0.17686276),
                (15.0, 0.02904),
                (20.0, 0.0),
                (30.0, 0.0),
                (40.0, 0.0),
            ],
        },
        Curve {
            r: 5.0,
            i: 0.8,
            f: 0.33,
            col: [180.0 / 255.0, 195.0 / 255.0, 150.0 / 255.0],
            calc_radius: 38.719894,
            pts: &[
                (0.0, 0.73945886),
                (0.5, 0.73400098),
                (1.0, 0.72434634),
                (2.0, 0.69810086),
                (3.0, 0.66586399),
                (4.0, 0.62985867),
                (5.0, 0.5915671),
                (6.0, 0.55209315),
                (8.0, 0.47284657),
                (10.0, 0.39700562),
                (15.0, 0.23818277),
                (20.0, 0.13062179),
                (30.0, 0.031445),
                (40.0, 0.0),
            ],
        },
    ];

    let mut max_err = 0.0f64;
    let mut count = 0usize;

    for curve in CURVES {
        let mut lw = LightWorld::new_dark();
        let em = LightEmitter {
            guid: Guid(1),
            enabled: true,
            pos: Vec3::ZERO,
            radius: curve.r,
            intensity: curve.i,
            falloff: curve.f,
            colour: curve.col,
            disable_on_scene_removal: true,
        };
        assert!(
            ((em.calculated_radius() as f64) - curve.calc_radius).abs() < 1e-4,
            "calc_radius mismatch: {} vs {}",
            em.calculated_radius(),
            curve.calc_radius
        );
        lw.upsert_emitter(em);

        for &(d, expected) in curve.pts {
            let got = lw.get_light_at_point(Vec3::new(d, 0.0, 0.0)) as f64;
            let err = (got - expected).abs();
            max_err = max_err.max(err);
            count += 1;
            assert!(
                err <= 1e-6,
                "light err={err} at d={d} (R={},I={},F={}): got={got}, expected={expected}",
                curve.r,
                curve.i,
                curve.f
            );
        }
    }
    assert_eq!(count, 56);
    println!("LightWorld 56-point live max_err = {max_err:.3e}");
    assert!(max_err <= 1e-6, "max_err across 56 points = {max_err}");

    // Ambient quantization + additive light + overlap + LightWatcher angles (#17 §5.6):
    let mut lw = LightWorld::new_dark();
    lw.set_ambient_colour(1.0, 1.0, 1.0);
    assert!(((lw.get_light_at_point(Vec3::ZERO) as f64) - 1.7320508).abs() < 1e-5);
    lw.set_ambient_colour(0.5, 0.4, 0.3);
    assert!(((lw.get_light_at_point(Vec3::ZERO) as f64) - 0.7093271).abs() < 1e-6);

    lw.upsert_emitter(LightEmitter {
        guid: Guid(10),
        enabled: true,
        pos: Vec3::ZERO,
        radius: 5.0,
        intensity: 0.8,
        falloff: 0.33,
        colour: [1.0, 1.0, 1.0],
        disable_on_scene_removal: true,
    });
    assert!(((lw.get_light_at_point(Vec3::ZERO) as f64) - 1.7093271).abs() < 1e-6);
    assert!(((lw.get_light_at_point(Vec3::new(2.0, 0.0, 0.0)) as f64) - 1.6533971).abs() < 1e-6);
    assert!(((lw.get_light_at_point(Vec3::new(5.0, 0.0, 0.0)) as f64) - 1.5093271).abs() < 1e-6);

    // Two overlapping lights in darkness.
    lw.set_ambient_colour(0.0, 0.0, 0.0);
    lw.upsert_emitter(LightEmitter {
        guid: Guid(11),
        enabled: true,
        pos: Vec3::ZERO,
        radius: 5.0,
        intensity: 0.8,
        falloff: 0.33,
        colour: [1.0, 1.0, 1.0],
        disable_on_scene_removal: true,
    });
    assert!(((lw.get_light_at_point(Vec3::ZERO) as f64) - 1.0).abs() < 1e-6);
    assert!(((lw.get_light_at_point(Vec3::new(2.0, 0.0, 0.0)) as f64) - 1.8881398).abs() < 1e-6);

    // Exact LightWatcher quadrant angles (#17 §5.6):
    assert!((lw.get_light_angle(Vec3::new(2.0, 0.0, 0.0)).unwrap() - 180.0).abs() < 1e-4);
    assert!((lw.get_light_angle(Vec3::new(-2.0, 0.0, 0.0)).unwrap() - 0.0).abs() < 1e-4);
    assert!((lw.get_light_angle(Vec3::new(0.0, 0.0, 2.0)).unwrap() - (-90.0)).abs() < 1e-4);
    assert!((lw.get_light_angle(Vec3::new(0.0, 0.0, -2.0)).unwrap() - 90.0).abs() < 1e-4);

    // LightWatcher enterdark / enterlight hysteresis transitions:
    lw.upsert_watcher(LightWatcher::new(Guid(99)));
    let mut events = Vec::new();
    lw.step_watchers(1.0 / 30.0, |_| Some(Vec3::new(50.0, 0.0, 0.0)), &mut events);
    assert_eq!(events, vec![(Guid(99), false)]);
    events.clear();
    lw.step_watchers(1.0 / 30.0, |_| Some(Vec3::new(2.0, 0.0, 0.0)), &mut events);
    assert_eq!(events, vec![(Guid(99), true)]);
}

// =========================================================================
// 6. MapExplorer Fog-of-War & Incremental Dirty Ring
// =========================================================================

#[test]
fn test_map_explorer_reveal_and_dirty_deltas() {
    let map = WorldMap::new(64, 64, world_tiles::GRASS);
    let mut exp = MapExplorer::new(64, 64);
    assert_eq!(exp.get_seeable_tile_count(), 0);

    exp.reveal_area(&map, Vec3::ZERO, PLAYER_REVEAL_RADIUS);
    let count1 = exp.get_seeable_tile_count();
    assert!(count1 > 150 && count1 < 220, "expected ~pi*(30/4)^2=177 tiles, got {count1}");
    assert!(exp.is_point_seeable(&map, Vec3::new(28.0, 0.0, 0.0)));
    assert!(!exp.is_point_seeable(&map, Vec3::new(36.0, 0.0, 0.0)));

    let mut dirty = Vec::new();
    exp.drain_dirty_revealed(&mut dirty);
    assert_eq!(dirty.len() as u32, count1);

    // Re-revealing same point yields zero new dirty tiles.
    dirty.clear();
    exp.reveal_area(&map, Vec3::ZERO, PLAYER_REVEAL_RADIUS);
    exp.drain_dirty_revealed(&mut dirty);
    assert!(dirty.is_empty());

    // Moving 8 units east reveals a fresh crescent.
    exp.reveal_area(&map, Vec3::new(8.0, 0.0, 0.0), PLAYER_REVEAL_RADIUS);
    exp.drain_dirty_revealed(&mut dirty);
    assert!(!dirty.is_empty());
    assert_eq!(exp.get_seeable_tile_count(), count1 + dirty.len() as u32);

    // RecordMap / LearnRecordedMap round-trip into a fresh MapExplorer:
    let blob = exp.record_map().unwrap();
    let mut exp2 = MapExplorer::new(64, 64);
    assert!(exp2.learn_recorded_map(&blob).unwrap());
    assert_eq!(exp2.get_seeable_tile_count(), exp.get_seeable_tile_count());
    assert!(exp2.is_point_seeable(&map, Vec3::new(28.0, 0.0, 0.0)));
}

// =========================================================================
// 7. Synthetic DST Save, ArenaJson & DSTCA001 Bank Tests
// =========================================================================

#[test]
fn test_synthetic_dst_save_handles_nested_overrides_and_region_crop() {
    let tiles_b64 = save_codec::encode_vrsn_u16_grid(&[world_tiles::GRASS; 16]);
    let td_b64 = save_codec::encode_vrsn_u16_grid(&[0u16; 16]);
    let nav_b64 = save_codec::encode_vrsn_u16_grid(&[0u16; 16]);
    let nid_b64 = save_codec::encode_vrsn_u16_grid(&[1u16; 16]);
    let creep_b64 = save_codec::encode_ground_creep_raw(&[0u16; 16]);

    // Deliberately place nested `prefab="wormhole"` & `roads="default"` INSIDE `topology.overrides`
    // BEFORE top-level `prefab="forest"` & `roads={{3,{-4,0},{4,0}}}` to verify top-level scoping!
    let save_lua = format!(
        r#"local savedata = {{}}
local tablefunctions = {{}}
tablefunctions["meta_fn"] = function()
return {{build_version="768999",level_id="SURVIVAL_TOGETHER",seed=12345,session_identifier="AABBCCDDEEFF0011"}}
end
savedata["meta"] = tablefunctions["meta_fn"]()
tablefunctions["map_fn"] = function()
return {{
  tiles="{tiles_b64}",
  tiledata="{td_b64}",
  nav="{nav_b64}",
  nodeidtilemap="{nid_b64}",
  width=4,
  height=4,
  has_ocean=true,
  topology={{
    overrides={{prefab="wormhole",roads="default"}},
    ids={{"Make a pick:0:Start"}},
    nodes={{{{x=0,y=0,cent={{0,0}},poly={{{{-8,-8}},{{8,-8}},{{8,8}},{{-8,8}}}},tags={{"RoadPoison"}}}}}},
    edges={{}}
  }},
  persistdata={{groundcreep="{creep_b64}"}},
  roads={{{{3,{{-6,0}},{{0,0}},{{6,0}}}}}},
  prefab="forest"
}}
end
savedata["map"] = tablefunctions["map_fn"]()
tablefunctions["ents_multiplayer_portal_fn"] = function()
return {{{{x=0,z=0}}}}
end
tablefunctions["ents_evergreen_fn"] = function()
return {{{{x=2,z=2}},{{x=100,z=100}}}}
end
return savedata
"#
    );

    let full = parse_dst_save_bytes(save_lua.as_bytes(), None, Some(ShardKind::Surface), PopulationMode::FullWorld).unwrap();
    assert_eq!(full.map_prefab, "forest");
    assert_eq!(full.shard, ShardKind::Surface);
    assert_eq!(full.meta.seed, 12345);
    assert!(full.roads.is_on_road(&full.map, 0.0, 0.0));
    assert_eq!(full.entities.len(), 3);

    let cropped = parse_dst_save_bytes(
        save_lua.as_bytes(),
        None,
        Some(ShardKind::Surface),
        PopulationMode::RegionCropped {
            center: Vec3::ZERO,
            radius: 10.0,
        },
    )
    .unwrap();
    assert_eq!(cropped.entities.len(), 2, "far evergreen at (100,100) must be cropped");
}

#[test]
fn test_arena_json_hydration() {
    let json = r#"{
        "schema": "dst_arena_v1",
        "shard": "caves",
        "width": 16,
        "height": 16,
        "default_tile": 18,
        "tile_rects": [{ "x0": 6, "y0": 6, "x1": 9, "y1": 9, "tile": 20 }],
        "roads": [{ "weight": 3, "points": [[-8, 0], [0, 0], [8, 0]] }],
        "webs": [{ "x": 4.0, "z": 4.0, "radius": 3.0 }],
        "lights": [{ "x": 0.0, "z": 0.0, "radius": 5.0, "intensity": 0.8, "falloff": 0.33 }],
        "clock": { "cycles": 5, "phase": "day", "remainingtimeinphase": 200.0 },
        "nightmare_phase": "calm",
        "player": { "prefab": "wilson", "x": -4.0, "z": 0.0 },
        "entities": [
            { "prefab": "minotaur", "x": 8.0, "z": 0.0 },
            { "prefab": "pillar_ruins", "x": 0.0, "z": 6.0, "radius": 2.35 }
        ]
    }"#;

    let spec = ArenaJsonSpec::from_json_str(json).unwrap();
    let world = spec.hydrate().unwrap();
    assert_eq!(world.shard, ShardKind::Caves);
    assert_eq!(world.map.get_tile(7, 7), world_tiles::TILES);
    assert_eq!(world.spawn_pos, Vec3::new(-4.0, 0.0, 0.0));
    assert_eq!(world.entities.len(), 2);
    assert!(world.roads.is_on_road(&world.map, 0.0, 0.0));
    assert!(world.creep.on_creep(&world.map, 5.0, 4.0));
    // Default warm colour [1.0, 0.9, 0.75] has Rec.709 luma 0.91043; at d=2 with R=5,I=0.8,F=0.33 -> ~0.8595.
    let lv = world.lights.get_light_at_point(Vec3::new(2.0, 0.0, 0.0));
    assert!(lv > 0.85 && lv < 0.87, "expected ~0.8595 warm light at d=2, got {lv}");
}

fn synthetic_dstca001() -> Vec<u8> {
    let mut buf = Vec::new();
    // 64B header: 1 arena, 1 obstacle, 1 light, 1 web, 1 spawn.
    buf.extend_from_slice(b"DSTCA001");
    for v in [1u32, 1, 1, 1, 1, 1, 1, 1600, 16, 16, 16, 16] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf.extend_from_slice(&[0u8; 8]);
    assert_eq!(buf.len(), 64);

    // 1600B ArenaRecord: 64B header + 3 * 512B bitgrids.
    buf.extend_from_slice(&42u32.to_le_bytes()); // id
    buf.extend_from_slice(&[1u8, 0, 2, 0]); // split=val, shard=surface, source=proc, archetype=open
    for f in [64.0f32, 1.0, -32.0, -32.0, 1.0] {
        buf.extend_from_slice(&f.to_le_bytes());
    }
    buf.extend_from_slice(&70000u32.to_le_bytes()); // source_world_id
    for v in [0u32, 1, 0, 1, 0, 1, 0, 1] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for _ in 0..64 {
        buf.extend_from_slice(&u64::MAX.to_le_bytes()); // passable_grid = all passable
    }
    for iz in 0..64 {
        let row = if iz == 32 { u64::MAX } else { 0u64 }; // road along z = 0..1
        buf.extend_from_slice(&row.to_le_bytes());
    }
    for _ in 0..64 {
        buf.extend_from_slice(&0u64.to_le_bytes()); // web_grid = empty
    }
    // 1 Obstacle, 1 Light, 1 Web, 1 Spawn (16B each).
    for &(a, b, c, k, fl) in &[
        (6.0f32, 6.0f32, 1.0f32, 2u8, 2u8),   // pillar_ruins
        (-5.0, 0.0, 4.0, 4, 1),                // campfire
        (10.0, -10.0, 4.0, 0, 1),              // spiderden
        (0.0, 0.0, 4.0, 0, 1),                 // player spawn
    ] {
        buf.extend_from_slice(&a.to_le_bytes());
        buf.extend_from_slice(&b.to_le_bytes());
        buf.extend_from_slice(&c.to_le_bytes());
        buf.push(k);
        buf.push(fl);
        buf.extend_from_slice(&0u16.to_le_bytes());
    }

    buf
}

#[test]
fn test_synthetic_dstca001_bank_roundtrip() {
    let bank = CombatArenaBank::from_bytes(&synthetic_dstca001()).unwrap();
    assert_eq!(bank.arenas.len(), 1);
    let world = bank.hydrate_arena(0, 99).unwrap();
    assert!(world.map.is_passable_at_point(0.0, 0.0, 0.0, false));
    assert!(!world.map.is_passable_at_point(40.0, 0.0, 0.0, false));
    assert!(world.roads.is_on_road(&world.map, 0.0, 0.5));
    assert!(!world.roads.is_on_road(&world.map, 0.0, 5.5));
    assert!(world.creep.on_creep(&world.map, 10.0, -10.0));
    assert!(world.lights.get_light_at_point(Vec3::new(-5.0, 0.0, 0.0)) > 0.5);
    assert_eq!(world.entities.len(), 3);
}

#[test]
fn static_arena_emitters_do_not_alias_dynamic_guids() {
    let bank = CombatArenaBank::from_bytes(&synthetic_dstca001()).unwrap();
    let world = bank.hydrate_arena(0, 99).unwrap();
    let mut ids = dst_core::GuidGenerator::new();
    ids.advance_past(dst_core::Guid(900_000));
    assert!(world.lights.emitter(ids.alloc()).is_none());
    let mut creep = world.creep;
    creep.remove_circle(ids.alloc());
    assert!(creep.on_creep(&world.map, 10.0, -10.0));
}

#[test]
fn mixed_split_bank_is_rejected() {
    let buf = synthetic_dstca001();
    let mut mixed = buf.clone();
    mixed[16..20].copy_from_slice(&2u32.to_le_bytes());
    mixed.splice(64..64, buf[64..1664].iter().copied());
    mixed[1664 + 4] = 2;
    assert!(CombatArenaBank::from_bytes(&mixed).is_err());
}

#[test]
fn player_anchor_must_be_clear_and_passable() {
    let mut bad = CombatArenaBank::from_bytes(&synthetic_dstca001()).unwrap();
    bad.spawns[0].role = 1;
    assert!(bad.hydrate_arena(0, 99).is_err());
    bad.spawns[0].role = 0;
    bad.spawns[0].x = 7.4;
    bad.spawns[0].z = 6.0;
    assert!(bad.hydrate_arena(0, 99).is_err());
    bad.spawns[0].x = 0.0;
    bad.arenas[0].passable_grid.fill(0);
    assert!(bad.hydrate_arena(0, 99).is_err());
}

// =========================================================================
// 8. Live-Data Integration Tests (auto-run when local files exist, skip cleanly on CI)
// =========================================================================

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

/// F-053: Honors `DST_REQUIRE_LIVE_TESTS=1` (or `"true"`) consistently with `dst-sim` and `dst-rl`
/// so strict live-asset verification fails loudly when live saves or datasets are missing.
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

#[test]
fn test_live_reference_saves_overworld_caves_and_player_when_present() {
    let saves_dir = repo_root().join(".local/live_harness/references/saves");
    let master_path = saves_dir.join("master/0000000012");
    let caves_path = saves_dir.join("caves/0000000004");
    let player_path = saves_dir.join("player/wilson_session");
    if !master_path.is_file() || !caves_path.is_file() || !player_path.is_file() {
        skip_or_fail_live("live reference save test (master/caves/player files not present)");
        return;
    }

    // 1. Overworld live build-768999 save + Wilson UserSession:
    let master = load_dst_save(
        &master_path,
        Some(&player_path),
        Some(ShardKind::Surface),
        PopulationMode::FullWorld,
    )
    .unwrap();
    assert_eq!(master.map_prefab, "forest");
    assert_eq!((master.map.width, master.map.height), (426, 426));
    assert_eq!(master.meta.build_version, "768999");
    assert!(master.has_ocean);
    assert!(master.entities.len() > 10_000, "expected >10k overworld ents, got {}", master.entities.len());
    assert_eq!(master.roads.polylines.len(), 14, "expected all 14 sparse overworld roads");
    assert!(!master.topology.nodes.is_empty(), "expected overworld topology nodes");
    let ps = master.player_session.as_ref().unwrap();
    assert!(ps.lua_source.contains("prefab=\"wilson\""));
    assert_eq!(ps.recorded_maps.len(), 1, "expected 1 live MapExplorer recorded session map");
    assert_eq!(ps.recorded_maps[0].session_id, master.meta.session_identifier);
    assert_eq!(
        ps.recorded_maps[0].inflated_payload.as_ref().map(|v| v.len()),
        Some(22_788),
        "expected exact 22,788B inflated live MapExplorer fog payload"
    );
    assert!(
        master.map.is_passable_at_point(master.spawn_pos.x, 0.0, master.spawn_pos.z, false),
        "expected Wilson saved position {:?} on passable ground",
        master.spawn_pos
    );

    // Verify RegionCropped dramatically reduces entity count around Wilson:
    let master_cropped = load_dst_save(
        &master_path,
        Some(&player_path),
        Some(ShardKind::Surface),
        PopulationMode::RegionCropped {
            center: master.spawn_pos,
            radius: 64.0,
        },
    )
    .unwrap();
    assert!(master_cropped.entities.len() < master.entities.len() / 10);

    // 2. Caves live build-768999 save:
    let caves = load_dst_save(
        &caves_path,
        None,
        Some(ShardKind::Caves),
        PopulationMode::FullWorld,
    )
    .unwrap();
    assert_eq!(caves.map_prefab, "cave");
    assert_eq!((caves.map.width, caves.map.height), (425, 425));
    assert_eq!(caves.meta.build_version, "768999");
    assert!(caves.entities.len() > 5_000, "expected >5k caves ents, got {}", caves.entities.len());
    assert!(!caves.topology.nodes.is_empty());
    assert!(
        caves.topology.nodes.iter().any(|n| n.has_tag("Nightmare")),
        "expected Caves topology to contain Ruins Nightmare-tagged nodes"
    );
    assert!(
        master.map.get_island_at_point(master.spawn_pos.x, master.spawn_pos.z) != 0x7FFF,
        "expected Wilson spawn on a navigable Overworld island"
    );
    println!(
        "Live saves parsed: Overworld {}x{} ({} ents, {} roads, {} nodes, cropped={}); Caves {}x{} ({} ents, {} nodes)",
        master.map.width,
        master.map.height,
        master.entities.len(),
        master.roads.polylines.len(),
        master.topology.nodes.len(),
        master_cropped.entities.len(),
        caves.map.width,
        caves.map.height,
        caves.entities.len(),
        caves.topology.nodes.len()
    );

    // Verify unified WorldSource::DstSave entry point + collision walls + tile checksum.
    let loaded = load_world(&WorldSource::DstSave {
        snapshot_path: master_path,
        user_session_path: Some(player_path),
        shard: ShardKind::Surface,
    })
    .unwrap();
    assert_eq!(loaded.shard, ShardKind::Surface);
    assert_eq!(loaded.map.width, 426);
    assert_ne!(loaded.map.tile_checksum(), 0);
    let lg = loaded.map.tile_groups.land_tile_group().unwrap();
    let walls = loaded
        .map
        .build_tile_collision_walls(lg, false, lg, true, 0.25, 64.0);
    assert!(walls.len() > 500, "expected real Overworld coast wall segments, got {}", walls.len());
}

fn resolve_dst_mcp_root_from(root: &std::path::Path) -> PathBuf {
    if let Some(enclosing) = root.parent().and_then(|p| p.parent()) {
        if enclosing.join("mod/scripts/dst_mcp").is_dir() {
            return enclosing.to_path_buf();
        }
    }
    root.parent().unwrap().join("dst-mcp")
}

fn dst_mcp_root() -> PathBuf {
    resolve_dst_mcp_root_from(&repo_root())
}

#[test]
fn test_resolve_dst_mcp_root_handles_colocated_and_standalone_with_grandparent_dot_local() {
    struct TempGuard(PathBuf);
    impl Drop for TempGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let base = std::env::temp_dir().join(format!(
        "dst-world-root-resolve-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&base).unwrap();
    let _guard = TempGuard(base.clone());
    let home = base.join("home");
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

#[test]
fn test_sibling_map_dataset_npz_when_present() {
    let base = dst_mcp_root().join(".local/map_dataset");
    let surf_path = base.join("surface/map_00000.npz");
    let cave_path = base.join("caves/map_00000.npz");
    if !surf_path.is_file() || !cave_path.is_file() {
        skip_or_fail_live("sibling map_dataset .npz test (surface/caves files not present)");
        return;
    }

    let surf = NpzMapData::load(&surf_path).unwrap();
    assert_eq!(surf.shard, ShardKind::Surface);
    assert_eq!(surf.taxonomy_hash, TAXONOMY_HASH);
    assert_eq!((surf.width, surf.height), (425, 425));
    assert_eq!(surf.biomes.len(), 17);
    assert!(!surf.poi_coords.is_empty());
    assert!(!surf.spawn_tiles.is_empty());

    let surf_world = surf.hydrate(42);
    assert_eq!(surf_world.shard, ShardKind::Surface);
    assert_eq!(surf_world.entities.len(), surf.poi_coords.len() + surf.spawn_tiles.len());
    assert!(surf_world.map.is_passable_at_point(
        surf_world.spawn_pos.x,
        0.0,
        surf_world.spawn_pos.z,
        false
    ));

    let cave = NpzMapData::load(&cave_path).unwrap();
    assert_eq!(cave.shard, ShardKind::Caves);
    assert_eq!(cave.biomes.len(), 18);
    let cave_world = load_world(&WorldSource::MapDatasetNpz {
        npz_path: cave_path,
        seed: 7,
    })
    .unwrap();
    assert_eq!(cave_world.shard, ShardKind::Caves);
    assert_eq!(cave_world.lights.ambient_luminance(), 0.0);
}

#[test]
fn test_sibling_combat_arenas_dstca001_when_present() {
    let val_path = dst_mcp_root().join(".local/combat_arenas/val.bin");
    if !val_path.is_file() {
        skip_or_fail_live("sibling DSTCA001 test (combat_arenas/val.bin not present)");
        return;
    }

    let bank = CombatArenaBank::open(&val_path).unwrap();
    assert_eq!(bank.arenas.len(), 673);
    assert_eq!(bank.obstacles.len(), 16_500);
    assert_eq!(bank.lights.len(), 4_327);
    assert_eq!(bank.webs.len(), 508);
    assert_eq!(bank.spawns.len(), 10_751);

    // Hydrate every single arena in val.bin to verify zero panics / invalid slices across all 673 arenas!
    for idx in 0..bank.arenas.len() {
        let w = bank.hydrate_arena(idx, idx as u64).unwrap();
        assert!(w.map.subtile_override.is_some());
    }

    let world = load_world(&WorldSource::CombatArenaBin {
        bin_path: val_path,
        arena_index: 0,
        scenario_id: "bench_open_field".to_string(),
        seed: 123,
    })
    .unwrap();
    assert!(world.map.subtile_override.is_some());
    assert!(world.map.is_passable_at_point(
        world.spawn_pos.x,
        0.0,
        world.spawn_pos.z,
        false
    ));
}

// =========================================================================
// 9. Round 1 Codex Regression Tests (F-016, F-031..F-036, F-038)
// =========================================================================

#[test]
fn test_f016_f031_save_clock_validation_and_dimension_guards() {
    // F-031: oversized dimensions or missing map.tiles rejected BEFORE allocating huge grids.
    let huge_lua = br#"
        local tablefunctions = {}
        tablefunctions["map_fn"] = function()
            return { prefab="forest", width=999999, height=999999 }
        end
        return {}
    "#;
    assert!(parse_dst_save_bytes(huge_lua, None, None, PopulationMode::FullWorld).is_err());

    let missing_tiles_lua = br#"
        local tablefunctions = {}
        tablefunctions["map_fn"] = function()
            return { prefab="forest", width=64, height=64 }
        end
        return {}
    "#;
    assert!(parse_dst_save_bytes(missing_tiles_lua, None, None, PopulationMode::FullWorld).is_err());

    // F-016: night winter snapshot preserves clock, segs, fullmoon, season, weather, and dark ambient.
    let grid = vec![world_tiles::GRASS; 16];
    let tiles_b64 = save_codec::encode_vrsn_u16_grid(&grid);
    let night_save = format!(
        r#"
        local tablefunctions = {{}}
        tablefunctions["map_fn"] = function()
            return {{ prefab="forest", width=4, height=4, tiles="{tiles_b64}" }}
        end
        tablefunctions["world_network_fn"] = function()
            return {{ persistdata={{
                clock={{ cycles=12, phase="night", totaltimeinphase=180, remainingtimeinphase=95.5, mooomphasecycle=3, segs={{ day=5, dusk=5, night=6 }} }},
                seasons={{ season="winter", elapseddaysinseason=7, remainingdaysinseason=8 }},
                weather={{ moisture=42.5, wetness=10.0, preciptype="snow", temperature=-8.5, snowlevel=0.75 }}
            }} }}
        end
        return {{}}
        "#
    );
    let parsed = parse_dst_save_bytes(
        night_save.as_bytes(),
        None,
        Some(ShardKind::Surface),
        PopulationMode::FullWorld,
    )
    .unwrap();
    let loaded = parsed.into_loaded_world();
    let clk = loaded.clock.as_ref().expect("clock preserved on LoadedWorld");
    assert_eq!(clk.cycles, 12);
    assert_eq!(clk.phase, "night");
    assert!(clk.is_night() && !clk.is_fullmoon);
    assert_eq!((clk.segs_day, clk.segs_dusk, clk.segs_night), (5, 5, 6));
    assert_eq!(clk.season, "winter");
    assert_eq!(clk.precip_type, "snow");
    assert!((clk.moisture - 42.5).abs() < 1e-4);
    assert_eq!(clk.temperature, Some(-8.5));
    assert_eq!(loaded.lights.get_ambient_colour(), [0.0, 0.0, 0.0]);

    // Valid 0.0° freezing winter temperature must be preserved as Some(0.0), distinct from None.
    let zero_temp_save = night_save.replace("temperature=-8.5", "temperature=0.0");
    let zero_parsed = parse_dst_save_bytes(
        zero_temp_save.as_bytes(),
        None,
        Some(ShardKind::Surface),
        PopulationMode::FullWorld,
    )
    .unwrap();
    assert_eq!(zero_parsed.clock.temperature, Some(0.0));
    let no_temp_save = night_save.replace("temperature=-8.5, ", "");
    let no_temp_parsed = parse_dst_save_bytes(
        no_temp_save.as_bytes(),
        None,
        Some(ShardKind::Surface),
        PopulationMode::FullWorld,
    )
    .unwrap();
    assert_eq!(no_temp_parsed.clock.temperature, None);

    // Unsupported phase rejected explicitly.
    let bad_phase = night_save.replace(r#"phase="night""#, r#"phase="eclipse_invalid""#);
    assert!(parse_dst_save_bytes(bad_phase.as_bytes(), None, None, PopulationMode::FullWorld).is_err());
}

#[test]
fn test_f032_save_codec_bounded_decompression() {
    let payload = vec![b'A'; 4096];
    let klei = save_codec::encode_klei_zlib(&payload).unwrap();
    // Bounded limit smaller than declared raw_len rejected before allocation.
    assert!(dst_world::decode_klei_zlib_bounded(&klei, 1024).is_err());
    // Tampered header declaring smaller raw_len than actual zlib output rejected during streaming read.
    let mut tampered = klei.clone();
    tampered[8..12].copy_from_slice(&100u32.to_le_bytes());
    assert!(save_codec::decode_klei_zlib(&tampered).is_err());
    // Exact limit succeeds.
    assert_eq!(dst_world::decode_klei_zlib_bounded(&klei, 4096).unwrap().len(), 4096);
}

#[test]
fn test_f033_npz_rejects_truncated_biomes_and_pois() {
    use std::io::Write;
    let tmp = std::env::temp_dir().join("dst_world_f033_truncated.npz");
    let make_npy = |descr: &str, shape: &str, payload: &[u8]| -> Vec<u8> {
        let mut hdr = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
        while (10 + hdr.len() + 1) % 16 != 0 {
            hdr.push(' ');
        }
        hdr.push('\n');
        let mut out = Vec::new();
        out.extend_from_slice(b"\x93NUMPY\x01\x00");
        out.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
        out.extend_from_slice(hdr.as_bytes());
        out.extend_from_slice(payload);
        out
    };
    let file = std::fs::File::create(&tmp).unwrap();
    let mut zw = zip::ZipWriter::new(file);
    let opts = zip::write::SimpleFileOptions::default();
    let write_entry = |zw: &mut zip::ZipWriter<std::fs::File>, name: &str, bytes: &[u8]| {
        zw.start_file(name, opts).unwrap();
        zw.write_all(bytes).unwrap();
    };
    write_entry(&mut zw, "shard.npy", &make_npy("|S7", "()", b"surface"));
    write_entry(
        &mut zw,
        "taxonomy_hash.npy",
        &make_npy("|S16", "()", TAXONOMY_HASH.as_bytes()),
    );
    write_entry(&mut zw, "width.npy", &make_npy("<i4", "()", &4i32.to_le_bytes()));
    write_entry(&mut zw, "height.npy", &make_npy("<i4", "()", &4i32.to_le_bytes()));
    write_entry(&mut zw, "tiles.npy", &make_npy("<u2", "(4, 4)", &[0u8; 32]));
    write_entry(&mut zw, "roads_packed.npy", &make_npy("|u1", "(2,)", &[0u8; 2]));
    // Deliberately truncated biomes_packed (claims shape (17, 2) = 34 bytes, supplies only 5 bytes!).
    write_entry(&mut zw, "biomes_packed.npy", &make_npy("|u1", "(17, 2)", &[0u8; 5]));
    write_entry(&mut zw, "poi_coords.npy", &make_npy("<i2", "(1, 3)", &[0u8; 6]));
    write_entry(&mut zw, "spawn_tiles.npy", &make_npy("<i2", "(1, 2)", &[0u8; 4]));
    zw.finish().unwrap();

    let err = NpzMapData::load(&tmp);
    let _ = std::fs::remove_file(&tmp);
    assert!(err.is_err(), "truncated biomes_packed must return Err, not panic");
}

#[test]
fn test_f034_f038_road_corridor_budget_and_authoritative_subtile_mask() {
    // F-034: huge/non-finite road coordinates rejected by try_load_polylines and budget overflow
    // returns Err atomically without truncating an existing valid spatial grid.
    let mut roads = RoadManager::new();
    roads
        .try_load_polylines(&[RoadPolyline {
            weight: 3,
            control_points: vec![(-2000.0, -2000.0), (2000.0, 2000.0)],
        }])
        .unwrap();
    assert!(roads.is_on_spline_road(0.0, 0.0));
    assert!(!roads.is_on_spline_road(0.0, 50.0));

    // Non-finite and out-of-range coordinates must return Err and leave existing road intact!
    assert!(roads
        .try_load_polylines(&[RoadPolyline {
            weight: 3,
            control_points: vec![(f32::NAN, 0.0), (10.0, 0.0)],
        }])
        .is_err());
    assert!(roads
        .try_load_polylines(&[RoadPolyline {
            weight: 3,
            control_points: vec![(1e9, 1e9), (0.0, 0.0)],
        }])
        .is_err());
    // Oversized grid-insertion budget must fail loudly instead of silently truncating later roads.
    let mut huge_roads = Vec::new();
    for i in 0..300 {
        let z = (i as f32) * 8.0 - 1200.0;
        huge_roads.push(RoadPolyline {
            weight: 3,
            control_points: vec![(-3000.0, z), (3000.0, z)],
        });
    }
    assert!(
        roads.try_load_polylines(&huge_roads).is_err(),
        "F-034: road grid budget exhaustion must return Err instead of silently truncating"
    );
    assert!(
        roads.is_on_spline_road(0.0, 0.0),
        "F-034: failed try_load_polylines must leave previous valid index intact"
    );

    // F-057 & F-058: WorldMap::try_set_size & ArenaJsonSpec reject oversized dimensions cleanly.
    let mut m_resize = WorldMap::try_new(16, 16, world_tiles::GRASS).unwrap();
    assert!(m_resize.try_set_size(0, 16).is_err());
    assert!(m_resize.try_set_size(2048, 1).is_err());
    assert!(m_resize.try_set_size(1025, 1025).is_err());
    assert_eq!(m_resize.get_size(), (16, 16), "F-057: rejected try_set_size must leave map unchanged");
    m_resize.try_set_size(24, 20).unwrap();
    assert_eq!(m_resize.get_size(), (24, 20));

    let bad_arena_json = r#"{ "schema": "dst_arena_v1", "width": 1025, "height": 1025 }"#;
    assert!(
        ArenaJsonSpec::from_json_str(bad_arena_json).is_err(),
        "F-058: 1025x1025 arena JSON must return Err, never panic"
    );
    let mut manual_bad = ArenaJsonSpec::from_json_str(
        r#"{ "schema": "dst_arena_v1", "width": 16, "height": 16 }"#,
    )
    .unwrap();
    manual_bad.width = 2000;
    manual_bad.height = 1;
    assert!(
        manual_bad.hydrate().is_err(),
        "F-058: ArenaJsonSpec::hydrate must return Err on per-axis overflow"
    );

    // F-038: subtile road mask is authoritative within its coverage — unmarked subtile cell inside
    // a coarse WORLD_TILES::ROAD tile must return false!
    let mut map = WorldMap::new(16, 16, world_tiles::ROAD);
    let mut passable_grid = [u64::MAX; 64];
    let mut road_grid = [0u64; 64];
    // Mark ONLY cell (32, 32) => world x in [0, 1), z in [0, 1) as road.
    road_grid[32] = 1u64 << 32;
    passable_grid[0] = u64::MAX;
    map.subtile_override = Some(dst_world::SubtileArenaMask {
        origin_x: -32.0,
        origin_z: -32.0,
        grid_res: 1.0,
        dim: 64,
        passable_grid,
        road_grid,
        web_grid: [0u64; 64],
    });
    let rm = RoadManager::new();
    assert!(rm.is_on_road(&map, 0.5, 0.5), "marked subtile cell must be on road");
    assert!(
        !rm.is_on_road(&map, 1.5, 0.5),
        "adjacent unmarked subtile cell sharing coarse ROAD tile must NOT fall through to coarse ROAD"
    );
}

#[test]
fn test_f035_tile_group_parent_cycles_and_deep_chain_safe() {
    let mut mgr = TileGroupManager::empty();
    // Forward parent reference rejected by try_add_tile_group and stripped by add_tile_group.
    assert!(mgr.try_add_tile_group(Some(99)).is_err());
    let g0 = mgr.add_tile_group(Some(1)); // forward ref to 1 -> stripped to None
    let g1 = mgr.add_tile_group(Some(g0));
    // Must not infinitely recurse / stack overflow for absent tile.
    assert!(!mgr.contains(g1, 999));
    mgr.add_valid_tile(g0, 42);
    assert!(mgr.contains(g1, 42));

    // Deep chain (512 levels) works iteratively without stack overflow.
    let mut cur = g0;
    for _ in 0..512 {
        cur = mgr.add_tile_group(Some(cur));
    }
    assert!(mgr.contains(cur, 42));
    assert!(!mgr.contains(cur, 999));
}

#[test]
fn test_f036_pathfinder_avoids_wide_creep_in_direct_and_smoothed_paths() {
    let map = WorldMap::new(32, 32, world_tiles::GRASS);
    let mut creep = GroundCreep::new(32, 32);
    // Place a wide spider web band centered at (0, 0) radius 5.5u directly between (-10, 0) and (+10, 0).
    creep.upsert_circle(CreepCircle {
        guid: Guid(500),
        x: 0.0,
        z: 0.0,
        radius: 5.5,
        spawner_guid: None,
    });
    let mut pf = Pathfinder::new(32, 32);
    let start = Vec3::new(-10.0, 0.0, 0.0);
    let goal = Vec3::new(10.0, 0.0, 0.0);

    // Default caps (ignore_creep = false): must detour AROUND the web instead of cutting straight through!
    let h_avoid = pf.submit_search(&map, &creep, start, goal, PathCaps::default());
    assert_eq!(pf.status(h_avoid), STATUS_FOUNDPATH);
    let path_avoid = pf.result(h_avoid).unwrap();
    assert!(
        path_avoid.len() > 2,
        "must detour around wide creep instead of taking direct 2-point straight shortcut: {path_avoid:?}"
    );
    let max_abs_z = path_avoid.iter().map(|p| p.z.abs()).fold(0.0f32, f32::max);
    assert!(
        max_abs_z > 4.5,
        "smoothed detour must skirt outside creep circle (max |z|={max_abs_z:.2})"
    );

    // With ignore_creep = true: direct 2-point straight shortcut is allowed!
    let h_ignore = pf.submit_search(
        &map,
        &creep,
        start,
        goal,
        PathCaps {
            ignore_creep: true,
            ..PathCaps::default()
        },
    );
    assert_eq!(pf.status(h_ignore), STATUS_FOUNDPATH);
    assert_eq!(pf.result(h_ignore).unwrap().len(), 2);
}

#[test]
fn test_f002_map_explorer_reveal_area_handles_nonfinite_and_extreme_coords_without_overflow() {
    let map = WorldMap::new(32, 32, world_tiles::GRASS);
    let mut explorer = MapExplorer::new(32, 32);

    for pos in [
        Vec3::new(f32::NAN, 0.0, 0.0),
        Vec3::new(0.0, 0.0, f32::NAN),
        Vec3::new(f32::INFINITY, 0.0, 0.0),
        Vec3::new(f32::NEG_INFINITY, 0.0, 0.0),
        Vec3::new(1e30, 0.0, -1e30),
        Vec3::new(f32::MAX, 0.0, f32::MIN),
        Vec3::new(1000.0, 0.0, 1000.0),
    ] {
        explorer.reveal_area(&map, pos, 30.0);
    }
    assert_eq!(
        explorer.get_seeable_tile_count(),
        0,
        "out-of-bounds/non-finite reveal_area calls must neither panic nor reveal tiles"
    );

    // Extreme radius at valid center must clamp cleanly to the full 32x32 grid without overflow.
    explorer.reveal_area(&map, Vec3::ZERO, 1e30);
    assert_eq!(explorer.get_seeable_tile_count(), 32 * 32);
}

#[test]
fn test_f007_user_session_strict_map_explorer_tail_rejects_truncation_and_trailing_bytes() {
    let lua_src = r#"return {x=0,z=0,prefab="wilson"}"#;
    let fake_rle = vec![0x03, 0x02, 0xFF, 0x00, 0x01, 0x02, 0x03, 0x04];
    let klei_blob = save_codec::encode_klei_zlib(&fake_rle).unwrap();
    let sid1 = b"0790DA0FE5A8ADAD";

    let mut base_tail = Vec::new();
    base_tail.extend_from_slice(&[0x01, 0x00, sid1.len() as u8]);
    base_tail.extend_from_slice(sid1);
    base_tail.extend_from_slice(&(klei_blob.len() as u32).to_be_bytes());
    base_tail.extend_from_slice(&klei_blob);

    // Valid single-record baseline succeeds cleanly.
    let enc_ok = save_codec::encode_user_session(lua_src, Some(&base_tail)).unwrap();
    let det_ok = save_codec::decode_user_session_detailed(&enc_ok).unwrap();
    assert_eq!(det_ok.recorded_maps.len(), 1);

    // 1. Valid record 0 followed by truncated record 1 session-ID header.
    let mut trunc_sid = base_tail.clone();
    trunc_sid.extend_from_slice(&[16u8, b'A', b'B', b'C']);
    let enc_trunc_sid = save_codec::encode_user_session(lua_src, Some(&trunc_sid)).unwrap();
    let err = save_codec::decode_user_session_detailed(&enc_trunc_sid).unwrap_err();
    assert!(
        matches!(err, dst_world::WorldError::InvalidUserSession(ref m) if m.contains("truncated MapExplorer record 1 header")),
        "expected truncated record 1 header error, got: {err:?}"
    );

    // 2. Valid record 0 followed by truncated record 1 payload bytes.
    let mut trunc_payload = base_tail.clone();
    trunc_payload.push(4);
    trunc_payload.extend_from_slice(b"SID2");
    trunc_payload.extend_from_slice(&50u32.to_be_bytes());
    trunc_payload.extend_from_slice(&[1, 2, 3, 4]);
    let enc_trunc_payload =
        save_codec::encode_user_session(lua_src, Some(&trunc_payload)).unwrap();
    let err = save_codec::decode_user_session_detailed(&enc_trunc_payload).unwrap_err();
    assert!(
        matches!(err, dst_world::WorldError::InvalidUserSession(ref m) if m.contains("truncated MapExplorer record 1") && m.contains("payload")),
        "expected truncated record 1 payload error, got: {err:?}"
    );

    // 3. Valid record 0 followed by unexpected trailing bytes (zero sid_len or garbage).
    for trailing in [&[0x00u8][..], &[0xFF, 0xFE][..]] {
        let mut with_trailing = base_tail.clone();
        with_trailing.extend_from_slice(trailing);
        let enc_tr = save_codec::encode_user_session(lua_src, Some(&with_trailing)).unwrap();
        let err = save_codec::decode_user_session_detailed(&enc_tr).unwrap_err();
        assert!(
            matches!(err, dst_world::WorldError::InvalidUserSession(_)),
            "expected InvalidUserSession for trailing {trailing:02x?}, got: {err:?}"
        );
    }

    // 4. F-007 (R2): Outer declared payload_len incremented with junk appended INSIDE the record
    // beyond inner `header_size + comp_len` MUST be rejected!
    {
        let mut padded_blob = klei_blob.clone();
        padded_blob.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
        let mut inner_junk_tail = Vec::new();
        inner_junk_tail.extend_from_slice(&[0x01, 0x00, sid1.len() as u8]);
        inner_junk_tail.extend_from_slice(sid1);
        inner_junk_tail.extend_from_slice(&(padded_blob.len() as u32).to_be_bytes());
        inner_junk_tail.extend_from_slice(&padded_blob);
        let enc_inner_junk =
            save_codec::encode_user_session(lua_src, Some(&inner_junk_tail)).unwrap();
        let err = save_codec::decode_user_session_detailed(&enc_inner_junk).unwrap_err();
        assert!(
            matches!(err, dst_world::WorldError::InvalidUserSession(ref m) if m.contains("unconsumed trailing byte")),
            "F-007: expected unconsumed interior trailing byte rejection, got: {err:?}"
        );
    }

    // 5. F-007 (R2): Incrementing BOTH outer payload_len AND inner comp_len with junk appended
    // after the zlib stream MUST ALSO be rejected via `total_in != comp_len`!
    {
        let mut inflated_comp_blob = klei_blob.clone();
        let old_comp = u32::from_le_bytes(inflated_comp_blob[12..16].try_into().unwrap());
        let new_comp = old_comp + 4;
        inflated_comp_blob[12..16].copy_from_slice(&new_comp.to_le_bytes());
        inflated_comp_blob.extend_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);
        let mut inner_comp_tail = Vec::new();
        inner_comp_tail.extend_from_slice(&[0x01, 0x00, sid1.len() as u8]);
        inner_comp_tail.extend_from_slice(sid1);
        inner_comp_tail.extend_from_slice(&(inflated_comp_blob.len() as u32).to_be_bytes());
        inner_comp_tail.extend_from_slice(&inflated_comp_blob);
        let enc_comp_junk =
            save_codec::encode_user_session(lua_src, Some(&inner_comp_tail)).unwrap();
        let err = save_codec::decode_user_session_detailed(&enc_comp_junk).unwrap_err();
        assert!(
            matches!(err, dst_world::WorldError::InvalidUserSession(ref m) if m.contains("unconsumed compressed byte")),
            "F-007: expected unconsumed compressed byte rejection, got: {err:?}"
        );
    }
}

#[test]
fn test_f017_shared_f64_tile_boundary_agreement_on_even_and_odd_maps() {
    // Verify adjacent representable f32 values around internal and outer boundaries on BOTH
    // even (426x426) and odd (425x425) DST maps agree across point_to_tile_xy,
    // point_to_tile_xy_checked, reveal_area, and is_point_seeable!
    for dim in [426u32, 425u32] {
        let map = WorldMap::new(dim, dim, world_tiles::GRASS);
        // Exact outer boundaries:
        //   min_x where tx == 0:   (-dim/2 - 0.5) * 4.0  (= -854.0 for 426, -852.0 for 425)
        //   max_x where tx == dim: (+dim/2 - 0.5) * 4.0  (= +850.0 for 426, +848.0 for 425)
        let min_edge = -((dim as f32) * 0.5 + 0.5) * 4.0;
        let max_edge = ((dim as f32) * 0.5 - 0.5) * 4.0;
        let internal_edges = [min_edge, min_edge + 4.0, -2.0f32, 2.0f32, max_edge - 4.0, max_edge];

        for &edge in &internal_edges {
            let bits = edge.to_bits();
            let prev_f32 = if edge >= 0.0 {
                f32::from_bits(bits.saturating_sub(1))
            } else {
                f32::from_bits(bits + 1)
            };
            let next_f32 = if edge >= 0.0 {
                f32::from_bits(bits + 1)
            } else {
                f32::from_bits(bits.saturating_sub(1))
            };
            for x in [prev_f32, edge, next_f32] {
                let checked = map.point_to_tile_xy_checked(x, 0.0);
                let (raw_tx, raw_ty) = map.point_to_tile_xy(x, 0.0);
                let mut explorer = MapExplorer::new(dim, dim);
                explorer.reveal_area(&map, Vec3::new(x, 0.0, 0.0), 4.0);

                match checked {
                    Some((cx, cy)) => {
                        assert_eq!(
                            (raw_tx, raw_ty),
                            (cx as i32, cy as i32),
                            "F-017 dim={dim} x={x:?}: point_to_tile_xy disagreed with checked"
                        );
                        assert!(
                            explorer.is_point_seeable(&map, Vec3::new(x, 0.0, 0.0)),
                            "F-017 dim={dim} x={x:?} (tile {cx},{cy}): accepted position must be seeable after reveal_area"
                        );
                        assert!(explorer.is_tile_visited(cx as i32, cy as i32));
                    }
                    None => {
                        assert!(
                            raw_tx < 0 || raw_tx >= dim as i32,
                            "F-017 dim={dim} x={x:?}: out-of-bounds checked must match out-of-bounds raw_tx={raw_tx}"
                        );
                        assert!(
                            !explorer.is_point_seeable(&map, Vec3::new(x, 0.0, 0.0)),
                            "F-017 dim={dim} x={x:?}: out-of-bounds point must not be seeable"
                        );
                    }
                }
            }
        }
    }

    // Explicit Round 2 F-017 reproducer: 426-wide map at x = 849.99994f32 (one ULP below 850.0)!
    let map426 = WorldMap::new(426, 426, world_tiles::GRASS);
    let x_edge = f32::from_bits(850.0f32.to_bits() - 1);
    assert!((x_edge - 849.99994f32).abs() < 1e-6);
    assert_eq!(map426.point_to_tile_xy_checked(x_edge, 0.0), Some((425, 213)));
    assert_eq!(map426.point_to_tile_xy(x_edge, 0.0), (425, 213));
    let mut exp426 = MapExplorer::new(426, 426);
    exp426.reveal_area(&map426, Vec3::new(x_edge, 0.0, 0.0), 4.0);
    assert!(exp426.is_point_seeable(&map426, Vec3::new(x_edge, 0.0, 0.0)));
    assert_eq!(map426.point_to_tile_xy_checked(850.0, 0.0), None);
    assert_eq!(map426.point_to_tile_xy(850.0, 0.0), (426, 213));
}

#[test]
fn test_f008_world_source_sanitized_desc_never_exposes_paths_or_account_ids() {
    let sources = [
        WorldSource::DstSave {
            snapshot_path: PathBuf::from("/private/secret_user/Master/0000000012"),
            user_session_path: Some(PathBuf::from("/private/secret_user/KU_12345abc/0000000012")),
            shard: ShardKind::Surface,
        },
        WorldSource::MapDatasetNpz {
            npz_path: PathBuf::from("/private/secret_user/map_00000.npz"),
            seed: 7,
        },
        WorldSource::CombatArenaBin {
            bin_path: PathBuf::from("/private/secret_user/arenas.bin"),
            arena_index: 2,
            scenario_id: "spider_1v1".to_owned(),
            seed: 9,
        },
        WorldSource::ArenaJson {
            json_path: PathBuf::from("/private/secret_user/arena.json"),
        },
    ];
    for src in &sources {
        let desc = src.sanitized_desc();
        for forbidden in ["secret_user", "KU_12345abc", "/private", "0000000012", ".npz", ".bin", ".json"] {
            assert!(
                !desc.contains(forbidden),
                "sanitized_desc leaked {forbidden:?} in {desc:?}"
            );
        }
    }
    assert_eq!(
        sources[0].sanitized_desc(),
        "dst_save(shard=surface,has_player_session=true)"
    );
}

#[test]
fn test_f027_map_explorer_cumulative_decompression_budget_enforced() {
    let lua_src = r#"return { prefab="wilson", x=0, y=0, z=0 }"#;
    // Each valid Klei-zlib record inflates to 20 MiB (well under the 64 MiB single-record cap).
    // 3 records = 60 MiB <= 64 MiB (allowed); 4 records = 80 MiB > 64 MiB (MUST fail fast!).
    let chunk_20_mib = vec![0u8; 20 * 1024 * 1024];
    let blob_20_mib = save_codec::encode_klei_zlib(&chunk_20_mib).unwrap();
    assert!(
        blob_20_mib.len() < 128 * 1024,
        "20 MiB zero payload should compress tightly, got {}B",
        blob_20_mib.len()
    );

    let build_tail = |count: usize| -> Vec<u8> {
        let mut tail = vec![0x01, 0x00];
        for i in 0..count {
            let sid = format!("SID_{i:02}");
            tail.push(sid.len() as u8);
            tail.extend_from_slice(sid.as_bytes());
            tail.extend_from_slice(&(blob_20_mib.len() as u32).to_be_bytes());
            tail.extend_from_slice(&blob_20_mib);
        }
        tail
    };

    let enc_ok = save_codec::encode_user_session(lua_src, Some(&build_tail(3))).unwrap();
    let dec_ok = save_codec::decode_user_session_detailed(&enc_ok).unwrap();
    assert_eq!(dec_ok.recorded_maps.len(), 3);
    assert_eq!(
        dec_ok
            .recorded_maps
            .iter()
            .map(|m| m.inflated_payload.as_ref().map_or(0, Vec::len))
            .sum::<usize>(),
        60 * 1024 * 1024
    );

    let enc_over = save_codec::encode_user_session(lua_src, Some(&build_tail(4))).unwrap();
    let err = save_codec::decode_user_session_detailed(&enc_over).unwrap_err();
    assert!(
        matches!(err, dst_world::WorldError::InvalidUserSession(ref m) if m.contains("MapExplorer record 3") && (m.contains("limit") || m.contains("budget"))),
        "F-027: expected cumulative 64 MiB session budget rejection on record 3, got: {err:?}"
    );
}

#[test]
fn player_capsule_clears_perimeter_and_blocked_cell_corners() {
    let mut bank = CombatArenaBank::from_bytes(&synthetic_dstca001()).unwrap();
    let anchor = bank.spawns[0];
    bank.spawns = [(-31.9, 0.0), (-0.1, 0.5), (-0.3, -0.3), (-0.4, -0.4)]
        .into_iter()
        .map(|(x, z)| dst_world::SpawnRec { x, z, ..anchor })
        .collect();
    let rec = &mut bank.arenas[0];
    rec.spawn_cnt = bank.spawns.len() as u32;
    rec.passable_grid[32] &= !(1 << 32);
    assert_eq!(bank.player_spawn(&bank.arenas[0]).unwrap().x, -0.4);
    bank.spawns[0].x = -31.5;
    assert_eq!(bank.player_spawn(&bank.arenas[0]).unwrap().x, -31.5);
}

#[test]
fn local_player_anchors() {
    let Some(root) = std::env::var_os("DST_ARENA_DIR") else {
        return;
    };
    for (file, count) in [("val.bin", 673), ("train.bin", 3206)] {
        let bank = CombatArenaBank::open(&std::path::Path::new(&root).join(file)).unwrap();
        assert_eq!(bank.arenas.len(), count);
        let failed: Vec<_> = bank
            .arenas
            .iter()
            .filter(|r| bank.player_spawn(r).is_err())
            .map(|r| r.id)
            .collect();
        assert!(failed.is_empty(), "{file}: {failed:?}");
        eprintln!("{file}: {count} clear spawns");
    }
}

#[test]
fn test_phase4_save_retains_data_lua_scenario_and_roi_dependency_closure() {
    let tiles_b64 = save_codec::encode_vrsn_u16_grid(&[world_tiles::GRASS; 16]);
    let td_b64 = save_codec::encode_vrsn_u16_grid(&[0u16; 16]);
    let nav_b64 = save_codec::encode_vrsn_u16_grid(&[0u16; 16]);
    let nid_b64 = save_codec::encode_vrsn_u16_grid(&[1u16; 16]);
    let creep_b64 = save_codec::encode_ground_creep_raw(&[0u16; 16]);

    // Entity 1001 (pigman at origin, inside ROI) references out-of-ROI home 2002 (pighouse at x=120),
    // which in turn references out-of-ROI chest 3003 (at x=140). Unrelated tree 4004 (at x=150)
    // must NOT be pulled into the ROI closure!
    let save_lua = format!(
        r#"local savedata = {{}}
local tablefunctions = {{}}
tablefunctions["meta_fn"] = function()
return {{build_version="768999",level_id="SURVIVAL_TOGETHER",seed=777,session_identifier="PHASE4CLOSURE"}}
end
savedata["meta"] = tablefunctions["meta_fn"]()
tablefunctions["map_fn"] = function()
return {{
  tiles="{tiles_b64}",
  tiledata="{td_b64}",
  nav="{nav_b64}",
  nodeidtilemap="{nid_b64}",
  width=4,
  height=4,
  has_ocean=true,
  topology={{ids={{"Start"}},nodes={{{{x=0,y=0,cent={{0,0}},poly={{{{-8,-8}},{{8,-8}},{{8,8}},{{-8,8}}}},tags={{}}}}}},edges={{}}}},
  persistdata={{groundcreep="{creep_b64}"}},
  roads={{}},
  prefab="forest"
}}
end
savedata["map"] = tablefunctions["map_fn"]()
tablefunctions["ents_multiplayer_portal_fn"] = function()
return {{{{id=100,x=0,z=0}}}}
end
tablefunctions["ents_pigman_fn"] = function()
return {{{{id=1001,x=2,z=0,data={{homeseeker={{home=2002}},health={{health=250}}}}}}}}
end
tablefunctions["ents_pighouse_fn"] = function()
return {{{{id=2002,x=120,z=0,scenario="chest_trap",data={{spawner={{childid=1001}},linked_stash=3003}}}}}}
end
tablefunctions["ents_treasurechest_fn"] = function()
return {{{{id=3003,x=140,z=0,data={{container={{items={{[1]={{prefab="goldnugget"}}}}}}}}}}}}
end
tablefunctions["ents_evergreen_fn"] = function()
return {{{{id=4004,x=150,z=0,data={{workable={{workleft=5}}}}}}}}
end
return savedata
"#
    );

    let env = save_codec::encode_envelope(save_lua.as_bytes()).unwrap();
    let tmp = std::env::temp_dir().join("dst_phase4_roi_closure_save");
    std::fs::write(&tmp, &env).unwrap();

    let cropped = load_dst_save(
        &tmp,
        None,
        Some(ShardKind::Surface),
        PopulationMode::RegionCropped {
            center: Vec3::ZERO,
            radius: 16.0,
        },
    )
    .unwrap();
    let _ = std::fs::remove_file(&tmp);

    let ids: Vec<u32> = cropped.entities.iter().filter_map(|e| e.id).collect();
    assert!(ids.contains(&100), "portal inside ROI must be kept");
    assert!(ids.contains(&1001), "pigman inside ROI must be kept");
    assert!(
        ids.contains(&2002),
        "out-of-ROI pighouse referenced by pigman.data must be pulled in by ROI dependency closure"
    );
    assert!(
        ids.contains(&3003),
        "transitive reference treasurechest 3003 must be pulled in by BFS closure"
    );
    assert!(
        !ids.contains(&4004),
        "unreferenced out-of-ROI evergreen 4004 must remain excluded"
    );

    let loaded = cropped.into_loaded_world();
    let house = loaded
        .entities
        .iter()
        .find(|e| e.save_id == Some(2002))
        .expect("pighouse in hydrated entities");
    assert_eq!(house.scenario.as_deref(), Some("chest_trap"));
    assert!(
        house
            .data_lua
            .as_deref()
            .unwrap_or("")
            .contains("childid=1001"),
        "pighouse data_lua must be preserved on HydratedEntity, got {:?}",
        house.data_lua
    );
}
