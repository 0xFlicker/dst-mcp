//! Deterministic `DSTRPL01` chunked zstd replay recorder/reader, legacy `dst-mcp` trace
//! importers, and automated first-divergence comparator (`ARCHITECTURE_SPEC.md` §5.7).

pub mod codec;
pub mod diff;
pub mod legacy;
pub mod reader;
pub mod types;
pub mod writer;

pub use diff::{
    compare_frames, diff_replays, match_sim_t_index, resolve_candidate_index, DiffOpts,
    DivergenceReport, MatchedEntityDrift, TickDivergence, MAX_RECORDED_DRIFT_BYTES,
    MAX_RECORDED_MATCHED_DRIFTS, MAX_REPORT_DIAGNOSTIC_BYTES,
};
pub use legacy::{
    canonical_jsonl_frame_records, import_legacy_str, resolve_jsonl_frame_tick,
    unwrap_jsonl_envelope,
};
pub use reader::ReplayReader;
pub use types::{
    entity_flags, fog_is_tile_revealed, fog_set_tile, player_flags, ArenaSubtileGrid,
    CameraKeyframe, EntitySnap, EquipSlotSnap, EventKind, FileHeader, FooterSeekEntry, HeatCell,
    InventoryItemSnap, LightSnap, MapOverlaySnap, MapPeak, PlayerSnap, RankedFrontier,
    ReplayError, ReplayEvent, ReplayFrame, ReplayMetadata, ReplayShard, ReplayStaticWorld,
    RlStepSnap, RoadPolyline, StaticLight, StaticObstacle, StaticWeb, StringTables, TerrainSegment,
    TileDelta, TopologyNodeSummary, WorldEnv, DEFAULT_LRU_CHUNKS, DEFAULT_TICK_RATE_HZ, FLAG_HAS_ARENA_GRIDS,
    FLAG_HAS_FOG, FLAG_HAS_MAP_OVERLAY, FLAG_HAS_RL_STEPS, FLAG_HAS_TILE_DELTAS,
    FLAG_LEGACY_IMPORTED, HEADER_SIZE, INDEX_ENTRY_SIZE, KEYFRAME_INTERVAL, MAX_ACTION_PROBS_TOP4,
    MAX_CHUNK_COMPRESSED_BYTES, MAX_CHUNK_DECODED_BYTES, MAX_CHUNK_DECOMPRESSED_BYTES,
    MAX_ENTITIES_PER_FRAME, MAX_EVENTS_PER_FRAME, MAX_FOG_DELTAS_PER_FRAME, MAX_INDEX_CHUNKS,
    MAX_IN_MEMORY_CHECKPOINT_BYTES, MAX_LIGHTS_PER_FRAME, MAX_META_JSON_BYTES, MAX_NESTED_COUNT,
    MAX_STATIC_COMPRESSED_BYTES, MAX_STATIC_DECOMPRESSED_BYTES, MAX_TILE_CELLS,
    MAX_TILE_DELTAS_PER_FRAME, MAX_TOTAL_FRAMES, MAX_WORLD_DIM, REPLAY_MAGIC, REPLAY_VERSION,
};
pub use writer::ReplayWriter;

#[cfg(test)]
mod tests {
    use super::*;
    use dst_core::{Guid, Vec3, TICK_DT_F64};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Instant, SystemTime, UNIX_EPOCH};

    fn tmp_path(name: &str) -> std::path::PathBuf {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "dst_replay_{name}_{}_{}_{id}.dstreplay",
            std::process::id(),
            nanos
        ))
    }

    fn make_synthetic_world(w: u16, h: u16) -> ReplayStaticWorld {
        let mut tiles = vec![6u16; (w as usize) * (h as usize)];
        for ty in 0..h {
            for tx in 0..w {
                if tx == 0 || ty == 0 || tx == w - 1 || ty == h - 1 {
                    tiles[(ty as usize) * (w as usize) + (tx as usize)] = 1; // IMPASSABLE
                } else if (tx + ty) % 11 == 0 {
                    tiles[(ty as usize) * (w as usize) + (tx as usize)] = 2; // ROAD
                }
            }
        }
        let mut init_fog = vec![0u64; ((w as usize) * (h as usize)).div_ceil(64)];
        fog_set_tile(&mut init_fog, w, h, w / 2, h / 2);
        ReplayStaticWorld {
            width: w,
            height: h,
            tile_scale: dst_core::TILE_SCALE,
            tiles,
            arena_grid: None,
            roads: vec![RoadPolyline {
                weight: 3,
                points: vec![[-20.0, -20.0], [0.0, 0.0], [20.0, 10.0]],
            }],
            topology: vec![TopologyNodeSummary {
                id: 1,
                name: "Forest:0:Clearing".to_string(),
                tags: vec!["Mist".to_string()],
                centroid: [0.0, 0.0],
                poly: vec![[-10.0, -10.0], [10.0, -10.0], [10.0, 10.0], [-10.0, 10.0]],
            }],
            initial_fog_bitset: init_fog,
            static_obstacles: vec![StaticObstacle {
                id: 9001,
                prefab: "pillar_ruins".to_string(),
                x: -6.0,
                z: 4.0,
                radius: 2.35,
                kind: 2,
                flags: 2,
            }],
            static_lights: vec![StaticLight {
                x: 0.0,
                z: 0.0,
                radius: 4.5,
                kind: 0,
                flags: 1,
            }],
            static_webs: vec![],
        }
    }

    fn make_frame(tick: u32, diverge_offset: f32) -> ReplayFrame {
        let t = (tick as f64) * TICK_DT_F64;
        let px = (tick as f32) * 0.2 + diverge_offset;
        let pz = (tick as f32 * 0.05).sin() * 4.0;
        let mut entities = vec![
            EntitySnap {
                guid: Guid(2),
                prefab: "minotaur".to_string(),
                pos: Vec3::new(12.0 - (tick as f32) * 0.03, 0.0, (tick as f32 * 0.07).cos() * 3.0),
                vel: Vec3::new(-0.9, 0.0, 0.0),
                rot_deg: (tick as f32 * 3.0) % 360.0,
                phys_radius: 1.75,
                sg_state: if tick % 60 < 15 { "leap_attack" } else { "run" }.to_string(),
                sg_elapsed: (tick % 60) as f32 * 0.0333,
                anim: if tick % 60 < 15 { "jump_atk_loop" } else { "run_loop" }.to_string(),
                anim_frame: (tick % 15) as i32,
                tags: vec!["epic".to_string(), "monster".to_string(), "hostile".to_string()],
                light_radius: 0.0,
                hp: Some(10000.0 - (tick as f32) * 2.0),
                hp_max: Some(10000.0),
                flags: entity_flags::HOSTILE | entity_flags::IS_GOAL_TARGET,
                slot: Some(0),
            },
        ];
        // Spawn a transient spider between ticks 120..260 (crossing chunk boundary 150!).
        if (120..260).contains(&tick) {
            entities.push(EntitySnap {
                guid: Guid(33),
                prefab: "spider_dropper".to_string(),
                pos: Vec3::new(3.0, 0.0, (tick as f32 - 120.0) * 0.1),
                vel: Vec3::new(0.0, 0.0, 3.0),
                rot_deg: 90.0,
                phys_radius: 0.5,
                sg_state: "taunt".to_string(),
                sg_elapsed: 0.2,
                anim: "taunt".to_string(),
                anim_frame: (tick % 10) as i32,
                tags: vec!["spider".to_string(), "hostile".to_string()],
                light_radius: 0.0,
                hp: Some(400.0),
                hp_max: Some(400.0),
                flags: entity_flags::HOSTILE,
                slot: Some(1),
            });
        }

        let mut fog_deltas = Vec::new();
        if tick.is_multiple_of(5) {
            let tx = ((tick / 5) % 64) as u16;
            let ty = ((tick / 320) % 64) as u16;
            fog_deltas.push((tx, ty));
        }

        let mut events = Vec::new();
        if tick == 149 || tick == 150 || tick == 300 {
            events.push(ReplayEvent {
                tick,
                sim_t: t,
                kind: EventKind::Hit,
                actor: Some(Guid(1)),
                target: Some(Guid(2)),
                value: 59.5,
                detail: format!("hambat hit at tick {tick}"),
            });
        }

        let map_overlay = if tick.is_multiple_of(100) {
            Some(MapOverlaySnap {
                target: "pigking".to_string(),
                peaks: vec![MapPeak { wx: 48.0, wz: -32.0, prob: 0.87 }],
                ranked_frontiers: vec![RankedFrontier {
                    wx: 16.0,
                    wz: -8.0,
                    score: 0.92,
                    expected_time: 14.5,
                }],
                heat_cells: vec![HeatCell { wx: 48.0, wz: -32.0, prob_u8: 222 }],
            })
        } else {
            None
        };

        ReplayFrame {
            tick,
            sim_t: t,
            world_env: WorldEnv {
                cycles: 1 + tick / 300,
                phase: if tick < 200 { "day" } else { "night" }.to_string(),
                seg_frac: (tick % 300) as f32 / 300.0,
                nightmare_phase: if tick >= 150 { "wild" } else { "calm" }.to_string(),
                is_full_moon: false,
                ambient_rgb: if tick < 200 { [1.0, 1.0, 1.0] } else { [0.05, 0.05, 0.08] },
                weather_moisture: 0.0,
            },
            player: Some(PlayerSnap {
                guid: Guid(1),
                prefab: "wilson".to_string(),
                pos: Vec3::new(px, 0.0, pz),
                vel: Vec3::new(6.0, 0.0, 0.0),
                rot_deg: (tick as f32) % 360.0,
                phys_radius: 0.5,
                hp: 150.0 - (tick / 50) as f32 * 5.0,
                hp_max: 150.0,
                hunger: 150.0 - (tick as f32) * 0.02,
                hunger_max: 150.0,
                sanity: 200.0 - (tick as f32) * 0.05,
                sanity_max: 200.0,
                temperature: 26.0,
                moisture: 0.0,
                in_light: true,
                light_val: 0.9,
                vis_radius: 10.0,
                sg_state: if tick % 20 < 5 { "attack" } else { "run" }.to_string(),
                sg_elapsed: (tick % 20) as f32 * 0.0333,
                anim: if tick % 20 < 5 { "atk" } else { "run_loop" }.to_string(),
                anim_frame: (tick % 12) as i32,
                flags: player_flags::MOVING,
                equip: [
                    Some(EquipSlotSnap { prefab: "hambat".to_string(), pct: 0.92 }),
                    Some(EquipSlotSnap { prefab: "footballhat".to_string(), pct: 0.85 }),
                    None,
                ],
                inventory: vec![InventoryItemSnap {
                    slot: 1,
                    prefab: "torch".to_string(),
                    count: 1,
                    pct: 0.75,
                }],
                clr_rays: vec![12.0; 16],
                tags: vec!["player".to_string(), "character".to_string()],
            }),
            entities,
            lights: vec![LightSnap {
                guid: Guid(500),
                prefab: "lantern".to_string(),
                x: 2.0,
                z: -1.5,
                radius: 5.5,
                intensity: 0.8,
                colour: [1.0, 0.9, 0.7],
            }],
            tile_deltas: if tick == 200 {
                vec![TileDelta { tx: 10, ty: 10, new_tile: 4 }]
            } else {
                vec![]
            },
            fog_deltas,
            events,
            rl_step: if tick.is_multiple_of(2) {
                Some(RlStepSnap {
                    move_dir: ((tick / 2) % 17) as u8,
                    move_dx: 1.0,
                    move_dz: 0.0,
                    verb_id: 20,
                    verb_name: "ATTACK_SLOT_0".to_string(),
                    target_guid: Some(Guid(2)),
                    obs_hash: 0xdead_beef_0000_0000 + tick as u64,
                    reward: 0.25,
                    cum_reward: (tick as f32) * 0.125,
                    action_probs_top4: vec![(20, 0.82), (0, 0.12)],
                    verb_mask: 0xFFFF,
                })
            } else {
                None
            },
            map_overlay,
        }
    }

    #[test]
    fn roundtrip_multi_chunk_exact_and_fast_seek() {
        let path = tmp_path("multichunk");
        let world = make_synthetic_world(64, 64);
        let meta = ReplayMetadata {
            label: "unit_multichunk".to_string(),
            world_source: "arena_json".to_string(),
            shard: ReplayShard::Caves,
            seed: 4242,
            rtt_mean_ms: 165.0,
            outcome: "won".to_string(),
            ..ReplayMetadata::default()
        };

        // 460 ticks spans 4 chunks: [0..149], [150..299], [300..449], [450..459].
        let total = 460u32;
        let expected: Vec<ReplayFrame> = (0..total).map(|t| make_frame(t, 0.0)).collect();

        let mut writer = ReplayWriter::create(&path, meta, world.clone()).unwrap();
        for f in &expected {
            writer.push_frame(f).unwrap();
        }
        writer.finish().unwrap();

        let mut reader = ReplayReader::open(&path).unwrap();
        assert_eq!(reader.total_ticks(), total);
        assert_eq!(reader.chunk_count(), 4);
        assert_eq!(reader.static_world(), &world);
        assert_eq!(reader.meta().seed, 4242);
        assert_eq!(reader.meta().outcome, "won");

        // Verify exact bit-for-bit frame reconstruction across every chunk boundary.
        for &t in &[0, 1, 119, 120, 149, 150, 151, 200, 259, 260, 299, 300, 449, 450, 459] {
            let got = reader.frame_at(t).unwrap();
            assert_eq!(got.as_ref(), &expected[t as usize], "frame mismatch at tick {t}");
        }

        // Verify out-of-range error.
        assert!(matches!(
            reader.frame_at(total),
            Err(ReplayError::TickOutOfRange { .. })
        ));

        // Verify events_in_range across chunk boundary (149, 150, 300).
        let evs = reader.events_in_range(149, 300).unwrap();
        assert_eq!(evs.len(), 3);
        assert_eq!(evs[0].tick, 149);
        assert_eq!(evs[1].tick, 150);
        assert_eq!(evs[2].tick, 300);

        // Verify map_overlay_at finds latest overlay at or before tick.
        let ov = reader.map_overlay_at(250, Some("pigking")).unwrap().unwrap();
        assert_eq!(ov.target, "pigking");
        assert_eq!(ov.peaks.len(), 1);
        assert!(reader.map_overlay_at(250, Some("beefalo")).unwrap().is_none());

        // Random seek latency check (cold + warm across all 4 chunks).
        let mut reader_cold = ReplayReader::open(&path).unwrap();
        let seek_ticks = [455, 10, 299, 150, 400, 0, 175, 325, 459, 149];
        let t0 = Instant::now();
        for &tk in &seek_ticks {
            let f = reader_cold.frame_at(tk).unwrap();
            assert_eq!(f.tick, tk);
        }
        let elapsed_us = t0.elapsed().as_micros();
        let avg_us = elapsed_us / (seek_ticks.len() as u128);
        // Should be well below 1 ms (1000 us) per seek even in debug builds!
        assert!(
            avg_us < 5_000,
            "random seek too slow: avg {avg_us} us/seek"
        );
        assert_eq!(reader_cold.lru_len(), 4);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn fog_reconstruction_across_multiple_chunks() {
        let path = tmp_path("fog");
        let world = make_synthetic_world(64, 64);
        let mut writer = ReplayWriter::create(&path, ReplayMetadata::default(), world).unwrap();
        for t in 0..360u32 {
            writer.push_frame(&make_frame(t, 0.0)).unwrap();
        }
        writer.finish().unwrap();

        let mut reader = ReplayReader::open(&path).unwrap();
        // Initial fog at (32, 32) is always revealed.
        let fog0 = reader.fog_at(0).unwrap();
        assert!(fog_is_tile_revealed(&fog0, 64, 64, 32, 32));
        assert!(fog_is_tile_revealed(&fog0, 64, 64, 0, 0));
        assert!(!fog_is_tile_revealed(&fog0, 64, 64, 1, 0));

        // At tick 155 (chunk 1), ticks 0,5,10,...,155 -> tx = 0..=31 at ty=0 are revealed.
        let fog155 = reader.fog_at(155).unwrap();
        assert!(fog_is_tile_revealed(&fog155, 64, 64, 32, 32));
        assert!(fog_is_tile_revealed(&fog155, 64, 64, 30, 0));
        assert!(fog_is_tile_revealed(&fog155, 64, 64, 31, 0));
        assert!(!fog_is_tile_revealed(&fog155, 64, 64, 32, 0));

        // At tick 340 (chunk 2), ty=1 starts revealing (tick 320 -> tx=0,ty=1; tick 340 -> tx=4,ty=1).
        let fog340 = reader.fog_at(340).unwrap();
        assert!(fog_is_tile_revealed(&fog340, 64, 64, 63, 0));
        assert!(fog_is_tile_revealed(&fog340, 64, 64, 4, 1));
        assert!(!fog_is_tile_revealed(&fog340, 64, 64, 5, 1));

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn diff_replays_detects_exact_first_divergence() {
        let path_a = tmp_path("diff_a");
        let path_b = tmp_path("diff_b");
        let world = make_synthetic_world(32, 32);

        let mut wa = ReplayWriter::create(&path_a, ReplayMetadata::default(), world.clone()).unwrap();
        let mut wb = ReplayWriter::create(&path_b, ReplayMetadata::default(), world).unwrap();
        for t in 0..200u32 {
            let fa = make_frame(t, 0.0);
            let mut fb = make_frame(t, if t >= 153 { 0.42 } else { 0.0 });
            if t == 160 {
                if let Some(p) = fb.player.as_mut() {
                    p.anim = "hit".to_string();
                    p.hp -= 20.0;
                }
            }
            wa.push_frame(&fa).unwrap();
            wb.push_frame(&fb).unwrap();
        }
        wa.finish().unwrap();
        wb.finish().unwrap();

        let mut ra = ReplayReader::open(&path_a).unwrap();
        let mut rb = ReplayReader::open(&path_b).unwrap();

        // Identical self-diff -> zero divergence.
        let mut ra2 = ReplayReader::open(&path_a).unwrap();
        let self_rep = diff_replays(&mut ra, &mut ra2, DiffOpts::default()).unwrap();
        assert_eq!(self_rep.first_divergence_tick, None);
        assert_eq!(self_rep.max_player_pos_err, 0.0);
        assert_eq!(self_rep.anim_mismatch_count, 0);

        // Diverged candidate -> exact tick 153 detected first!
        let rep = diff_replays(&mut ra, &mut rb, DiffOpts::default()).unwrap();
        assert_eq!(rep.first_divergence_tick, Some(153));
        assert!((rep.max_player_pos_err - 0.42).abs() < 1e-4);
        assert_eq!(rep.anim_mismatch_count, 1);
        assert_eq!(rep.hp_mismatch_count, 1);
        assert!(rep.reason.contains("tick 153"));

        let _ = std::fs::remove_file(&path_a);
        let _ = std::fs::remove_file(&path_b);
    }

    #[test]
    fn legacy_importers_combat_ag_jsonl_and_heuristic() {
        // 1. dst_combat_sim_replay JSON
        let combat_json = r#"{
            "format": "dst_combat_sim_replay",
            "schema_version": "combat_v2",
            "label": "combat_demo",
            "scenario": "caves_ruins_mix",
            "seed": 77,
            "rtt_mean_ms": 180.0,
            "outcome": "won",
            "arena": {
                "shard": "caves",
                "size_u": 64.0,
                "grid_res": 1.0,
                "origin_x": -32.0,
                "origin_z": -32.0,
                "passable_grid": ["0xffffffffffffffff"],
                "road_grid": ["0x0000000000000000"],
                "web_grid": ["0x0000000000000000"],
                "obstacles": [{"id":"0","x":-5.0,"z":3.0,"r":2.35,"kind":2,"flags":2}],
                "lights": [{"x":0.0,"z":0.0,"r":4.5,"kind":0,"flags":1}]
            },
            "frames": [
                {
                    "sim_t": 0.0, "tick": 0, "lc": "in_game",
                    "world": {"shard": "caves", "phase": "night", "nightmare_phase": "wild"},
                    "p": {"x": 1.0, "z": -2.0, "hp": 145.0, "hun": 140.0, "san": 160.0, "rot_rad": 0.5, "anim": "run_loop", "frame": 4, "hands": "hambat", "hands_pct": 0.9, "rays16": [[0.5, 1.0, 1.0, 0.0]]},
                    "action": {"move": 1, "move_dx": 1.0, "move_dz": 0.0, "verb": 20, "verb_name": "ATTACK_SLOT_0", "target_id": "201"},
                    "hit_receipts": [{"kind": "mob_hit", "target_id": "201", "dmg": 59.5, "killed": false}],
                    "mobs": [{"slot": 0, "id": "201", "prefab": "bishop_nightmare", "x": 5.0, "z": 0.0, "phys_r": 0.5, "anim": "atk2_loop", "frame": 10, "hostile": true, "debug_hp": 840.5, "debug_max_hp": 900.0}],
                    "hazards": [{"id": "h1", "prefab": "bishop_targeting_fx", "x": 1.0, "z": -2.0, "r": 2.5, "light": false}],
                    "loot": [{"slot": 0, "id": "l1", "prefab": "nightmarefuel", "x": 2.0, "z": 1.0}]
                }
            ],
            "events": [{"sim_t": 0.0, "kind": "mob_hit", "detail": "hit bishop"}]
        }"#;
        let mut r = import_legacy_str(combat_json, "fallback").unwrap();
        assert_eq!(r.meta().label, "combat_demo");
        assert_eq!(r.meta().shard, ReplayShard::Caves);
        assert!(r.static_world().arena_grid.is_some());
        let f0 = r.frame_at(0).unwrap();
        assert_eq!(f0.player.as_ref().unwrap().hp, 145.0);
        assert_eq!(f0.player.as_ref().unwrap().clr_rays, vec![6.0]);
        assert_eq!(f0.entities.len(), 3);
        assert_eq!(f0.entities[0].hp, Some(840.5));
        assert_eq!(f0.rl_step.as_ref().unwrap().verb_name, "ATTACK_SLOT_0");
        assert_eq!(f0.events.len(), 2);

        // 2. Live human demo JSONL (must strip hidden mob HP, negate native rot, parse RPCs)
        let jsonl = concat!(
            "{\"type\":\"arena\",\"arena\":{\"shard\":\"caves\",\"size_u\":64.0,\"obstacles\":[{\"id\":\"1\",\"x\":-6,\"z\":6,\"r\":2.35,\"kind\":2}]}}\n",
            "{\"sim_t\":0.0,\"p\":{\"x\":0.0,\"z\":0.0,\"hp\":150,\"hun\":140,\"san\":190,\"rot\":45.0,\"anim\":\"run_loop\"},\"ag\":{\"x\":8.0,\"z\":0.0,\"anim\":\"charge\",\"hp\":9999},\"rpcs\":[{\"rpc\":\"DirectWalking\",\"action\":\"walk\"}]}\n",
            "{\"sim_t\":0.0667,\"p\":{\"x\":0.4,\"z\":0.0,\"hp\":150,\"hun\":139.9,\"san\":189.8,\"rot\":45.0,\"anim\":\"run_loop\"},\"ag\":{\"x\":7.0,\"z\":0.0,\"anim\":\"charge\"}}\n"
        );
        let mut rl = import_legacy_str(jsonl, "demo_live").unwrap();
        assert!(rl.meta().is_live_trace);
        assert_eq!(rl.total_ticks(), 2);
        let lf0 = rl.frame_by_index(0).unwrap();
        assert_eq!(lf0.player.as_ref().unwrap().rot_deg, -45.0);
        assert_eq!(lf0.entities[0].prefab, "minotaur");
        assert_eq!(lf0.entities[0].hp, None); // Zero-cheat: live traces never fabricate hidden HP
        assert_eq!(lf0.events.len(), 1);
        assert_eq!(lf0.events[0].kind, EventKind::RpcDelivered);

        // 3. Heuristic telemetry *-trace.json
        let trace_json = r#"{
            "outcome": "won",
            "samples": [
                {"t": 1000, "hp": 150.0, "hunger": 140.0, "sanity": 180.0, "px": 0.0, "pz": 0.0, "in_light": true, "mino_dist": 9.5, "phase": "engage"},
                {"t": 1500, "hp": 130.0, "hunger": 139.5, "sanity": 179.0, "px": 2.0, "pz": -1.0, "in_light": false, "mino_dist": 4.2, "phase": "kite"}
            ]
        }"#;
        let mut rt = import_legacy_str(trace_json, "trace192").unwrap();
        assert_eq!(rt.total_ticks(), 2);
        assert_eq!(rt.meta().outcome, "won");
        let tf1 = rt.frame_by_index(1).unwrap();
        assert!((tf1.sim_t - 0.5).abs() < 1e-6);
        assert!(!tf1.player.as_ref().unwrap().in_light);

        // 4. JSONL mirror export + re-import roundtrip
        let jpath = tmp_path("mirror").with_extension("jsonl");
        r.export_jsonl(&jpath).unwrap();
        let mut reimported = ReplayReader::open_legacy_jsonl_or_json(&jpath).unwrap();
        assert_eq!(reimported.total_ticks(), 1);
        assert_eq!(reimported.frame_by_index(0).unwrap().player.as_ref().unwrap().hp, 145.0);
        let _ = std::fs::remove_file(&jpath);
    }

    #[test]
    fn corrupt_magic_and_checksum_rejected() {
        let path = tmp_path("corrupt");
        std::fs::write(&path, b"BADMAGIC00000000000000000000000000000000000000000000000000000000").unwrap();
        assert!(matches!(ReplayReader::open(&path), Err(ReplayError::InvalidMagic)));
        let _ = std::fs::remove_file(&path);

        // Tamper a single byte in the finalized metadata/index tail -> checksum mismatch.
        let path2 = tmp_path("corrupt_crc");
        let mut w = ReplayWriter::create(&path2, ReplayMetadata::default(), make_synthetic_world(16, 16)).unwrap();
        for t in 0..10u32 {
            w.push_frame(&make_frame(t, 0.0)).unwrap();
        }
        w.finish().unwrap();
        let mut bytes = std::fs::read(&path2).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xFF;
        std::fs::write(&path2, &bytes).unwrap();
        assert!(matches!(
            ReplayReader::open(&path2),
            Err(ReplayError::ChecksumMismatch { section: "footer_index", .. })
        ));
        let _ = std::fs::remove_file(&path2);
    }

    #[test]
    fn lru_eviction_and_non_monotonic_rejection() {
        let path = tmp_path("lru");
        let world = make_synthetic_world(16, 16);
        let meta = ReplayMetadata {
            keyframe_interval: 20,
            ..ReplayMetadata::default()
        };
        let mut w = ReplayWriter::create(&path, meta, world).unwrap();
        w.push_frame(&make_frame(5, 0.0)).unwrap();
        assert!(matches!(
            w.push_frame(&make_frame(4, 0.0)),
            Err(ReplayError::NonMonotonicTick { prev_tick: 5, tick: 4 })
        ));
        for t in 6..105u32 {
            w.push_frame(&make_frame(t, 0.0)).unwrap();
        }
        w.finish().unwrap();

        // 100 frames with K=20 -> 5 chunks; LRU cap = 2 forces eviction while remaining exact.
        let mut r = ReplayReader::open_with_cache_capacity(&path, 2).unwrap();
        assert_eq!(r.chunk_count(), 5);
        assert_eq!(r.tick_range(), Some((5, 104)));
        for &t in &[100, 10, 80, 45, 5, 104, 25] {
            let f = r.frame_at(t).unwrap();
            assert_eq!(f.tick, t);
        }
        assert_eq!(r.lru_len(), 2);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn diff_replays_aligns_15hz_live_vs_30hz_sim_and_matches_by_prefab() {
        // Sim at 30 Hz (ticks 0..60), live at 15 Hz (every 2 ticks) with different mob GUID!
        let mut sim_frames = Vec::new();
        let mut live_frames = Vec::new();
        for t in 0..60u32 {
            let mut f = make_frame(t, 0.0);
            f.entities.truncate(1); // keep minotaur
            sim_frames.push(f.clone());
            if t % 2 == 0 {
                let mut lf = f;
                lf.entities[0].guid = Guid(9999); // different session GUID!
                lf.entities[0].hp = None; // live trace has no hidden HP
                if t >= 30 {
                    lf.entities[0].pos.x += 0.6; // mob diverges at t=30
                }
                live_frames.push(lf);
            }
        }
        let mut r_live = ReplayReader::from_frames(
            ReplayMetadata { is_live_trace: true, ..ReplayMetadata::default() },
            ReplayStaticWorld::default(),
            live_frames,
        )
        .unwrap();
        let mut r_sim = ReplayReader::from_frames(
            ReplayMetadata::default(),
            ReplayStaticWorld::default(),
            sim_frames,
        )
        .unwrap();
        let opts = DiffOpts {
            align_by_sim_t: true,
            ..DiffOpts::default()
        };
        let rep = diff_replays(&mut r_live, &mut r_sim, opts).unwrap();
        assert_eq!(rep.first_divergence_tick, Some(30));
        assert!((rep.max_mob_pos_err - 0.6).abs() < 1e-4);
        assert!(rep.reason.contains("minotaur"));
    }

    #[test]
    fn empty_replay_and_player_lifecycle_deltas() {
        // Empty replay roundtrip.
        let path_empty = tmp_path("empty");
        let w = ReplayWriter::create(&path_empty, ReplayMetadata::default(), ReplayStaticWorld::default()).unwrap();
        w.finish().unwrap();
        let mut r = ReplayReader::open(&path_empty).unwrap();
        assert_eq!(r.total_ticks(), 0);
        assert_eq!(r.chunk_count(), 0);
        assert_eq!(r.tick_range(), None);
        assert!(r.events_in_range(0, 100).unwrap().is_empty());
        assert!(matches!(r.frame_at(0), Err(ReplayError::TickOutOfRange { .. })));
        let _ = std::fs::remove_file(&path_empty);

        // Player None -> Some -> Delta (every field mutated) -> None inside one chunk.
        let path_lc = tmp_path("player_lifecycle");
        let mut w = ReplayWriter::create(&path_lc, ReplayMetadata::default(), ReplayStaticWorld::default()).unwrap();
        let f0 = ReplayFrame { tick: 0, sim_t: 0.0, player: None, ..ReplayFrame::default() };
        let f1 = ReplayFrame {
            tick: 1,
            sim_t: TICK_DT_F64,
            player: Some(PlayerSnap::default()),
            entities: vec![EntitySnap {
                guid: Guid(10),
                prefab: "spider".to_string(),
                pos: Vec3::new(1.0, 0.0, 2.0),
                hp: Some(100.0),
                hp_max: Some(100.0),
                tags: vec!["spider".to_string()],
                slot: Some(0),
                ..EntitySnap::default()
            }],
            ..ReplayFrame::default()
        };
        let p2 = PlayerSnap {
            pos: Vec3::new(3.0, 0.5, -2.0),
            vel: Vec3::new(4.0, 0.0, 1.0),
            rot_deg: 135.0,
            hp: 120.0,
            temperature: 10.0,
            sg_state: "attack".to_string(),
            anim: "atk".to_string(),
            anim_frame: 5,
            flags: player_flags::ATTACKING,
            equip: [
                Some(EquipSlotSnap { prefab: "axe".to_string(), pct: 0.8 }),
                None,
                None,
            ],
            inventory: vec![InventoryItemSnap {
                slot: 1,
                prefab: "twigs".to_string(),
                count: 4,
                pct: 1.0,
            }],
            clr_rays: vec![8.0, 9.0],
            tags: vec!["player".to_string(), "busy".to_string()],
            phys_radius: 0.6,
            ..PlayerSnap::default()
        };
        let f2 = ReplayFrame {
            tick: 2,
            sim_t: 2.0 * TICK_DT_F64,
            player: Some(p2),
            entities: vec![EntitySnap {
                guid: Guid(10),
                prefab: "spider_warrior".to_string(),
                pos: Vec3::new(2.0, 0.2, 3.0),
                vel: Vec3::new(1.0, 0.0, 1.0),
                rot_deg: 45.0,
                phys_radius: 0.75,
                sg_state: "leap".to_string(),
                sg_elapsed: 0.3,
                anim: "warrior_atk".to_string(),
                anim_frame: 3,
                tags: vec!["spider".to_string(), "hostile".to_string()],
                light_radius: 1.5,
                hp: Some(320.0),
                hp_max: Some(400.0),
                flags: entity_flags::HOSTILE | entity_flags::ATTACKING,
                slot: Some(2),
            }],
            ..ReplayFrame::default()
        };
        let f3 = ReplayFrame { tick: 3, sim_t: 3.0 * TICK_DT_F64, player: None, ..ReplayFrame::default() };
        for f in [&f0, &f1, &f2, &f3] {
            w.push_frame(f).unwrap();
        }
        w.finish().unwrap();

        let mut r = ReplayReader::open_any(&path_lc).unwrap();
        assert_eq!(r.frame_at(0).unwrap().as_ref(), &f0);
        assert_eq!(r.frame_at(1).unwrap().as_ref(), &f1);
        assert_eq!(r.frame_at(2).unwrap().as_ref(), &f2);
        assert_eq!(r.frame_at(3).unwrap().as_ref(), &f3);
        let _ = std::fs::remove_file(&path_lc);
    }

    #[test]
    fn legacy_ag_sim_json_import() {
        let ag_json = r#"{
            "format": "dst_ag_sim_replay",
            "label": "ag_test_run",
            "seed": 99,
            "rtt_mean_ms": 150.0,
            "outcome": "won",
            "arena": {"cx": 0.0, "cz": 0.0, "hx": 20.0, "hz": 20.0, "dropper_web": {"x": 4.0, "z": -3.0, "r": 5.0}},
            "events": [{"sim_t": 0.033, "kind": "ag_kill", "detail": "Guardian defeated"}],
            "frames": [
                {
                    "sim_t": 0.0, "tick": 0, "lc": "in_game",
                    "p": {"x": -4.0, "z": 0.0, "hp": 150.0, "hun": 140.0, "san": 160.0, "hands": "hambat", "hambat_pct": 0.9, "head_pct": 0.8, "anim": "run_loop", "frame": 2},
                    "ag": {"x": 6.0, "z": 0.0, "rot": 180.0, "hp": 10000.0, "anim": "jump_atk_loop", "frame": 14, "p2": true, "atk": true, "dead": false},
                    "pillars": [{"id": "1", "prefab": "pillar_ruins", "x": -6.0, "y": 0.0, "z": 6.0, "r": 2.35, "anim": "idle"}],
                    "shadows": [{"id": "5", "prefab": "terrorbeak", "x": 2.0, "z": 5.0, "hp": 400.0, "anim": "atk", "frame": 3, "atk": true}],
                    "tentacles": [{"id": "9", "prefab": "shadowtentacle", "x": 1.0, "z": -1.0, "anim": "atk_loop", "atk": true}],
                    "lights": [{"id": "lantern", "prefab": "lantern", "x": -2.0, "z": 1.0, "r": 5.5}]
                }
            ]
        }"#;
        let mut r = import_legacy_str(ag_json, "ag").unwrap();
        assert_eq!(r.meta().world_source, "legacy_ag");
        assert_eq!(r.static_world().static_webs.len(), 1);
        let f0 = r.frame_at(0).unwrap();
        assert_eq!(f0.entities.len(), 4); // minotaur + pillar + terrorbeak + tentacle
        assert_eq!(f0.lights.len(), 1);
        assert_eq!(f0.events.len(), 1);
        assert_eq!(f0.events[0].kind, EventKind::Kill);
    }

    #[test]
    fn live_harness_reference_jsonl_import() {
        let harness_jsonl = concat!(
            "{\"type\":\"header\",\"scenario\":\"wilson_survival\",\"build\":\"768999\",\"start_tick\":14}\n",
            "{\"type\":\"tick\",\"time\":0.5,\"tick\":15,\"rel_tick\":1,\"entities\":[{\"guid\":116897,\"prefab\":\"wilson\",\"x\":-46,\"y\":0,\"z\":45,\"rot\":0,\"vx\":0,\"vz\":0,\"sg_state\":\"idle\",\"sg_time\":0.0333,\"anim_frame\":0,\"hp\":120,\"hunger\":120,\"light_val\":1.464,\"in_light\":true},{\"guid\":116914,\"prefab\":\"evergreen\",\"x\":-43.5,\"y\":0,\"z\":45,\"rot\":0,\"vx\":0,\"vz\":0,\"anim_frame\":15}],\"events\":[\"enterlight\"]}\n",
            "{\"type\":\"tick\",\"time\":0.5333,\"tick\":16,\"rel_tick\":2,\"entities\":[{\"guid\":116897,\"prefab\":\"wilson\",\"x\":-46,\"y\":0,\"z\":45,\"rot\":0,\"vx\":0,\"vz\":0,\"sg_state\":\"quickeat\",\"sg_time\":0.0667,\"anim_frame\":1,\"hp\":121,\"hunger\":132.1875,\"light_val\":1.464,\"in_light\":true}],\"events\":[]}\n"
        );
        let mut r = import_legacy_str(harness_jsonl, "harness").unwrap();
        assert_eq!(r.meta().world_source, "live_harness_jsonl");
        assert_eq!(r.meta().scenario_id, "wilson_survival");
        assert_eq!(r.meta().dst_build, "768999");
        assert_eq!(r.total_ticks(), 2);
        let f1 = r.frame_at(1).unwrap();
        assert_eq!(f1.player.as_ref().unwrap().sg_state, "idle");
        assert_eq!(f1.entities.len(), 1);
        assert_eq!(f1.entities[0].prefab, "evergreen");
        assert_eq!(f1.events.len(), 1);
        let f2 = r.frame_at(2).unwrap();
        assert_eq!(f2.player.as_ref().unwrap().hp, 121.0);
        assert_eq!(f2.player.as_ref().unwrap().sg_state, "quickeat");
    }

    #[test]
    fn benchmark_1500_tick_random_seek_latency() {
        let path = tmp_path("bench_1500");
        let world = make_synthetic_world(128, 128);
        let mut writer = ReplayWriter::create(&path, ReplayMetadata::default(), world).unwrap();
        for t in 0..1500u32 {
            let mut f = make_frame(t, 0.0);
            // Populate 25 active entities to reflect a realistic combat/AG episode.
            for k in 0..24u32 {
                f.entities.push(EntitySnap {
                    guid: Guid(100 + k),
                    prefab: if k % 3 == 0 { "spider" } else { "pillar_ruins" }.to_string(),
                    pos: Vec3::new((k as f32) * 1.5 + (t as f32) * 0.02, 0.0, (k as f32) * -1.2),
                    vel: Vec3::new(0.6, 0.0, 0.0),
                    rot_deg: ((t + k) % 360) as f32,
                    phys_radius: 0.5,
                    sg_state: "run".to_string(),
                    sg_elapsed: 0.1,
                    anim: "run_loop".to_string(),
                    anim_frame: (t % 12) as i32,
                    tags: vec!["hostile".to_string()],
                    hp: Some(100.0),
                    hp_max: Some(100.0),
                    flags: entity_flags::HOSTILE,
                    ..EntitySnap::default()
                });
            }
            writer.push_frame(&f).unwrap();
        }
        writer.finish().unwrap();
        let file_bytes = std::fs::metadata(&path).unwrap().len();

        // Measure 10 cold chunk seeks (1 per chunk, non-sequential) + 500 warm LRU random seeks.
        let mut reader = ReplayReader::open(&path).unwrap();
        assert_eq!(reader.chunk_count(), 10);
        let cold_ticks = [1425, 75, 1125, 375, 825, 1275, 225, 675, 975, 525];
        let t0 = Instant::now();
        for &tk in &cold_ticks {
            let f = reader.frame_at(tk).unwrap();
            assert_eq!(f.tick, tk);
        }
        let cold_avg_us = t0.elapsed().as_micros() as f64 / (cold_ticks.len() as f64);

        let t1 = Instant::now();
        for i in 0..500u32 {
            let tk = (i * 997) % 1500;
            let f = reader.frame_at(tk).unwrap();
            assert_eq!(f.tick, tk);
        }
        let warm_avg_us = t1.elapsed().as_micros() as f64 / 500.0;

        let t2 = Instant::now();
        let fog = reader.fog_at(1499).unwrap();
        let fog_us = t2.elapsed().as_micros();
        assert!(!fog.is_empty());

        eprintln!(
            "[bench_1500] size={file_bytes} B ({:.1} KB), chunks=10, cold_seek={cold_avg_us:.1} us, warm_lru_seek={warm_avg_us:.2} us, fog_at={fog_us} us",
            file_bytes as f64 / 1024.0
        );
        #[cfg(not(debug_assertions))]
        assert!(
            cold_avg_us < 1000.0,
            "release cold random seek exceeded 1 ms: {cold_avg_us:.1} us"
        );

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn f019_diff_replays_reports_missing_entities_extra_entities_and_truncated_timelines() {
        // 1. Missing opponent entity in candidate -> must report divergence.
        let mut ref_frames = Vec::new();
        let mut cand_frames = Vec::new();
        for t in 0..10u32 {
            let f = make_frame(t, 0.0);
            ref_frames.push(f.clone());
            let mut cf = f;
            if t == 5 {
                cf.entities.clear(); // opponent vanished!
            }
            cand_frames.push(cf);
        }
        let mut r_ref = ReplayReader::from_frames(
            ReplayMetadata::default(),
            make_synthetic_world(16, 16),
            ref_frames.clone(),
        )
        .unwrap();
        let mut r_cand = ReplayReader::from_frames(
            ReplayMetadata::default(),
            make_synthetic_world(16, 16),
            cand_frames,
        )
        .unwrap();
        let rep = diff_replays(&mut r_ref, &mut r_cand, DiffOpts::default()).unwrap();
        assert_eq!(rep.first_divergence_tick, Some(5));
        assert!(rep.unmatched_entity_count >= 1);
        assert!(rep.reason.contains("missing entities"));
        assert!(!rep.per_tick[5].missing_entities.is_empty());

        // 2. Unexpected extra entity in candidate -> must report divergence.
        let mut extra_frames = ref_frames.clone();
        extra_frames[3].entities.push(EntitySnap {
            guid: Guid(777),
            prefab: "spider".to_string(),
            pos: Vec3::new(1.0, 0.0, 1.0),
            ..EntitySnap::default()
        });
        let mut r_extra = ReplayReader::from_frames(
            ReplayMetadata::default(),
            make_synthetic_world(16, 16),
            extra_frames,
        )
        .unwrap();
        let rep_extra = diff_replays(&mut r_ref, &mut r_extra, DiffOpts::default()).unwrap();
        assert_eq!(rep_extra.first_divergence_tick, Some(3));
        assert!(rep_extra.reason.contains("extra entities"));
        assert!(!rep_extra.per_tick[3].extra_entities.is_empty());

        // 3. Truncated candidate tail (index-aligned): strict reports divergence, partial flags `partial_comparison`.
        let mut r_short = ReplayReader::from_frames(
            ReplayMetadata::default(),
            make_synthetic_world(16, 16),
            ref_frames[..6].to_vec(),
        )
        .unwrap();
        let rep_strict = diff_replays(&mut r_ref, &mut r_short, DiffOpts::default()).unwrap();
        assert!(rep_strict.coverage_mismatch);
        assert!(!rep_strict.partial_comparison);
        assert_eq!(rep_strict.first_divergence_tick, Some(6));
        assert!(rep_strict.reason.contains("truncated"));

        let rep_partial = diff_replays(
            &mut r_ref,
            &mut r_short,
            DiffOpts {
                require_full_coverage: false,
                ..DiffOpts::default()
            },
        )
        .unwrap();
        assert!(rep_partial.coverage_mismatch);
        assert!(rep_partial.partial_comparison);
        assert_eq!(rep_partial.first_divergence_tick, None);

        // 4. Truncated candidate tail under `align_by_sim_t`: must NOT silently reuse endpoint past gap!
        let rep_time = diff_replays(
            &mut r_ref,
            &mut r_short,
            DiffOpts {
                align_by_sim_t: true,
                max_sim_t_gap_secs: 0.05,
                ..DiffOpts::default()
            },
        )
        .unwrap();
        assert!(rep_time.coverage_mismatch);
        assert!(rep_time.first_divergence_tick.is_some());
        assert!(rep_time.reason.contains("coverage gap") || rep_time.reason.contains("player pos"));
    }

    #[test]
    fn f046_bounded_lengths_zstd_budget_and_nested_counts() {
        use byteorder::{LittleEndian, WriteBytesExt};

        // 1. Corrupt header claiming out-of-bounds static_offset rejected before allocating.
        let path = tmp_path("f046_bounds");
        let mut w = ReplayWriter::create(
            &path,
            ReplayMetadata::default(),
            make_synthetic_world(8, 8),
        )
        .unwrap();
        w.push_frame(&make_frame(0, 0.0)).unwrap();
        w.finish().unwrap();

        let orig = std::fs::read(&path).unwrap();
        // Overwrite static_raw_len at offset 64+4 with a bogus 500 MiB size (> MAX_STATIC_DECOMPRESSED_BYTES).
        let mut tampered = orig.clone();
        (&mut tampered[68..72])
            .write_u32::<LittleEndian>(500 * 1024 * 1024)
            .unwrap();
        std::fs::write(&path, &tampered).unwrap();
        assert!(matches!(
            ReplayReader::open(&path),
            Err(ReplayError::Malformed(_))
        ));

        // 2. Bounded zstd decompression rejects payload larger than budget without OOM.
        let big = vec![b'A'; 4096];
        let comp = zstd::encode_all(big.as_slice(), 3).unwrap();
        assert!(matches!(
            crate::reader::decode_zstd_bounded(&comp, 1024),
            Err(ReplayError::Malformed(_))
        ));
        assert_eq!(crate::reader::decode_zstd_bounded(&comp, 4096).unwrap().len(), 4096);

        // 3. Nested codec count claiming 500,000 roads in a 10-byte buffer fails cleanly.
        let mut bad_static = Vec::new();
        bad_static.write_u16::<LittleEndian>(8).unwrap();
        bad_static.write_u16::<LittleEndian>(8).unwrap();
        bad_static.write_f32::<LittleEndian>(4.0).unwrap();
        bad_static.write_u32::<LittleEndian>(0).unwrap(); // 0 tiles
        bad_static.push(0); // no arena grid
        bad_static.write_u32::<LittleEndian>(500_000).unwrap(); // bogus roads count!
        assert!(matches!(
            crate::codec::decode_static_world(&bad_static),
            Err(ReplayError::Malformed(_))
        ));

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn f047_sparse_seek_across_chunk_boundaries_never_returns_future_frame() {
        let path = tmp_path("f047_sparse");
        let world = make_synthetic_world(16, 16);
        let meta = ReplayMetadata {
            keyframe_interval: 2,
            ..ReplayMetadata::default()
        };
        // Chunks: [0, 2] and [4, 6] (gap at ticks 1, 3, 5).
        let mut w = ReplayWriter::create(&path, meta, world).unwrap();
        for &t in &[0u32, 2, 4, 6] {
            let mut f = make_frame(t, 0.0);
            f.fog_deltas.clear();
            if t == 4 {
                f.fog_deltas.push((3, 3));
            }
            w.push_frame(&f).unwrap();
        }
        w.finish().unwrap();

        let mut r = ReplayReader::open(&path).unwrap();
        assert_eq!(r.chunk_count(), 2);
        // Tick 3 lies in the gap between chunk 0 ([0,2]) and chunk 1 ([4,6]) -> MUST return tick 2, NEVER tick 4!
        assert_eq!(r.frame_at(0).unwrap().tick, 0);
        assert_eq!(r.frame_at(1).unwrap().tick, 0);
        assert_eq!(r.frame_at(2).unwrap().tick, 2);
        assert_eq!(r.frame_at(3).unwrap().tick, 2);
        assert_eq!(r.frame_at(4).unwrap().tick, 4);
        assert_eq!(r.frame_at(5).unwrap().tick, 4);
        assert_eq!(r.frame_at(6).unwrap().tick, 6);

        // Fog at tick 3 must NOT include tile (3,3) revealed at future tick 4!
        let fog3 = r.fog_at(3).unwrap();
        assert!(!fog_is_tile_revealed(&fog3, 16, 16, 3, 3));
        let fog4 = r.fog_at(4).unwrap();
        assert!(fog_is_tile_revealed(&fog4, 16, 16, 3, 3));

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn f048_checked_wire_counts_reject_over_limit() {
        // Max valid `action_probs_top4` (len == 4) roundtrips cleanly.
        let path_ok = tmp_path("f048_ok");
        let mut f_ok = make_frame(0, 0.0);
        f_ok.rl_step = Some(RlStepSnap {
            action_probs_top4: vec![(0, 0.4), (1, 0.3), (2, 0.2), (3, 0.1)],
            ..RlStepSnap::default()
        });
        let mut w_ok = ReplayWriter::create(
            &path_ok,
            ReplayMetadata::default(),
            make_synthetic_world(16, 16),
        )
        .unwrap();
        w_ok.push_frame(&f_ok).unwrap();
        w_ok.finish().unwrap();
        let mut r_ok = ReplayReader::open(&path_ok).unwrap();
        assert_eq!(
            r_ok.frame_at(0).unwrap().rl_step.as_ref().unwrap().action_probs_top4.len(),
            4
        );
        let _ = std::fs::remove_file(&path_ok);

        // One over max `action_probs_top4` (len == 5) fails explicitly without wrapping.
        let path_bad = tmp_path("f048_bad_probs");
        let mut f_bad = make_frame(0, 0.0);
        f_bad.rl_step = Some(RlStepSnap {
            action_probs_top4: vec![(0, 0.2); 5],
            ..RlStepSnap::default()
        });
        let mut w_bad = ReplayWriter::create(
            &path_bad,
            ReplayMetadata::default(),
            make_synthetic_world(16, 16),
        )
        .unwrap();
        assert!(matches!(w_bad.push_frame(&f_bad), Err(ReplayError::Malformed(_))));
        let _ = std::fs::remove_file(&path_bad);

        // One over `u16::MAX` tags (65,536) fails explicitly instead of wrapping to 0!
        let path_tags = tmp_path("f048_bad_tags");
        let mut f_tags = make_frame(0, 0.0);
        f_tags.player.as_mut().unwrap().tags = vec!["t".to_string(); (u16::MAX as usize) + 1];
        let mut w_tags = ReplayWriter::create(
            &path_tags,
            ReplayMetadata::default(),
            make_synthetic_world(16, 16),
        )
        .unwrap();
        assert!(matches!(w_tags.push_frame(&f_tags), Err(ReplayError::Malformed(_))));
        let _ = std::fs::remove_file(&path_tags);

        // Shared MAX_TILE_DELTAS_PER_FRAME ceiling enforced BEFORE committing frame in writer!
        let path_td = tmp_path("f048_bad_tile_deltas");
        let mut f_td = make_frame(0, 0.0);
        f_td.tile_deltas = vec![TileDelta { tx: 0, ty: 0, new_tile: 1 }; MAX_TILE_DELTAS_PER_FRAME + 1];
        let mut w_td = ReplayWriter::create(
            &path_td,
            ReplayMetadata::default(),
            make_synthetic_world(16, 16),
        )
        .unwrap();
        assert!(matches!(w_td.push_frame(&f_td), Err(ReplayError::Malformed(_))));
        let _ = std::fs::remove_file(&path_td);
    }

    #[test]
    fn f049_legacy_import_rejects_malformed_native_and_non_monotonic_ticks() {
        // Malformed recognized native ReplayFrame record must fail with line info, not silently skip.
        let bad_native = "{\"tick\":0,\"sim_t\":0.0,\"world_env\":{},\"entities\":\"bad_type\"}\n";
        let err = import_legacy_str(bad_native, "bad").err().unwrap();
        assert!(matches!(err, ReplayError::LegacyImport(_)));
        assert!(err.to_string().contains("line 1"));

        // Decreasing tick chronology in JSONL must fail with NonMonotonicTick, never rewrite!
        let bad_chrono = concat!(
            "{\"sim_t\":0.33,\"tick\":10,\"p\":{\"x\":0.0,\"z\":0.0}}\n",
            "{\"sim_t\":0.16,\"tick\":5,\"p\":{\"x\":1.0,\"z\":0.0}}\n"
        );
        assert!(matches!(
            import_legacy_str(bad_chrono, "chrono"),
            Err(ReplayError::NonMonotonicTick { prev_tick: 10, tick: 5 })
        ));
    }

    #[test]
    fn f020_f052_cumulative_tile_overrides_and_overlay_source_tick() {
        let path = tmp_path("f020_tiles");
        let world = make_synthetic_world(32, 32);
        let meta = ReplayMetadata {
            keyframe_interval: 50,
            ..ReplayMetadata::default()
        };
        let mut w = ReplayWriter::create(&path, meta, world).unwrap();
        for t in 0..120u32 {
            let mut f = make_frame(t, 0.0);
            f.tile_deltas.clear();
            f.map_overlay = None;
            if t == 10 {
                f.tile_deltas.push(TileDelta { tx: 4, ty: 5, new_tile: 2 });
                f.map_overlay = Some(MapOverlaySnap {
                    target: "pigking".to_string(),
                    peaks: vec![MapPeak { wx: 10.0, wz: 10.0, prob: 0.5 }],
                    ..MapOverlaySnap::default()
                });
            } else if t == 65 {
                f.tile_deltas.push(TileDelta { tx: 7, ty: 8, new_tile: 10 });
                f.map_overlay = Some(MapOverlaySnap {
                    target: "pigking".to_string(),
                    peaks: vec![MapPeak { wx: 20.0, wz: 20.0, prob: 0.9 }],
                    ..MapOverlaySnap::default()
                });
            } else if t == 105 {
                f.tile_deltas.push(TileDelta { tx: 4, ty: 5, new_tile: 11 }); // overwrite earlier edit!
            }
            w.push_frame(&f).unwrap();
        }
        w.finish().unwrap();

        let mut r = ReplayReader::open(&path).unwrap();
        assert!(r.tile_overrides_at(9).unwrap().is_empty());
        assert_eq!(
            r.tile_overrides_at(15).unwrap(),
            vec![TileDelta { tx: 4, ty: 5, new_tile: 2 }]
        );
        assert_eq!(
            r.tile_overrides_at(80).unwrap(),
            vec![
                TileDelta { tx: 4, ty: 5, new_tile: 2 },
                TileDelta { tx: 7, ty: 8, new_tile: 10 },
            ]
        );
        assert_eq!(
            r.tile_overrides_at(119).unwrap(),
            vec![
                TileDelta { tx: 4, ty: 5, new_tile: 11 },
                TileDelta { tx: 7, ty: 8, new_tile: 10 },
            ]
        );
        // Rewinding back to tick 15 restores exact prior state!
        assert_eq!(
            r.tile_overrides_at(15).unwrap(),
            vec![TileDelta { tx: 4, ty: 5, new_tile: 2 }]
        );

        // Overlay source tick tracks exact rewind across tick 65 update!
        let (st1, ov1) = r.map_overlay_with_tick_at(68, Some("pigking")).unwrap().unwrap();
        assert_eq!(st1, 65);
        assert_eq!(ov1.peaks[0].wx, 20.0);
        let (st2, ov2) = r.map_overlay_with_tick_at(62, Some("pigking")).unwrap().unwrap();
        assert_eq!(st2, 10);
        assert_eq!(ov2.peaks[0].wx, 10.0);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn f019_r2_leading_prefix_and_unpaired_interior_candidate_samples() {
        // Reference times [1.0, 2.0] vs candidate times [0.0, 1.0, 2.0] (1s leading prefix!).
        let mk = |tick: u32, sim_t: f64| ReplayFrame {
            tick,
            sim_t,
            player: Some(PlayerSnap {
                pos: Vec3::new(sim_t as f32, 0.0, 0.0),
                ..PlayerSnap::default()
            }),
            ..ReplayFrame::default()
        };
        let mut r_ref = ReplayReader::from_frames(
            ReplayMetadata::default(),
            ReplayStaticWorld::default(),
            vec![mk(30, 1.0), mk(60, 2.0)],
        )
        .unwrap();
        let mut r_cand = ReplayReader::from_frames(
            ReplayMetadata::default(),
            ReplayStaticWorld::default(),
            vec![mk(0, 0.0), mk(30, 1.0), mk(60, 2.0)],
        )
        .unwrap();
        let opts = DiffOpts {
            align_by_sim_t: true,
            max_sim_t_gap_secs: 0.15,
            ..DiffOpts::default()
        };
        let rep = diff_replays(&mut r_ref, &mut r_cand, opts.clone()).unwrap();
        assert!(rep.coverage_mismatch);
        assert_eq!(rep.first_divergence_tick, Some(30));
        assert!(rep.reason.contains("before reference start"));

        // Unpaired interior candidate sample: ref [0.0, 2.0] vs cand [0.0, 1.0, 2.0].
        let mut r_ref_gap = ReplayReader::from_frames(
            ReplayMetadata::default(),
            ReplayStaticWorld::default(),
            vec![mk(0, 0.0), mk(60, 2.0)],
        )
        .unwrap();
        let mut r_cand_mid = ReplayReader::from_frames(
            ReplayMetadata::default(),
            ReplayStaticWorld::default(),
            vec![mk(0, 0.0), mk(30, 1.0), mk(60, 2.0)],
        )
        .unwrap();
        let rep_mid = diff_replays(&mut r_ref_gap, &mut r_cand_mid, opts).unwrap();
        assert!(rep_mid.coverage_mismatch);
        assert!(rep_mid.first_divergence_tick.is_some());
        assert!(rep_mid.reason.contains("unpaired candidate sample"));
    }

    #[test]
    fn f046_r2_huge_empty_world_dims_and_header_total_ticks_mismatch() {
        use byteorder::{LittleEndian, WriteBytesExt};

        // 1. 65535x65535 static world with 0 tiles rejected on encode AND decode (no 512 MiB fog alloc!).
        let huge_world = ReplayStaticWorld {
            width: u16::MAX,
            height: u16::MAX,
            ..ReplayStaticWorld::default()
        };
        let path_huge = tmp_path("f046_r2_huge");
        assert!(matches!(
            ReplayWriter::create(&path_huge, ReplayMetadata::default(), huge_world),
            Err(ReplayError::Malformed(_))
        ));
        let mut raw_huge = Vec::new();
        raw_huge.write_u16::<LittleEndian>(u16::MAX).unwrap();
        raw_huge.write_u16::<LittleEndian>(u16::MAX).unwrap();
        raw_huge.write_f32::<LittleEndian>(4.0).unwrap();
        raw_huge.write_u32::<LittleEndian>(0).unwrap();
        assert!(matches!(
            crate::codec::decode_static_world(&raw_huge),
            Err(ReplayError::Malformed(_))
        ));

        // 2. Tampered header `total_ticks` mismatching verified footer `sum(frame_counts)` rejected on open!
        let path_tt = tmp_path("f046_r2_total_ticks");
        let mut w = ReplayWriter::create(
            &path_tt,
            ReplayMetadata::default(),
            make_synthetic_world(8, 8),
        )
        .unwrap();
        for t in 0..5u32 {
            w.push_frame(&make_frame(t, 0.0)).unwrap();
        }
        w.finish().unwrap();

        let mut bytes = std::fs::read(&path_tt).unwrap();
        // Header offset 24..28 is `total_ticks: u32` -> tamper from 5 to 999999!
        (&mut bytes[24..28])
            .write_u32::<LittleEndian>(999_999)
            .unwrap();
        std::fs::write(&path_tt, &bytes).unwrap();
        assert!(matches!(
            ReplayReader::open(&path_tt),
            Err(ReplayError::Malformed(_))
        ));
        let _ = std::fs::remove_file(&path_tt);
    }

    #[test]
    fn f049_r2_partial_native_frame_and_decreasing_sim_t_rejected() {
        // Native frame missing `entities` (only `world_env` present, no legacy `p`) must error, NOT skip!
        let partial_native = "{\"tick\":0,\"sim_t\":0.0,\"world_env\":\"invalid_type\"}\n";
        let err = import_legacy_str(partial_native, "partial").err().unwrap();
        assert!(matches!(err, ReplayError::LegacyImport(_)));
        assert!(err.to_string().contains("line 1"));

        // Decreasing `sim_t` even when `tick` increases must be rejected cleanly!
        let bad_sim_t = concat!(
            "{\"sim_t\":1.5,\"tick\":10,\"p\":{\"x\":0.0,\"z\":0.0}}\n",
            "{\"sim_t\":1.2,\"tick\":11,\"p\":{\"x\":1.0,\"z\":0.0}}\n"
        );
        let err_t = import_legacy_str(bad_sim_t, "bad_t").err().unwrap();
        assert!(matches!(err_t, ReplayError::LegacyImport(_)));
        assert!(err_t.to_string().contains("non-monotonic sim_t"));
    }

    #[test]
    fn f061_o1_chunk_tile_overrides_exceeding_lru_capacity() {
        let path = tmp_path("f061_o1_tiles");
        let world = make_synthetic_world(32, 32);
        let meta = ReplayMetadata {
            keyframe_interval: 10,
            ..ReplayMetadata::default()
        };
        // 100 frames -> 10 chunks; edits at chunk 0 (tick 2), chunk 4 (tick 45), chunk 8 (tick 83).
        let mut w = ReplayWriter::create(&path, meta, world).unwrap();
        for t in 0..100u32 {
            let mut f = make_frame(t, 0.0);
            f.tile_deltas.clear();
            if t == 2 {
                f.tile_deltas.push(TileDelta { tx: 1, ty: 1, new_tile: 2 });
            } else if t == 45 {
                f.tile_deltas.push(TileDelta { tx: 2, ty: 2, new_tile: 10 });
            } else if t == 83 {
                f.tile_deltas.push(TileDelta { tx: 1, ty: 1, new_tile: 11 });
            }
            w.push_frame(&f).unwrap();
        }
        w.finish().unwrap();

        // Open with LRU capacity = 2 (< 10 chunks) and seek directly to tick 95 (chunk 9).
        // Must load ONLY 1 chunk (`lru_len() == 1`) — ZERO prefix rescanning of chunks 0..8!
        let mut r = ReplayReader::open_with_cache_capacity(&path, 2).unwrap();
        assert_eq!(r.chunk_count(), 10);
        let ov95 = r.tile_overrides_at(95).unwrap();
        assert_eq!(r.lru_len(), 1, "tile_overrides_at must load ONLY 1 chunk!");
        assert_eq!(
            ov95,
            vec![
                TileDelta { tx: 1, ty: 1, new_tile: 11 },
                TileDelta { tx: 2, ty: 2, new_tile: 10 },
            ]
        );
        // Seeking backward to tick 50 (chunk 5) loads only 1 more chunk and gets pre-tick-83 state.
        let ov50 = r.tile_overrides_at(50).unwrap();
        assert_eq!(r.lru_len(), 2);
        assert_eq!(
            ov50,
            vec![
                TileDelta { tx: 1, ty: 1, new_tile: 2 },
                TileDelta { tx: 2, ty: 2, new_tile: 10 },
            ]
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn f048_writer_auto_flushes_chunks_under_decoded_heap_budget() {
        // 1. Tight decoded heap budget: keyframe_interval=150, but budget fits ~3 frames per chunk.
        let path = tmp_path("f048_auto_flush_tight");
        let world = make_synthetic_world(16, 16);
        let meta = ReplayMetadata {
            keyframe_interval: 150,
            ..ReplayMetadata::default()
        };
        let mut w = ReplayWriter::create(&path, meta, world).unwrap();
        let sample = make_frame(0, 0.0);
        let base_bytes = crate::codec::chunk_base_heap_bytes(4, 0);
        let one_frame_bytes = crate::codec::estimate_frame_heap_bytes(&sample);
        // Allow 3 frames + base overhead (+ small slack for tile_deltas/fog_deltas).
        w.set_max_chunk_decoded_bytes_for_test(base_bytes + one_frame_bytes * 3 + 256);

        for t in 0..12u32 {
            let mut f = make_frame(t, 0.0);
            f.fog_deltas = vec![((t % 16) as u16, 1)];
            f.tile_deltas.clear();
            if t == 2 || t == 5 || t == 9 {
                f.tile_deltas.push(TileDelta {
                    tx: t as u16,
                    ty: 2,
                    new_tile: 7,
                });
            }
            w.push_frame(&f).unwrap();
        }

        // Single oversized frame exceeding the budget must fail BEFORE mutating writer state.
        let mut oversized = make_frame(12, 0.0);
        oversized.events.push(ReplayEvent {
            tick: 12,
            sim_t: 0.4,
            kind: EventKind::Note,
            actor: None,
            target: None,
            value: 0.0,
            detail: "x".repeat(one_frame_bytes * 4 + 1024),
        });
        assert!(matches!(
            w.push_frame(&oversized),
            Err(ReplayError::Malformed(_))
        ));

        // Finishing after the rejected oversized frame still produces a valid 12-tick replay!
        w.finish().unwrap();

        let mut r = ReplayReader::open(&path).unwrap();
        assert_eq!(r.total_ticks(), 12);
        assert!(
            r.chunk_count() >= 4,
            "expected auto-flushed chunks >= 4, got {}",
            r.chunk_count()
        );
        for t in 0..12u32 {
            assert_eq!(r.frame_at(t).unwrap().tick, t);
            assert_eq!(r.frame_by_index(t).unwrap().tick, t);
            let fog = r.fog_at(t).unwrap();
            for prev in 0..=t {
                assert!(fog_is_tile_revealed(&fog, 16, 16, (prev % 16) as u16, 1));
            }
        }
        assert_eq!(
            r.tile_overrides_at(4).unwrap(),
            vec![TileDelta { tx: 2, ty: 2, new_tile: 7 }]
        );
        assert_eq!(
            r.tile_overrides_at(11).unwrap(),
            vec![
                TileDelta { tx: 2, ty: 2, new_tile: 7 },
                TileDelta { tx: 5, ty: 2, new_tile: 7 },
                TileDelta { tx: 9, ty: 2, new_tile: 7 },
            ]
        );
        let _ = std::fs::remove_file(&path);

        // 2. Real FullShard-scale default 128 MiB budget (125 ticks < keyframe_interval=150,
        //    each frame ~1.18 MiB expanded heap -> ~147 MiB total > MAX_CHUNK_DECODED_BYTES).
        //    Mirrors 425x425 FullShard Gate T6: writer must auto-split so reader opens cleanly!
        let path_full = tmp_path("f048_fullshard_128mib");
        let mut w_full = ReplayWriter::create(
            &path_full,
            ReplayMetadata {
                keyframe_interval: 150,
                ..ReplayMetadata::default()
            },
            make_synthetic_world(32, 32),
        )
        .unwrap();
        let heavy_tag = "t".repeat(115_000);
        let entities: Vec<EntitySnap> = (0..10u32)
            .map(|i| EntitySnap {
                guid: Guid(100 + i),
                prefab: "evergreen".to_string(),
                pos: Vec3::new(i as f32, 0.0, 0.0),
                tags: vec![heavy_tag.clone()],
                ..EntitySnap::default()
            })
            .collect();
        let mut base_frame = make_frame(0, 0.0);
        base_frame.entities = entities;
        let est_one = crate::codec::estimate_frame_heap_bytes(&base_frame);
        assert!(
            est_one * 125 > MAX_CHUNK_DECODED_BYTES,
            "test setup must exceed 128 MiB across 125 frames (got {} bytes)",
            est_one * 125
        );
        for t in 0..125u32 {
            base_frame.tick = t;
            base_frame.sim_t = t as f64 / 30.0;
            base_frame.fog_deltas = vec![((t % 32) as u16, 0)];
            w_full.push_frame(&base_frame).unwrap();
        }
        w_full.finish().unwrap();

        let mut r_full = ReplayReader::open(&path_full).unwrap();
        assert_eq!(r_full.total_ticks(), 125);
        assert!(
            r_full.chunk_count() >= 2,
            "expected FullShard 125-tick replay to auto-split into >=2 chunks under 128 MiB cap, got {}",
            r_full.chunk_count()
        );
        assert_eq!(r_full.frame_at(0).unwrap().entities.len(), 10);
        assert_eq!(r_full.frame_at(62).unwrap().tick, 62);
        assert_eq!(r_full.frame_at(124).unwrap().tick, 124);
        assert_eq!(r_full.frame_by_index(124).unwrap().tick, 124);
        let _ = std::fs::remove_file(&path_full);
    }

    #[test]
    fn f019_r3_interior_unpaired_candidate_supersedes_later_gameplay_divergence() {
        // Exact Round 3 repro: ref times [0, 2, 3] vs cand times [0, 1, 2, 3] with HP mismatch at 3.
        // The earlier uncovered interior candidate sample at t=1.0 (tick 30) MUST supersede the
        // later HP mismatch at t=3.0 (tick 90)!
        let mk = |tick: u32, sim_t: f64, hp: f32| ReplayFrame {
            tick,
            sim_t,
            player: Some(PlayerSnap {
                pos: Vec3::new(sim_t as f32, 0.0, 0.0),
                hp,
                hp_max: 150.0,
                ..PlayerSnap::default()
            }),
            ..ReplayFrame::default()
        };
        let mut r_ref = ReplayReader::from_frames(
            ReplayMetadata::default(),
            ReplayStaticWorld::default(),
            vec![mk(0, 0.0, 150.0), mk(60, 2.0, 150.0), mk(90, 3.0, 150.0)],
        )
        .unwrap();
        let mut r_cand = ReplayReader::from_frames(
            ReplayMetadata::default(),
            ReplayStaticWorld::default(),
            vec![
                mk(0, 0.0, 150.0),
                mk(30, 1.0, 150.0),
                mk(60, 2.0, 150.0),
                mk(90, 3.0, 100.0), // later gameplay HP divergence at t=3.0
            ],
        )
        .unwrap();
        let opts = DiffOpts {
            align_by_sim_t: true,
            max_sim_t_gap_secs: 0.15,
            ..DiffOpts::default()
        };
        let rep = diff_replays(&mut r_ref, &mut r_cand, opts).unwrap();
        assert!(rep.coverage_mismatch);
        assert_eq!(rep.hp_mismatch_count, 1);
        assert_eq!(rep.first_divergence_tick, Some(30));
        assert!(
            rep.reason.contains("unpaired candidate sample"),
            "expected earlier interior coverage gap to supersede HP mismatch, got: {}",
            rep.reason
        );
    }

    #[test]
    fn f046_r3_pre_alloc_string_amplification_and_legacy_world_dims() {
        // 1. A single 256 KiB interned tag referenced 200 times in frame 0 (would expand to 50 MiB
        //    if unchecked!) MUST be rejected by `decode_chunk_with_budget` BEFORE allocating past 1 MiB!
        let mut tables = StringTables::default();
        let mut interner = crate::types::StringTableBuilder::default();
        let f = ReplayFrame {
            tick: 0,
            sim_t: 0.0,
            player: Some(PlayerSnap {
                tags: vec!["amp".to_string(); 200],
                ..PlayerSnap::default()
            }),
            ..ReplayFrame::default()
        };
        let (raw, hash) = crate::codec::encode_chunk(
            std::slice::from_ref(&f),
            &[],
            &[],
            &mut tables,
            &mut interner,
        )
        .unwrap();
        // Replace the single interned tag entry with a 256 KiB string (exact string-amplification vector!).
        let tag_id = tables
            .tags
            .iter()
            .position(|s| s == "amp")
            .expect("tag interned");
        tables.tags[tag_id] = "S".repeat(256 * 1024);
        let err = crate::codec::decode_chunk_with_budget(
            &raw,
            &tables,
            Some((hash & 0xFFFF_FFFF) as u32),
            (16, 16),
            1024 * 1024,
        )
        .unwrap_err();
        assert!(matches!(err, ReplayError::Malformed(_)));
        assert!(err.to_string().contains("exceeds budget"));

        // 2. Legacy arena JSON deriving > MAX_WORLD_DIM tiles must be rejected cleanly.
        let huge_arena_json = r#"{"arena":{"size_u":100000.0},"frames":[{"t":0.0,"p":{"x":0,"z":0}}]}"#;
        let err_leg = import_legacy_str(huge_arena_json, "huge_arena").err().unwrap();
        assert!(matches!(err_leg, ReplayError::LegacyImport(_)));

        // 3. `ReplayReader::from_frames` rejects oversized world dimensions before fog alloc.
        let huge_world = ReplayStaticWorld {
            width: MAX_WORLD_DIM + 1,
            height: MAX_WORLD_DIM + 1,
            ..ReplayStaticWorld::default()
        };
        assert!(matches!(
            ReplayReader::from_frames(ReplayMetadata::default(), huge_world, vec![]),
            Err(ReplayError::Malformed(_))
        ));
    }

    #[test]
    fn f048_r3_nested_limits_and_poisoned_writer_never_writes_mismatched_header() {
        // 1. Nested u16 counts (overlay peaks, frontiers, player inventory, clr_rays) and OOB
        //    tile coordinates fail BEFORE committing state, leaving prior valid frames intact!
        let path = tmp_path("f048_r3_nested");
        let meta = ReplayMetadata {
            keyframe_interval: 1,
            ..ReplayMetadata::default()
        };
        let mut w = ReplayWriter::create(&path, meta, make_synthetic_world(16, 16)).unwrap();
        w.push_frame(&make_frame(0, 0.0)).unwrap();

        let mut bad_peaks = make_frame(1, 0.0);
        bad_peaks.map_overlay = Some(MapOverlaySnap {
            target: "pigking".to_string(),
            peaks: vec![MapPeak::default(); (u16::MAX as usize) + 1],
            ..MapOverlaySnap::default()
        });
        assert!(matches!(w.push_frame(&bad_peaks), Err(ReplayError::Malformed(_))));

        let mut bad_frontiers = make_frame(1, 0.0);
        bad_frontiers.map_overlay = Some(MapOverlaySnap {
            target: "pigking".to_string(),
            ranked_frontiers: vec![RankedFrontier::default(); (u16::MAX as usize) + 1],
            ..MapOverlaySnap::default()
        });
        assert!(matches!(
            w.push_frame(&bad_frontiers),
            Err(ReplayError::Malformed(_))
        ));

        let mut bad_inv = make_frame(1, 0.0);
        bad_inv.player.as_mut().unwrap().inventory =
            vec![InventoryItemSnap::default(); (u16::MAX as usize) + 1];
        assert!(matches!(w.push_frame(&bad_inv), Err(ReplayError::Malformed(_))));

        let mut bad_rays = make_frame(1, 0.0);
        bad_rays.player.as_mut().unwrap().clr_rays = vec![1.0; (u16::MAX as usize) + 1];
        assert!(matches!(w.push_frame(&bad_rays), Err(ReplayError::Malformed(_))));

        let mut bad_tile = make_frame(1, 0.0);
        bad_tile.tile_deltas = vec![TileDelta {
            tx: 16,
            ty: 0,
            new_tile: 2,
        }];
        assert!(matches!(w.push_frame(&bad_tile), Err(ReplayError::Malformed(_))));

        // Writer stayed uncorrupted after all pre-validation rejections: finish writes exact 1-tick replay!
        w.finish().unwrap();
        let mut r = ReplayReader::open(&path).unwrap();
        assert_eq!(r.total_ticks(), 1);
        assert_eq!(r.frame_at(0).unwrap().tick, 0);
        let _ = std::fs::remove_file(&path);

        // 2. Unrecoverable flush failure (single frame raw wire exceeds chunk raw limit while
        //    decoded heap fits) poisons writer so `push_frame` & `finish` both fail!
        let path_p = tmp_path("f048_r3_poison");
        let mut wp = ReplayWriter::create(
            &path_p,
            ReplayMetadata {
                keyframe_interval: 1,
                ..ReplayMetadata::default()
            },
            make_synthetic_world(16, 16),
        )
        .unwrap();
        wp.set_max_chunk_raw_bytes_for_test(4096);
        wp.push_frame(&make_frame(0, 0.0)).unwrap();
        let mut huge_wire = make_frame(1, 0.0);
        huge_wire.events.push(ReplayEvent {
            tick: 1,
            sim_t: 0.033,
            kind: EventKind::Note,
            detail: "A".repeat(8192),
            ..ReplayEvent::default()
        });
        assert!(matches!(wp.push_frame(&huge_wire), Err(ReplayError::Malformed(_))));
        assert!(matches!(wp.push_frame(&make_frame(2, 0.0)), Err(ReplayError::Malformed(_))));
        assert!(matches!(wp.finish(), Err(ReplayError::Malformed(_))));
        let _ = std::fs::remove_file(&path_p);
    }

    #[test]
    fn f049_r3_headerless_native_jsonl_latches_and_detects_lights_events_markers() {
        let f0_json = serde_json::to_string(&make_frame(0, 0.0)).unwrap();

        // 1. Headerless native frame on line 1 + valid sparse row carrying `tick`, `sim_t`, and
        //    `lights` on line 2 must be preserved (NOT silently dropped!).
        let valid_two = format!("{f0_json}\n{{\"tick\":1,\"sim_t\":0.033,\"lights\":[]}}\n");
        let mut r = import_legacy_str(&valid_two, "headerless_valid").unwrap();
        assert_eq!(r.total_ticks(), 2);
        assert_eq!(r.frame_by_index(1).unwrap().tick, 1);

        // 2. Headerless native frame on line 1 latches `is_native_jsonl = true` so a subsequent
        //    malformed line with NO native markers at all fails loudly with line 2!
        let malformed_after_latch = format!("{f0_json}\n{{\"tick\":\"bad\",\"sim_t\":0.033}}\n");
        let err_latch = import_legacy_str(&malformed_after_latch, "latched_bad")
            .err()
            .unwrap();
        assert!(matches!(err_latch, ReplayError::LegacyImport(_)));
        assert!(err_latch.to_string().contains("line 2"), "got: {err_latch}");

        // 3. Even on line 1, partial/malformed records carrying only `lights` or `events` fail!
        let bad_lights = "{\"lights\":[]}\n";
        let err_l = import_legacy_str(bad_lights, "bad_lights").err().unwrap();
        assert!(matches!(err_l, ReplayError::LegacyImport(_)));
        assert!(err_l.to_string().contains("line 1"), "got: {err_l}");

        let bad_events = "{\"tick\":0,\"sim_t\":0.0,\"events\":\"not_an_array\"}\n";
        let err_ev = import_legacy_str(bad_events, "bad_events").err().unwrap();
        assert!(matches!(err_ev, ReplayError::LegacyImport(_)));
        assert!(err_ev.to_string().contains("line 1"), "got: {err_ev}");
    }

    #[test]
    fn f063_r3_replay_version_v2_rejects_v1_as_unsupported_version() {
        use byteorder::{LittleEndian, WriteBytesExt};

        assert_eq!(REPLAY_VERSION, 2);
        let path = tmp_path("f063_v2");
        let mut w = ReplayWriter::create(
            &path,
            ReplayMetadata::default(),
            make_synthetic_world(16, 16),
        )
        .unwrap();
        w.push_frame(&make_frame(0, 0.0)).unwrap();
        w.finish().unwrap();

        assert_eq!(ReplayReader::open(&path).unwrap().total_ticks(), 1);

        // Patch version u16 at bytes 8..10 back to legacy v1 -> explicit UnsupportedVersion(1)!
        let mut raw = std::fs::read(&path).unwrap();
        (&mut raw[8..10]).write_u16::<LittleEndian>(1).unwrap();
        std::fs::write(&path, &raw).unwrap();
        assert!(matches!(
            ReplayReader::open(&path),
            Err(ReplayError::UnsupportedVersion(1))
        ));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn f066_r3_in_memory_strided_checkpoints_budget_and_tile_bounds() {
        // 1. Out-of-bounds tile delta rejected before accumulation.
        let mut oob = make_frame(0, 0.0);
        oob.tile_deltas = vec![TileDelta {
            tx: 16,
            ty: 0,
            new_tile: 2,
        }];
        assert!(matches!(
            ReplayReader::from_frames(
                ReplayMetadata::default(),
                make_synthetic_world(16, 16),
                vec![oob],
            ),
            Err(ReplayError::Malformed(_))
        ));

        // 2. keyframe_interval=1 with 360 distinct tile edits reconstructs exact cumulative
        //    terrain across strided in-memory checkpoints without quadratic cloning.
        let world = make_synthetic_world(32, 32);
        let frames: Vec<ReplayFrame> = (0..360u32)
            .map(|t| {
                let mut f = make_frame(t, 0.0);
                f.tile_deltas = vec![TileDelta {
                    tx: (t % 32) as u16,
                    ty: ((t / 32) % 32) as u16,
                    new_tile: ((t % 12) + 2) as u16,
                }];
                f
            })
            .collect();
        let meta = ReplayMetadata {
            keyframe_interval: 1,
            ..ReplayMetadata::default()
        };
        let mut r = ReplayReader::from_frames(meta.clone(), world.clone(), frames.clone()).unwrap();
        assert_eq!(r.chunk_count(), 360);
        assert_eq!(r.tile_overrides_at(0).unwrap().len(), 1);
        assert_eq!(r.tile_overrides_at(149).unwrap().len(), 150);
        assert_eq!(r.tile_overrides_at(150).unwrap().len(), 151);
        assert_eq!(r.tile_overrides_at(359).unwrap().len(), 360);

        // 3. Aggregate checkpoint budget fails fast BEFORE cloning oversized checkpoints!
        assert!(matches!(
            ReplayReader::from_frames_with_checkpoint_budget(meta, world, frames, 512),
            Err(ReplayError::Malformed(_))
        ));
    }

    #[test]
    fn f019_r4_out_of_tolerance_nearest_candidate_does_not_mask_earlier_gap() {
        // Exact Round 4 repro: ref [0, 2, 4] vs cand [0, 1, 4] with tol 0.15.
        // Ref at t=2 selects cand at t=1 (gap 1.0 > 0.15) — must NOT mark cand[1] matched,
        // so the earlier uncovered candidate at t=1 (tick 30) supersedes the t=2 divergence!
        let mk = |tick: u32, sim_t: f64| ReplayFrame {
            tick,
            sim_t,
            player: Some(PlayerSnap {
                pos: Vec3::new(sim_t as f32, 0.0, 0.0),
                ..PlayerSnap::default()
            }),
            ..ReplayFrame::default()
        };
        let mut r_ref = ReplayReader::from_frames(
            ReplayMetadata::default(),
            ReplayStaticWorld::default(),
            vec![mk(0, 0.0), mk(60, 2.0), mk(120, 4.0)],
        )
        .unwrap();
        let mut r_cand = ReplayReader::from_frames(
            ReplayMetadata::default(),
            ReplayStaticWorld::default(),
            vec![mk(0, 0.0), mk(30, 1.0), mk(120, 4.0)],
        )
        .unwrap();
        let opts = DiffOpts {
            align_by_sim_t: true,
            max_sim_t_gap_secs: 0.15,
            ..DiffOpts::default()
        };
        let rep = diff_replays(&mut r_ref, &mut r_cand, opts.clone()).unwrap();
        assert!(rep.coverage_mismatch);
        assert_eq!(rep.first_divergence_tick, Some(30));
        assert!(
            rep.reason.contains("unpaired candidate sample") && rep.reason.contains("1.000s"),
            "expected earlier t=1.0 uncovered candidate to supersede t=2.0 ref gap, got: {}",
            rep.reason
        );

        // Symmetric check: ref [0, 1, 4] vs cand [0, 2, 4] -> earlier ref gap at t=1.0 (tick 30) wins!
        let mut r_ref2 = ReplayReader::from_frames(
            ReplayMetadata::default(),
            ReplayStaticWorld::default(),
            vec![mk(0, 0.0), mk(30, 1.0), mk(120, 4.0)],
        )
        .unwrap();
        let mut r_cand2 = ReplayReader::from_frames(
            ReplayMetadata::default(),
            ReplayStaticWorld::default(),
            vec![mk(0, 0.0), mk(60, 2.0), mk(120, 4.0)],
        )
        .unwrap();
        let rep2 = diff_replays(&mut r_ref2, &mut r_cand2, opts).unwrap();
        assert!(rep2.coverage_mismatch);
        assert_eq!(rep2.first_divergence_tick, Some(30));
    }

    #[test]
    fn f018_r4_missing_player_flagged_distinctly_from_hp_delta() {
        let mk_player = |tick: u32, hp: f32| ReplayFrame {
            tick,
            sim_t: tick as f64 / 30.0,
            player: Some(PlayerSnap {
                hp,
                hp_max: 150.0,
                ..PlayerSnap::default()
            }),
            ..ReplayFrame::default()
        };
        let mk_no_player = |tick: u32| ReplayFrame {
            tick,
            sim_t: tick as f64 / 30.0,
            player: None,
            ..ReplayFrame::default()
        };

        let mut r_ref = ReplayReader::from_frames(
            ReplayMetadata::default(),
            ReplayStaticWorld::default(),
            vec![mk_player(0, 150.0), mk_player(1, 0.0)],
        )
        .unwrap();
        let mut r_cand = ReplayReader::from_frames(
            ReplayMetadata::default(),
            ReplayStaticWorld::default(),
            vec![mk_no_player(0), mk_no_player(1)],
        )
        .unwrap();
        let rep = diff_replays(&mut r_ref, &mut r_cand, DiffOpts::default()).unwrap();
        assert_eq!(rep.player_presence_mismatch_count, 2);
        assert!(rep.per_tick[0].player_presence_mismatch);
        assert!(!rep.per_tick[0].hp_match);
        assert!((rep.per_tick[0].player_hp_err - 150.0).abs() < 1e-4);
        // Even when player HP was 0.0, presence mismatch is unambiguously flagged!
        assert!(rep.per_tick[1].player_presence_mismatch);
        assert!(!rep.per_tick[1].hp_match);
    }

    #[test]
    fn f046_r4_peak_live_decode_budget_and_json_u64_width_wrapping() {
        // 1. Single-frame 800 KiB chunk decodes cleanly under a 1 MiB cap because final frame is MOVED.
        let mut tables = StringTables::default();
        let mut interner = crate::types::StringTableBuilder::default();
        let f0 = ReplayFrame {
            tick: 0,
            sim_t: 0.0,
            player: Some(PlayerSnap {
                tags: vec!["A".repeat(700 * 1024)],
                ..PlayerSnap::default()
            }),
            ..ReplayFrame::default()
        };
        let f1 = ReplayFrame {
            tick: 1,
            sim_t: 0.033,
            player: Some(PlayerSnap {
                tags: vec!["B".repeat(100 * 1024)],
                ..PlayerSnap::default()
            }),
            ..ReplayFrame::default()
        };
        let (raw_one, h_one) = crate::codec::encode_chunk(
            std::slice::from_ref(&f0),
            &[],
            &[],
            &mut tables,
            &mut interner,
        )
        .unwrap();
        let decoded_one = crate::codec::decode_chunk_with_budget(
            &raw_one,
            &tables,
            Some((h_one & 0xFFFF_FFFF) as u32),
            (16, 16),
            1024 * 1024,
        )
        .unwrap();
        assert_eq!(decoded_one.frames.len(), 1);

        // 2. Two-frame chunk [700 KiB, 100 KiB]: final sum is 800 KiB <= 1 MiB, BUT cloning f0
        //    peaks at 1.4 MiB > 1 MiB -> decode_chunk_with_budget MUST reject BEFORE cloning!
        let (raw_two, h_two) = crate::codec::encode_chunk(
            &[f0.clone(), f1.clone()],
            &[],
            &[],
            &mut tables,
            &mut interner,
        )
        .unwrap();
        let err_peak = crate::codec::decode_chunk_with_budget(
            &raw_two,
            &tables,
            Some((h_two & 0xFFFF_FFFF) as u32),
            (16, 16),
            1024 * 1024,
        )
        .unwrap_err();
        assert!(matches!(err_peak, ReplayError::Malformed(_)));
        assert!(err_peak.to_string().contains("peak heap"));

        // 3. ReplayWriter with the exact same 1 MiB cap auto-flushes [f0] into chunk 0 and [f1]
        //    into chunk 1 so peak live memory during decode stays strictly <= 1 MiB!
        let path = tmp_path("f046_r4_peak_split");
        let mut w = ReplayWriter::create(
            &path,
            ReplayMetadata {
                keyframe_interval: 150,
                ..ReplayMetadata::default()
            },
            make_synthetic_world(16, 16),
        )
        .unwrap();
        w.set_max_chunk_decoded_bytes_for_test(1024 * 1024);
        w.push_frame(&f0).unwrap();
        w.push_frame(&f1).unwrap();
        w.finish().unwrap();
        let mut r = ReplayReader::open(&path).unwrap();
        assert_eq!(r.chunk_count(), 2);
        assert_eq!(r.frame_at(0).unwrap().tick, 0);
        assert_eq!(r.frame_at(1).unwrap().tick, 1);
        let _ = std::fs::remove_file(&path);

        // 4. Legacy JSONL `type:"meta"` with wrapped u32 width `4294967312` (`2^32 + 16`)
        //    must be rejected cleanly instead of narrowing to 16!
        let wrapped_meta = concat!(
            "{\"type\":\"meta\",\"meta\":{\"label\":\"bad\",\"world_source\":\"sim\"},\"width\":4294967312,\"height\":16}\n",
            "{\"tick\":0,\"sim_t\":0.0}\n"
        );
        let err_wrap = import_legacy_str(wrapped_meta, "wrapped_width").err().unwrap();
        assert!(matches!(err_wrap, ReplayError::LegacyImport(_)));
        assert!(err_wrap.to_string().contains("4294967312"), "got: {err_wrap}");
    }

    #[test]
    fn f049_r4_headerless_minimal_tick_sim_t_first_frame_preserved_and_latches() {
        // Exact Round 4 repro: minimal `{tick: 0, sim_t: 0.0}` followed by tick 1 with events
        // must preserve BOTH tick 0 and tick 1 (never silently drop tick 0)!
        let minimal_then_marked =
            "{\"tick\":0,\"sim_t\":0.0}\n{\"tick\":1,\"sim_t\":0.033,\"events\":[]}\n";
        let mut r = import_legacy_str(minimal_then_marked, "minimal_native").unwrap();
        assert_eq!(r.total_ticks(), 2);
        assert_eq!(r.frame_by_index(0).unwrap().tick, 0);
        assert_eq!(r.frame_by_index(1).unwrap().tick, 1);

        // Minimal initial frame also latches native mode so a following malformed line fails at line 2!
        let minimal_then_bad = "{\"tick\":0,\"sim_t\":0.0}\n{\"broken\":true}\n";
        let err = import_legacy_str(minimal_then_bad, "minimal_bad").err().unwrap();
        assert!(matches!(err, ReplayError::LegacyImport(_)));
        assert!(err.to_string().contains("line 2"), "got: {err}");
    }

    #[test]
    fn f018_r5_matched_entity_drifts_recorded_per_prefab() {
        let mk_e = |guid: u32, prefab: &str, x: f32| EntitySnap {
            guid: Guid(guid),
            prefab: prefab.to_string(),
            pos: Vec3::new(x, 0.0, 0.0),
            ..EntitySnap::default()
        };
        let rf = ReplayFrame {
            tick: 170,
            sim_t: 170.0 / 30.0,
            entities: vec![
                mk_e(10, "log", 1.0),
                mk_e(20, "evergreen_short", 5.0),
                mk_e(30, "carrot", 9.0),
            ],
            ..ReplayFrame::default()
        };
        let cf = ReplayFrame {
            tick: 170,
            sim_t: 170.0 / 30.0,
            entities: vec![
                mk_e(10, "log", 3.5),             // 2.5u log fling
                mk_e(20, "evergreen_short", 7.0), // 2.0u non-log drift!
                mk_e(30, "carrot", 9.0),          // 0.0u unchanged -> must NOT be recorded!
            ],
            ..ReplayFrame::default()
        };

        // F-084: default `record_matched_drifts == false` records ZERO drift structs!
        let td_default = compare_frames(&rf, &cf, &DiffOpts::default());
        assert!(td_default.matched_entity_drifts.is_empty());
        assert!(td_default.diverged);

        // Opt-in `record_matched_drifts == true` records ONLY drifted entities (> mob_pos_epsilon).
        let opts = DiffOpts {
            mob_pos_epsilon: 0.25,
            record_matched_drifts: true,
            ..DiffOpts::default()
        };
        let td = compare_frames(&rf, &cf, &opts);
        assert_eq!(
            td.matched_entity_drifts.len(),
            2,
            "unchanged 0-drift carrot must not be retained in matched_entity_drifts"
        );
        let log_drift = td
            .matched_entity_drifts
            .iter()
            .find(|d| d.prefab == "log" && d.guid == 10)
            .unwrap();
        let tree_drift = td
            .matched_entity_drifts
            .iter()
            .find(|d| d.prefab == "evergreen_short" && d.guid == 20)
            .unwrap();
        assert!((log_drift.pos_err - 2.5).abs() < 1e-4);
        assert!((tree_drift.pos_err - 2.0).abs() < 1e-4);

        // F-018: NaN entity coordinates MUST flag divergence AND record NaN drift!
        let cf_nan = ReplayFrame {
            tick: 170,
            sim_t: 170.0 / 30.0,
            entities: vec![
                mk_e(10, "log", 1.0),
                mk_e(20, "evergreen_short", f32::NAN),
                mk_e(30, "carrot", 9.0),
            ],
            ..ReplayFrame::default()
        };
        let td_nan = compare_frames(&rf, &cf_nan, &opts);
        assert!(td_nan.diverged, "NaN entity coordinate must flag divergence");
        assert!(td_nan.max_mob_pos_err.is_nan());
        assert!(td_nan.detail.contains("non-finite"));
        assert_eq!(td_nan.matched_entity_drifts.len(), 1);
        assert_eq!(td_nan.matched_entity_drifts[0].prefab, "evergreen_short");
        assert!(td_nan.matched_entity_drifts[0].pos_err.is_nan());

        // End-to-end `diff_replays` also surfaces NaN as first_divergence_tick!
        let mut r_ref = ReplayReader::from_frames(
            ReplayMetadata::default(),
            ReplayStaticWorld::default(),
            vec![rf],
        )
        .unwrap();
        let mut r_cand = ReplayReader::from_frames(
            ReplayMetadata::default(),
            ReplayStaticWorld::default(),
            vec![cf_nan],
        )
        .unwrap();
        let rep_nan = diff_replays(&mut r_ref, &mut r_cand, opts).unwrap();
        assert_eq!(rep_nan.first_divergence_tick, Some(170));
        assert!(rep_nan.max_mob_pos_err.is_nan());
    }

    #[test]
    fn f077_and_f046_r5_shrinking_entities_growing_player_and_dropped_vec_capacity() {
        // 1. Exact F-077 ratio (48/48/128 -> scaled 480 KiB / 480 KiB / 1280 KiB for fast zero-churn
        //    unit tests): frame 0 has 480 KiB repeated interned entity tags and no player; frame 1
        //    removes all entities and adds 480 KiB repeated interned player tags.
        let cap_bytes = 1280 * 1024;
        let unit_tag = "T".repeat(16 * 1024); // 16 KiB interned once -> tiny wire size!
        let f0 = ReplayFrame {
            tick: 0,
            sim_t: 0.0,
            player: None,
            entities: vec![EntitySnap {
                guid: Guid(1),
                prefab: "spider".to_string(),
                tags: vec![unit_tag.clone(); 30], // 480 KiB
                ..EntitySnap::default()
            }],
            ..ReplayFrame::default()
        };
        let f1 = ReplayFrame {
            tick: 1,
            sim_t: 1.0 / 30.0,
            player: Some(PlayerSnap {
                tags: vec![unit_tag; 30], // 480 KiB
                ..PlayerSnap::default()
            }),
            entities: Vec::new(),
            ..ReplayFrame::default()
        };

        // First confirm an unsplit 2-frame chunk would indeed exceed the simultaneous 1280 KiB peak!
        let mut raw_tables = StringTables::default();
        let mut raw_interner = crate::types::StringTableBuilder::default();
        let (unsplit_raw, unsplit_hash) = crate::codec::encode_chunk(
            &[f0.clone(), f1.clone()],
            &[],
            &[],
            &mut raw_tables,
            &mut raw_interner,
        )
        .unwrap();
        assert!(matches!(
            crate::codec::decode_chunk_with_budget(
                &unsplit_raw,
                &raw_tables,
                Some((unsplit_hash & 0xFFFF_FFFF) as u32),
                (16, 16),
                cap_bytes,
            ),
            Err(ReplayError::Malformed(_))
        ));

        // Now verify ReplayWriter with the exact same 1280 KiB budget auto-splits [f0, f1] into
        // 2 single-frame chunks so ReplayReader::open decodes BOTH ticks cleanly!
        let path_77 = tmp_path("f077_shrink_grow");
        let mut w = ReplayWriter::create(
            &path_77,
            ReplayMetadata {
                keyframe_interval: 150,
                ..ReplayMetadata::default()
            },
            make_synthetic_world(16, 16),
        )
        .unwrap();
        w.set_max_chunk_decoded_bytes_for_test(cap_bytes);
        w.push_frame(&f0).unwrap();
        w.push_frame(&f1).unwrap();
        w.finish().unwrap();

        let mut r = ReplayReader::open(&path_77).unwrap();
        assert_eq!(r.total_ticks(), 2);
        assert_eq!(
            r.chunk_count(),
            2,
            "writer must auto-split 480KiB-ent -> 480KiB-player into 2 chunks under 1280 KiB cap"
        );
        assert_eq!(r.frame_at(0).unwrap().entities.len(), 1);
        assert!(r.frame_at(0).unwrap().player.is_none());
        assert!(r.frame_at(1).unwrap().entities.is_empty());
        assert_eq!(r.frame_at(1).unwrap().player.as_ref().unwrap().tags.len(), 30);
        let _ = std::fs::remove_file(&path_77);

        // 2. F-085: inspect ACTUAL working `cur` capacities on the FINAL MOVED frame (not a
        //    cloned intermediate frame!) for both full shrink AND partial shrink, plus a tight
        //    3-frame budget that FAILS if retained working Vec capacity were left unfreed!
        let mut tables = StringTables::default();
        let mut interner = crate::types::StringTableBuilder::default();
        let t0 = ReplayFrame {
            tick: 0,
            sim_t: 0.0,
            player: Some(PlayerSnap {
                sg_state: "S".repeat(64 * 1024),
                anim: "A".repeat(64 * 1024),
                tags: vec!["X".repeat(64 * 1024)],
                ..PlayerSnap::default()
            }),
            entities: (0..2_000u32)
                .map(|i| EntitySnap {
                    guid: Guid(100 + i),
                    prefab: "spider".to_string(),
                    ..EntitySnap::default()
                })
                .collect(),
            events: (0..2_000u32)
                .map(|i| ReplayEvent {
                    tick: 0,
                    sim_t: 0.0,
                    kind: EventKind::Note,
                    detail: format!("ev_{i}"),
                    ..ReplayEvent::default()
                })
                .collect(),
            ..ReplayFrame::default()
        };
        let t1_empty = ReplayFrame {
            tick: 1,
            sim_t: 0.033,
            player: Some(PlayerSnap {
                sg_state: "idle".to_string(),
                anim: "idle_loop".to_string(),
                tags: vec!["player".to_string()],
                ..PlayerSnap::default()
            }),
            entities: Vec::new(),
            events: Vec::new(),
            ..ReplayFrame::default()
        };

        // 2a. Final MOVED frame after full shrink -> working `cur.{events,entities}` MUST have capacity == 0!
        let (raw_full_shrink, h_fs) = crate::codec::encode_chunk(
            &[t0.clone(), t1_empty.clone()],
            &[],
            &[],
            &mut tables,
            &mut interner,
        )
        .unwrap();
        let dec_fs = crate::codec::decode_chunk(
            &raw_full_shrink,
            &tables,
            Some((h_fs & 0xFFFF_FFFF) as u32),
            (16, 16),
        )
        .unwrap();
        assert_eq!(dec_fs.frames.len(), 2);
        assert_eq!(
            dec_fs.frames[1].events.capacity(),
            0,
            "final moved frame must have dropped working events capacity"
        );
        assert_eq!(
            dec_fs.frames[1].entities.capacity(),
            0,
            "final moved frame must have dropped working entities capacity"
        );

        // 2b. Final MOVED frame after partial shrink (2000 -> 10 entities, 2000 -> 0 events)
        //     -> working `cur.entities` MUST shrink from 2000 down to 10!
        let t1_partial = ReplayFrame {
            tick: 1,
            sim_t: 0.033,
            player: t1_empty.player.clone(),
            entities: t0.entities[..10].to_vec(),
            events: Vec::new(),
            ..ReplayFrame::default()
        };
        let (raw_part, h_part) = crate::codec::encode_chunk(
            &[t0.clone(), t1_partial.clone()],
            &[],
            &[],
            &mut tables,
            &mut interner,
        )
        .unwrap();
        let dec_part = crate::codec::decode_chunk(
            &raw_part,
            &tables,
            Some((h_part & 0xFFFF_FFFF) as u32),
            (16, 16),
        )
        .unwrap();
        assert_eq!(dec_part.frames[1].entities.len(), 10);
        assert_eq!(
            dec_part.frames[1].entities.capacity(),
            10,
            "final moved frame must shrink working entities capacity from 2000 to 10"
        );
        assert_eq!(dec_part.frames[1].events.capacity(), 0);

        // 2c. Tight 3-frame budget distinguishing released vs retained storage:
        //     p0 = ~640 KiB (2000 ents ~288 KiB + 2000 events ~176 KiB + 192 KiB player strings)
        //     p1 = ~2 KiB (partial shrink to 10 ents, 0 events, tiny strings)
        //     p2 = ~480 KiB (10 ents + 480 KiB new event detail)
        //     True peak at p0 clone = 2 * b0 (~1280 KiB); peak at p2 decode = b0 + b1 + b1 + b2 (~1124 KiB).
        //     If p0's 288 KiB entity Vec OR 176 KiB event Vec capacity were retained across p1 -> p2,
        //     p2 decode would hit ~1412 KiB (or ~1300 KiB) > `tight_cap` (`2 * b0 + 4096`) and FAIL!
        let t2_grow = ReplayFrame {
            tick: 2,
            sim_t: 0.066,
            player: t1_partial.player.clone(),
            entities: t1_partial.entities.clone(),
            events: vec![ReplayEvent {
                tick: 2,
                sim_t: 0.066,
                kind: EventKind::Note,
                detail: "Z".repeat(480 * 1024),
                ..ReplayEvent::default()
            }],
            ..ReplayFrame::default()
        };
        let (raw_3, h_3) = crate::codec::encode_chunk(
            &[t0.clone(), t1_partial.clone(), t2_grow.clone()],
            &[],
            &[],
            &mut tables,
            &mut interner,
        )
        .unwrap();
        let b0 = crate::codec::estimate_frame_heap_bytes(&t0);
        let b1 = crate::codec::estimate_frame_heap_bytes(&t1_partial);
        let b2 = crate::codec::estimate_frame_heap_bytes(&t2_grow);
        let tight_cap = (b0 * 2).saturating_add(4096);
        assert!(
            b0 + b1 + b1 + b2 < tight_cap,
            "clean released peak must fit under tight_cap"
        );
        let unfreed_ents_bytes = 1990 * std::mem::size_of::<EntitySnap>();
        assert!(
            b0 + b1 + b1 + b2 + unfreed_ents_bytes > tight_cap,
            "test budget must reject unfreed entity backing capacity"
        );
        let dec_3 = crate::codec::decode_chunk_with_budget(
            &raw_3,
            &tables,
            Some((h_3 & 0xFFFF_FFFF) as u32),
            (16, 16),
            tight_cap,
        )
        .unwrap();
        assert_eq!(dec_3.frames.len(), 3);
        assert_eq!(dec_3.frames[2].entities.capacity(), 10);
        assert_eq!(dec_3.frames[2].events.len(), 1);
    }

    #[test]
    fn f077_r6_duplicate_entity_guids_rejected_in_writer_reader_and_from_frames() {
        // 1. Small duplicate-GUID fixture rejected BEFORE committing state in ReplayWriter,
        //    in ReplayReader::from_frames, AND in decode_chunk!
        let dup_frame = ReplayFrame {
            tick: 0,
            sim_t: 0.0,
            entities: vec![
                EntitySnap {
                    guid: Guid(42),
                    prefab: "spider".to_string(),
                    tags: vec!["heavy".repeat(1024)],
                    ..EntitySnap::default()
                },
                EntitySnap {
                    guid: Guid(42),
                    prefab: "spider".to_string(),
                    ..EntitySnap::default()
                },
            ],
            ..ReplayFrame::default()
        };

        // Writer rejects before committing state (prior valid tick stays intact).
        let path = tmp_path("f077_dup_guid");
        let mut w = ReplayWriter::create(
            &path,
            ReplayMetadata::default(),
            make_synthetic_world(16, 16),
        )
        .unwrap();
        let mut dup_t1 = dup_frame.clone();
        dup_t1.tick = 1;
        dup_t1.sim_t = 0.033;
        w.push_frame(&make_frame(0, 0.0)).unwrap();
        let err_w = w.push_frame(&dup_t1).unwrap_err();
        assert!(matches!(err_w, ReplayError::Malformed(_)));
        assert!(err_w.to_string().contains("duplicate entity"), "got: {err_w}");
        w.finish().unwrap();
        assert_eq!(ReplayReader::open(&path).unwrap().total_ticks(), 1);
        let _ = std::fs::remove_file(&path);

        // `ReplayReader::from_frames` rejects duplicate GUIDs.
        let err_mem = ReplayReader::from_frames(
            ReplayMetadata::default(),
            make_synthetic_world(16, 16),
            vec![dup_frame.clone()],
        )
        .err()
        .unwrap();
        assert!(matches!(err_mem, ReplayError::Malformed(_)));
        assert!(err_mem.to_string().contains("duplicate entity"));

        // `decode_chunk` rejects a crafted binary chunk with duplicate GUIDs (both 1-frame and 3-frame!).
        let light_frame = |tick: u32| ReplayFrame {
            tick,
            sim_t: tick as f64 / 30.0,
            entities: vec![EntitySnap {
                guid: Guid(42),
                prefab: "spider".to_string(),
                ..EntitySnap::default()
            }],
            ..ReplayFrame::default()
        };
        let mut tables = StringTables::default();
        let mut interner = crate::types::StringTableBuilder::default();
        let (raw_dup3, h_dup3) = crate::codec::encode_chunk(
            &[dup_frame, light_frame(1), light_frame(2)],
            &[],
            &[],
            &mut tables,
            &mut interner,
        )
        .unwrap();
        let err_dec = crate::codec::decode_chunk(
            &raw_dup3,
            &tables,
            Some((h_dup3 & 0xFFFF_FFFF) as u32),
            (16, 16),
        )
        .unwrap_err();
        assert!(matches!(err_dec, ReplayError::Malformed(_)));
        assert!(err_dec.to_string().contains("duplicate entity"));
    }

    #[test]
    fn f084_r6_multi_chunk_diff_drifts_opt_in_and_bounded() {
        // Multi-chunk 320-tick replay with 50 unchanged entities + 1 drifted entity on tick 200:
        // default diff retains 0 drift structs; opt-in retains ONLY the 1 drifted entity!
        let mut ref_frames = Vec::with_capacity(320);
        let mut cand_frames = Vec::with_capacity(320);
        for t in 0..320u32 {
            let entities: Vec<EntitySnap> = (0..50u32)
                .map(|i| EntitySnap {
                    guid: Guid(1000 + i),
                    prefab: "evergreen".to_string(),
                    pos: Vec3::new(i as f32, 0.0, 0.0),
                    ..EntitySnap::default()
                })
                .collect();
            let rf = ReplayFrame {
                tick: t,
                sim_t: t as f64 / 30.0,
                entities: entities.clone(),
                ..ReplayFrame::default()
            };
            let mut cf = rf.clone();
            if t == 200 {
                cf.entities[7].pos.x += 1.5;
            }
            ref_frames.push(rf);
            cand_frames.push(cf);
        }
        let mut r_ref = ReplayReader::from_frames(
            ReplayMetadata {
                keyframe_interval: 100,
                ..ReplayMetadata::default()
            },
            ReplayStaticWorld::default(),
            ref_frames,
        )
        .unwrap();
        let mut r_cand = ReplayReader::from_frames(
            ReplayMetadata {
                keyframe_interval: 100,
                ..ReplayMetadata::default()
            },
            ReplayStaticWorld::default(),
            cand_frames,
        )
        .unwrap();
        assert_eq!(r_ref.chunk_count(), 4);

        let rep_default = diff_replays(&mut r_ref, &mut r_cand, DiffOpts::default()).unwrap();
        assert_eq!(rep_default.first_divergence_tick, Some(200));
        assert!(rep_default
            .per_tick
            .iter()
            .all(|td| td.matched_entity_drifts.is_empty()));

        let rep_opt = diff_replays(
            &mut r_ref,
            &mut r_cand,
            DiffOpts {
                record_matched_drifts: true,
                mob_pos_epsilon: 0.25,
                ..DiffOpts::default()
            },
        )
        .unwrap();
        let total_recorded: usize = rep_opt
            .per_tick
            .iter()
            .map(|td| td.matched_entity_drifts.len())
            .sum();
        assert_eq!(total_recorded, 1);
        assert_eq!(rep_opt.per_tick[200].matched_entity_drifts[0].guid, 1007);
        assert!(!rep_opt.matched_drifts_truncated);
    }

    #[test]
    fn f084_and_f089_r7_byte_budgeted_drifts_and_non_finite_diagnostics_across_chunks() {
        // Multi-chunk 240-tick replay with 20 entities carrying 8 KiB prefab names each!
        let long_prefab = "P".repeat(8 * 1024);
        let mut ref_frames = Vec::with_capacity(240);
        let mut cand_drift_frames = Vec::with_capacity(240);
        let mut cand_nan_frames = Vec::with_capacity(240);
        for t in 0..240u32 {
            let entities: Vec<EntitySnap> = (0..20u32)
                .map(|i| EntitySnap {
                    guid: Guid(100 + i),
                    prefab: long_prefab.clone(),
                    pos: Vec3::new(i as f32, 0.0, 0.0),
                    ..EntitySnap::default()
                })
                .collect();
            let rf = ReplayFrame {
                tick: t,
                sim_t: t as f64 / 30.0,
                entities: entities.clone(),
                ..ReplayFrame::default()
            };
            let mut cf_drift = rf.clone();
            for e in &mut cf_drift.entities {
                e.pos.x += 2.0;
            }
            let mut cf_nan = rf.clone();
            for e in &mut cf_nan.entities {
                e.pos.x = f32::NAN;
            }
            ref_frames.push(rf);
            cand_drift_frames.push(cf_drift);
            cand_nan_frames.push(cf_nan);
        }

        let mk_reader = |frames: Vec<ReplayFrame>| {
            ReplayReader::from_frames(
                ReplayMetadata {
                    keyframe_interval: 60,
                    ..ReplayMetadata::default()
                },
                ReplayStaticWorld::default(),
                frames,
            )
            .unwrap()
        };

        // 1. F-084: 240 * 20 = 4,800 drifts * 8 KiB = ~38 MiB (well under 100k count cap,
        //    but > 64 KiB byte cap!). Byte budget stops cloning BEFORE exceeding 64 KiB!
        let mut r_ref = mk_reader(ref_frames.clone());
        let mut r_drift = mk_reader(cand_drift_frames);
        assert_eq!(r_ref.chunk_count(), 4);
        let drift_budget = crate::diff::DiffReportBudget {
            drifts_remaining_count: MAX_RECORDED_MATCHED_DRIFTS,
            drifts_remaining_bytes: 64 * 1024,
            ..crate::diff::DiffReportBudget::default()
        };
        let rep_drift = crate::diff::diff_replays_with_budget(
            &mut r_ref,
            &mut r_drift,
            DiffOpts {
                record_matched_drifts: true,
                mob_pos_epsilon: 0.25,
                ..DiffOpts::default()
            },
            drift_budget,
        )
        .unwrap();
        assert!(rep_drift.matched_drifts_truncated);
        let total_drift_bytes: usize = rep_drift
            .per_tick
            .iter()
            .flat_map(|td| td.matched_entity_drifts.iter())
            .map(|d| std::mem::size_of::<MatchedEntityDrift>() + d.prefab.len())
            .sum();
        assert!(
            total_drift_bytes <= 64 * 1024,
            "recorded drift bytes {total_drift_bytes} exceeded 64 KiB cap"
        );
        assert!(total_drift_bytes > 0);

        // 2. F-089: Default path (`record_matched_drifts: false`) on 240 ticks * 20 NaN entities
        //    with 8 KiB prefabs MUST keep total retained diagnostic bytes (detail + entity labels)
        //    STRICTLY <= the exact 8 KiB budget while counting all 4,800 invalid entities and
        //    leaving exhausted ticks with zero-capacity empty detail strings!
        let mut r_ref2 = mk_reader(ref_frames.clone());
        let mut r_nan = mk_reader(cand_nan_frames);
        const DIAG_CAP: usize = 8 * 1024;
        let diag_budget = crate::diff::DiffReportBudget {
            detail_remaining_bytes: DIAG_CAP,
            ..crate::diff::DiffReportBudget::default()
        };
        let rep_nan = crate::diff::diff_replays_with_budget(
            &mut r_ref2,
            &mut r_nan,
            DiffOpts::default(),
            diag_budget,
        )
        .unwrap();
        assert_eq!(rep_nan.first_divergence_tick, Some(0));
        assert!(rep_nan.max_mob_pos_err.is_nan());
        assert_eq!(rep_nan.invalid_entity_count, 240 * 20);
        assert!(rep_nan.diagnostics_truncated);
        assert!(rep_nan
            .per_tick
            .iter()
            .all(|td| td.matched_entity_drifts.is_empty() && td.diverged));
        // Prefab names in first tick's detail were truncated (NOT full 8 KiB!).
        assert!(rep_nan.per_tick[0].detail.len() <= 2048);
        assert!(rep_nan.reason.contains("non-finite pos on 20 entity(s)"));
        let total_diag_bytes: usize = rep_nan
            .per_tick
            .iter()
            .map(|td| {
                td.detail.len()
                    + td.missing_entities.iter().map(String::len).sum::<usize>()
                    + td.extra_entities.iter().map(String::len).sum::<usize>()
            })
            .sum();
        assert!(
            total_diag_bytes <= DIAG_CAP,
            "total retained diagnostic bytes {total_diag_bytes} exceeded exact budget {DIAG_CAP}"
        );
        assert!(total_diag_bytes > 0);
        // Exhausted tail ticks MUST have zero-allocation empty `detail` AND `diagnostics_truncated == true`.
        let exhausted_ticks: Vec<&TickDivergence> = rep_nan
            .per_tick
            .iter()
            .filter(|td| td.detail.is_empty())
            .collect();
        assert!(!exhausted_ticks.is_empty());
        assert!(exhausted_ticks
            .iter()
            .all(|td| td.detail.capacity() == 0 && td.diagnostics_truncated));

        // 3. Matching ticks allocate 0 bytes for `detail` (`capacity() == 0`).
        let mut r_same_a = mk_reader(ref_frames.clone());
        let mut r_same_b = mk_reader(ref_frames);
        let rep_same = diff_replays(&mut r_same_a, &mut r_same_b, DiffOpts::default()).unwrap();
        assert!(rep_same.first_divergence_tick.is_none());
        assert!(!rep_same.diagnostics_truncated);
        assert!(rep_same
            .per_tick
            .iter()
            .all(|td| td.detail.is_empty() && td.detail.capacity() == 0 && !td.diagnostics_truncated));
    }

    #[test]
    fn f089_f091_f093_f094_r8_diff_budget_truncation_and_u64_counts() {
        // 1. F-089 edge cases: remaining detail budget < 3 bytes (`1` and `2`) MUST NOT append
        //    `"..."` past the cap; index-length-mismatch appended TickDivergence is ALSO budgeted!
        let f_ok = make_frame(0, 0.0);
        let mut f_bad = f_ok.clone();
        f_bad.player.as_mut().unwrap().hp = 10.0;

        for tiny_cap in [0usize, 1, 2, 3] {
            let mut b = crate::diff::DiffReportBudget {
                detail_remaining_bytes: tiny_cap,
                ..crate::diff::DiffReportBudget::default()
            };
            let td = crate::diff::compare_frames_with_budget(
                &f_ok,
                &f_bad,
                &DiffOpts::default(),
                &mut b,
            );
            assert!(td.diverged);
            assert!(td.diagnostics_truncated);
            assert!(b.diagnostics_truncated);
            assert!(
                td.detail.len() <= tiny_cap,
                "tiny_cap={tiny_cap} overflowed with detail={:?} (len={})",
                td.detail,
                td.detail.len()
            );
            if tiny_cap == 0 {
                assert_eq!(td.detail.capacity(), 0);
            }
        }

        // Index-length-mismatch appended TickDivergence respects exact budget too!
        let mut r_long = ReplayReader::from_frames(
            ReplayMetadata::default(),
            ReplayStaticWorld::default(),
            vec![make_frame(0, 0.0), make_frame(1, 0.033)],
        )
        .unwrap();
        let mut r_short = ReplayReader::from_frames(
            ReplayMetadata::default(),
            ReplayStaticWorld::default(),
            vec![make_frame(0, 0.0)],
        )
        .unwrap();
        let rep_len = crate::diff::diff_replays_with_budget(
            &mut r_long,
            &mut r_short,
            DiffOpts::default(),
            crate::diff::DiffReportBudget {
                detail_remaining_bytes: 2,
                ..crate::diff::DiffReportBudget::default()
            },
        )
        .unwrap();
        assert!(rep_len.diagnostics_truncated);
        assert_eq!(rep_len.per_tick.len(), 2);
        let appended = &rep_len.per_tick[1];
        assert!(appended.diverged);
        assert!(appended.diagnostics_truncated);
        assert!(appended.detail.len() <= 2);

        // 2. F-091 & F-093: Public `compare_frames` exposes exact `unmatched_entity_count` and
        //    both `diagnostics_truncated` (17 unmatched entities > 16 cap) and
        //    `matched_drifts_truncated` (17 drifted 1 MiB prefabs > 16 MiB default cap)!
        let mut f_ref_17 = make_frame(10, 0.33);
        f_ref_17.entities = (0..17u32)
            .map(|i| EntitySnap {
                guid: Guid(500 + i),
                prefab: if i < 16 { "log" } else { "spider" }.to_string(),
                pos: Vec3::new(i as f32, 0.0, 0.0),
                ..EntitySnap::default()
            })
            .collect();
        let mut f_cand_empty = make_frame(10, 0.33);
        f_cand_empty.entities.clear();

        let td_unmatched = compare_frames(&f_ref_17, &f_cand_empty, &DiffOpts::default());
        assert_eq!(td_unmatched.unmatched_entity_count, 17);
        assert_eq!(td_unmatched.missing_entities.len(), 16);
        assert!(td_unmatched.diagnostics_truncated);
        assert!(!td_unmatched.matched_drifts_truncated);

        // Same 17 unmatched entities through `diff_replays` MUST propagate `diagnostics_truncated`
        // AND exact `unmatched_entity_count == 17` to both `per_tick[0]` and `report` (`F-091`).
        let mut r_17 = ReplayReader::from_frames(
            ReplayMetadata::default(),
            ReplayStaticWorld::default(),
            vec![f_ref_17.clone()],
        )
        .unwrap();
        let mut r_empty = ReplayReader::from_frames(
            ReplayMetadata::default(),
            ReplayStaticWorld::default(),
            vec![f_cand_empty],
        )
        .unwrap();
        let rep_17 = diff_replays(&mut r_17, &mut r_empty, DiffOpts::default()).unwrap();
        assert_eq!(rep_17.unmatched_entity_count, 17);
        assert!(rep_17.diagnostics_truncated);
        assert_eq!(rep_17.per_tick[0].unmatched_entity_count, 17);
        assert!(rep_17.per_tick[0].diagnostics_truncated);

        // Public `compare_frames` hitting `MAX_RECORDED_DRIFT_BYTES` (16 MiB) sets
        // `matched_drifts_truncated == true`!
        let one_mib_prefab = "M".repeat(1024 * 1024);
        let mut f_big_ref = make_frame(11, 0.36);
        f_big_ref.entities = (0..17u32)
            .map(|i| EntitySnap {
                guid: Guid(800 + i),
                prefab: one_mib_prefab.clone(),
                pos: Vec3::new(i as f32, 0.0, 0.0),
                ..EntitySnap::default()
            })
            .collect();
        let mut f_big_cand = f_big_ref.clone();
        for e in &mut f_big_cand.entities {
            e.pos.x += 2.0;
        }
        let td_drifts = compare_frames(
            &f_big_ref,
            &f_big_cand,
            &DiffOpts {
                record_matched_drifts: true,
                mob_pos_epsilon: 0.25,
                ..DiffOpts::default()
            },
        );
        assert!(td_drifts.matched_drifts_truncated);
        assert!(td_drifts.matched_entity_drifts.len() < 17);
        assert!(!td_drifts.matched_entity_drifts.is_empty());

        // 3. F-094: Focused accumulation test crossing `u32::MAX` (`65_536 * 65_536 = 4_294_967_296`).
        let mut big_report = DivergenceReport::default();
        let heavy_tick = TickDivergence {
            invalid_entity_count: 65_536,
            unmatched_entity_count: 65_536,
            anim_match: true,
            hp_match: true,
            ..TickDivergence::default()
        };
        for _ in 0..65_536u32 {
            crate::diff::accumulate_tick_into_report(&mut big_report, &heavy_tick);
        }
        assert_eq!(big_report.invalid_entity_count, 4_294_967_296u64);
        assert_eq!(big_report.unmatched_entity_count, 4_294_967_296u64);
        assert_eq!(big_report.ticks_compared, 65_536);
    }

    #[test]
    fn f099_r9_anim_sg_previews_bounded_and_exhausted_budget_short_circuits() {
        // 64 KiB anim & stategraph mismatch strings across 20 ticks:
        // 1) First tick's detail MUST preview-truncate both anim and sg to <= 64 bytes + "..."
        //    so even the first diverging tick stays compact (< 400 bytes, not 256 KiB!).
        // 2) Once `detail_remaining_bytes == 0`, subsequent ticks short-circuit all reason
        //    formatting, return `detail.capacity() == 0`, and set both `td.diagnostics_truncated`
        //    and `report.diagnostics_truncated`, while keeping exact `anim_mismatch_count`.
        let huge_anim_a = "A".repeat(64 * 1024);
        let huge_anim_b = "B".repeat(64 * 1024);
        let huge_sg_a = "S".repeat(64 * 1024);
        let huge_sg_b = "T".repeat(64 * 1024);

        let mut ref_frames = Vec::with_capacity(20);
        let mut cand_frames = Vec::with_capacity(20);
        for t in 0..20u32 {
            let mut rf = make_frame(t, 0.0);
            rf.player.as_mut().unwrap().anim = huge_anim_a.clone();
            rf.player.as_mut().unwrap().sg_state = huge_sg_a.clone();
            let mut cf = rf.clone();
            cf.player.as_mut().unwrap().anim = huge_anim_b.clone();
            cf.player.as_mut().unwrap().sg_state = huge_sg_b.clone();
            ref_frames.push(rf);
            cand_frames.push(cf);
        }

        // Single-tick check via public `compare_frames`: compact preview, NOT truncated to 2048!
        let opts = DiffOpts {
            check_anim: true,
            check_sg: true,
            ..DiffOpts::default()
        };
        let td0 = compare_frames(&ref_frames[0], &cand_frames[0], &opts);
        assert!(td0.diverged);
        assert!(!td0.anim_match);
        assert!(!td0.sg_match);
        assert!(!td0.diagnostics_truncated);
        assert!(
            td0.detail.len() < 400,
            "expected bounded <=64B previews for 64 KiB anim/sg, got {} bytes: {}",
            td0.detail.len(),
            td0.detail
        );
        assert!(td0.detail.contains(&format!("'{}...'", "A".repeat(64))));
        assert!(td0.detail.contains(&format!("'{}...'", "B".repeat(64))));
        assert!(td0.detail.contains(&format!("'{}...'", "S".repeat(64))));
        assert!(td0.detail.contains(&format!("'{}...'", "T".repeat(64))));

        // Multi-tick check with tight budget (fits only tick 0 cleanly, exhausts on ticks 1..20):
        let tight_cap = td0.detail.len();
        let mut r_ref = ReplayReader::from_frames(
            ReplayMetadata::default(),
            ReplayStaticWorld::default(),
            ref_frames,
        )
        .unwrap();
        let mut r_cand = ReplayReader::from_frames(
            ReplayMetadata::default(),
            ReplayStaticWorld::default(),
            cand_frames,
        )
        .unwrap();
        let rep = crate::diff::diff_replays_with_budget(
            &mut r_ref,
            &mut r_cand,
            opts,
            crate::diff::DiffReportBudget {
                detail_remaining_bytes: tight_cap,
                ..crate::diff::DiffReportBudget::default()
            },
        )
        .unwrap();
        assert_eq!(rep.first_divergence_tick, Some(0));
        assert_eq!(rep.anim_mismatch_count, 20);
        assert!(rep.diagnostics_truncated);
        assert_eq!(rep.per_tick[0].detail.len(), tight_cap);
        assert!(!rep.per_tick[0].diagnostics_truncated);
        for td in &rep.per_tick[1..] {
            assert!(td.diverged);
            assert!(!td.anim_match);
            assert!(!td.sg_match);
            assert!(td.diagnostics_truncated);
            assert!(td.detail.is_empty());
            assert_eq!(td.detail.capacity(), 0);
        }
        let total_diag_bytes: usize = rep.per_tick.iter().map(|td| td.detail.len()).sum();
        assert_eq!(total_diag_bytes, tight_cap);
    }

    #[test]
    fn metadata_source_camera_track_and_static_world_live_jsonl_import() {
        // Backward compatibility: old metadata JSON omits source/camera_track/tile_origin.
        let legacy_meta: ReplayMetadata =
            serde_json::from_str(r#"{"label":"legacy","world_source":"sim","is_live_trace":true}"#)
                .unwrap();
        assert_eq!(legacy_meta.effective_source(), "live_dst");
        assert!(legacy_meta.source.is_none());
        assert!(legacy_meta.camera_track.is_none());
        assert!(legacy_meta.tile_origin.is_none());

        let meta_with_cam = ReplayMetadata {
            source: Some("live_dst".into()),
            camera_track: Some(vec![CameraKeyframe {
                tick: 0,
                mode: Some("follow".into()),
                x: Some(1.0),
                y: Some(0.0),
                z: Some(-2.0),
                yaw_deg: Some(45.0),
                pitch_deg: Some(35.0),
                dist: Some(24.0),
                fov_deg: Some(45.0),
                target: Some("wilson".into()),
                ease: Some("smoothstep".into()),
            }]),
            tile_origin: Some([-128.0, 64.0]),
            is_live_trace: true,
            ..ReplayMetadata::default()
        };
        let encoded = serde_json::to_string(&meta_with_cam).unwrap();
        let decoded: ReplayMetadata = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, meta_with_cam);
        assert_eq!(decoded.effective_source(), "live_dst");

        // Live JSONL with type="static_world" + actors + extended player vitals & equip.
        let tiles_json = serde_json::to_string(&vec![6u16; 16]).unwrap();
        let live_jsonl = format!(
            concat!(
                "{{\"type\":\"static_world\",\"width\":4,\"height\":4,\"tile_scale\":4.0,\"origin_x\":-100.0,\"origin_z\":40.0,\"tiles\":{tiles},\"shard\":\"surface\",\"dst_build\":\"768999\",\"world_id\":\"live-w1\"}}\n",
                "{{\"sim_t\":0.0,\"p\":{{\"x\":-92.0,\"z\":48.0,\"rot_deg\":90.0,\"hp\":140.0,\"hunger\":125.0,\"sanity\":180.0,\"temp\":31.5,\"moisture\":0.25,\"in_light\":true,\"vis_radius\":18.0,\"equip\":{{\"hands\":{{\"prefab\":\"spear\",\"pct\":0.8}},\"head\":{{\"prefab\":\"footballhat\",\"pct\":0.9}}}}}},\"actors\":[{{\"id\":\"777\",\"prefab\":\"spider\",\"x\":-88.0,\"z\":48.0,\"rot\":180.0,\"anim\":\"atk\",\"frame\":4,\"targeting_player\":true,\"attacking\":true,\"dead\":false}}],\"rpcs\":[{{\"rpc\":\"AttackButton\",\"action\":\"ATTACK\"}}]}}\n",
                "{{\"sim_t\":0.05,\"p\":{{\"x\":-91.5,\"z\":48.0,\"rot_deg\":90.0,\"hp\":140.0,\"hunger\":124.9,\"sanity\":180.0,\"temp\":31.5,\"moisture\":0.25,\"in_light\":false,\"vis_radius\":12.0}},\"actors\":[{{\"id\":\"777\",\"prefab\":\"spider\",\"x\":-88.5,\"z\":48.0,\"rot\":180.0,\"anim\":\"idle\",\"frame\":0,\"targeting_player\":false,\"attacking\":false,\"dead\":true}}]}}\n"
            ),
            tiles = tiles_json,
        );
        let mut reader = import_legacy_str(&live_jsonl, "live_expedition").unwrap();
        assert!(reader.meta().is_live_trace);
        assert_eq!(reader.meta().effective_source(), "live_dst");
        assert_eq!(reader.meta().shard, ReplayShard::Surface);
        assert_eq!(reader.meta().dst_build, "768999");
        assert_eq!(reader.meta().world_source, "live_dst:live-w1");
        assert_eq!(reader.meta().tile_origin, Some([-100.0, 40.0]));
        assert_eq!(reader.static_world().width, 4);
        assert_eq!(reader.static_world().height, 4);
        assert_eq!(reader.static_world().tiles.len(), 16);

        let f0 = reader.frame_by_index(0).unwrap();
        let p0 = f0.player.as_ref().unwrap();
        assert_eq!(p0.rot_deg, -90.0);
        assert_eq!(p0.hp, 140.0);
        assert_eq!(p0.hunger, 125.0);
        assert_eq!(p0.sanity, 180.0);
        assert_eq!(p0.temperature, 31.5);
        assert_eq!(p0.moisture, 0.25);
        assert_eq!(p0.vis_radius, 18.0);
        assert_eq!(p0.equip[0].as_ref().unwrap().prefab, "spear");
        assert_eq!(p0.equip[1].as_ref().unwrap().prefab, "footballhat");
        assert_eq!(f0.entities.len(), 1);
        assert_eq!(f0.entities[0].prefab, "spider");
        assert_ne!(f0.entities[0].flags & entity_flags::TARGETING, 0);
        assert_ne!(f0.entities[0].flags & entity_flags::ATTACKING, 0);
        assert_eq!(f0.events.len(), 1);

        let f1 = reader.frame_by_index(1).unwrap();
        assert!(!f1.player.as_ref().unwrap().in_light);
        assert_ne!(f1.entities[0].flags & entity_flags::DEAD, 0);

        // P2 #5: Shard transition (surface -> caves) MUST preserve earlier frames' surface
        // terrain in static_world and apply caves terrain via TileDeltas on post-transition frames!
        let surf_tiles = serde_json::to_string(&vec![6u16; 16]).unwrap();
        let cave_tiles = serde_json::to_string(&vec![13u16; 16]).unwrap();
        let shard_jsonl = format!(
            concat!(
                "{{\"type\":\"static_world\",\"width\":4,\"height\":4,\"tile_scale\":4.0,\"origin_x\":-8.0,\"origin_z\":-8.0,\"tiles\":{surf},\"shard\":\"surface\",\"world_id\":\"w-surf\"}}\n",
                "{{\"sim_t\":0.0,\"tick\":0,\"p\":{{\"x\":0.0,\"z\":0.0,\"hp\":150.0}}}}\n",
                "{{\"type\":\"static_world\",\"width\":4,\"height\":4,\"tile_scale\":4.0,\"origin_x\":-8.0,\"origin_z\":-8.0,\"tiles\":{cave},\"shard\":\"caves\",\"world_id\":\"w-cave\"}}\n",
                "{{\"sim_t\":0.1,\"tick\":1,\"p\":{{\"x\":0.0,\"z\":0.0,\"hp\":150.0}}}}\n"
            ),
            surf = surf_tiles,
            cave = cave_tiles,
        );
        let mut s_reader = import_legacy_str(&shard_jsonl, "shard_trip").unwrap();
        assert_eq!(s_reader.meta().shard, ReplayShard::Surface);
        assert_eq!(s_reader.static_world().tiles, vec![6u16; 16]);
        // Before transition (tick 0): zero overrides -> original surface tile 6!
        assert!(s_reader.tile_overrides_at(0).unwrap().is_empty());
        // After transition (tick 1): all 16 cells overridden to caves tile 13 + StateChange event!
        let ov1 = s_reader.tile_overrides_at(1).unwrap();
        assert_eq!(ov1.len(), 16);
        assert!(ov1.iter().all(|td| td.new_tile == 13));
        assert!(s_reader
            .frame_at(1)
            .unwrap()
            .events
            .iter()
            .any(|e| e.kind == EventKind::StateChange && e.detail.contains("caves")));
        // Rewind to tick 0 still yields surface terrain!
        assert!(s_reader.tile_overrides_at(0).unwrap().is_empty());

        // P2 #3: Shard transition whose patch origin MOVES ((0, 0) -> (200, -120)) MUST NOT
        // corrupt base tiles via index copy; instead it preserves both terrain_segments cleanly!
        let moved_jsonl = format!(
            concat!(
                "{{\"type\":\"static_world\",\"width\":4,\"height\":4,\"tile_scale\":4.0,\"origin_x\":0.0,\"origin_z\":0.0,\"tiles\":{surf},\"shard\":\"surface\",\"world_id\":\"w-surf\"}}\n",
                "{{\"sim_t\":0.0,\"tick\":0,\"p\":{{\"x\":8.0,\"z\":8.0,\"hp\":150.0}}}}\n",
                "{{\"type\":\"static_world\",\"width\":4,\"height\":4,\"tile_scale\":4.0,\"origin_x\":200.0,\"origin_z\":-120.0,\"tiles\":{cave},\"shard\":\"caves\",\"world_id\":\"w-cave\"}}\n",
                "{{\"sim_t\":0.1,\"tick\":5,\"p\":{{\"x\":208.0,\"z\":-112.0,\"hp\":150.0}}}}\n"
            ),
            surf = surf_tiles,
            cave = cave_tiles,
        );
        let mut m_reader = import_legacy_str(&moved_jsonl, "moved_origin").unwrap();
        assert_eq!(m_reader.static_world().tiles, vec![6u16; 16]);
        assert!(m_reader.tile_overrides_at(5).unwrap().is_empty(), "moved origin must not copy tiles by index onto base grid");
        assert_eq!(m_reader.meta().terrain_segments.len(), 2);
        let seg0 = m_reader.meta().terrain_segment_at(0).unwrap();
        assert_eq!((seg0.start_tick, seg0.shard, seg0.origin_x, seg0.origin_z), (0, ReplayShard::Surface, Some(0.0), Some(0.0)));
        assert_eq!(seg0.tiles, vec![6u16; 16]);
        let seg5 = m_reader.meta().terrain_segment_at(5).unwrap();
        assert_eq!((seg5.start_tick, seg5.shard, seg5.origin_x, seg5.origin_z), (5, ReplayShard::Caves, Some(200.0), Some(-120.0)));
        assert_eq!(seg5.tiles, vec![13u16; 16]);
    }
}
