//! Deterministic `DSTRPL01` chunked zstd replay recorder/reader, legacy `dst-mcp` trace
//! importers, and automated first-divergence comparator (`ARCHITECTURE_SPEC.md` §5.7).

pub mod codec;
pub mod diff;
pub mod legacy;
pub mod reader;
pub mod types;
pub mod writer;

pub use diff::{compare_frames, diff_replays, DiffOpts, DivergenceReport, TickDivergence};
pub use legacy::import_legacy_str;
pub use reader::ReplayReader;
pub use types::{
    entity_flags, fog_is_tile_revealed, fog_set_tile, player_flags, ArenaSubtileGrid, EntitySnap,
    EquipSlotSnap, EventKind, FileHeader, FooterSeekEntry, HeatCell, InventoryItemSnap, LightSnap,
    MapOverlaySnap, MapPeak, PlayerSnap, RankedFrontier, ReplayError, ReplayEvent, ReplayFrame,
    ReplayMetadata, ReplayShard, ReplayStaticWorld, RlStepSnap, RoadPolyline, StaticLight,
    StaticObstacle, StaticWeb, StringTables, TileDelta, TopologyNodeSummary, WorldEnv,
    DEFAULT_LRU_CHUNKS, DEFAULT_TICK_RATE_HZ, FLAG_HAS_ARENA_GRIDS, FLAG_HAS_FOG,
    FLAG_LEGACY_IMPORTED, FLAG_HAS_MAP_OVERLAY, FLAG_HAS_RL_STEPS, HEADER_SIZE,
    INDEX_ENTRY_SIZE, KEYFRAME_INTERVAL, REPLAY_MAGIC, REPLAY_VERSION,
};
pub use writer::ReplayWriter;

#[cfg(test)]
mod tests {
    use super::*;
    use dst_core::{Guid, Vec3, TICK_DT_F64};
    use std::time::{Instant, SystemTime, UNIX_EPOCH};

    fn tmp_path(name: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("dst_replay_{name}_{nanos}.dstreplay"))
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
        );
        let mut r_sim = ReplayReader::from_frames(
            ReplayMetadata::default(),
            ReplayStaticWorld::default(),
            sim_frames,
        );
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
}
