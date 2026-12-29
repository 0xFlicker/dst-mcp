//! Zero-texture DST `anim.bin` v4 / `build.bin` v6 parser and virtual `AnimState` state machine.
//!
//! Calibrated against all 7,121 installed build `768999` animation archives (`2,895` `anim.bin` v4
//! and `6,582` `build.bin` v6, zero parse failures) and authoritative macOS dedicated-server
//! (`dontstarve_dedicated_server_nullrenderer`) ground-truth probes
//! (`docs/research/ANIMATION_FORMAT_AND_TIMINGS.md` and `docs/research/LIVE_DST_MEASUREMENTS.md`).

pub mod catalog;
pub mod error;
pub mod facing;
pub mod player;

pub(crate) mod parser;

pub use catalog::{
    AnimCatalog, CatalogStats, ClipMeta, MAX_AGGREGATE_DECOMPRESSED_BYTES, MAX_INNER_ZIP_BYTES,
    MAX_ZIP_ENTRIES,
};
pub use error::AnimError;
pub use facing::{
    BillboardBasis, Facing, FacingModel, ART_PIXELS_PER_WORLD_UNIT, DEFAULT_CAMERA_HEADING_DEG,
    DEFAULT_CAMERA_PITCH_DEG,
};
pub use parser::{
    SymbolTransform, MAX_ANIM_BIN_BYTES, MAX_BUILD_BIN_BYTES, MAX_ELEMENTS_PER_FRAME,
    MAX_EVENTS_PER_FRAME,
};
pub use player::{AnimEventKind, AnimState, MissingClip, QueuedClip};

#[cfg(test)]
mod tests {
    use super::*;
    use byteorder::{LittleEndian, WriteBytesExt};
    use dst_core::{klei_hash, Vec3, TICK_DT_F32};
    use std::path::Path;

    /// Clean-room synthetic `anim.bin` v4 builder for deterministic offline unit tests.
    struct SynthClip<'a> {
        bank: &'a str,
        name: &'a str,
        facing_mask: u8,
        frame_rate: f32,
        num_frames: u32,
        bbox: [f32; 4],
        elements_per_frame: Vec<(&'a str, SymbolTransform)>,
    }

    fn build_synth_anim_bin(clips: &[SynthClip<'_>]) -> Vec<u8> {
        let mut out = Vec::new();
        let total_frames: u32 = clips.iter().map(|c| c.num_frames).sum();
        let total_elements: u32 = clips
            .iter()
            .map(|c| c.num_frames * (c.elements_per_frame.len() as u32))
            .sum();

        out.extend_from_slice(b"ANIM");
        out.write_u32::<LittleEndian>(4).unwrap();
        out.write_u32::<LittleEndian>(total_elements).unwrap();
        out.write_u32::<LittleEndian>(total_frames).unwrap();
        out.write_u32::<LittleEndian>(0).unwrap(); // total_events
        out.write_u32::<LittleEndian>(clips.len() as u32).unwrap();

        let mut hash_entries: Vec<(u32, String)> = Vec::new();
        let mut push_hash = |s: &str| {
            let h = klei_hash(s);
            if !hash_entries.iter().any(|(eh, _)| *eh == h) {
                hash_entries.push((h, s.to_owned()));
            }
            h
        };

        for c in clips {
            let bank_hash = push_hash(c.bank);
            out.write_u32::<LittleEndian>(c.name.len() as u32).unwrap();
            out.extend_from_slice(c.name.as_bytes());
            out.write_u8(c.facing_mask).unwrap();
            out.write_u32::<LittleEndian>(bank_hash).unwrap();
            out.write_f32::<LittleEndian>(c.frame_rate).unwrap();
            out.write_u32::<LittleEndian>(c.num_frames).unwrap();

            for _ in 0..c.num_frames {
                for &v in &c.bbox {
                    out.write_f32::<LittleEndian>(v).unwrap();
                }
                out.write_u32::<LittleEndian>(0).unwrap(); // num_events
                out.write_u32::<LittleEndian>(c.elements_per_frame.len() as u32)
                    .unwrap();
                for (sym_name, el) in &c.elements_per_frame {
                    let sh = push_hash(sym_name);
                    out.write_u32::<LittleEndian>(sh).unwrap();
                    out.write_u32::<LittleEndian>(el.symbol_frame).unwrap();
                    out.write_u32::<LittleEndian>(el.layer_hash).unwrap();
                    out.write_f32::<LittleEndian>(el.m_a).unwrap();
                    out.write_f32::<LittleEndian>(el.m_b).unwrap();
                    out.write_f32::<LittleEndian>(el.m_c).unwrap();
                    out.write_f32::<LittleEndian>(el.m_d).unwrap();
                    out.write_f32::<LittleEndian>(el.m_tx).unwrap();
                    out.write_f32::<LittleEndian>(el.m_ty).unwrap();
                    out.write_f32::<LittleEndian>(el.z_index).unwrap();
                }
            }
        }

        out.write_u32::<LittleEndian>(hash_entries.len() as u32)
            .unwrap();
        for (h, s) in hash_entries {
            out.write_u32::<LittleEndian>(h).unwrap();
            out.write_u32::<LittleEndian>(s.len() as u32).unwrap();
            out.extend_from_slice(s.as_bytes());
        }
        out
    }

    fn build_synth_build_bin(build_name: &str, symbols: &[&str]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"BILD");
        out.write_u32::<LittleEndian>(6).unwrap();
        out.write_u32::<LittleEndian>(symbols.len() as u32).unwrap();
        out.write_u32::<LittleEndian>(symbols.len() as u32).unwrap(); // 1 frame per symbol
        out.write_u32::<LittleEndian>(build_name.len() as u32)
            .unwrap();
        out.extend_from_slice(build_name.as_bytes());

        // 1 atlas
        out.write_u32::<LittleEndian>(1).unwrap();
        let atlas = b"atlas-0.tex";
        out.write_u32::<LittleEndian>(atlas.len() as u32).unwrap();
        out.extend_from_slice(atlas);

        for (i, sym) in symbols.iter().enumerate() {
            out.write_u32::<LittleEndian>(klei_hash(sym)).unwrap();
            out.write_u32::<LittleEndian>(1).unwrap(); // 1 frame
            out.write_u32::<LittleEndian>(0).unwrap(); // frame_num
            out.write_u32::<LittleEndian>(1).unwrap(); // duration
            out.write_f32::<LittleEndian>(0.0).unwrap(); // x
            out.write_f32::<LittleEndian>(0.0).unwrap(); // y
            out.write_f32::<LittleEndian>(64.0).unwrap(); // w
            out.write_f32::<LittleEndian>(64.0).unwrap(); // h
            out.write_u32::<LittleEndian>((i * 6) as u32).unwrap(); // vb_start
            out.write_u32::<LittleEndian>(6).unwrap(); // num_verts
        }

        let total_verts = symbols.len() * 6;
        out.write_u32::<LittleEndian>(total_verts as u32).unwrap();
        for _ in 0..(total_verts * 6) {
            out.write_f32::<LittleEndian>(0.0).unwrap();
        }

        out.write_u32::<LittleEndian>(symbols.len() as u32).unwrap();
        for sym in symbols {
            out.write_u32::<LittleEndian>(klei_hash(sym)).unwrap();
            out.write_u32::<LittleEndian>(sym.len() as u32).unwrap();
            out.extend_from_slice(sym.as_bytes());
        }
        out
    }

    fn test_catalog() -> AnimCatalog {
        let mut cat = AnimCatalog::empty();
        let rook_bytes = build_synth_anim_bin(&[
            SynthClip {
                bank: "rook",
                name: "jump_atk_pre",
                facing_mask: 0x05,
                frame_rate: 30.0,
                num_frames: 44,
                bbox: [0.0, 0.0, 150.0, 150.0],
                elements_per_frame: vec![],
            },
            SynthClip {
                bank: "rook",
                name: "jump_atk_loop",
                facing_mask: 0x05,
                frame_rate: 30.0,
                num_frames: 15,
                bbox: [0.0, 0.0, 150.0, 150.0],
                elements_per_frame: vec![],
            },
            SynthClip {
                bank: "rook",
                name: "atk_pre",
                facing_mask: 0x05,
                frame_rate: 30.0,
                num_frames: 7,
                bbox: [0.0, 0.0, 150.0, 150.0],
                elements_per_frame: vec![],
            },
            SynthClip {
                bank: "rook",
                name: "atk",
                facing_mask: 0x05,
                frame_rate: 30.0,
                num_frames: 7,
                bbox: [0.0, 0.0, 150.0, 150.0],
                elements_per_frame: vec![],
            },
            SynthClip {
                bank: "rook",
                name: "gore",
                facing_mask: 0x05,
                frame_rate: 30.0,
                num_frames: 18,
                bbox: [0.0, 0.0, 150.0, 150.0],
                elements_per_frame: vec![],
            },
            SynthClip {
                bank: "rook",
                name: "stun_pst",
                facing_mask: 0xff,
                frame_rate: 30.0,
                num_frames: 74,
                bbox: [0.0, 0.0, 150.0, 150.0],
                elements_per_frame: vec![],
            },
            SynthClip {
                bank: "alterguardian_phase2",
                name: "walk_pre",
                facing_mask: 0xff,
                frame_rate: 25.0,
                num_frames: 12,
                bbox: [0.0, 0.0, 150.0, 150.0],
                elements_per_frame: vec![],
            },
            SynthClip {
                bank: "beefalo",
                name: "walk_pre",
                facing_mask: 0xc0,
                frame_rate: 30.0,
                num_frames: 12,
                bbox: [0.0, 0.0, 150.0, 150.0],
                elements_per_frame: vec![],
            },
            SynthClip {
                bank: "beefalo",
                name: "walk_pre",
                facing_mask: 0x05,
                frame_rate: 30.0,
                num_frames: 12,
                bbox: [0.0, 0.0, 150.0, 150.0],
                elements_per_frame: vec![],
            },
            SynthClip {
                bank: "beefalo",
                name: "walk_pre",
                facing_mask: 0x30,
                frame_rate: 30.0,
                num_frames: 7,
                bbox: [0.0, 0.0, 150.0, 150.0],
                elements_per_frame: vec![],
            },
            SynthClip {
                bank: "bishop",
                name: "atk2_pst",
                facing_mask: 0x08,
                frame_rate: 30.0,
                num_frames: 19,
                bbox: [6.7, -218.8, 478.0, 504.3],
                elements_per_frame: vec![(
                    "shot_marker",
                    SymbolTransform {
                        symbol_hash: klei_hash("shot_marker"),
                        symbol_frame: 0,
                        layer_hash: klei_hash("fx"),
                        m_a: 0.975,
                        m_b: 0.0,
                        m_c: 0.0,
                        m_d: 1.0,
                        m_tx: -0.40,
                        m_ty: -208.40,
                        z_index: -5.0,
                    },
                )],
            },
            SynthClip {
                bank: "bishop",
                name: "atk2_pst",
                facing_mask: 0x02,
                frame_rate: 30.0,
                num_frames: 19,
                bbox: [-8.8, -265.7, 622.8, 582.8],
                elements_per_frame: vec![(
                    "shot_marker",
                    SymbolTransform {
                        symbol_hash: klei_hash("shot_marker"),
                        symbol_frame: 0,
                        layer_hash: klei_hash("fx"),
                        m_a: -1.27,
                        m_b: 0.0,
                        m_c: 0.0,
                        m_d: -1.117,
                        m_tx: 0.45,
                        m_ty: -221.30,
                        z_index: 1.667,
                    },
                )],
            },
        ]);
        cat.insert_anim_bin(&rook_bytes).unwrap();
        let build_bytes = build_synth_build_bin("wilson", &["headbase_hat", "swap_hat", "torso"]);
        cat.insert_build_bin(&build_bytes).unwrap();
        cat
    }

    #[test]
    fn parser_rejects_bad_magic_and_trailing_bytes() {
        let mut cat = AnimCatalog::empty();
        assert!(matches!(
            cat.insert_anim_bin(b"NOPE\x04\x00\x00\x00"),
            Err(AnimError::BadMagic { .. })
        ));
        let mut valid = build_synth_anim_bin(&[SynthClip {
            bank: "test",
            name: "idle",
            facing_mask: 0xff,
            frame_rate: 30.0,
            num_frames: 3,
            bbox: [0.0; 4],
            elements_per_frame: vec![],
        }]);
        valid.push(0xAA);
        assert!(matches!(
            cat.insert_anim_bin(&valid),
            Err(AnimError::TrailingBytes { .. })
        ));
    }

    #[test]
    fn guardian_leap_15_frame_exact_live_trace() {
        // Matches LIVE_DST_MEASUREMENTS.md §6.1:
        // T+0 UPD: Play("jump_atk_loop") -> f=0, t=0, done=false
        // T+0 POST: step 1 -> f=1
        // ...
        // T+14 UPD: f=14, done=false (FrameEvent(14) runs GroundPound!)
        // T+14 POST: step 15 -> f=14, t=0.500, done=true, emits AnimOver + AnimQueueOver
        // T+15 UPD: f=14 held a 2nd tick with done=true (SG:UpdateEvents handles buffered animover!)
        let cat = test_catalog();
        let mut st = AnimState::new();
        st.set_bank_name("rook");
        st.facing = Facing::Right;
        st.play_animation(klei_hash("jump_atk_loop"), false);

        assert!((st.get_current_animation_length(&cat) - 0.5).abs() < 1e-6);
        assert_eq!(st.get_current_animation_num_frames(&cat), 15);
        assert_eq!(st.get_current_animation_frame(&cat), 0);
        assert!(!st.anim_done());

        let mut dir_over_tick = None;
        let mut dir_queue_over_tick = None;
        let mut events = Vec::new();
        for rel_tick in 0..=16 {
            let upd_frame = st.get_current_animation_frame(&cat);
            let upd_done = st.anim_done();
            if rel_tick == 14 {
                assert_eq!(upd_frame, 14);
                assert!(!upd_done);
            }
            if rel_tick == 15 {
                // Frame 14 repeats on tick +15 with AnimDone = true!
                assert_eq!(upd_frame, 14);
                assert!(upd_done);
            }

            events.clear();
            st.step(&cat, TICK_DT_F32, &mut events);
            if events.contains(&AnimEventKind::AnimOver) && dir_over_tick.is_none() {
                dir_over_tick = Some(rel_tick);
            }
            if events.contains(&AnimEventKind::AnimQueueOver) && dir_queue_over_tick.is_none() {
                dir_queue_over_tick = Some(rel_tick);
            }
        }
        assert_eq!(dir_over_tick, Some(14));
        assert_eq!(dir_queue_over_tick, Some(14));
        assert_eq!(st.get_current_animation_frame(&cat), 14);
        assert!(st.anim_done());
    }

    #[test]
    fn long_clips_44f_and_74f_do_not_drift_under_f32() {
        // Live verified: jump_atk_pre (44f) fires DIR:animover at T+43; stun_pst (74f) at T+73.
        let cat = test_catalog();
        for (clip, expected_dir_tick) in [("jump_atk_pre", 43), ("stun_pst", 73)] {
            let mut st = AnimState::new();
            st.set_bank_name("rook");
            st.facing = Facing::Right;
            st.play_animation(klei_hash(clip), false);
            let mut fired = None;
            let mut evs = Vec::new();
            for t in 0..100 {
                evs.clear();
                st.step(&cat, TICK_DT_F32, &mut evs);
                if evs.contains(&AnimEventKind::AnimOver) {
                    fired = Some(t);
                    break;
                }
            }
            assert_eq!(fired, Some(expected_dir_tick), "clip {clip}");
        }
    }

    #[test]
    fn two_clip_queue_switches_before_animover_with_zero_lost_ticks() {
        // Live verified (#17 §6.2): Play("atk_pre", false) [7f] + Push("atk", false) [7f]
        // Clip 1 ends at +6: switches to "atk" f=0, t=0, done=false, emits AnimOver ONLY.
        // Clip 2 ends at +13: clamps f=6, done=true, emits AnimOver + AnimQueueOver.
        let cat = test_catalog();
        let mut st = AnimState::new();
        st.set_bank_name("rook");
        st.facing = Facing::Right;
        st.play_animation(klei_hash("atk_pre"), false);
        st.push_animation(klei_hash("atk"), false);

        let mut evs = Vec::new();
        for tick in 0..=15 {
            evs.clear();
            st.step(&cat, TICK_DT_F32, &mut evs);
            if tick < 6 {
                assert!(evs.is_empty());
                assert!(st.is_current_animation(klei_hash("atk_pre")));
            } else if tick == 6 {
                assert_eq!(evs, vec![AnimEventKind::AnimOver]);
                assert!(st.is_current_animation(klei_hash("atk")));
                assert_eq!(st.get_current_animation_frame(&cat), 0);
                assert_eq!(st.get_current_animation_time(), 0.0);
                assert!(!st.anim_done());
            } else if tick < 13 {
                assert!(evs.is_empty());
                assert!(st.is_current_animation(klei_hash("atk")));
            } else if tick == 13 {
                assert_eq!(
                    evs,
                    vec![AnimEventKind::AnimOver, AnimEventKind::AnimQueueOver]
                );
                assert!(st.anim_done());
                assert_eq!(st.get_current_animation_frame(&cat), 6);
            } else {
                assert!(evs.is_empty());
            }
        }
    }

    #[test]
    fn looping_clip_latches_anim_done_and_softstops_immediately() {
        // Live verified (#17 §6.2): Play("atk", true) [7f] wraps at +6 (latches anim_done=true);
        // Push("gore", false) [18f] at +11 -> transitions at +11 POST so +12 UPD sees gore f=0 ->
        // finishes at +29 DIR (+30 SG).
        let cat = test_catalog();
        let mut st = AnimState::new();
        st.set_bank_name("rook");
        st.facing = Facing::Right;
        st.play_animation(klei_hash("atk"), true);

        let mut evs = Vec::new();
        let mut gore_done_tick = None;
        for tick in 0..=32 {
            if tick == 11 {
                assert!(st.anim_done());
                assert_eq!(st.get_current_animation_frame(&cat), 4);
                st.push_animation(klei_hash("gore"), false);
            }
            if tick == 12 {
                assert!(st.is_current_animation(klei_hash("gore")));
                assert_eq!(st.get_current_animation_frame(&cat), 0);
                assert!(!st.anim_done());
            }

            evs.clear();
            st.step(&cat, TICK_DT_F32, &mut evs);
            if tick == 6 {
                assert_eq!(evs, vec![AnimEventKind::AnimOver]);
                assert!(st.anim_done());
                assert_eq!(st.get_current_animation_time(), 0.0);
            }
            if tick > 11 && evs.contains(&AnimEventKind::AnimQueueOver) {
                gore_done_tick = Some(tick);
            }
        }
        assert_eq!(gore_done_tick, Some(29));
    }

    #[test]
    fn non_30fps_and_delta_time_multiplier() {
        // Live verified (#17 §6.2): alterguardian_phase2 walk_pre (12f @ 25fps = 0.48s)
        // GetCurrentAnimationLength() == 0.48 at both 1x and 2x; DIR:animover at +14 (1x) / +7 (2x).
        let cat = test_catalog();
        for (mult, expected) in [(1.0_f32, 14), (2.0_f32, 7)] {
            let mut st = AnimState::new();
            st.set_bank_name("alterguardian_phase2");
            st.play_animation(klei_hash("walk_pre"), false);
            st.set_delta_time_multiplier(mult);
            assert!((st.get_current_animation_length(&cat) - 0.48).abs() < 1e-6);

            let mut fired = None;
            let mut evs = Vec::new();
            for tick in 0..30 {
                evs.clear();
                st.step(&cat, TICK_DT_F32, &mut evs);
                if evs.contains(&AnimEventKind::AnimOver) {
                    fired = Some(tick);
                    break;
                }
            }
            assert_eq!(fired, Some(expected), "mult={mult}");
        }
    }

    #[test]
    fn seek_percent_pause_and_entity_sleep() {
        let cat = test_catalog();
        // SetFrame(5) -> DIR +9 on 15f clip
        let mut st = AnimState::new();
        st.set_bank_name("rook");
        st.facing = Facing::Right;
        st.play_animation(klei_hash("jump_atk_loop"), false);
        st.set_frame(&cat, 5);
        let mut evs = Vec::new();
        let mut fired = None;
        for t in 0..20 {
            evs.clear();
            st.step(&cat, TICK_DT_F32, &mut evs);
            if evs.contains(&AnimEventKind::AnimOver) {
                fired = Some(t);
                break;
            }
        }
        assert_eq!(fired, Some(9));

        // SetTime(0.2) and FastForward(0.2) -> DIR +8 on 15f clip
        for use_ff in [false, true] {
            let mut st = AnimState::new();
            st.set_bank_name("rook");
            st.facing = Facing::Right;
            st.play_animation(klei_hash("jump_atk_loop"), false);
            evs.clear();
            if use_ff {
                st.fast_forward(&cat, 0.2, &mut evs);
            } else {
                st.set_time(0.2);
            }
            let mut fired = None;
            for t in 0..20 {
                evs.clear();
                st.step(&cat, TICK_DT_F32, &mut evs);
                if evs.contains(&AnimEventKind::AnimOver) {
                    fired = Some(t);
                    break;
                }
            }
            assert_eq!(fired, Some(8), "use_ff={use_ff}");
        }

        // SetPercent freezes clip, anim_done=true, never fires animover, GetTime() == p
        for (pct, exp_frame) in [(0.5_f32, 7), (1.0_f32, 14)] {
            let mut st = AnimState::new();
            st.set_bank_name("rook");
            st.facing = Facing::Right;
            st.set_percent(klei_hash("jump_atk_loop"), pct);
            assert!(st.anim_done());
            assert!(st.is_paused());
            assert!((st.get_current_animation_time() - pct).abs() < 1e-6);
            assert_eq!(st.get_current_animation_frame(&cat), exp_frame);
            for _ in 0..20 {
                evs.clear();
                st.step(&cat, TICK_DT_F32, &mut evs);
                assert!(evs.is_empty());
            }
        }

        // OnEntitySleep pauses AnimState completely
        let mut st = AnimState::new();
        st.set_bank_name("rook");
        st.facing = Facing::Right;
        st.play_animation(klei_hash("jump_atk_loop"), false);
        for _ in 0..20 {
            evs.clear();
            st.step_with_sleep(&cat, TICK_DT_F32, true, false, &mut evs);
            assert!(evs.is_empty());
            assert_eq!(st.get_current_animation_frame(&cat), 0);
            assert!(!st.anim_done());
        }
    }

    #[test]
    fn facing_quantization_and_beefalo_cross_facing_lengths() {
        // Exact match to LIVE_DST_MEASUREMENTS.md §6.2 beefalo SetSixFaced live table
        let cat = test_catalog();
        let cases = [
            (0.0_f32, Facing::DownLeft, 12),
            (45.0, Facing::Left, 12),
            (90.0, Facing::UpLeft, 7),
            (135.0, Facing::UpRight, 7),
            (180.0, Facing::UpRight, 7),
            (-90.0, Facing::DownRight, 12),
        ];
        let mut st = AnimState::new();
        st.set_bank_name("beefalo");
        st.play_animation(klei_hash("walk_pre"), false);
        for (yaw, exp_facing, exp_frames) in cases {
            st.update_facing(yaw, FacingModel::SixFaced);
            assert_eq!(st.current_facing(), exp_facing, "yaw={yaw}");
            assert_eq!(
                st.get_current_animation_num_frames(&cat),
                exp_frames,
                "yaw={yaw}"
            );
        }
    }

    #[test]
    fn bishop_visual_bb_and_symbol_world_position_match_live_server() {
        // Matches LIVE_DST_MEASUREMENTS.md §6.2:
        // bishop atk2_pst at (-36, 0, 50):
        //   rot=0° (Down 0x08): GetSymbolPosition("shot_marker") == (-36.6662, 1.0183, 49.3300)
        //   rot=90° (Up 0x02):  GetSymbolPosition("shot_marker") == (-36.7115, 1.0813, 49.2927)
        //   GetVisualBB() == (-1.5487, -3.1400, 1.6378, 0.2221)
        let cat = test_catalog();
        let mut st = AnimState::new();
        st.set_bank_name("bishop");
        st.play_animation(klei_hash("atk2_pst"), false);
        let pos = Vec3::new(-36.0, 0.0, 50.0);

        st.update_facing(0.0, FacingModel::FourFaced);
        assert_eq!(st.current_facing(), Facing::Down);
        let bb = st.get_visual_bb(&cat).unwrap();
        assert!((bb[0] - (-1.5487)).abs() < 1e-3, "bb={bb:?}");
        assert!((bb[1] - (-471.0 / 150.0)).abs() < 1e-3, "bb={bb:?}");
        assert!((bb[2] - 1.6378).abs() < 1e-3, "bb={bb:?}");
        assert!((bb[3] - 0.2221).abs() < 1e-3, "bb={bb:?}");

        let p0 = st
            .get_symbol_position(&cat, klei_hash("shot_marker"), pos, Vec3::ZERO)
            .unwrap();
        assert!((p0.x - (-36.6662)).abs() < 1e-3, "p0={p0:?}");
        assert!((p0.y - 1.0183).abs() < 1e-3, "p0={p0:?}");
        assert!((p0.z - 49.3300).abs() < 1e-3, "p0={p0:?}");

        st.update_facing(90.0, FacingModel::FourFaced);
        assert_eq!(st.current_facing(), Facing::Up);
        let p90 = st
            .get_symbol_position(&cat, klei_hash("shot_marker"), pos, Vec3::ZERO)
            .unwrap();
        assert!((p90.x - (-36.7115)).abs() < 1e-3, "p90={p90:?}");
        assert!((p90.y - 1.0813).abs() < 1e-3, "p90={p90:?}");
        assert!((p90.z - 49.2927).abs() < 1e-3, "p90={p90:?}");
    }

    #[test]
    fn build_has_symbol_and_symbol_overrides() {
        let cat = test_catalog();
        let mut st = AnimState::new();
        st.set_build(klei_hash("wilson"), "wilson".to_owned());
        assert!(st.build_has_symbol(&cat, klei_hash("headbase_hat")));
        assert!(st.build_has_symbol(&cat, klei_hash("SWAP_HAT")));
        assert!(!st.build_has_symbol(&cat, klei_hash("nonexistent")));

        st.override_symbol(
            klei_hash("swap_object"),
            "swap_axe".to_owned(),
            "swap_axe".to_owned(),
        );
        assert!(st.is_symbol_overridden(klei_hash("swap_object")));
        assert_eq!(
            st.get_symbol_override(klei_hash("swap_object")),
            Some(("swap_axe", "swap_axe"))
        );
        assert!(st.compare_symbol_builds(klei_hash("swap_object"), "swap_axe"));
        st.clear_override_symbol(klei_hash("swap_object"));
        assert!(!st.is_symbol_overridden(klei_hash("swap_object")));
    }

    /// Optional full-game verification test against an operator's installed DST `data/` dir
    /// when `DST_DATA_DIR` is provided (skips cleanly inside sandbox / CI when unset).
    #[test]
    fn full_installed_dst_data_dir_parse_verification() {
        let Ok(dir) = std::env::var("DST_DATA_DIR") else {
            return;
        };
        let path = Path::new(&dir);
        if !path.is_dir() {
            panic!("DST_DATA_DIR={dir} is not a directory");
        }
        let t0 = std::time::Instant::now();
        let cat = AnimCatalog::load_from_dst_data_dir(path, true)
            .expect("all installed DST anim.bin/build.bin archives must parse cleanly");
        let elapsed = t0.elapsed();
        let st = cat.stats();
        eprintln!("Loaded DST anim catalog in {elapsed:?}: {st:?}");
        assert!(st.anim_bins_loaded >= 2800, "stats={st:?}");
        assert!(st.build_bins_loaded >= 6500, "stats={st:?}");
        assert!(st.total_clips >= 24_000, "stats={st:?}");

        // Spot-check real Guardian, Beefalo, Alterguardian, and Bishop clips + live symbol!
        let leap = cat
            .resolve_clip(klei_hash("rook"), klei_hash("jump_atk_loop"), Facing::Right)
            .expect("rook.jump_atk_loop");
        assert_eq!(leap.num_frames, 15);
        assert!((leap.frame_rate - 30.0).abs() < 1e-6);

        let ag2 = cat
            .resolve_clip(
                klei_hash("alterguardian_phase2"),
                klei_hash("walk_pre"),
                Facing::Right,
            )
            .expect("alterguardian_phase2.walk_pre");
        assert_eq!(ag2.num_frames, 12);
        assert!((ag2.frame_rate - 25.0).abs() < 1e-6);

        let beef_up = cat
            .resolve_clip(klei_hash("beefalo"), klei_hash("walk_pre"), Facing::UpLeft)
            .expect("beefalo.walk_pre upleft");
        let beef_dn = cat
            .resolve_clip(klei_hash("beefalo"), klei_hash("walk_pre"), Facing::DownLeft)
            .expect("beefalo.walk_pre downleft");
        assert_eq!(beef_up.num_frames, 7);
        assert_eq!(beef_dn.num_frames, 12);

        // Live-verified bishop shot_marker lazy symbol load!
        let mut bstate = AnimState::new();
        bstate.set_bank_name("bishop");
        bstate.play_animation(klei_hash("atk2_pst"), false);
        bstate.update_facing(0.0, FacingModel::FourFaced);
        let p0 = bstate
            .get_symbol_position(
                &cat,
                klei_hash("shot_marker"),
                Vec3::new(-36.0, 0.0, 50.0),
                Vec3::ZERO,
            )
            .expect("lazy bishop shot_marker");
        assert!((p0.x - (-36.6662)).abs() < 1e-3, "p0={p0:?}");
        assert!((p0.y - 1.0183).abs() < 1e-3, "p0={p0:?}");
        assert!((p0.z - 49.3300).abs() < 1e-3, "p0={p0:?}");

        assert!(cat.build_has_symbol(klei_hash("wilson"), klei_hash("headbase_hat")));

        // Verify bishop (f=3, rot=0°), (f=0, rot=90°), and GetVisualBB() live measurements too!
        bstate.set_frame(&cat, 3);
        let p3 = bstate
            .get_symbol_position(
                &cat,
                klei_hash("shot_marker"),
                Vec3::new(-36.0, 0.0, 50.0),
                Vec3::ZERO,
            )
            .expect("lazy bishop shot_marker f=3 rot=0");
        assert!((p3.x - (-36.5897)).abs() < 1e-3, "p3={p3:?}");
        assert!((p3.y - 0.8589).abs() < 1e-3, "p3={p3:?}");
        assert!((p3.z - 49.4627).abs() < 1e-3, "p3={p3:?}");

        bstate.set_frame(&cat, 0);
        bstate.update_facing(90.0, FacingModel::FourFaced);
        let p90 = bstate
            .get_symbol_position(
                &cat,
                klei_hash("shot_marker"),
                Vec3::new(-36.0, 0.0, 50.0),
                Vec3::ZERO,
            )
            .expect("lazy bishop shot_marker rot=90");
        assert!((p90.x - (-36.7115)).abs() < 1e-3, "p90={p90:?}");
        assert!((p90.y - 1.0813).abs() < 1e-3, "p90={p90:?}");
        assert!((p90.z - 49.2927).abs() < 1e-3, "p90={p90:?}");

        bstate.update_facing(0.0, FacingModel::FourFaced);
        let bb = bstate.get_visual_bb(&cat).expect("bishop visual bb");
        assert!((bb[0] - (-1.5487)).abs() < 1e-3, "bb={bb:?}");
        assert!((bb[1] - (-471.0 / 150.0)).abs() < 1e-3, "bb={bb:?}");
        assert!((bb[2] - 1.6378).abs() < 1e-3, "bb={bb:?}");
        assert!((bb[3] - 0.2221).abs() < 1e-3, "bb={bb:?}");
    }

    #[test]
    fn softstop_during_first_loop_waits_for_wrap_before_switching() {
        let cat = test_catalog();
        let mut st = AnimState::new();
        st.set_bank_name("rook");
        st.facing = Facing::Right;
        st.play_animation(klei_hash("atk"), true); // 7f looping

        let mut evs = Vec::new();
        for _ in 0..3 {
            evs.clear();
            st.step(&cat, TICK_DT_F32, &mut evs);
            assert!(evs.is_empty());
            assert!(!st.anim_done());
        }
        // Push "gore" during loop #1 while anim_done == false -> should wait until tick 6!
        st.push_animation(klei_hash("gore"), false);
        for tick in 3..=6 {
            evs.clear();
            st.step(&cat, TICK_DT_F32, &mut evs);
            if tick < 6 {
                assert!(st.is_current_animation(klei_hash("atk")));
                assert!(evs.is_empty());
            } else {
                assert!(st.is_current_animation(klei_hash("gore")));
                assert_eq!(evs, vec![AnimEventKind::AnimOver]);
                assert_eq!(st.get_current_animation_frame(&cat), 0);
            }
        }
    }

    #[test]
    fn pause_resume_and_animate_while_paused_semantics() {
        let cat = test_catalog();
        let mut st = AnimState::new();
        st.set_bank_name("rook");
        st.facing = Facing::Right;
        st.play_animation(klei_hash("atk"), false); // 7f

        let mut evs = Vec::new();
        st.step(&cat, TICK_DT_F32, &mut evs);
        st.step(&cat, TICK_DT_F32, &mut evs);
        assert_eq!(st.get_current_animation_frame(&cat), 2);

        st.pause();
        for _ in 0..10 {
            st.step(&cat, TICK_DT_F32, &mut evs);
        }
        assert_eq!(st.get_current_animation_frame(&cat), 2);
        assert!(evs.is_empty());

        st.resume();
        // Server paused with animate_while_paused=false freezes playback
        st.step_with_sleep(&cat, TICK_DT_F32, false, true, &mut evs);
        assert_eq!(st.get_current_animation_frame(&cat), 2);

        // Enabling animate_while_paused lets it advance while server is paused
        st.set_animate_while_paused(true);
        for _ in 0..5 {
            st.step_with_sleep(&cat, TICK_DT_F32, false, true, &mut evs);
        }
        assert!(st.anim_done());
        assert_eq!(evs, vec![AnimEventKind::AnimOver, AnimEventKind::AnimQueueOver]);
    }

    #[test]
    fn facing_models_two_eight_and_none() {
        assert_eq!(
            Facing::from_rotation_deg(0.0, DEFAULT_CAMERA_HEADING_DEG, FacingModel::NoFaced),
            Facing::None
        );
        // rel = (225 - yaw) % 360: yaw=225 -> rel=0 (Right), yaw=45 -> rel=180 (Left)
        assert_eq!(
            Facing::from_rotation_deg(225.0, DEFAULT_CAMERA_HEADING_DEG, FacingModel::TwoFaced),
            Facing::Right
        );
        assert_eq!(
            Facing::from_rotation_deg(45.0, DEFAULT_CAMERA_HEADING_DEG, FacingModel::TwoFaced),
            Facing::Left
        );
        // EightFaced: rel = 0,45,90,135,180,225,270,315
        let expected_8 = [
            (225.0, Facing::Right),
            (180.0, Facing::UpRight),
            (135.0, Facing::Up),
            (90.0, Facing::UpLeft),
            (45.0, Facing::Left),
            (0.0, Facing::DownLeft),
            (-45.0, Facing::Down),
            (-90.0, Facing::DownRight),
        ];
        for (yaw, exp) in expected_8 {
            assert_eq!(
                Facing::from_rotation_deg(yaw, DEFAULT_CAMERA_HEADING_DEG, FacingModel::EightFaced),
                exp,
                "eight-faced yaw={yaw}"
            );
        }
    }

    #[test]
    fn build_bin_validation_and_snapshot_clone_determinism() {
        let mut cat = AnimCatalog::empty();
        assert!(matches!(
            cat.insert_build_bin(b"BAD!\x06\x00\x00\x00"),
            Err(AnimError::BadMagic { .. })
        ));
        let mut b = build_synth_build_bin("wilson", &["torso"]);
        b.push(0x00);
        assert!(matches!(
            cat.insert_build_bin(&b),
            Err(AnimError::TrailingBytes { .. })
        ));

        // Deterministic Clone snapshot
        let cat = test_catalog();
        let mut st = AnimState::new();
        st.set_bank_and_play_animation(klei_hash("rook"), klei_hash("jump_atk_loop"));
        st.facing = Facing::Right;
        let mut ev1 = Vec::new();
        for _ in 0..5 {
            st.step(&cat, TICK_DT_F32, &mut ev1);
        }
        let mut cloned = st.clone();
        let mut ev2 = Vec::new();
        for _ in 0..12 {
            st.step(&cat, TICK_DT_F32, &mut ev1);
            cloned.step(&cat, TICK_DT_F32, &mut ev2);
        }
        assert_eq!(ev1, ev2);
        assert_eq!(st.get_current_animation_time(), cloned.get_current_animation_time());
        assert_eq!(st.anim_done(), cloned.anim_done());
    }

    #[test]
    fn missing_clips_never_fabricate_events_or_advance_queue() {
        let cat = test_catalog();

        // 1. Missing non-looping clip with a queued follow-up must NOT emit AnimOver/AnimQueueOver
        //    or pop the queue.
        let mut st = AnimState::new();
        st.set_bank_name("rook");
        st.facing = Facing::Right;
        st.play_animation_name("nonexistent_atk", false);
        st.push_animation(klei_hash("gore"), false);

        let mut evs = Vec::new();
        let err = st
            .try_step(&cat, TICK_DT_F32, &mut evs)
            .expect_err("missing clip must return AnimError::MissingClip");
        match err {
            AnimError::MissingClip {
                bank_hash,
                bank_name,
                anim_hash,
                anim_name,
                facing,
                scenario,
            } => {
                assert_eq!(bank_hash, klei_hash("rook"));
                assert_eq!(bank_name.as_deref(), Some("rook"));
                assert_eq!(anim_hash, klei_hash("nonexistent_atk"));
                assert_eq!(anim_name.as_deref(), Some("nonexistent_atk"));
                assert_eq!(facing, Facing::Right);
                assert_eq!(scenario, "step");
            }
            other => panic!("unexpected error: {other:?}"),
        }
        assert!(evs.is_empty(), "must never fabricate events: {evs:?}");
        assert!(!st.anim_done());
        assert_eq!(st.get_current_animation_time(), 0.0);
        assert_eq!(st.queue.len(), 1, "queue must not be popped on missing clip");
        assert!(st.is_current_animation(klei_hash("nonexistent_atk")));
        let recorded = st.take_last_missing_clip().expect("recorded missing clip");
        assert_eq!(recorded.anim_name.as_deref(), Some("nonexistent_atk"));
        assert!(st.last_missing_clip().is_none());

        // 2. Missing looping clip must never emit repeated AnimOver across ticks.
        let mut looping = AnimState::new();
        looping.set_bank_name("rook");
        looping.facing = Facing::Right;
        looping.play_animation_name("missing_loop", true);
        for _ in 0..10 {
            evs.clear();
            looping.step(&cat, TICK_DT_F32, &mut evs);
            assert!(evs.is_empty());
            assert!(!looping.anim_done());
            assert!(looping.last_missing_clip().is_some());
        }

        // 3. Sleep skips advancement (Ok), awake reports step_with_sleep error, fast_forward
        //    reports fast_forward error without fabricating events.
        evs.clear();
        assert!(looping
            .try_step_with_sleep(&cat, TICK_DT_F32, true, false, &mut evs)
            .is_ok());
        assert!(matches!(
            looping.try_step_with_sleep(&cat, TICK_DT_F32, false, false, &mut evs),
            Err(AnimError::MissingClip {
                scenario: "step_with_sleep",
                ..
            })
        ));
        assert!(matches!(
            looping.try_fast_forward(&cat, 0.5, &mut evs),
            Err(AnimError::MissingClip {
                scenario: "fast_forward",
                ..
            })
        ));
        assert!(evs.is_empty());

        // 4. Latched looping softstop must NOT pop an unresolved queued clip.
        let mut soft = AnimState::new();
        soft.set_bank_name("rook");
        soft.facing = Facing::Right;
        soft.play_animation(klei_hash("atk"), true);
        for _ in 0..7 {
            evs.clear();
            soft.try_step(&cat, TICK_DT_F32, &mut evs).unwrap();
        }
        assert!(soft.anim_done());
        soft.push_animation(klei_hash("missing_followup"), false);
        evs.clear();
        assert!(matches!(
            soft.try_step(&cat, TICK_DT_F32, &mut evs),
            Err(AnimError::MissingClip { anim_hash, .. }) if anim_hash == klei_hash("missing_followup")
        ));
        assert!(evs.is_empty());
        assert_eq!(soft.queue.len(), 1);
        assert!(soft.is_current_animation(klei_hash("atk")));

        // 5. Zero-frame and non-positive/NaN frame_rate clips are rejected by resolve_clip,
        //    require_clip, and try_step (never fabricating events or consuming queues).
        let mut zero_cat = AnimCatalog::empty();
        zero_cat
            .insert_anim_bin(&build_synth_anim_bin(&[
                SynthClip {
                    bank: "broken",
                    name: "zero_len",
                    facing_mask: 0xff,
                    frame_rate: 30.0,
                    num_frames: 0,
                    bbox: [0.0; 4],
                    elements_per_frame: vec![],
                },
                SynthClip {
                    bank: "broken",
                    name: "zero_fps",
                    facing_mask: 0xff,
                    frame_rate: 0.0,
                    num_frames: 5,
                    bbox: [0.0; 4],
                    elements_per_frame: vec![],
                },
                SynthClip {
                    bank: "broken",
                    name: "nan_fps",
                    facing_mask: 0xff,
                    frame_rate: f32::NAN,
                    num_frames: 5,
                    bbox: [0.0; 4],
                    elements_per_frame: vec![],
                },
                SynthClip {
                    bank: "broken",
                    name: "inf_duration",
                    facing_mask: 0xff,
                    frame_rate: f32::MIN_POSITIVE,
                    num_frames: 5,
                    bbox: [0.0; 4],
                    elements_per_frame: vec![],
                },
                SynthClip {
                    bank: "broken",
                    name: "inf_fps",
                    facing_mask: 0xff,
                    frame_rate: f32::INFINITY,
                    num_frames: 5,
                    bbox: [0.0; 4],
                    elements_per_frame: vec![],
                },
                SynthClip {
                    bank: "broken",
                    name: "neg_fps",
                    facing_mask: 0xff,
                    frame_rate: -30.0,
                    num_frames: 5,
                    bbox: [0.0; 4],
                    elements_per_frame: vec![],
                },
            ]))
            .unwrap();
        for bad_name in [
            "zero_len",
            "zero_fps",
            "nan_fps",
            "inf_duration",
            "inf_fps",
            "neg_fps",
        ] {
            assert!(
                zero_cat
                    .resolve_clip(klei_hash("broken"), klei_hash(bad_name), Facing::Right)
                    .is_none(),
                "{bad_name} must not resolve"
            );
            assert!(matches!(
                zero_cat.require_clip(
                    klei_hash("broken"),
                    klei_hash(bad_name),
                    Facing::Right,
                    "test"
                ),
                Err(AnimError::MissingClip { .. })
            ));
            let mut z = AnimState::new();
            z.set_bank_name("broken");
            z.play_animation_name(bad_name, false);
            evs.clear();
            assert!(matches!(
                z.try_step(&zero_cat, TICK_DT_F32, &mut evs),
                Err(AnimError::MissingClip { .. })
            ));
            assert!(evs.is_empty());
            assert!(!z.anim_done());
        }

        // 6. End-of-clip queue transition validates next queued clip BEFORE popping queue or
        //    emitting AnimOver (F-017 Round 2).
        let mut qstate = AnimState::new();
        qstate.set_bank_name("rook");
        qstate.facing = Facing::Right;
        qstate.play_animation(klei_hash("atk_pre"), false); // 7f
        qstate.push_animation(klei_hash("unresolved_next"), false);
        for _ in 0..6 {
            evs.clear();
            qstate.try_step(&cat, TICK_DT_F32, &mut evs).unwrap();
            assert!(evs.is_empty());
        }
        let pre_err_time = qstate.get_current_animation_time();
        evs.clear();
        let qerr = qstate
            .try_step(&cat, TICK_DT_F32, &mut evs)
            .expect_err("completing into an unresolved queued clip must error without popping");
        assert!(matches!(
            qerr,
            AnimError::MissingClip { anim_hash, scenario: "step", .. }
                if anim_hash == klei_hash("unresolved_next")
        ));
        assert!(evs.is_empty(), "must not emit AnimOver when queued clip is unresolved");
        assert_eq!(qstate.queue.len(), 1, "queue must stay intact");
        assert!(qstate.is_current_animation(klei_hash("atk_pre")));
        assert!(!qstate.anim_done());
        assert_eq!(qstate.get_current_animation_time(), pre_err_time);
        assert!(qstate.last_missing_clip().is_some());

        // Same check when the queued clip exists in the binary table with zero, infinite
        // (5 / f32::MIN_POSITIVE == inf), or non-finite FPS duration, across both try_step and
        // try_fast_forward (F-017 Round 3).
        let mut cat_with_bad_next = AnimCatalog::empty();
        cat_with_bad_next
            .insert_anim_bin(&build_synth_anim_bin(&[
                SynthClip {
                    bank: "rook",
                    name: "atk_pre",
                    facing_mask: 0xff,
                    frame_rate: 30.0,
                    num_frames: 2,
                    bbox: [0.0; 4],
                    elements_per_frame: vec![],
                },
                SynthClip {
                    bank: "rook",
                    name: "bad_zero_next",
                    facing_mask: 0xff,
                    frame_rate: 30.0,
                    num_frames: 0,
                    bbox: [0.0; 4],
                    elements_per_frame: vec![],
                },
                SynthClip {
                    bank: "rook",
                    name: "bad_inf_next",
                    facing_mask: 0xff,
                    frame_rate: f32::MIN_POSITIVE,
                    num_frames: 5,
                    bbox: [0.0; 4],
                    elements_per_frame: vec![],
                },
                SynthClip {
                    bank: "rook",
                    name: "bad_inf_fps_next",
                    facing_mask: 0xff,
                    frame_rate: f32::INFINITY,
                    num_frames: 5,
                    bbox: [0.0; 4],
                    elements_per_frame: vec![],
                },
            ]))
            .unwrap();
        for bad_next in ["bad_zero_next", "bad_inf_next", "bad_inf_fps_next"] {
            let mut qz = AnimState::new();
            qz.set_bank_name("rook");
            qz.facing = Facing::Right;
            qz.play_animation(klei_hash("atk_pre"), false);
            qz.push_animation(klei_hash(bad_next), false);
            evs.clear();
            qz.try_step(&cat_with_bad_next, TICK_DT_F32, &mut evs)
                .unwrap();
            evs.clear();
            assert!(
                matches!(
                    qz.try_step(&cat_with_bad_next, TICK_DT_F32, &mut evs),
                    Err(AnimError::MissingClip { anim_hash, scenario: "step", .. })
                        if anim_hash == klei_hash(bad_next)
                ),
                "bad_next={bad_next} must fail on try_step without consuming queue"
            );
            assert!(evs.is_empty());
            assert_eq!(qz.queue.len(), 1);
            assert!(qz.is_current_animation(klei_hash("atk_pre")));

            assert!(
                matches!(
                    qz.try_fast_forward(&cat_with_bad_next, 0.25, &mut evs),
                    Err(AnimError::MissingClip { anim_hash, scenario: "fast_forward", .. })
                        if anim_hash == klei_hash(bad_next)
                ),
                "bad_next={bad_next} must fail on try_fast_forward without consuming queue"
            );
            assert!(evs.is_empty());
            assert_eq!(qz.queue.len(), 1);
            assert!(qz.is_current_animation(klei_hash("atk_pre")));
        }

        // 7. Catalog::require_clip returns structured MissingClip error.
        assert!(cat
            .require_clip(klei_hash("rook"), klei_hash("atk"), Facing::Right, "test")
            .is_ok());
        assert!(matches!(
            cat.require_clip(klei_hash("rook"), klei_hash("absent"), Facing::Up, "test"),
            Err(AnimError::MissingClip {
                bank_name: Some(ref b),
                facing: Facing::Up,
                scenario: "test",
                ..
            }) if b == "rook"
        ));
    }

    #[test]
    fn malformed_binary_counts_rejected_before_allocation() {
        let mut cat = AnimCatalog::empty();

        // 1. anim.bin hash_table count = u32::MAX (limit) and 10_000 (exceeds remaining bytes)
        for bad_hash_count in [u32::MAX, 10_000_u32] {
            let mut buf = Vec::new();
            buf.extend_from_slice(b"ANIM");
            buf.write_u32::<LittleEndian>(4).unwrap();
            buf.write_u32::<LittleEndian>(0).unwrap(); // total_elements
            buf.write_u32::<LittleEndian>(0).unwrap(); // total_frames
            buf.write_u32::<LittleEndian>(0).unwrap(); // total_events
            buf.write_u32::<LittleEndian>(0).unwrap(); // num_anims
            buf.write_u32::<LittleEndian>(bad_hash_count).unwrap(); // bogus hash count, 0 bytes left
            let err = cat
                .insert_anim_bin(&buf)
                .expect_err("bogus hash table count must be rejected before allocation");
            assert!(
                matches!(
                    err,
                    AnimError::LimitExceeded {
                        field: "hash_table",
                        ..
                    } | AnimError::UnexpectedEof { .. }
                ),
                "bad_hash_count={bad_hash_count}, err={err:?}"
            );
        }

        // 2. anim.bin num_anims = u32::MAX / 10_000 with empty body
        for bad_anims in [u32::MAX, 10_000_u32] {
            let mut buf = Vec::new();
            buf.extend_from_slice(b"ANIM");
            buf.write_u32::<LittleEndian>(4).unwrap();
            buf.write_u32::<LittleEndian>(0).unwrap();
            buf.write_u32::<LittleEndian>(0).unwrap();
            buf.write_u32::<LittleEndian>(0).unwrap();
            buf.write_u32::<LittleEndian>(bad_anims).unwrap();
            let err = cat
                .insert_anim_bin(&buf)
                .expect_err("bogus num_anims must fail before Vec reservation");
            assert!(matches!(
                err,
                AnimError::LimitExceeded { .. } | AnimError::UnexpectedEof { .. }
            ));
            let sym_err = crate::parser::parse_anim_bin_symbols(&buf)
                .expect_err("symbol parser must also reject bogus num_anims");
            assert!(matches!(
                sym_err,
                AnimError::LimitExceeded { .. } | AnimError::UnexpectedEof { .. }
            ));
        }

        // 3. anim.bin num_frames = 50_000 with 0 bytes remaining
        {
            let mut buf = Vec::new();
            buf.extend_from_slice(b"ANIM");
            buf.write_u32::<LittleEndian>(4).unwrap();
            buf.write_u32::<LittleEndian>(0).unwrap();
            buf.write_u32::<LittleEndian>(50_000).unwrap();
            buf.write_u32::<LittleEndian>(0).unwrap();
            buf.write_u32::<LittleEndian>(1).unwrap(); // num_anims
            buf.write_u32::<LittleEndian>(1).unwrap();
            buf.extend_from_slice(b"a");
            buf.push(0xff);
            buf.write_u32::<LittleEndian>(klei_hash("b")).unwrap();
            buf.write_f32::<LittleEndian>(30.0).unwrap();
            buf.write_u32::<LittleEndian>(50_000).unwrap(); // num_frames, 0 bytes left
            assert!(matches!(
                cat.insert_anim_bin(&buf),
                Err(AnimError::UnexpectedEof { .. })
            ));
            assert!(matches!(
                crate::parser::parse_anim_bin_symbols(&buf),
                Err(AnimError::UnexpectedEof { .. })
            ));
        }

        // 4. build.bin num_symbols = u32::MAX / 50_000 and bogus hash_table count
        for bad_syms in [u32::MAX, 50_000_u32] {
            let mut buf = Vec::new();
            buf.extend_from_slice(b"BILD");
            buf.write_u32::<LittleEndian>(6).unwrap();
            buf.write_u32::<LittleEndian>(bad_syms).unwrap(); // num_symbols
            buf.write_u32::<LittleEndian>(0).unwrap(); // num_frames
            buf.write_u32::<LittleEndian>(1).unwrap();
            buf.extend_from_slice(b"w");
            buf.write_u32::<LittleEndian>(0).unwrap(); // num_atlases
            let err = cat
                .insert_build_bin(&buf)
                .expect_err("bogus build num_symbols must fail before reservation");
            assert!(matches!(
                err,
                AnimError::LimitExceeded { .. } | AnimError::UnexpectedEof { .. }
            ));
        }
    }

    #[test]
    fn zip_archive_decompression_enforces_aggregate_and_entry_budgets() {
        use std::io::Write;
        use zip::write::SimpleFileOptions;
        use zip::CompressionMethod;

        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "dst_anim_budget_test_{}_{}",
            std::process::id(),
            stamp
        ));
        let anim_dir = root.join("anim");
        let bundle_dir = root.join("databundles");
        std::fs::create_dir_all(&anim_dir).unwrap();
        std::fs::create_dir_all(&bundle_dir).unwrap();

        let make_zip_bytes = |anim_bytes: &[u8], build_bytes: Option<&[u8]>| -> Vec<u8> {
            let mut cursor = std::io::Cursor::new(Vec::new());
            {
                let mut zw = zip::ZipWriter::new(&mut cursor);
                let opts =
                    SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
                zw.start_file("anim.bin", opts).unwrap();
                zw.write_all(anim_bytes).unwrap();
                if let Some(bb) = build_bytes {
                    zw.start_file("build.bin", opts).unwrap();
                    zw.write_all(bb).unwrap();
                }
                zw.finish().unwrap();
            }
            cursor.into_inner()
        };

        let anim_a = build_synth_anim_bin(&[SynthClip {
            bank: "alpha",
            name: "idle",
            facing_mask: 0xff,
            frame_rate: 30.0,
            num_frames: 20,
            bbox: [0.0; 4],
            elements_per_frame: vec![],
        }]);
        let build_a = build_synth_build_bin("alpha_build", &["torso", "head"]);
        let anim_b = build_synth_anim_bin(&[SynthClip {
            bank: "beta",
            name: "run",
            facing_mask: 0xff,
            frame_rate: 30.0,
            num_frames: 30,
            bbox: [0.0; 4],
            elements_per_frame: vec![],
        }]);
        let inner_zip_bytes = make_zip_bytes(&anim_b, None);

        std::fs::write(anim_dir.join("alpha.zip"), make_zip_bytes(&anim_a, Some(&build_a)))
            .unwrap();
        {
            let f = std::fs::File::create(bundle_dir.join("anim_dynamic.zip")).unwrap();
            let mut outer = zip::ZipWriter::new(f);
            let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
            outer.start_file("beta.zip", opts).unwrap();
            outer.write_all(&inner_zip_bytes).unwrap();
            outer.finish().unwrap();
        }

        // Full load under default budget succeeds and populates both static + nested clips.
        let cat = AnimCatalog::load_from_dst_data_dir(&root, true).unwrap();
        assert!(cat
            .resolve_clip(klei_hash("alpha"), klei_hash("idle"), Facing::Right)
            .is_some());
        assert!(cat
            .resolve_clip(klei_hash("beta"), klei_hash("run"), Facing::Right)
            .is_some());
        assert!(cat.build_has_symbol(klei_hash("alpha_build"), klei_hash("head")));
        let total_decompressed = cat.stats().decompressed_bytes;
        assert!(total_decompressed >= (anim_a.len() + build_a.len() + anim_b.len()) as u64);

        // Tight aggregate budget strictly below total decompressed size must abort cleanly.
        let tiny_budget = (anim_a.len() / 2).max(1) as u64;
        let err = AnimCatalog::load_from_dst_data_dir_with_budget(&root, true, tiny_budget)
            .expect_err("aggregate budget must reject archives exceeding byte cap");
        assert!(
            matches!(err, AnimError::AggregateBudgetExceeded { limit, .. } if limit == tiny_budget),
            "err={err:?}"
        );

        // Per-entry limit + untrusted huge declared_size (u64::MAX) must NOT OOM and must abort
        // with DecompressionLimitExceeded as soon as actual read bytes exceed entry_limit.
        let payload = vec![0xAB_u8; 512];
        let entry_err = crate::catalog::read_zip_entry_bounded(
            std::io::Cursor::new(&payload),
            "bomb.zip:anim.bin",
            Path::new("bomb.zip"),
            u64::MAX,
            64,
            None,
        )
        .expect_err("entry exceeding per-entry cap must fail without OOM");
        assert!(
            matches!(entry_err, AnimError::DecompressionLimitExceeded { limit: 64, .. }),
            "entry_err={entry_err:?}"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    /// Regression test for F-062:
    /// 1. Metadata pass and lazy symbol pass enforce the EXACT same `MAX_ELEMENTS_PER_FRAME`
    ///    ceiling on a shared boundary fixture (`MAX` accepted by both, `MAX + 1` rejected by both).
    /// 2. Lazy symbol load failures return `Err(AnimError)` via `try_symbol_transform` and never
    ///    poison `symbol_cache` as missing symbols.
    #[test]
    fn metadata_and_symbol_passes_share_element_ceiling_and_never_poison_cache() {
        use std::io::Write;
        use zip::write::SimpleFileOptions;
        use zip::CompressionMethod;

        let build_many_el_anim = |n_elems: u32| -> Vec<u8> {
            let bank_hash = klei_hash("many");
            let sym_hash = klei_hash("marker");
            let mut out = Vec::with_capacity(128 + (n_elems as usize) * 40);
            out.extend_from_slice(b"ANIM");
            out.write_u32::<LittleEndian>(4).unwrap();
            out.write_u32::<LittleEndian>(n_elems).unwrap(); // total_elements
            out.write_u32::<LittleEndian>(1).unwrap(); // total_frames
            out.write_u32::<LittleEndian>(0).unwrap(); // total_events
            out.write_u32::<LittleEndian>(1).unwrap(); // num_anims
            out.write_u32::<LittleEndian>(4).unwrap();
            out.extend_from_slice(b"idle");
            out.push(0xff);
            out.write_u32::<LittleEndian>(bank_hash).unwrap();
            out.write_f32::<LittleEndian>(30.0).unwrap();
            out.write_u32::<LittleEndian>(1).unwrap(); // num_frames
            // frame bbox (16 bytes)
            for _ in 0..4 {
                out.write_f32::<LittleEndian>(0.0).unwrap();
            }
            out.write_u32::<LittleEndian>(0).unwrap(); // num_ev
            out.write_u32::<LittleEndian>(n_elems).unwrap(); // num_el
            for i in 0..n_elems {
                out.write_u32::<LittleEndian>(if i == 0 { sym_hash } else { 0x1234_5678 })
                    .unwrap();
                out.write_u32::<LittleEndian>(0).unwrap();
                out.write_u32::<LittleEndian>(0).unwrap();
                out.write_f32::<LittleEndian>(1.0).unwrap();
                out.write_f32::<LittleEndian>(0.0).unwrap();
                out.write_f32::<LittleEndian>(0.0).unwrap();
                out.write_f32::<LittleEndian>(1.0).unwrap();
                out.write_f32::<LittleEndian>(42.0).unwrap();
                out.write_f32::<LittleEndian>(-10.0).unwrap();
                out.write_f32::<LittleEndian>(0.0).unwrap();
            }
            // hash table: 1 entry ("many")
            out.write_u32::<LittleEndian>(1).unwrap();
            out.write_u32::<LittleEndian>(bank_hash).unwrap();
            out.write_u32::<LittleEndian>(4).unwrap();
            out.extend_from_slice(b"many");
            out
        };

        // Exact ceiling: BOTH metadata and lazy symbol passes accept it cleanly.
        let at_limit = build_many_el_anim(MAX_ELEMENTS_PER_FRAME as u32);
        let mut cat = AnimCatalog::empty();
        cat.insert_anim_bin(&at_limit)
            .expect("exact MAX_ELEMENTS_PER_FRAME must pass metadata scan");
        let tf = cat
            .try_symbol_transform(
                klei_hash("many"),
                klei_hash("idle"),
                Facing::Right,
                0,
                klei_hash("marker"),
            )
            .expect("exact MAX_ELEMENTS_PER_FRAME must pass lazy symbol scan")
            .expect("marker symbol must be found");
        assert!((tf.m_tx - 42.0).abs() < 1e-6);

        // Ceiling + 1: BOTH metadata and lazy symbol passes reject with LimitExceeded.
        let over_limit = build_many_el_anim((MAX_ELEMENTS_PER_FRAME + 1) as u32);
        assert!(matches!(
            cat.insert_anim_bin(&over_limit),
            Err(AnimError::LimitExceeded {
                field: "num_elements",
                ..
            })
        ));
        assert!(matches!(
            crate::parser::parse_anim_bin_symbols(&over_limit),
            Err(AnimError::LimitExceeded {
                field: "num_elements",
                ..
            })
        ));

        // Lazy load I/O error surfaces via try_symbol_transform and NEVER poisons symbol_cache.
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "dst_anim_lazy_err_test_{}_{}",
            std::process::id(),
            stamp
        ));
        let anim_dir = root.join("anim");
        std::fs::create_dir_all(&anim_dir).unwrap();
        let zip_path = anim_dir.join("lazy_bank.zip");

        let anim_bytes = build_synth_anim_bin(&[SynthClip {
            bank: "lazy_bank",
            name: "shoot",
            facing_mask: 0xff,
            frame_rate: 30.0,
            num_frames: 2,
            bbox: [0.0; 4],
            elements_per_frame: vec![(
                "muzzle",
                SymbolTransform {
                    symbol_hash: klei_hash("muzzle"),
                    symbol_frame: 0,
                    layer_hash: 0,
                    m_a: 1.0,
                    m_b: 0.0,
                    m_c: 0.0,
                    m_d: 1.0,
                    m_tx: 15.0,
                    m_ty: -30.0,
                    z_index: 0.0,
                },
            )],
        }]);
        let write_zip = |path: &Path, payload: &[u8]| {
            let f = std::fs::File::create(path).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
            zw.start_file("anim.bin", opts).unwrap();
            zw.write_all(payload).unwrap();
            zw.finish().unwrap();
        };
        write_zip(&zip_path, &anim_bytes);

        let disk_cat = AnimCatalog::load_from_dst_data_dir(&root, false).unwrap();

        // Remove archive before first lazy symbol query -> must return Err(Io), NOT Ok(None).
        std::fs::remove_file(&zip_path).unwrap();
        let io_err = disk_cat
            .try_symbol_transform(
                klei_hash("lazy_bank"),
                klei_hash("shoot"),
                Facing::Right,
                0,
                klei_hash("muzzle"),
            )
            .expect_err("missing archive during lazy load must surface Err, not Ok(None)");
        assert!(matches!(io_err, AnimError::Io { .. }), "io_err={io_err:?}");

        // Restore archive -> retry must succeed (proving the cache was NOT poisoned by the error).
        write_zip(&zip_path, &anim_bytes);
        let found = disk_cat
            .try_symbol_transform(
                klei_hash("lazy_bank"),
                klei_hash("shoot"),
                Facing::Right,
                0,
                klei_hash("muzzle"),
            )
            .expect("retry after restoring archive must succeed")
            .expect("muzzle transform must be returned");
        assert!((found.m_tx - 15.0).abs() < 1e-6);

        // Genuinely absent symbol on a valid bank still returns Ok(None).
        assert_eq!(
            disk_cat
                .try_symbol_transform(
                    klei_hash("lazy_bank"),
                    klei_hash("shoot"),
                    Facing::Right,
                    0,
                    klei_hash("no_such_symbol"),
                )
                .unwrap(),
            None
        );

        let _ = std::fs::remove_dir_all(&root);
    }
}
