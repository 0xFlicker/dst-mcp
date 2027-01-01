//! Zero-dependency local HTTP/1.1 replay viewer server, embedded vanilla HTML5 Canvas UI,
//! and pure-Rust local KTEX BC3/DXT5 + XML atlas extractor (`ARCHITECTURE_SPEC.md` §5.8).

pub mod ktex;
pub mod server;
pub mod tools;

pub use ktex::anim_sheets::{
    extract_anim_sheets, AnimClipSpan, AnimSheetEntry, AnimSheetManifest,
};
pub use ktex::{
    decode_bc1_block, decode_bc2_block, decode_bc3_block, decode_ktex, decode_ktex_file,
    extract_atlas_sprites, extract_dst_assets, parse_atlas_xml, parse_ktex_header, AssetManifest,
    AtlasElement, AtlasXml, KtexError, KtexHeader, KtexMipHeader, KtexPixelFormat, RgbaImage,
    KTEX_MAGIC, MAX_KTEX_DIM, MAX_KTEX_PIXELS,
};
pub use server::{
    is_loopback_host, resolve_sandboxed_asset, AssetPathError, RlTelemetryHeader, RlTelemetryStep, ViewerConfig, ViewerError,
    ViewerHandle, ViewerServer, DEFAULT_REQUEST_DEADLINE, MAX_CONCURRENT_CONNECTIONS,
    MAX_HEADER_BYTES, MAX_KEEPALIVE_REQUESTS,
};
pub use tools::{
    compact_telemetry_dir, compact_telemetry_file, convert_trace_to_dstreplay, CompactDirReport,
    CompactFileReport, ConvertReport,
};

#[cfg(test)]
mod tests {
    mod icons;

    use super::*;
    use byteorder::{LittleEndian, WriteBytesExt};
    use dst_core::{Guid, Vec3, TICK_DT_F64};
    use dst_replay::{
        fog_set_tile, EntitySnap, EventKind, HeatCell, MapOverlaySnap, MapPeak, PlayerSnap,
        RankedFrontier, ReplayEvent, ReplayFrame, ReplayMetadata, ReplayShard, ReplayStaticWorld,
        ReplayWriter,
    };
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_tmp(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("dst_viewer_{name}_{nanos}"))
    }

    fn parse_http_response(raw: &[u8]) -> (u16, String, Vec<u8>) {
        let sep = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("HTTP header separator");
        let head = String::from_utf8_lossy(&raw[..sep]).to_string();
        let status: u16 = head
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        (status, head, raw[sep + 4..].to_vec())
    }

    fn dispatch_get(srv: &ViewerServer, path: &str, host: &str) -> (u16, Vec<u8>) {
        let req = format!("GET {path} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n");
        let raw = srv.dispatch_raw_http(req.as_bytes());
        let (st, _, body) = parse_http_response(&raw);
        (st, body)
    }

    fn generate_test_replay(path: &std::path::Path, x_shift: f32) {
        generate_with_id(path, x_shift, None);
    }

    fn generate_with_id(path: &std::path::Path, x_shift: f32, id: Option<&str>) {
        let w = 16u16;
        let h = 16u16;
        let mut init_fog = vec![0u64; ((w as usize) * (h as usize)).div_ceil(64)];
        fog_set_tile(&mut init_fog, w, h, 8, 8);
        let world = ReplayStaticWorld {
            width: w,
            height: h,
            tile_scale: 4.0,
            tiles: vec![6u16; (w as usize) * (h as usize)],
            initial_fog_bitset: init_fog,
            ..ReplayStaticWorld::default()
        };
        let meta = ReplayMetadata {
            recording_id: id.map(str::to_owned),
            label: if x_shift == 0.0 { "ref_run" } else { "cand_run" }.to_string(),
            world_source: "unit_test".to_string(),
            shard: ReplayShard::Surface,
            seed: 1337,
            outcome: "won".to_string(),
            ..ReplayMetadata::default()
        };
        let mut writer = ReplayWriter::create(path, meta, world).unwrap();
        for tick in 0..20u32 {
            let mut f = ReplayFrame {
                tick,
                sim_t: (tick as f64) * TICK_DT_F64,
                player: Some(PlayerSnap {
                    guid: Guid(1),
                    pos: Vec3::new(
                        tick as f32 * 0.5 + if tick >= 10 { x_shift } else { 0.0 },
                        0.0,
                        0.0,
                    ),
                    hp: 150.0,
                    anim: "run_loop".to_string(),
                    ..PlayerSnap::default()
                }),
                entities: vec![EntitySnap {
                    guid: Guid(2),
                    slot: (tick == 0).then_some(0),
                    prefab: "spider".to_string(),
                    pos: Vec3::new(6.0, 0.0, 2.0),
                    phys_radius: 0.5,
                    hp: Some(100.0),
                    hp_max: Some(100.0),
                    ..EntitySnap::default()
                }],
                ..ReplayFrame::default()
            };
            if tick == 5 {
                f.fog_deltas.push((9, 8));
                f.events.push(ReplayEvent {
                    tick: 5,
                    sim_t: f.sim_t,
                    kind: EventKind::Hit,
                    actor: Some(Guid(1)),
                    target: Some(Guid(2)),
                    value: 34.0,
                    detail: "hit spider".to_string(),
                });
                f.map_overlay = Some(MapOverlaySnap {
                    target: "pigking".to_string(),
                    peaks: vec![MapPeak { wx: 12.0, wz: -8.0, prob: 0.9 }],
                    ranked_frontiers: vec![RankedFrontier {
                        wx: 4.0,
                        wz: -4.0,
                        score: 0.85,
                        expected_time: 8.0,
                    }],
                    heat_cells: vec![HeatCell { wx: 12.0, wz: -8.0, prob_u8: 230 }],
                });
            }
            writer.push_frame(&f).unwrap();
        }
        writer.finish().unwrap();
    }

    fn build_synthetic_ktex(fmt: KtexPixelFormat, w: u16, h: u16, payload: &[u8]) -> Vec<u8> {
        let mut ktex = Vec::new();
        ktex.extend_from_slice(&KTEX_MAGIC);
        let packed: u32 = ((fmt as u32) << 4) | (1u32 << 9) | (1u32 << 13) | (3u32 << 18);
        ktex.write_u32::<LittleEndian>(packed).unwrap();
        ktex.write_u16::<LittleEndian>(w).unwrap();
        ktex.write_u16::<LittleEndian>(h).unwrap();
        ktex.write_u16::<LittleEndian>(w.saturating_mul(4)).unwrap();
        ktex.write_u32::<LittleEndian>(payload.len() as u32).unwrap();
        ktex.extend_from_slice(payload);
        ktex
    }

    #[test]
    fn loopback_host_validation_rules() {
        assert!(is_loopback_host("127.0.0.1"));
        assert!(is_loopback_host("127.0.0.1:8770"));
        assert!(is_loopback_host("localhost"));
        assert!(is_loopback_host("LOCALHOST:8080"));
        assert!(is_loopback_host("[::1]"));
        assert!(is_loopback_host("[::1]:8770"));

        assert!(!is_loopback_host(""));
        assert!(!is_loopback_host("evil.com"));
        assert!(!is_loopback_host("127.0.0.1.evil.com"));
        assert!(!is_loopback_host("localhost.evil.com:8770"));
        assert!(!is_loopback_host("192.168.1.5:8770"));
        assert!(!is_loopback_host("0.0.0.0:8770"));
        assert!(!is_loopback_host("127.0.0.1:notaport"));
        assert!(!is_loopback_host("[::2]:8770"));
    }

    #[test]
    fn sandboxed_asset_path_rejects_traversal_and_symlink_escape() {
        let dir = unique_tmp("assets_sandbox");
        let sub = dir.join("tiles");
        std::fs::create_dir_all(&sub).unwrap();
        let good_file = sub.join("grass.png");
        std::fs::write(&good_file, b"PNGDATA").unwrap();

        let outside_file = unique_tmp("outside_secret.txt");
        std::fs::write(&outside_file, b"SECRET").unwrap();

        assert_eq!(
            resolve_sandboxed_asset(&dir, "tiles/grass.png").unwrap(),
            std::fs::canonicalize(&good_file).unwrap()
        );
        assert_eq!(
            resolve_sandboxed_asset(&dir, "tiles/missing.png"),
            Err(AssetPathError::NotFound)
        );
        for bad in [
            "../outside_secret.txt",
            "tiles/../../etc/passwd",
            "%2e%2e/outside_secret.txt",
            "tiles/%2e%2e/%2e%2e/etc/passwd",
            "/etc/passwd",
            "tiles\\grass.png",
            "tiles/grass.png%00.txt",
            "",
        ] {
            assert_eq!(
                resolve_sandboxed_asset(&dir, bad),
                Err(AssetPathError::Forbidden),
                "expected Forbidden for {bad}"
            );
        }

        #[cfg(unix)]
        {
            let link_path = dir.join("escape.png");
            std::os::unix::fs::symlink(&outside_file, &link_path).unwrap();
            assert_eq!(
                resolve_sandboxed_asset(&dir, "escape.png"),
                Err(AssetPathError::Forbidden)
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_file(&outside_file);
    }

    #[test]
    fn http_server_endpoints_security_and_diff_integration() {
        let dir = unique_tmp("http_e2e");
        std::fs::create_dir_all(&dir).unwrap();
        let ref_path = dir.join("ref.dstreplay");
        let cand_path = dir.join("cand.dstreplay");
        let assets_dir = dir.join("textures");
        std::fs::create_dir_all(assets_dir.join("tiles")).unwrap();
        std::fs::write(assets_dir.join("tiles/grass.png"), b"\x89PNGFAKE").unwrap();
        std::fs::write(
            assets_dir.join("manifest.json"),
            r#"{"available":true,"tiles":{"grass":"tiles/grass.png"},"minimap":{},"inventory":{}}"#,
        )
        .unwrap();

        generate_test_replay(&ref_path, 0.0);
        generate_test_replay(&cand_path, 0.75);

        let srv = ViewerServer::bind(ViewerConfig {
            replay_path: ref_path.clone(),
            diff_path: Some(cand_path.clone()),
            port: 0,
            assets_dir: Some(assets_dir.clone()),
        })
        .unwrap();
        assert_eq!(srv.local_addr().ip(), std::net::Ipv4Addr::LOCALHOST);
        let host = format!("127.0.0.1:{}", srv.local_addr().port());

        // 1. Reject non-loopback & missing Host headers (403) and POST (405).
        let (st, _) = dispatch_get(&srv, "/api/meta", "evil.example.com:8770");
        assert_eq!(st, 403);
        let raw_no_host = srv.dispatch_raw_http(b"GET /api/meta HTTP/1.1\r\nConnection: close\r\n\r\n");
        assert_eq!(parse_http_response(&raw_no_host).0, 403);
        let raw_post = srv.dispatch_raw_http(
            format!("POST /api/meta HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n").as_bytes(),
        );
        assert_eq!(parse_http_response(&raw_post).0, 405);

        // 2. HTML UI at `/`.
        let (st, body) = dispatch_get(&srv, "/", &host);
        assert_eq!(st, 200);
        let html = String::from_utf8(body).unwrap();
        assert!(html.contains("DST-VIEWER") && html.contains("canvasMain"));

        // 3. `/api/meta` reports diff & exact first divergence at tick 10.
        let (st, body) = dispatch_get(&srv, "/api/meta", &host);
        assert_eq!(st, 200);
        let meta: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(meta["total_ticks"], 20);
        assert_eq!(meta["has_diff"], true);
        assert_eq!(meta["assets_available"], true);
        assert_eq!(meta["divergence_summary"]["first_divergence_tick"], 10);

        // 4. `/api/terrain`
        let (st, body) = dispatch_get(&srv, "/api/terrain", &host);
        assert_eq!(st, 200);
        let tr: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(tr["width"], 16);
        assert_eq!(tr["tiles"].as_array().unwrap().len(), 256);

        // 5. `/api/frame?tick=12&diff_tick=12`
        let (st, body) = dispatch_get(&srv, "/api/frame?tick=12&diff_tick=12", &host);
        assert_eq!(st, 200);
        let fr: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(fr["tick"], 12);
        assert_eq!(fr["delta"]["diverged"], true);
        let err = fr["delta"]["player_pos_err"].as_f64().unwrap();
        assert!((err - 0.75).abs() < 1e-4);

        // 6. `/api/fog?tick=5`
        let (st, body) = dispatch_get(&srv, "/api/fog?tick=5", &host);
        assert_eq!(st, 200);
        let fg: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(fg["seeable_count"], 2); // initial (8,8) + tick 5 (9,8)

        // 7. `/api/events?from=0&to=19`
        let (st, body) = dispatch_get(&srv, "/api/events?from=0&to=19", &host);
        assert_eq!(st, 200);
        let ev: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(ev["events"].as_array().unwrap().len(), 1);
        assert_eq!(ev["events"][0]["tick"], 5);

        // 8. `/api/map_overlay?tick=10&target=pigking`
        let (st, body) = dispatch_get(&srv, "/api/map_overlay?tick=10&target=pigking", &host);
        assert_eq!(st, 200);
        let ov: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(ov["overlay"]["target"], "pigking");
        assert_eq!(ov["overlay"]["peaks"].as_array().unwrap().len(), 1);

        // 9. `/api/assets/manifest`, `/assets/<safe>`, and traversal rejection!
        let (st, body) = dispatch_get(&srv, "/api/assets/manifest", &host);
        assert_eq!(st, 200);
        let mf: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(mf["available"], true);
        let (st, body) = dispatch_get(&srv, "/assets/tiles/grass.png", &host);
        assert_eq!(st, 200);
        assert_eq!(body, b"\x89PNGFAKE");
        let (st, _) = dispatch_get(&srv, "/assets/../../etc/passwd", &host);
        assert_eq!(st, 403);
        let (st, _) = dispatch_get(&srv, "/assets/%2e%2e/ref.dstreplay", &host);
        assert_eq!(st, 403);
        let (st, _) = dispatch_get(&srv, "/assets/tiles/missing.png", &host);
        assert_eq!(st, 404);

        // 10. `/api/version` + HTTP/1.1 keep-alive pipelining of 2 requests in one stream.
        let pipelined = format!(
            "GET /api/version HTTP/1.1\r\nHost: {host}\r\n\r\nGET /api/frame?tick=0 HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n"
        );
        let raw_pipe = srv.dispatch_raw_http(pipelined.as_bytes());
        let pipe_str = String::from_utf8_lossy(&raw_pipe);
        assert_eq!(pipe_str.matches("HTTP/1.1 200 OK").count(), 2);
        assert!(pipe_str.contains("\"total_ticks\":20"));
        assert!(pipe_str.contains("\"tick\":0"));

        // 11. Spawn real TCP listener & verify clean non-blocking shutdown (and real TCP roundtrip when permitted).
        let handle = srv.spawn().unwrap();
        let addr = handle.addr();
        if let Ok(mut tcp) = TcpStream::connect(addr) {
            let req = format!(
                "GET /api/version HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
                addr.port()
            );
            tcp.write_all(req.as_bytes()).unwrap();
            let mut resp = Vec::new();
            tcp.read_to_end(&mut resp).unwrap();
            assert_eq!(parse_http_response(&resp).0, 200);
        }
        handle.shutdown();

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ktex_bc3_bc1_bc2_rgba_decoders_and_directory_extractor() {
        // Test BC3 block alpha interpolation mode 1 (a0 > a1) & RGB565 endpoints:
        let mut blk1 = [0u8; 16];
        blk1[0] = 210;
        blk1[1] = 0;
        let alpha_bits: u64 = (2u64 << 3) | (1u64 << 6);
        for i in 0..6 {
            blk1[2 + i] = ((alpha_bits >> (8 * i)) & 0xFF) as u8;
        }
        blk1[8..10].copy_from_slice(&0xF800u16.to_le_bytes()); // red (255,0,0)
        blk1[10..12].copy_from_slice(&0x001Fu16.to_le_bytes()); // blue (0,0,255)
        let color_bits: u32 = (1u32 << 2) | (2u32 << 4);
        blk1[12..16].copy_from_slice(&color_bits.to_le_bytes());

        let px1 = decode_bc3_block(&blk1);
        assert_eq!(px1[0], [255, 0, 0, 210]);
        assert_eq!(px1[1], [0, 0, 255, 180]);
        assert_eq!(px1[2], [170, 0, 85, 0]);

        // Test BC3 block alpha interpolation mode 2 (a0 <= a1): idx 6 = 0, idx 7 = 255.
        let mut blk2 = [0u8; 16];
        blk2[0] = 50;
        blk2[1] = 200;
        let alpha_bits2: u64 = 6u64 | (7u64 << 3) | (2u64 << 6);
        for i in 0..6 {
            blk2[2 + i] = ((alpha_bits2 >> (8 * i)) & 0xFF) as u8;
        }
        blk2[8..10].copy_from_slice(&0x07E0u16.to_le_bytes()); // pure green
        blk2[10..12].copy_from_slice(&0x07E0u16.to_le_bytes());
        let px2 = decode_bc3_block(&blk2);
        assert_eq!(px2[0], [0, 255, 0, 0]);
        assert_eq!(px2[1], [0, 255, 0, 255]);
        assert_eq!(px2[2], [0, 255, 0, 80]);

        // Test BC1 3-color + transparent mode (c0 <= c1 -> idx 3 = [0,0,0,0]).
        let mut bc1 = [0u8; 8];
        bc1[0..2].copy_from_slice(&0x001Fu16.to_le_bytes()); // blue
        bc1[2..4].copy_from_slice(&0xF800u16.to_le_bytes()); // red (c0 < c1)
        let bc1_idx: u32 = 3u32; // pixel 0 -> transparent
        bc1[4..8].copy_from_slice(&bc1_idx.to_le_bytes());
        assert_eq!(decode_bc1_block(&bc1, false)[0], [0, 0, 0, 0]);

        // Test BC2 explicit 4-bit alpha (nibble 0xA -> 0xAA).
        let mut bc2 = [0u8; 16];
        bc2[0] = 0xFA; // px0 alpha=0xAA, px1 alpha=0xFF
        bc2[8..10].copy_from_slice(&0xFFFFu16.to_le_bytes());
        bc2[10..12].copy_from_slice(&0xFFFFu16.to_le_bytes());
        let px_bc2 = decode_bc2_block(&bc2);
        assert_eq!(px_bc2[0], [255, 255, 255, 0xAA]);
        assert_eq!(px_bc2[1], [255, 255, 255, 0xFF]);

        // End-to-end `extract_dst_assets` on a synthetic DST `data/` tree.
        let fake_dst = unique_tmp("fake_dst_data");
        let out_dir = unique_tmp("fake_tex_out");
        std::fs::create_dir_all(fake_dst.join("levels/tiles")).unwrap();
        std::fs::create_dir_all(fake_dst.join("minimap")).unwrap();
        std::fs::create_dir_all(fake_dst.join("images")).unwrap();

        let ktex_bc3 = build_synthetic_ktex(KtexPixelFormat::Dxt5, 4, 4, &blk1);
        std::fs::write(fake_dst.join("levels/tiles/grass.tex"), &ktex_bc3).unwrap();
        std::fs::write(fake_dst.join("minimap/minimap_atlas1.tex"), &ktex_bc3).unwrap();
        std::fs::write(
            fake_dst.join("minimap/minimap_data1.xml"),
            r#"<Atlas><Texture filename="minimap_atlas1.tex" /><Elements><Element name="pigking.tex" u1="0.0" u2="0.5" v1="0.0" v2="0.5" /></Elements></Atlas>"#,
        )
        .unwrap();

        let manifest = extract_dst_assets(&fake_dst, &out_dir).unwrap();
        assert!(manifest.available);
        assert_eq!(manifest.tiles.get("grass").map(String::as_str), Some("tiles/grass.png"));
        assert_eq!(manifest.minimap.get("pigking").map(String::as_str), Some("minimap/pigking.png"));
        assert!(out_dir.join("manifest.json").is_file());

        // Verify extracted PNG vertical OpenGL flip: bottom_left (u=[0,0.5], v=[0,0.5]) row 1 col 0 is sy=0,sx=0 = red [255,0,0,210].
        let f = std::fs::File::open(out_dir.join("minimap/pigking.png")).unwrap();
        let decoder = png::Decoder::new(f);
        let mut reader = decoder.read_info().unwrap();
        let mut out_px = vec![0u8; reader.output_buffer_size()];
        let info = reader.next_frame(&mut out_px).unwrap();
        assert_eq!((info.width, info.height), (2, 2));
        let p_off = 2 * 4;
        assert_eq!(&out_px[p_off..p_off + 4], &[255, 0, 0, 210]);

        let _ = std::fs::remove_dir_all(&fake_dst);
        let _ = std::fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn ktex_rgba8_rgb8_multimip_and_error_handling() {
        // RGBA8 2x2 texture with OpenGL vertical flip: bottom row (sy=0) = red, top row (sy=1) = blue.
        let rgba_payload: Vec<u8> = vec![
            255, 0, 0, 255, 255, 0, 0, 128, // sy = 0 (bottom)
            0, 0, 255, 255, 0, 255, 0, 255, // sy = 1 (top)
        ];
        let ktex_rgba = build_synthetic_ktex(KtexPixelFormat::Rgba8, 2, 2, &rgba_payload);
        let img = decode_ktex(&ktex_rgba, 0).unwrap();
        assert_eq!(&img.data[0..4], &[0, 0, 255, 255]); // dy=0 gets sy=1
        assert_eq!(&img.data[8..12], &[255, 0, 0, 255]); // dy=1 gets sy=0

        // RGB8 2x1 texture -> alpha forced to 255.
        let rgb_payload: Vec<u8> = vec![10, 20, 30, 40, 50, 60];
        let ktex_rgb = build_synthetic_ktex(KtexPixelFormat::Rgb8, 2, 1, &rgb_payload);
        let img_rgb = decode_ktex(&ktex_rgb, 0).unwrap();
        assert_eq!(&img_rgb.data, &[10, 20, 30, 255, 40, 50, 60, 255]);

        // Invalid magic & unsupported pixel format rejected cleanly.
        assert!(matches!(decode_ktex(b"NOPE0000", 0), Err(KtexError::InvalidMagic)));
        let mut bad_fmt = Vec::new();
        bad_fmt.extend_from_slice(&KTEX_MAGIC);
        let packed_bad: u32 = (31u32 << 4) | (1u32 << 13);
        bad_fmt.write_u32::<LittleEndian>(packed_bad).unwrap();
        assert!(matches!(
            decode_ktex(&bad_fmt, 0),
            Err(KtexError::UnsupportedPixelFormat(31))
        ));
    }

    #[test]
    fn http_error_codes_head_and_missing_assets_fallback() {
        let dir = unique_tmp("http_edge");
        std::fs::create_dir_all(&dir).unwrap();
        let ref_path = dir.join("ref.dstreplay");
        generate_test_replay(&ref_path, 0.0);

        // No assets_dir configured -> manifest must report `available: false` (vector fallback).
        let srv = ViewerServer::bind(ViewerConfig {
            replay_path: ref_path.clone(),
            diff_path: None,
            port: 0,
            assets_dir: None,
        })
        .unwrap();
        let host = format!("127.0.0.1:{}", srv.local_addr().port());

        let (st, body) = dispatch_get(&srv, "/api/assets/manifest", &host);
        assert_eq!(st, 200);
        let mf: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(mf["available"], false);

        // Missing/invalid tick -> 400; out-of-range tick -> 404; unknown path -> 404.
        assert_eq!(dispatch_get(&srv, "/api/frame", &host).0, 400);
        assert_eq!(dispatch_get(&srv, "/api/frame?tick=abc", &host).0, 400);
        assert_eq!(dispatch_get(&srv, "/api/frame?tick=9999", &host).0, 404);
        assert_eq!(dispatch_get(&srv, "/api/fog?tick=9999", &host).0, 404);
        assert_eq!(dispatch_get(&srv, "/does/not/exist", &host).0, 404);
        assert_eq!(dispatch_get(&srv, "/assets/tiles/grass.png", &host).0, 404);

        // HEAD / returns 200 with empty body.
        let head_raw = srv.dispatch_raw_http(
            format!("HEAD / HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n").as_bytes(),
        );
        let (st, _, body) = parse_http_response(&head_raw);
        assert_eq!(st, 200);
        assert!(body.is_empty());

        // Oversized headers (>16 KiB) -> 431.
        let huge = format!(
            "GET /api/meta HTTP/1.1\r\nHost: {host}\r\nX-Pad: {}\r\n\r\n",
            "a".repeat(20_000)
        );
        let (st, _, _) = parse_http_response(&srv.dispatch_raw_http(huge.as_bytes()));
        assert_eq!(st, 431);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn f020_f021_f052_cumulative_tile_deltas_overlay_source_tick_and_ui_invariants() {
        let dir = unique_tmp("f020_ui");
        std::fs::create_dir_all(&dir).unwrap();
        let rpl_path = dir.join("tiles.dstreplay");

        let world = ReplayStaticWorld {
            width: 16,
            height: 16,
            tile_scale: 4.0,
            tiles: vec![6u16; 256],
            ..ReplayStaticWorld::default()
        };
        let mut w = ReplayWriter::create(&rpl_path, ReplayMetadata::default(), world).unwrap();
        for tick in 0..16u32 {
            let mut f = ReplayFrame {
                tick,
                sim_t: (tick as f64) * TICK_DT_F64,
                player: Some(PlayerSnap::default()),
                ..ReplayFrame::default()
            };
            if tick == 2 {
                f.map_overlay = Some(MapOverlaySnap {
                    target: "pigking".to_string(),
                    peaks: vec![MapPeak { wx: 2.0, wz: 2.0, prob: 0.4 }],
                    ..MapOverlaySnap::default()
                });
            }
            if tick == 4 {
                f.tile_deltas.push(dst_replay::TileDelta { tx: 3, ty: 4, new_tile: 2 });
            }
            if tick == 7 {
                f.map_overlay = Some(MapOverlaySnap {
                    target: "pigking".to_string(),
                    peaks: vec![MapPeak { wx: 9.0, wz: 9.0, prob: 0.95 }],
                    ..MapOverlaySnap::default()
                });
            }
            if tick == 10 {
                f.tile_deltas.push(dst_replay::TileDelta { tx: 5, ty: 6, new_tile: 10 });
            }
            if tick == 14 {
                f.tile_deltas.push(dst_replay::TileDelta { tx: 3, ty: 4, new_tile: 11 });
            }
            w.push_frame(&f).unwrap();
        }
        w.finish().unwrap();

        let srv = ViewerServer::bind(ViewerConfig {
            replay_path: rpl_path,
            diff_path: None,
            port: 0,
            assets_dir: None,
        })
        .unwrap();
        let host = format!("127.0.0.1:{}", srv.local_addr().port());

        // Cumulative tile deltas: empty at tick 3, edit 1 at tick 6, both (overwritten) at tick 15, reverted on rewind to tick 6!
        let (_, b3) = dispatch_get(&srv, "/api/frame?tick=3", &host);
        let j3: serde_json::Value = serde_json::from_slice(&b3).unwrap();
        assert_eq!(j3["cumulative_tile_deltas"].as_array().unwrap().len(), 0);

        let (_, b6) = dispatch_get(&srv, "/api/frame?tick=6", &host);
        let j6: serde_json::Value = serde_json::from_slice(&b6).unwrap();
        assert_eq!(j6["cumulative_tile_deltas"].as_array().unwrap().len(), 1);
        assert_eq!(j6["cumulative_tile_deltas"][0]["new_tile"], 2);

        let (_, b15) = dispatch_get(&srv, "/api/frame?tick=15", &host);
        let j15: serde_json::Value = serde_json::from_slice(&b15).unwrap();
        let edits15 = j15["cumulative_tile_deltas"].as_array().unwrap();
        assert_eq!(edits15.len(), 2);
        assert_eq!(edits15[0]["new_tile"], 11);
        assert_eq!(edits15[1]["new_tile"], 10);

        // Rewind to tick 6 still reflects only tick 4's edit.
        let (_, b6_again) = dispatch_get(&srv, "/api/frame?tick=6", &host);
        let j6_again: serde_json::Value = serde_json::from_slice(&b6_again).unwrap();
        assert_eq!(j6_again["cumulative_tile_deltas"].as_array().unwrap().len(), 1);
        assert_eq!(j6_again["cumulative_tile_deltas"][0]["new_tile"], 2);

        // F-052: Map overlay source_tick tracks exact rewind within 10-tick window (ticks 9 -> 5).
        let (_, ov9) = dispatch_get(&srv, "/api/map_overlay?tick=9", &host);
        let jov9: serde_json::Value = serde_json::from_slice(&ov9).unwrap();
        assert_eq!(jov9["source_tick"], 7);
        assert_eq!(jov9["overlay"]["peaks"][0]["wx"], 9.0);

        let (_, ov5) = dispatch_get(&srv, "/api/map_overlay?tick=5", &host);
        let jov5: serde_json::Value = serde_json::from_slice(&ov5).unwrap();
        assert_eq!(jov5["source_tick"], 2);
        assert_eq!(jov5["overlay"]["peaks"][0]["wx"], 2.0);

        // Verify HTML invariants: tr declared before tile_deltas use, inflight Map promise sharing, no 10-tick overlay bucket.
        let (_, html_bytes) = dispatch_get(&srv, "/", &host);
        let html = String::from_utf8(html_bytes).unwrap();
        let draw_fn = html.find("function drawWorldPane").unwrap();
        let tr_decl = html[draw_fn..].find("const tr = isDiffPane ? state.diffTerrain : state.terrain;").unwrap();
        let tile_use = html[draw_fn..].find("tileEdits").unwrap();
        assert!(tr_decl < tile_use, "tr must be declared before tile_deltas branch");
        assert!(html.contains("inflight: new Map()"));
        assert!(!html.contains("Math.floor(clamped / 10) * 10"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn f022_mixed_rate_sim_t_frame_alignment_matches_summary() {
        // Live reference at 15 Hz (ticks 0, 1, 2, ... spaced by 2*DT) vs Sim candidate at 30 Hz (ticks 0, 1, 2, ... spaced by 1*DT).
        let mut live_frames = Vec::new();
        let mut sim_frames = Vec::new();
        for i in 0..20u32 {
            let sim_t = (i as f64) * TICK_DT_F64;
            let x = (sim_t as f32) * 6.0;
            sim_frames.push(ReplayFrame {
                tick: i,
                sim_t,
                player: Some(PlayerSnap {
                    pos: Vec3::new(x, 0.0, 0.0),
                    ..PlayerSnap::default()
                }),
                ..ReplayFrame::default()
            });
            if i % 2 == 0 {
                live_frames.push(ReplayFrame {
                    tick: i / 2, // deliberately different tick numbering!
                    sim_t,
                    player: Some(PlayerSnap {
                        pos: Vec3::new(x, 0.0, 0.0),
                        ..PlayerSnap::default()
                    }),
                    ..ReplayFrame::default()
                });
            }
        }
        let r_live = dst_replay::ReplayReader::from_frames(
            ReplayMetadata {
                label: "live_15hz".to_string(),
                is_live_trace: true,
                tick_rate_hz: 15,
                ..ReplayMetadata::default()
            },
            ReplayStaticWorld::default(),
            live_frames,
        )
        .unwrap();
        let r_sim = dst_replay::ReplayReader::from_frames(
            ReplayMetadata {
                label: "sim_30hz".to_string(),
                is_live_trace: false,
                tick_rate_hz: 30,
                ..ReplayMetadata::default()
            },
            ReplayStaticWorld::default(),
            sim_frames,
        )
        .unwrap();

        let srv = ViewerServer::from_readers(r_live, Some(r_sim), 0, None, None, None).unwrap();
        let host = format!("127.0.0.1:{}", srv.local_addr().port());

        let (_, mb) = dispatch_get(&srv, "/api/meta", &host);
        let meta: serde_json::Value = serde_json::from_slice(&mb).unwrap();
        assert_eq!(meta["diff_align_by_sim_t"], true);
        assert!(meta["divergence_summary"]["first_divergence_tick"].is_null());

        // Request live tick 5 (sim_t = 10 * DT): must align to sim tick 10 (NOT sim tick 5!).
        let (st, fb) = dispatch_get(&srv, "/api/frame?tick=5", &host);
        assert_eq!(st, 200);
        let fr: serde_json::Value = serde_json::from_slice(&fb).unwrap();
        assert_eq!(fr["diff_align_mode"], "sim_t");
        assert_eq!(fr["tick"], 5);
        assert_eq!(fr["diff_tick"], 10);
        assert_eq!(fr["delta"]["diverged"], false);
        assert!(fr["delta"]["player_pos_err"].as_f64().unwrap() < 1e-4);

        // Explicit user millisecond offset (+100 ms = +3 ticks @ 30 Hz -> sim tick 13).
        let (st2, fb2) = dispatch_get(&srv, "/api/frame?tick=5&diff_offset_ms=100", &host);
        assert_eq!(st2, 200);
        let fr2: serde_json::Value = serde_json::from_slice(&fb2).unwrap();
        assert_eq!(fr2["diff_tick"], 13);
    }

    #[test]
    fn f050_bounded_unterminated_header_slow_client_and_keepalive_cap() {
        let dir = unique_tmp("f050_http");
        std::fs::create_dir_all(&dir).unwrap();
        let rpl_path = dir.join("r.dstreplay");
        generate_test_replay(&rpl_path, 0.0);

        let srv = ViewerServer::bind(ViewerConfig {
            replay_path: rpl_path,
            diff_path: None,
            port: 0,
            assets_dir: None,
        })
        .unwrap();
        let host = format!("127.0.0.1:{}", srv.local_addr().port());

        // 1. Unterminated 64 KiB request line (no `\n`) rejected immediately with 414 without buffering all 64 KiB.
        let mut unterminated_req = b"GET /".to_vec();
        unterminated_req.resize(64 * 1024, b'x');
        let (st, _, _) = parse_http_response(&srv.dispatch_raw_http(&unterminated_req));
        assert_eq!(st, 414);

        // 2. Unterminated 32 KiB header line (no `\n`) rejected immediately with 431.
        let mut unterminated_hdr = format!("GET /api/meta HTTP/1.1\r\nHost: {host}\r\nX-Big: ").into_bytes();
        unterminated_hdr.resize(32 * 1024, b'y');
        let (st, _, _) = parse_http_response(&srv.dispatch_raw_http(&unterminated_hdr));
        assert_eq!(st, 431);

        // 3. Slow-dripping client exceeding absolute request header deadline -> 408 Request Timeout.
        struct SlowDripReader {
            data: Vec<u8>,
            pos: usize,
            delay: std::time::Duration,
        }
        impl Read for SlowDripReader {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                if self.pos >= self.data.len() {
                    return Ok(0);
                }
                std::thread::sleep(self.delay);
                buf[0] = self.data[self.pos];
                self.pos += 1;
                Ok(1)
            }
        }
        let slow = SlowDripReader {
            data: format!("GET /api/meta HTTP/1.1\r\nHost: {host}\r\n\r\n").into_bytes(),
            pos: 0,
            delay: std::time::Duration::from_millis(8),
        };
        let raw_slow = srv.dispatch_raw_http_reader(slow, Some(std::time::Duration::from_millis(25)));
        assert_eq!(parse_http_response(&raw_slow).0, 408);

        // 4. Keep-alive cap stops at MAX_KEEPALIVE_REQUESTS with `Connection: close`.
        let one_req = format!("GET /api/version HTTP/1.1\r\nHost: {host}\r\n\r\n");
        let many = one_req.repeat(MAX_KEEPALIVE_REQUESTS + 5);
        let raw_many = srv.dispatch_raw_http(many.as_bytes());
        let many_str = String::from_utf8_lossy(&raw_many);
        assert_eq!(many_str.matches("HTTP/1.1 200 OK").count(), MAX_KEEPALIVE_REQUESTS);
        assert!(many_str.contains("Connection: close"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn f051_ktex_rejects_oversized_dimensions_and_short_payload_before_alloc() {
        // Tiny 16-byte payload claiming 65535x65535 BC3 (~16 GiB RGBA) must fail cleanly without OOM!
        let ktex_huge = build_synthetic_ktex(KtexPixelFormat::Dxt5, u16::MAX, u16::MAX, &[0u8; 16]);
        assert!(matches!(decode_ktex(&ktex_huge, 0), Err(KtexError::Malformed(_))));

        // Valid 2048x2048 dimensions claiming only 16 bytes of BC3 payload must fail BEFORE allocating 16 MiB RGBA!
        let ktex_short = build_synthetic_ktex(KtexPixelFormat::Dxt5, 2048, 2048, &[0u8; 16]);
        assert!(matches!(decode_ktex(&ktex_short, 0), Err(KtexError::Malformed(_))));
    }

    #[test]
    fn f020_r2_diff_cumulative_tile_deltas_returned_for_split_pane() {
        let dir = unique_tmp("f020_r2_split");
        std::fs::create_dir_all(&dir).unwrap();
        let ref_path = dir.join("ref.dstreplay");
        let cand_path = dir.join("cand.dstreplay");

        let world = ReplayStaticWorld {
            width: 16,
            height: 16,
            tile_scale: 4.0,
            tiles: vec![6u16; 256],
            ..ReplayStaticWorld::default()
        };
        let mut wr = ReplayWriter::create(&ref_path, ReplayMetadata::default(), world.clone()).unwrap();
        let mut wc = ReplayWriter::create(&cand_path, ReplayMetadata::default(), world).unwrap();
        for tick in 0..10u32 {
            let mut fr = ReplayFrame {
                tick,
                sim_t: (tick as f64) * TICK_DT_F64,
                player: Some(PlayerSnap::default()),
                ..ReplayFrame::default()
            };
            let mut fc = fr.clone();
            if tick == 2 {
                fr.tile_deltas.push(dst_replay::TileDelta { tx: 1, ty: 1, new_tile: 2 });
            }
            if tick == 3 {
                fc.tile_deltas.push(dst_replay::TileDelta { tx: 4, ty: 5, new_tile: 10 });
            }
            wr.push_frame(&fr).unwrap();
            wc.push_frame(&fc).unwrap();
        }
        wr.finish().unwrap();
        wc.finish().unwrap();

        let srv = ViewerServer::bind(ViewerConfig {
            replay_path: ref_path,
            diff_path: Some(cand_path),
            port: 0,
            assets_dir: None,
        })
        .unwrap();
        let host = format!("127.0.0.1:{}", srv.local_addr().port());

        // At tick 7 (well after tick 3), BOTH primary AND candidate historical edits must be present!
        let (st, body) = dispatch_get(&srv, "/api/frame?tick=7", &host);
        assert_eq!(st, 200);
        let j: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(j["cumulative_tile_deltas"].as_array().unwrap().len(), 1);
        assert_eq!(j["cumulative_tile_deltas"][0]["new_tile"], 2);
        assert_eq!(j["diff_cumulative_tile_deltas"].as_array().unwrap().len(), 1);
        assert_eq!(j["diff_cumulative_tile_deltas"][0]["new_tile"], 10);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn f022_r2_sparse_index_alignment_matches_summary_identically() {
        // Primary ticks [0, 2, 6] vs candidate ticks [0, 4, 6] — identical outer tick range (0, 6)
        // and same tick_rate_hz -> numeric index mode!
        // Summary compares index 1 (tick 2 vs tick 4); `/api/frame?tick=2` MUST also pair tick 2 with tick 4!
        let mk = |tick: u32, x: f32| ReplayFrame {
            tick,
            sim_t: (tick as f64) * TICK_DT_F64,
            player: Some(PlayerSnap {
                pos: Vec3::new(x, 0.0, 0.0),
                ..PlayerSnap::default()
            }),
            ..ReplayFrame::default()
        };
        let r_pri = dst_replay::ReplayReader::from_frames(
            ReplayMetadata::default(),
            ReplayStaticWorld::default(),
            vec![mk(0, 0.0), mk(2, 1.0), mk(6, 3.0)],
        )
        .unwrap();
        let r_cand = dst_replay::ReplayReader::from_frames(
            ReplayMetadata::default(),
            ReplayStaticWorld::default(),
            vec![mk(0, 0.0), mk(4, 1.0), mk(6, 3.0)],
        )
        .unwrap();
        let srv = ViewerServer::from_readers(r_pri, Some(r_cand), 0, None, None, None).unwrap();
        let host = format!("127.0.0.1:{}", srv.local_addr().port());

        let (_, mb) = dispatch_get(&srv, "/api/meta", &host);
        let meta: serde_json::Value = serde_json::from_slice(&mb).unwrap();
        assert_eq!(meta["diff_align_by_sim_t"], false);
        assert!(meta["divergence_summary"]["first_divergence_tick"].is_null());

        // `/api/frame?tick=2` -> index 1 -> candidate index 1 (tick 4, x=1.0 -> Δpos=0.0)!
        let (st, fb) = dispatch_get(&srv, "/api/frame?tick=2", &host);
        assert_eq!(st, 200);
        let fr: serde_json::Value = serde_json::from_slice(&fb).unwrap();
        assert_eq!(fr["diff_align_mode"], "index");
        assert_eq!(fr["tick"], 2);
        assert_eq!(fr["diff_tick"], 4);
        assert_eq!(fr["delta"]["diverged"], false);
        assert!(fr["delta"]["player_pos_err"].as_f64().unwrap() < 1e-5);

        // Explicit index offset (+1) shifts candidate index 1 -> index 2 (tick 6).
        let (st2, fb2) = dispatch_get(&srv, "/api/frame?tick=2&diff_offset_ticks=1", &host);
        assert_eq!(st2, 200);
        let fr2: serde_json::Value = serde_json::from_slice(&fb2).unwrap();
        assert_eq!(fr2["diff_tick"], 6);
    }

    #[test]
    fn f059_f060_corrupt_candidate_chunk_fails_server_init_loudly() {
        let dir = unique_tmp("f059_corrupt");
        std::fs::create_dir_all(&dir).unwrap();
        let ref_path = dir.join("ref.dstreplay");
        let cand_path = dir.join("cand.dstreplay");
        generate_test_replay(&ref_path, 0.0);
        generate_test_replay(&cand_path, 0.0);

        // Corrupt a byte inside the candidate's compressed chunk payload (right after static world).
        let mut raw = std::fs::read(&cand_path).unwrap();
        let chunks_off = u64::from_le_bytes(raw[40..48].try_into().unwrap()) as usize;
        raw[chunks_off + 2] ^= 0xFF;
        std::fs::write(&cand_path, &raw).unwrap();

        // ViewerServer::bind MUST fail loudly instead of skipping the unreadable candidate chunk!
        let res = ViewerServer::bind(ViewerConfig {
            replay_path: ref_path,
            diff_path: Some(cand_path),
            port: 0,
            assets_dir: None,
        });
        assert!(res.is_err(), "expected ViewerServer::bind to fail on corrupt candidate chunk");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn f090_r7_non_finite_candidate_displacement_api_and_ui_rendering() {
        // Finite reference frame + candidate with matched NaN entity coordinate ->
        // `/api/meta` and `/api/frame` return HTTP 200 with valid JSON (`max_mob_pos_err: null`,
        // `diverged: true`, `invalid_entity_count: 1`, `detail` explaining non-finite entity),
        // AND embedded UI guards non-finite/null numeric diffs with `fmtUnit`/`fmtNum`.
        let rf = ReplayFrame {
            tick: 0,
            sim_t: 0.0,
            player: Some(PlayerSnap {
                guid: Guid(1),
                prefab: "wilson".to_string(),
                pos: Vec3::new(0.0, 0.0, 0.0),
                hp: 150.0,
                hp_max: 150.0,
                ..PlayerSnap::default()
            }),
            entities: vec![EntitySnap {
                guid: Guid(2),
                prefab: "spider".to_string(),
                pos: Vec3::new(3.0, 0.0, 0.0),
                ..EntitySnap::default()
            }],
            ..ReplayFrame::default()
        };
        let mut cf = rf.clone();
        cf.entities[0].pos.x = f32::NAN;

        let r_pri = dst_replay::ReplayReader::from_frames(
            ReplayMetadata::default(),
            ReplayStaticWorld::default(),
            vec![rf],
        )
        .unwrap();
        let r_cand = dst_replay::ReplayReader::from_frames(
            ReplayMetadata::default(),
            ReplayStaticWorld::default(),
            vec![cf],
        )
        .unwrap();
        let srv = ViewerServer::from_readers(r_pri, Some(r_cand), 0, None, None, None).unwrap();
        let host = format!("127.0.0.1:{}", srv.local_addr().port());

        let (ms, mb) = dispatch_get(&srv, "/api/meta", &host);
        assert_eq!(ms, 200);
        let meta: serde_json::Value = serde_json::from_slice(&mb).unwrap();
        assert_eq!(meta["divergence_summary"]["first_divergence_tick"], 0);
        assert_eq!(meta["divergence_summary"]["invalid_entity_count"], 1);
        assert_eq!(meta["divergence_summary"]["unmatched_entity_count"], 0);
        assert_eq!(meta["divergence_summary"]["diagnostics_truncated"], false);
        assert_eq!(meta["divergence_summary"]["matched_drifts_truncated"], false);
        assert!(meta["divergence_summary"]["max_mob_pos_err"].is_null());

        let (fs, fb) = dispatch_get(&srv, "/api/frame?tick=0", &host);
        assert_eq!(fs, 200);
        let fr: serde_json::Value = serde_json::from_slice(&fb).unwrap();
        assert_eq!(fr["delta"]["diverged"], true);
        assert_eq!(fr["delta"]["invalid_entity_count"], 1);
        assert_eq!(fr["delta"]["unmatched_entity_count"], 0);
        assert_eq!(fr["delta"]["diagnostics_truncated"], false);
        assert_eq!(fr["delta"]["matched_drifts_truncated"], false);
        assert!(fr["delta"]["max_mob_pos_err"].is_null());
        assert!(fr["delta"]["detail"]
            .as_str()
            .unwrap()
            .contains("non-finite pos"));

        // Verify HTML uses finite-safe `fmtUnit`/`fmtNum`/`hasFinitePos` across canvas, minimap,
        // and hit-testing (`F-090`, `F-095`).
        let (_, html_b) = dispatch_get(&srv, "/", &host);
        let html = std::str::from_utf8(&html_b).unwrap();
        assert!(!html.contains("max_mob_pos_err.toFixed"));
        assert!(!html.contains("player_pos_err.toFixed"));
        assert!(html.contains("fmtUnit(d.max_mob_pos_err"));
        assert!(html.contains("fmtUnit(d.player_pos_err"));
        assert!(html.contains("function hasFinitePos(obj)"));
        assert!(html.contains("if (!hasFinitePos(e)) continue;"));
        assert!(html.contains("if (hasFinitePos(frame.player))"));
        assert!(html.contains("if (!hasFinitePos(obj)) return;"));
    }

    #[test]
    fn f093_f094_r8_viewer_frame_endpoint_exposes_truncation_and_exact_unmatched_count() {
        let mut rf = ReplayFrame {
            tick: 0,
            sim_t: 0.0,
            player: Some(PlayerSnap {
                guid: Guid(1),
                prefab: "wilson".to_string(),
                pos: Vec3::new(0.0, 0.0, 0.0),
                hp: 150.0,
                hp_max: 150.0,
                ..PlayerSnap::default()
            }),
            ..ReplayFrame::default()
        };
        rf.entities = (0..17u32)
            .map(|i| EntitySnap {
                guid: Guid(100 + i),
                prefab: if i < 16 { "log" } else { "spider" }.to_string(),
                pos: Vec3::new(i as f32, 0.0, 0.0),
                ..EntitySnap::default()
            })
            .collect();
        let mut cf = rf.clone();
        cf.entities.clear();

        let r_pri = dst_replay::ReplayReader::from_frames(
            ReplayMetadata::default(),
            ReplayStaticWorld::default(),
            vec![rf],
        )
        .unwrap();
        let r_cand = dst_replay::ReplayReader::from_frames(
            ReplayMetadata::default(),
            ReplayStaticWorld::default(),
            vec![cf],
        )
        .unwrap();
        let srv = ViewerServer::from_readers(r_pri, Some(r_cand), 0, None, None, None).unwrap();
        let host = format!("127.0.0.1:{}", srv.local_addr().port());

        let (ms, mb) = dispatch_get(&srv, "/api/meta", &host);
        assert_eq!(ms, 200);
        let meta: serde_json::Value = serde_json::from_slice(&mb).unwrap();
        assert_eq!(meta["divergence_summary"]["unmatched_entity_count"], 17);
        assert_eq!(meta["divergence_summary"]["diagnostics_truncated"], true);

        let (fs, fb) = dispatch_get(&srv, "/api/frame?tick=0", &host);
        assert_eq!(fs, 200);
        let fr: serde_json::Value = serde_json::from_slice(&fb).unwrap();
        assert_eq!(fr["delta"]["diverged"], true);
        assert_eq!(fr["delta"]["unmatched_entity_count"], 17);
        assert_eq!(fr["delta"]["missing_entities"].as_array().unwrap().len(), 16);
        assert_eq!(fr["delta"]["diagnostics_truncated"], true);
        assert_eq!(fr["delta"]["matched_drifts_truncated"], false);
    }


    fn get_json(server: &ViewerServer, path: &str) -> serde_json::Value {
        let (status, bytes) = dispatch_get(server, path, "localhost");
        assert_eq!(status, 200, "{path}");
        serde_json::from_slice(&bytes).unwrap()
    }

    fn select(server: &ViewerServer, query: &str, headers: &str) -> u16 {
        let req = format!("POST /api/select?{query} HTTP/1.1\r\n{headers}\r\n\r\n");
        parse_http_response(&server.dispatch_raw_http(req.as_bytes())).0
    }

    #[test]
    fn metadata_v2_optional_json_and_ground_palette() {
        assert_eq!(dst_replay::REPLAY_VERSION, 2);
        let old: ReplayMetadata =
            serde_json::from_str(r#"{"label":"old","world_source":"sim"}"#).unwrap();
        let json = serde_json::to_value(&old).unwrap();
        for field in [
            "pass",
            "checkpoint_step",
            "arena_archetype",
            "eval_metrics",
            "telemetry_sidecar",
        ] {
            assert!(json.get(field).is_none());
        }
        let meta = ReplayMetadata {
            pass: Some(false),
            checkpoint_step: Some(123),
            arena_archetype: Some("chasm".into()),
            eval_metrics: Some([("success".into(), 0.25)].into()),
            telemetry_sidecar: Some("run.rl.jsonl".into()),
            ..old
        };
        assert_eq!(
            serde_json::from_value::<ReplayMetadata>(serde_json::to_value(&meta).unwrap()).unwrap(),
            meta
        );
        let html = include_str!("web/index.html");
        for pair in [
            "fmtNum(p.moisture * 100, 1) + '%', clamp(p.moisture)",
            "await loadGround(edits.map(td => td.new_tile))",
            "groundStyle(ctx, patterns, td.new_tile",
            "groundStyle(c, patterns, tid",
            "11:'carpet'",
            "12:'checker'",
            "id >= 151 && id <= 163",
            "201:'ocean_coastal'",
            "202:'ocean_coastal_shore'",
            "203:'ocean_swell'",
            "204:'ocean_rough'",
            "205:'ocean_brinepool'",
            "206:'ocean_brinepool_shore'",
            "207:'ocean_hazardous'",
            "208:'ocean_waterlog'",
        ] {
            assert!(html.contains(pair), "missing {pair}");
        }
    }

    #[test]
    fn telemetry_sparse_steps_summary_override_and_invalid_rows() {
        let dir = unique_tmp("sidecar");
        std::fs::create_dir(&dir).unwrap();
        let file = dir.join("ref.run.dstreplay");
        generate_test_replay(&file, 0.0);
        let cfg = ViewerConfig {
            replay_path: file.clone(),
            diff_path: None,
            assets_dir: None,
            port: 0,
        };
        let side = file.with_extension("rl.jsonl");
        std::fs::write(&side, r#"{"type":"header","schema":"dst_native_v1","rtt_ms":80,"obs_delay_ticks":2}
    {"tick":12,"step":6}
    {"tick":4,"step":2,"reward":1.25,"cum_reward":2.5,"value":3.5,"entropy":0.5,"darkness_ticks":3,"verb":7,"move_dir":1,"arg1":3,"arg2":6,"pending_rpcs":[{"rpc":"MakeRecipeFromMenu","eta_ticks":2}],"recipes":[{"name":"torch","can_build":false,"pending_inv_gate":true}],"entities_obs":[{"slot":6,"effect_radius":4.5}],"clr8":[1.0]}"#).unwrap();
        let srv = ViewerServer::bind(cfg.clone()).unwrap();
        assert_eq!(
            get_json(&srv, "/api/meta")["telemetry_header"]["rtt_ms"],
            80.0
        );
        let summary = &get_json(&srv, "/api/telemetry_summary")["rows"];
        assert_eq!(
            summary[0],
            serde_json::json!({"tick":4,"step":2,"reward":1.25,"cum_reward":2.5,"value":3.5,"entropy":0.5,"darkness_ticks":3,"pending_rpc_cnt":1,"verb":7,"move_dir":1})
        );
        assert_eq!(summary[1]["tick"], 12);
        assert!(get_json(&srv, "/api/frame?tick=3")["rl_telemetry"].is_null());
        let frame = get_json(&srv, "/api/frame?tick=11");
        let sample = get_json(&srv, "/api/frame?tick=2");
        assert_eq!(frame["delayed_position"][0], sample["frame"]["player"]["pos"]["x"]);
        assert!(sample["delayed_position"].is_null());
        let rl = &frame["rl_telemetry"];
        assert_eq!(rl["tick"], 4);
        assert_eq!(rl["entities_obs"][0]["effect_radius"], 4.5);
        assert_eq!(rl["recipes"][0]["can_build"], false);
        assert_eq!(rl["recipes"][0]["pending_inv_gate"], true);
        assert_eq!(rl["pending_rpcs"][0]["rpc"], "MakeRecipeFromMenu");
        let hud = include_str!("web/index.html");
        assert!(hud.contains("r.rpc ?? r.kind"));
        assert!(hud.contains("r?.pending_inv_gate ? 'blocked'"));
        assert_eq!(
            get_json(&srv, "/api/frame?tick=12")["rl_telemetry"]["step"],
            6
        );
        assert_eq!(
            select(&srv, "primary=ref.run.dstreplay", "Host: localhost"),
            403
        );
        let explicit = dir.join("alternate.jsonl");
        std::fs::write(&explicit, r#"{"tick":0,"step":999}"#).unwrap();
        let other = ViewerServer::bind_with_telemetry(cfg.clone(), Some(explicit)).unwrap();
        assert_eq!(
            get_json(&other, "/api/frame?tick=4")["rl_telemetry"]["step"],
            999
        );
        for bad in ["{}", "{", "{\"tick\":0}\n{\"tick\":0}"] {
            std::fs::write(&side, bad).unwrap();
            assert!(ViewerServer::bind(cfg.clone()).is_err());
        }
        drop((srv, other));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn gallery_rejects_oversized_telemetry_and_assets() {
        let dir = unique_tmp("limits");
        std::fs::create_dir(&dir).unwrap();
        generate_test_replay(&dir.join("a.dstreplay"), 0.0);
        let srv = ViewerServer::bind_gallery(dir.clone(), 0, Some(dir.clone())).unwrap();
        let headers = "Host: localhost\r\nOrigin: http://localhost";
        let path = dir.join("a.rl.jsonl");
        std::fs::File::create(&path)
            .unwrap()
            .set_len(64 * 1024 * 1024 + 1)
            .unwrap();
        assert_eq!(select(&srv, "primary=a.dstreplay", headers), 400);
        std::fs::write(&path, vec![b' '; 256 * 1024 + 1]).unwrap();
        assert_eq!(select(&srv, "primary=a.dstreplay", headers), 400);
        let mut rows = String::new();
        for i in 0..=100_000 {
            use std::fmt::Write;
            writeln!(rows, r#"{{"tick":{i}}}"#).unwrap();
        }
        std::fs::write(&path, rows).unwrap();
        assert_eq!(select(&srv, "primary=a.dstreplay", headers), 400);
        std::fs::File::create(dir.join("manifest.json"))
            .unwrap()
            .set_len(16 * 1024 * 1024 + 1)
            .unwrap();
        for path in ["/api/assets/manifest", "/assets/manifest.json"] {
            assert_eq!(dispatch_get(&srv, path, "localhost").0, 400);
        }
        let html = srv.dispatch_raw_http(b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(String::from_utf8(html)
            .unwrap()
            .contains("Content-Security-Policy: default-src 'self'"));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn gallery_rejects_traversal_and_cross_origin_then_swaps_both_readers() {
        let dir = unique_tmp("gallery");
        let root = dir.join("runs");
        std::fs::create_dir_all(&root).unwrap();
        generate_test_replay(&root.join("a.dstreplay"), 0.0);
        generate_test_replay(&root.join("b test.dstreplay"), 0.75);
        generate_test_replay(&dir.join("outside.dstreplay"), 1.0);
        std::fs::write(root.join("a.rl.jsonl"), r#"{"tick":1,"step":77}"#).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(dir.join("outside.dstreplay"), root.join("link.dstreplay")).unwrap();
        let srv = ViewerServer::bind_gallery(root.clone(), 0, None).unwrap();
        let runs = &get_json(&srv, "/api/replays")["replays"];
        assert_eq!(runs.as_array().unwrap().len(), 2);
        assert_eq!(runs[0]["filename"], "a.dstreplay");
        assert_eq!(runs[0]["has_telemetry"], true);
        assert_eq!(runs[1]["has_telemetry"], false);
        assert_eq!(runs[1]["ticks"], 20);
        let local = "Host: localhost\r\nOrigin: http://localhost\r\nSec-Fetch-Site: same-origin";
        for name in [
            "../outside.dstreplay",
            "%2e%2e%2foutside.dstreplay",
            "%2Ftmp%2Fa.dstreplay",
            "C%3A%5Coutside.dstreplay",
            "link.dstreplay",
            "a.rl.jsonl",
            "missing.dstreplay",
        ] {
            assert_eq!(select(&srv, &format!("primary={name}"), local), 400);
            assert_eq!(
                select(
                    &srv,
                    &format!("primary=b%20test.dstreplay&diff={name}"),
                    local
                ),
                400
            );
        }
        for headers in [
            "Host: evil.test",
            "Host: localhost",
            "Host: localhost\r\nOrigin: http://localhost:8123",
            "Host: localhost\r\nSec-Fetch-Site: cross-site",
            "Host: localhost\r\nOrigin: null",
        ] {
            assert_eq!(select(&srv, "primary=b%20test.dstreplay", headers), 403);
        }
        assert_eq!(get_json(&srv, "/api/meta")["filename"], "a.dstreplay");
        assert_eq!(
            select(&srv, "primary=b%20test.dstreplay&diff=a.dstreplay", local),
            200
        );
        assert_eq!(get_json(&srv, "/api/meta")["filename"], "b test.dstreplay");
        let frame = get_json(&srv, "/api/frame?tick=12");
        assert!(frame["rl_telemetry"].is_null());
        assert_eq!(frame["diff_rl_telemetry"]["step"], 77);
        assert_eq!(get_json(&srv, "/api/terrain?diff=1")["width"], 16);
        assert_eq!(frame["delta"]["diverged"], true);
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(dir.join("outside.dstreplay"), root.join("b test.rl.jsonl"))
                .unwrap();
            assert_eq!(select(&srv, "primary=b%20test.dstreplay", local), 400);
        }
        let handle = srv.spawn().unwrap();
        let addr = handle.addr();
        let mut tcp = TcpStream::connect(addr).unwrap();
        write!(tcp,"POST /api/select?primary=a.dstreplay HTTP/1.1\r\nHost: {addr}\r\nOrigin: http://{addr}\r\nContent-Length: 0\r\n\r\n").unwrap();
        let mut raw = Vec::new();
        tcp.read_to_end(&mut raw).unwrap();
        assert_eq!(parse_http_response(&raw).0, 200);
        handle.shutdown();
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn stale_tab_cannot_mix_replays_after_another_client_selects() {
        let root = unique_tmp("tabs");
        std::fs::create_dir(&root).unwrap();
        generate_test_replay(&root.join("a.dstreplay"), 0.0);
        generate_test_replay(&root.join("b.dstreplay"), 1.0);
        let srv = ViewerServer::bind_gallery(root.clone(), 0, None).unwrap();
        let id = get_json(&srv, "/api/meta")["selection_id"]
            .as_str()
            .unwrap()
            .to_owned();
        assert_eq!(id.len(), 18);
        assert!(id.ends_with("-1"));
        let headers = "Host: localhost\r\nOrigin: http://localhost";
        assert_eq!(select(&srv, "primary=b.dstreplay", headers), 200);
        let current = get_json(&srv, "/api/meta")["selection_id"]
            .as_str()
            .unwrap()
            .to_owned();
        assert_eq!(current, format!("{}-2", &id[..16]));
        assert_stale(&srv, &id, &current);
        for route in ["meta", "replays", "telemetry_summary", "frame"] {
            assert_eq!(
                get_json(&srv, &format!("/api/{route}?tick=1&selection_id={current}"))
                    ["selection_id"],
                current
            );
        }
        assert_eq!(select(&srv, "primary=b.dstreplay", headers), 200);
        assert_eq!(
            get_json(&srv, "/api/meta")["selection_id"],
            format!("{}-3", &id[..16])
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn restarted_viewer_rejects_previous_session_and_restores_legacy_slots() {
        let root = unique_tmp("restart");
        std::fs::create_dir(&root).unwrap();
        let bind = |name: &str, shift| {
            let path = root.join(name);
            generate_test_replay(&path, shift);
            std::fs::write(
                path.with_extension("rl.jsonl"),
                r#"{"type":"header","ticks_per_step":2}
{"tick":0,"entities_obs":[{"slot":0}],"recipes":[{"name":"12345678","prefab":"torch"}]}"#,
            )
            .unwrap();
            ViewerServer::bind(ViewerConfig {
                replay_path: path,
                diff_path: None,
                assets_dir: None,
                port: 0,
            })
            .unwrap()
        };
        let first = bind("a.dstreplay", 0.0);
        let old = get_json(&first, "/api/meta");
        drop(first);
        let second = bind("b.dstreplay", 1.0);
        let current = get_json(&second, "/api/meta");
        assert_stale(
            &second,
            old["selection_id"].as_str().unwrap(),
            current["selection_id"].as_str().unwrap(),
        );
        let data = get_json(&second, "/api/frame?tick=1");
        assert_eq!(data["frame"]["entities"][0]["slot"], 0);
        assert_eq!(data["rl_telemetry"]["recipes"][0]["prefab"], "torch");
        std::fs::remove_dir_all(root).unwrap();
    }

    fn assert_stale(srv: &ViewerServer, id: &str, current: &str) {
        assert_ne!(id, current);
        for route in [
            "frame",
            "terrain",
            "summary",
            "telemetry_summary",
            "events",
            "fog",
            "map_overlay",
        ] {
            let (status, body) = dispatch_get(
                srv,
                &format!("/api/{route}?tick=1&selection_id={id}"),
                "localhost",
            );
            assert_eq!(status, 409, "{route}");
            assert_eq!(
                serde_json::from_slice::<serde_json::Value>(&body).unwrap(),
                serde_json::json!({"error":"selection_changed","selection_id":current})
            );
        }
    }

    #[test]
    fn sidecar_identity_matches_or_both_are_legacy() {
        let root = unique_tmp("identity");
        std::fs::create_dir(&root).unwrap();
        for (i, (replay, side)) in [
            (None, None),
            (None, None),
            (Some("a"), Some("a")),
            (Some("a"), None),
            (None, Some("b")),
            (Some("a"), Some("b")),
        ]
        .into_iter()
        .enumerate()
        {
            let path = root.join(format!("{i}.dstreplay"));
            generate_with_id(&path, 0.0, replay);
            let mut header = serde_json::json!({"type":"header"});
            if i > 0 {
                header["schema"] = "dst_native_v1_telemetry".into();
            }
            if let Some(id) = side {
                header["recording_id"] = id.into();
            }
            std::fs::write(
                path.with_extension("rl.jsonl"),
                format!("{header}\n{{\"tick\":1,\"step\":9}}"),
            )
            .unwrap();
            let result = ViewerServer::bind(ViewerConfig {
                replay_path: path,
                diff_path: None,
                assets_dir: None,
                port: 0,
            });
            if replay == side && i != 1 {
                assert_eq!(
                    get_json(&result.unwrap(), "/api/frame?tick=1")["rl_telemetry"]["step"],
                    9
                );
            } else {
                assert!(result.err().unwrap().to_string().contains("recording_id"));
            }
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn manifest_rejects_nonregular_files_and_symlinks() {
        let root = unique_tmp("manifest");
        let assets = root.join("assets");
        std::fs::create_dir_all(&assets).unwrap();
        generate_test_replay(&root.join("a.dstreplay"), 0.0);
        let srv = ViewerServer::bind_gallery(root.clone(), 0, Some(assets.clone())).unwrap();
        let manifest = assets.join("manifest.json");
        let rejected = || {
            for path in ["/api/assets/manifest", "/assets/manifest.json"] {
                assert_eq!(dispatch_get(&srv, path, "localhost").0, 403);
            }
            assert_eq!(get_json(&srv, "/api/meta")["assets_available"], false);
        };
        for bad in [
            "invalid",
            r#"{"available":true}"#,
            r#"{"available":false,"tiles":{"grass":"grass.png"}}"#,
        ] {
            std::fs::write(&manifest, bad).unwrap();
            assert_eq!(get_json(&srv, "/api/meta")["assets_available"], false);
            assert_eq!(get_json(&srv, "/api/assets/manifest")["available"], false);
        }
        std::fs::remove_file(&manifest).unwrap();
        std::fs::create_dir(&manifest).unwrap();
        rejected();
        #[cfg(unix)]
        {
            std::fs::remove_dir(&manifest).unwrap();
            for target in [root.join("outside.json"), assets.join("inside.json")] {
                std::fs::write(&target, "{}").unwrap();
                std::os::unix::fs::symlink(target, &manifest).unwrap();
                rejected();
                std::fs::remove_file(&manifest).unwrap();
            }
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn ktex_extracts_images_zip_and_colored_turf_and_rejects_traversal() {
        use std::io::Write;
        let fake_dst = unique_tmp("fake_dst_zip");
        let out_dir = unique_tmp("fake_zip_out");
        std::fs::create_dir_all(fake_dst.join("levels/tiles")).unwrap();
        std::fs::create_dir_all(fake_dst.join("levels/textures")).unwrap();
        std::fs::create_dir_all(fake_dst.join("databundles")).unwrap();

        // Grayscale edge-mask fallback (blue) vs colored turf override (green).
        let blue_px = [0u8, 0, 255, 255].repeat(4);
        let green_px = [40u8, 180, 50, 255].repeat(4);
        let red_px = [220u8, 60, 40, 255].repeat(4);
        std::fs::write(
            fake_dst.join("levels/tiles/grass.tex"),
            build_synthetic_ktex(KtexPixelFormat::Rgba8, 2, 2, &blue_px),
        )
        .unwrap();
        std::fs::write(
            fake_dst.join("levels/textures/mini_grass_noise.tex"),
            build_synthetic_ktex(KtexPixelFormat::Rgba8, 2, 2, &green_px),
        )
        .unwrap();

        let atlas_tex = build_synthetic_ktex(KtexPixelFormat::Rgba8, 2, 2, &red_px);
        let zip_path = fake_dst.join("databundles/images.zip");
        {
            let file = std::fs::File::create(&zip_path).unwrap();
            let mut zw = zip::ZipWriter::new(file);
            let opts = zip::write::SimpleFileOptions::default();
            for (name, bytes) in [
                (
                    "images/inventoryimages1.xml",
                    br#"<Atlas><Texture filename="inventoryimages1.tex" /><Elements><Element name="hambat.tex" u1="0" u2="1" v1="0" v2="1" /></Elements></Atlas>"#.as_slice(),
                ),
                ("images/inventoryimages1.tex", atlas_tex.as_slice()),
                (
                    "images/scrapbook_icons1.xml",
                    br#"<Atlas><Texture filename="scrapbook_icons1.tex" /><Elements><Element name="beefalo.tex" u1="0" u2="1" v1="0" v2="1" /></Elements></Atlas>"#.as_slice(),
                ),
                ("images/scrapbook_icons1.tex", atlas_tex.as_slice()),
                (
                    "images/avatars.xml",
                    br#"<Atlas><Texture filename="avatars.tex" /><Elements><Element name="avatar_wilson.tex" u1="0" u2="1" v1="0" v2="1" /></Elements></Atlas>"#.as_slice(),
                ),
                ("images/avatars.tex", atlas_tex.as_slice()),
            ] {
                zw.start_file(name, opts).unwrap();
                zw.write_all(bytes).unwrap();
            }
            zw.finish().unwrap();
        }

        let manifest = extract_dst_assets(&fake_dst, &out_dir).unwrap();
        assert_eq!(
            manifest.tiles.get("grass").map(String::as_str),
            Some("tiles/grass.png")
        );
        assert_eq!(
            manifest.inventory.get("hambat").map(String::as_str),
            Some("inventory/hambat.png")
        );
        assert_eq!(
            manifest.entities.get("beefalo").map(String::as_str),
            Some("entities/beefalo.png")
        );
        assert_eq!(
            manifest.entities.get("avatar_wilson").map(String::as_str),
            Some("entities/avatar_wilson.png")
        );

        // Verify colored mini_grass_noise.tex overrode the grayscale/blue levels/tiles/grass.tex.
        let decoder = png::Decoder::new(std::fs::File::open(out_dir.join("tiles/grass.png")).unwrap());
        let mut reader = decoder.read_info().unwrap();
        let mut out_px = vec![0u8; reader.output_buffer_size()];
        reader.next_frame(&mut out_px).unwrap();
        assert_eq!(&out_px[0..4], &[40, 180, 50, 255]);

        // Verify unsafe zip traversal path inside atlas XML is rejected.
        {
            let file = std::fs::File::create(&zip_path).unwrap();
            let mut zw = zip::ZipWriter::new(file);
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file("images/inventoryimages1.xml", opts).unwrap();
            zw.write_all(br#"<Atlas><Texture filename="../escape.tex" /><Elements /></Atlas>"#)
                .unwrap();
            zw.finish().unwrap();
        }
        assert!(matches!(
            extract_dst_assets(&fake_dst, &out_dir),
            Err(KtexError::Malformed(_))
        ));

        let _ = std::fs::remove_dir_all(&fake_dst);
        let _ = std::fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn invalid_sources_and_unsafe_atlases_preserve_manifest() {
        let root = unique_tmp("invalid_source");
        let src = root.join("data");
        let out = root.join("out");
        let manifest = out.join("manifest.json");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::create_dir_all(&out).unwrap();
        std::fs::write(&manifest, "original").unwrap();
        let reject = || {
            assert!(extract_dst_assets(&src, &out).is_err());
            assert_eq!(std::fs::read(&manifest).unwrap(), b"original");
        };
        reject();
        let images = src.join("images");
        std::fs::create_dir(&images).unwrap();
        reject();
        let tex = build_synthetic_ktex(KtexPixelFormat::Dxt5, 4, 4, &[0; 16]);
        std::fs::write(src.join("escape.tex"), &tex).unwrap();
        std::fs::write(images.join("safe.tex"), &tex).unwrap();
        let xml = images.join("inventoryimages.xml");
        for (file, name) in [("../escape.tex", "item.tex"), ("safe.tex", "C:evil.tex")] {
            std::fs::write(&xml,format!(r#"<Atlas><Texture filename="{file}"/><Element name="{name}" u1="0" u2="1" v1="0" v2="1"/></Atlas>"#)).unwrap();
            reject();
        }
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(src.join("escape.tex"), images.join("link.tex")).unwrap();
            std::fs::write(&xml,r#"<Atlas><Texture filename="link.tex"/><Element name="item.tex" u1="0" u2="1" v1="0" v2="1"/></Atlas>"#).unwrap();
            reject();
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn extraction_rejects_linked_directories_png_and_manifest() {
        use std::os::unix::fs::symlink;
        let root = unique_tmp("output_links");
        let src = root.join("data");
        let outside = root.join("outside");
        std::fs::create_dir_all(src.join("levels/tiles")).unwrap();
        std::fs::create_dir(&outside).unwrap();
        std::fs::write(
            src.join("levels/tiles/grass.tex"),
            build_synthetic_ktex(KtexPixelFormat::Dxt5, 4, 4, &[0; 16]),
        )
        .unwrap();
        let victim = outside.join("victim");
        std::fs::write(&victim, b"unchanged").unwrap();
        for (i, name) in [
            "",
            "tiles",
            "entities",
            "inventory",
            "minimap",
            "objects",
            "tiles/grass.png",
            "manifest.json",
        ]
        .iter()
        .enumerate()
        {
            let out = root.join(format!("out{i}"));
            let target = if name.is_empty() {
                out.clone()
            } else {
                out.join(name)
            };
            std::fs::create_dir_all(target.parent().unwrap()).unwrap();
            symlink(
                if name.contains('.') {
                    &victim
                } else {
                    &outside
                },
                &target,
            )
            .unwrap();
            assert!(extract_dst_assets(&src, &out).is_err(), "{name}");
            assert!(target.is_symlink());
            assert_eq!(std::fs::read(&victim).unwrap(), b"unchanged");
            assert_eq!(std::fs::read_dir(&outside).unwrap().count(), 1);
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn zip_and_loose_atlases_share_xml_budget() {
        let root = unique_tmp("budget");
        std::fs::create_dir_all(root.join("databundles")).unwrap();
        std::fs::create_dir(root.join("images")).unwrap();
        let file = std::fs::File::create(root.join("databundles/images.zip")).unwrap();
        let mut zip = zip::ZipWriter::new(file);
        for i in 0..64 {
            zip.start_file(
                format!("images/inventoryimages{i}.xml"),
                zip::write::SimpleFileOptions::default(),
            )
            .unwrap();
            zip.write_all(br#"<Atlas><Texture filename="missing.tex"/></Atlas>"#)
                .unwrap();
        }
        zip.finish().unwrap();
        std::fs::write(root.join("images/inventoryimages.xml"), "").unwrap();
        let error = extract_dst_assets(&root, &root.join("out")).unwrap_err();
        assert!(error.to_string().contains("XML budget"), "{error}");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn recipe_icon_hash_matches_core() {
        let html = include_str!("web/index.html");
        let js = html
            .split_once("function kleiHash")
            .unwrap()
            .1
            .split_once("const decisionSlots")
            .unwrap()
            .0;
        let result = std::process::Command::new("node")
            .args([
                "-e",
                &format!("function kleiHash{js}console.log(kleiHash('torch'))"),
            ])
            .output()
            .unwrap();
        assert!(result.status.success());
        assert_eq!(
            String::from_utf8(result.stdout).unwrap().trim(),
            format!("{:08x}", dst_core::klei_hash("torch"))
        );
    }

    #[test]
    fn scrapbook_card_background_stripping_preserves_ink_and_non_cards() {
        // 48x48 synthetic scrapbook card: dark brown outer frame, warm parchment interior,
        // and a black-outlined purple mob in the center.
        let (w, h) = (48usize, 48usize);
        let mut data = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 4;
                let px = if x < 4 || x >= w - 4 || y < 4 || y >= h - 4 {
                    [58, 42, 24, 255] // wooden card border
                } else if (16..32).contains(&x) && (16..32).contains(&y) {
                    if x == 16 || x == 31 || y == 16 || y == 31 {
                        [12, 12, 14, 255] // black ink outline
                    } else {
                        [130, 80, 175, 255] // mob interior color
                    }
                } else {
                    [214, 182, 134, 255] // warm parchment background
                };
                data[i..i + 4].copy_from_slice(&px);
            }
        }
        let mut card = RgbaImage {
            width: w as u32,
            height: h as u32,
            data,
        };
        ktex::strip_scrapbook_card_bg(&mut card);
        // Frame & parchment corners must be transparent.
        assert_eq!(card.data[3], 0);
        assert_eq!(card.data[(8 * w + 8) * 4 + 3], 0);
        // Ink outline and mob center must remain opaque.
        assert_eq!(card.data[(16 * w + 24) * 4 + 3], 255);
        assert_eq!(card.data[(24 * w + 24) * 4 + 3], 255);

        // Non-card transparent cutout (like avatar_wilson) must remain untouched.
        let mut cutout = RgbaImage {
            width: 48,
            height: 48,
            data: vec![0u8; 48 * 48 * 4],
        };
        let mid = (24 * 48 + 24) * 4;
        cutout.data[mid..mid + 4].copy_from_slice(&[214, 182, 134, 255]);
        ktex::strip_scrapbook_card_bg(&mut cutout);
        assert_eq!(cutout.data[mid + 3], 255);
    }

    #[test]
    fn first_frame_slot_recovery_handles_preceding_tick_without_500() {
        // Reproduces F-026: telemetry starts at tick 0 while replay frames begin at tick 1.
        let root = unique_tmp("f026_tick0");
        std::fs::create_dir_all(&root).unwrap();
        let replay = root.join("trial.dstreplay");
        let meta = ReplayMetadata {
            recording_id: Some("rec-f026".into()),
            ..Default::default()
        };
        let mut w = ReplayWriter::create(&replay, meta, ReplayStaticWorld::default()).unwrap();
        let mut f1 = ReplayFrame {
            tick: 1,
            sim_t: 1.0 / 30.0,
            ..Default::default()
        };
        f1.entities.push(EntitySnap {
            guid: Guid(42),
            prefab: "spider".into(),
            slot: None,
            ..Default::default()
        });
        f1.entities.push(EntitySnap {
            guid: Guid(99),
            prefab: "evergreen".into(),
            slot: None,
            ..Default::default()
        });
        w.push_frame(&f1).unwrap();
        w.finish().unwrap();

        let side = replay.with_extension("rl.jsonl");
        let header = serde_json::json!({
            "type": "header",
            "schema": "dst_native_v1_telemetry",
            "version": 1,
            "recording_id": "rec-f026"
        });
        let row0 = serde_json::json!({
            "type": "step",
            "step": 0,
            "tick": 0,
            "entities_obs": [{"guid": 42, "slot": 0}]
        });
        std::fs::write(&side, format!("{header}\n{row0}\n")).unwrap();

        let srv = ViewerServer::bind(ViewerConfig {
            replay_path: replay,
            diff_path: None,
            assets_dir: None,
            port: 0,
        })
        .unwrap();
        let (st, body) = dispatch_get(&srv, "/api/frame?tick=1", "127.0.0.1");
        assert_eq!(st, 200, "unexpected error: {}", String::from_utf8_lossy(&body));
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["frame"]["entities"][0]["slot"], 0);
        assert!(json["frame"]["entities"][1]["slot"].is_null());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn extraction_rejects_symlinked_ancestor_with_missing_child() {
        use std::os::unix::fs::symlink;
        let root = unique_tmp("linked_ancestor");
        let src = root.join("data");
        let outside = root.join("outside");
        std::fs::create_dir_all(src.join("levels/tiles")).unwrap();
        std::fs::create_dir(&outside).unwrap();
        std::fs::write(
            src.join("levels/tiles/grass.tex"),
            build_synthetic_ktex(KtexPixelFormat::Dxt5, 4, 4, &[0; 16]),
        )
        .unwrap();
        let linked_parent = root.join("linked_local");
        symlink(&outside, &linked_parent).unwrap();
        let missing_child = linked_parent.join("textures");
        assert!(extract_dst_assets(&src, &missing_child).is_err());
        assert!(!outside.join("textures").exists());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn overlapping_sprite_crops_hit_cumulative_pixel_budget() {
        let root = unique_tmp("crop_budget");
        let src = root.join("data");
        let images = src.join("images");
        std::fs::create_dir_all(&images).unwrap();
        // 2048x2048 DXT5 texture (4 MiB pixels, 4 MiB compressed -> fits inside decode & byte limits),
        // referenced by 40 overlapping full-frame elements (160M cropped pixels > 128M crop budget).
        let payload = vec![0u8; (2048 / 4) * (2048 / 4) * 16];
        std::fs::write(
            images.join("big.tex"),
            build_synthetic_ktex(KtexPixelFormat::Dxt5, 2048, 2048, &payload),
        )
        .unwrap();
        let mut xml = String::from(r#"<Atlas><Texture filename="big.tex" /><Elements>"#);
        for i in 0..40 {
            xml.push_str(&format!(
                r#"<Element name="s{i}.tex" u1="0" u2="1" v1="0" v2="1" />"#
            ));
        }
        xml.push_str("</Elements></Atlas>");
        std::fs::write(images.join("inventoryimages1.xml"), xml).unwrap();
        let err = extract_dst_assets(&src, &root.join("out")).unwrap_err();
        assert!(err.to_string().contains("cropped pixels"), "{err}");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn decision_boundary_keeps_subtick_slots_and_telemetry_aligned() {
        // Reproduces F-019: frames 1..=2 belong to decision 0 (tick=1) and frames 3..=4 belong
        // to decision 1 (tick=3), with visible GUID->slot assignments changing across the boundary.
        let root = unique_tmp("f019_boundary");
        std::fs::create_dir_all(&root).unwrap();
        let replay = root.join("trial.dstreplay");
        let meta = ReplayMetadata {
            recording_id: Some("rec-f019".into()),
            ..Default::default()
        };
        let mut w = ReplayWriter::create(&replay, meta, ReplayStaticWorld::default()).unwrap();
        let ent = |guid: u32, slot: Option<u8>| EntitySnap {
            guid: Guid(guid),
            prefab: "spider".into(),
            slot,
            ..Default::default()
        };
        let frames = [
            (1u32, vec![ent(10, Some(0)), ent(20, Some(1))]),
            // Sub-tick 2 of decision 0: Guid(30) appears without a slot yet; must NOT pick up
            // decision 1's slot 1 and collide with Guid(20)'s slot 1.
            (2u32, vec![ent(10, Some(0)), ent(20, Some(1)), ent(30, None)]),
            // Decision 1: Guid(20) shifted to slot 0, Guid(30) took slot 1.
            (3u32, vec![ent(20, Some(0)), ent(30, Some(1))]),
            // Sub-tick 2 of decision 1 (unslotted legacy frame): recovers decision 1 slots cleanly.
            (4u32, vec![ent(20, None), ent(30, None)]),
        ];
        for (tick, entities) in frames {
            w.push_frame(&ReplayFrame {
                tick,
                sim_t: f64::from(tick) / 30.0,
                entities,
                ..Default::default()
            })
            .unwrap();
        }
        w.finish().unwrap();

        let side = replay.with_extension("rl.jsonl");
        let header = serde_json::json!({
            "type": "header",
            "schema": "dst_native_v1_telemetry",
            "version": 1,
            "ticks_per_step": 2,
            "recording_id": "rec-f019"
        });
        let row0 = serde_json::json!({
            "type": "step",
            "step": 0,
            "tick": 1,
            "entities_obs": [{"guid": 10, "slot": 0}, {"guid": 20, "slot": 1}]
        });
        let row1 = serde_json::json!({
            "type": "step",
            "step": 1,
            "tick": 3,
            "entities_obs": [{"guid": 20, "slot": 0}, {"guid": 30, "slot": 1}]
        });
        std::fs::write(&side, format!("{header}\n{row0}\n{row1}\n")).unwrap();

        let srv = ViewerServer::bind(ViewerConfig {
            replay_path: replay,
            diff_path: None,
            assets_dir: None,
            port: 0,
        })
        .unwrap();

        for (tick, expected_step, expected_slots) in [
            (1u32, 0u64, vec![(10u64, Some(0u64)), (20, Some(1))]),
            (2u32, 0u64, vec![(10, Some(0)), (20, Some(1)), (30, None)]),
            (3u32, 1u64, vec![(20, Some(0)), (30, Some(1))]),
            (4u32, 1u64, vec![(20, Some(0)), (30, Some(1))]),
        ] {
            let (st, body) = dispatch_get(&srv, &format!("/api/frame?tick={tick}"), "127.0.0.1");
            assert_eq!(st, 200, "tick {tick}: {}", String::from_utf8_lossy(&body));
            let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(json["rl_telemetry"]["step"].as_u64(), Some(expected_step));
            let got: Vec<(u64, Option<u64>)> = json["frame"]["entities"]
                .as_array()
                .unwrap()
                .iter()
                .map(|e| (e["guid"].as_u64().unwrap(), e["slot"].as_u64()))
                .collect();
            assert_eq!(got, expected_slots, "tick {tick} slot mismatch");
            let assigned: Vec<u64> = got.iter().filter_map(|(_, s)| *s).collect();
            let unique: std::collections::BTreeSet<u64> = assigned.iter().copied().collect();
            assert_eq!(assigned.len(), unique.len(), "tick {tick} duplicate slots");
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn delayed_position_uses_obs_coords_or_decision_tick_without_off_by_one() {
        // Reproduces F-030: native-trial aligns row.tick to cur_tick + 1 while decision_tick = cur_tick.
        // With delay = 2 and distinct player positions on adjacent ticks 1..=6:
        // - Step at decision_tick=4 (row.tick=5) without obs_x/obs_z must sample tick 4-2 = 2 (x=20), NOT tick 3 (x=30).
        // - Step at decision_tick=6 (row.tick=7) with obs_x/obs_z must return [obs_x, obs_z] directly.
        let root = unique_tmp("f030_delayed_pos");
        std::fs::create_dir_all(&root).unwrap();
        let replay = root.join("delay.dstreplay");
        let meta = ReplayMetadata {
            recording_id: Some("rec-f030".into()),
            ..Default::default()
        };
        let mut w = ReplayWriter::create(&replay, meta, ReplayStaticWorld::default()).unwrap();
        for tick in 1u32..=8 {
            w.push_frame(&ReplayFrame {
                tick,
                sim_t: f64::from(tick) / 30.0,
                player: Some(dst_replay::PlayerSnap {
                    pos: dst_core::Vec3::new(tick as f32 * 10.0, 0.0, tick as f32 * -5.0),
                    ..Default::default()
                }),
                ..Default::default()
            })
            .unwrap();
        }
        w.finish().unwrap();

        let side = replay.with_extension("rl.jsonl");
        let header = serde_json::json!({
            "type": "header",
            "schema": "dst_native_v1_telemetry",
            "version": 1,
            "ticks_per_step": 2,
            "obs_delay_ticks": 2,
            "recording_id": "rec-f030"
        });
        let row_decision_tick = serde_json::json!({
            "type": "step",
            "step": 2,
            "tick": 5,
            "decision_tick": 4
        });
        let row_obs_coords = serde_json::json!({
            "type": "step",
            "step": 3,
            "tick": 7,
            "decision_tick": 6,
            "obs_x": 42.5,
            "obs_z": -19.25
        });
        std::fs::write(
            &side,
            format!("{header}\n{row_decision_tick}\n{row_obs_coords}\n"),
        )
        .unwrap();

        let srv = ViewerServer::bind(ViewerConfig {
            replay_path: replay,
            diff_path: None,
            assets_dir: None,
            port: 0,
        })
        .unwrap();

        let (st5, body5) = dispatch_get(&srv, "/api/frame?tick=5", "127.0.0.1");
        assert_eq!(st5, 200);
        let f5: serde_json::Value = serde_json::from_slice(&body5).unwrap();
        assert_eq!(f5["delayed_position"], serde_json::json!([20.0, -10.0]));

        let (st7, body7) = dispatch_get(&srv, "/api/frame?tick=7", "127.0.0.1");
        assert_eq!(st7, 200);
        let f7: serde_json::Value = serde_json::from_slice(&body7).unwrap();
        assert_eq!(f7["delayed_position"], serde_json::json!([42.5, -19.25]));

        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn extraction_rejects_symlink_above_existing_dir_and_missing_leaf() {
        use std::os::unix::fs::symlink;
        let root = unique_tmp("f020_deep_link");
        let src = root.join("data");
        let outside = root.join("outside");
        let existing = outside.join("existing");
        std::fs::create_dir_all(src.join("levels/tiles")).unwrap();
        std::fs::create_dir_all(&existing).unwrap();
        std::fs::write(
            src.join("levels/tiles/grass.tex"),
            build_synthetic_ktex(KtexPixelFormat::Dxt5, 4, 4, &[0; 16]),
        )
        .unwrap();
        let linked = root.join("link");
        symlink(&outside, &linked).unwrap();
        let dest = linked.join("existing").join("textures");
        assert!(dest.is_absolute());
        let err = extract_dst_assets(&src, &dest).unwrap_err();
        assert!(err.to_string().contains("symlink refused"), "{err}");
        assert!(!existing.join("textures").exists());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn loose_tile_enumeration_fails_explicitly_on_excess_candidates_or_entries() {
        let root = unique_tmp("f029_tile_budget");
        let src = root.join("data");
        let tiles = src.join("levels/tiles");
        std::fs::create_dir_all(&tiles).unwrap();
        let valid_tex = build_synthetic_ktex(KtexPixelFormat::Dxt5, 4, 4, &[0; 16]);
        // Mix of 3 malformed .tex files + 2 valid .tex files = 5 candidates > max_sprites=3.
        for i in 0..3 {
            std::fs::write(tiles.join(format!("a_bad_{i}.tex")), b"NOTKTEX").unwrap();
        }
        for i in 0..2 {
            std::fs::write(tiles.join(format!("z_good_{i}.tex")), &valid_tex).unwrap();
        }
        let err = ktex::extract_dst_assets_with_tile_limits(&src, &root.join("out_cand"), 3, 64)
            .unwrap_err();
        assert!(
            err.to_string().contains("extraction tiles budget exceeded"),
            "{err}"
        );

        // Excess non-matching directory entries must also fail explicitly rather than scanning unboundedly.
        let src2 = root.join("data2");
        let tiles2 = src2.join("levels/tiles");
        std::fs::create_dir_all(&tiles2).unwrap();
        for i in 0..5 {
            std::fs::write(tiles2.join(format!("junk_{i}.txt")), b"x").unwrap();
        }
        std::fs::write(tiles2.join("good.tex"), &valid_tex).unwrap();
        let err2 = ktex::extract_dst_assets_with_tile_limits(&src2, &root.join("out_dir"), 16, 4)
            .unwrap_err();
        assert!(
            err2.to_string()
                .contains("tiles directory entry budget exceeded"),
            "{err2}"
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn viewer_html_eliminates_slot_flicker_and_wires_arena_turf_and_icons() {
        let html = include_str!("web/index.html");
        assert!(html.contains("const entSlot = ent.slot ?? obs?.slot ?? null;"));
        assert!(html.contains("avatar_wilson"));
        assert!(html.contains("traceRoundedCell"));
        assert!(html.contains("destination-out"));
        assert!(html.contains("id=\"optSlots\""));
        assert!(html.contains("id=\"optRays\">Rays"));
        assert!(html.contains("baseLandTid"));
        icons::check_viewer_behavior();
        assert!(html.contains("id=\"risk\""));
        assert!(html.contains("EVADE ADVISED"));
        assert!(html.contains("is_designated_target"));
        assert!(html.contains("Number.isInteger(rawMode)"));
        assert!(html.contains("['expected_dmg_5s', '#ffae67', 'hp']"));
    }

    #[test]
    fn viewer_exposes_risk_advisor_and_designated_target_fields() {
        let root = unique_tmp("risk_advisor_hud");
        std::fs::create_dir_all(&root).unwrap();
        let replay = root.join("risk.dstreplay");
        let meta = ReplayMetadata {
            recording_id: Some("rec-risk".into()),
            ..Default::default()
        };
        let mut w = ReplayWriter::create(&replay, meta, ReplayStaticWorld::default()).unwrap();
        w.push_frame(&ReplayFrame {
            tick: 0,
            sim_t: 0.0,
            entities: vec![EntitySnap {
                guid: Guid(77),
                prefab: "beefalo".into(),
                slot: Some(0),
                ..Default::default()
            }],
            ..Default::default()
        })
        .unwrap();
        w.finish().unwrap();
        let side = replay.with_extension("rl.jsonl");
        let header = serde_json::json!({
            "type": "header", "schema": "dst_native_v1_telemetry",
            "version": 1, "recording_id": "rec-risk"
        });
        let row0 = serde_json::json!({
            "type": "step", "step": 0, "tick": 0,
            "reward": 0.0, "cum_reward": 0.0, "value": 1.2, "entropy": 0.4,
            "p_win": 0.82, "p_death_5s": 0.61, "expected_dmg_5s": 42.5,
            "task": {"mode": 4, "waypoint_active": false},
            "entities_obs": [{"guid": 77, "slot": 0, "is_designated_target": true}]
        });
        std::fs::write(&side, format!("{header}\n{row0}\n")).unwrap();
        let srv = ViewerServer::bind(ViewerConfig {
            replay_path: replay.clone(),
            diff_path: None,
            assets_dir: None,
            port: 0,
        })
        .unwrap();
        let (st, sum_body) = dispatch_get(&srv, "/api/telemetry_summary", "127.0.0.1");
        assert_eq!(st, 200);
        let sum: serde_json::Value = serde_json::from_slice(&sum_body).unwrap();
        assert_eq!(sum["rows"][0]["p_win"], 0.82);
        assert_eq!(sum["rows"][0]["p_death_5s"], 0.61);
        assert_eq!(sum["rows"][0]["expected_dmg_5s"], 42.5);
        let (st2, f_body) = dispatch_get(&srv, "/api/frame?tick=0", "127.0.0.1");
        assert_eq!(st2, 200);
        let frame: serde_json::Value = serde_json::from_slice(&f_body).unwrap();
        assert_eq!(frame["rl_telemetry"]["task"]["mode"], 4);
        assert_eq!(frame["rl_telemetry"]["entities_obs"][0]["is_designated_target"], true);

        // F-013: Malformed task.mode (object instead of integer) must be rejected cleanly by typed deserialization.
        let bad_row = serde_json::json!({
            "type": "step", "step": 0, "tick": 0,
            "task": {"mode": {"toString": null}}
        });
        std::fs::write(&side, format!("{header}\n{bad_row}\n")).unwrap();
        assert!(ViewerServer::bind(ViewerConfig {
            replay_path: replay,
            diff_path: None,
            assets_dir: None,
            port: 0,
        })
        .is_err());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn frames_batch_endpoint_returns_sequential_frames_and_validates_bounds() {
        let root = unique_tmp("frames_batch");
        std::fs::create_dir_all(&root).unwrap();
        let replay = root.join("batch.dstreplay");
        let mut w = ReplayWriter::create(
            &replay,
            ReplayMetadata::default(),
            ReplayStaticWorld::default(),
        )
        .unwrap();
        for t in [0u32, 1, 2, 4, 5] {
            w.push_frame(&ReplayFrame {
                tick: t,
                sim_t: t as f64 / 30.0,
                ..Default::default()
            })
            .unwrap();
        }
        w.finish().unwrap();
        let srv = ViewerServer::bind(ViewerConfig {
            replay_path: replay,
            diff_path: None,
            assets_dir: None,
            port: 0,
        })
        .unwrap();

        let (st, body) = dispatch_get(&srv, "/api/frames?from=1&count=3", "127.0.0.1");
        assert_eq!(st, 200);
        let parsed: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let frames = parsed["frames"].as_array().unwrap();
        let ticks: Vec<u64> = frames
            .iter()
            .map(|f| f["tick"].as_u64().unwrap())
            .collect();
        assert_eq!(ticks, vec![1, 2, 4]);
        assert_eq!(parsed["has_more"], true);
        assert_eq!(parsed["next_from"], 5);
        // Parity with single-frame /api/frame for tick 4.
        let (st_one, one_body) = dispatch_get(&srv, "/api/frame?tick=4", "127.0.0.1");
        assert_eq!(st_one, 200);
        let one: serde_json::Value = serde_json::from_slice(&one_body).unwrap();
        assert_eq!(frames[2]["tick"], one["tick"]);
        assert_eq!(frames[2]["sim_t"], one["sim_t"]);

        // F-002: Requesting from inside a sparse gap (tick=3 between 2 and 4) starts at predecessor tick 2!
        let (st_gap, gap_body) = dispatch_get(&srv, "/api/frames?from=3&count=2", "127.0.0.1");
        assert_eq!(st_gap, 200);
        let gap: serde_json::Value = serde_json::from_slice(&gap_body).unwrap();
        let gap_ticks: Vec<u64> = gap["frames"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| f["tick"].as_u64().unwrap())
            .collect();
        assert_eq!(gap_ticks, vec![2, 4]);
        assert_eq!(gap["has_more"], true);
        assert_eq!(gap["next_from"], 5);

        // Invalid count / out-of-range from.
        assert_eq!(
            dispatch_get(&srv, "/api/frames?from=0&count=0", "127.0.0.1").0,
            400
        );
        assert_eq!(
            dispatch_get(&srv, "/api/frames?from=0&count=65", "127.0.0.1").0,
            400
        );
        assert_eq!(
            dispatch_get(&srv, "/api/frames?from=99&count=4", "127.0.0.1").0,
            404
        );

        // F-008: Invalid HEAD /api/frames on a keep-alive connection must write ZERO body bytes
        // so the subsequent GET on the same connection parses cleanly!
        let pipelined = concat!(
            "HEAD /api/frames?from=0&count=0 HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n",
            "GET /api/frames?from=0&count=2 HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
        );
        let raw = srv.dispatch_raw_http(pipelined.as_bytes());
        let raw_str = String::from_utf8(raw).unwrap();
        let mut parts = raw_str.split("HTTP/1.1 ");
        assert_eq!(parts.next().unwrap(), "");
        let first = parts.next().unwrap();
        let second = parts.next().unwrap();
        assert!(first.starts_with("400 Bad Request\r\n"), "first={first}");
        assert!(first.ends_with("\r\n\r\n"), "HEAD response leaked body bytes: {first:?}");
        assert!(second.starts_with("200 OK\r\n"), "second={second}");
        let second_body = second.split_once("\r\n\r\n").unwrap().1;
        let second_json: serde_json::Value = serde_json::from_str(second_body).unwrap();
        assert_eq!(second_json["frames"].as_array().unwrap().len(), 2);

        // F-008: Header parsing errors (duplicate Host) on HEAD must also emit zero body bytes!
        let dup_head = "HEAD / HTTP/1.1\r\nHost: 127.0.0.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
        let dup_raw = String::from_utf8(srv.dispatch_raw_http(dup_head.as_bytes())).unwrap();
        assert!(dup_raw.starts_with("HTTP/1.1 400 Bad Request\r\n"), "dup_raw={dup_raw}");
        assert!(dup_raw.ends_with("\r\n\r\n"), "HEAD header-error leaked body: {dup_raw:?}");

        // Node behavioral test for viewer playback loop (F-001, F-002, F-004, F-005, F-006, F-009).
        let html = include_str!("web/index.html");
        let js_body = html
            .split_once("<script>")
            .unwrap()
            .1
            .rsplit_once("</script>")
            .unwrap()
            .0;
        let script_defs = js_body.rsplit_once("init().catch").unwrap().0;
        let node_harness = format!(
            r#"
const els = new Map();
function mkEl(id) {{
  const el = {{
    id, value: '', textContent: '', checked: false, disabled: false, hidden: false, style: {{}}, dataset: {{}},
    width: 100, height: 100, clientWidth: 100,
    getContext: () => ({{
      clearRect(){{}}, fillRect(){{}}, strokeRect(){{}}, beginPath(){{}}, moveTo(){{}}, lineTo(){{}}, closePath(){{}},
      fill(){{}}, stroke(){{}}, save(){{}}, restore(){{}}, translate(){{}}, scale(){{}}, fillText(){{}}, arc(){{}},
      setLineDash(){{}}, measureText: () => ({{ width: 10 }}), createPattern: () => null, drawImage(){{}},
    }}),
    getBoundingClientRect: () => ({{ width: 100, height: 100, left: 0, top: 0 }}),
    addEventListener(ev, fn) {{ this['on_' + ev] = fn; }},
    querySelectorAll: () => [],
    add(){{}}, append(){{}}, appendChild(){{}}, replaceChildren(){{}},
    classList: {{ toggle(){{}}, add(){{}}, remove(){{}} }},
  }};
  els.set(id, el);
  return el;
}}
global.document = {{
  getElementById: (id) => els.get(id) || mkEl(id),
  createElement: (t) => mkEl(t),
}};
global.window = {{ addEventListener(){{}} }};
global.location = {{ href: 'http://127.0.0.1:8770/', search: '', reload(){{}} }};
global.requestAnimationFrame = () => 0;
global.performance = {{ now: () => nowMs }};
let nowMs = 1000;
let fetchImpl = null;
global.fetch = (req, opts) => fetchImpl(String(req), opts || {{}});
{script_defs}
(async () => {{
  activeSelectionId = 'sel-token-abc';
  state.meta = {{ meta: {{ tick_rate_hz: 30 }}, has_diff: false }};
  state.minTick = 0; state.maxTick = 2000; state.tick = 0; state.diffOffset = 0;

  // F-001 + F-002: Sparse [0, 2000] batch does NOT overflow cache and maps tick 1 -> frame 0!
  fetchImpl = async () => ({{
    ok: true, status: 200,
    json: async () => ({{
      selection_id: 'sel-token-abc', has_more: false, next_from: null,
      frames: [
        {{ tick: 0, sim_t: 0, frame: {{ tick: 0, entities: [] }} }},
        {{ tick: 2000, sim_t: 66.6, frame: {{ tick: 2000, entities: [] }} }},
      ],
    }}),
  }});
  await fetchFramesBatch(1, 32, 0);
  if (state.frameCache.size > 10) throw new Error('sparse gap expanded frameCache: ' + state.frameCache.size);
  const f1 = getCachedFrame(1, 0);
  if (!f1 || f1.tick !== 0) throw new Error('leading sparse gap did not map to predecessor tick 0');
  const f1999 = getCachedFrame(1999, 0);
  if (!f1999 || f1999.tick !== 0) throw new Error('sparse interior gap did not resolve to tick 0');

  // F-001 (eviction): Filling cache past 1600 with real selection token preserves [state.tick, state.tick+64]!
  state.frameCache.clear(); state.frameSpans = [];
  state.tick = 100;
  for (let t = 100; t <= 1705; t++) {{
    putFrameCache(t, {{ tick: t, frame: {{ tick: t, entities: [] }} }}, 0);
  }}
  for (let t = 100; t <= 164; t++) {{
    if (!state.frameCache.has(cacheKey(t, 0))) throw new Error('protected active window tick evicted: ' + t);
  }}

  // F-004: Playback never jumps over uncached tick 1 when tick 0 and tick 2 are cached!
  state.frameCache.clear(); state.frameSpans = [];
  putFrameCache(0, {{ tick: 0, frame: {{ tick: 0, entities: [] }} }}, 0);
  putFrameCache(2, {{ tick: 2, frame: {{ tick: 2, entities: [] }} }}, 0);
  state.tick = 0; state.playing = true; state.accumSec = 0; state.lastRaf = 1000;
  fetchImpl = () => new Promise(() => {{}});
  rafLoop(1070);
  if (state.tick !== 0) throw new Error('rafLoop jumped across missing tick 1 to ' + state.tick);

  // F-006: Seeking to cached replay end aborts stalled batch immediately!
  let abortedFirst = false;
  cancelBatchFetch();
  putFrameCache(2000, {{ tick: 2000, frame: {{ tick: 2000, entities: [] }} }}, 0);
  state.tick = 0; state.playing = false;
  fetchImpl = (url, opts) => new Promise((_, reject) => {{
    opts.signal.addEventListener('abort', () => {{
      abortedFirst = true;
      const e = new Error('aborted'); e.name = 'AbortError'; reject(e);
    }});
  }});
  const pStall = fetchFramesBatch(1, 32, 0);
  await seekTo(2000);
  await Promise.allSettled([pStall]);
  if (!abortedFirst) throw new Error('seeking to cached replay end did not abort stalled batch');

  // F-005: Batch 404 -> fallback single-frame 404 stops playback cleanly without unbounded loop!
  state.frameCache.clear(); state.frameSpans = [];
  putFrameCache(0, {{ tick: 0, frame: {{ tick: 0, entities: [] }} }}, 0);
  state.tick = 0; state.playing = true; state.batchDisabled = true; state.accumSec = 0; state.lastRaf = 1000;
  let fbCalls = 0;
  fetchImpl = async () => {{ fbCalls += 1; return {{ ok: false, status: 404, json: async () => ({{ error: 'missing' }}) }}; }};
  rafLoop(1040);
  await new Promise(r => setTimeout(r, 0));
  if (state.playing) throw new Error('fallback single-frame 404 did not pause playback');
  if (fbCalls > 2) throw new Error('fallback 404 spun too many requests: ' + fbCalls);
  if (!$('metaBadge').textContent.includes('404')) throw new Error('fallback 404 missing diagnostic');
  console.log('OK_VIEWER_PLAYBACK');
}})().catch(e => {{ console.error(e); process.exit(1); }});
}})();
"#
        );
        // F-009: Pipe script via stdin instead of -e argv so Windows command-line limits are never hit.
        use std::io::Write as _;
        let mut child = std::process::Command::new("node")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(node_harness.as_bytes())
            .unwrap();
        drop(child.stdin.take());
        let node_out = child.wait_with_output().unwrap();
        assert!(
            node_out.status.success(),
            "Node viewer playback test failed:\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&node_out.stdout),
            String::from_utf8_lossy(&node_out.stderr)
        );
        assert!(String::from_utf8_lossy(&node_out.stdout).contains("OK_VIEWER_PLAYBACK"));

        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn compact_v2_zst_and_gz_telemetry_hydration_zip_bomb_and_cli_tools() {
        let dir = unique_tmp("compact_v2_tools");
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Test Telemetry v2 zstd (.rl.jsonl.zst) & gzip (.rl.jsonl.gz) loading, recipe carry-forward,
        //    nested-to-top-level scalar hydration, and compact entities_obs inspector fields.
        let rpl_zst = dir.join("ep_zst.dstreplay");
        generate_with_id(&rpl_zst, 0.0, Some("rec-v2"));
        let v2_lines = concat!(
            "{\"type\":\"header\",\"schema\":\"dst_native_v1_telemetry\",\"version\":2,\"recording_id\":\"rec-v2\",\"tick_rate_hz\":30,\"ticks_per_step\":2,\"rtt_ms\":50.0,\"obs_delay_ticks\":1}\n",
            "{\"type\":\"step\",\"tick\":0,\"step\":0,\"action\":{\"move_dir\":3,\"verb\":8,\"arg1\":0,\"arg2\":0},\"policy\":{\"reward\":0.5,\"cum_reward\":0.5,\"value\":1.2,\"entropy\":0.4,\"p_win\":0.82,\"p_death_5s\":0.04,\"expected_dmg_5s\":3.0},\"rays\":{\"clr8\":[1.0,0.5],\"light8\":[0.8,0.8],\"web8\":[1.0,1.0]},\"vision\":{\"in_light\":true,\"light_val\":1.2,\"vis_radius\":18.0,\"darkness_ticks\":0,\"has_nightvision\":false},\"masks\":{\"move_mask\":[1,1],\"verb_mask\":[1,0,0,0,0,0,0,0,1],\"legal_counts\":[2,0,0,0,0,0,0,0,1]},\"recipes\":[{\"slot\":0,\"prefab\":\"torch\",\"name\":\"abcd1234\",\"can_build\":true,\"knows\":true,\"pending_inv_gate\":false}],\"entities_obs\":[{\"slot\":0,\"guid\":2,\"prefab\":\"spider\",\"dist\":6.3,\"is_designated_target\":true,\"is_hostile\":true,\"is_aggroed\":true,\"effect_radius\":0.5,\"can_primary_or_secondary\":true}],\"pending_rpcs\":[]}\n",
            "{\"type\":\"step\",\"tick\":2,\"step\":1,\"action\":{\"move_dir\":1,\"verb\":1,\"arg1\":0,\"arg2\":0},\"policy\":{\"reward\":1.0,\"cum_reward\":1.5,\"value\":1.4,\"entropy\":0.3},\"rays\":{\"clr8\":[0.9,0.5],\"light8\":[0.8,0.8],\"web8\":[1.0,1.0]},\"vision\":{\"in_light\":true,\"light_val\":1.2,\"vis_radius\":18.0,\"darkness_ticks\":0,\"has_nightvision\":false},\"masks\":{\"move_mask\":[1,1],\"verb_mask\":[1,1,0,0,0,0,0,0,1],\"legal_counts\":[2,1,0,0,0,0,0,0,1]},\"entities_obs\":[{\"slot\":0,\"guid\":2,\"prefab\":\"spider\",\"dist\":5.1,\"is_designated_target\":true,\"is_hostile\":true,\"is_aggroed\":true,\"effect_radius\":0.5,\"can_primary_or_secondary\":true}],\"pending_rpcs\":[]}\n"
        );
        let zst_path = rpl_zst.with_extension("rl.jsonl.zst");
        {
            let f = std::fs::File::create(&zst_path).unwrap();
            let mut enc = zstd::stream::write::Encoder::new(f, 3).unwrap();
            enc.write_all(v2_lines.as_bytes()).unwrap();
            enc.finish().unwrap();
        }
        let srv_zst = ViewerServer::bind(ViewerConfig {
            replay_path: rpl_zst.clone(),
            diff_path: None,
            port: 0,
            assets_dir: None,
        })
        .unwrap();
        let host = format!("127.0.0.1:{}", srv_zst.local_addr().port());
        let (st, b0) = dispatch_get(&srv_zst, "/api/frame?tick=0", &host);
        assert_eq!(st, 200);
        let f0: serde_json::Value = serde_json::from_slice(&b0).unwrap();
        let rl0 = &f0["rl_telemetry"];
        assert_eq!(rl0["verb"], 8);
        assert_eq!(rl0["move_dir"], 3);
        assert_eq!(rl0["reward"], 0.5);
        assert_eq!(rl0["p_win"], 0.82);
        assert_eq!(rl0["clr8"][0], 1.0);
        assert_eq!(rl0["recipes"][0]["prefab"], "torch");
        assert_eq!(rl0["entities_obs"][0]["prefab"], "spider");
        assert_eq!(rl0["entities_obs"][0]["is_hostile"], true);
        assert_eq!(rl0["entities_obs"][0]["can_primary_or_secondary"], true);

        // Tick 2 omitted "recipes" in v2 -> reader must carry forward step 0's recipes!
        let (st, b2) = dispatch_get(&srv_zst, "/api/frame?tick=2", &host);
        assert_eq!(st, 200);
        let f2: serde_json::Value = serde_json::from_slice(&b2).unwrap();
        assert_eq!(f2["rl_telemetry"]["verb"], 1);
        assert_eq!(f2["rl_telemetry"]["cum_reward"], 1.5);
        assert_eq!(f2["rl_telemetry"]["recipes"][0]["prefab"], "torch");

        // 2. Test gzip (.rl.jsonl.gz) fallback loading seamlessly.
        let rpl_gz = dir.join("ep_gz.dstreplay");
        generate_with_id(&rpl_gz, 0.0, Some("rec-v2"));
        {
            let f = std::fs::File::create(rpl_gz.with_extension("rl.jsonl.gz")).unwrap();
            let mut enc = flate2::write::GzEncoder::new(f, flate2::Compression::default());
            enc.write_all(v2_lines.as_bytes()).unwrap();
            enc.finish().unwrap();
        }
        let srv_gz = ViewerServer::bind(ViewerConfig {
            replay_path: rpl_gz.clone(),
            diff_path: None,
            port: 0,
            assets_dir: None,
        })
        .unwrap();
        let host_gz = format!("127.0.0.1:{}", srv_gz.local_addr().port());
        let (st_gz, bgz) = dispatch_get(&srv_gz, "/api/frame?tick=2", &host_gz);
        assert_eq!(st_gz, 200);
        let fgz: serde_json::Value = serde_json::from_slice(&bgz).unwrap();
        assert_eq!(fgz["rl_telemetry"]["recipes"][0]["prefab"], "torch");
        assert_eq!(fgz["rl_telemetry"]["cum_reward"], 1.5);

        // 3. Zip-bomb protection: a tiny zstd file that decompresses > 64 MiB must fail cleanly.
        let rpl_bomb = dir.join("bomb.dstreplay");
        generate_with_id(&rpl_bomb, 0.0, None);
        {
            let f = std::fs::File::create(rpl_bomb.with_extension("rl.jsonl.zst")).unwrap();
            let mut enc = zstd::stream::write::Encoder::new(f, 1).unwrap();
            let chunk = vec![b' '; 1024 * 1024];
            for _ in 0..65 {
                enc.write_all(&chunk).unwrap();
            }
            enc.finish().unwrap();
        }
        assert!(ViewerServer::bind(ViewerConfig {
            replay_path: rpl_bomb,
            diff_path: None,
            port: 0,
            assets_dir: None,
        })
        .is_err());

        // 4. Test `compact_telemetry_dir` (atomic v1 -> v2 zstd + verified round-trip + delete_raw).
        let cdir = dir.join("compact_test");
        std::fs::create_dir_all(&cdir).unwrap();
        let raw_v1 = cdir.join("sample.rl.jsonl");
        let v1_step0 = r#"{"type":"step","tick":0,"step":0,"action":{"move_dir":1,"verb":8,"arg1":0,"arg2":0},"move_dir":1,"verb":8,"arg1":0,"arg2":0,"policy":{"reward":0.25,"cum_reward":0.25,"value":1.0,"entropy":0.2},"reward":0.25,"cum_reward":0.25,"value":1.0,"entropy":0.2,"rays":{"clr8":[1.0],"light8":[1.0],"web8":[1.0]},"clr8":[1.0],"light8":[1.0],"web8":[1.0],"vision":{"in_light":true,"light_val":1.0,"vis_radius":12.0,"darkness_ticks":0,"has_nightvision":false},"in_light":true,"light_val":1.0,"vis_radius":12.0,"darkness_ticks":0,"has_nightvision":false,"recipes":[{"slot":0,"prefab":"torch","name":"abcd","can_build":true,"knows":true}],"entities_obs":[{"slot":0,"guid":2,"effect_radius":0.5}]}"#;
        let v1_step1 = r#"{"type":"step","tick":2,"step":1,"action":{"move_dir":2,"verb":0,"arg1":0,"arg2":0},"move_dir":2,"verb":0,"arg1":0,"arg2":0,"policy":{"reward":0.5,"cum_reward":0.75,"value":1.1,"entropy":0.1},"reward":0.5,"cum_reward":0.75,"value":1.1,"entropy":0.1,"rays":{"clr8":[0.9],"light8":[1.0],"web8":[1.0]},"clr8":[0.9],"light8":[1.0],"web8":[1.0],"vision":{"in_light":true,"light_val":1.0,"vis_radius":12.0,"darkness_ticks":0,"has_nightvision":false},"in_light":true,"light_val":1.0,"vis_radius":12.0,"darkness_ticks":0,"has_nightvision":false,"recipes":[{"slot":0,"prefab":"torch","name":"abcd","can_build":true,"knows":true}],"entities_obs":[{"slot":0,"guid":2,"effect_radius":0.5}]}"#;
        std::fs::write(
            &raw_v1,
            format!(
                "{{\"type\":\"header\",\"schema\":\"dst_native_v1_telemetry\",\"version\":1,\"recording_id\":\"c1\",\"tick_rate_hz\":30}}\n{v1_step0}\n{v1_step1}\n"
            ),
        )
        .unwrap();
        let crep = compact_telemetry_dir(&cdir, true).unwrap();
        assert_eq!(crep.files.len(), 1);
        assert!(crep.files[0].deleted_raw);
        assert!(!raw_v1.exists());
        assert!(cdir.join("sample.rl.jsonl.zst").is_file());
        assert!(crep.total_zst_bytes < crep.total_raw_bytes);

        // 5. Test `convert_trace_to_dstreplay` (live JSONL with static_world + RL predictions) -> loads in ViewerServer!
        let trace_in = dir.join("live_demo.jsonl.gz");
        let trace_out = dir.join("live_demo.dstreplay");
        let tiles_json = serde_json::to_string(&vec![6u16; 16]).unwrap();
        let trace_body = format!(
            concat!(
                "{{\"type\":\"static_world\",\"width\":4,\"height\":4,\"tile_scale\":4.0,\"origin_x\":-40.0,\"origin_z\":20.0,\"tiles\":{tiles},\"shard\":\"surface\",\"dst_build\":\"768999\",\"world_id\":\"w-live\"}}\n",
                "{{\"sim_t\":0.0,\"tick\":0,\"p\":{{\"x\":-32.0,\"z\":28.0,\"rot_deg\":45.0,\"hp\":150.0,\"hun\":140.0,\"san\":190.0}},\"resp\":{{\"move\":1,\"verb\":1,\"value\":0.9,\"entropy\":0.2,\"move_probs\":[0,1,0,0,0,0,0,0,0],\"verb_probs\":[0,1,0,0,0,0,0,0,0]}}}}\n",
                "{{\"sim_t\":0.05,\"tick\":1,\"p\":{{\"x\":-31.5,\"z\":28.0,\"rot_deg\":45.0,\"hp\":145.0,\"hun\":139.9,\"san\":189.9}},\"resp\":{{\"move\":0,\"verb\":0,\"value\":0.85,\"entropy\":0.15,\"move_probs\":[1,0,0,0,0,0,0,0,0],\"verb_probs\":[1,0,0,0,0,0,0,0,0]}}}}\n"
            ),
            tiles = tiles_json
        );
        {
            let f = std::fs::File::create(&trace_in).unwrap();
            let mut enc = flate2::write::GzEncoder::new(f, flate2::Compression::default());
            enc.write_all(trace_body.as_bytes()).unwrap();
            enc.finish().unwrap();
        }
        let conv = convert_trace_to_dstreplay(&trace_in, &trace_out).unwrap();
        assert_eq!(conv.total_ticks, 2);
        assert!(trace_out.is_file());
        assert!(conv.sidecar_path.as_ref().is_some_and(|p| p.is_file()));

        let srv_live = ViewerServer::bind(ViewerConfig {
            replay_path: trace_out,
            diff_path: None,
            port: 0,
            assets_dir: None,
        })
        .unwrap();
        let host_live = format!("127.0.0.1:{}", srv_live.local_addr().port());
        let (st_m, bm) = dispatch_get(&srv_live, "/api/meta", &host_live);
        assert_eq!(st_m, 200);
        let jm: serde_json::Value = serde_json::from_slice(&bm).unwrap();
        assert_eq!(jm["meta"]["source"], "live_dst");
        assert_eq!(jm["meta"]["is_live_trace"], true);

        let (st_t, bt) = dispatch_get(&srv_live, "/api/terrain", &host_live);
        assert_eq!(st_t, 200);
        let jt: serde_json::Value = serde_json::from_slice(&bt).unwrap();
        assert_eq!(jt["origin_x"], -40.0);
        assert_eq!(jt["origin_z"], 20.0);
        assert_eq!(jt["tiles"].as_array().unwrap().len(), 16);

        let (st_f, bf) = dispatch_get(&srv_live, "/api/frame?tick=0", &host_live);
        assert_eq!(st_f, 200);
        let jf: serde_json::Value = serde_json::from_slice(&bf).unwrap();
        assert_eq!(jf["rl_telemetry"]["verb"], 1);
        assert_eq!(jf["rl_telemetry"]["value"], 0.9);

        // Verify provenance badge markup is embedded in index.html.
        let html = include_str!("web/index.html");
        assert!(html.contains("id=\"sourceBadge\""));
        assert!(html.contains("LIVE DST"));
        assert!(html.contains("href=\"cinematic\""));

        // 6. P1 #3: Lossless compact preserves dx/dz/anim_hash/is_hazard_or_web & exact floats,
        //    and refuses --delete-raw if round-trip equality verification fails!
        let lossless_dir = dir.join("lossless_compact");
        std::fs::create_dir_all(&lossless_dir).unwrap();
        let raw_lossless = lossless_dir.join("exact.rl.jsonl");
        let exact_dx = -3.732157707214355_f64;
        let exact_dz = -3.018444061279297_f64;
        let exact_ent = 3.0234739780426025_f64;
        let raw_step0 = serde_json::json!({
            "type": "step", "tick": 0, "step": 0,
            "action": {"move_dir": 1, "verb": 2, "arg1": 0, "arg2": 0},
            "move_dir": 1, "verb": 2, "arg1": 0, "arg2": 0,
            "policy": {"reward": -0.0010000000474974513_f64, "cum_reward": -0.0010000000474974513_f64, "value": 1.23456789012345_f64, "entropy": exact_ent},
            "reward": -0.0010000000474974513_f64, "cum_reward": -0.0010000000474974513_f64, "value": 1.23456789012345_f64, "entropy": exact_ent,
            "rays": {"clr8": [0.875], "light8": [1.0], "web8": [0.5]},
            "clr8": [0.875], "light8": [1.0], "web8": [0.5],
            "vision": {"in_light": true, "light_val": 1.0, "vis_radius": 18.0, "darkness_ticks": 0, "has_nightvision": false},
            "in_light": true, "light_val": 1.0, "vis_radius": 18.0, "darkness_ticks": 0, "has_nightvision": false,
            "recipes": [{"slot": 0, "prefab": "torch", "name": "abcd", "can_build": true, "knows": true}],
            "entities_obs": [{"slot": 0, "guid": 25, "dx": exact_dx, "dz": exact_dz, "anim_hash": 129828693_u64, "is_hazard_or_web": true, "effect_radius": 0.25}]
        });
        std::fs::write(
            &raw_lossless,
            format!(
                "{{\"type\":\"header\",\"schema\":\"dst_native_v1_telemetry\",\"version\":1,\"recording_id\":\"ex1\",\"tick_rate_hz\":30}}\n{}\n",
                raw_step0
            ),
        )
        .unwrap();
        let fail_res = crate::tools::compact_telemetry_file_internal(&raw_lossless, true, |staged| {
            let mut tampered = raw_step0.clone();
            tampered["entities_obs"][0]["dx"] = serde_json::json!(999.0);
            let f = std::fs::File::create(staged)?;
            let mut enc = zstd::stream::write::Encoder::new(f, 3)?;
            writeln!(
                enc,
                "{{\"type\":\"header\",\"schema\":\"dst_native_v1_telemetry\",\"version\":2,\"recording_id\":\"ex1\",\"tick_rate_hz\":30}}"
            )?;
            writeln!(enc, "{tampered}")?;
            enc.finish()?;
            Ok(())
        });
        assert!(fail_res.is_err(), "tampered round-trip must fail verification");
        assert!(raw_lossless.is_file(), "raw file must NOT be deleted on verification failure");
        assert!(!lossless_dir.join("exact.rl.jsonl.zst").exists());

        let ok_lossless = compact_telemetry_file(&raw_lossless, true).unwrap();
        assert!(ok_lossless.deleted_raw && !raw_lossless.exists());
        let reloaded_canonical = crate::server::Telemetry::load_file_canonical(
            &ok_lossless.zst_path,
            Some("ex1"),
            Some("zst"),
        )
        .unwrap();
        let r0 = &reloaded_canonical.rows_json[&0];
        assert_eq!(r0["entities_obs"][0]["dx"].as_f64(), Some(exact_dx));
        assert_eq!(r0["entities_obs"][0]["dz"].as_f64(), Some(exact_dz));
        assert_eq!(r0["entities_obs"][0]["anim_hash"].as_u64(), Some(129828693));
        assert_eq!(r0["entities_obs"][0]["is_hazard_or_web"].as_bool(), Some(true));
        assert_eq!(r0["policy"]["entropy"].as_f64(), Some(exact_ent));

        // 7. P2 #7: Version-gated recipe delta & explicit null handling (v1 vs v2).
        let ver_dir = dir.join("version_gate");
        std::fs::create_dir_all(&ver_dir).unwrap();
        let rpl_v1 = ver_dir.join("v1.dstreplay");
        generate_with_id(&rpl_v1, 0.0, Some("vg1"));
        std::fs::write(
            rpl_v1.with_extension("rl.jsonl"),
            concat!(
                "{\"type\":\"header\",\"schema\":\"dst_native_v1_telemetry\",\"version\":1,\"recording_id\":\"vg1\",\"tick_rate_hz\":30}\n",
                "{\"type\":\"step\",\"tick\":0,\"step\":0,\"recipes\":[{\"slot\":0,\"prefab\":\"torch\",\"name\":\"t\",\"can_build\":true,\"knows\":true}]}\n",
                "{\"type\":\"step\",\"tick\":2,\"step\":1}\n",
                "{\"type\":\"step\",\"tick\":4,\"step\":2,\"recipes\":null}\n"
            ),
        )
        .unwrap();
        let srv_v1 = ViewerServer::bind(ViewerConfig {
            replay_path: rpl_v1,
            diff_path: None,
            port: 0,
            assets_dir: None,
        })
        .unwrap();
        let h_v1 = format!("127.0.0.1:{}", srv_v1.local_addr().port());
        let (_, v1_0) = dispatch_get(&srv_v1, "/api/frame?tick=0", &h_v1);
        let (_, v1_2) = dispatch_get(&srv_v1, "/api/frame?tick=2", &h_v1);
        let (_, v1_4) = dispatch_get(&srv_v1, "/api/frame?tick=4", &h_v1);
        assert_eq!(serde_json::from_slice::<serde_json::Value>(&v1_0).unwrap()["rl_telemetry"]["recipes"].as_array().unwrap().len(), 1);
        assert_eq!(serde_json::from_slice::<serde_json::Value>(&v1_2).unwrap()["rl_telemetry"]["recipes"].as_array().unwrap().len(), 0);
        assert_eq!(serde_json::from_slice::<serde_json::Value>(&v1_4).unwrap()["rl_telemetry"]["recipes"].as_array().unwrap().len(), 0);

        let rpl_v2 = ver_dir.join("v2.dstreplay");
        generate_with_id(&rpl_v2, 0.0, Some("vg2"));
        std::fs::write(
            rpl_v2.with_extension("rl.jsonl"),
            concat!(
                "{\"type\":\"header\",\"schema\":\"dst_native_v1_telemetry\",\"version\":2,\"recording_id\":\"vg2\",\"tick_rate_hz\":30}\n",
                "{\"type\":\"step\",\"tick\":0,\"step\":0,\"recipes\":[{\"slot\":0,\"prefab\":\"torch\",\"name\":\"t\",\"can_build\":true,\"knows\":true}]}\n",
                "{\"type\":\"step\",\"tick\":2,\"step\":1}\n",
                "{\"type\":\"step\",\"tick\":4,\"step\":2,\"recipes\":null}\n",
                "{\"type\":\"step\",\"tick\":6,\"step\":3,\"recipes\":[{\"slot\":0,\"prefab\":\"axe\",\"name\":\"a\",\"can_build\":true,\"knows\":true}]}\n",
                "{\"type\":\"step\",\"tick\":8,\"step\":4}\n"
            ),
        )
        .unwrap();
        let srv_v2 = ViewerServer::bind(ViewerConfig {
            replay_path: rpl_v2,
            diff_path: None,
            port: 0,
            assets_dir: None,
        })
        .unwrap();
        let h_v2 = format!("127.0.0.1:{}", srv_v2.local_addr().port());
        let (_, v2_2) = dispatch_get(&srv_v2, "/api/frame?tick=2", &h_v2);
        let (_, v2_4) = dispatch_get(&srv_v2, "/api/frame?tick=4", &h_v2);
        let (_, v2_8) = dispatch_get(&srv_v2, "/api/frame?tick=8", &h_v2);
        assert_eq!(serde_json::from_slice::<serde_json::Value>(&v2_2).unwrap()["rl_telemetry"]["recipes"][0]["prefab"], "torch");
        assert_eq!(serde_json::from_slice::<serde_json::Value>(&v2_4).unwrap()["rl_telemetry"]["recipes"][0]["prefab"], "torch");
        assert_eq!(serde_json::from_slice::<serde_json::Value>(&v2_8).unwrap()["rl_telemetry"]["recipes"][0]["prefab"], "axe");

        // 8. P2 #8: Wrapped `{req, resp}` sparse-tick JSONL aligns replay frames and extracted telemetry ticks!
        let sparse_in = dir.join("wrapped_sparse.jsonl");
        let sparse_out = dir.join("wrapped_sparse.dstreplay");
        std::fs::write(
            &sparse_in,
            concat!(
                "{\"req\":{\"sim_t\":0.0,\"tick\":10,\"p\":{\"x\":0.0,\"z\":0.0,\"hp\":150.0}},\"resp\":{\"move\":1,\"verb\":2,\"value\":0.4,\"move_probs\":[0,1,0,0,0,0,0,0,0],\"verb_probs\":[0,0,1,0,0,0,0,0,0]}}\n",
                "{\"req\":{\"sim_t\":0.2,\"tick\":16,\"p\":{\"x\":1.0,\"z\":0.0,\"hp\":145.0}},\"resp\":{\"move\":2,\"verb\":3,\"value\":0.6,\"move_probs\":[0,0,1,0,0,0,0,0,0],\"verb_probs\":[0,0,0,1,0,0,0,0,0]}}\n",
                "{\"req\":{\"sim_t\":0.4,\"tick\":24,\"p\":{\"x\":2.0,\"z\":0.0,\"hp\":140.0}},\"resp\":{\"move\":0,\"verb\":1,\"value\":0.8,\"move_probs\":[1,0,0,0,0,0,0,0,0],\"verb_probs\":[0,1,0,0,0,0,0,0,0]}}\n"
            ),
        )
        .unwrap();
        let sp_conv = convert_trace_to_dstreplay(&sparse_in, &sparse_out).unwrap();
        assert_eq!(sp_conv.total_ticks, 3);
        let srv_sp = ViewerServer::bind(ViewerConfig {
            replay_path: sparse_out,
            diff_path: None,
            port: 0,
            assets_dir: None,
        })
        .unwrap();
        let h_sp = format!("127.0.0.1:{}", srv_sp.local_addr().port());
        for (tk, exp_verb) in [(10u32, 2u64), (16, 3), (24, 1)] {
            let (st_s, bs) = dispatch_get(&srv_sp, &format!("/api/frame?tick={tk}"), &h_sp);
            assert_eq!(st_s, 200);
            let js: serde_json::Value = serde_json::from_slice(&bs).unwrap();
            assert_eq!(js["tick"], tk);
            assert_eq!(js["rl_telemetry"]["tick"], tk);
            assert_eq!(js["rl_telemetry"]["verb"], exp_verb);
        }

        // 9. P2 #4: Failed convert (output path is a directory) preserves pre-existing sidecar,
        //    cleans all `.tmp.` staging files, and keeps verified published immutable sidecar intact!
        let atomic_dir = dir.join("atomic_conv");
        std::fs::create_dir_all(&atomic_dir).unwrap();
        let blocking_dir = atomic_dir.join("out.dstreplay");
        std::fs::create_dir_all(&blocking_dir).unwrap();
        let existing_sidecar = atomic_dir.join("out.rl.jsonl.zst");
        std::fs::write(&existing_sidecar, b"EXISTING_SIDECAR").unwrap();
        assert!(convert_trace_to_dstreplay(&sparse_in, &blocking_dir).is_err());
        assert_eq!(std::fs::read(&existing_sidecar).unwrap(), b"EXISTING_SIDECAR");
        let leftovers: Vec<_> = std::fs::read_dir(&atomic_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert!(
            !leftovers.iter().any(|n| n.contains(".tmp.")),
            "all temporary staging files must be cleaned up on failure: {leftovers:?}"
        );
        // Verified content-addressed sidecar published before the failed rename remains immutable
        // so a concurrent conversion that verified and reused it cannot lose its sidecar.
        let published_immutable: Vec<_> = leftovers
            .iter()
            .filter(|n| n.starts_with("out.") && n.ends_with(".rl.jsonl.zst") && *n != "out.rl.jsonl.zst")
            .cloned()
            .collect();
        assert_eq!(
            published_immutable.len(),
            1,
            "verified content-addressed sidecar must remain immutable after failed persist: {leftovers:?}"
        );
        // Conversion B removes the blocking dir and commits `out.dstreplay`, reusing the exact
        // immutable sidecar published by Conversion A and loading telemetry cleanly!
        std::fs::remove_dir(&blocking_dir).unwrap();
        let rep_reuse = convert_trace_to_dstreplay(&sparse_in, &blocking_dir).unwrap();
        assert_eq!(
            rep_reuse.sidecar_path.as_ref().and_then(|p| p.file_name()).and_then(|n| n.to_str()),
            Some(published_immutable[0].as_str()),
            "subsequent conversion must cleanly reuse immutable sidecar published by failed convert"
        );
        let srv_reuse = ViewerServer::bind(ViewerConfig {
            replay_path: blocking_dir,
            diff_path: None,
            port: 0,
            assets_dir: None,
        })
        .unwrap();
        let h_reuse = format!("127.0.0.1:{}", srv_reuse.local_addr().port());
        let (st_r, br) = dispatch_get(&srv_reuse, "/api/frame?tick=10", &h_reuse);
        assert_eq!(st_r, 200);
        assert_eq!(serde_json::from_slice::<serde_json::Value>(&br).unwrap()["rl_telemetry"]["verb"], 2);

        // 10. P2 #6: Convert rejects > 64 MiB decompressed zip-bomb cleanly.
        let bomb_in = dir.join("trace_bomb.jsonl.zst");
        {
            let f = std::fs::File::create(&bomb_in).unwrap();
            let mut enc = zstd::stream::write::Encoder::new(f, 1).unwrap();
            let chunk = vec![b' '; 1024 * 1024];
            for _ in 0..65 {
                enc.write_all(&chunk).unwrap();
            }
            enc.finish().unwrap();
        }
        assert!(convert_trace_to_dstreplay(&bomb_in, &dir.join("bomb_out.dstreplay")).is_err());

        // 11. P1 #2: Overwriting an existing replay whose untrusted `meta.telemetry_sidecar`
        //     names an unrelated sibling file MUST NEVER delete that unrelated file!
        let untrusted_dir = dir.join("untrusted_sidecar_cleanup");
        std::fs::create_dir_all(&untrusted_dir).unwrap();
        let keep_file = untrusted_dir.join("unrelated_keep.txt");
        std::fs::write(&keep_file, b"DO_NOT_DELETE").unwrap();
        let target_rpl = untrusted_dir.join("target.dstreplay");
        {
            let mut w = ReplayWriter::create(
                &target_rpl,
                ReplayMetadata {
                    telemetry_sidecar: Some("unrelated_keep.txt".into()),
                    ..ReplayMetadata::default()
                },
                ReplayStaticWorld::default(),
            )
            .unwrap();
            w.push_frame(&ReplayFrame::default()).unwrap();
            w.finish().unwrap();
        }
        convert_trace_to_dstreplay(&sparse_in, &target_rpl).unwrap();
        assert_eq!(
            std::fs::read(&keep_file).unwrap(),
            b"DO_NOT_DELETE",
            "untrusted telemetry_sidecar must never cause unrelated sibling deletion"
        );

        // 12. P2 #5: Lossless compaction of v1 `[recipes=[A], omitted, null, recipes=[B]]`
        //     explicitly emits `"recipes": []` on transition so v2 hydration matches v1 identically!
        let v1_null_dir = dir.join("v1_null_compact");
        std::fs::create_dir_all(&v1_null_dir).unwrap();
        let v1_null_raw = v1_null_dir.join("seq.rl.jsonl");
        std::fs::write(
            &v1_null_raw,
            concat!(
                "{\"type\":\"header\",\"schema\":\"dst_native_v1_telemetry\",\"version\":1,\"recording_id\":\"v1n\",\"tick_rate_hz\":30}\n",
                "{\"type\":\"step\",\"tick\":0,\"step\":0,\"recipes\":[{\"slot\":0,\"prefab\":\"torch\",\"name\":\"t\",\"can_build\":true,\"knows\":true}]}\n",
                "{\"type\":\"step\",\"tick\":2,\"step\":1}\n",
                "{\"type\":\"step\",\"tick\":4,\"step\":2,\"recipes\":null}\n",
                "{\"type\":\"step\",\"tick\":6,\"step\":3,\"recipes\":[{\"slot\":0,\"prefab\":\"axe\",\"name\":\"a\",\"can_build\":true,\"knows\":true}]}\n"
            ),
        )
        .unwrap();
        let v1_null_rep = compact_telemetry_file(&v1_null_raw, true).unwrap();
        assert!(v1_null_rep.deleted_raw && !v1_null_raw.exists());
        let reloaded_v1n = crate::server::Telemetry::load_file_canonical(
            &v1_null_rep.zst_path,
            Some("v1n"),
            Some("zst"),
        )
        .unwrap();
        assert_eq!(reloaded_v1n.telemetry.steps[&0].recipes.len(), 1);
        assert_eq!(reloaded_v1n.telemetry.steps[&0].recipes[0].prefab.as_deref(), Some("torch"));
        assert_eq!(reloaded_v1n.telemetry.steps[&2].recipes.len(), 0);
        assert_eq!(reloaded_v1n.telemetry.steps[&4].recipes.len(), 0);
        assert_eq!(reloaded_v1n.telemetry.steps[&6].recipes.len(), 1);
        assert_eq!(reloaded_v1n.telemetry.steps[&6].recipes[0].prefab.as_deref(), Some("axe"));

        // 13. P2 #6: Multi-member concatenated `.gz` streams decode completely in BOTH
        //     sidecar loading and `convert`, and cumulative >64 MiB multi-member bombs fail!
        let gz_member = |bytes: &[u8]| -> Vec<u8> {
            let mut out = Vec::new();
            let mut enc = flate2::write::GzEncoder::new(&mut out, flate2::Compression::fast());
            enc.write_all(bytes).unwrap();
            enc.finish().unwrap();
            out
        };
        let rpl_mgz = dir.join("multi_member.dstreplay");
        generate_with_id(&rpl_mgz, 0.0, Some("mgz"));
        let mut mgz_side = gz_member(concat!(
            "{\"type\":\"header\",\"schema\":\"dst_native_v1_telemetry\",\"version\":2,\"recording_id\":\"mgz\",\"tick_rate_hz\":30}\n",
            "{\"type\":\"step\",\"tick\":0,\"step\":0,\"action\":{\"move_dir\":1,\"verb\":2}}\n"
        ).as_bytes());
        mgz_side.extend_from_slice(&gz_member(
            b"{\"type\":\"step\",\"tick\":2,\"step\":1,\"action\":{\"move_dir\":3,\"verb\":4}}\n",
        ));
        std::fs::write(rpl_mgz.with_extension("rl.jsonl.gz"), &mgz_side).unwrap();
        let srv_mgz = ViewerServer::bind(ViewerConfig {
            replay_path: rpl_mgz,
            diff_path: None,
            port: 0,
            assets_dir: None,
        })
        .unwrap();
        let h_mgz = format!("127.0.0.1:{}", srv_mgz.local_addr().port());
        let (_, m0) = dispatch_get(&srv_mgz, "/api/frame?tick=0", &h_mgz);
        let (_, m2) = dispatch_get(&srv_mgz, "/api/frame?tick=2", &h_mgz);
        assert_eq!(serde_json::from_slice::<serde_json::Value>(&m0).unwrap()["rl_telemetry"]["verb"], 2);
        assert_eq!(serde_json::from_slice::<serde_json::Value>(&m2).unwrap()["rl_telemetry"]["verb"], 4);

        let mgz_trace_in = dir.join("multi_trace.jsonl.gz");
        let mgz_trace_out = dir.join("multi_trace.dstreplay");
        let mut mgz_trace = gz_member(b"{\"sim_t\":0.0,\"tick\":0,\"p\":{\"x\":0.0,\"z\":0.0,\"hp\":150.0}}\n");
        mgz_trace.extend_from_slice(&gz_member(b"{\"sim_t\":0.1,\"tick\":1,\"p\":{\"x\":2.0,\"z\":0.0,\"hp\":145.0}}\n"));
        std::fs::write(&mgz_trace_in, &mgz_trace).unwrap();
        let mgz_conv = convert_trace_to_dstreplay(&mgz_trace_in, &mgz_trace_out).unwrap();
        assert_eq!(mgz_conv.total_ticks, 2);

        // Cumulative 35 MiB + 35 MiB = 70 MiB > 64 MiB multi-member gzip bomb rejected!
        let half_bomb = {
            let mut out = Vec::new();
            let mut enc = flate2::write::GzEncoder::new(&mut out, flate2::Compression::fast());
            let chunk = vec![b' '; 1024 * 1024];
            for _ in 0..35 {
                enc.write_all(&chunk).unwrap();
            }
            enc.finish().unwrap();
            out
        };
        let mut full_mgz_bomb = half_bomb.clone();
        full_mgz_bomb.extend_from_slice(&half_bomb);
        let mgz_bomb_trace = dir.join("mgz_bomb.jsonl.gz");
        std::fs::write(&mgz_bomb_trace, &full_mgz_bomb).unwrap();
        assert!(convert_trace_to_dstreplay(&mgz_bomb_trace, &dir.join("mgz_bomb.dstreplay")).is_err());
        let rpl_mgz_bomb = dir.join("rpl_mgz_bomb.dstreplay");
        generate_with_id(&rpl_mgz_bomb, 0.0, None);
        std::fs::write(rpl_mgz_bomb.with_extension("rl.jsonl.gz"), &full_mgz_bomb).unwrap();
        assert!(ViewerServer::bind(ViewerConfig {
            replay_path: rpl_mgz_bomb,
            diff_path: None,
            port: 0,
            assets_dir: None,
        })
        .is_err());

        // 14. P2 #3: `/api/terrain?tick=N` returns pre-transition vs post-transition TerrainSegment!
        let seg_in = dir.join("shard_moved.jsonl");
        let seg_out = dir.join("shard_moved.dstreplay");
        let surf_t = serde_json::to_string(&vec![6u16; 16]).unwrap();
        let cave_t = serde_json::to_string(&vec![13u16; 16]).unwrap();
        std::fs::write(
            &seg_in,
            format!(
                concat!(
                    "{{\"type\":\"static_world\",\"width\":4,\"height\":4,\"tile_scale\":4.0,\"origin_x\":0.0,\"origin_z\":0.0,\"tiles\":{surf},\"shard\":\"surface\",\"world_id\":\"w-s\"}}\n",
                    "{{\"sim_t\":0.0,\"tick\":0,\"p\":{{\"x\":8.0,\"z\":8.0,\"hp\":150.0}}}}\n",
                    "{{\"type\":\"static_world\",\"width\":4,\"height\":4,\"tile_scale\":4.0,\"origin_x\":200.0,\"origin_z\":-120.0,\"tiles\":{cave},\"shard\":\"caves\",\"world_id\":\"w-c\"}}\n",
                    "{{\"sim_t\":0.1,\"tick\":5,\"p\":{{\"x\":208.0,\"z\":-112.0,\"hp\":150.0}}}}\n"
                ),
                surf = surf_t,
                cave = cave_t,
            ),
        )
        .unwrap();
        convert_trace_to_dstreplay(&seg_in, &seg_out).unwrap();
        let srv_seg = ViewerServer::bind(ViewerConfig {
            replay_path: seg_out,
            diff_path: None,
            port: 0,
            assets_dir: None,
        })
        .unwrap();
        let h_seg = format!("127.0.0.1:{}", srv_seg.local_addr().port());
        let (_, bt0) = dispatch_get(&srv_seg, "/api/terrain?tick=0", &h_seg);
        let (_, bt5) = dispatch_get(&srv_seg, "/api/terrain?tick=5", &h_seg);
        let jt0: serde_json::Value = serde_json::from_slice(&bt0).unwrap();
        let jt5: serde_json::Value = serde_json::from_slice(&bt5).unwrap();
        assert_eq!(jt0["origin_x"], 0.0);
        assert_eq!(jt0["origin_z"], 0.0);
        assert_eq!(jt0["tiles"][0], 6);
        assert_eq!(jt5["origin_x"], 200.0);
        assert_eq!(jt5["origin_z"], -120.0);
        assert_eq!(jt5["tiles"][0], 13);
        assert_eq!(jt5["segments"].as_array().unwrap().len(), 2);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn convert_corrupted_sidecar_collision_avoids_reuse_and_viewer_switches_terrain_segments() {
        let dir = unique_tmp("p2_round3_sidecar_and_terrain_seg");
        std::fs::create_dir_all(&dir).unwrap();

        // P2 #2: Pre-creating a corrupted file (or symlink) at the first-choice 8-hex sidecar tag
        // must NEVER be reused by `convert` — it must allocate a fresh non-colliding 8-hex name,
        // update `meta.telemetry_sidecar`, and serve valid telemetry!
        let trace_in = dir.join("collide.jsonl");
        std::fs::write(
            &trace_in,
            concat!(
                "{\"sim_t\":0.0,\"tick\":0,\"p\":{\"x\":0.0,\"z\":0.0,\"hp\":150.0},\"action\":{\"verb\":3,\"move_dir\":2},\"policy\":{\"value\":1.25,\"entropy\":0.5}}\n",
                "{\"sim_t\":0.1,\"tick\":3,\"p\":{\"x\":2.0,\"z\":0.0,\"hp\":145.0},\"action\":{\"verb\":4,\"move_dir\":1},\"policy\":{\"value\":1.5,\"entropy\":0.4}}\n",
            ),
        )
        .unwrap();

        // Probe first-choice 8-hex sidecar filename and exact payload length in a separate dir.
        let probe_dir = dir.join("probe");
        std::fs::create_dir_all(&probe_dir).unwrap();
        let probe_out = probe_dir.join("out.dstreplay");
        let probe_rep = convert_trace_to_dstreplay(&trace_in, &probe_out).unwrap();
        let first_sc_name = probe_rep
            .sidecar_path
            .as_ref()
            .unwrap()
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
        let valid_bytes = std::fs::read(probe_rep.sidecar_path.as_ref().unwrap()).unwrap();

        // Case 1: Corrupted file with SAME length at exact first-choice 8-hex path!
        let target_dir = dir.join("corrupt_same_len");
        std::fs::create_dir_all(&target_dir).unwrap();
        let corrupt_sc = target_dir.join(&first_sc_name);
        let mut bad_bytes = vec![b'X'; valid_bytes.len()];
        if bad_bytes == valid_bytes {
            bad_bytes[0] ^= 0xff;
        }
        std::fs::write(&corrupt_sc, &bad_bytes).unwrap();
        let out_rpl = target_dir.join("out.dstreplay");
        let rep = convert_trace_to_dstreplay(&trace_in, &out_rpl).unwrap();
        let chosen_sc = rep.sidecar_path.as_ref().unwrap();
        assert_ne!(
            chosen_sc, &corrupt_sc,
            "convert must NOT reuse a corrupted sidecar at the first-choice tag path"
        );
        let chosen_name = chosen_sc.file_name().unwrap().to_str().unwrap();
        let mid = chosen_name
            .strip_prefix("out.")
            .and_then(|s| s.strip_suffix(".rl.jsonl.zst"))
            .expect("chosen sidecar must keep <stem>.<8hex>.rl.jsonl.zst contract");
        assert_eq!(mid.len(), 8);
        assert!(mid.bytes().all(|b| b.is_ascii_hexdigit()));
        assert_eq!(
            std::fs::read(&corrupt_sc).unwrap(),
            bad_bytes,
            "pre-existing colliding file must remain untouched"
        );
        let rdr = dst_replay::ReplayReader::open(&out_rpl).unwrap();
        assert_eq!(rdr.meta().telemetry_sidecar.as_deref(), Some(chosen_name));
        let srv = ViewerServer::bind(ViewerConfig {
            replay_path: out_rpl.clone(),
            diff_path: None,
            port: 0,
            assets_dir: None,
        })
        .unwrap();
        let host = format!("127.0.0.1:{}", srv.local_addr().port());
        let (st0, b0) = dispatch_get(&srv, "/api/frame?tick=0", &host);
        assert_eq!(st0, 200);
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&b0).unwrap()["rl_telemetry"]["verb"],
            3
        );
        let (st3, b3) = dispatch_get(&srv, "/api/frame?tick=3", &host);
        assert_eq!(st3, 200);
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&b3).unwrap()["rl_telemetry"]["verb"],
            4
        );

        // Case 2 (Unix): Symlink at first-choice path pointing to valid bytes must NOT be reused!
        #[cfg(unix)]
        {
            let sym_dir = dir.join("symlink_collision");
            std::fs::create_dir_all(&sym_dir).unwrap();
            let real_backing = sym_dir.join("backing.bin");
            std::fs::write(&real_backing, &valid_bytes).unwrap();
            let sym_sc = sym_dir.join(&first_sc_name);
            std::os::unix::fs::symlink(&real_backing, &sym_sc).unwrap();
            let sym_out = sym_dir.join("out.dstreplay");
            let sym_rep = convert_trace_to_dstreplay(&trace_in, &sym_out).unwrap();
            let sym_chosen = sym_rep.sidecar_path.as_ref().unwrap();
            assert_ne!(
                sym_chosen, &sym_sc,
                "convert must NOT reuse a symlink at the first-choice tag path"
            );
            assert!(sym_chosen.symlink_metadata().unwrap().is_file());
        }

        // P2 #1: Behavioral Node regression test on `web/index.html` verifying:
        // - moved-origin terrain segment switching `(0, 0) -> (200, -120)` on seek/playback
        // - instant cached rewind back to tick 0 (zero extra `/api/terrain` fetches)
        // - stale out-of-order `/api/terrain` response blocked by generation guard
        // - tile-delta rendering uses active `origin_x` / `origin_z` instead of centered coords
        let html = include_str!("web/index.html");
        let js_body = html
            .split_once("<script>")
            .unwrap()
            .1
            .rsplit_once("</script>")
            .unwrap()
            .0;
        let script_defs = js_body.rsplit_once("init().catch").unwrap().0;
        let node_harness = format!(
            r#"
const els = new Map();
const mainFillRects = [];
function mkCtx(recordRects) {{
  return {{
    fillStyle: '', strokeStyle: '', lineWidth: 1, font: '', textAlign: 'left', globalAlpha: 1,
    imageSmoothingEnabled: true, globalCompositeOperation: 'source-over', shadowColor: '', shadowBlur: 0,
    clearRect(){{}},
    fillRect(x, y, w, h) {{ if (recordRects) mainFillRects.push({{ x, y, w, h, fill: this.fillStyle }}); }},
    strokeRect(){{}}, beginPath(){{}}, moveTo(){{}}, lineTo(){{}}, quadraticCurveTo(){{}}, closePath(){{}},
    fill(){{}}, stroke(){{}}, save(){{}}, restore(){{}}, translate(){{}}, scale(){{}}, fillText(){{}}, arc(){{}},
    setLineDash(){{}}, measureText: () => ({{ width: 10 }}), createPattern: () => null, drawImage(){{}},
  }};
}}
function mkEl(id) {{
  const el = {{
    id, value: '', textContent: '', checked: id === 'optTiles', disabled: false, hidden: false, style: {{}}, dataset: {{}},
    width: 400, height: 400, clientWidth: 400,
    getContext: () => mkCtx(id === 'canvasMain'),
    getBoundingClientRect: () => ({{ width: 400, height: 400, left: 0, top: 0 }}),
    addEventListener(ev, fn) {{ this['on_' + ev] = fn; }},
    querySelectorAll: () => [],
    add(){{}}, append(){{}}, appendChild(){{}}, replaceChildren(){{}},
    classList: {{ toggle(){{}}, add(){{}}, remove(){{}} }},
  }};
  els.set(id, el);
  return el;
}}
global.document = {{
  getElementById: (id) => els.get(id) || mkEl(id),
  createElement: (t) => mkEl(t + '_' + Math.random()),
}};
global.window = {{ addEventListener(){{}} }};
global.location = {{ href: 'http://127.0.0.1:8770/', pathname: '/', search: '', reload(){{}} }};
global.requestAnimationFrame = () => 0;
global.performance = {{ now: () => 1000 }};
let fetchImpl = null;
global.fetch = (req, opts) => fetchImpl(String(req), opts || {{}});
{script_defs}
(async () => {{
  activeSelectionId = 'sel-seg-1';
  state.meta = {{ meta: {{ tick_rate_hz: 30, shard: 'surface' }}, has_diff: false }};
  state.minTick = 0; state.maxTick = 12; state.tick = 0; state.diffOffset = 0;
  state.cam = {{ x: 208, z: -112, scale: 10 }};

  const segmentsMeta = [
    {{ start_tick: 0, shard: 'surface', width: 4, height: 4, tile_scale: 4.0, origin_x: 0.0, origin_z: 0.0 }},
    {{ start_tick: 5, shard: 'caves', width: 4, height: 4, tile_scale: 4.0, origin_x: 200.0, origin_z: -120.0 }},
    {{ start_tick: 10, shard: 'surface', width: 4, height: 4, tile_scale: 4.0, origin_x: 400.0, origin_z: 50.0 }},
  ];
  const seg0 = {{
    width: 4, height: 4, tile_scale: 4.0, origin_x: 0.0, origin_z: 0.0, shard: 'surface',
    segment_start_tick: null, segments: segmentsMeta, tiles: new Array(16).fill(6),
  }};
  const seg1 = {{
    width: 4, height: 4, tile_scale: 4.0, origin_x: 200.0, origin_z: -120.0, shard: 'caves',
    segment_start_tick: 5, segments: segmentsMeta, tiles: new Array(16).fill(13),
  }};
  const seg2 = {{
    width: 4, height: 4, tile_scale: 4.0, origin_x: 400.0, origin_z: 50.0, shard: 'surface',
    segment_start_tick: 10, segments: segmentsMeta, tiles: new Array(16).fill(7),
  }};

  buildStaticTerrainCache(seg0, 'surface');
  state.terrain = seg0;
  state.staticBounds = seg0.bounds;
  initTerrainSegments(seg0);

  const mkPlayer = (x, z) => ({{
    guid: 1, prefab: 'wilson', pos: {{ x, y: 0, z }}, vel: {{ x: 0, z: 0 }},
    hp: 150, hp_max: 150, hunger: 150, hunger_max: 150, sanity: 200, sanity_max: 200,
    inventory: [], equip: [], tags: [],
  }});
  // Pre-populate frames with a tile delta at tick 5 so we can verify active-origin tile delta placement.
  putFrameCache(0, {{ tick: 0, frame: {{ tick: 0, sim_t: 0, player: mkPlayer(8, 8), entities: [] }} }}, 0);
  putFrameCache(5, {{
    tick: 5,
    frame: {{ tick: 5, sim_t: 0.5, player: mkPlayer(208, -112), entities: [] }},
    cumulative_tile_deltas: [{{ tx: 1, ty: 2, new_tile: 2 }}],
  }}, 0);
  putFrameCache(10, {{ tick: 10, frame: {{ tick: 10, sim_t: 1.0, player: mkPlayer(408, 58), entities: [] }} }}, 0);

  const terrainRequests = [];
  let releaseSeg2 = null;
  fetchImpl = (url) => {{
    if (url.includes('/api/terrain?')) {{
      terrainRequests.push(url);
      if (url.includes('tick=5')) {{
        return Promise.resolve({{ ok: true, status: 200, json: async () => ({{ selection_id: 'sel-seg-1', ...seg1 }}) }});
      }}
      if (url.includes('tick=10')) {{
        return new Promise((resolve) => {{
          releaseSeg2 = () => resolve({{ ok: true, status: 200, json: async () => ({{ selection_id: 'sel-seg-1', ...seg2 }}) }});
        }});
      }}
    }}
    // Non-terrain background fetches (prefetch / frames batch) can return empty.
    return Promise.resolve({{ ok: true, status: 200, json: async () => ({{ selection_id: 'sel-seg-1', frames: [], has_more: false }}) }});
  }};

  // 1. Seek across moved-origin transition (0, 0) -> (200, -120).
  mainFillRects.length = 0;
  await seekTo(5);
  if (state.terrain.origin_x !== 200 || state.terrain.origin_z !== -120) {{
    throw new Error('did not switch to seg1 origin: ' + state.terrain.origin_x + ',' + state.terrain.origin_z);
  }}
  if (state.staticBounds.minX !== 200 || state.staticBounds.minZ !== -120) {{
    throw new Error('staticBounds not updated for seg1: ' + JSON.stringify(state.staticBounds));
  }}
  // Expected screen coords for tile delta (tx=1, ty=2) on origin (200, -120), tile_scale=4:
  // wx = 200 + 1*4 = 204, wz = -120 + (2+1)*4 = -108.
  // With cam=(208, -112), scale=10, canvas 400x400:
  // sx = 200 + (204 - 208)*10 = 160, sy = 200 - (-108 - (-112))*10 = 160.
  const expectedDeltaRect = mainFillRects.find((r) => Math.abs(r.x - 160) < 0.01 && Math.abs(r.y - 160) < 0.01 && Math.abs(r.w - 40.5) < 0.01);
  if (!expectedDeltaRect) {{
    throw new Error('tile delta did not render at active-origin (160,160); got rects: ' + JSON.stringify(mainFillRects));
  }}

  // 2. Rewind to tick 0: must switch instantaneously from cache with ZERO additional /api/terrain fetch!
  const countBeforeRewind = terrainRequests.length;
  await seekTo(0);
  if (state.terrain.origin_x !== 0 || state.terrain.origin_z !== 0 || state.terrain.tiles[0] !== 6) {{
    throw new Error('rewind to tick 0 did not restore seg0');
  }}
  if (terrainRequests.length !== countBeforeRewind) {{
    throw new Error('rewind to cached seg0 issued redundant terrain fetch');
  }}

  // 3. Stale-response generation guard: start slow fetch for seg2 (tick=10), immediately seek back to tick 0,
  //    then resolve seg2 -> state.terrain MUST remain seg0, while seg2 becomes cached!
  const pSlow = seekTo(10);
  await seekTo(0);
  if (!releaseSeg2) throw new Error('expected inflight seg2 request');
  releaseSeg2();
  await pSlow;
  if (state.terrain.origin_x !== 0 || state.terrainActiveStart !== 0) {{
    throw new Error('stale seg2 response clobbered active seg0 terrain: origin_x=' + state.terrain.origin_x);
  }}
  const countBeforeCachedSeg2 = terrainRequests.length;
  await seekTo(10);
  if (state.terrain.origin_x !== 400 || state.terrain.origin_z !== 50 || state.terrain.tiles[0] !== 7) {{
    throw new Error('cached seg2 did not activate on subsequent seek');
  }}
  if (terrainRequests.length !== countBeforeCachedSeg2) {{
    throw new Error('subsequent seek to cached seg2 issued redundant fetch');
  }}
  console.log('OK_TERRAIN_SEGMENTS');
}})().catch(e => {{ console.error(e); process.exit(1); }});
}})();
"#
        );
        use std::io::Write as _;
        let mut child = std::process::Command::new("node")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(node_harness.as_bytes())
            .unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "terrain segment JS regression failed:\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            String::from_utf8_lossy(&out.stdout).contains("OK_TERRAIN_SEGMENTS"),
            "missing OK_TERRAIN_SEGMENTS"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn round4_segment_scoped_tile_deltas_candidate_terrain_and_exclusive_create() {
        let dir = unique_tmp("round4_p2_checks");
        std::fs::create_dir_all(&dir).unwrap();

        // P2 #3: `create_sidecar_exclusive` uses POSIX O_CREAT|O_EXCL (create_new), never
        // overwriting an existing regular file or symlink, disarms immediately once synced, and
        // rejects byte mismatch.
        let excl_path = dir.join("excl.rl.jsonl.zst");
        let payload = b"verified-sidecar-bytes";
        crate::tools::create_sidecar_exclusive(&excl_path, payload).unwrap();
        assert_eq!(std::fs::read(&excl_path).unwrap(), payload);
        // Same exact bytes -> safe reuse (no overwrite).
        crate::tools::create_sidecar_exclusive(&excl_path, payload).unwrap();
        // Different bytes -> MUST error without overwriting existing file!
        assert!(crate::tools::create_sidecar_exclusive(&excl_path, b"different-bytes").is_err());
        assert_eq!(std::fs::read(&excl_path).unwrap(), payload);
        #[cfg(unix)]
        {
            let backing = dir.join("sym_target.bin");
            std::fs::write(&backing, payload).unwrap();
            let sym = dir.join("sym_dest.rl.jsonl.zst");
            std::os::unix::fs::symlink(&backing, &sym).unwrap();
            assert!(
                crate::tools::create_sidecar_exclusive(&sym, payload).is_err(),
                "create_new must refuse existing symlink even when target bytes match"
            );
            assert!(sym.symlink_metadata().unwrap().file_type().is_symlink());
        }

        // P2 #2: Sequential same-origin cell delta at tick 2 -> moved-origin segment at tick 5 ->
        // new-segment terraforming delta at tick 7. Old segment-0 deltas must NEVER bleed onto tick 5+!
        let mut tiles_base = vec![6u16; 16];
        let mut tiles_t2 = tiles_base.clone();
        tiles_t2[4 + 2] = 2; // (tx=2, ty=1) changes from 6 -> 2 at tick 2 (same origin!)
        let tiles_cave = vec![13u16; 16];
        let trace_path = dir.join("mixed_transitions.jsonl");
        std::fs::write(
            &trace_path,
            format!(
                concat!(
                    "{{\"type\":\"static_world\",\"width\":4,\"height\":4,\"tile_scale\":4.0,\"origin_x\":0.0,\"origin_z\":0.0,\"tiles\":{t0},\"shard\":\"surface\",\"world_id\":\"w-s\"}}\n",
                    "{{\"sim_t\":0.0,\"tick\":0,\"p\":{{\"x\":8.0,\"z\":8.0,\"hp\":150.0}}}}\n",
                    "{{\"type\":\"static_world\",\"width\":4,\"height\":4,\"tile_scale\":4.0,\"origin_x\":0.0,\"origin_z\":0.0,\"tiles\":{t2},\"shard\":\"surface\",\"world_id\":\"w-s\"}}\n",
                    "{{\"sim_t\":0.1,\"tick\":2,\"p\":{{\"x\":8.0,\"z\":8.0,\"hp\":150.0}}}}\n",
                    "{{\"sim_t\":0.2,\"tick\":4,\"p\":{{\"x\":8.0,\"z\":8.0,\"hp\":150.0}}}}\n",
                    "{{\"type\":\"static_world\",\"width\":4,\"height\":4,\"tile_scale\":4.0,\"origin_x\":200.0,\"origin_z\":-120.0,\"tiles\":{t5},\"shard\":\"caves\",\"world_id\":\"w-c\"}}\n",
                    "{{\"sim_t\":0.3,\"tick\":5,\"p\":{{\"x\":208.0,\"z\":-112.0,\"hp\":150.0}}}}\n",
                    "{{\"sim_t\":0.4,\"tick\":7,\"p\":{{\"x\":208.0,\"z\":-112.0,\"hp\":150.0}}}}\n"
                ),
                t0 = serde_json::to_string(&tiles_base).unwrap(),
                t2 = serde_json::to_string(&tiles_t2).unwrap(),
                t5 = serde_json::to_string(&tiles_cave).unwrap(),
            ),
        )
        .unwrap();
        let rpl_primary = dir.join("mixed_primary.dstreplay");
        convert_trace_to_dstreplay(&trace_path, &rpl_primary).unwrap();
        // Rewrite with an additional new-segment delta on tick 7 so we verify BOTH empty tick 5
        // and non-empty tick 7 scoped exclusively to segment 1.
        let mut rdr = dst_replay::ReplayReader::open(&rpl_primary).unwrap();
        let meta = rdr.meta().clone();
        let sw = rdr.static_world().clone();
        let total = rdr.total_ticks();
        let rpl_scoped = dir.join("mixed_scoped.dstreplay");
        {
            let mut w = ReplayWriter::create(&rpl_scoped, meta, sw).unwrap();
            for i in 0..total {
                let mut f = (*rdr.frame_by_index(i).unwrap()).clone();
                if f.tick == 7 {
                    f.tile_deltas.push(dst_replay::TileDelta {
                        tx: 0,
                        ty: 3,
                        new_tile: 18,
                    });
                }
                w.push_frame(&f).unwrap();
            }
            w.finish().unwrap();
        }
        // Build a candidate replay with moved-origin segment starting at tick 6 (different from primary!)
        tiles_base[0] = 6;
        let cand_trace = dir.join("cand_seg.jsonl");
        std::fs::write(
            &cand_trace,
            format!(
                concat!(
                    "{{\"type\":\"static_world\",\"width\":4,\"height\":4,\"tile_scale\":4.0,\"origin_x\":0.0,\"origin_z\":0.0,\"tiles\":{t0},\"shard\":\"surface\",\"world_id\":\"c-s\"}}\n",
                    "{{\"sim_t\":0.0,\"tick\":0,\"p\":{{\"x\":8.0,\"z\":8.0,\"hp\":150.0}}}}\n",
                    "{{\"type\":\"static_world\",\"width\":4,\"height\":4,\"tile_scale\":4.0,\"origin_x\":-300.0,\"origin_z\":150.0,\"tiles\":{t6},\"shard\":\"caves\",\"world_id\":\"c-c\"}}\n",
                    "{{\"sim_t\":0.3,\"tick\":6,\"p\":{{\"x\":-292.0,\"z\":158.0,\"hp\":150.0}}}}\n"
                ),
                t0 = serde_json::to_string(&tiles_base).unwrap(),
                t6 = serde_json::to_string(&tiles_cave).unwrap(),
            ),
        )
        .unwrap();
        let rpl_cand = dir.join("cand_seg.dstreplay");
        convert_trace_to_dstreplay(&cand_trace, &rpl_cand).unwrap();

        let srv = ViewerServer::bind(ViewerConfig {
            replay_path: rpl_scoped.clone(),
            diff_path: Some(rpl_cand),
            port: 0,
            assets_dir: None,
        })
        .unwrap();
        let host = format!("127.0.0.1:{}", srv.local_addr().port());

        // Check /api/frame cumulative_tile_deltas across segment boundary!
        let (_, b0) = dispatch_get(&srv, "/api/frame?tick=0", &host);
        let (_, b2) = dispatch_get(&srv, "/api/frame?tick=2", &host);
        let (_, b4) = dispatch_get(&srv, "/api/frame?tick=4", &host);
        let (_, b5) = dispatch_get(&srv, "/api/frame?tick=5", &host);
        let (_, b7) = dispatch_get(&srv, "/api/frame?tick=7", &host);
        let j0: serde_json::Value = serde_json::from_slice(&b0).unwrap();
        let j2: serde_json::Value = serde_json::from_slice(&b2).unwrap();
        let j4: serde_json::Value = serde_json::from_slice(&b4).unwrap();
        let j5: serde_json::Value = serde_json::from_slice(&b5).unwrap();
        let j7: serde_json::Value = serde_json::from_slice(&b7).unwrap();
        assert_eq!(j0["cumulative_tile_deltas"].as_array().unwrap().len(), 0);
        assert_eq!(j2["cumulative_tile_deltas"].as_array().unwrap().len(), 1);
        assert_eq!(j2["cumulative_tile_deltas"][0]["new_tile"], 2);
        assert_eq!(j4["cumulative_tile_deltas"].as_array().unwrap().len(), 1);
        assert_eq!(j4["cumulative_tile_deltas"][0]["new_tile"], 2);
        assert_eq!(
            j5["cumulative_tile_deltas"].as_array().unwrap().len(),
            0,
            "old segment-0 tile deltas must NOT bleed onto moved-origin segment at tick 5"
        );
        let d7 = j7["cumulative_tile_deltas"].as_array().unwrap();
        assert_eq!(d7.len(), 1, "tick 7 should carry ONLY segment-1 delta");
        assert_eq!(d7[0]["tx"], 0);
        assert_eq!(d7[0]["ty"], 3);
        assert_eq!(d7[0]["new_tile"], 18);

        // Also verify /api/frames batch endpoint returns identical segment-scoped deltas.
        let (st_batch, b_batch) = dispatch_get(&srv, "/api/frames?from=0&count=10", &host);
        assert_eq!(st_batch, 200);
        let jb: serde_json::Value = serde_json::from_slice(&b_batch).unwrap();
        let f5_batch = jb["frames"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["tick"] == 5)
            .unwrap();
        assert_eq!(f5_batch["cumulative_tile_deltas"].as_array().unwrap().len(), 0);

        // P2 #1: Verify /api/terrain?diff=1&tick=N serves candidate segments properly!
        let (st_dt0, dt0) = dispatch_get(&srv, "/api/terrain?diff=1&tick=0", &host);
        let (st_dt6, dt6) = dispatch_get(&srv, "/api/terrain?diff=1&tick=6", &host);
        assert_eq!(st_dt0, 200);
        assert_eq!(st_dt6, 200);
        let jdt0: serde_json::Value = serde_json::from_slice(&dt0).unwrap();
        let jdt6: serde_json::Value = serde_json::from_slice(&dt6).unwrap();
        assert_eq!(jdt0["origin_x"], 0.0);
        assert_eq!(jdt6["origin_x"], -300.0);
        assert_eq!(jdt6["origin_z"], 150.0);
        assert_eq!(jdt6["segments"].as_array().unwrap().len(), 2);

        // P2 #1 (UI): Node behavioral check for split-pane candidate terrain segment switching
        // with comparison offset, instant cached rewind, and stale-response generation guard!
        let html = include_str!("web/index.html");
        let js_body = html
            .split_once("<script>")
            .unwrap()
            .1
            .rsplit_once("</script>")
            .unwrap()
            .0;
        let script_defs = js_body.rsplit_once("init().catch").unwrap().0;
        let node_harness = format!(
            r#"
const els = new Map();
function mkCtx() {{
  return {{
    fillStyle: '', strokeStyle: '', lineWidth: 1, font: '', textAlign: 'left', globalAlpha: 1,
    imageSmoothingEnabled: true, globalCompositeOperation: 'source-over', shadowColor: '', shadowBlur: 0,
    clearRect(){{}}, fillRect(){{}}, strokeRect(){{}}, beginPath(){{}}, moveTo(){{}}, lineTo(){{}},
    quadraticCurveTo(){{}}, closePath(){{}}, fill(){{}}, stroke(){{}}, save(){{}}, restore(){{}},
    translate(){{}}, scale(){{}}, fillText(){{}}, arc(){{}}, setLineDash(){{}},
    measureText: () => ({{ width: 10 }}), createPattern: () => null, drawImage(){{}},
  }};
}}
function mkEl(id) {{
  const el = {{
    id, value: '', textContent: '', checked: id === 'optTiles', disabled: false, hidden: false, style: {{}}, dataset: {{}},
    width: 400, height: 400, clientWidth: 400,
    getContext: () => mkCtx(),
    getBoundingClientRect: () => ({{ width: 400, height: 400, left: 0, top: 0 }}),
    addEventListener(ev, fn) {{ this['on_' + ev] = fn; }},
    querySelectorAll: () => [],
    add(){{}}, append(){{}}, appendChild(){{}}, replaceChildren(){{}},
    classList: {{ toggle(){{}}, add(){{}}, remove(){{}} }},
  }};
  els.set(id, el);
  return el;
}}
global.document = {{
  getElementById: (id) => els.get(id) || mkEl(id),
  createElement: (t) => mkEl(t + '_' + Math.random()),
}};
global.window = {{ addEventListener(){{}} }};
global.location = {{ href: 'http://127.0.0.1:8770/', pathname: '/', search: '', reload(){{}} }};
global.requestAnimationFrame = () => 0;
global.performance = {{ now: () => 1000 }};
let fetchImpl = null;
global.fetch = (req, opts) => fetchImpl(String(req), opts || {{}});
{script_defs}
(async () => {{
  activeSelectionId = 'sel-cand-1';
  state.meta = {{ meta: {{ tick_rate_hz: 30, shard: 'surface' }}, diff_meta: {{ shard: 'surface' }}, has_diff: true }};
  state.mode = 'split';
  state.minTick = 0; state.maxTick = 10; state.tick = 0; state.diffOffset = 2;

  const mkPlayer = (x, z) => ({{
    guid: 1, prefab: 'wilson', pos: {{ x, y: 0, z }}, vel: {{ x: 0, z: 0 }},
    hp: 150, hp_max: 150, hunger: 150, hunger_max: 150, sanity: 200, sanity_max: 200,
    inventory: [], equip: [], tags: [],
  }});
  const primTr = {{ width: 4, height: 4, tile_scale: 4.0, origin_x: 0, origin_z: 0, tiles: new Array(16).fill(6) }};
  buildStaticTerrainCache(primTr, 'surface');
  state.terrain = primTr; state.staticBounds = primTr.bounds; initTerrainSegments(primTr);

  const candSegs = [
    {{ start_tick: 0, shard: 'surface', width: 4, height: 4, tile_scale: 4.0, origin_x: 0, origin_z: 0 }},
    {{ start_tick: 6, shard: 'caves', width: 4, height: 4, tile_scale: 4.0, origin_x: -300, origin_z: 150 }},
    {{ start_tick: 12, shard: 'surface', width: 4, height: 4, tile_scale: 4.0, origin_x: 500, origin_z: 500 }},
  ];
  const c0 = {{ width: 4, height: 4, tile_scale: 4.0, origin_x: 0, origin_z: 0, shard: 'surface', segments: candSegs, tiles: new Array(16).fill(6) }};
  const c6 = {{ width: 4, height: 4, tile_scale: 4.0, origin_x: -300, origin_z: 150, shard: 'caves', segment_start_tick: 6, segments: candSegs, tiles: new Array(16).fill(13) }};
  const c12 = {{ width: 4, height: 4, tile_scale: 4.0, origin_x: 500, origin_z: 500, shard: 'surface', segment_start_tick: 12, segments: candSegs, tiles: new Array(16).fill(7) }};
  buildStaticTerrainCache(c0, 'surface');
  state.diffTerrain = c0;
  initCandidateTerrainSegments(c0);

  // At primary tick 4 with diffOffset=2, candidate aligns to diff_frame.tick=6 (crossing into seg 6!).
  putFrameCache(0, {{ tick: 0, frame: {{ tick: 0, sim_t: 0, player: mkPlayer(8, 8), entities: [] }}, diff_frame: {{ tick: 2, sim_t: 0.1, player: mkPlayer(8, 8), entities: [] }} }}, 2);
  putFrameCache(4, {{ tick: 4, frame: {{ tick: 4, sim_t: 0.4, player: mkPlayer(8, 8), entities: [] }}, diff_frame: {{ tick: 6, sim_t: 0.6, player: mkPlayer(-292, 158), entities: [] }} }}, 2);
  putFrameCache(10, {{ tick: 10, frame: {{ tick: 10, sim_t: 1.0, player: mkPlayer(8, 8), entities: [] }}, diff_frame: {{ tick: 12, sim_t: 1.2, player: mkPlayer(508, 508), entities: [] }} }}, 2);

  const candTerrainReqs = [];
  let releaseC12 = null;
  fetchImpl = (url) => {{
    if (url.includes('/api/terrain?') && url.includes('diff=1')) {{
      candTerrainReqs.push(url);
      if (url.includes('tick=6')) return Promise.resolve({{ ok: true, status: 200, json: async () => ({{ selection_id: 'sel-cand-1', ...c6 }}) }});
      if (url.includes('tick=12')) return new Promise((resolve) => {{
        releaseC12 = () => resolve({{ ok: true, status: 200, json: async () => ({{ selection_id: 'sel-cand-1', ...c12 }}) }});
      }});
    }}
    return Promise.resolve({{ ok: true, status: 200, json: async () => ({{ selection_id: 'sel-cand-1', frames: [], has_more: false }}) }});
  }};

  await seekTo(4);
  if (state.diffTerrain.origin_x !== -300 || state.diffTerrain.origin_z !== 150) {{
    throw new Error('candidate terrain did not switch on offset diff_frame.tick=6');
  }}
  const reqCountAfterC6 = candTerrainReqs.length;
  await seekTo(0);
  if (state.diffTerrain.origin_x !== 0 || candTerrainReqs.length !== reqCountAfterC6) {{
    throw new Error('candidate rewind did not use cache cleanly');
  }}
  // Generation guard on slow candidate segment fetch:
  const pSlow = seekTo(10);
  await seekTo(0);
  if (!releaseC12) throw new Error('expected inflight candidate seg 12 fetch');
  releaseC12();
  await pSlow;
  if (state.diffTerrain.origin_x !== 0 || state.candidateTerrainActiveStart !== 0) {{
    throw new Error('stale candidate segment response clobbered active candidate terrain');
  }}
  console.log('OK_CANDIDATE_TERRAIN_SEGMENTS');
}})().catch(e => {{ console.error(e); process.exit(1); }});
}})();
"#
        );
        use std::io::Write as _;
        let mut child = std::process::Command::new("node")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(node_harness.as_bytes())
            .unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "candidate terrain JS regression failed:\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            String::from_utf8_lossy(&out.stdout).contains("OK_CANDIDATE_TERRAIN_SEGMENTS"),
            "missing OK_CANDIDATE_TERRAIN_SEGMENTS"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn convert_retains_immutable_sidecars_across_s0_s1_s0_reconversion() {
        let dir = unique_tmp("round5_immutable_sidecars");
        std::fs::create_dir_all(&dir).unwrap();

        let trace0 = dir.join("t0.jsonl");
        let trace1 = dir.join("t1.jsonl");
        std::fs::write(
            &trace0,
            concat!(
                "{\"sim_t\":0.0,\"tick\":0,\"p\":{\"x\":0.0,\"z\":0.0,\"hp\":150.0},\"action\":{\"verb\":2,\"move_dir\":1},\"policy\":{\"value\":0.9,\"entropy\":0.3}}\n",
                "{\"sim_t\":0.1,\"tick\":2,\"p\":{\"x\":1.0,\"z\":0.0,\"hp\":149.0},\"action\":{\"verb\":3,\"move_dir\":2},\"policy\":{\"value\":1.1,\"entropy\":0.2}}\n",
            ),
        )
        .unwrap();
        std::fs::write(
            &trace1,
            concat!(
                "{\"sim_t\":0.0,\"tick\":0,\"p\":{\"x\":0.0,\"z\":0.0,\"hp\":150.0},\"action\":{\"verb\":5,\"move_dir\":4},\"policy\":{\"value\":0.4,\"entropy\":0.8}}\n",
                "{\"sim_t\":0.1,\"tick\":2,\"p\":{\"x\":2.0,\"z\":1.0,\"hp\":140.0},\"action\":{\"verb\":6,\"move_dir\":3},\"policy\":{\"value\":0.6,\"entropy\":0.7}}\n",
            ),
        )
        .unwrap();

        let out = dir.join("shared.dstreplay");
        // S0
        let rep0 = convert_trace_to_dstreplay(&trace0, &out).unwrap();
        let s0 = rep0.sidecar_path.clone().unwrap();
        let s0_bytes = std::fs::read(&s0).unwrap();

        // S1 (must NOT delete S0!)
        let rep1 = convert_trace_to_dstreplay(&trace1, &out).unwrap();
        let s1 = rep1.sidecar_path.clone().unwrap();
        assert_ne!(s0, s1);
        let s1_bytes = std::fs::read(&s1).unwrap();
        assert_eq!(
            std::fs::read(&s0).unwrap(),
            s0_bytes,
            "publishing S1 must retain immutable S0 non-destructively"
        );

        // Re-convert trace0 -> reuses S0, and S1 ALSO remains intact!
        let rep0_again = convert_trace_to_dstreplay(&trace0, &out).unwrap();
        let s0_again = rep0_again.sidecar_path.clone().unwrap();
        assert_eq!(s0_again, s0);
        assert_eq!(std::fs::read(&s0).unwrap(), s0_bytes);
        assert_eq!(
            std::fs::read(&s1).unwrap(),
            s1_bytes,
            "reusing S0 must retain immutable S1 non-destructively"
        );

        let rdr = dst_replay::ReplayReader::open(&out).unwrap();
        assert_eq!(
            rdr.meta().telemetry_sidecar.as_deref(),
            s0.file_name().and_then(|n| n.to_str())
        );
        let srv = ViewerServer::bind(ViewerConfig {
            replay_path: out,
            diff_path: None,
            port: 0,
            assets_dir: None,
        })
        .unwrap();
        let host = format!("127.0.0.1:{}", srv.local_addr().port());
        let (st0, b0) = dispatch_get(&srv, "/api/frame?tick=0", &host);
        assert_eq!(st0, 200);
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&b0).unwrap()["rl_telemetry"]["verb"],
            2
        );
        let (st2, b2) = dispatch_get(&srv, "/api/frame?tick=2", &host);
        assert_eq!(st2, 200);
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&b2).unwrap()["rl_telemetry"]["verb"],
            3
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cinematic_routes_and_anim_sheets_static_serving() {
        let dir = unique_tmp("cinematic_routes");
        let assets_dir = dir.join("textures");
        let sheets_dir = assets_dir.join("anim_sheets");
        std::fs::create_dir_all(&sheets_dir).unwrap();
        std::fs::write(
            assets_dir.join("manifest.json"),
            r#"{"available":true,"tiles":{},"minimap":{},"inventory":{},"entities":{"wilson":"entities/wilson.png"},"objects":{}}"#,
        )
        .unwrap();
        std::fs::write(
            sheets_dir.join("index.json"),
            r#"{"version":1,"sheets":{"wilson":{"prefab":"wilson","path":"anim_sheets/wilson.png"}}}"#,
        )
        .unwrap();
        std::fs::write(sheets_dir.join("wilson.png"), b"\x89PNGSHEET").unwrap();

        let rpl_path = dir.join("cine.dstreplay");
        generate_test_replay(&rpl_path, 0.0);

        let srv = ViewerServer::bind(ViewerConfig {
            replay_path: rpl_path,
            diff_path: None,
            port: 0,
            assets_dir: Some(assets_dir),
        })
        .unwrap();
        let host = format!("127.0.0.1:{}", srv.local_addr().port());

        for route in ["/cinematic", "/cinematic.html"] {
            let raw = srv.dispatch_raw_http(
                format!("GET {route} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n")
                    .as_bytes(),
            );
            let (st, head, body) = parse_http_response(&raw);
            assert_eq!(st, 200, "route {route}");
            assert!(head.contains("Content-Type: text/html; charset=utf-8"));
            assert!(head.contains("Content-Security-Policy:"));
            assert!(head.contains("X-Content-Type-Options: nosniff"));
            let html = String::from_utf8(body).unwrap();
            assert!(html.contains("__dstCine"));
            assert!(html.contains("./api/meta"));
            assert!(html.contains("./assets/anim_sheets/index.json"));
            assert!(html.contains("href=\"./\""));
        }

        let (st_idx, body_idx) = dispatch_get(&srv, "/assets/anim_sheets/index.json", &host);
        assert_eq!(st_idx, 200);
        let parsed: serde_json::Value = serde_json::from_slice(&body_idx).unwrap();
        assert_eq!(parsed["version"], 1);
        assert_eq!(parsed["sheets"]["wilson"]["path"], "anim_sheets/wilson.png");

        let (st_png, body_png) = dispatch_get(&srv, "/assets/anim_sheets/wilson.png", &host);
        assert_eq!(st_png, 200);
        assert_eq!(body_png, b"\x89PNGSHEET");

        // Path traversal out of anim_sheets must remain blocked.
        assert_eq!(
            dispatch_get(&srv, "/assets/anim_sheets/../../etc/passwd", &host).0,
            403
        );
        assert_eq!(
            dispatch_get(&srv, "/assets/anim_sheets/%2e%2e/%2e%2e/cine.dstreplay", &host).0,
            403
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
