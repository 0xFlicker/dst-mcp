use super::{build_synthetic_ktex, unique_tmp};
use crate::{extract_dst_assets, KtexPixelFormat};
use std::fs::{self, File};
use std::io::Write;

pub(super) fn check_viewer_behavior() {
    let result = std::process::Command::new("node")
        .arg("src/tests/icons.cjs")
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "icon tests failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
}

fn words(out: &mut Vec<u8>, data: &[u32]) {
    out.extend(data.iter().flat_map(|n| n.to_le_bytes()));
}

fn text(out: &mut Vec<u8>, s: &str) {
    words(out, &[s.len() as u32]);
    out.extend_from_slice(s.as_bytes());
}

fn floats(out: &mut Vec<u8>, data: &[f32]) {
    out.extend(data.iter().flat_map(|n| n.to_le_bytes()));
}

// A two-colour synthetic square. The front symbol is mirrored and covers
// half the background. Frame 1 deliberately falls inside a held symbol.
fn synthetic_still() -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut anim = b"ANIM".to_vec();
    words(&mut anim, &[4, 2, 1, 0, 1]);
    text(&mut anim, "idle");
    anim.push(255);
    words(&mut anim, &[7, 30f32.to_bits(), 1, 0, 0, 0, 0, 0, 2]);
    for transform in [
        [-0.5, 0., 0., 1., 0.5, 0., -1.],
        [1., 0., 0., 1., 0., 0., 0.],
    ] {
        words(&mut anim, &[42, 1, 0]);
        floats(&mut anim, &transform);
    }
    let mut build = b"BILD".to_vec();
    words(&mut build, &[6, 1, 1]);
    text(&mut build, "fixture");
    words(&mut build, &[1]);
    text(&mut build, "test.tex");
    words(&mut build, &[42, 1, 0, 2, 0, 0, 0, 0, 0, 6, 6]);
    for (x, y) in [(0., 0.), (1., 0.), (1., 1.), (0., 0.), (1., 1.), (0., 1.)] {
        floats(&mut build, &[x, y, 0., x, 1. - y, 0.]);
    }
    let texture = build_synthetic_ktex(
        KtexPixelFormat::Rgba8,
        2,
        2,
        &[
            0, 0, 255, 255, 255, 255, 0, 255, 255, 0, 0, 255, 0, 255, 0, 255,
        ],
    );
    (anim, build, texture)
}

fn write_fixture(dir: &std::path::Path, anim: &[u8], build: &[u8], texture: &[u8]) {
    fs::create_dir_all(dir.join("anim")).unwrap();
    let mut z = zip::ZipWriter::new(File::create(dir.join("anim/pillar_ruins.zip")).unwrap());
    for (name, bytes) in [
        ("anim.bin", anim),
        ("build.bin", build),
        ("test.tex", texture),
    ] {
        z.start_file(name, zip::write::SimpleFileOptions::default())
            .unwrap();
        z.write_all(bytes).unwrap();
    }
    z.finish().unwrap();
}

#[test]
fn extracts_only_present_objects_with_native_uv_and_layer_order() {
    let root = unique_tmp("object_icons");
    let out = root.join("out");
    let (anim, build, texture) = synthetic_still();
    write_fixture(&root, &anim, &build, &texture);
    let manifest = extract_dst_assets(&root, &out).unwrap();
    assert!(manifest.available);
    assert_eq!(manifest.objects.len(), 1);
    let png = File::open(out.join(&manifest.objects["pillar_ruins"])).unwrap();
    let mut reader = png::Decoder::new(png).read_info().unwrap();
    let mut bytes = vec![0; reader.output_buffer_size()];
    let info = reader.next_frame(&mut bytes).unwrap();
    let w = info.width as usize;
    assert_eq!(w, info.height as usize);
    let pixel = |x: usize, y: usize| &bytes[(y * w + x) * 4..][..4];
    assert_eq!(pixel(0, 0)[3], 0);
    assert_eq!(pixel(w / 8, w / 4), [0, 255, 0, 255]);
    assert_eq!(pixel(3 * w / 8, w / 4), [255, 0, 0, 255]);
    assert_eq!(pixel(3 * w / 4, 2 * w / 3), [255, 255, 0, 255]);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn translucent_object_layers_have_no_diagonal_seam_or_faint_padding() {
    let root = unique_tmp("object_alpha");
    let out = root.join("out");
    let (anim, build, _) = synthetic_still();
    // KTEX is bottom-up. The top half represents nearly invisible padding
    // above a short, broken object. The bottom is half-transparent orange.
    let texture = build_synthetic_ktex(
        KtexPixelFormat::Rgba8,
        2,
        2,
        &[128, 64, 0, 128, 128, 64, 0, 128, 1, 0, 0, 3, 1, 0, 0, 3],
    );
    write_fixture(&root, &anim, &build, &texture);
    let manifest = extract_dst_assets(&root, &out).unwrap();
    let png = File::open(out.join(&manifest.objects["pillar_ruins"])).unwrap();
    let mut reader = png::Decoder::new(png).read_info().unwrap();
    let mut bytes = vec![0; reader.output_buffer_size()];
    let info = reader.next_frame(&mut bytes).unwrap();
    assert!(info.width > info.height * 3 / 2);
    let w = info.width as usize;
    let h = info.height as usize;
    for row in 2..h - 2 {
        for col in 2..w - 2 {
            let i = (row * w + col) * 4;
            let alpha = if col < w / 2 { 192 } else { 128 };
            assert_eq!(bytes[i..i + 4], [255, 128, 0, alpha]);
        }
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn refuses_incomplete_or_invalid_object_data_before_publishing_manifest() {
    let root = unique_tmp("invalid_object_icons");
    let out = root.join("out");
    let (anim, build, texture) = synthetic_still();
    let mut invalid_uv = build.clone();
    invalid_uv[build.len() - 8..build.len() - 4].copy_from_slice(&f32::NAN.to_le_bytes());
    let mut invalid_page = build.clone();
    invalid_page[build.len() - 4..].copy_from_slice(&1.0f32.to_le_bytes());
    let mut excessive = build.clone();
    excessive[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
    for (a, b) in [
        (&anim[..10], &build[..]),
        (&anim[..], &build[..40]),
        (&anim, &invalid_uv),
        (&anim, &invalid_page),
        (&anim, &excessive),
    ] {
        write_fixture(&root, a, b, &texture);
        assert!(extract_dst_assets(&root, &out).is_err());
        assert!(!out.join("manifest.json").exists());
    }
    fs::remove_dir_all(root).unwrap();
}
