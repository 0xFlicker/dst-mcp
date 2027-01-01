//! Pure-Rust Klei KTEX (BC3/DXT5, BC1/DXT1, BC2/DXT3, RGBA8, RGB8) decoder and XML atlas
//! extractor (`ARCHITECTURE_SPEC.md` §5.8, `MAPS_SAVES_AND_INTEGRATION.md` §4.3).
//!
//! Strictly writes extracted PNGs and `manifest.json` ONLY to the operator-specified output
//! directory (typically gitignored `.local/textures/`). Zero Klei assets are ever shipped here.

pub mod anim_sheets;
mod stills;

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Cursor, Read, Write};
use std::path::{Path, PathBuf};

use byteorder::{LittleEndian, ReadBytesExt};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use zip::ZipArchive;

fn reject_link(path: &Path) -> Result<(), KtexError> {
    match path.symlink_metadata() {
        Ok(m) if m.is_symlink() => Err(KtexError::Malformed(format!(
            "symlink refused: {}",
            path.display()
        ))),
        Ok(_) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.into()),
    }
}

fn is_trusted_os_root_alias(prefix: &Path) -> bool {
    #[cfg(target_os = "macos")]
    {
        if let Some(raw) = prefix.to_str() {
            if matches!(raw, "/var" | "/tmp" | "/etc") {
                if let Ok(target) = fs::read_link(prefix) {
                    let expected = format!("private{raw}");
                    return target == Path::new(&expected)
                        || target == Path::new(&format!("/{expected}"));
                }
            }
        }
    }
    let _ = prefix;
    false
}

fn output_dir(path: &Path) -> Result<(), KtexError> {
    // Reject parent traversal and any symlinked component along either relative or absolute
    // destination paths, allowing only verified macOS top-level OS root aliases
    // (`/var`, `/tmp`, `/etc`).
    let mut prefix = PathBuf::new();
    for comp in path.components() {
        if matches!(comp, std::path::Component::ParentDir) {
            return Err(KtexError::Malformed(format!(
                "parent traversal refused in output path: {}",
                path.display()
            )));
        }
        prefix.push(comp);
        if matches!(
            comp,
            std::path::Component::RootDir | std::path::Component::Prefix(_)
        ) {
            continue;
        }
        if is_trusted_os_root_alias(&prefix) {
            continue;
        }
        reject_link(&prefix)?;
    }
    fs::create_dir_all(path)?;
    reject_link(path)
}

// A fresh sibling file and rename never open an existing destination for writing.
fn atomic_write(
    path: &Path,
    write: impl FnOnce(&mut File) -> Result<(), KtexError>,
) -> Result<(), KtexError> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    reject_link(path)?;
    let tmp = path.with_file_name(format!(
        ".dst-{}-{}.tmp",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let mut file = File::create_new(&tmp)?;
    let result = write(&mut file);
    drop(file);
    let result = result.and_then(|()| {
        reject_link(path)?;
        Ok(fs::rename(&tmp, path)?)
    });
    if result.is_err() {
        fs::remove_file(tmp)?;
    }
    result
}

fn validate_stem(stem: &str) -> Result<(), KtexError> {
    if stem.is_empty()
        || stem.len() > 128
        || stem.contains("..")
        || stem.starts_with('.')
        || stem.contains([':', '/', '\\'])
        || stem.chars().any(char::is_control)
    {
        return Err(KtexError::Malformed("unsafe sprite name".into()));
    }
    Ok(())
}

struct ExtractionBudget {
    xml: u64,
    bytes: u64,
    elements: u64,
    pixels: u64,
    crop_pixels: u64,
    sprites: u64,
    dir_entries: usize,
}

impl Default for ExtractionBudget {
    fn default() -> Self {
        Self {
            xml: 64,
            bytes: 256 * 1024 * 1024,
            elements: 16_384,
            pixels: 128 * 1024 * 1024,
            crop_pixels: 128 * 1024 * 1024,
            sprites: 12_000,
            dir_entries: MAX_DIR_ENTRIES,
        }
    }
}

fn charge(remaining: &mut u64, count: u64, kind: &str) -> Result<(), KtexError> {
    *remaining = remaining
        .checked_sub(count)
        .ok_or_else(|| KtexError::Malformed(format!("extraction {kind} budget exceeded")))?;
    Ok(())
}

impl ExtractionBudget {
    fn read(&mut self, reader: impl Read) -> Result<Vec<u8>, KtexError> {
        let mut buf = Vec::new();
        reader
            .take(self.bytes.min(MAX_ZIP_ENTRY_BYTES) + 1)
            .read_to_end(&mut buf)?;
        if buf.len() as u64 > MAX_ZIP_ENTRY_BYTES {
            return Err(KtexError::Malformed("entry exceeds 64 MiB".into()));
        }
        charge(&mut self.bytes, buf.len() as u64, "bytes")?;
        Ok(buf)
    }

    fn loose(&mut self, path: &Path) -> Result<Vec<u8>, KtexError> {
        let meta = path.symlink_metadata()?;
        if !meta.is_file() || meta.len() > MAX_ZIP_ENTRY_BYTES || meta.len() > self.bytes {
            return Err(KtexError::Malformed(format!(
                "unsafe or oversized input: {}",
                path.display()
            )));
        }
        self.read(File::open(path)?)
    }

    fn pixels(&mut self, mip: KtexMipHeader) -> Result<(), KtexError> {
        charge(
            &mut self.pixels,
            u64::from(mip.width) * u64::from(mip.height),
            "pixels",
        )
    }
}

pub const KTEX_MAGIC: [u8; 4] = *b"KTEX";
/// Maximum supported single texture dimension (DST atlases are 2048x2048; 8192 caps worst-case RGBA at 256 MiB).
pub const MAX_KTEX_DIM: usize = 8192;
/// Maximum supported pixel count per decoded mip (`8192 * 8192`).
pub const MAX_KTEX_PIXELS: usize = MAX_KTEX_DIM * MAX_KTEX_DIM;
/// Maximum single uncompressed entry size read from DST's `images.zip` bundle (64 MiB).
const MAX_ZIP_ENTRY_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Debug, Error)]
pub enum KtexError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("PNG encode error: {0}")]
    Png(#[from] png::EncodingError),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid KTEX magic")]
    InvalidMagic,
    #[error("unsupported KTEX pixel format {0}")]
    UnsupportedPixelFormat(u8),
    #[error("malformed KTEX file: {0}")]
    Malformed(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KtexPixelFormat {
    Dxt1 = 0,
    Dxt3 = 1,
    Dxt5 = 2,
    Rgba8 = 4,
    Rgb8 = 5,
}

impl KtexPixelFormat {
    pub fn from_u8(v: u8) -> Result<Self, KtexError> {
        match v {
            0 => Ok(Self::Dxt1),
            1 => Ok(Self::Dxt3),
            2 => Ok(Self::Dxt5),
            4 => Ok(Self::Rgba8),
            5 => Ok(Self::Rgb8),
            other => Err(KtexError::UnsupportedPixelFormat(other)),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KtexMipHeader {
    pub width: u16,
    pub height: u16,
    pub pitch: u16,
    pub data_size: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KtexHeader {
    pub platform: u8,
    pub pixel_format: KtexPixelFormat,
    pub texture_type: u8,
    pub num_mips: u8,
    pub flags: u8,
    pub mips: Vec<KtexMipHeader>,
}

/// Decoded top-down RGBA8 image (already flipped from OpenGL bottom-left KTEX orientation).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbaImage {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl RgbaImage {
    pub fn crop(&self, x0: u32, y0: u32, x1: u32, y1: u32) -> Self {
        let x0 = x0.min(self.width);
        let y0 = y0.min(self.height);
        let x1 = x1.clamp(x0, self.width);
        let y1 = y1.clamp(y0, self.height);
        let w = x1 - x0;
        let h = y1 - y0;
        let mut out = vec![0u8; (w as usize) * (h as usize) * 4];
        for row in 0..h {
            let src_off = (((y0 + row) as usize) * (self.width as usize) + (x0 as usize)) * 4;
            let dst_off = ((row as usize) * (w as usize)) * 4;
            let len = (w as usize) * 4;
            out[dst_off..dst_off + len].copy_from_slice(&self.data[src_off..src_off + len]);
        }
        Self {
            width: w,
            height: h,
            data: out,
        }
    }

    pub fn write_png(&self, path: &Path) -> Result<(), KtexError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                output_dir(parent)?;
            }
        }
        atomic_write(path, |file| {
            let mut w = BufWriter::new(file);
            let mut encoder = png::Encoder::new(&mut w, self.width.max(1), self.height.max(1));
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            let mut writer = encoder.write_header()?;
            if self.width == 0 || self.height == 0 {
                writer.write_image_data(&[0, 0, 0, 0])?;
            } else {
                writer.write_image_data(&self.data)?;
            }
            writer.finish()?;
            w.flush()?;
            Ok(())
        })
    }
}

/// Parses the KTEX header and mip descriptors.
pub fn parse_ktex_header(bytes: &[u8]) -> Result<(KtexHeader, usize), KtexError> {
    if bytes.len() < 8 {
        return Err(KtexError::Malformed("file shorter than 8 bytes".to_string()));
    }
    if bytes[0..4] != KTEX_MAGIC {
        return Err(KtexError::InvalidMagic);
    }
    let mut c = Cursor::new(&bytes[4..]);
    let packed = c.read_u32::<LittleEndian>()?;
    let platform = (packed & 0xF) as u8;
    let pixel_format = KtexPixelFormat::from_u8(((packed >> 4) & 0x1F) as u8)?;
    let texture_type = ((packed >> 9) & 0xF) as u8;
    let num_mips = ((packed >> 13) & 0x1F) as u8;
    let flags = ((packed >> 18) & 0x3) as u8;

    if num_mips == 0 {
        return Err(KtexError::Malformed("num_mips is 0".to_string()));
    }
    let header_end = 8 + (num_mips as usize) * 10;
    if bytes.len() < header_end {
        return Err(KtexError::Malformed("truncated mip header table".to_string()));
    }
    let mut mips = Vec::with_capacity(num_mips as usize);
    for _ in 0..num_mips {
        let width = c.read_u16::<LittleEndian>()?;
        let height = c.read_u16::<LittleEndian>()?;
        let pitch = c.read_u16::<LittleEndian>()?;
        let data_size = c.read_u32::<LittleEndian>()?;
        mips.push(KtexMipHeader {
            width,
            height,
            pitch,
            data_size,
        });
    }
    Ok((
        KtexHeader {
            platform,
            pixel_format,
            texture_type,
            num_mips,
            flags,
            mips,
        },
        header_end,
    ))
}

#[inline]
fn decode_rgb565(c: u16) -> [u8; 3] {
    let r5 = ((c >> 11) & 0x1F) as u8;
    let g6 = ((c >> 5) & 0x3F) as u8;
    let b5 = (c & 0x1F) as u8;
    [
        (r5 << 3) | (r5 >> 2),
        (g6 << 2) | (g6 >> 4),
        (b5 << 3) | (b5 >> 2),
    ]
}

/// Decodes a single 4x4 BC1/DXT1 8-byte color block into 16 RGBA pixels.
/// When `four_color_only` is true (BC2/BC3), always uses 4-color interpolation regardless of `c0 <= c1`.
pub fn decode_bc1_block(block: &[u8; 8], four_color_only: bool) -> [[u8; 4]; 16] {
    let c0 = u16::from_le_bytes([block[0], block[1]]);
    let c1 = u16::from_le_bytes([block[2], block[3]]);
    let rgb0 = decode_rgb565(c0);
    let rgb1 = decode_rgb565(c1);

    let mut palette = [[0u8; 4]; 4];
    palette[0] = [rgb0[0], rgb0[1], rgb0[2], 255];
    palette[1] = [rgb1[0], rgb1[1], rgb1[2], 255];

    if four_color_only || c0 > c1 {
        palette[2] = [
            ((2 * (rgb0[0] as u16) + (rgb1[0] as u16) + 1) / 3) as u8,
            ((2 * (rgb0[1] as u16) + (rgb1[1] as u16) + 1) / 3) as u8,
            ((2 * (rgb0[2] as u16) + (rgb1[2] as u16) + 1) / 3) as u8,
            255,
        ];
        palette[3] = [
            (((rgb0[0] as u16) + 2 * (rgb1[0] as u16) + 1) / 3) as u8,
            (((rgb0[1] as u16) + 2 * (rgb1[1] as u16) + 1) / 3) as u8,
            (((rgb0[2] as u16) + 2 * (rgb1[2] as u16) + 1) / 3) as u8,
            255,
        ];
    } else {
        palette[2] = [
            (((rgb0[0] as u16) + (rgb1[0] as u16)) / 2) as u8,
            (((rgb0[1] as u16) + (rgb1[1] as u16)) / 2) as u8,
            (((rgb0[2] as u16) + (rgb1[2] as u16)) / 2) as u8,
            255,
        ];
        palette[3] = [0, 0, 0, 0];
    }

    let indices = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
    let mut out = [[0u8; 4]; 16];
    for (i, px) in out.iter_mut().enumerate() {
        let idx = ((indices >> (2 * i)) & 0x3) as usize;
        *px = palette[idx];
    }
    out
}

/// Decodes a single 4x4 BC3/DXT5 16-byte block into 16 RGBA pixels.
pub fn decode_bc3_block(block: &[u8; 16]) -> [[u8; 4]; 16] {
    let a0 = block[0] as u16;
    let a1 = block[1] as u16;
    let mut alphas = [0u8; 8];
    alphas[0] = a0 as u8;
    alphas[1] = a1 as u8;
    if a0 > a1 {
        alphas[2] = ((6 * a0 + a1 + 3) / 7) as u8;
        alphas[3] = ((5 * a0 + 2 * a1 + 3) / 7) as u8;
        alphas[4] = ((4 * a0 + 3 * a1 + 3) / 7) as u8;
        alphas[5] = ((3 * a0 + 4 * a1 + 3) / 7) as u8;
        alphas[6] = ((2 * a0 + 5 * a1 + 3) / 7) as u8;
        alphas[7] = ((a0 + 6 * a1 + 3) / 7) as u8;
    } else {
        alphas[2] = ((4 * a0 + a1 + 2) / 5) as u8;
        alphas[3] = ((3 * a0 + 2 * a1 + 2) / 5) as u8;
        alphas[4] = ((2 * a0 + 3 * a1 + 2) / 5) as u8;
        alphas[5] = ((a0 + 4 * a1 + 2) / 5) as u8;
        alphas[6] = 0;
        alphas[7] = 255;
    }

    let alpha_bits: u64 = (block[2] as u64)
        | ((block[3] as u64) << 8)
        | ((block[4] as u64) << 16)
        | ((block[5] as u64) << 24)
        | ((block[6] as u64) << 32)
        | ((block[7] as u64) << 40);

    let color_block: [u8; 8] = block[8..16].try_into().unwrap();
    let mut pixels = decode_bc1_block(&color_block, true);
    for (i, px) in pixels.iter_mut().enumerate() {
        let ai = ((alpha_bits >> (3 * i)) & 0x7) as usize;
        px[3] = alphas[ai];
    }
    pixels
}

/// Decodes a single 4x4 BC2/DXT3 16-byte block into 16 RGBA pixels.
pub fn decode_bc2_block(block: &[u8; 16]) -> [[u8; 4]; 16] {
    let color_block: [u8; 8] = block[8..16].try_into().unwrap();
    let mut pixels = decode_bc1_block(&color_block, true);
    for i in 0..16 {
        let byte = block[i / 2];
        let nibble = if i % 2 == 0 { byte & 0x0F } else { byte >> 4 };
        pixels[i][3] = (nibble << 4) | nibble;
    }
    pixels
}

/// Decodes a full KTEX buffer at `mip_index` (0 = full resolution) into a top-down [`RgbaImage`].
pub fn decode_ktex(bytes: &[u8], mip_index: usize) -> Result<RgbaImage, KtexError> {
    let (hdr, mut offset) = parse_ktex_header(bytes)?;
    if mip_index >= hdr.mips.len() {
        return Err(KtexError::Malformed(format!(
            "mip_index {mip_index} out of range (num_mips={})",
            hdr.mips.len()
        )));
    }
    for m in &hdr.mips[..mip_index] {
        offset = offset
            .checked_add(m.data_size as usize)
            .ok_or_else(|| KtexError::Malformed("mip offset overflow".to_string()))?;
    }
    let mip = hdr.mips[mip_index];
    let end = offset
        .checked_add(mip.data_size as usize)
        .ok_or_else(|| KtexError::Malformed("mip data end overflow".to_string()))?;
    if end > bytes.len() {
        return Err(KtexError::Malformed(format!(
            "mip {mip_index} payload [{offset}..{end}] exceeds file size {}",
            bytes.len()
        )));
    }
    let payload = &bytes[offset..end];
    let w = mip.width as usize;
    let h = mip.height as usize;
    if w == 0 || h == 0 {
        return Err(KtexError::Malformed("zero-sized mip".to_string()));
    }
    if w > MAX_KTEX_DIM || h > MAX_KTEX_DIM {
        return Err(KtexError::Malformed(format!(
            "mip dimensions {w}x{h} exceed max supported dimension {MAX_KTEX_DIM}"
        )));
    }
    let pixel_count = w
        .checked_mul(h)
        .ok_or_else(|| KtexError::Malformed("mip pixel count overflow".to_string()))?;
    if pixel_count > MAX_KTEX_PIXELS {
        return Err(KtexError::Malformed(format!(
            "mip pixel count {pixel_count} exceeds budget {MAX_KTEX_PIXELS}"
        )));
    }
    let rgba_len = pixel_count
        .checked_mul(4)
        .ok_or_else(|| KtexError::Malformed("RGBA buffer size overflow".to_string()))?;

    // Validate compressed / raw payload sufficiency BEFORE allocating the RGBA output buffer!
    let needed_payload = match hdr.pixel_format {
        KtexPixelFormat::Dxt1 | KtexPixelFormat::Dxt3 | KtexPixelFormat::Dxt5 => {
            let block_bytes = match hdr.pixel_format {
                KtexPixelFormat::Dxt1 => 8usize,
                _ => 16usize,
            };
            let bw = w.div_ceil(4);
            let bh = h.div_ceil(4);
            bw.checked_mul(bh)
                .and_then(|n| n.checked_mul(block_bytes))
                .ok_or_else(|| KtexError::Malformed("block payload size overflow".to_string()))?
        }
        KtexPixelFormat::Rgba8 => rgba_len,
        KtexPixelFormat::Rgb8 => pixel_count
            .checked_mul(3)
            .ok_or_else(|| KtexError::Malformed("RGB8 payload size overflow".to_string()))?,
    };
    if payload.len() < needed_payload {
        return Err(KtexError::Malformed(format!(
            "payload too small for {w}x{h} {:?}: need {needed_payload} bytes, have {}",
            hdr.pixel_format,
            payload.len()
        )));
    }

    let mut rgba = Vec::new();
    rgba.try_reserve_exact(rgba_len)
        .map_err(|_| KtexError::Malformed(format!("RGBA allocation failed for {rgba_len} bytes")))?;
    rgba.resize(rgba_len, 0);
    let flip_y = |sy: usize| h - 1 - sy;

    match hdr.pixel_format {
        KtexPixelFormat::Dxt1 | KtexPixelFormat::Dxt3 | KtexPixelFormat::Dxt5 => {
            let block_bytes = match hdr.pixel_format {
                KtexPixelFormat::Dxt1 => 8usize,
                _ => 16usize,
            };
            let bw = w.div_ceil(4);
            let bh = h.div_ceil(4);
            for by in 0..bh {
                for bx in 0..bw {
                    let b_off = (by * bw + bx) * block_bytes;
                    let pixels = match hdr.pixel_format {
                        KtexPixelFormat::Dxt1 => {
                            let blk: [u8; 8] = payload[b_off..b_off + 8].try_into().unwrap();
                            decode_bc1_block(&blk, false)
                        }
                        KtexPixelFormat::Dxt3 => {
                            let blk: [u8; 16] = payload[b_off..b_off + 16].try_into().unwrap();
                            decode_bc2_block(&blk)
                        }
                        KtexPixelFormat::Dxt5 => {
                            let blk: [u8; 16] = payload[b_off..b_off + 16].try_into().unwrap();
                            decode_bc3_block(&blk)
                        }
                        _ => unreachable!(),
                    };
                    for py in 0..4 {
                        let sy = by * 4 + py;
                        if sy >= h {
                            continue;
                        }
                        let dy = flip_y(sy);
                        for px in 0..4 {
                            let sx = bx * 4 + px;
                            if sx >= w {
                                continue;
                            }
                            let dst = (dy * w + sx) * 4;
                            rgba[dst..dst + 4].copy_from_slice(&pixels[py * 4 + px]);
                        }
                    }
                }
            }
        }
        KtexPixelFormat::Rgba8 => {
            if payload.len() < w * h * 4 {
                return Err(KtexError::Malformed("RGBA8 payload truncated".to_string()));
            }
            for sy in 0..h {
                let dy = flip_y(sy);
                let src = sy * w * 4;
                let dst = dy * w * 4;
                rgba[dst..dst + w * 4].copy_from_slice(&payload[src..src + w * 4]);
            }
        }
        KtexPixelFormat::Rgb8 => {
            if payload.len() < w * h * 3 {
                return Err(KtexError::Malformed("RGB8 payload truncated".to_string()));
            }
            for sy in 0..h {
                let dy = flip_y(sy);
                for sx in 0..w {
                    let src = (sy * w + sx) * 3;
                    let dst = (dy * w + sx) * 4;
                    rgba[dst] = payload[src];
                    rgba[dst + 1] = payload[src + 1];
                    rgba[dst + 2] = payload[src + 2];
                    rgba[dst + 3] = 255;
                }
            }
        }
    }

    Ok(RgbaImage {
        width: w as u32,
        height: h as u32,
        data: rgba,
    })
}

/// Parsed Klei XML atlas element with OpenGL bottom-left normalized UVs.
#[derive(Clone, Debug, PartialEq)]
pub struct AtlasElement {
    pub name: String,
    pub u1: f32,
    pub u2: f32,
    pub v1: f32,
    pub v2: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AtlasXml {
    pub texture_filename: String,
    pub elements: Vec<AtlasElement>,
}

fn extract_xml_attr(tag: &str, attr: &str) -> Option<String> {
    // Matches `attr="value"` or `attr='value'`.
    let bytes = tag.as_bytes();
    let needle = attr.as_bytes();
    let mut i = 0;
    while i + needle.len() + 2 < bytes.len() {
        if bytes[i..].starts_with(needle) {
            let prev_ok = i == 0
                || bytes[i - 1].is_ascii_whitespace()
                || bytes[i - 1] == b'<';
            let mut j = i + needle.len();
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if prev_ok && j < bytes.len() && bytes[j] == b'=' {
                j += 1;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && (bytes[j] == b'"' || bytes[j] == b'\'') {
                    let quote = bytes[j];
                    let start = j + 1;
                    if let Some(rel_end) = bytes[start..].iter().position(|&b| b == quote) {
                        return Some(tag[start..start + rel_end].to_string());
                    }
                }
            }
        }
        i += 1;
    }
    None
}

/// Minimal zero-dependency parser for Klei `<Atlas>` XML files.
pub fn parse_atlas_xml(xml: &str) -> Result<AtlasXml, KtexError> {
    parse_atlas(xml, &mut ExtractionBudget::default())
}

fn parse_atlas(xml: &str, budget: &mut ExtractionBudget) -> Result<AtlasXml, KtexError> {
    let mut texture_filename = String::new();
    let mut elements = Vec::new();

    let mut rest = xml;
    while let Some(open) = rest.find('<') {
        let after = &rest[open + 1..];
        let Some(close) = after.find('>') else {
            break;
        };
        let tag = after[..close].trim();
        if tag.starts_with("Texture") {
            if let Some(f) = extract_xml_attr(tag, "filename") {
                texture_filename = f;
            }
        } else if tag.starts_with("Element") && !tag.starts_with("Elements") {
            charge(&mut budget.elements, 1, "elements")?;
            if let (Some(name), Some(u1), Some(u2), Some(v1), Some(v2)) = (
                extract_xml_attr(tag, "name"),
                extract_xml_attr(tag, "u1").and_then(|s| s.parse::<f32>().ok()),
                extract_xml_attr(tag, "u2").and_then(|s| s.parse::<f32>().ok()),
                extract_xml_attr(tag, "v1").and_then(|s| s.parse::<f32>().ok()),
                extract_xml_attr(tag, "v2").and_then(|s| s.parse::<f32>().ok()),
            ) {
                elements.push(AtlasElement {
                    name,
                    u1,
                    u2,
                    v1,
                    v2,
                });
            }
        }
        rest = &after[close + 1..];
    }

    if texture_filename.is_empty() {
        return Err(KtexError::Malformed(
            "XML atlas missing <Texture filename=\"...\" />".to_string(),
        ));
    }
    Ok(AtlasXml {
        texture_filename,
        elements,
    })
}

/// Extracts all sub-sprites in an atlas XML + decoded texture image into `out_subdir`,
/// returning a map of logical sprite name -> relative asset path.
/// Removes the fixed dark wood frame and uniform warm parchment backdrop from Klei's
/// `scrapbook_icons*.tex` portrait cards while preserving thick black ink outlines and mob art.
/// Non-card sprites (avatars, inventory cutouts, minimap icons, synthetic fixtures) are untouched.
/// Returns `true` when a framed parchment card was detected and stripped.
pub(crate) fn strip_scrapbook_card_bg(img: &mut RgbaImage) -> bool {
    let w = img.width as usize;
    let h = img.height as usize;
    if w < 32 || h < 32 {
        return false;
    }
    let px = |data: &[u8], x: usize, y: usize| -> [u8; 4] {
        let i = (y * w + x) * 4;
        [data[i], data[i + 1], data[i + 2], data[i + 3]]
    };
    let border = ((w.min(h) * 9) / 100).max(5).min(w / 4).min(h / 4);
    let border_b = (border + 2).min(h / 4);
    let is_parchment = |p: [u8; 4]| -> bool {
        if p[3] < 160 {
            return false;
        }
        let (r, g, b) = (p[0] as i32, p[1] as i32, p[2] as i32);
        let lum = (r * 3 + g * 6 + b) / 10;
        r >= 125 && g >= 92 && b >= 52 && r >= g && g >= b && (r - b) >= 14 && (r - b) <= 105 && lum >= 105
    };

    // Confirm this sprite actually carries a framed parchment card before modifying pixels.
    let probe_pts = [
        (border + 1, border + 1),
        (w - 2 - border, border + 1),
        (border + 1, h - 2 - border_b),
        (w - 2 - border, h - 2 - border_b),
    ];
    let card_corners = probe_pts
        .iter()
        .filter(|&&(x, y)| is_parchment(px(&img.data, x, y)))
        .count();
    if card_corners < 2 || px(&img.data, 1, 1)[3] < 200 {
        return false;
    }

    // 1. Clear the outer square wooden card frame (including the bottom hairline).
    let mut visited = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            if x < border || x >= w - border || y < border || y >= h - border_b {
                let idx = y * w + x;
                visited[idx] = true;
                img.data[idx * 4 + 3] = 0;
            }
        }
    }

    // 2. Flood-fill parchment background inward from the inner border ring, stopping at ink lines.
    let mut queue = std::collections::VecDeque::new();
    for x in border..(w - border) {
        for y in [border, h - 1 - border_b] {
            let idx = y * w + x;
            if !visited[idx] && is_parchment(px(&img.data, x, y)) {
                visited[idx] = true;
                queue.push_back((x, y));
            }
        }
    }
    for y in border..(h - border_b) {
        for x in [border, w - 1 - border] {
            let idx = y * w + x;
            if !visited[idx] && is_parchment(px(&img.data, x, y)) {
                visited[idx] = true;
                queue.push_back((x, y));
            }
        }
    }

    while let Some((x, y)) = queue.pop_front() {
        img.data[(y * w + x) * 4 + 3] = 0;
        for (nx, ny) in [
            (x.wrapping_sub(1), y),
            (x + 1, y),
            (x, y.wrapping_sub(1)),
            (x, y + 1),
        ] {
            if nx < border || nx >= w - border || ny < border || ny >= h - border_b {
                continue;
            }
            let nidx = ny * w + nx;
            if !visited[nidx] && is_parchment(px(&img.data, nx, ny)) {
                visited[nidx] = true;
                queue.push_back((nx, ny));
            }
        }
    }

    // 3. Soften 1px warm parchment anti-alias fringe bordering cleared pixels without touching ink.
    let mut fringe = Vec::new();
    for y in border..(h - border_b) {
        for x in border..(w - border) {
            let idx = y * w + x;
            if visited[idx] {
                continue;
            }
            let p = px(&img.data, x, y);
            let (r, g, b) = (p[0] as i32, p[1] as i32, p[2] as i32);
            let warm_edge = p[3] > 0 && r >= 95 && g >= 70 && b >= 40 && r >= g && g >= b && (r - b) >= 12;
            if warm_edge
                && [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)]
                    .iter()
                    .any(|&(nx, ny)| visited[ny * w + nx])
            {
                fringe.push(idx);
            }
        }
    }
    for idx in fringe {
        img.data[idx * 4 + 3] /= 3;
    }
    true
}

/// Re-crops `img` tightly to its opaque alpha bounding box (`alpha >= min_alpha`) with `pad`
/// transparent pixels on each side (clamped to image bounds). Skips cropping when empty.
pub(crate) fn crop_to_opaque_bounds(img: &mut RgbaImage, min_alpha: u8, pad: usize) {
    let w = img.width as usize;
    let h = img.height as usize;
    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0usize;
    let mut max_y = 0usize;
    let mut any_opaque = false;
    for y in 0..h {
        let row_off = y * w;
        for x in 0..w {
            if img.data[(row_off + x) * 4 + 3] >= min_alpha {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
                any_opaque = true;
            }
        }
    }
    if any_opaque {
        let x0 = min_x.saturating_sub(pad) as u32;
        let y0 = min_y.saturating_sub(pad) as u32;
        let x1 = (max_x + 1 + pad).min(w) as u32;
        let y1 = (max_y + 1 + pad).min(h) as u32;
        *img = img.crop(x0, y0, x1, y1);
    }
}

pub fn extract_atlas_sprites(
    img: &RgbaImage,
    atlas: &AtlasXml,
    out_root: &Path,
    subdir: &str,
) -> Result<BTreeMap<String, String>, KtexError> {
    extract_sprites(
        img,
        atlas,
        out_root,
        subdir,
        false,
        &mut ExtractionBudget::default(),
    )
}

fn extract_sprites(
    img: &RgbaImage,
    atlas: &AtlasXml,
    out_root: &Path,
    subdir: &str,
    strip_card_bg: bool,
    budget: &mut ExtractionBudget,
) -> Result<BTreeMap<String, String>, KtexError> {
    validate_stem(subdir)?;
    output_dir(out_root)?;
    let dir = out_root.join(subdir);
    output_dir(&dir)?;
    let mut map = BTreeMap::new();
    let wf = img.width as f32;
    let hf = img.height as f32;

    for el in &atlas.elements {
        // OpenGL bottom-left UV origin -> top-down PNG coordinates: y = (1 - v) * H.
        let x0 = (el.u1.clamp(0.0, 1.0) * wf).round() as u32;
        let x1 = (el.u2.clamp(0.0, 1.0) * wf).round() as u32;
        let y0 = ((1.0 - el.v2.clamp(0.0, 1.0)) * hf).round() as u32;
        let y1 = ((1.0 - el.v1.clamp(0.0, 1.0)) * hf).round() as u32;
        if x1 <= x0 || y1 <= y0 {
            continue;
        }
        let stem = el
            .name
            .trim_end_matches(".tex")
            .trim_end_matches(".png")
            .replace(['/', '\\', ' '], "_");
        validate_stem(&stem)?;
        let crop_w = u64::from(x1 - x0);
        let crop_h = u64::from(y1 - y0);
        let crop_area = crop_w
            .checked_mul(crop_h)
            .ok_or_else(|| KtexError::Malformed("sprite crop pixel overflow".into()))?;
        charge(&mut budget.crop_pixels, crop_area, "cropped pixels")?;
        charge(&mut budget.sprites, 1, "sprites")?;
        let filename = format!("{stem}.png");
        let mut sprite = img.crop(x0, y0, x1, y1);
        if strip_card_bg && strip_scrapbook_card_bg(&mut sprite) {
            crop_to_opaque_bounds(&mut sprite, 12, 2);
        }
        sprite.write_png(&dir.join(&filename))?;
        map.insert(stem, format!("{subdir}/{filename}"));
    }
    Ok(map)
}

/// Asset manifest written to `<out>/manifest.json` and served at `/api/assets/manifest`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct AssetManifest {
    pub available: bool,
    #[serde(default)]
    pub tiles: BTreeMap<String, String>,
    #[serde(default)]
    pub entities: BTreeMap<String, String>,
    #[serde(default)]
    pub minimap: BTreeMap<String, String>,
    #[serde(default)]
    pub inventory: BTreeMap<String, String>,
    #[serde(default)]
    pub objects: BTreeMap<String, String>,
}

impl AssetManifest {
    pub fn has_assets(&self) -> bool {
        [&self.tiles, &self.entities, &self.minimap, &self.inventory, &self.objects]
            .iter()
            .any(|m| !m.is_empty())
    }
}

fn read_zip_entry_bounded(
    archive: &mut ZipArchive<File>,
    entry_name: &str,
    budget: &mut ExtractionBudget,
) -> Result<Option<Vec<u8>>, KtexError> {
    if entry_name.starts_with('/') || entry_name.contains("..") || entry_name.contains('\\') {
        return Err(KtexError::Malformed(format!(
            "unsafe zip atlas path: {entry_name}"
        )));
    }
    let Ok(entry) = archive.by_name(entry_name) else {
        return Ok(None);
    };
    if entry.size() > MAX_ZIP_ENTRY_BYTES {
        return Err(KtexError::Malformed(format!(
            "zip entry {entry_name} exceeds {} bytes",
            MAX_ZIP_ENTRY_BYTES
        )));
    }
    budget.read(entry).map(Some)
}

fn extract_atlas_group_from_zip(
    zip_path: &Path,
    xml_prefix: &str,
    out_root: &Path,
    subdir: &str,
    mip_level: usize,
    strip_card_bg: bool,
    budget: &mut ExtractionBudget,
) -> Result<BTreeMap<String, String>, KtexError> {
    let mut combined = BTreeMap::new();
    if !zip_path.is_file() {
        return Ok(combined);
    }
    let file = File::open(zip_path)?;
    let mut archive = ZipArchive::new(file)
        .map_err(|e| KtexError::Malformed(format!("cannot open {}: {e}", zip_path.display())))?;
    let mut xml_entries: Vec<String> = (0..archive.len())
        .filter_map(|i| {
            let name = archive.by_index(i).ok()?.name().to_string();
            if name.ends_with(".xml") && name.starts_with(xml_prefix) {
                Some(name)
            } else {
                None
            }
        })
        .take(budget.xml as usize + 1)
        .collect();
    xml_entries.sort();

    for xml_name in xml_entries {
        charge(&mut budget.xml, 1, "XML")?;
        let Some(xml_bytes) = read_zip_entry_bounded(&mut archive, &xml_name, budget)? else {
            continue;
        };
        let Ok(xml_text) = std::str::from_utf8(&xml_bytes) else {
            continue;
        };
        let atlas = parse_atlas(xml_text, budget)?;
        let parent = xml_name.rsplit_once('/').map(|(p, _)| p).unwrap_or("");
        let tex_entry = if atlas.texture_filename.contains('/') || parent.is_empty() {
            atlas.texture_filename.clone()
        } else {
            format!("{parent}/{}", atlas.texture_filename)
        };
        let Some(tex_bytes) = read_zip_entry_bounded(&mut archive, &tex_entry, budget)? else {
            continue;
        };
        let Ok((hdr, _)) = parse_ktex_header(&tex_bytes) else {
            continue;
        };
        let chosen_mip = mip_level.min(hdr.mips.len().saturating_sub(1));
        budget.pixels(hdr.mips[chosen_mip])?;
        if let Ok(img) = decode_ktex(&tex_bytes, chosen_mip) {
            let extracted =
                extract_sprites(&img, &atlas, out_root, subdir, strip_card_bg, budget)?;
            combined.extend(extracted);
        }
    }
    Ok(combined)
}

/// Official DST pre-colored seamless turf textures (`levels/textures/*.tex`) mapped to canonical
/// tile keys used by `dst-viewer`. These replace grayscale marching-squares edge masks in
/// `levels/tiles/*.tex`.
const COLORED_TURF_TEXTURES: &[(&str, &[&str])] = &[
    ("mini_grass_noise.tex", &["grass"]),
    ("mini_grass2_noise.tex", &["savanna"]),
    ("mini_forest_noise.tex", &["forest"]),
    ("mini_marsh_noise.tex", &["marsh"]),
    ("mini_rocky_noise.tex", &["rocky"]),
    ("mini_dirt_noise.tex", &["dirt"]),
    ("mini_cobblestone_noise.tex", &["road", "cobblestone"]),
    ("mini_carpet_noise.tex", &["carpet"]),
    ("mini_checker_noise.tex", &["checker"]),
    ("mini_woodfloor_noise.tex", &["woodfloor"]),
    ("mini_cave_noise.tex", &["cave"]),
    ("mini_fungus_noise.tex", &["fungus"]),
    ("mini_fungus_red_noise.tex", &["fungusred"]),
    ("mini_fungus_green_noise.tex", &["fungusgreen"]),
    ("mini_sinkhole_noise.tex", &["sinkhole"]),
    ("mini_rock_noise.tex", &["underrock"]),
    ("mini_mud_noise.tex", &["mud"]),
    ("mini_ruinsbrick_noise.tex", &["brick", "brick_glow"]),
    ("mini_ruinstile_noise.tex", &["tiles", "tiles_glow"]),
    ("mini_ruinstrim_noise.tex", &["trim", "trim_glow"]),
    ("mini_deciduous_noise.tex", &["deciduous"]),
    ("mini_desert_dirt_noise.tex", &["desert_dirt"]),
    ("mini_meteor.tex", &["meteor"]),
    ("mini_pebblebeach.tex", &["pebblebeach"]),
    ("mini_shellbeach.tex", &["shellbeach"]),
    ("Ground_noise_archive_mini.tex", &["archive"]),
    ("Ground_noise_moon_fungus_mini.tex", &["fungusmoon"]),
    ("mini_dragonfly_noise.tex", &["scale"]),
    ("mini_dock_noise.tex", &["dock"]),
    ("mini_oceanice_noise.tex", &["ocean_ice"]),
    (
        "mini_water_shallow.tex",
        &["ocean_coastal", "ocean_coastal_shore"],
    ),
    ("mini_water_coral.tex", &["ocean_swell"]),
    ("ocean_noise.tex", &["ocean_rough"]),
];

fn resolve_dst_data_dir(dst_dir: &Path) -> PathBuf {
    let direct_tiles = dst_dir.join("levels").join("tiles");
    if direct_tiles.is_dir() {
        return dst_dir.to_path_buf();
    }
    let nested_data = dst_dir.join("data");
    if nested_data.join("levels").join("tiles").is_dir() {
        return nested_data;
    }
    let mac_contents = dst_dir.join("Contents").join("data");
    if mac_contents.join("levels").join("tiles").is_dir() {
        return mac_contents;
    }
    dst_dir.to_path_buf()
}

/// Maximum directory entries examined when scanning a loose asset directory.
const MAX_DIR_ENTRIES: usize = 16_384;

fn collect_dir_candidates(
    dir: &Path,
    max_entries: usize,
    max_matches: usize,
    kind: &str,
    matches: impl Fn(&Path) -> bool,
) -> Result<Vec<PathBuf>, KtexError> {
    let mut out = Vec::new();
    let mut seen = 0usize;
    for entry in fs::read_dir(dir)? {
        seen += 1;
        if seen > max_entries {
            return Err(KtexError::Malformed(format!(
                "{kind} directory entry budget exceeded"
            )));
        }
        let path = entry?.path();
        if matches(&path) {
            if out.len() >= max_matches {
                return Err(KtexError::Malformed(format!(
                    "extraction {kind} budget exceeded"
                )));
            }
            out.push(path);
        }
    }
    out.sort();
    Ok(out)
}

fn extract_atlas_group(
    src_dir: &Path,
    xml_prefix: &str,
    out_root: &Path,
    subdir: &str,
    mip_level: usize,
    strip_card_bg: bool,
    budget: &mut ExtractionBudget,
) -> Result<BTreeMap<String, String>, KtexError> {
    let mut combined = BTreeMap::new();
    if !src_dir.is_dir() {
        return Ok(combined);
    }
    let entries = collect_dir_candidates(
        src_dir,
        budget.dir_entries,
        budget.xml as usize,
        "XML",
        |p| {
            p.extension().and_then(|e| e.to_str()) == Some("xml")
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with(xml_prefix))
        },
    )?;

    let root = src_dir.canonicalize()?;
    for xml_path in entries {
        charge(&mut budget.xml, 1, "XML")?;
        let xml = budget.loose(&xml_path)?;
        let atlas = parse_atlas(
            std::str::from_utf8(&xml)
                .map_err(|_| KtexError::Malformed("invalid atlas UTF-8".into()))?,
            budget,
        )?;
        validate_stem(&atlas.texture_filename)?;
        let tex_path = src_dir.join(&atlas.texture_filename);
        reject_link(&tex_path)?;
        if tex_path.canonicalize()?.parent() != Some(&root) {
            return Err(KtexError::Malformed(
                "texture outside atlas directory".into(),
            ));
        }
        let tex_bytes = budget.loose(&tex_path)?;
        let (hdr, _) = parse_ktex_header(&tex_bytes)?;
        let chosen_mip = mip_level.min(hdr.mips.len().saturating_sub(1));
        budget.pixels(hdr.mips[chosen_mip])?;
        let img = decode_ktex(&tex_bytes, chosen_mip)?;
        let extracted = extract_sprites(&img, &atlas, out_root, subdir, strip_card_bg, budget)?;
        combined.extend(extracted);
    }
    Ok(combined)
}

/// Extracts ground tiles, minimap icons, and inventory icons from a local DST installation
/// strictly into `out_dir` (e.g. `.local/textures/`). Never modifies the source directory.
pub fn extract_dst_assets(dst_dir: &Path, out_dir: &Path) -> Result<AssetManifest, KtexError> {
    extract_dst_assets_with_limits(dst_dir, out_dir, ExtractionBudget::default())
}

#[cfg(test)]
pub(crate) fn extract_dst_assets_with_tile_limits(
    dst_dir: &Path,
    out_dir: &Path,
    max_sprites: u64,
    max_dir_entries: usize,
) -> Result<AssetManifest, KtexError> {
    let budget = ExtractionBudget {
        sprites: max_sprites,
        dir_entries: max_dir_entries,
        ..Default::default()
    };
    extract_dst_assets_with_limits(dst_dir, out_dir, budget)
}

fn extract_dst_assets_with_limits(
    dst_dir: &Path,
    out_dir: &Path,
    mut budget: ExtractionBudget,
) -> Result<AssetManifest, KtexError> {
    let data_dir = resolve_dst_data_dir(dst_dir);
    if !["levels/tiles", "levels/textures", "minimap", "images", "anim"]
        .iter()
        .any(|d| data_dir.join(d).is_dir())
        && !data_dir.join("databundles/images.zip").is_file()
    {
        return Err(KtexError::Malformed(
            "expected DST asset directories".into(),
        ));
    }
    let mut manifest = AssetManifest::default();
    output_dir(out_dir)?;
    for name in ["tiles", "minimap", "inventory", "entities", "objects", "manifest.json"] {
        reject_link(&out_dir.join(name))?;
    }

    // 1a. Ground tiles (`levels/tiles/*.tex` fallback — edge masks + web).
    let out_tiles = out_dir.join("tiles");
    let tiles_dir = data_dir.join("levels").join("tiles");
    if tiles_dir.is_dir() {
        output_dir(&out_tiles)?;
        let tex_paths = collect_dir_candidates(
            &tiles_dir,
            budget.dir_entries,
            budget.sprites as usize,
            "tiles",
            |p| p.extension().and_then(|e| e.to_str()) == Some("tex"),
        )?;

        for tex_path in tex_paths {
            let Some(stem) = tex_path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            validate_stem(stem)?;
            let bytes = budget.loose(&tex_path)?;
            let Ok((hdr, _)) = parse_ktex_header(&bytes) else {
                continue;
            };
            let mip = if hdr.mips.len() > 2 && hdr.mips[0].width >= 512 {
                2
            } else {
                0
            };
            budget.pixels(hdr.mips[mip])?;
            if let Ok(img) = decode_ktex(&bytes, mip) {
                charge(&mut budget.sprites, 1, "sprites")?;
                let filename = format!("{stem}.png");
                img.write_png(&out_tiles.join(&filename))?;
                manifest
                    .tiles
                    .insert(stem.to_string(), format!("tiles/{filename}"));
            }
        }
    }

    // 1b. Pre-colored seamless ground turf textures (`levels/textures/*.tex`) override edge masks.
    let textures_dir = data_dir.join("levels").join("textures");
    if textures_dir.is_dir() {
        output_dir(&out_tiles)?;
        for &(src_name, canonical_keys) in COLORED_TURF_TEXTURES {
            let tex_path = textures_dir.join(src_name);
            if !tex_path.is_file() {
                continue;
            }
            let bytes = budget.loose(&tex_path)?;
            let Ok((hdr, _)) = parse_ktex_header(&bytes) else {
                continue;
            };
            let mip = if hdr.mips.len() > 1 && hdr.mips[0].width >= 512 {
                1
            } else {
                0
            };
            budget.pixels(hdr.mips[mip])?;
            if let Ok(img) = decode_ktex(&bytes, mip) {
                charge(&mut budget.sprites, 1, "sprites")?;
                let primary = canonical_keys[0];
                let filename = format!("{primary}.png");
                img.write_png(&out_tiles.join(&filename))?;
                for &key in canonical_keys {
                    manifest
                        .tiles
                        .insert(key.to_string(), format!("tiles/{filename}"));
                }
            }
        }
    }

    // 2. Minimap atlas sprites (`minimap/minimap_data*.xml`).
    manifest.minimap = extract_atlas_group(
        &data_dir.join("minimap"),
        "minimap_data",
        out_dir,
        "minimap",
        0,
        false,
        &mut budget,
    )?;

    // 3. Bundled `databundles/images.zip` (inventory icons, mob/structure scrapbook icons, character avatars).
    let images_zip = data_dir.join("databundles").join("images.zip");
    if images_zip.is_file() {
        manifest.inventory.extend(extract_atlas_group_from_zip(
            &images_zip,
            "images/inventoryimages",
            out_dir,
            "inventory",
            0,
            false,
            &mut budget,
        )?);
        manifest.entities.extend(extract_atlas_group_from_zip(
            &images_zip,
            "images/scrapbook_icons",
            out_dir,
            "entities",
            0,
            true,
            &mut budget,
        )?);
        manifest.entities.extend(extract_atlas_group_from_zip(
            &images_zip,
            "images/avatars.xml",
            out_dir,
            "entities",
            0,
            false,
            &mut budget,
        )?);
    }

    // 4. Loose inventory/entity atlases in `images/` override or supplement bundled archives.
    manifest.inventory.extend(extract_atlas_group(
        &data_dir.join("images"),
        "inventoryimages",
        out_dir,
        "inventory",
        0,
        false,
        &mut budget,
    )?);
    manifest.entities.extend(extract_atlas_group(
        &data_dir.join("images"),
        "scrapbook_icons",
        out_dir,
        "entities",
        0,
        true,
        &mut budget,
    )?);

    manifest.objects = stills::extract(&data_dir, out_dir, &mut budget)?;
    manifest.available = manifest.has_assets();
    if !manifest.available {
        return Err(KtexError::Malformed("no DST assets extracted".into()));
    }
    let manifest_bytes = serde_json::to_vec_pretty(&manifest)?;
    atomic_write(&out_dir.join("manifest.json"), |file| {
        Ok(file.write_all(&manifest_bytes)?)
    })?;
    Ok(manifest)
}

/// Helper to read a little-endian KTEX buffer from a file path and decode mip 0.
pub fn decode_ktex_file(path: &Path) -> Result<RgbaImage, KtexError> {
    let mut f = File::open(path)?;
    let mut bytes = Vec::new();
    f.read_to_end(&mut bytes)?;
    decode_ktex(&bytes, 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budgets_accumulate_before_allocation() {
        let mut budget = ExtractionBudget {
            bytes: 3,
            elements: 1,
            pixels: 16,
            ..Default::default()
        };
        budget.read(&b"ab"[..]).unwrap();
        assert!(budget.read(&b"cd"[..]).is_err());
        let xml = r#"<Atlas><Texture filename="a.tex"/><Element name="x"/></Atlas>"#;
        parse_atlas(xml, &mut budget).unwrap();
        assert!(parse_atlas(xml, &mut budget).is_err());
        let mip = KtexMipHeader {
            width: 4,
            height: 4,
            pitch: 4,
            data_size: 16,
        };
        budget.pixels(mip).unwrap();
        assert!(budget.pixels(mip).is_err());
        charge(&mut budget.sprites, 12_000, "sprites").unwrap();
        assert!(charge(&mut budget.sprites, 1, "sprites").is_err());
    }

    #[test]
    fn strip_scrapbook_card_bg_tightly_crops_to_opaque_art_with_2px_padding() {
        let (w, h) = (100u32, 100u32);
        let mut data = vec![0u8; (w * h * 4) as usize];
        // Fill with warm parchment inside a dark wooden frame.
        for y in 0..h {
            for x in 0..w {
                let off = ((y * w + x) * 4) as usize;
                let is_frame = !(9..91).contains(&x) || !(9..89).contains(&y);
                let px = if is_frame {
                    [58, 38, 22, 255]
                } else {
                    [210, 180, 130, 255]
                };
                data[off..off + 4].copy_from_slice(&px);
            }
        }
        // Paint opaque blue creature art at x=[30..60), y=[20..55), leaving large bottom margin.
        for y in 20..55u32 {
            for x in 30..60u32 {
                let off = ((y * w + x) * 4) as usize;
                data[off..off + 4].copy_from_slice(&[35, 95, 190, 255]);
            }
        }
        let mut img = RgbaImage { width: w, height: h, data };
        assert!(strip_scrapbook_card_bg(&mut img));
        crop_to_opaque_bounds(&mut img, 12, 2);

        // Expect tight crop [30-2 .. 59+3] = 34px wide, [20-2 .. 54+3] = 39px tall.
        assert_eq!(img.width, 34);
        assert_eq!(img.height, 39);
        // Outer 2px padding ring is transparent.
        assert_eq!(img.data[3], 0);
        // Interior art pixel at (2, 2) is opaque.
        let inner = ((2 * img.width + 2) * 4) as usize;
        assert_eq!(img.data[inner + 3], 255);
        assert_eq!(&img.data[inner..inner + 3], &[35, 95, 190]);
    }

    #[test]
    fn strip_scrapbook_card_bg_skips_crop_when_empty_after_strip() {
        let (w, h) = (64u32, 64u32);
        let mut data = vec![0u8; (w * h * 4) as usize];
        // Border width for 64x64 is (64*9)/100 = 5, bottom border = 7.
        for y in 0..h {
            for x in 0..w {
                let off = ((y * w + x) * 4) as usize;
                let px = if !(5..59).contains(&x) || !(5..57).contains(&y) {
                    [50, 32, 20, 255]
                } else {
                    [205, 175, 125, 255]
                };
                data[off..off + 4].copy_from_slice(&px);
            }
        }
        let mut img = RgbaImage { width: w, height: h, data };
        assert!(strip_scrapbook_card_bg(&mut img));
        crop_to_opaque_bounds(&mut img, 12, 2);
        assert_eq!((img.width, img.height), (w, h));
    }
}
