use byteorder::{ByteOrder, LittleEndian};
use dst_core::klei_hash;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

use crate::error::AnimError;

pub const ANIM_MAGIC: [u8; 4] = *b"ANIM";
pub const ANIM_VERSION: u32 = 4;
pub const ANIM_ELEMENT_BYTES: usize = 40;

pub const BUILD_MAGIC: [u8; 4] = *b"BILD";
pub const BUILD_VERSION: u32 = 6;
pub const BUILD_FRAME_BYTES: usize = 32;
pub const BUILD_VERTEX_BYTES: usize = 24;

/// 2D affine element transform from an `anim.bin` v4 frame (40 bytes on disk).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SymbolTransform {
    pub symbol_hash: u32,
    pub symbol_frame: u32,
    pub layer_hash: u32,
    pub m_a: f32,
    pub m_b: f32,
    pub m_c: f32,
    pub m_d: f32,
    pub m_tx: f32,
    pub m_ty: f32,
    pub z_index: f32,
}

/// Metadata extracted from a single `anim.bin` v4 clip without decoding symbol elements.
#[derive(Clone, Debug)]
pub(crate) struct ParsedClipMeta {
    pub name: String,
    pub anim_hash: u32,
    pub facing_mask: u8,
    pub bank_hash: u32,
    pub frame_rate: f32,
    pub num_frames: u32,
    pub frame_bbs: Vec<[f32; 4]>,
}

/// Result of fast metadata-only parsing of one `anim.bin` v4 file.
#[derive(Clone, Debug)]
pub(crate) struct ParsedAnimMeta {
    pub clips: Vec<ParsedClipMeta>,
    pub hashes: FxHashMap<u32, String>,
    pub total_frames: u32,
    pub total_elements: u32,
    pub total_events: u32,
}

/// Per-clip lazy symbol-transform payload parsed on demand for `GetSymbolPosition`.
#[derive(Clone, Debug)]
pub(crate) struct ParsedClipSymbols {
    pub bank_hash: u32,
    pub anim_hash: u32,
    pub facing_mask: u8,
    pub frames: Vec<Vec<SymbolTransform>>,
}

/// Result of fast symbol-table parsing of one `build.bin` v6 file (vertex buffer skipped).
#[derive(Clone, Debug)]
pub(crate) struct ParsedBuildSymbols {
    pub build_name: String,
    pub build_hash: u32,
    pub symbol_hashes: Vec<u32>,
    pub num_frames: u32,
}

struct Cursor<'a> {
    data: &'a [u8],
    off: usize,
}

impl<'a> Cursor<'a> {
    #[inline]
    fn new(data: &'a [u8]) -> Self {
        Self { data, off: 0 }
    }

    #[inline]
    fn ensure(&self, n: usize) -> Result<(), AnimError> {
        if self.off.checked_add(n).is_none_or(|end| end > self.data.len()) {
            return Err(AnimError::UnexpectedEof {
                offset: self.off,
                needed: n,
                total: self.data.len(),
            });
        }
        Ok(())
    }

    #[inline]
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], AnimError> {
        self.ensure(n)?;
        let slice = &self.data[self.off..self.off + n];
        self.off += n;
        Ok(slice)
    }

    #[inline]
    fn skip(&mut self, n: usize) -> Result<(), AnimError> {
        self.ensure(n)?;
        self.off += n;
        Ok(())
    }

    #[inline]
    fn read_u8(&mut self) -> Result<u8, AnimError> {
        Ok(self.read_bytes(1)?[0])
    }

    #[inline]
    fn read_u32(&mut self) -> Result<u32, AnimError> {
        Ok(LittleEndian::read_u32(self.read_bytes(4)?))
    }

    #[inline]
    fn read_f32(&mut self) -> Result<f32, AnimError> {
        Ok(LittleEndian::read_f32(self.read_bytes(4)?))
    }

    fn read_str(&mut self) -> Result<String, AnimError> {
        let len = self.read_u32()? as usize;
        let bytes = self.read_bytes(len)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    fn read_hash_table(&mut self, kind: &'static str) -> Result<FxHashMap<u32, String>, AnimError> {
        let count = self.read_u32()? as usize;
        let mut map = FxHashMap::with_capacity_and_hasher(count, Default::default());
        for _ in 0..count {
            let hash = self.read_u32()?;
            let name = self.read_str()?;
            let computed = klei_hash(&name);
            if computed != hash {
                return Err(AnimError::HashMismatch {
                    kind,
                    name,
                    expected: hash,
                    computed,
                });
            }
            map.insert(hash, name);
        }
        Ok(map)
    }

    #[inline]
    fn finish(self, kind: &'static str) -> Result<(), AnimError> {
        if self.off != self.data.len() {
            return Err(AnimError::TrailingBytes {
                kind,
                consumed: self.off,
                total: self.data.len(),
            });
        }
        Ok(())
    }
}

/// Fast metadata-only parser for `anim.bin` v4: skips all 40-byte element records in O(1),
/// optionally capturing per-frame `[bb_x, bb_y, bb_w, bb_h]` bounding boxes, and verifies
/// header counts, hash table integrity, and exact byte consumption.
pub(crate) fn parse_anim_bin_meta(
    data: &[u8],
    load_frame_bbs: bool,
) -> Result<ParsedAnimMeta, AnimError> {
    let mut cur = Cursor::new(data);
    let magic: [u8; 4] = cur.read_bytes(4)?.try_into().unwrap();
    if magic != ANIM_MAGIC {
        return Err(AnimError::BadMagic {
            expected: ANIM_MAGIC,
            found: magic,
        });
    }
    let version = cur.read_u32()?;
    if version != ANIM_VERSION {
        return Err(AnimError::UnsupportedVersion {
            kind: "anim.bin",
            version,
            expected: ANIM_VERSION,
        });
    }
    let total_elements = cur.read_u32()?;
    let total_frames = cur.read_u32()?;
    let total_events = cur.read_u32()?;
    let num_anims = cur.read_u32()?;

    let mut clips = Vec::with_capacity(num_anims as usize);
    let mut parsed_frames: u32 = 0;
    let mut parsed_elements: u32 = 0;
    let mut parsed_events: u32 = 0;

    for _ in 0..num_anims {
        let name = cur.read_str()?;
        let anim_hash = klei_hash(&name);
        let facing_mask = cur.read_u8()?;
        let bank_hash = cur.read_u32()?;
        let frame_rate = cur.read_f32()?;
        let num_frames = cur.read_u32()?;

        let mut frame_bbs = if load_frame_bbs {
            Vec::with_capacity(num_frames as usize)
        } else {
            Vec::new()
        };

        for _ in 0..num_frames {
            if load_frame_bbs {
                let x = cur.read_f32()?;
                let y = cur.read_f32()?;
                let w = cur.read_f32()?;
                let h = cur.read_f32()?;
                frame_bbs.push([x, y, w, h]);
            } else {
                cur.skip(16)?;
            }
            let num_ev = cur.read_u32()?;
            if num_ev > 0 {
                cur.skip((num_ev as usize).saturating_mul(4))?;
            }
            let num_el = cur.read_u32()?;
            cur.skip((num_el as usize).saturating_mul(ANIM_ELEMENT_BYTES))?;

            parsed_frames = parsed_frames.wrapping_add(1);
            parsed_events = parsed_events.wrapping_add(num_ev);
            parsed_elements = parsed_elements.wrapping_add(num_el);
        }

        clips.push(ParsedClipMeta {
            name,
            anim_hash,
            facing_mask,
            bank_hash,
            frame_rate,
            num_frames,
            frame_bbs,
        });
    }

    let hashes = cur.read_hash_table("anim.bin")?;
    cur.finish("anim.bin")?;

    if parsed_elements != total_elements {
        return Err(AnimError::CountMismatch {
            kind: "anim.bin",
            field: "total_elements",
            header: total_elements,
            parsed: parsed_elements,
        });
    }
    if parsed_frames != total_frames {
        return Err(AnimError::CountMismatch {
            kind: "anim.bin",
            field: "total_frames",
            header: total_frames,
            parsed: parsed_frames,
        });
    }
    if parsed_events != total_events {
        return Err(AnimError::CountMismatch {
            kind: "anim.bin",
            field: "total_events",
            header: total_events,
            parsed: parsed_events,
        });
    }

    Ok(ParsedAnimMeta {
        clips,
        hashes,
        total_frames,
        total_elements,
        total_events,
    })
}

/// Full element-transform parser for a single `anim.bin` v4 file, invoked lazily only for
/// banks that receive a `GetSymbolPosition` query.
pub(crate) fn parse_anim_bin_symbols(data: &[u8]) -> Result<Vec<ParsedClipSymbols>, AnimError> {
    let mut cur = Cursor::new(data);
    let magic: [u8; 4] = cur.read_bytes(4)?.try_into().unwrap();
    if magic != ANIM_MAGIC {
        return Err(AnimError::BadMagic {
            expected: ANIM_MAGIC,
            found: magic,
        });
    }
    let version = cur.read_u32()?;
    if version != ANIM_VERSION {
        return Err(AnimError::UnsupportedVersion {
            kind: "anim.bin",
            version,
            expected: ANIM_VERSION,
        });
    }
    let _total_elements = cur.read_u32()?;
    let _total_frames = cur.read_u32()?;
    let _total_events = cur.read_u32()?;
    let num_anims = cur.read_u32()?;

    let mut clips = Vec::with_capacity(num_anims as usize);
    for _ in 0..num_anims {
        let name = cur.read_str()?;
        let anim_hash = klei_hash(&name);
        let facing_mask = cur.read_u8()?;
        let bank_hash = cur.read_u32()?;
        let _frame_rate = cur.read_f32()?;
        let num_frames = cur.read_u32()?;

        let mut frames = Vec::with_capacity(num_frames as usize);
        for _ in 0..num_frames {
            cur.skip(16)?; // frame bbox
            let num_ev = cur.read_u32()?;
            if num_ev > 0 {
                cur.skip((num_ev as usize).saturating_mul(4))?;
            }
            let num_el = cur.read_u32()? as usize;
            let mut elems = Vec::with_capacity(num_el);
            for _ in 0..num_el {
                let raw = cur.read_bytes(ANIM_ELEMENT_BYTES)?;
                elems.push(SymbolTransform {
                    symbol_hash: LittleEndian::read_u32(&raw[0..4]),
                    symbol_frame: LittleEndian::read_u32(&raw[4..8]),
                    layer_hash: LittleEndian::read_u32(&raw[8..12]),
                    m_a: LittleEndian::read_f32(&raw[12..16]),
                    m_b: LittleEndian::read_f32(&raw[16..20]),
                    m_c: LittleEndian::read_f32(&raw[20..24]),
                    m_d: LittleEndian::read_f32(&raw[24..28]),
                    m_tx: LittleEndian::read_f32(&raw[28..32]),
                    m_ty: LittleEndian::read_f32(&raw[32..36]),
                    z_index: LittleEndian::read_f32(&raw[36..40]),
                });
            }
            frames.push(elems);
        }

        clips.push(ParsedClipSymbols {
            bank_hash,
            anim_hash,
            facing_mask,
            frames,
        });
    }

    let _hashes = cur.read_hash_table("anim.bin")?;
    cur.finish("anim.bin")?;
    Ok(clips)
}

/// Fast symbol-set parser for `build.bin` v6: extracts build name and sorted symbol hashes
/// while skipping the `24 * total_verts` vertex buffer in O(1), verifying frame counts,
/// hash table integrity, and exact byte consumption.
pub(crate) fn parse_build_bin_symbols(data: &[u8]) -> Result<ParsedBuildSymbols, AnimError> {
    let mut cur = Cursor::new(data);
    let magic: [u8; 4] = cur.read_bytes(4)?.try_into().unwrap();
    if magic != BUILD_MAGIC {
        return Err(AnimError::BadMagic {
            expected: BUILD_MAGIC,
            found: magic,
        });
    }
    let version = cur.read_u32()?;
    if version != BUILD_VERSION {
        return Err(AnimError::UnsupportedVersion {
            kind: "build.bin",
            version,
            expected: BUILD_VERSION,
        });
    }
    let num_symbols = cur.read_u32()?;
    let num_frames = cur.read_u32()?;
    let build_name = cur.read_str()?;
    let build_hash = klei_hash(&build_name);

    let num_atlases = cur.read_u32()?;
    for _ in 0..num_atlases {
        let atlas_len = cur.read_u32()? as usize;
        cur.skip(atlas_len)?;
    }

    let mut symbol_hashes = Vec::with_capacity(num_symbols as usize);
    let mut parsed_frames: u32 = 0;
    for _ in 0..num_symbols {
        let sym_hash = cur.read_u32()?;
        let sym_frames = cur.read_u32()?;
        cur.skip((sym_frames as usize).saturating_mul(BUILD_FRAME_BYTES))?;
        symbol_hashes.push(sym_hash);
        parsed_frames = parsed_frames.wrapping_add(sym_frames);
    }

    if parsed_frames != num_frames {
        return Err(AnimError::CountMismatch {
            kind: "build.bin",
            field: "num_frames",
            header: num_frames,
            parsed: parsed_frames,
        });
    }

    let total_verts = cur.read_u32()? as usize;
    cur.skip(total_verts.saturating_mul(BUILD_VERTEX_BYTES))?;

    let _hashes = cur.read_hash_table("build.bin")?;
    cur.finish("build.bin")?;

    symbol_hashes.sort_unstable();
    symbol_hashes.dedup();

    Ok(ParsedBuildSymbols {
        build_name,
        build_hash,
        symbol_hashes,
        num_frames,
    })
}
