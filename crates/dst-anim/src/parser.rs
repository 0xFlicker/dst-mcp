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

// Strict structural bounds so truncated or malicious binary counts cannot request huge
// reservations before input bytes are validated (F-030).
pub const MAX_ANIM_BIN_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_BUILD_BIN_BYTES: usize = 32 * 1024 * 1024;
const MAX_STRING_BYTES: usize = 4096;
const MAX_HASH_TABLE_ENTRIES: usize = 250_000;
const MAX_ANIMS_PER_BIN: usize = 100_000;
const MAX_FRAMES_PER_CLIP: usize = 250_000;
pub const MAX_EVENTS_PER_FRAME: usize = 100_000;
pub const MAX_ELEMENTS_PER_FRAME: usize = 100_000;
const MAX_SYMBOLS_PER_BUILD: usize = 100_000;
const MAX_ATLASES_PER_BUILD: usize = 4096;

/// Minimum serialized size of a single clip header in `anim.bin` v4:
/// `name_len(4) + facing_mask(1) + bank_hash(4) + frame_rate(4) + num_frames(4) = 17` bytes.
const MIN_ANIM_CLIP_BYTES: usize = 17;
/// Minimum serialized size of a single frame in `anim.bin` v4:
/// `bbox(16) + num_ev(4) + num_el(4) = 24` bytes.
const MIN_ANIM_FRAME_BYTES: usize = 24;
/// Minimum serialized size of a hash-table entry (`hash(4) + str_len(4) = 8` bytes).
const MIN_HASH_ENTRY_BYTES: usize = 8;
/// Minimum serialized size of a symbol entry in `build.bin` v6 (`sym_hash(4) + sym_frames(4) = 8` bytes).
const MIN_BUILD_SYMBOL_BYTES: usize = 8;

fn try_vec_with_capacity<T>(
    kind: &'static str,
    field: &'static str,
    cap: usize,
) -> Result<Vec<T>, AnimError> {
    let mut v = Vec::new();
    v.try_reserve_exact(cap).map_err(|_| AnimError::AllocationFailed {
        kind,
        field,
        count: cap,
    })?;
    Ok(v)
}

fn try_map_with_capacity<K: Eq + std::hash::Hash, V>(
    kind: &'static str,
    field: &'static str,
    cap: usize,
) -> Result<FxHashMap<K, V>, AnimError> {
    let mut m = FxHashMap::default();
    m.try_reserve(cap).map_err(|_| AnimError::AllocationFailed {
        kind,
        field,
        count: cap,
    })?;
    Ok(m)
}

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
    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.off)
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

    /// Validates an untrusted binary count against an explicit format ceiling and the minimum
    /// number of input bytes required to hold `count` records BEFORE reserving any heap memory.
    fn validate_count(
        &self,
        kind: &'static str,
        field: &'static str,
        count: u32,
        min_bytes_per_item: usize,
        max_items: usize,
    ) -> Result<usize, AnimError> {
        let count_usize = count as usize;
        if count_usize > max_items {
            return Err(AnimError::LimitExceeded {
                kind,
                field,
                value: count as u64,
                limit: max_items as u64,
            });
        }
        let min_bytes = count_usize
            .checked_mul(min_bytes_per_item)
            .ok_or(AnimError::UnexpectedEof {
                offset: self.off,
                needed: usize::MAX,
                total: self.data.len(),
            })?;
        if min_bytes > self.remaining() {
            return Err(AnimError::UnexpectedEof {
                offset: self.off,
                needed: min_bytes,
                total: self.data.len(),
            });
        }
        Ok(count_usize)
    }

    #[inline]
    fn skip_records(&mut self, count: u32, item_bytes: usize) -> Result<(), AnimError> {
        let total = (count as usize)
            .checked_mul(item_bytes)
            .ok_or(AnimError::UnexpectedEof {
                offset: self.off,
                needed: usize::MAX,
                total: self.data.len(),
            })?;
        self.skip(total)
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

    fn read_str(&mut self, kind: &'static str, field: &'static str) -> Result<String, AnimError> {
        let len = self.read_u32()? as usize;
        if len > MAX_STRING_BYTES {
            return Err(AnimError::LimitExceeded {
                kind,
                field,
                value: len as u64,
                limit: MAX_STRING_BYTES as u64,
            });
        }
        let bytes = self.read_bytes(len)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    fn read_hash_table(&mut self, kind: &'static str) -> Result<FxHashMap<u32, String>, AnimError> {
        let raw_count = self.read_u32()?;
        let count = self.validate_count(
            kind,
            "hash_table",
            raw_count,
            MIN_HASH_ENTRY_BYTES,
            MAX_HASH_TABLE_ENTRIES,
        )?;
        let mut map = try_map_with_capacity(kind, "hash_table", count)?;
        for _ in 0..count {
            let hash = self.read_u32()?;
            let name = self.read_str(kind, "hash_name")?;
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
    if data.len() > MAX_ANIM_BIN_BYTES {
        return Err(AnimError::LimitExceeded {
            kind: "anim.bin",
            field: "file_bytes",
            value: data.len() as u64,
            limit: MAX_ANIM_BIN_BYTES as u64,
        });
    }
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
    let raw_num_anims = cur.read_u32()?;
    let num_anims = cur.validate_count(
        "anim.bin",
        "num_anims",
        raw_num_anims,
        MIN_ANIM_CLIP_BYTES,
        MAX_ANIMS_PER_BIN,
    )?;

    let mut clips = try_vec_with_capacity("anim.bin", "clips", num_anims)?;
    let mut parsed_frames: u32 = 0;
    let mut parsed_elements: u32 = 0;
    let mut parsed_events: u32 = 0;

    for _ in 0..num_anims {
        let name = cur.read_str("anim.bin", "clip_name")?;
        let anim_hash = klei_hash(&name);
        let facing_mask = cur.read_u8()?;
        let bank_hash = cur.read_u32()?;
        let frame_rate = cur.read_f32()?;
        let num_frames = cur.read_u32()?;
        let num_frames_usize = cur.validate_count(
            "anim.bin",
            "num_frames",
            num_frames,
            MIN_ANIM_FRAME_BYTES,
            MAX_FRAMES_PER_CLIP,
        )?;

        let mut frame_bbs = if load_frame_bbs {
            try_vec_with_capacity("anim.bin", "frame_bbs", num_frames_usize)?
        } else {
            Vec::new()
        };

        for _ in 0..num_frames_usize {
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
            cur.validate_count("anim.bin", "num_events", num_ev, 4, MAX_EVENTS_PER_FRAME)?;
            if num_ev > 0 {
                cur.skip_records(num_ev, 4)?;
            }
            let num_el = cur.read_u32()?;
            cur.validate_count(
                "anim.bin",
                "num_elements",
                num_el,
                ANIM_ELEMENT_BYTES,
                MAX_ELEMENTS_PER_FRAME,
            )?;
            cur.skip_records(num_el, ANIM_ELEMENT_BYTES)?;

            parsed_frames = parsed_frames
                .checked_add(1)
                .ok_or(AnimError::LimitExceeded {
                    kind: "anim.bin",
                    field: "total_frames",
                    value: u32::MAX as u64,
                    limit: u32::MAX as u64,
                })?;
            parsed_events = parsed_events
                .checked_add(num_ev)
                .ok_or(AnimError::LimitExceeded {
                    kind: "anim.bin",
                    field: "total_events",
                    value: u32::MAX as u64,
                    limit: u32::MAX as u64,
                })?;
            parsed_elements = parsed_elements
                .checked_add(num_el)
                .ok_or(AnimError::LimitExceeded {
                    kind: "anim.bin",
                    field: "total_elements",
                    value: u32::MAX as u64,
                    limit: u32::MAX as u64,
                })?;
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
    if data.len() > MAX_ANIM_BIN_BYTES {
        return Err(AnimError::LimitExceeded {
            kind: "anim.bin",
            field: "file_bytes",
            value: data.len() as u64,
            limit: MAX_ANIM_BIN_BYTES as u64,
        });
    }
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
    let raw_num_anims = cur.read_u32()?;
    let num_anims = cur.validate_count(
        "anim.bin",
        "num_anims",
        raw_num_anims,
        MIN_ANIM_CLIP_BYTES,
        MAX_ANIMS_PER_BIN,
    )?;

    let mut clips = try_vec_with_capacity("anim.bin", "clips", num_anims)?;
    let mut parsed_frames: u32 = 0;
    let mut parsed_elements: u32 = 0;
    let mut parsed_events: u32 = 0;

    for _ in 0..num_anims {
        let name = cur.read_str("anim.bin", "clip_name")?;
        let anim_hash = klei_hash(&name);
        let facing_mask = cur.read_u8()?;
        let bank_hash = cur.read_u32()?;
        let _frame_rate = cur.read_f32()?;
        let raw_num_frames = cur.read_u32()?;
        let num_frames = cur.validate_count(
            "anim.bin",
            "num_frames",
            raw_num_frames,
            MIN_ANIM_FRAME_BYTES,
            MAX_FRAMES_PER_CLIP,
        )?;

        let mut frames = try_vec_with_capacity("anim.bin", "frames", num_frames)?;
        for _ in 0..num_frames {
            cur.skip(16)?; // frame bbox
            let num_ev = cur.read_u32()?;
            cur.validate_count("anim.bin", "num_events", num_ev, 4, MAX_EVENTS_PER_FRAME)?;
            if num_ev > 0 {
                cur.skip_records(num_ev, 4)?;
            }
            let raw_num_el = cur.read_u32()?;
            let num_el = cur.validate_count(
                "anim.bin",
                "num_elements",
                raw_num_el,
                ANIM_ELEMENT_BYTES,
                MAX_ELEMENTS_PER_FRAME,
            )?;
            let mut elems = try_vec_with_capacity("anim.bin", "elements", num_el)?;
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

            parsed_frames = parsed_frames
                .checked_add(1)
                .ok_or(AnimError::LimitExceeded {
                    kind: "anim.bin",
                    field: "total_frames",
                    value: u32::MAX as u64,
                    limit: u32::MAX as u64,
                })?;
            parsed_events = parsed_events
                .checked_add(num_ev)
                .ok_or(AnimError::LimitExceeded {
                    kind: "anim.bin",
                    field: "total_events",
                    value: u32::MAX as u64,
                    limit: u32::MAX as u64,
                })?;
            parsed_elements = parsed_elements
                .checked_add(raw_num_el)
                .ok_or(AnimError::LimitExceeded {
                    kind: "anim.bin",
                    field: "total_elements",
                    value: u32::MAX as u64,
                    limit: u32::MAX as u64,
                })?;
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
    Ok(clips)
}

/// Fast symbol-set parser for `build.bin` v6: extracts build name and sorted symbol hashes
/// while skipping the `24 * total_verts` vertex buffer in O(1), verifying frame counts,
/// hash table integrity, and exact byte consumption.
pub(crate) fn parse_build_bin_symbols(data: &[u8]) -> Result<ParsedBuildSymbols, AnimError> {
    if data.len() > MAX_BUILD_BIN_BYTES {
        return Err(AnimError::LimitExceeded {
            kind: "build.bin",
            field: "file_bytes",
            value: data.len() as u64,
            limit: MAX_BUILD_BIN_BYTES as u64,
        });
    }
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
    let raw_num_symbols = cur.read_u32()?;
    let num_frames = cur.read_u32()?;
    let build_name = cur.read_str("build.bin", "build_name")?;
    let build_hash = klei_hash(&build_name);

    let raw_num_atlases = cur.read_u32()?;
    let num_atlases = cur.validate_count(
        "build.bin",
        "num_atlases",
        raw_num_atlases,
        4,
        MAX_ATLASES_PER_BUILD,
    )?;
    for _ in 0..num_atlases {
        let atlas_len = cur.read_u32()? as usize;
        if atlas_len > MAX_STRING_BYTES {
            return Err(AnimError::LimitExceeded {
                kind: "build.bin",
                field: "atlas_name",
                value: atlas_len as u64,
                limit: MAX_STRING_BYTES as u64,
            });
        }
        cur.skip(atlas_len)?;
    }

    let num_symbols = cur.validate_count(
        "build.bin",
        "num_symbols",
        raw_num_symbols,
        MIN_BUILD_SYMBOL_BYTES,
        MAX_SYMBOLS_PER_BUILD,
    )?;
    let mut symbol_hashes = try_vec_with_capacity("build.bin", "symbol_hashes", num_symbols)?;
    let mut parsed_frames: u32 = 0;
    for _ in 0..num_symbols {
        let sym_hash = cur.read_u32()?;
        let sym_frames = cur.read_u32()?;
        cur.skip_records(sym_frames, BUILD_FRAME_BYTES)?;
        symbol_hashes.push(sym_hash);
        parsed_frames = parsed_frames
            .checked_add(sym_frames)
            .ok_or(AnimError::LimitExceeded {
                kind: "build.bin",
                field: "num_frames",
                value: u32::MAX as u64,
                limit: u32::MAX as u64,
            })?;
    }

    if parsed_frames != num_frames {
        return Err(AnimError::CountMismatch {
            kind: "build.bin",
            field: "num_frames",
            header: num_frames,
            parsed: parsed_frames,
        });
    }

    let total_verts = cur.read_u32()?;
    cur.skip_records(total_verts, BUILD_VERTEX_BYTES)?;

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
