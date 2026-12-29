//! Binary & text codecs for Don't Starve Together (build `768999`) saves and persistent buffers.
//!
//! Verified against live macOS DST dedicated-server saves (`docs/research/LIVE_DST_MEASUREMENTS.md` §8):
//! - `KLEI%6d%c` 11-byte envelope prefix -> base64 -> 16-byte Klei zlib header + zlib stream.
//! - 16-byte Klei zlib header: `u32 LE ver=1`, `u32 LE hdr_sz=16`, `u32 LE raw_len`, `u32 LE comp_len`.
//! - All 4 map grids (`tiles`, `tiledata`, `nav`, `nodeidtilemap`): 9-byte `b"VRSN\0"` + `u32 LE ver=1`
//!   + `W * H` × `u16 LE`.
//! - `GroundCreep:GetAsString()`: raw base64 of `2 * W * H` bytes (`W * H` × `u16 LE`, **no** `VRSN` header).
//! - `SerializeUserSession` player file: 3-byte RakNet BitStream prefix (`0x03`, 1-bit `comp` + 15-bit
//!   bit-packed `lua_len`) + UTF-8 Lua record + appended `MapExplorer` binary tail.

use std::io::{Read, Write};

use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine;
use byteorder::{BigEndian, ByteOrder, LittleEndian};
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::Compression;

use crate::error::WorldError;

pub const KLEI_ENVELOPE_PREFIX_LEN: usize = 11;
pub const KLEI_ZLIB_HEADER_LEN: usize = 16;
pub const VRSN_MAGIC: [u8; 5] = *b"VRSN\0";
pub const VRSN_HEADER_LEN: usize = 9;
pub const VRSN_VERSION: u32 = 1;
/// Hard ceiling on any single decompressed save/envelope/MapExplorer payload (64 MiB).
pub const MAX_SAVE_DECOMPRESSED_BYTES: usize = 64 * 1024 * 1024;
/// Upper bound on upfront `Vec::with_capacity` hint before streaming decompression.
const MAX_ZLIB_PREALLOC_HINT: usize = 256 * 1024;

/// Decodes a 16-byte Klei zlib header + standard zlib payload (`0x78 0x9C` / `0x78 0xDA`),
/// enforcing [`MAX_SAVE_DECOMPRESSED_BYTES`] before allocation and during streaming inflation.
pub fn decode_klei_zlib(raw: &[u8]) -> Result<Vec<u8>, WorldError> {
    decode_klei_zlib_bounded(raw, MAX_SAVE_DECOMPRESSED_BYTES)
}

/// Decodes a 16-byte Klei zlib block with an explicit caller-supplied maximum decompressed size.
pub fn decode_klei_zlib_bounded(raw: &[u8], max_bytes: usize) -> Result<Vec<u8>, WorldError> {
    decode_klei_zlib_impl(raw, max_bytes, false)
}

/// Decodes a 16-byte Klei zlib block strictly requiring exact agreement between the outer slice
/// length, `header_size + comp_len`, and the bytes actually consumed by zlib decompression (`F-007`).
pub fn decode_klei_zlib_exact_bounded(raw: &[u8], max_bytes: usize) -> Result<Vec<u8>, WorldError> {
    decode_klei_zlib_impl(raw, max_bytes, true)
}

fn decode_klei_zlib_impl(
    raw: &[u8],
    max_bytes: usize,
    require_exact_consumption: bool,
) -> Result<Vec<u8>, WorldError> {
    if raw.len() < KLEI_ZLIB_HEADER_LEN {
        return Err(WorldError::InvalidEnvelope(format!(
            "Klei zlib block truncated: {} bytes (need >= {KLEI_ZLIB_HEADER_LEN})",
            raw.len()
        )));
    }
    let version = LittleEndian::read_u32(&raw[0..4]);
    let header_size = LittleEndian::read_u32(&raw[4..8]) as usize;
    let raw_len = LittleEndian::read_u32(&raw[8..12]) as usize;
    let comp_len = LittleEndian::read_u32(&raw[12..16]) as usize;

    if version != 1 {
        return Err(WorldError::InvalidEnvelope(format!(
            "unsupported Klei zlib header version {version} (expected 1)"
        )));
    }
    if header_size < KLEI_ZLIB_HEADER_LEN || header_size > raw.len() {
        return Err(WorldError::InvalidEnvelope(format!(
            "invalid Klei zlib header_size {header_size} for {} byte buffer",
            raw.len()
        )));
    }
    if raw_len > max_bytes {
        return Err(WorldError::InvalidEnvelope(format!(
            "Klei zlib declared raw_len {raw_len} exceeds max limit {max_bytes}"
        )));
    }
    let body = &raw[header_size..];
    if body.len() < comp_len {
        return Err(WorldError::InvalidEnvelope(format!(
            "Klei zlib payload truncated: {} bytes available, header claims {comp_len}",
            body.len()
        )));
    }
    if require_exact_consumption && body.len() != comp_len {
        return Err(WorldError::InvalidEnvelope(format!(
            "Klei zlib block has {} unconsumed trailing byte(s): outer length {} != header_size ({header_size}) + comp_len ({comp_len})",
            body.len() - comp_len,
            raw.len()
        )));
    }

    let limit = (raw_len as u64).saturating_add(1);
    let mut decoder = ZlibDecoder::new(&body[..comp_len]);
    let mut out = Vec::with_capacity(raw_len.min(MAX_ZLIB_PREALLOC_HINT));
    decoder
        .by_ref()
        .take(limit)
        .read_to_end(&mut out)
        .map_err(|e| WorldError::Zlib(e.to_string()))?;

    if out.len() != raw_len {
        return Err(WorldError::InvalidEnvelope(format!(
            "Klei zlib inflated length mismatch: got {}, header expected {raw_len}",
            out.len()
        )));
    }
    if require_exact_consumption && decoder.total_in() != comp_len as u64 {
        return Err(WorldError::InvalidEnvelope(format!(
            "Klei zlib stream left {} unconsumed compressed byte(s) within comp_len={comp_len}",
            (comp_len as u64).saturating_sub(decoder.total_in())
        )));
    }
    Ok(out)
}

/// Encodes plain bytes into Klei's 16-byte header + zlib payload format.
pub fn encode_klei_zlib(plain: &[u8]) -> Result<Vec<u8>, WorldError> {
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder
        .write_all(plain)
        .map_err(|e| WorldError::Zlib(e.to_string()))?;
    let comp = encoder
        .finish()
        .map_err(|e| WorldError::Zlib(e.to_string()))?;

    let mut out = Vec::with_capacity(KLEI_ZLIB_HEADER_LEN + comp.len());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(KLEI_ZLIB_HEADER_LEN as u32).to_le_bytes());
    out.extend_from_slice(&(plain.len() as u32).to_le_bytes());
    out.extend_from_slice(&(comp.len() as u32).to_le_bytes());
    out.extend_from_slice(&comp);
    Ok(out)
}

/// Decodes a persistent file envelope.
///
/// If prefixed with `b"KLEI"` (`KLEI%6d%c`, e.g. `KLEI     1D`), strips the 11-byte prefix,
/// base64-decodes the remainder, and inflates the 16-byte Klei zlib block (or raw zlib fallback).
/// Otherwise returns the raw bytes untouched (preserving raw `&[u8]` for Latin-1 Lua files).
pub fn decode_envelope(raw: &[u8]) -> Result<Vec<u8>, WorldError> {
    if raw.len() >= KLEI_ENVELOPE_PREFIX_LEN && &raw[0..4] == b"KLEI" {
        let b64_slice: Vec<u8> = raw[KLEI_ENVELOPE_PREFIX_LEN..]
            .iter()
            .copied()
            .filter(|b| !b.is_ascii_whitespace())
            .collect();
        let decoded = B64.decode(&b64_slice)?;
        if decoded.len() >= KLEI_ZLIB_HEADER_LEN
            && LittleEndian::read_u32(&decoded[0..4]) == 1
            && LittleEndian::read_u32(&decoded[4..8]) == KLEI_ZLIB_HEADER_LEN as u32
        {
            return decode_klei_zlib(&decoded);
        }
        // Fallback: direct zlib stream without 16-byte Klei header (bounded!).
        let limit = (MAX_SAVE_DECOMPRESSED_BYTES as u64).saturating_add(1);
        let mut decoder = ZlibDecoder::new(decoded.as_slice()).take(limit);
        let mut out = Vec::new();
        decoder
            .read_to_end(&mut out)
            .map_err(|e| WorldError::Zlib(e.to_string()))?;
        if out.len() > MAX_SAVE_DECOMPRESSED_BYTES {
            return Err(WorldError::InvalidEnvelope(format!(
                "raw zlib envelope exceeds max decompressed limit {MAX_SAVE_DECOMPRESSED_BYTES}"
            )));
        }
        return Ok(out);
    }
    Ok(raw.to_vec())
}

/// Encodes plain bytes into the `KLEI     1D` + base64 + 16-byte Klei zlib envelope.
pub fn encode_envelope(plain: &[u8]) -> Result<Vec<u8>, WorldError> {
    let zlib_block = encode_klei_zlib(plain)?;
    let b64 = B64.encode(&zlib_block);
    let mut out = Vec::with_capacity(KLEI_ENVELOPE_PREFIX_LEN + b64.len());
    out.extend_from_slice(b"KLEI     1D");
    out.extend_from_slice(b64.as_bytes());
    Ok(out)
}

/// Decodes a base64 `VRSN` `W * H` × `u16 LE` map grid (`tiles`, `tiledata`, `nav`, `nodeidtilemap`).
///
/// Exact live layout (`LIVE_DST_MEASUREMENTS.md` §8.2):
/// `b"VRSN\0"` (5 B) + `u32 LE version=1` (4 B) + `2 * W * H` bytes of little-endian `u16`.
pub fn decode_vrsn_u16_grid(b64: &str, w: usize, h: usize) -> Result<Vec<u16>, WorldError> {
    let raw = decode_b64_clean(b64)?;
    let count = w
        .checked_mul(h)
        .ok_or_else(|| WorldError::InvalidVrsnGrid(format!("grid dimensions overflow: {w}x{h}")))?;
    let expected_body = count
        .checked_mul(2)
        .ok_or_else(|| WorldError::InvalidVrsnGrid(format!("grid bytes overflow: {w}x{h}")))?;

    if raw.len() < VRSN_HEADER_LEN {
        return Err(WorldError::InvalidVrsnGrid(format!(
            "truncated VRSN header: {} bytes (need >= {VRSN_HEADER_LEN})",
            raw.len()
        )));
    }

    let body = if raw[0..5] == VRSN_MAGIC {
        let ver = LittleEndian::read_u32(&raw[5..9]);
        if ver != VRSN_VERSION {
            return Err(WorldError::InvalidVrsnGrid(format!(
                "unsupported VRSN version {ver} (expected {VRSN_VERSION})"
            )));
        }
        let body = &raw[VRSN_HEADER_LEN..];
        if body.len() != expected_body {
            return Err(WorldError::InvalidVrsnGrid(format!(
                "VRSN body size mismatch: got {} bytes, expected {expected_body} for {w}x{h}",
                body.len()
            )));
        }
        body
    } else if &raw[0..4] == b"VRSN" {
        // Tolerate alternative VRSN header widths if body matches exact W*H*2.
        if raw.len() < expected_body + 4 || raw.len() > expected_body + 32 {
            return Err(WorldError::InvalidVrsnGrid(format!(
                "unexpected VRSN buffer size {} for {w}x{h} (expected body {expected_body})",
                raw.len()
            )));
        }
        &raw[raw.len() - expected_body..]
    } else if raw.len() == expected_body {
        // Headerless raw u16 fallback.
        &raw[..]
    } else {
        return Err(WorldError::InvalidVrsnGrid(format!(
            "missing VRSN magic and unexpected byte count {} (expected {} for {w}x{h})",
            raw.len(),
            VRSN_HEADER_LEN + expected_body
        )));
    };

    let mut out = vec![0u16; count];
    LittleEndian::read_u16_into(body, &mut out);
    Ok(out)
}

/// Decodes a legacy 8-bit `SetFromStringLegacy` map tile grid into `u16` tile IDs.
pub fn decode_vrsn_legacy_u8_grid(b64: &str, w: usize, h: usize) -> Result<Vec<u16>, WorldError> {
    let raw = decode_b64_clean(b64)?;
    let count = w
        .checked_mul(h)
        .ok_or_else(|| WorldError::InvalidVrsnGrid(format!("grid dimensions overflow: {w}x{h}")))?;
    let body = if raw.len() >= VRSN_HEADER_LEN && raw[0..5] == VRSN_MAGIC {
        &raw[VRSN_HEADER_LEN..]
    } else {
        &raw[..]
    };
    if body.len() != count {
        return Err(WorldError::InvalidVrsnGrid(format!(
            "legacy u8 grid size mismatch: got {} bytes, expected {count} for {w}x{h}",
            body.len()
        )));
    }
    Ok(body.iter().map(|&b| b as u16).collect())
}

/// Encodes a `u16` tile/nav/nodeid grid into DST's exact 9-byte `VRSN\0` + `ver=1` base64 format.
pub fn encode_vrsn_u16_grid(grid: &[u16]) -> String {
    let mut raw = Vec::with_capacity(VRSN_HEADER_LEN + grid.len() * 2);
    raw.extend_from_slice(&VRSN_MAGIC);
    raw.extend_from_slice(&VRSN_VERSION.to_le_bytes());
    for &v in grid {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    B64.encode(&raw)
}

/// Decodes `GroundCreep:GetAsString()` base64 payload: raw `2 * W * H` bytes with NO `VRSN` header.
pub fn decode_ground_creep_raw(b64: &str, w: usize, h: usize) -> Result<Vec<u16>, WorldError> {
    let raw = decode_b64_clean(b64)?;
    let count = w.checked_mul(h).ok_or_else(|| {
        WorldError::InvalidGroundCreep(format!("grid dimensions overflow: {w}x{h}"))
    })?;
    let expected = count * 2;
    if raw.len() != expected {
        return Err(WorldError::InvalidGroundCreep(format!(
            "GroundCreep payload size mismatch: got {} bytes, expected {expected} for {w}x{h}",
            raw.len()
        )));
    }
    let mut out = vec![0u16; count];
    LittleEndian::read_u16_into(&raw, &mut out);
    Ok(out)
}

/// Encodes a `W * H` `u16` GroundCreep grid into DST's headerless base64 format.
pub fn encode_ground_creep_raw(grid: &[u16]) -> String {
    let mut raw = Vec::with_capacity(grid.len() * 2);
    for &v in grid {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    B64.encode(&raw)
}

/// One per-session `MapExplorer` record extracted from a player `SerializeUserSession` tail.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordedSessionMap {
    pub session_id: String,
    /// Raw Klei-zlib-prefixed binary blob (exact output of `MapExplorer:RecordMap()`).
    pub raw_payload: Vec<u8>,
    /// Inflated RLE/chunked explored-tile payload when `raw_payload` carries a valid Klei zlib header.
    pub inflated_payload: Option<Vec<u8>>,
}

/// Structured output of [`decode_user_session_detailed`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UserSessionDecoded {
    pub format_version: u8,
    pub is_compressed: bool,
    pub lua_source: String,
    pub raw_tail: Option<Vec<u8>>,
    pub recorded_maps: Vec<RecordedSessionMap>,
}

/// Decodes a real DST `SerializeUserSession` binary player save into `(lua_source, map_explorer_tail)`.
///
/// Matches the exact `ARCHITECTURE_SPEC.md` §5.4 signature and live build `768999` format:
/// - Byte `0`: format version (`0x03`).
/// - Bytes `1..2`: 1-bit `is_compressed` (MSB of byte 1) + 15-bit bit-packed `lua_len`:
///   `low_byte = ((b1 << 1) | (b2 >> 7)) & 0xFF`, `high_byte = b2 & 0x7F`,
///   `lua_len = (high_byte << 8) | low_byte`.
/// - Bytes `3 .. 3 + lua_len`: Lua player record (UTF-8, or Klei zlib if `is_compressed == true`).
/// - Bytes `3 + lua_len ..`: appended `MapExplorer` binary tail (`[0x01]` when empty, or
///   `01 00 <u8 sid_len> <SID> <u32 BE len> <16B Klei zlib hdr> <zlib>`).
pub fn decode_user_session(raw: &[u8]) -> Result<(String, Option<Vec<u8>>), WorldError> {
    let detailed = decode_user_session_detailed(raw)?;
    Ok((detailed.lua_source, detailed.raw_tail))
}

/// Full structured decoder for a DST `SerializeUserSession` file, also parsing the appended
/// `MapExplorer` session map records when present.
pub fn decode_user_session_detailed(raw: &[u8]) -> Result<UserSessionDecoded, WorldError> {
    if raw.len() < 4 {
        return Err(WorldError::InvalidUserSession(format!(
            "user session file too small: {} bytes",
            raw.len()
        )));
    }
    let version = raw[0];
    if version != 3 {
        return Err(WorldError::InvalidUserSession(format!(
            "unsupported user session version {version} (expected 3)"
        )));
    }

    let b1 = raw[1];
    let b2 = raw[2];
    let is_compressed = (b1 & 0x80) != 0;
    let low_byte = ((b1 << 1) | (b2 >> 7)) as usize;
    let high_byte = (b2 & 0x7F) as usize;
    let lua_len = (high_byte << 8) | low_byte;

    let end = 3usize.checked_add(lua_len).ok_or_else(|| {
        WorldError::InvalidUserSession("lua_len overflow in RakNet header".to_string())
    })?;
    if end > raw.len() {
        return Err(WorldError::InvalidUserSession(format!(
            "truncated Lua payload: header claims {lua_len} bytes, only {} available",
            raw.len().saturating_sub(3)
        )));
    }

    let lua_bytes = if is_compressed {
        decode_klei_zlib(&raw[3..end])?
    } else {
        raw[3..end].to_vec()
    };
    let lua_source = String::from_utf8_lossy(&lua_bytes).into_owned();

    let tail_slice = &raw[end..];
    if tail_slice.is_empty() || tail_slice == [0x01] {
        return Ok(UserSessionDecoded {
            format_version: version,
            is_compressed,
            lua_source,
            raw_tail: None,
            recorded_maps: Vec::new(),
        });
    }

    let recorded_maps = parse_map_explorer_tail(tail_slice)?;
    Ok(UserSessionDecoded {
        format_version: version,
        is_compressed,
        lua_source,
        raw_tail: Some(tail_slice.to_vec()),
        recorded_maps,
    })
}

/// Encodes a Lua player record + optional raw `MapExplorer` tail into the exact build `768999`
/// 3-byte RakNet BitStream format (useful for round-trip tests and synthetic saves).
pub fn encode_user_session(lua_source: &str, map_explorer_tail: Option<&[u8]>) -> Result<Vec<u8>, WorldError> {
    let lua_bytes = lua_source.as_bytes();
    if lua_bytes.len() > 0x7FFF {
        return Err(WorldError::InvalidUserSession(format!(
            "uncompressed Lua player record exceeds 15-bit length limit: {}",
            lua_bytes.len()
        )));
    }
    let lua_len = lua_bytes.len();
    let low_byte = (lua_len & 0xFF) as u8;
    let high_byte = ((lua_len >> 8) & 0x7F) as u8;
    let b1 = low_byte >> 1; // MSB = 0 (uncompressed)
    let b2 = ((low_byte & 1) << 7) | high_byte;

    let tail = map_explorer_tail.unwrap_or(&[0x01]);
    let mut out = Vec::with_capacity(3 + lua_bytes.len() + tail.len());
    out.push(0x03);
    out.push(b1);
    out.push(b2);
    out.extend_from_slice(lua_bytes);
    out.extend_from_slice(tail);
    Ok(out)
}

fn parse_map_explorer_tail(tail: &[u8]) -> Result<Vec<RecordedSessionMap>, WorldError> {
    // Live layout (#17 §8.3):
    //   01 00 <u8 sid_len> <SID bytes> <u32 BE payload_len> <payload (16B Klei zlib hdr + zlib)>
    // Strictly requires complete consumption of every record boundary and rejects truncated
    // headers, truncated payloads, invalid UTF-8 session IDs, and unexpected trailing bytes (`F-007`).
    if tail.len() < 8 || tail[0] != 0x01 || tail[1] != 0x00 {
        return Err(WorldError::InvalidUserSession(format!(
            "malformed MapExplorer tail header (len={}, prefix={:02x?})",
            tail.len(),
            &tail[..tail.len().min(4)]
        )));
    }
    let mut maps = Vec::new();
    let mut total_inflated: usize = 0;
    let mut pos = 2usize; // skip 2-byte header (01 00)
    while pos < tail.len() {
        let rec_idx = maps.len();
        let rec_start = pos;
        let sid_len = tail[pos] as usize;
        pos += 1;
        if sid_len == 0 {
            return Err(WorldError::InvalidUserSession(format!(
                "MapExplorer record {rec_idx} has zero-length session_id (or unexpected trailing bytes) at tail offset {rec_start}"
            )));
        }
        let header_end = pos
            .checked_add(sid_len)
            .and_then(|p| p.checked_add(4))
            .ok_or_else(|| {
                WorldError::InvalidUserSession(format!(
                    "MapExplorer record {rec_idx} header length overflow at tail offset {rec_start}"
                ))
            })?;
        if header_end > tail.len() {
            return Err(WorldError::InvalidUserSession(format!(
                "truncated MapExplorer record {rec_idx} header at tail offset {rec_start}: need {} bytes, only {} remaining",
                1 + sid_len + 4,
                tail.len() - rec_start
            )));
        }
        let session_id = std::str::from_utf8(&tail[pos..pos + sid_len])
            .map_err(|_| {
                WorldError::InvalidUserSession(format!(
                    "MapExplorer record {rec_idx} session_id is not valid UTF-8 at tail offset {pos}"
                ))
            })?
            .to_owned();
        pos += sid_len;
        let payload_len = BigEndian::read_u32(&tail[pos..pos + 4]) as usize;
        pos += 4;
        if payload_len == 0 {
            return Err(WorldError::InvalidUserSession(format!(
                "MapExplorer record {rec_idx} ({session_id:?}) has zero-length payload"
            )));
        }
        let payload_end = pos.checked_add(payload_len).ok_or_else(|| {
            WorldError::InvalidUserSession(format!(
                "MapExplorer record {rec_idx} ({session_id:?}) payload length overflow"
            ))
        })?;
        if payload_end > tail.len() {
            return Err(WorldError::InvalidUserSession(format!(
                "truncated MapExplorer record {rec_idx} ({session_id:?}) payload: declared {payload_len} bytes, only {} remaining",
                tail.len() - pos
            )));
        }
        let raw_payload = tail[pos..payload_end].to_vec();
        pos = payload_end;
        // F-027: Enforce a cumulative 64 MiB decompressed session budget across ALL retained
        // MapExplorer records using checked arithmetic (not an independent 64 MiB cap per record).
        let remaining_budget = MAX_SAVE_DECOMPRESSED_BYTES.saturating_sub(total_inflated);
        if remaining_budget == 0 {
            return Err(WorldError::InvalidUserSession(format!(
                "MapExplorer record {rec_idx} ({session_id:?}) exceeds cumulative session decompression limit of {MAX_SAVE_DECOMPRESSED_BYTES} bytes"
            )));
        }
        // F-007: Require exact agreement between outer record payload length, inner Klei header +
        // comp_len, and full zlib stream consumption (zero unconsumed interior trailing bytes).
        let inflated = decode_klei_zlib_exact_bounded(&raw_payload, remaining_budget)
            .map_err(|e| {
                WorldError::InvalidUserSession(format!(
                    "MapExplorer record {rec_idx} ({session_id:?}) invalid Klei zlib payload (cumulative budget remaining={remaining_budget}): {e}"
                ))
            })?;
        total_inflated = total_inflated.checked_add(inflated.len()).ok_or_else(|| {
            WorldError::InvalidUserSession(format!(
                "MapExplorer record {rec_idx} ({session_id:?}) cumulative decompressed byte count overflow"
            ))
        })?;
        if total_inflated > MAX_SAVE_DECOMPRESSED_BYTES {
            return Err(WorldError::InvalidUserSession(format!(
                "MapExplorer cumulative decompressed bytes {total_inflated} exceed session limit {MAX_SAVE_DECOMPRESSED_BYTES}"
            )));
        }
        maps.push(RecordedSessionMap {
            session_id,
            raw_payload,
            inflated_payload: Some(inflated),
        });
    }
    Ok(maps)
}

fn decode_b64_clean(b64: &str) -> Result<Vec<u8>, WorldError> {
    if b64.bytes().all(|b| !b.is_ascii_whitespace()) {
        Ok(B64.decode(b64.as_bytes())?)
    } else {
        let cleaned: Vec<u8> = b64
            .bytes()
            .filter(|b| !b.is_ascii_whitespace())
            .collect();
        Ok(B64.decode(&cleaned)?)
    }
}
