use crate::error::LuaHostError;
use rustc_hash::{FxHashMap, FxHashSet};
use std::cell::Cell;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::Path;
use std::rc::Rc;
use zip::ZipArchive;

/// Maximum number of raw ZIP central-directory entries permitted in a loaded `scripts.zip`.
pub const MAX_ARCHIVE_ENTRIES: usize = 16_384;
/// Maximum uncompressed byte size permitted for a single `.lua` entry (`8 MiB`).
pub const MAX_SCRIPT_FILE_BYTES: u64 = 8 * 1024 * 1024;
/// Maximum aggregate uncompressed `.lua` bytes permitted across an entire archive (`128 MiB`).
pub const MAX_ARCHIVE_TOTAL_BYTES: u64 = 128 * 1024 * 1024;
/// Maximum ZIP Central Directory byte length read during raw pre-validation (`32 MiB`).
const MAX_CENTRAL_DIR_BYTES: u64 = 32 * 1024 * 1024;
/// Maximum ZIP64 EOCD `record_size` permitted before `ZipArchive::new` (`64 KiB`, `F-025`).
const MAX_ZIP64_EOCD_RECORD_SIZE: u64 = 64 * 1024;
/// Cap on untrusted ZIP header `size()` used solely as an initial `Vec` allocation hint.
const INITIAL_BUF_CAP_HINT: usize = 256 * 1024;

const EOCD_SIG: [u8; 4] = [0x50, 0x4b, 0x05, 0x06];
const ZIP64_LOC_SIG: [u8; 4] = [0x50, 0x4b, 0x06, 0x07];
const ZIP64_EOCD_SIG: [u8; 4] = [0x50, 0x4b, 0x06, 0x06];
const CD_FILE_SIG: [u8; 4] = [0x50, 0x4b, 0x01, 0x02];
/// ZIP64 Extended Information Extra Field tag (APPNOTE 4.5.3).
const EXTRA_TAG_ZIP64: u16 = 0x0001;
/// Info-ZIP Unicode Path Extra Field tag (APPNOTE 4.6.9, applied by `zip 7.4.0` `read.rs:1681`).
const EXTRA_TAG_UNICODE_PATH: u16 = 0x7075;
/// General purpose bit 11: filename & comment are UTF-8 (otherwise IBM CP437, `zip 7.4.0 read.rs:1452`).
const FLAG_UTF8_ENCODING: u16 = 1 << 11;

/// Exact IBM CP437 upper-half table (`0x80..=0xFF`) matching `zip 7.4.0` `cp437.rs:33-165` (`F-074`).
const CP437_HIGH: [char; 128] = [
    '\u{00c7}', '\u{00fc}', '\u{00e9}', '\u{00e2}', '\u{00e4}', '\u{00e0}', '\u{00e5}', '\u{00e7}',
    '\u{00ea}', '\u{00eb}', '\u{00e8}', '\u{00ef}', '\u{00ee}', '\u{00ec}', '\u{00c4}', '\u{00c5}',
    '\u{00c9}', '\u{00e6}', '\u{00c6}', '\u{00f4}', '\u{00f6}', '\u{00f2}', '\u{00fb}', '\u{00f9}',
    '\u{00ff}', '\u{00d6}', '\u{00dc}', '\u{00a2}', '\u{00a3}', '\u{00a5}', '\u{20a7}', '\u{0192}',
    '\u{00e1}', '\u{00ed}', '\u{00f3}', '\u{00fa}', '\u{00f1}', '\u{00d1}', '\u{00aa}', '\u{00ba}',
    '\u{00bf}', '\u{2310}', '\u{00ac}', '\u{00bd}', '\u{00bc}', '\u{00a1}', '\u{00ab}', '\u{00bb}',
    '\u{2591}', '\u{2592}', '\u{2593}', '\u{2502}', '\u{2524}', '\u{2561}', '\u{2562}', '\u{2556}',
    '\u{2555}', '\u{2563}', '\u{2551}', '\u{2557}', '\u{255d}', '\u{255c}', '\u{255b}', '\u{2510}',
    '\u{2514}', '\u{2534}', '\u{252c}', '\u{251c}', '\u{2500}', '\u{253c}', '\u{255e}', '\u{255f}',
    '\u{255a}', '\u{2554}', '\u{2569}', '\u{2566}', '\u{2560}', '\u{2550}', '\u{256c}', '\u{2567}',
    '\u{2568}', '\u{2564}', '\u{2565}', '\u{2559}', '\u{2558}', '\u{2552}', '\u{2553}', '\u{256b}',
    '\u{256a}', '\u{2518}', '\u{250c}', '\u{2588}', '\u{2584}', '\u{258c}', '\u{2590}', '\u{2580}',
    '\u{03b1}', '\u{00df}', '\u{0393}', '\u{03c0}', '\u{03a3}', '\u{03c3}', '\u{00b5}', '\u{03c4}',
    '\u{03a6}', '\u{0398}', '\u{03a9}', '\u{03b4}', '\u{221e}', '\u{03c6}', '\u{03b5}', '\u{2229}',
    '\u{2261}', '\u{00b1}', '\u{2265}', '\u{2264}', '\u{2320}', '\u{2321}', '\u{00f7}', '\u{2248}',
    '\u{00b0}', '\u{2219}', '\u{00b7}', '\u{221a}', '\u{207f}', '\u{00b2}', '\u{25a0}', '\u{00a0}',
];

#[inline]
fn decode_cp437(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|&b| {
            if b < 0x80 {
                b as char
            } else {
                CP437_HIGH[(b - 0x80) as usize]
            }
        })
        .collect()
}

#[inline]
fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

/// Standard IEEE 802.3 CRC-32 matching Info-ZIP Unicode Path Extra Field (`0x7075`) verification.
fn ieee_crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if (crc & 1) != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    crc ^ 0xFFFF_FFFF
}

/// Resolves both the effective filename and the relative local-header offset for a Central Directory
/// entry matching `zip 7.4.0` (`read.rs:1452-1462, 1681-1688`):
/// - Applies Info-ZIP Unicode Path (`0x7075`) when version == 1 and CRC32 matches `raw_name`.
/// - Otherwise decodes as lossy UTF-8 if `FLAG_UTF8_ENCODING` is set, or exact IBM CP437 if clear.
/// - Resolves ZIP64 (`0x0001`) 64-bit local-header offset when `rel_local_off_32 == 0xFFFF_FFFF`.
fn resolve_cd_entry_metadata(
    raw_name: &[u8],
    flags: u16,
    comp_size_32: u32,
    uncomp_size_32: u32,
    rel_local_off_32: u32,
    extra: &[u8],
) -> Result<(String, u64), LuaHostError> {
    let mut pos = 0usize;
    let mut unicode_override: Option<String> = None;
    let mut rel_local_off = rel_local_off_32 as u64;

    while pos + 4 <= extra.len() {
        let tag = read_u16_le(extra, pos);
        let data_len = read_u16_le(extra, pos + 2) as usize;
        pos += 4;
        let Some(end) = pos.checked_add(data_len) else {
            return Err(LuaHostError::InvalidState(
                "ZIP extra field length overflow".to_owned(),
            ));
        };
        if end > extra.len() {
            return Err(LuaHostError::InvalidState(
                "truncated ZIP extra field in central directory".to_owned(),
            ));
        }
        let data = &extra[pos..end];
        pos = end;

        if tag == EXTRA_TAG_UNICODE_PATH {
            if data.len() < 5 {
                return Err(LuaHostError::InvalidState(
                    "truncated ZIP Unicode Path extra field".to_owned(),
                ));
            }
            let version = data[0];
            if version == 1 {
                let expected_crc = read_u32_le(data, 1);
                if ieee_crc32(raw_name) == expected_crc {
                    let s = std::str::from_utf8(&data[5..]).map_err(|_| {
                        LuaHostError::InvalidState(
                            "invalid UTF-8 in ZIP Unicode Path extra field".to_owned(),
                        )
                    })?;
                    unicode_override = Some(s.to_owned());
                }
            }
        } else if tag == EXTRA_TAG_ZIP64 && rel_local_off_32 == 0xFFFF_FFFF {
            let mut zpos = 0usize;
            if uncomp_size_32 == 0xFFFF_FFFF {
                zpos += 8;
            }
            if comp_size_32 == 0xFFFF_FFFF {
                zpos += 8;
            }
            if zpos + 8 <= data.len() {
                rel_local_off = read_u64_le(data, zpos);
            }
        }
    }

    let effective_name = if let Some(name) = unicode_override {
        name
    } else if (flags & FLAG_UTF8_ENCODING) != 0 {
        String::from_utf8_lossy(raw_name).into_owned()
    } else {
        decode_cp437(raw_name)
    };
    Ok((effective_name, rel_local_off))
}

struct RawCdEntry {
    effective_name: String,
    central_header_start: u64,
    local_header_start: u64,
}

struct RawCdSummary {
    cd_start: u64,
    archive_offset: u64,
    min_cd_region_start: u64,
    masked_cd_region: Vec<u8>,
    zip_end: u64,
    total_entries: usize,
    entries: Vec<RawCdEntry>,
}

/// Reader wrapper that pins `ZipArchive::new` strictly to the pre-validated, sanitized Central
/// Directory slice `[min_cd_region_start .. zip_end)` while `cd_only_phase` is `true` (`F-025`).
///
/// During `cd_only_phase`:
/// - Virtual EOF is clamped to `zip_end`.
/// - All bytes below `min_cd_region_start` read as `0x00`.
/// - Bytes in `[min_cd_region_start .. zip_end)` are served directly from the validated in-memory
///   `masked_cd_region` (preserving benign CD entry comments verbatim for `0x6375` Unicode Comment
///   CRC validation per `F-082`, zeroing ZIP64 extensible data sectors and EOCD archive comments,
///   and verifying `EOCD_SIG` appears at `eocd_abs` ONLY across the entire region).
///
/// This makes it impossible for `zip 7.4.0`'s retry loop (`read.rs:683-741`) to discover or
/// allocate any earlier or embedded End of Central Directory before our identity checks run.
/// Once `ZipArchive::new` succeeds and its `central_directory_start()`, `offset()`, and per-entry
/// offsets match 1-to-1, `cd_only_phase` is flipped to `false` so local file payloads read from disk.
struct CdPinnedReader {
    inner: File,
    min_cd_region_start: u64,
    masked_cd_region: Vec<u8>,
    zip_end: u64,
    file_len: u64,
    pos: u64,
    inner_synced: bool,
    cd_only_phase: Rc<Cell<bool>>,
}

impl CdPinnedReader {
    fn new(
        mut inner: File,
        min_cd_region_start: u64,
        masked_cd_region: Vec<u8>,
        zip_end: u64,
        file_len: u64,
        cd_only_phase: Rc<Cell<bool>>,
    ) -> io::Result<Self> {
        debug_assert_eq!(
            min_cd_region_start + masked_cd_region.len() as u64,
            zip_end
        );
        inner.seek(SeekFrom::Start(0))?;
        Ok(Self {
            inner,
            min_cd_region_start,
            masked_cd_region,
            zip_end,
            file_len,
            pos: 0,
            inner_synced: true,
            cd_only_phase,
        })
    }

    #[inline]
    fn active_len(&self) -> u64 {
        if self.cd_only_phase.get() {
            self.zip_end
        } else {
            self.file_len
        }
    }
}

impl Read for CdPinnedReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let limit = self.active_len();
        if self.pos >= limit || buf.is_empty() {
            return Ok(0);
        }
        let max_n = ((limit - self.pos) as usize).min(buf.len());

        if self.cd_only_phase.get() {
            self.inner_synced = false;
            let mut written = 0usize;
            if self.pos < self.min_cd_region_start {
                let zero_n = ((self.min_cd_region_start - self.pos) as usize).min(max_n);
                buf[..zero_n].fill(0);
                self.pos += zero_n as u64;
                written += zero_n;
            }
            if written < max_n {
                let region_off = (self.pos - self.min_cd_region_start) as usize;
                let avail = self.masked_cd_region.len().saturating_sub(region_off);
                let copy_n = (max_n - written).min(avail);
                buf[written..written + copy_n]
                    .copy_from_slice(&self.masked_cd_region[region_off..region_off + copy_n]);
                self.pos += copy_n as u64;
                written += copy_n;
            }
            return Ok(written);
        }

        if !self.inner_synced {
            self.inner.seek(SeekFrom::Start(self.pos))?;
            self.inner_synced = true;
        }
        let n = self.inner.read(&mut buf[..max_n])?;
        self.pos += n as u64;
        Ok(n)
    }
}

impl Seek for CdPinnedReader {
    fn seek(&mut self, style: SeekFrom) -> io::Result<u64> {
        let base_len = self.active_len();
        let target: i128 = match style {
            SeekFrom::Start(off) => off as i128,
            SeekFrom::End(off) => (base_len as i128) + (off as i128),
            SeekFrom::Current(off) => (self.pos as i128) + (off as i128),
        };
        if target < 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "seek before start of ZIP archive",
            ));
        }
        let target_u64 = target as u64;
        if self.cd_only_phase.get() {
            self.pos = target_u64;
            self.inner_synced = false;
            Ok(target_u64)
        } else {
            let new_pos = self.inner.seek(SeekFrom::Start(target_u64))?;
            self.pos = new_pos;
            self.inner_synced = true;
            Ok(new_pos)
        }
    }
}

/// Validates the raw ZIP Central Directory BEFORE `zip::ZipArchive::new` materializes a
/// name-keyed map (`F-025`, `F-074`).
///
/// - Locates the final EOCD record (permitting trailing bytes per `zip 7.4.0 spec.rs:664`).
/// - Enforces raw CD entry count (`<= max_entries`) and CD byte size (`<= MAX_CENTRAL_DIR_BYTES`).
/// - Decodes every filename with exact `zip 7.4.0` rules (UTF-8 flag, IBM CP437, Info-ZIP `0x7075`).
/// - Rejects exact duplicate effective names and normalized duplicate `.lua` paths.
/// - Records exact `cd_start`, `archive_offset`, `central_header_start`, and `local_header_start`
///   for 1-to-1 verification against `ZipArchive`.
fn validate_raw_zip_central_directory(
    file: &mut File,
    max_entries: usize,
) -> Result<(RawCdSummary, u64), LuaHostError> {
    let file_len = file.seek(SeekFrom::End(0))?;
    if file_len < 22 {
        return Err(LuaHostError::InvalidState(
            "file too small to be a valid ZIP archive".to_owned(),
        ));
    }

    let tail_len = file_len.min(22 + 65_535) as usize;
    let tail_start = file_len - tail_len as u64;
    file.seek(SeekFrom::Start(tail_start))?;
    let mut tail = vec![0u8; tail_len];
    file.read_exact(&mut tail)?;

    // Match `zip 7.4.0 spec.rs:650-667`: find the LAST EOCD whose comment fits within `file_len`.
    let mut eocd_rel: Option<usize> = None;
    for pos in (0..=(tail.len() - 22)).rev() {
        if tail[pos..pos + 4] == EOCD_SIG {
            let comment_len = read_u16_le(&tail, pos + 20) as usize;
            if pos + 22 + comment_len <= tail.len() {
                eocd_rel = Some(pos);
                break;
            }
        }
    }
    let eocd_rel = eocd_rel.ok_or_else(|| {
        LuaHostError::InvalidState("missing ZIP End of Central Directory record".to_owned())
    })?;
    let eocd = &tail[eocd_rel..eocd_rel + 22];
    let eocd_abs = tail_start + eocd_rel as u64;
    let comment_len = read_u16_le(eocd, 20) as u64;
    let zip_end = eocd_abs + 22 + comment_len;

    let disk_num = read_u16_le(eocd, 4);
    let cd_disk = read_u16_le(eocd, 6);
    let entries_disk_16 = read_u16_le(eocd, 8);
    let total_entries_16 = read_u16_le(eocd, 10);
    let cd_size_32 = read_u32_le(eocd, 12);
    let cd_offset_32 = read_u32_le(eocd, 16);

    // Match `zip 7.4.0` `spec.rs:386-388, 669`: `zip` activates ZIP64 EOCD parsing ONLY when the
    // classic EOCD total entry count (`0xFFFF`) or central directory offset (`0xFFFF_FFFF`) uses
    // its sentinel value.
    let zip_crate_uses_zip64 = total_entries_16 == 0xFFFF || cd_offset_32 == 0xFFFF_FFFF;
    let any_classic_sentinel = zip_crate_uses_zip64
        || disk_num == 0xFFFF
        || cd_disk == 0xFFFF
        || entries_disk_16 == 0xFFFF
        || cd_size_32 == 0xFFFF_FFFF;

    // Peek for an optional ZIP64 EOCD Locator immediately preceding EOCD.
    let mut peek_loc = [0u8; 20];
    let has_z64_locator = if eocd_abs >= 20 {
        file.seek(SeekFrom::Start(eocd_abs - 20))?;
        file.read_exact(&mut peek_loc)?;
        peek_loc[0..4] == ZIP64_LOC_SIG
    } else {
        false
    };

    let (total_entries, cd_size, rel_cd_offset, cd_end_anchor, z64_meta) =
        if any_classic_sentinel || has_z64_locator {
            // Reject any archive where preflight and `zip 7.4.0` would disagree on whether
            // classic EOCD or ZIP64 EOCD metadata governs (`F-025`).
            if !zip_crate_uses_zip64 {
                return Err(LuaHostError::InvalidState(
                    "ZIP64 locator or sentinel present without classic EOCD count/offset ZIP64 sentinel".to_owned(),
                ));
            }
            if eocd_abs < 20 || !has_z64_locator {
                return Err(LuaHostError::InvalidState(
                    "missing or truncated ZIP64 EOCD locator".to_owned(),
                ));
            }
            let loc_off = eocd_abs - 20;
            let loc_disk = read_u32_le(&peek_loc, 4);
            let z64_rel_off = read_u64_le(&peek_loc, 8);
            let loc_total_disks = read_u32_le(&peek_loc, 16);
            if loc_disk != 0 || loc_total_disks > 1 {
                return Err(LuaHostError::InvalidState(
                    "multi-disk ZIP64 archives are not supported".to_owned(),
                ));
            }
            if z64_rel_off.checked_add(56).is_none_or(|end| end > loc_off) {
                return Err(LuaHostError::InvalidState(
                    "ZIP64 EOCD offset out of bounds".to_owned(),
                ));
            }
            file.seek(SeekFrom::Start(z64_rel_off))?;
            let mut z64 = [0u8; 56];
            file.read_exact(&mut z64)?;
            if z64[0..4] != ZIP64_EOCD_SIG {
                return Err(LuaHostError::InvalidState(
                    "missing ZIP64 EOCD signature".to_owned(),
                ));
            }
            // Bound ZIP64 `record_size` & extensible data sector BEFORE `zip 7.4.0` `spec.rs:533`
            // allocates it, and forbid arbitrary unvalidated gaps before the ZIP64 locator (`F-025`).
            let z64_record_size = read_u64_le(&z64, 4);
            if z64_record_size < 44 {
                return Err(LuaHostError::InvalidState(format!(
                    "ZIP64 EOCD record_size {z64_record_size} is smaller than 44-byte minimum"
                )));
            }
            if z64_record_size > MAX_ZIP64_EOCD_RECORD_SIZE {
                return Err(LuaHostError::ArchiveLimitExceeded(format!(
                    "ZIP64 EOCD record_size {z64_record_size} exceeds limit of {MAX_ZIP64_EOCD_RECORD_SIZE} bytes"
                )));
            }
            let z64_total_len = 12u64.checked_add(z64_record_size).ok_or_else(|| {
                LuaHostError::InvalidState("ZIP64 EOCD record length overflow".to_owned())
            })?;
            let z64_end = z64_rel_off.checked_add(z64_total_len).ok_or_else(|| {
                LuaHostError::InvalidState("ZIP64 EOCD end offset overflow".to_owned())
            })?;
            if z64_end != loc_off {
                return Err(LuaHostError::InvalidState(
                    "ZIP64 EOCD record length does not meet ZIP64 locator".to_owned(),
                ));
            }
            let disk_num_64 = read_u32_le(&z64, 16);
            let cd_disk_64 = read_u32_le(&z64, 20);
            let entries_disk_64 = read_u64_le(&z64, 24);
            let total = read_u64_le(&z64, 32);
            let size = read_u64_le(&z64, 40);
            let offset = read_u64_le(&z64, 48);
            if disk_num_64 != 0 || cd_disk_64 != 0 || entries_disk_64 != total {
                return Err(LuaHostError::InvalidState(
                    "multi-disk or inconsistent ZIP64 archives are not supported".to_owned(),
                ));
            }
            // Every non-sentinel classic EOCD field MUST agree with ZIP64 EOCD metadata (`F-025`).
            let classic_matches_z64 = (disk_num == 0xFFFF || disk_num as u32 == disk_num_64)
                && (cd_disk == 0xFFFF || cd_disk as u32 == cd_disk_64)
                && (entries_disk_16 == 0xFFFF || entries_disk_16 as u64 == entries_disk_64)
                && (total_entries_16 == 0xFFFF || total_entries_16 as u64 == total)
                && (cd_size_32 == 0xFFFF_FFFF || cd_size_32 as u64 == size)
                && (cd_offset_32 == 0xFFFF_FFFF || cd_offset_32 as u64 == offset);
            if !classic_matches_z64 {
                return Err(LuaHostError::InvalidState(
                    "classic EOCD fields disagree with ZIP64 EOCD metadata".to_owned(),
                ));
            }
            let extensible_len = (z64_total_len - 56) as usize;
            (
                total,
                size,
                offset,
                z64_rel_off,
                Some((z64, extensible_len, peek_loc)),
            )
        } else {
            if disk_num != 0 || cd_disk != 0 || entries_disk_16 != total_entries_16 {
                return Err(LuaHostError::InvalidState(
                    "multi-disk or inconsistent ZIP archives are not supported".to_owned(),
                ));
            }
            (
                total_entries_16 as u64,
                cd_size_32 as u64,
                cd_offset_32 as u64,
                eocd_abs,
                None,
            )
        };

    if total_entries > max_entries as u64 {
        return Err(LuaHostError::ArchiveLimitExceeded(format!(
            "raw ZIP central directory declares {total_entries} entries, exceeding limit of {max_entries}"
        )));
    }
    if cd_size > MAX_CENTRAL_DIR_BYTES {
        return Err(LuaHostError::ArchiveLimitExceeded(format!(
            "ZIP central directory size {cd_size} exceeds limit of {MAX_CENTRAL_DIR_BYTES} bytes"
        )));
    }

    // Derive exact absolute `cd_start` and `archive_offset` (handles both normal offset=0 archives
    // and self-extracting / prepended-prefix archives consistently with `zip 7.4.0`).
    let cd_start = cd_end_anchor.checked_sub(cd_size).ok_or_else(|| {
        LuaHostError::InvalidState("ZIP central directory size exceeds EOCD offset".to_owned())
    })?;
    let archive_offset = cd_start.checked_sub(rel_cd_offset).ok_or_else(|| {
        LuaHostError::InvalidState("ZIP central directory offset inconsistent with EOCD".to_owned())
    })?;
    if z64_meta.is_some() && archive_offset != 0 {
        return Err(LuaHostError::InvalidState(
            "prepended-offset ZIP64 archives are not supported".to_owned(),
        ));
    }

    file.seek(SeekFrom::Start(cd_start))?;
    let mut cd_buf = vec![0u8; cd_size as usize];
    file.read_exact(&mut cd_buf)?;

    let expected_cap = total_entries as usize;
    let mut seen_exact: FxHashSet<String> =
        FxHashSet::with_capacity_and_hasher(expected_cap, Default::default());
    let mut seen_lua_norm: FxHashSet<String> =
        FxHashSet::with_capacity_and_hasher(expected_cap, Default::default());
    let mut entries = Vec::with_capacity(expected_cap);
    let mut cursor = 0usize;
    let mut walked = 0u64;

    while cursor < cd_buf.len() {
        walked += 1;
        if walked > max_entries as u64 {
            return Err(LuaHostError::ArchiveLimitExceeded(format!(
                "raw ZIP central directory contains more than {max_entries} entries"
            )));
        }
        if cursor + 46 > cd_buf.len() || cd_buf[cursor..cursor + 4] != CD_FILE_SIG {
            return Err(LuaHostError::InvalidState(format!(
                "corrupt ZIP central directory header at offset {cursor}"
            )));
        }
        let central_header_start = cd_start + cursor as u64;
        let flags = read_u16_le(&cd_buf, cursor + 8);
        let comp_size_32 = read_u32_le(&cd_buf, cursor + 20);
        let uncomp_size_32 = read_u32_le(&cd_buf, cursor + 24);
        let name_len = read_u16_le(&cd_buf, cursor + 28) as usize;
        let extra_len = read_u16_le(&cd_buf, cursor + 30) as usize;
        let comment_len_entry = read_u16_le(&cd_buf, cursor + 32) as usize;
        let rel_local_off_32 = read_u32_le(&cd_buf, cursor + 42);

        let name_start = cursor + 46;
        let extra_start = name_start.checked_add(name_len).ok_or_else(|| {
            LuaHostError::InvalidState("ZIP central directory header length overflow".to_owned())
        })?;
        let extra_end = extra_start.checked_add(extra_len).ok_or_else(|| {
            LuaHostError::InvalidState("ZIP central directory header length overflow".to_owned())
        })?;
        let header_end = extra_end.checked_add(comment_len_entry).ok_or_else(|| {
            LuaHostError::InvalidState("ZIP central directory header length overflow".to_owned())
        })?;
        if header_end > cd_buf.len() {
            return Err(LuaHostError::InvalidState(
                "truncated ZIP central directory header".to_owned(),
            ));
        }

        let raw_name = &cd_buf[name_start..extra_start];
        let extra = &cd_buf[extra_start..extra_end];
        let (effective_name, rel_local_off) = resolve_cd_entry_metadata(
            raw_name,
            flags,
            comp_size_32,
            uncomp_size_32,
            rel_local_off_32,
            extra,
        )?;
        let local_header_start = archive_offset.checked_add(rel_local_off).ok_or_else(|| {
            LuaHostError::InvalidState("ZIP local header offset overflow".to_owned())
        })?;
        if local_header_start >= cd_start && total_entries > 0 {
            return Err(LuaHostError::InvalidState(
                "ZIP local header offset points past central directory start".to_owned(),
            ));
        }
        // Preserve benign CD entry comments verbatim so Info-ZIP Unicode Comment (`0x6375`) CRC
        // validation in `zip 7.4.0` succeeds (`F-082`); embedded `EOCD_SIG` anywhere inside the
        // central directory region (including comments) is rejected below before `ZipArchive::new`.
        cursor = header_end;

        if !seen_exact.insert(effective_name.clone()) {
            return Err(LuaHostError::DuplicateArchiveEntry {
                path: normalize_path(&effective_name),
            });
        }
        if !effective_name.ends_with('/') && !effective_name.ends_with('\\') {
            let key = normalize_path(&effective_name);
            if key.to_ascii_lowercase().ends_with(".lua") && !seen_lua_norm.insert(key.clone()) {
                return Err(LuaHostError::DuplicateArchiveEntry { path: key });
            }
        }
        entries.push(RawCdEntry {
            effective_name,
            central_header_start,
            local_header_start,
        });
    }

    if walked != total_entries {
        return Err(LuaHostError::InvalidState(format!(
            "ZIP central directory entry count mismatch: header declared {total_entries}, walked {walked}"
        )));
    }

    // Build the exact contiguous sanitized metadata region `[cd_start .. zip_end)` served to
    // `ZipArchive::new` during `cd_only_phase` (`F-025`, `F-082`):
    // - Benign CD entry comments are preserved verbatim for `0x6375` Unicode Comment CRC checks;
    //   ZIP64 extensible data sector and EOCD archive comment are zeroed.
    // - Verify `EOCD_SIG` occurs at `eocd_abs` ONLY across the entire region (including CD entry
    //   comments, extra fields, filenames, and headers) so `zip 7.4.0`'s retry loop can never
    //   discover or allocate an embedded/nested directory.
    let z64_bytes = z64_meta
        .as_ref()
        .map_or(0usize, |(_, ext_len, _)| 56 + *ext_len + 20);
    let region_len = cd_buf.len() + z64_bytes + 22 + comment_len as usize;
    let mut masked_cd_region = Vec::with_capacity(region_len);
    masked_cd_region.extend_from_slice(&cd_buf);
    if let Some((z64, ext_len, loc)) = z64_meta {
        masked_cd_region.extend_from_slice(&z64);
        masked_cd_region.resize(masked_cd_region.len() + ext_len, 0);
        masked_cd_region.extend_from_slice(&loc);
    }
    let eocd_rel_in_region = masked_cd_region.len();
    masked_cd_region.extend_from_slice(eocd);
    masked_cd_region.resize(masked_cd_region.len() + comment_len as usize, 0);

    if cd_start + eocd_rel_in_region as u64 != eocd_abs
        || cd_start + masked_cd_region.len() as u64 != zip_end
    {
        return Err(LuaHostError::InvalidState(
            "ZIP central directory region bounds inconsistent with EOCD".to_owned(),
        ));
    }
    if masked_cd_region
        .windows(4)
        .enumerate()
        .any(|(idx, w)| idx != eocd_rel_in_region && w == EOCD_SIG)
    {
        return Err(LuaHostError::InvalidState(
            "unexpected embedded ZIP EOCD signature inside central directory region".to_owned(),
        ));
    }
    if z64_meta.is_none()
        && eocd_rel_in_region >= 20
        && masked_cd_region[eocd_rel_in_region - 20..eocd_rel_in_region - 16] == ZIP64_LOC_SIG
    {
        return Err(LuaHostError::InvalidState(
            "unexpected ZIP64 locator signature in non-ZIP64 central directory".to_owned(),
        ));
    }

    Ok((
        RawCdSummary {
            cd_start,
            archive_offset,
            min_cd_region_start: cd_start,
            masked_cd_region,
            zip_end,
            total_entries: expected_cap,
            entries,
        },
        file_len,
    ))
}

#[derive(Debug)]
enum Payload {
    Owned(Vec<u8>),
    Shared(Range<usize>),
}

trait SharedBytes: AsRef<[u8]> + std::fmt::Debug + Send + Sync {}
impl<T: AsRef<[u8]> + std::fmt::Debug + Send + Sync> SharedBytes for T {}

/// Immutable in-memory `scripts.zip` archive shared across parallel simulation workers via `Arc`.
///
/// Stores raw `&[u8]` byte payloads (never UTF-8 decoded) so files with Latin-1 comment bytes
/// (such as `scripts/easing.lua` containing byte `0xA9`) compile identically to native DST.
#[derive(Debug, Default)]
pub struct ScriptsArchive {
    entries: FxHashMap<String, Payload>,
    shared: Option<Box<dyn SharedBytes>>,
}

impl ScriptsArchive {
    /// Creates an empty archive (useful for unit tests that do not require `scripts.zip`).
    pub fn empty() -> Self {
        Self::default()
    }

    /// Creates an archive from pre-populated `(path, bytes)` entries (keys are normalized).
    pub fn from_entries(entries: FxHashMap<String, Vec<u8>>) -> Self {
        let mut normalized = FxHashMap::with_capacity_and_hasher(entries.len(), Default::default());
        for (k, v) in entries {
            normalized.insert(normalize_path(&k), Payload::Owned(v));
        }
        Self {
            entries: normalized,
            shared: None,
        }
    }

    /// Loads `.lua` scripts from a DST `scripts.zip` archive into memory while pinning the ZIP
    /// reader strictly to the pre-validated Central Directory (with exact CP437 / UTF-8 / `0x7075`
    /// effective-name decoding, `central_directory_start()` and per-entry offset verification,
    /// zero duplicate collapse, and bounded per-file & aggregate byte budgets).
    pub fn load_zip(path: &Path) -> Result<Self, LuaHostError> {
        Self::load_zip_with_limits(
            path,
            MAX_ARCHIVE_ENTRIES,
            MAX_SCRIPT_FILE_BYTES,
            MAX_ARCHIVE_TOTAL_BYTES,
        )
    }

    pub(crate) fn load_zip_with_limits(
        path: &Path,
        max_entries: usize,
        max_file_bytes: u64,
        max_total_bytes: u64,
    ) -> Result<Self, LuaHostError> {
        let mut file = File::open(path)?;
        let (raw_cd, file_len) = validate_raw_zip_central_directory(&mut file, max_entries)?;

        // Pin `ZipArchive::new` strictly to `[min_cd_region_start .. zip_end)` so it can NEVER
        // fall back to an earlier unvalidated directory before resource limits are checked (`F-025`).
        let cd_only_phase = Rc::new(Cell::new(true));
        let pinned = CdPinnedReader::new(
            file,
            raw_cd.min_cd_region_start,
            raw_cd.masked_cd_region,
            raw_cd.zip_end,
            file_len,
            Rc::clone(&cd_only_phase),
        )?;
        let mut archive = ZipArchive::new(pinned)?;

        if archive.central_directory_start() != raw_cd.cd_start {
            return Err(LuaHostError::InvalidState(format!(
                "ZIP reader central_directory_start {} disagreed with validated {}",
                archive.central_directory_start(),
                raw_cd.cd_start
            )));
        }
        if archive.offset() != raw_cd.archive_offset {
            return Err(LuaHostError::InvalidState(format!(
                "ZIP reader archive offset {} disagreed with validated {}",
                archive.offset(),
                raw_cd.archive_offset
            )));
        }
        let entry_count = archive.len();
        if entry_count != raw_cd.total_entries {
            return Err(LuaHostError::InvalidState(format!(
                "ZIP reader materialized {entry_count} entries vs {} in validated central directory",
                raw_cd.total_entries
            )));
        }
        if entry_count > max_entries {
            return Err(LuaHostError::ArchiveLimitExceeded(format!(
                "archive has {entry_count} entries, exceeding limit of {max_entries}"
            )));
        }

        // Now that the exact Central Directory has been verified 1-to-1, unlock local payload reads.
        cd_only_phase.set(false);

        let mut entries =
            FxHashMap::with_capacity_and_hasher(entry_count.min(max_entries), Default::default());
        let mut total_bytes: u64 = 0;

        for (i, expected) in raw_cd.entries.iter().enumerate() {
            let entry = archive.by_index(i)?;
            if entry.name() != expected.effective_name.as_str() {
                return Err(LuaHostError::InvalidState(format!(
                    "ZIP reader entry {i} name `{}` disagreed with validated central directory `{}`",
                    entry.name(),
                    expected.effective_name
                )));
            }
            if entry.central_header_start() != expected.central_header_start
                || entry.header_start() != expected.local_header_start
            {
                return Err(LuaHostError::InvalidState(format!(
                    "ZIP reader entry {i} offsets (cd={}, lfh={}) disagreed with validated (cd={}, lfh={})",
                    entry.central_header_start(),
                    entry.header_start(),
                    expected.central_header_start,
                    expected.local_header_start
                )));
            }
            if entry.is_dir() {
                continue;
            }
            let key = normalize_path(entry.name());
            if !key.to_ascii_lowercase().ends_with(".lua") {
                continue;
            }
            if entries.contains_key(&key) {
                return Err(LuaHostError::DuplicateArchiveEntry { path: key });
            }

            let remaining_total = max_total_bytes.saturating_sub(total_bytes);
            let read_limit = max_file_bytes.min(remaining_total);
            let cap_hint = (entry.size().min(read_limit) as usize).min(INITIAL_BUF_CAP_HINT);
            let mut buf = Vec::with_capacity(cap_hint);
            entry
                .take(read_limit.saturating_add(1))
                .read_to_end(&mut buf)?;

            let len = buf.len() as u64;
            if len > max_file_bytes {
                return Err(LuaHostError::ArchiveLimitExceeded(format!(
                    "entry `{key}` exceeds per-file limit of {max_file_bytes} bytes"
                )));
            }
            total_bytes = total_bytes
                .checked_add(len)
                .filter(|&sum| sum <= max_total_bytes)
                .ok_or_else(|| {
                    LuaHostError::ArchiveLimitExceeded(format!(
                        "archive exceeds aggregate uncompressed limit of {max_total_bytes} bytes at `{key}`"
                    ))
                })?;

            entries.insert(key, Payload::Owned(buf));
        }

        Ok(Self {
            entries,
            shared: None,
        })
    }

    /// Flatten a validated archive for a private worker mapping. No ZIP
    /// decoding or per-script body allocations are needed in child processes.
    pub fn write_flat(&self, mut out: impl Write) -> io::Result<()> {
        let write_len = |n: usize| {
            u32::try_from(n)
                .map(u32::to_le_bytes)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "oversized script archive"))
        };
        out.write_all(b"DSTSCR01")?;
        out.write_all(&write_len(self.len())?)?;
        for (name, payload) in self.iter() {
            out.write_all(&write_len(name.len())?)?;
            out.write_all(&write_len(payload.len())?)?;
            out.write_all(name.as_bytes())?;
            out.write_all(payload)?;
        }
        out.flush()
    }

    /// Own an immutable backing store for the entire archive lifetime. The
    /// directory contains normalized keys and checked offsets only. The caller
    /// owns the OS mapping implementation, keeping this crate free of unsafe.
    pub fn from_shared_bytes(
        backing: impl AsRef<[u8]> + std::fmt::Debug + Send + Sync + 'static,
    ) -> Result<Self, LuaHostError> {
        let bytes = backing.as_ref();
        let bad = || LuaHostError::InvalidState("invalid flat scripts archive".into());
        if bytes.len() < 12 || &bytes[..8] != b"DSTSCR01" {
            return Err(bad());
        }
        let count = read_u32_le(bytes, 8) as usize;
        if count > MAX_ARCHIVE_ENTRIES {
            return Err(bad());
        }
        let mut entries = FxHashMap::default();
        let mut cursor = 12usize;
        let mut total = 0u64;
        for _ in 0..count {
            if bytes.len() - cursor < 8 {
                return Err(bad());
            }
            let name_len = read_u32_le(bytes, cursor) as usize;
            let len = read_u32_le(bytes, cursor + 4) as usize;
            cursor += 8;
            total += len as u64;
            if name_len > 4 * u16::MAX as usize
                || len as u64 > MAX_SCRIPT_FILE_BYTES
                || total > MAX_ARCHIVE_TOTAL_BYTES
                || name_len > bytes.len() - cursor
            {
                return Err(bad());
            }
            let name = std::str::from_utf8(&bytes[cursor..cursor + name_len]).map_err(|_| bad())?;
            cursor += name_len;
            if len > bytes.len() - cursor || normalize_path(name) != name {
                return Err(bad());
            }
            let payload = Payload::Shared(cursor..cursor + len);
            if entries.insert(name.to_owned(), payload).is_some() {
                return Err(LuaHostError::DuplicateArchiveEntry {
                    path: name.to_owned(),
                });
            }
            cursor += len;
        }
        if cursor != bytes.len() {
            return Err(bad());
        }
        Ok(Self {
            entries,
            shared: Some(Box::new(backing)),
        })
    }

    fn slice<'a>(&'a self, payload: &'a Payload) -> &'a [u8] {
        match payload {
            Payload::Owned(bytes) => bytes,
            Payload::Shared(range) => {
                let storage = self
                    .shared
                    .as_deref()
                    .expect("shared directory owns its mapping");
                &storage.as_ref()[range.clone()]
            }
        }
    }

    /// Number of `.lua` script files stored in this archive.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Iterates over all normalized archive paths and their raw byte slices.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &[u8])> {
        self.entries.iter().map(|(k, v)| (k.as_str(), self.slice(v)))
    }

    /// Returns raw bytes for an exact or relative script path (with or without `scripts/` prefix
    /// or `.lua` suffix).
    pub fn get(&self, rel_path: &str) -> Option<&[u8]> {
        self.resolve_path(rel_path).map(|(_, bytes)| bytes)
    }

    /// Returns whether a script or file path exists in the archive.
    pub fn exists(&self, rel_path: &str) -> bool {
        self.resolve_path(rel_path).is_some()
    }

    /// Resolves a path or Lua module name to `(canonical_path, raw_bytes)`.
    pub fn resolve_path(&self, raw_path: &str) -> Option<(&str, &[u8])> {
        let norm = normalize_path(raw_path);
        if let Some((k, v)) = self.entries.get_key_value(&norm) {
            return Some((k.as_str(), self.slice(v)));
        }

        if !norm.ends_with(".lua") {
            let with_ext = format!("{norm}.lua");
            if let Some((k, v)) = self.entries.get_key_value(&with_ext) {
                return Some((k.as_str(), self.slice(v)));
            }
        }

        if !norm.starts_with("scripts/") {
            let with_prefix = format!("scripts/{norm}");
            if let Some((k, v)) = self.entries.get_key_value(&with_prefix) {
                return Some((k.as_str(), self.slice(v)));
            }
            if !with_prefix.ends_with(".lua") {
                let with_both = format!("{with_prefix}.lua");
                if let Some((k, v)) = self.entries.get_key_value(&with_both) {
                    return Some((k.as_str(), self.slice(v)));
                }
            }
        }

        None
    }

    /// Resolves a Lua `require(...)` module name (converting `.` to `/`) and rejects
    /// precompiled bytecode (Lua 5.1 `\x1bLua` and LuaJIT `\x1bLJ`).
    pub fn resolve_module(&self, modname: &str) -> Result<Option<(&str, &[u8])>, LuaHostError> {
        let trimmed = modname.trim();
        let slash_path = if let Some(stem) = trimmed.strip_suffix(".lua") {
            format!("{}.lua", stem.replace('.', "/"))
        } else {
            trimmed.replace('.', "/")
        };

        let found = self
            .resolve_path(trimmed)
            .or_else(|| self.resolve_path(&slash_path));

        match found {
            Some((canon, bytes)) => {
                if is_lua_bytecode(bytes) {
                    return Err(LuaHostError::UnsupportedBytecode {
                        path: canon.to_owned(),
                    });
                }
                Ok(Some((canon, bytes)))
            }
            None => Ok(None),
        }
    }

    /// Resolves a file path for `kleiloadlua` / `loadfile` and rejects precompiled bytecode.
    pub fn load_lua_bytes(&self, path: &str) -> Result<(&str, &[u8]), LuaHostError> {
        let (canon, bytes) = self
            .resolve_path(path)
            .ok_or_else(|| LuaHostError::ScriptNotFound {
                path: path.to_owned(),
            })?;
        if is_lua_bytecode(bytes) {
            return Err(LuaHostError::UnsupportedBytecode {
                path: canon.to_owned(),
            });
        }
        Ok((canon, bytes))
    }
}

/// Returns `true` if `bytes` begins with a supported VM precompiled bytecode signature:
/// standard PUC Lua (`\x1bLua`) or LuaJIT (`\x1bLJ`).
#[inline]
pub fn is_lua_bytecode(bytes: &[u8]) -> bool {
    bytes.starts_with(b"\x1bLua") || bytes.starts_with(b"\x1bLJ")
}

/// Normalizes slashes and leading `./` or `/` so lookups match `scripts.zip` keys uniformly.
pub fn normalize_path(path: &str) -> String {
    let mut s = path.trim().replace('\\', "/");
    while let Some(stripped) = s.strip_prefix("./") {
        s = stripped.to_owned();
    }
    while let Some(stripped) = s.strip_prefix('/') {
        s = stripped.to_owned();
    }
    while s.contains("//") {
        s = s.replace("//", "/");
    }
    s
}

#[cfg(test)]
mod shared_tests {
    use super::*;

    #[test]
    fn mapped_archive_borrows_payload_and_rejects_truncation() {
        let archive = ScriptsArchive::from_entries(
            [
                ("scripts/a.lua".into(), vec![0xa9, 2]),
                ("b.lua".into(), vec![3]),
            ]
            .into_iter()
            .collect(),
        );
        let mut bytes = Vec::new();
        archive.write_flat(&mut bytes).unwrap();
        for n in 0..bytes.len() {
            assert!(ScriptsArchive::from_shared_bytes(bytes[..n].to_vec()).is_err());
        }
        let range = bytes.as_ptr_range();
        let mapped = ScriptsArchive::from_shared_bytes(bytes).unwrap();
        assert_eq!(mapped.get("a"), Some(&[0xa9, 2][..]));
        assert_eq!(mapped.get("b"), Some(&[3][..]));
        assert!(mapped
            .iter()
            .all(|(_, script)| range.contains(&script.as_ptr())));
    }
}
