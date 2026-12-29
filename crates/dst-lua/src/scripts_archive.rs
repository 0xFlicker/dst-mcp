use crate::error::LuaHostError;
use rustc_hash::{FxHashMap, FxHashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use zip::ZipArchive;

/// Maximum number of raw ZIP central-directory entries permitted in a loaded `scripts.zip`.
pub const MAX_ARCHIVE_ENTRIES: usize = 16_384;
/// Maximum uncompressed byte size permitted for a single `.lua` entry (`8 MiB`).
pub const MAX_SCRIPT_FILE_BYTES: u64 = 8 * 1024 * 1024;
/// Maximum aggregate uncompressed `.lua` bytes permitted across an entire archive (`128 MiB`).
pub const MAX_ARCHIVE_TOTAL_BYTES: u64 = 128 * 1024 * 1024;
/// Maximum ZIP Central Directory byte length read during raw pre-validation (`32 MiB`).
const MAX_CENTRAL_DIR_BYTES: u64 = 32 * 1024 * 1024;
/// Cap on untrusted ZIP header `size()` used solely as an initial `Vec` allocation hint.
const INITIAL_BUF_CAP_HINT: usize = 256 * 1024;

const EOCD_SIG: [u8; 4] = [0x50, 0x4b, 0x05, 0x06];
const ZIP64_LOC_SIG: [u8; 4] = [0x50, 0x4b, 0x06, 0x07];
const ZIP64_EOCD_SIG: [u8; 4] = [0x50, 0x4b, 0x06, 0x06];
const CD_FILE_SIG: [u8; 4] = [0x50, 0x4b, 0x01, 0x02];
/// Info-ZIP Unicode Path Extra Field tag (APPNOTE 4.6.9, applied by `zip 7.4.0` `read.rs:1681`).
const EXTRA_TAG_UNICODE_PATH: u16 = 0x7075;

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

/// Resolves the effective filename for a Central Directory entry matching `zip 7.4.0`
/// (`read.rs:1681-1688`), applying valid Info-ZIP Unicode Path (`0x7075`) extra fields when
/// their version == 1 and CRC32 matches `raw_name`.
fn resolve_effective_cd_name(raw_name: &[u8], extra: &[u8]) -> Result<String, LuaHostError> {
    let mut pos = 0usize;
    let mut unicode_override: Option<String> = None;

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
        }
    }

    if let Some(name) = unicode_override {
        return Ok(name);
    }
    Ok(String::from_utf8_lossy(raw_name).into_owned())
}

struct RawCdSummary {
    total_entries: usize,
    effective_names: Vec<String>,
}

/// Validates the raw ZIP Central Directory BEFORE `zip::ZipArchive::new` materializes a
/// name-keyed map (which in `zip 7.4.0` applies Unicode Path `0x7075` overrides, collapses
/// identical effective filenames in `read.rs:71`, and may retry earlier EOCD directories on
/// parse failure — `F-025`).
///
/// Returns a [`RawCdSummary`] that is cross-checked 1-to-1 against the materialized `ZipArchive`
/// immediately after `ZipArchive::new(file)` so no directory fallback or silent collapse can occur.
fn validate_raw_zip_central_directory(
    file: &mut File,
    max_entries: usize,
) -> Result<RawCdSummary, LuaHostError> {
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

    // Locate End of Central Directory (EOCD) scanning backwards from the end of the file.
    // Also detect multiple EOCD candidates matching file end to prevent ambiguous fallback directories.
    let mut eocd_candidates: Vec<usize> = Vec::new();
    for pos in (0..=(tail.len() - 22)).rev() {
        if tail[pos..pos + 4] == EOCD_SIG {
            let comment_len = read_u16_le(&tail, pos + 20) as usize;
            if pos + 22 + comment_len == tail.len() {
                eocd_candidates.push(pos);
            }
        }
    }
    if eocd_candidates.is_empty() {
        return Err(LuaHostError::InvalidState(
            "missing ZIP End of Central Directory record".to_owned(),
        ));
    }
    if eocd_candidates.len() > 1 {
        return Err(LuaHostError::InvalidState(
            "ambiguous ZIP archive contains multiple End of Central Directory records".to_owned(),
        ));
    }
    let eocd_rel = eocd_candidates[0];
    let eocd = &tail[eocd_rel..eocd_rel + 22];
    let eocd_abs = tail_start + eocd_rel as u64;

    let disk_num = read_u16_le(eocd, 4);
    let cd_disk = read_u16_le(eocd, 6);
    let entries_disk_16 = read_u16_le(eocd, 8);
    let total_entries_16 = read_u16_le(eocd, 10);
    let cd_size_32 = read_u32_le(eocd, 12);
    let cd_offset_32 = read_u32_le(eocd, 16);

    let needs_zip64 = disk_num == 0xFFFF
        || cd_disk == 0xFFFF
        || entries_disk_16 == 0xFFFF
        || total_entries_16 == 0xFFFF
        || cd_size_32 == 0xFFFF_FFFF
        || cd_offset_32 == 0xFFFF_FFFF;

    let (total_entries, cd_size, cd_offset) = if needs_zip64 {
        if eocd_abs < 20 {
            return Err(LuaHostError::InvalidState(
                "truncated ZIP64 EOCD locator".to_owned(),
            ));
        }
        file.seek(SeekFrom::Start(eocd_abs - 20))?;
        let mut loc = [0u8; 20];
        file.read_exact(&mut loc)?;
        if loc[0..4] != ZIP64_LOC_SIG {
            return Err(LuaHostError::InvalidState(
                "missing ZIP64 EOCD locator signature".to_owned(),
            ));
        }
        let z64_off = read_u64_le(&loc, 8);
        if z64_off.checked_add(56).is_none_or(|end| end > file_len) {
            return Err(LuaHostError::InvalidState(
                "ZIP64 EOCD offset out of bounds".to_owned(),
            ));
        }
        file.seek(SeekFrom::Start(z64_off))?;
        let mut z64 = [0u8; 56];
        file.read_exact(&mut z64)?;
        if z64[0..4] != ZIP64_EOCD_SIG {
            return Err(LuaHostError::InvalidState(
                "missing ZIP64 EOCD signature".to_owned(),
            ));
        }
        let total = read_u64_le(&z64, 32);
        let size = read_u64_le(&z64, 40);
        let offset = read_u64_le(&z64, 48);
        (total, size, offset)
    } else {
        if disk_num != 0 || cd_disk != 0 {
            return Err(LuaHostError::InvalidState(
                "multi-disk ZIP archives are not supported".to_owned(),
            ));
        }
        (
            total_entries_16 as u64,
            cd_size_32 as u64,
            cd_offset_32 as u64,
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
    if cd_offset.checked_add(cd_size).is_none_or(|end| end > file_len) {
        return Err(LuaHostError::InvalidState(
            "ZIP central directory exceeds file length".to_owned(),
        ));
    }

    file.seek(SeekFrom::Start(cd_offset))?;
    let mut cd_buf = vec![0u8; cd_size as usize];
    file.read_exact(&mut cd_buf)?;

    let expected_cap = total_entries as usize;
    let mut seen_exact: FxHashSet<String> =
        FxHashSet::with_capacity_and_hasher(expected_cap, Default::default());
    let mut seen_lua_norm: FxHashSet<String> =
        FxHashSet::with_capacity_and_hasher(expected_cap, Default::default());
    let mut effective_names = Vec::with_capacity(expected_cap);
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
        let name_len = read_u16_le(&cd_buf, cursor + 28) as usize;
        let extra_len = read_u16_le(&cd_buf, cursor + 30) as usize;
        let comment_len = read_u16_le(&cd_buf, cursor + 32) as usize;
        let name_start = cursor + 46;
        let extra_start = name_start.checked_add(name_len).ok_or_else(|| {
            LuaHostError::InvalidState("ZIP central directory header length overflow".to_owned())
        })?;
        let extra_end = extra_start.checked_add(extra_len).ok_or_else(|| {
            LuaHostError::InvalidState("ZIP central directory header length overflow".to_owned())
        })?;
        let header_end = extra_end.checked_add(comment_len).ok_or_else(|| {
            LuaHostError::InvalidState("ZIP central directory header length overflow".to_owned())
        })?;
        if header_end > cd_buf.len() {
            return Err(LuaHostError::InvalidState(
                "truncated ZIP central directory header".to_owned(),
            ));
        }

        let raw_name = &cd_buf[name_start..extra_start];
        let extra = &cd_buf[extra_start..extra_end];
        let effective_name = resolve_effective_cd_name(raw_name, extra)?;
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
        effective_names.push(effective_name);
    }

    if walked != total_entries {
        return Err(LuaHostError::InvalidState(format!(
            "ZIP central directory entry count mismatch: header declared {total_entries}, walked {walked}"
        )));
    }

    file.seek(SeekFrom::Start(0))?;
    Ok(RawCdSummary {
        total_entries: expected_cap,
        effective_names,
    })
}

/// Immutable in-memory `scripts.zip` archive shared across parallel simulation workers via `Arc`.
///
/// Stores raw `&[u8]` byte payloads (never UTF-8 decoded) so files with Latin-1 comment bytes
/// (such as `scripts/easing.lua` containing byte `0xA9`) compile identically to native DST.
#[derive(Debug, Default)]
pub struct ScriptsArchive {
    entries: FxHashMap<String, Vec<u8>>,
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
            normalized.insert(normalize_path(&k), v);
        }
        Self {
            entries: normalized,
        }
    }

    /// Loads `.lua` scripts from a DST `scripts.zip` archive into memory while validating the
    /// exact raw Central Directory (including Info-ZIP `0x7075` Unicode Path effective names),
    /// cross-checking 1-to-1 against the materialized `ZipArchive` (so zero entries are silently
    /// collapsed or loaded from an alternate directory), and enforcing bounded byte budgets.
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
        let raw_cd = validate_raw_zip_central_directory(&mut file, max_entries)?;

        let mut archive = ZipArchive::new(file)?;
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

        let mut entries =
            FxHashMap::with_capacity_and_hasher(entry_count.min(max_entries), Default::default());
        let mut total_bytes: u64 = 0;

        for (i, expected_name) in raw_cd.effective_names.iter().enumerate() {
            let entry = archive.by_index(i)?;
            if entry.name() != expected_name.as_str() {
                return Err(LuaHostError::InvalidState(format!(
                    "ZIP reader entry {i} name `{}` disagreed with validated central directory `{expected_name}`",
                    entry.name()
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

            entries.insert(key, buf);
        }

        Ok(Self { entries })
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
        self.entries.iter().map(|(k, v)| (k.as_str(), v.as_slice()))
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
            return Some((k.as_str(), v.as_slice()));
        }

        if !norm.ends_with(".lua") {
            let with_ext = format!("{norm}.lua");
            if let Some((k, v)) = self.entries.get_key_value(&with_ext) {
                return Some((k.as_str(), v.as_slice()));
            }
        }

        if !norm.starts_with("scripts/") {
            let with_prefix = format!("scripts/{norm}");
            if let Some((k, v)) = self.entries.get_key_value(&with_prefix) {
                return Some((k.as_str(), v.as_slice()));
            }
            if !with_prefix.ends_with(".lua") {
                let with_both = format!("{with_prefix}.lua");
                if let Some((k, v)) = self.entries.get_key_value(&with_both) {
                    return Some((k.as_str(), v.as_slice()));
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
