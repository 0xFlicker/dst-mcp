use crate::error::LuaHostError;
use rustc_hash::FxHashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use zip::ZipArchive;

/// Maximum number of ZIP entries permitted in a loaded `scripts.zip` archive.
pub const MAX_ARCHIVE_ENTRIES: usize = 16_384;
/// Maximum uncompressed byte size permitted for a single `.lua` entry (`8 MiB`).
pub const MAX_SCRIPT_FILE_BYTES: u64 = 8 * 1024 * 1024;
/// Maximum aggregate uncompressed `.lua` bytes permitted across an entire archive (`128 MiB`).
pub const MAX_ARCHIVE_TOTAL_BYTES: u64 = 128 * 1024 * 1024;
/// Cap on untrusted ZIP header `size()` used solely as an initial `Vec` allocation hint.
const INITIAL_BUF_CAP_HINT: usize = 256 * 1024;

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

    /// Loads `.lua` scripts from a DST `scripts.zip` archive into memory while enforcing strict
    /// entry-count, per-file, and aggregate uncompressed byte budgets (independent of untrusted
    /// ZIP metadata) and rejecting colliding normalized paths.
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
        let file = File::open(path)?;
        let mut archive = ZipArchive::new(file)?;
        let entry_count = archive.len();
        if entry_count > max_entries {
            return Err(LuaHostError::ArchiveLimitExceeded(format!(
                "archive has {entry_count} entries, exceeding limit of {max_entries}"
            )));
        }

        let mut entries =
            FxHashMap::with_capacity_and_hasher(entry_count.min(max_entries), Default::default());
        let mut total_bytes: u64 = 0;

        for i in 0..entry_count {
            let entry = archive.by_index(i)?;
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

        // Try adding `.lua` if absent
        if !norm.ends_with(".lua") {
            let with_ext = format!("{norm}.lua");
            if let Some((k, v)) = self.entries.get_key_value(&with_ext) {
                return Some((k.as_str(), v.as_slice()));
            }
        }

        // Try prepending `scripts/` if absent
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
