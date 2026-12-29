use crate::error::LuaHostError;
use rustc_hash::FxHashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use zip::ZipArchive;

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

    /// Loads an entire DST `scripts.zip` archive into memory.
    pub fn load_zip(path: &Path) -> Result<Self, LuaHostError> {
        let file = File::open(path)?;
        let mut archive = ZipArchive::new(file)?;
        let mut entries = FxHashMap::with_capacity_and_hasher(archive.len(), Default::default());

        for i in 0..archive.len() {
            let mut entry = archive.by_index(i)?;
            if entry.is_dir() {
                continue;
            }
            let key = normalize_path(entry.name());
            let mut buf = Vec::with_capacity(entry.size() as usize);
            entry.read_to_end(&mut buf)?;
            entries.insert(key, buf);
        }

        Ok(Self { entries })
    }

    /// Number of files stored in this archive.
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
    /// precompiled bytecode (such as legacy 32-bit `scripts/nis/xbnyn.lua`).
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

/// Returns `true` if `bytes` begins with the Lua precompiled bytecode signature (`\x1bLua`).
#[inline]
pub fn is_lua_bytecode(bytes: &[u8]) -> bool {
    bytes.starts_with(b"\x1bLua")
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
