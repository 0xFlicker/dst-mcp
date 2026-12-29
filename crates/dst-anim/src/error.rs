use std::path::PathBuf;
use thiserror::Error;

use crate::facing::Facing;

/// Errors returned while loading, parsing, or stepping DST `anim.bin` v4 / `build.bin` v6 archives.
#[derive(Debug, Error)]
pub enum AnimError {
    #[error("I/O error reading {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("ZIP archive error in {context}: {source}")]
    Zip {
        context: String,
        #[source]
        source: zip::result::ZipError,
    },

    #[error("invalid binary magic: expected {expected:?}, got {found:?}")]
    BadMagic { expected: [u8; 4], found: [u8; 4] },

    #[error("unsupported {kind} version {version} (expected {expected})")]
    UnsupportedVersion {
        kind: &'static str,
        version: u32,
        expected: u32,
    },

    #[error("unexpected EOF at byte offset {offset} (needed {needed} bytes, total {total})")]
    UnexpectedEof {
        offset: usize,
        needed: usize,
        total: usize,
    },

    #[error("trailing unconsumed bytes in {kind}: consumed {consumed} of {total} bytes")]
    TrailingBytes {
        kind: &'static str,
        consumed: usize,
        total: usize,
    },

    #[error("{kind} header count mismatch for {field}: header={header}, parsed={parsed}")]
    CountMismatch {
        kind: &'static str,
        field: &'static str,
        header: u32,
        parsed: u32,
    },

    #[error("{kind} hash table mismatch for {name:?}: expected 0x{expected:08x}, computed 0x{computed:08x}")]
    HashMismatch {
        kind: &'static str,
        name: String,
        expected: u32,
        computed: u32,
    },

    #[error("{kind} field {field} value {value} exceeds safety limit {limit}")]
    LimitExceeded {
        kind: &'static str,
        field: &'static str,
        value: u64,
        limit: u64,
    },

    #[error("{kind} failed to allocate {count} entries for {field}")]
    AllocationFailed {
        kind: &'static str,
        field: &'static str,
        count: usize,
    },

    #[error("decompressed entry {context} exceeded {limit}-byte safety cap")]
    DecompressionLimitExceeded { context: String, limit: u64 },

    #[error("aggregate archive decompression exceeded {limit}-byte budget while reading {context}")]
    AggregateBudgetExceeded { context: String, limit: u64 },

    #[error(
        "missing animation clip during {scenario}: bank={bank_name:?} (0x{bank_hash:08x}), anim={anim_name:?} (0x{anim_hash:08x}), facing={facing:?}"
    )]
    MissingClip {
        bank_hash: u32,
        bank_name: Option<String>,
        anim_hash: u32,
        anim_name: Option<String>,
        facing: Facing,
        scenario: &'static str,
    },
}
