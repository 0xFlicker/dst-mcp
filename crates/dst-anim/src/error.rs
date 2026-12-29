use std::path::PathBuf;
use thiserror::Error;

/// Errors returned while loading or parsing DST `anim.bin` v4 / `build.bin` v6 archives.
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
}
