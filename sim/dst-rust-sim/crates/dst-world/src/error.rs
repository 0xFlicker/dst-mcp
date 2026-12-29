use std::path::PathBuf;
use thiserror::Error;

/// Errors returned by `dst-world` codecs, loaders, and spatial/terrain subsystems.
#[derive(Debug, Error)]
pub enum WorldError {
    #[error("I/O error on {path:?}: {source}")]
    Io {
        path: Option<PathBuf>,
        #[source]
        source: std::io::Error,
    },

    #[error("base64 decode error: {0}")]
    Base64(#[from] base64::DecodeError),

    #[error("zlib inflate/deflate error: {0}")]
    Zlib(String),

    #[error("invalid Klei header or envelope: {0}")]
    InvalidEnvelope(String),

    #[error("invalid VRSN map grid: {0}")]
    InvalidVrsnGrid(String),

    #[error("invalid GroundCreep buffer: {0}")]
    InvalidGroundCreep(String),

    #[error("invalid UserSession binary format: {0}")]
    InvalidUserSession(String),

    #[error("DST Lua save parse error: {0}")]
    SaveParse(String),

    #[error("ZIP archive error: {0}")]
    Zip(#[from] zip::result::ZipError),

    #[error("NumPy .npy/.npz error: {0}")]
    Npz(String),

    #[error("DSTCA001 combat arena binary error: {0}")]
    ArenaBin(String),

    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("arena index {index} out of bounds (bank has {count} arenas)")]
    ArenaIndexOutOfBounds { index: usize, count: usize },
}

impl WorldError {
    pub fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Self::Io {
            path: Some(path.into()),
            source,
        }
    }
}
