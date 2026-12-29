use thiserror::Error;

/// Errors returned by [`crate::ScriptsArchive`] and [`crate::DstLuaHost`].
#[derive(Debug, Error)]
pub enum LuaHostError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("ZIP archive error: {0}")]
    Zip(#[from] zip::result::ZipError),

    #[error("unsupported precompiled Lua bytecode in scripts archive: {path}")]
    UnsupportedBytecode { path: String },

    #[error("script not found in scripts archive: {path}")]
    ScriptNotFound { path: String },

    #[error("scripts archive limit exceeded: {0}")]
    ArchiveLimitExceeded(String),

    #[error("duplicate normalized path in scripts archive: {path}")]
    DuplicateArchiveEntry { path: String },

    #[error("missing animation clip on entity guid={guid} prefab={prefab:?}: {source}")]
    MissingAnimation {
        guid: u32,
        prefab: String,
        #[source]
        source: dst_anim::AnimError,
    },

    #[error("Lua error: {0}")]
    Lua(#[from] mlua::Error),

    #[error("missing host-to-Lua callback global `{0}`")]
    MissingCallback(&'static str),

    #[error("invalid host state: {0}")]
    InvalidState(String),
}
