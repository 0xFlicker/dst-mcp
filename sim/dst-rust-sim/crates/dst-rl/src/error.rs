use std::path::PathBuf;
use thiserror::Error;

/// Errors returned by `dst-rl` zero-cheat adapters, isolated Lua policy sandboxes,
/// MapUNet oracles, and vectorized `SimPool`.
#[derive(Debug, Error)]
pub enum RlError {
    #[error("I/O error on {path:?}: {source}")]
    Io {
        path: Option<PathBuf>,
        #[source]
        source: std::io::Error,
    },

    #[error("isolated client Lua policy error: {0}")]
    Lua(String),

    #[error("policy script or weight error: {0}")]
    Policy(String),

    #[error("MapUNet oracle error: {0}")]
    MapOracle(String),

    #[error("HTTP transport error: {0}")]
    Http(String),

    #[error("non-loopback MapUNet endpoint rejected: {0}")]
    NonLoopbackEndpoint(String),

    #[error("JSON serialization/deserialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("world error: {0}")]
    World(#[from] dst_world::WorldError),

    #[error("replay error: {0}")]
    Replay(#[from] dst_replay::ReplayError),

    #[error("simulation error: {0}")]
    Sim(String),

    #[error("invalid argument: {0}")]
    InvalidArg(String),

    #[error("invalid pool configuration or index: {0}")]
    Pool(String),
}

impl From<dst_sim::SimError> for RlError {
    fn from(err: dst_sim::SimError) -> Self {
        Self::Sim(err.to_string())
    }
}

impl RlError {
    pub fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Self::Io {
            path: Some(path.into()),
            source,
        }
    }
}

impl From<mlua::Error> for RlError {
    fn from(err: mlua::Error) -> Self {
        Self::Lua(err.to_string())
    }
}
