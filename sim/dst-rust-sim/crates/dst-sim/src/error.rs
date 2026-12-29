use dst_anim::AnimError;
use dst_core::Guid;
use dst_lua::LuaHostError;
use dst_replay::ReplayError;
use dst_world::WorldError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SimError {
    #[error("Lua host error: {0}")]
    Lua(#[from] LuaHostError),
    #[error("mlua runtime error: {0}")]
    Mlua(#[from] mlua::Error),
    #[error("World error: {0}")]
    World(#[from] WorldError),
    #[error("Animation error: {0}")]
    Anim(#[from] AnimError),
    #[error("Replay error: {0}")]
    Replay(#[from] ReplayError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Invalid simulation configuration: {0}")]
    InvalidConfig(String),
    #[error("Entity {0} not found or invalid")]
    MissingEntity(Guid),
    #[error("Bullet3 backend requested, but `dst-sim` was compiled without `--features bullet3`")]
    Bullet3NotEnabled,
}
