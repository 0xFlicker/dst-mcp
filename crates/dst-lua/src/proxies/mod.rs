pub mod anim;
pub mod entity;
pub mod network;
pub mod physics;
pub mod sim;
pub mod stubs;
pub mod transform;
pub mod world;

use crate::host::HostState;
use mlua::Lua;
use std::cell::RefCell;
use std::rc::Rc;

/// Registers all Tier-1 and Tier-2 `Lunar<T>` classes and native singletons onto `lua`.
pub fn register_all_proxies(lua: &Lua, state: &Rc<RefCell<HostState>>) -> mlua::Result<()> {
    stubs::register_tier2_stubs(lua, state)?;
    anim::register_anim_state(lua, state)?;
    physics::register_physics(lua, state)?;
    world::register_world_proxies(lua, state)?;
    transform::register_transform(lua, state)?;
    network::register_network_proxies(lua, state)?;
    entity::register_entity(lua, state)?;
    sim::register_sim(lua, state)?;
    Ok(())
}
