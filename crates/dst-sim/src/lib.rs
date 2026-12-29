//! Authoritative 30 Hz Don't Starve Together simulation runtime (`dst-sim`).
//!
//! Orchestrates `dst-core`, `dst-anim`, `dst-physics`, `dst-world`, `dst-lua`, and `dst-replay`
//! through the exact 11-step live-verified engine tick pipeline (`LIVE_DST_MEASUREMENTS.md` §3,
//! `ARCHITECTURE_SPEC.md` §5.6).

pub mod bootstrap;
pub mod config;
pub mod error;
pub mod replay_bridge;
pub mod rpc;
pub mod simulation;

pub use config::{PhysicsBackendKind, SimConfig, SimPopulationMode, WorldInput};
pub use error::SimError;
pub use rpc::{QueuedRpc, SimRpc, SimRpcQueue};
pub use simulation::{Simulation, TickSummary, WorldSummary};
