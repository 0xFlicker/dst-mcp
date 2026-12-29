use serde::{Deserialize, Serialize};

/// Authoritative DST simulation tick rate (`30 Hz`).
pub const TICK_RATE_HZ: u32 = 30;

/// Exact live DST `TheSim:GetTickTime()` single-precision step (`1.0f32 / 30.0f32`).
pub const TICK_DT_F32: f32 = 1.0f32 / 30.0f32;

/// Exact live DST `TheSim:GetTickTime()` value promoted to `f64` (`0.033333335071802139`).
///
/// **CRITICAL PARITY INVARIANT:** Strictly greater than Lua's `FRAMES = 1.0 / 30.0`
/// (`0.033333333333333333`). This ensures `SGManager:Sleep`'s
/// `floor(tick + k * FRAMES / GetTickTime()) + 1 == tick + k` (exact, not `k + 1`).
pub const TICK_DT_F64: f64 = TICK_DT_F32 as f64;

/// Lua `constants.lua` `FRAMES = 1 / 30` in `f64` (`0.033333333333333333`).
pub const LUA_FRAMES_F64: f64 = 1.0f64 / 30.0f64;

/// Bullet fixed physics substep (`1/60 s`, 2 substeps per 30 Hz sim tick).
pub const PHYSICS_SUBSTEP_DT: f32 = 1.0f32 / 60.0f32;
pub const PHYSICS_SUBSTEPS_PER_TICK: u32 = 2;

/// Authoritative within-tick engine execution phase (`LIVE_DST_MEASUREMENTS.md` §3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TickPhase {
    WallUpdate,
    PhysicsSubstep,
    PostPhysicsWallUpdate,
    LuaUpdate,
    AnimStep,
    LightWatcherStep,
    PostUpdate,
    ActivationHysteresis,
    MapExplorerReveal,
}

/// Authoritative simulation clock tracking sim ticks, static ticks, and pause state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimClock {
    pub tick: u64,
    pub static_tick: u64,
    pub paused: bool,
}

impl SimClock {
    pub const fn new() -> Self {
        Self {
            tick: 0,
            static_tick: 0,
            paused: false,
        }
    }

    /// Advances simulation tick (when unpaused) and always advances static tick.
    #[inline]
    pub fn advance_tick(&mut self) {
        self.static_tick += 1;
        if !self.paused {
            self.tick += 1;
        }
    }

    /// Exact live DST `GetTime() == GetTick() * GetTickTime()`.
    #[inline]
    pub fn time(&self) -> f64 {
        (self.tick as f64) * TICK_DT_F64
    }

    /// Exact live DST `GetStaticTime() == GetStaticTick() * GetTickTime()`.
    #[inline]
    pub fn static_time(&self) -> f64 {
        (self.static_tick as f64) * TICK_DT_F64
    }

    /// Exact live DST `GetTickTime()` (`f32(1/30) as f64`).
    #[inline]
    pub const fn tick_time(&self) -> f64 {
        TICK_DT_F64
    }
}
