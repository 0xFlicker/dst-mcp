//! Client-to-server RPC command queue delivered during Tick Step 1 (`WallUpdate`) so
//! `dst-rl` and parity scripts drive Wilson through native DST player actions/RPCs.

use dst_core::Guid;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Authoritative client RPC payloads executed on the active player entity during Step 1.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SimRpc {
    DirectWalking { dx: f32, dz: f32 },
    StopWalking,
    LeftClick {
        action_name: String,
        x: f32,
        z: f32,
        target: Option<Guid>,
    },
    RightClick {
        action_name: String,
        x: f32,
        z: f32,
        target: Option<Guid>,
    },
    AttackButton {
        target: Option<Guid>,
        force: bool,
    },
    UseItemFromInvTile {
        action_name: String,
        item: Guid,
    },
    DropItemFromInvTile {
        item: Guid,
        single: bool,
    },
    ControllerUseItemOnItemFromInvTile {
        action_name: String,
        item: Guid,
        active_item: Guid,
    },
    ControllerUseItemOnSceneFromInvTile {
        action_name: String,
        item: Guid,
        target: Guid,
    },
    MakeRecipeFromMenu {
        recipe_name: String,
    },
    /// Executes an arbitrary scenario-driver Lua snippet at `deliver_tick` (for parity tests).
    EvalLua(String),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QueuedRpc {
    pub deliver_tick: u64,
    pub rpc: SimRpc,
}

/// Strictly monotonic FIFO delivery queue (Lag-Comp-OFF RTT ordering).
#[derive(Clone, Debug, Default)]
pub struct SimRpcQueue {
    queue: VecDeque<QueuedRpc>,
    last_deliver_tick: u64,
}

impl SimRpcQueue {
    pub fn new() -> Self {
        Self::default()
    }

    /// Enqueues `rpc` for delivery at `max(deliver_tick, last_deliver_tick)` (FIFO invariant).
    pub fn push(&mut self, deliver_tick: u64, rpc: SimRpc) -> u64 {
        let actual = deliver_tick.max(self.last_deliver_tick);
        self.last_deliver_tick = actual;
        self.queue.push_back(QueuedRpc {
            deliver_tick: actual,
            rpc,
        });
        actual
    }

    /// Drains all RPCs whose `deliver_tick <= current_tick` in exact FIFO order.
    pub fn drain_due(&mut self, current_tick: u64, out: &mut Vec<QueuedRpc>) {
        while let Some(front) = self.queue.front() {
            if front.deliver_tick <= current_tick {
                if let Some(item) = self.queue.pop_front() {
                    out.push(item);
                }
            } else {
                break;
            }
        }
    }

    pub fn len(&self) -> usize {
        self.queue.len()
    }

    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    pub fn clear(&mut self) {
        self.queue.clear();
        self.last_deliver_tick = 0;
    }
}
