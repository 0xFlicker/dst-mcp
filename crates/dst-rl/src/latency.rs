//! Deterministic Lag-Comp-OFF FIFO RPC delay queue and real DST `networkclientrpc.lua` `ClientRpc`
//! action translator.
//!
//! Preserves exact operator requirement: **Lag Compensation OFF** (`SetMovementPredictionEnabled(false)`),
//! monotonic FIFO delivery (`deliver_tick = max(last_deliver_tick, tick + sample_ticks)`), and
//! `IsPointInRange` (`distsq <= 4096`, i.e., `<= 64.0u`) click validation matching `networkclientrpc.lua:43`.

use std::collections::VecDeque;

use dst_core::{DeterministicRng, Guid, TICK_DT_F32};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::zero_cheat::{ZeroCheatView, COMBAT_V2_ATTACK_SLOT_OFFSET, COMBAT_V2_LOOT_SLOT_OFFSET};

/// Maximum click distance enforced by DST `networkclientrpc.lua:IsPointInRange` (`distsq <= 4096`).
pub const MAX_CLICK_RANGE: f32 = 64.0;

/// Lag-Comp-OFF network latency configuration.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LatencyConfig {
    /// Mean round-trip / uplink delay in milliseconds (`0.0` for headless zero-latency).
    pub rtt_mean_ms: f32,
    /// Gaussian jitter standard deviation in milliseconds (`0.0` for constant delay).
    pub rtt_jitter_ms: f32,
    /// Optional server->client observation snapshot delay in 30 Hz ticks (`0` = immediate).
    pub obs_delay_ticks: u32,
}

impl Default for LatencyConfig {
    fn default() -> Self {
        Self::headless_zero()
    }
}

impl LatencyConfig {
    pub const fn headless_zero() -> Self {
        Self {
            rtt_mean_ms: 0.0,
            rtt_jitter_ms: 0.0,
            obs_delay_ticks: 0,
        }
    }

    /// Live-matched Lag-Comp-OFF profile matching `dst-combat-sim` / `dst-ag-sim` (`180 ± 25 ms`).
    pub const fn live_lag_comp_off() -> Self {
        Self {
            rtt_mean_ms: 180.0,
            rtt_jitter_ms: 25.0,
            obs_delay_ticks: 0,
        }
    }
}

/// Real DST client-to-server RPCs (`scripts/networkclientrpc.lua` `RPC_HANDLERS`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ClientRpc {
    DirectWalking {
        dx: f32,
        dz: f32,
    },
    StopWalking,
    StopControl {
        control: u32,
    },
    LeftClick {
        action: String,
        x: f32,
        z: f32,
        target: Option<Guid>,
        released: bool,
    },
    RightClick {
        action: String,
        x: f32,
        z: f32,
        target: Option<Guid>,
        rot_deg: Option<f32>,
        released: bool,
    },
    AttackButton {
        target: Option<Guid>,
        force: bool,
        noforce: bool,
    },
    UseItemFromInvTile {
        action: String,
        item_prefab: String,
        item_guid: Option<Guid>,
    },
    DropItemFromInvTile {
        item_prefab: String,
        item_guid: Option<Guid>,
        single: bool,
    },
    EquipActiveItem,
    ReturnActiveItem,
    MakeRecipeFromMenu {
        recipe: String,
    },
    ControllerUseItemOnSelfFromInvTile {
        action: String,
        item_prefab: String,
    },
    ControllerUseItemOnItemFromInvTile {
        action: String,
        item_prefab: String,
        active_prefab: String,
    },
    ControllerUseItemOnSceneFromInvTile {
        action: String,
        item_prefab: String,
        target: Option<Guid>,
    },
    SetMovementPredictionEnabled {
        enabled: bool,
    },
}

impl ClientRpc {
    /// Returns the DST `RPC.<Name>` identifier matching `scripts/networkclientrpc.lua`.
    pub fn rpc_name(&self) -> &'static str {
        match self {
            Self::DirectWalking { .. } => "DirectWalking",
            Self::StopWalking => "StopWalking",
            Self::StopControl { .. } => "StopControl",
            Self::LeftClick { .. } => "LeftClick",
            Self::RightClick { .. } => "RightClick",
            Self::AttackButton { .. } => "AttackButton",
            Self::UseItemFromInvTile { .. } => "UseItemFromInvTile",
            Self::DropItemFromInvTile { .. } => "DropItemFromInvTile",
            Self::EquipActiveItem => "EquipActiveItem",
            Self::ReturnActiveItem => "ReturnActiveItem",
            Self::MakeRecipeFromMenu { .. } => "MakeRecipeFromMenu",
            Self::ControllerUseItemOnSelfFromInvTile { .. } => "ControllerUseItemOnSelfFromInvTile",
            Self::ControllerUseItemOnItemFromInvTile { .. } => "ControllerUseItemOnItemFromInvTile",
            Self::ControllerUseItemOnSceneFromInvTile { .. } => {
                "ControllerUseItemOnSceneFromInvTile"
            }
            Self::SetMovementPredictionEnabled { .. } => "SetMovementPredictionEnabled",
        }
    }

    /// Formats this RPC into the exact JSON record consumed by `combat_lua_runtime.lua` &
    /// `ag_lua_runtime.lua`'s `encoder.observe_rpcs(frame.rpcs, ...)`.
    pub fn to_trace_json(&self, sim_t: f32) -> Value {
        match self {
            Self::DirectWalking { dx, dz } => {
                json!({ "sim_t": sim_t, "rpc": "DirectWalking", "x": dx, "z": dz })
            }
            Self::StopWalking => json!({ "sim_t": sim_t, "rpc": "StopWalking" }),
            Self::LeftClick {
                action,
                x,
                z,
                target,
                released,
            } => json!({
                "sim_t": sim_t,
                "rpc": "LeftClick",
                "action": action,
                "x": x,
                "z": z,
                "target": target.map(|g| json!({ "id": g.0.to_string() })),
                "released": released,
            }),
            Self::RightClick {
                action,
                x,
                z,
                target,
                rot_deg,
                released,
            } => json!({
                "sim_t": sim_t,
                "rpc": "RightClick",
                "action": action,
                "x": x,
                "z": z,
                "target": target.map(|g| json!({ "id": g.0.to_string() })),
                "rot": rot_deg,
                "released": released,
            }),
            Self::AttackButton {
                target,
                force,
                noforce,
            } => json!({
                "sim_t": sim_t,
                "rpc": "AttackButton",
                "target": target.map(|g| json!({ "id": g.0.to_string() })),
                "force": force,
                "noforce": noforce,
            }),
            Self::UseItemFromInvTile {
                action,
                item_prefab,
                item_guid,
            } => json!({
                "sim_t": sim_t,
                "rpc": "UseItemFromInvTile",
                "action": action,
                "item": { "prefab": item_prefab, "id": item_guid.map(|g| g.0.to_string()) },
            }),
            Self::DropItemFromInvTile {
                item_prefab,
                item_guid,
                single,
            } => json!({
                "sim_t": sim_t,
                "rpc": "DropItemFromInvTile",
                "item": { "prefab": item_prefab, "id": item_guid.map(|g| g.0.to_string()) },
                "single": single,
            }),
            Self::MakeRecipeFromMenu { recipe } => {
                json!({ "sim_t": sim_t, "rpc": "MakeRecipeFromMenu", "recipe": recipe })
            }
            Self::ControllerUseItemOnItemFromInvTile {
                action,
                item_prefab,
                active_prefab,
            } => json!({
                "sim_t": sim_t,
                "rpc": "ControllerUseItemOnItemFromInvTile",
                "action": action,
                "item": { "prefab": item_prefab },
                "active": { "prefab": active_prefab },
            }),
            _ => json!({ "sim_t": sim_t, "rpc": self.rpc_name() }),
        }
    }
}

/// One in-flight client RPC awaiting delivery on `deliver_tick`.
#[derive(Clone, Debug, PartialEq)]
pub struct QueuedRpc {
    pub enqueued_tick: u64,
    pub deliver_tick: u64,
    pub rpc: ClientRpc,
}

/// Deterministic Lag-Comp-OFF FIFO command latency queue.
///
/// Guarantees strict monotonic FIFO order (`deliver_tick >= last_deliver_tick`) matching RakNet's
/// reliable ordered channel in real DST.
#[derive(Clone, Debug)]
pub struct RpcDelayQueue {
    cfg: LatencyConfig,
    rng: DeterministicRng,
    last_deliver_tick: u64,
    queue: VecDeque<QueuedRpc>,
}

impl RpcDelayQueue {
    pub fn new(cfg: LatencyConfig, seed: u64) -> Self {
        Self {
            cfg,
            rng: DeterministicRng::seed_from_u64(seed),
            last_deliver_tick: 0,
            queue: VecDeque::new(),
        }
    }

    pub fn config(&self) -> LatencyConfig {
        self.cfg
    }

    pub fn clear(&mut self) {
        self.queue.clear();
        self.last_deliver_tick = 0;
    }

    pub fn pending_len(&self) -> usize {
        self.queue.len()
    }

    /// Enqueues a client RPC at `current_tick`, returning its deterministic FIFO `deliver_tick`.
    pub fn enqueue(&mut self, current_tick: u64, rpc: ClientRpc) -> u64 {
        let delay_ticks = self.sample_delay_ticks();
        let raw_deliver = current_tick.saturating_add(delay_ticks);
        let deliver_tick = raw_deliver.max(self.last_deliver_tick);
        self.last_deliver_tick = deliver_tick;
        self.queue.push_back(QueuedRpc {
            enqueued_tick: current_tick,
            deliver_tick,
            rpc,
        });
        deliver_tick
    }

    /// Drains all RPCs whose `deliver_tick <= current_tick` in exact FIFO order.
    pub fn drain_due(&mut self, current_tick: u64, out: &mut Vec<QueuedRpc>) {
        while let Some(front) = self.queue.front() {
            if front.deliver_tick <= current_tick {
                out.push(self.queue.pop_front().unwrap());
            } else {
                break;
            }
        }
    }

    fn sample_delay_ticks(&mut self) -> u64 {
        if self.cfg.rtt_mean_ms <= 0.0 && self.cfg.rtt_jitter_ms <= 0.0 {
            return 0;
        }
        let jitter = if self.cfg.rtt_jitter_ms > 0.0 {
            // Box-Muller standard normal using DeterministicRng.
            let u1 = (self.rng.next_f64()).max(1e-12);
            let u2 = self.rng.next_f64();
            let z0 = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
            (z0 as f32) * self.cfg.rtt_jitter_ms
        } else {
            0.0
        };
        let ms = (self.cfg.rtt_mean_ms + jitter).max(0.0);
        let tick_ms = TICK_DT_F32 * 1000.0;
        (ms / tick_ms).round().max(0.0) as u64
    }
}

/// Optional symmetric server->client observation delay ring buffer (`obs_delay_ticks`).
#[derive(Clone, Debug)]
pub struct ObsDelayRing<T> {
    delay_ticks: usize,
    ring: VecDeque<T>,
}

impl<T: Clone> ObsDelayRing<T> {
    pub fn new(delay_ticks: u32) -> Self {
        Self {
            delay_ticks: delay_ticks as usize,
            ring: VecDeque::new(),
        }
    }

    pub fn clear(&mut self) {
        self.ring.clear();
    }

    /// Pushes the latest authoritative snapshot and returns the client-delayed snapshot.
    pub fn push_and_read(&mut self, latest: T) -> T {
        if self.delay_ticks == 0 {
            return latest;
        }
        self.ring.push_back(latest);
        if self.ring.len() > self.delay_ticks {
            self.ring.pop_front().unwrap()
        } else {
            self.ring.front().unwrap().clone()
        }
    }
}

/// Converts a 17-way move index (`0 = STOP`, `1..=16` every `22.5°`) to `(dx, dz)` unit vector.
pub fn move_dir_to_vec(move_dir: u8) -> (f32, f32) {
    if !(1..=16).contains(&move_dir) {
        return (0.0, 0.0);
    }
    let ang = ((move_dir - 1) as f32) * (std::f32::consts::TAU / 16.0);
    (ang.cos(), ang.sin())
}

/// Clamps a target click `(tx, tz)` to `networkclientrpc.lua:IsPointInRange` (`<= 64.0u` from player).
pub fn clamp_click_to_range(px: f32, pz: f32, tx: f32, tz: f32) -> (f32, f32) {
    let dx = tx - px;
    let dz = tz - pz;
    let d2 = dx * dx + dz * dz;
    if d2 <= MAX_CLICK_RANGE * MAX_CLICK_RANGE {
        (tx, tz)
    } else {
        let scale = (MAX_CLICK_RANGE - 0.5) / d2.sqrt();
        (px + dx * scale, pz + dz * scale)
    }
}

/// Translates a `combat_v2` `(move_dir, verb)` decision into normal Wilson DST client RPCs.
pub fn translate_combat_action(
    move_dir: u8,
    verb: u8,
    view: &ZeroCheatView,
) -> Vec<ClientRpc> {
    let mut rpcs = Vec::with_capacity(2);
    let p = &view.player;

    if move_dir == 0 {
        rpcs.push(ClientRpc::StopWalking);
    } else {
        let (dx, dz) = move_dir_to_vec(move_dir);
        rpcs.push(ClientRpc::DirectWalking { dx, dz });
    }

    match verb {
        0 => {}
        1 => rpcs.push(ClientRpc::UseItemFromInvTile {
            action: "EQUIP".to_string(),
            item_prefab: best_stowed_weapon_prefab(view),
            item_guid: None,
        }),
        2 => rpcs.push(ClientRpc::UseItemFromInvTile {
            action: "EQUIP".to_string(),
            item_prefab: "lantern".to_string(),
            item_guid: None,
        }),
        3 => rpcs.push(ClientRpc::UseItemFromInvTile {
            action: "EQUIP".to_string(),
            item_prefab: "torch".to_string(),
            item_guid: None,
        }),
        4 => rpcs.push(ClientRpc::UseItemFromInvTile {
            action: "EQUIP".to_string(),
            item_prefab: "footballhat".to_string(),
            item_guid: None,
        }),
        5 => rpcs.push(ClientRpc::UseItemFromInvTile {
            action: "EQUIP".to_string(),
            item_prefab: "armorwood".to_string(),
            item_guid: None,
        }),
        6 => rpcs.push(ClientRpc::DropItemFromInvTile {
            item_prefab: "lantern".to_string(),
            item_guid: None,
            single: false,
        }),
        8 => rpcs.push(ClientRpc::ControllerUseItemOnItemFromInvTile {
            action: "ADDFUEL".to_string(),
            item_prefab: "lantern".to_string(),
            active_prefab: "lightbulb".to_string(),
        }),
        9 => {
            let (tx, tz) = clamp_click_to_range(p.x, p.z, p.x + 2.0, p.z);
            rpcs.push(ClientRpc::RightClick {
                action: "TOSS".to_string(),
                x: tx,
                z: tz,
                target: None,
                rot_deg: None,
                released: false,
            });
        }
        11 => rpcs.push(ClientRpc::UseItemFromInvTile {
            action: "EAT".to_string(),
            item_prefab: "blue_cap".to_string(),
            item_guid: None,
        }),
        12 => rpcs.push(ClientRpc::UseItemFromInvTile {
            action: "EAT".to_string(),
            item_prefab: "perogies".to_string(),
            item_guid: None,
        }),
        13 => rpcs.push(ClientRpc::UseItemFromInvTile {
            action: "EAT".to_string(),
            item_prefab: "wormlight_lesser".to_string(),
            item_guid: None,
        }),
        14 => rpcs.push(ClientRpc::UseItemFromInvTile {
            action: "PLAY".to_string(),
            item_prefab: "panflute".to_string(),
            item_guid: None,
        }),
        16 => rpcs.push(ClientRpc::MakeRecipeFromMenu {
            recipe: "torch".to_string(),
        }),
        17 => rpcs.push(ClientRpc::MakeRecipeFromMenu {
            recipe: "footballhat".to_string(),
        }),
        18 => rpcs.push(ClientRpc::MakeRecipeFromMenu {
            recipe: if p.craft.armorwood {
                "armorwood".to_string()
            } else {
                "armorgrass".to_string()
            },
        }),
        19 => rpcs.push(ClientRpc::MakeRecipeFromMenu {
            recipe: if p.craft.hambat {
                "hambat".to_string()
            } else if p.craft.spear {
                "spear".to_string()
            } else {
                "axe".to_string()
            },
        }),
        v if (v as usize) >= COMBAT_V2_ATTACK_SLOT_OFFSET
            && (v as usize) < COMBAT_V2_LOOT_SLOT_OFFSET =>
        {
            let slot = (v as usize) - COMBAT_V2_ATTACK_SLOT_OFFSET;
            if let Some(m) = view.mobs.get(slot) {
                let (cx, cz) = clamp_click_to_range(p.x, p.z, m.x, m.z);
                rpcs.push(ClientRpc::LeftClick {
                    action: "ATTACK".to_string(),
                    x: cx,
                    z: cz,
                    target: Some(m.guid),
                    released: false,
                });
            }
        }
        v if (v as usize) >= COMBAT_V2_LOOT_SLOT_OFFSET => {
            let slot = (v as usize) - COMBAT_V2_LOOT_SLOT_OFFSET;
            if let Some(l) = view.loot.get(slot) {
                let (cx, cz) = clamp_click_to_range(p.x, p.z, l.x, l.z);
                rpcs.push(ClientRpc::LeftClick {
                    action: "PICKUP".to_string(),
                    x: cx,
                    z: cz,
                    target: Some(l.guid),
                    released: false,
                });
            }
        }
        _ => {}
    }

    rpcs
}

/// Translates an `ag_v2` `(move_dir, verb)` decision into normal Wilson DST client RPCs.
pub fn translate_ag_action(move_dir: u8, verb: u8, view: &ZeroCheatView) -> Vec<ClientRpc> {
    let mut rpcs = Vec::with_capacity(2);
    let p = &view.player;

    if move_dir == 0 {
        rpcs.push(ClientRpc::StopWalking);
    } else {
        let (dx, dz) = move_dir_to_vec(move_dir);
        rpcs.push(ClientRpc::DirectWalking { dx, dz });
    }

    match verb {
        0 => {}
        1 => {
            if let Some(ag) = view.mobs.iter().find(|m| m.prefab == "minotaur") {
                let (cx, cz) = clamp_click_to_range(p.x, p.z, ag.x, ag.z);
                rpcs.push(ClientRpc::LeftClick {
                    action: "ATTACK".to_string(),
                    x: cx,
                    z: cz,
                    target: Some(ag.guid),
                    released: false,
                });
            }
        }
        2 => {
            if let Some(s) = view.shadows.iter().find(|s| s.prefab.contains("beak")) {
                let (cx, cz) = clamp_click_to_range(p.x, p.z, s.x, s.z);
                rpcs.push(ClientRpc::LeftClick {
                    action: "ATTACK".to_string(),
                    x: cx,
                    z: cz,
                    target: Some(s.guid),
                    released: false,
                });
            }
        }
        3 => {
            if let Some(s) = view.shadows.iter().find(|s| s.prefab.contains("crawling")) {
                let (cx, cz) = clamp_click_to_range(p.x, p.z, s.x, s.z);
                rpcs.push(ClientRpc::LeftClick {
                    action: "ATTACK".to_string(),
                    x: cx,
                    z: cz,
                    target: Some(s.guid),
                    released: false,
                });
            }
        }
        4 => rpcs.push(ClientRpc::UseItemFromInvTile {
            action: "EQUIP".to_string(),
            item_prefab: "hambat".to_string(),
            item_guid: None,
        }),
        5 => rpcs.push(ClientRpc::UseItemFromInvTile {
            action: "EQUIP".to_string(),
            item_prefab: "lantern".to_string(),
            item_guid: None,
        }),
        6 => rpcs.push(ClientRpc::UseItemFromInvTile {
            action: "EQUIP".to_string(),
            item_prefab: "torch".to_string(),
            item_guid: None,
        }),
        7 => rpcs.push(ClientRpc::DropItemFromInvTile {
            item_prefab: "lantern".to_string(),
            item_guid: None,
            single: false,
        }),
        8 => {
            if let Some(l) = view.hazards.iter().find(|h| h.prefab == "lantern") {
                let (cx, cz) = clamp_click_to_range(p.x, p.z, l.x, l.z);
                rpcs.push(ClientRpc::LeftClick {
                    action: "PICKUP".to_string(),
                    x: cx,
                    z: cz,
                    target: Some(l.guid),
                    released: false,
                });
            }
        }
        9 => rpcs.push(ClientRpc::UseItemFromInvTile {
            action: "EAT".to_string(),
            item_prefab: "wormlight_lesser".to_string(),
            item_guid: None,
        }),
        10 => rpcs.push(ClientRpc::UseItemFromInvTile {
            action: "EAT".to_string(),
            item_prefab: "blue_cap".to_string(),
            item_guid: None,
        }),
        11 => rpcs.push(ClientRpc::MakeRecipeFromMenu {
            recipe: "footballhat".to_string(),
        }),
        12 => rpcs.push(ClientRpc::MakeRecipeFromMenu {
            recipe: "torch".to_string(),
        }),
        13 => rpcs.push(ClientRpc::ControllerUseItemOnItemFromInvTile {
            action: "ADDFUEL".to_string(),
            item_prefab: "lantern".to_string(),
            active_prefab: "lightbulb".to_string(),
        }),
        14 => {
            let (tx, tz) = clamp_click_to_range(p.x, p.z, p.x + 2.0, p.z);
            rpcs.push(ClientRpc::RightClick {
                action: "TOSS".to_string(),
                x: tx,
                z: tz,
                target: None,
                rot_deg: None,
                released: false,
            });
        }
        15 => {
            if let Some(l) = view.hazards.iter().find(|h| h.prefab == "torch") {
                let (cx, cz) = clamp_click_to_range(p.x, p.z, l.x, l.z);
                rpcs.push(ClientRpc::LeftClick {
                    action: "PICKUP".to_string(),
                    x: cx,
                    z: cz,
                    target: Some(l.guid),
                    released: false,
                });
            }
        }
        16 => {
            if let Some(s) = view.shadows.iter().find(|s| s.prefab.contains("spider")) {
                let (cx, cz) = clamp_click_to_range(p.x, p.z, s.x, s.z);
                rpcs.push(ClientRpc::LeftClick {
                    action: "ATTACK".to_string(),
                    x: cx,
                    z: cz,
                    target: Some(s.guid),
                    released: false,
                });
            }
        }
        17 => {
            if let Some(c) = view.loot.iter().find(|l| l.prefab == "minotaurchest") {
                let (cx, cz) = clamp_click_to_range(p.x, p.z, c.x, c.z);
                rpcs.push(ClientRpc::LeftClick {
                    action: "RUMMAGE".to_string(),
                    x: cx,
                    z: cz,
                    target: Some(c.guid),
                    released: false,
                });
            }
        }
        _ => {}
    }

    rpcs
}

fn best_stowed_weapon_prefab(view: &ZeroCheatView) -> String {
    let inv = &view.player.inv;
    if inv.hambat_cnt > 0 {
        "hambat".to_string()
    } else if inv.spear_cnt > 0 {
        "spear".to_string()
    } else if inv.axe_cnt > 0 {
        "axe".to_string()
    } else {
        "pickaxe".to_string()
    }
}
