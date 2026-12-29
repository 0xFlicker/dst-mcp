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

use crate::error::RlError;
use crate::zero_cheat::{
    ZeroCheatView, AG_V2_VERB_ACTIONS, COMBAT_V2_ATTACK_SLOT_OFFSET, COMBAT_V2_LOOT_SLOT_OFFSET,
    COMBAT_V2_VERB_ACTIONS,
};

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
            Self::ControllerUseItemOnSceneFromInvTile {
                action,
                item_prefab,
                target,
            } => json!({
                "sim_t": sim_t,
                "rpc": "ControllerUseItemOnSceneFromInvTile",
                "action": action,
                "item": { "prefab": item_prefab },
                "target": target.map(|g| json!({ "id": g.0.to_string() })),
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

/// Canonical `combat_v2` utility verb indices matching `combat_lua_runtime.lua::T.VERB_NAMES` (`F-013`).
pub mod combat_verb {
    pub const NONE: u8 = 0;
    pub const EQUIP_BEST_WEAPON: u8 = 1;
    pub const EQUIP_SPEED_ITEM: u8 = 2;
    pub const EQUIP_BEST_HEAD_ARMOR: u8 = 3;
    pub const EQUIP_BEST_BODY_ARMOR: u8 = 4;
    pub const DETACH_HEAD: u8 = 5;
    pub const EQUIP_LANTERN: u8 = 6;
    pub const EQUIP_TORCH: u8 = 7;
    pub const DROP_LANTERN: u8 = 8;
    pub const PICKUP_LANTERN: u8 = 9;
    pub const TOSS_TORCH: u8 = 10;
    pub const PICKUP_TORCH: u8 = 11;
    pub const REFUEL_LANTERN: u8 = 12;
    pub const EAT_GLOWBERRY: u8 = 13;
    pub const EAT_HEAL_QUICK: u8 = 14;
    pub const EAT_HEAL_MEAT: u8 = 15;
    pub const PLAY_PANFLUTE: u8 = 16;
    pub const CRAFT_TORCH: u8 = 17;
    pub const CRAFT_ARMOR: u8 = 18;
    pub const CRAFT_WEAPON: u8 = 19;
}

/// Symmetric server->client observation delay ring indexed by **authoritative simulation tick** (`F-009`).
///
/// Guarantees that `delay_ticks = D` delivers the newest snapshot stamped at
/// `snap_tick <= current_tick.saturating_sub(D)` regardless of policy decision cadence (`ticks_per_step`).
#[derive(Clone, Debug)]
pub struct ObsDelayRing<T> {
    delay_ticks: u64,
    ring: VecDeque<(u64, T)>,
    auto_tick: u64,
}

impl<T: Clone> ObsDelayRing<T> {
    pub fn new(delay_ticks: u32) -> Self {
        Self {
            delay_ticks: u64::from(delay_ticks),
            ring: VecDeque::new(),
            auto_tick: 0,
        }
    }

    pub fn delay_ticks(&self) -> u64 {
        self.delay_ticks
    }

    pub fn clear(&mut self) {
        self.ring.clear();
        self.auto_tick = 0;
    }

    /// Records an authoritative client-observable snapshot stamped with simulation tick `sim_tick`.
    pub fn push(&mut self, sim_tick: u64, snapshot: T) {
        if let Some((last_t, last_val)) = self.ring.back_mut() {
            if *last_t == sim_tick {
                *last_val = snapshot;
                return;
            }
            if sim_tick < *last_t {
                self.ring.clear();
            }
        }
        self.ring.push_back((sim_tick, snapshot));
        let cutoff = sim_tick.saturating_sub(self.delay_ticks);
        while self.ring.len() >= 2 && self.ring[1].0 <= cutoff {
            self.ring.pop_front();
        }
    }

    /// Selects the newest recorded snapshot eligible at `current_tick` (`snap_tick <= current_tick - delay_ticks`),
    /// falling back to the earliest available snapshot during startup warm-up (`current_tick < delay_ticks`).
    pub fn read_at(&self, current_tick: u64) -> Option<&T> {
        if self.ring.is_empty() {
            return None;
        }
        if self.delay_ticks == 0 {
            return self.ring.back().map(|(_, v)| v);
        }
        let target_tick = current_tick.saturating_sub(self.delay_ticks);
        let mut best: Option<&T> = None;
        for (t, v) in &self.ring {
            if *t <= target_tick {
                best = Some(v);
            } else {
                break;
            }
        }
        best.or_else(|| self.ring.front().map(|(_, v)| v))
    }

    /// Convenience helper stamping `latest` at `sim_tick` and returning the tick-delayed snapshot.
    pub fn push_and_read_at(&mut self, sim_tick: u64, latest: T) -> T {
        if self.delay_ticks == 0 {
            return latest;
        }
        self.push(sim_tick, latest);
        self.read_at(sim_tick)
            .expect("ring non-empty after push")
            .clone()
    }

    /// Single-tick convenience wrapper (stamps sequential ticks `0, 1, 2, ...`).
    pub fn push_and_read(&mut self, latest: T) -> T {
        let t = self.auto_tick;
        self.auto_tick = self.auto_tick.saturating_add(1);
        self.push_and_read_at(t, latest)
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

/// Strictly validates and translates a `combat_v2` `(move_dir, verb)` decision + optional
/// policy-selected `target_id` / `loot_target_id` into normal Wilson DST client RPCs (`F-013`, `F-014`).
///
/// Rejects unsupported verb indices (`>= 44`) or out-of-range move directions (`>= 17`).
pub fn try_translate_combat_action(
    move_dir: u8,
    verb: u8,
    target_id: Option<&str>,
    loot_target_id: Option<&str>,
    view: &ZeroCheatView,
) -> Result<Vec<ClientRpc>, RlError> {
    if (move_dir as usize) >= 17 {
        return Err(RlError::InvalidArg(format!(
            "unsupported combat_v2 move_dir {move_dir} (valid 0..=16)"
        )));
    }
    if (verb as usize) >= COMBAT_V2_VERB_ACTIONS {
        return Err(RlError::InvalidArg(format!(
            "unsupported combat_v2 verb {verb} (valid 0..={})",
            COMBAT_V2_VERB_ACTIONS - 1
        )));
    }
    let mut rpcs = Vec::with_capacity(2);
    let p = &view.player;

    if move_dir == 0 {
        rpcs.push(ClientRpc::StopWalking);
    } else {
        let (dx, dz) = move_dir_to_vec(move_dir);
        rpcs.push(ClientRpc::DirectWalking { dx, dz });
    }

    match verb {
        combat_verb::NONE => {}
        combat_verb::EQUIP_BEST_WEAPON => rpcs.push(ClientRpc::UseItemFromInvTile {
            action: "EQUIP".to_string(),
            item_prefab: best_stowed_weapon_prefab(view),
            item_guid: None,
        }),
        combat_verb::EQUIP_SPEED_ITEM => rpcs.push(ClientRpc::UseItemFromInvTile {
            action: "EQUIP".to_string(),
            item_prefab: best_stowed_speed_prefab(view),
            item_guid: None,
        }),
        combat_verb::EQUIP_BEST_HEAD_ARMOR => rpcs.push(ClientRpc::UseItemFromInvTile {
            action: "EQUIP".to_string(),
            item_prefab: best_stowed_head_armor_prefab(view),
            item_guid: None,
        }),
        combat_verb::EQUIP_BEST_BODY_ARMOR => rpcs.push(ClientRpc::UseItemFromInvTile {
            action: "EQUIP".to_string(),
            item_prefab: best_stowed_body_armor_prefab(view),
            item_guid: None,
        }),
        combat_verb::DETACH_HEAD => rpcs.push(ClientRpc::UseItemFromInvTile {
            action: "UNEQUIP".to_string(),
            item_prefab: p.head.clone().unwrap_or_else(|| "slurper".to_string()),
            item_guid: None,
        }),
        combat_verb::EQUIP_LANTERN => rpcs.push(ClientRpc::UseItemFromInvTile {
            action: "EQUIP".to_string(),
            item_prefab: "lantern".to_string(),
            item_guid: None,
        }),
        combat_verb::EQUIP_TORCH => rpcs.push(ClientRpc::UseItemFromInvTile {
            action: "EQUIP".to_string(),
            item_prefab: "torch".to_string(),
            item_guid: None,
        }),
        combat_verb::DROP_LANTERN => rpcs.push(ClientRpc::DropItemFromInvTile {
            item_prefab: "lantern".to_string(),
            item_guid: None,
            single: false,
        }),
        combat_verb::PICKUP_LANTERN => {
            if let Some(l) = view
                .hazards
                .iter()
                .filter(|h| h.can_see && h.prefab == "lantern")
                .min_by(|a, b| {
                    let da = (a.x - p.x).hypot(a.z - p.z);
                    let db = (b.x - p.x).hypot(b.z - p.z);
                    da.total_cmp(&db).then_with(|| a.guid.0.cmp(&b.guid.0))
                })
            {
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
        combat_verb::TOSS_TORCH => {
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
        combat_verb::PICKUP_TORCH => {
            if let Some(l) = view
                .hazards
                .iter()
                .filter(|h| h.can_see && h.prefab == "torch" && h.is_active_or_landed)
                .min_by(|a, b| {
                    let da = (a.x - p.x).hypot(a.z - p.z);
                    let db = (b.x - p.x).hypot(b.z - p.z);
                    da.total_cmp(&db).then_with(|| a.guid.0.cmp(&b.guid.0))
                })
            {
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
        combat_verb::REFUEL_LANTERN => {
            rpcs.push(resolve_lantern_refuel_rpc(view, 3.5, 0.2)?);
        }
        combat_verb::EAT_GLOWBERRY => rpcs.push(ClientRpc::UseItemFromInvTile {
            action: "EAT".to_string(),
            item_prefab: "wormlight_lesser".to_string(),
            item_guid: None,
        }),
        combat_verb::EAT_HEAL_QUICK => rpcs.push(ClientRpc::UseItemFromInvTile {
            action: "EAT".to_string(),
            item_prefab: best_quick_heal_prefab(view),
            item_guid: None,
        }),
        combat_verb::EAT_HEAL_MEAT => rpcs.push(ClientRpc::UseItemFromInvTile {
            action: "EAT".to_string(),
            item_prefab: best_slow_heal_prefab(view),
            item_guid: None,
        }),
        combat_verb::PLAY_PANFLUTE => rpcs.push(ClientRpc::UseItemFromInvTile {
            action: "PLAY".to_string(),
            item_prefab: "panflute".to_string(),
            item_guid: None,
        }),
        combat_verb::CRAFT_TORCH => rpcs.push(ClientRpc::MakeRecipeFromMenu {
            recipe: "torch".to_string(),
        }),
        combat_verb::CRAFT_ARMOR => rpcs.push(ClientRpc::MakeRecipeFromMenu {
            recipe: if p.craft.hat {
                "footballhat".to_string()
            } else if p.craft.armorwood {
                "armorwood".to_string()
            } else {
                "armorgrass".to_string()
            },
        }),
        combat_verb::CRAFT_WEAPON => rpcs.push(ClientRpc::MakeRecipeFromMenu {
            recipe: if p.craft.hambat {
                "hambat".to_string()
            } else if p.craft.spear {
                "spear".to_string()
            } else if p.craft.axe {
                "axe".to_string()
            } else {
                "pickaxe".to_string()
            },
        }),
        v if (v as usize) >= COMBAT_V2_ATTACK_SLOT_OFFSET
            && (v as usize) < COMBAT_V2_LOOT_SLOT_OFFSET =>
        {
            // F-014: Resolve policy-selected `target_id` against the canonical attack eligibility
            // predicate shared with `CombatV2ObsTracker` (visible, non-dead, non-minotaur,
            // non-monkey, in canonical top-16 slots, player not busy).
            let target_mob = if let Some(tid) = target_id {
                let parsed_guid = tid.parse::<u32>().map_err(|_| {
                    RlError::InvalidArg(format!("invalid combat_v2 target_id '{tid}'"))
                })?;
                let g = Guid(parsed_guid);
                if !view.is_combat_v2_attack_eligible(g) {
                    return Err(RlError::InvalidArg(format!(
                        "combat_v2 target_id '{tid}' is not an eligible attack target in delivered observation"
                    )));
                }
                view.mobs.iter().find(|m| m.guid == g)
            } else {
                let slot = (v as usize) - COMBAT_V2_ATTACK_SLOT_OFFSET;
                let sorted = view.combat_v2_mob_slots();
                sorted
                    .get(slot)
                    .copied()
                    .filter(|&g| view.is_combat_v2_attack_eligible(g))
                    .and_then(|g| view.mobs.iter().find(|m| m.guid == g))
            };
            if let Some(m) = target_mob {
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
            // F-014: Resolve `loot_target_id` against the canonical pickup eligibility predicate
            // shared with `CombatV2ObsTracker` (canonical top-8, <= 8.0u, kind == 0, free_slots > 0,
            // player neither busy nor attacking). Reject illegal targets loudly!
            let target_loot = if let Some(lid) = loot_target_id {
                let parsed_guid = lid.parse::<u32>().map_err(|_| {
                    RlError::InvalidArg(format!("invalid combat_v2 loot_target_id '{lid}'"))
                })?;
                let g = Guid(parsed_guid);
                if !view.is_combat_v2_loot_pickup_eligible(g) {
                    return Err(RlError::InvalidArg(format!(
                        "combat_v2 loot_target_id '{lid}' is not an eligible pickup target in delivered observation"
                    )));
                }
                view.loot.iter().find(|l| l.guid == g)
            } else {
                let slot = (v as usize) - COMBAT_V2_LOOT_SLOT_OFFSET;
                let sorted = view.combat_v2_loot_slots();
                sorted
                    .get(slot)
                    .copied()
                    .filter(|&g| view.is_combat_v2_loot_pickup_eligible(g))
                    .and_then(|g| view.loot.iter().find(|l| l.guid == g))
            };
            if let Some(l) = target_loot {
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
        _ => unreachable!("checked verb < COMBAT_V2_VERB_ACTIONS"),
    }

    Ok(rpcs)
}

/// Strictly validates and translates a `combat_v2` `(move_dir, verb)` decision into normal Wilson
/// DST client RPCs using canonical sorted slot order (`F-013`, `F-014`).
pub fn translate_combat_action(
    move_dir: u8,
    verb: u8,
    view: &ZeroCheatView,
) -> Result<Vec<ClientRpc>, RlError> {
    try_translate_combat_action(move_dir, verb, None, None, view)
}

/// Strictly validates and translates an `ag_v2` `(move_dir, verb)` decision into normal Wilson RPCs.
pub fn try_translate_ag_action(
    move_dir: u8,
    verb: u8,
    view: &ZeroCheatView,
) -> Result<Vec<ClientRpc>, RlError> {
    if (move_dir as usize) >= 17 {
        return Err(RlError::InvalidArg(format!(
            "unsupported ag_v2 move_dir {move_dir} (valid 0..=16)"
        )));
    }
    if (verb as usize) >= AG_V2_VERB_ACTIONS {
        return Err(RlError::InvalidArg(format!(
            "unsupported ag_v2 verb {verb} (valid 0..={})",
            AG_V2_VERB_ACTIONS - 1
        )));
    }
    translate_ag_action_inner(move_dir, verb, view)
}

/// Strictly validates and translates an `ag_v2` `(move_dir, verb)` decision into normal Wilson
/// DST client RPCs (`F-013`).
pub fn translate_ag_action(
    move_dir: u8,
    verb: u8,
    view: &ZeroCheatView,
) -> Result<Vec<ClientRpc>, RlError> {
    try_translate_ag_action(move_dir, verb, view)
}

fn resolve_lantern_refuel_rpc(
    view: &ZeroCheatView,
    max_ground_dist: f32,
    min_ground_radius: f32,
) -> Result<ClientRpc, RlError> {
    let p = &view.player;
    let hands = p.hands.as_deref().unwrap_or("");
    let has_carried = p.inv.has_lantern_carried || hands == "lantern";
    let carried_pct = if hands == "lantern" && p.inv.lantern_pct <= 0.0 {
        p.hands_pct
    } else {
        p.inv.lantern_pct
    };
    if has_carried && carried_pct < 0.995 {
        return Ok(ClientRpc::ControllerUseItemOnItemFromInvTile {
            action: "ADDFUEL".to_string(),
            item_prefab: "lantern".to_string(),
            active_prefab: "lightbulb".to_string(),
        });
    }
    // F-013: Dispatch ground-lantern refuel using delivered ground entity GUID!
    let ground_lantern = view
        .hazards
        .iter()
        .filter(|h| h.can_see && h.prefab == "lantern" && h.is_active_or_landed && h.radius > min_ground_radius)
        .filter_map(|h| {
            let d = (h.x - p.x).hypot(h.z - p.z);
            let gl_pct = ((h.radius - 3.0) / 2.0).clamp(0.0, 1.0);
            (d <= max_ground_dist && (0.015..0.995).contains(&gl_pct)).then_some((h, d))
        })
        .min_by(|(a, da), (b, db)| da.total_cmp(db).then_with(|| a.guid.0.cmp(&b.guid.0)));
    if let Some((gl, _)) = ground_lantern {
        return Ok(ClientRpc::ControllerUseItemOnSceneFromInvTile {
            action: "ADDFUEL".to_string(),
            item_prefab: "lightbulb".to_string(),
            target: Some(gl.guid),
        });
    }
    Err(RlError::InvalidArg(
        "REFUEL_LANTERN requested with no carried or nearby ground lantern needing fuel".to_string(),
    ))
}

fn translate_ag_action_inner(
    move_dir: u8,
    verb: u8,
    view: &ZeroCheatView,
) -> Result<Vec<ClientRpc>, RlError> {
    let mut rpcs = Vec::with_capacity(2);
    let p = &view.player;

    let push_move = |out: &mut Vec<ClientRpc>| {
        if move_dir == 0 {
            out.push(ClientRpc::StopWalking);
        } else {
            let (dx, dz) = move_dir_to_vec(move_dir);
            out.push(ClientRpc::DirectWalking { dx, dz });
        }
    };

    // #79: Match `ag_host.lua:1100-1114` — when an AG attack verb (1, 2, 3, 16) resolves a live
    // visible target, emit ONLY `LeftClick(ATTACK)` so a paired `DirectWalking` cannot cancel
    // Wilson's attack approach or swing. Fall back to movement only if no target is found.
    if matches!(verb, 1 | 2 | 3 | 16) {
        let target_ent = match verb {
            1 => view
                .mobs
                .iter()
                .find(|m| m.prefab == "minotaur" && m.can_see && !m.is_dead),
            2 => view
                .shadows
                .iter()
                .filter(|s| {
                    s.can_see
                        && !s.is_dead
                        && (s.prefab == "terrorbeak"
                            || s.prefab == "ruinsnightmare"
                            || s.prefab == "nightmarebeak")
                })
                .min_by(|a, b| {
                    let da = (a.x - p.x).hypot(a.z - p.z);
                    let db = (b.x - p.x).hypot(b.z - p.z);
                    da.total_cmp(&db).then_with(|| a.guid.0.cmp(&b.guid.0))
                }),
            3 => view
                .shadows
                .iter()
                .filter(|s| s.can_see && !s.is_dead && s.prefab.contains("crawling"))
                .min_by(|a, b| {
                    let da = (a.x - p.x).hypot(a.z - p.z);
                    let db = (b.x - p.x).hypot(b.z - p.z);
                    da.total_cmp(&db).then_with(|| a.guid.0.cmp(&b.guid.0))
                }),
            16 => view
                .shadows
                .iter()
                .chain(view.mobs.iter())
                .filter(|s| s.can_see && !s.is_dead && s.prefab == "spider_dropper")
                .min_by(|a, b| {
                    let da = (a.x - p.x).hypot(a.z - p.z);
                    let db = (b.x - p.x).hypot(b.z - p.z);
                    da.total_cmp(&db).then_with(|| a.guid.0.cmp(&b.guid.0))
                }),
            _ => None,
        };
        if let Some(tgt) = target_ent {
            let (cx, cz) = clamp_click_to_range(p.x, p.z, tgt.x, tgt.z);
            rpcs.push(ClientRpc::LeftClick {
                action: "ATTACK".to_string(),
                x: cx,
                z: cz,
                target: Some(tgt.guid),
                released: false,
            });
        } else {
            push_move(&mut rpcs);
        }
        return Ok(rpcs);
    }

    push_move(&mut rpcs);

    match verb {
        0 => {}
        4 => rpcs.push(ClientRpc::UseItemFromInvTile {
            action: "EQUIP".to_string(),
            item_prefab: best_stowed_weapon_prefab(view),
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
            if let Some(l) = view
                .hazards
                .iter()
                .filter(|h| h.can_see && h.prefab == "lantern")
                .min_by(|a, b| {
                    let da = (a.x - p.x).hypot(a.z - p.z);
                    let db = (b.x - p.x).hypot(b.z - p.z);
                    da.total_cmp(&db).then_with(|| a.guid.0.cmp(&b.guid.0))
                })
            {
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
        13 => {
            rpcs.push(resolve_lantern_refuel_rpc(view, 3.2, 0.5)?);
        }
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
            if let Some(l) = view
                .hazards
                .iter()
                .filter(|h| h.can_see && h.prefab == "torch" && h.is_active_or_landed)
                .min_by(|a, b| {
                    let da = (a.x - p.x).hypot(a.z - p.z);
                    let db = (b.x - p.x).hypot(b.z - p.z);
                    da.total_cmp(&db).then_with(|| a.guid.0.cmp(&b.guid.0))
                })
            {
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
        17 => {
            if let Some(c) = view
                .loot
                .iter()
                .find(|l| l.can_see && l.prefab == "minotaurchest")
            {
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

    Ok(rpcs)
}

fn best_stowed_weapon_prefab(view: &ZeroCheatView) -> String {
    let inv = &view.player.inv;
    for pref in [
        "nightsword",
        "glasscutter",
        "hambat",
        "ruins_bat",
        "tentaclespike",
        "spear",
        "axe",
        "pickaxe",
    ] {
        if inv.items.iter().any(|it| it.prefab == pref) {
            return pref.to_string();
        }
    }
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

fn best_stowed_speed_prefab(view: &ZeroCheatView) -> String {
    if view.player.inv.items.iter().any(|it| it.prefab == "orangestaff") {
        "orangestaff".to_string()
    } else {
        "cane".to_string()
    }
}

fn best_stowed_head_armor_prefab(view: &ZeroCheatView) -> String {
    for pref in ["ruinshat", "slurtlehat", "footballhat", "wathgrithrhat"] {
        if view.player.inv.items.iter().any(|it| it.prefab == pref) {
            return pref.to_string();
        }
    }
    "footballhat".to_string()
}

fn best_stowed_body_armor_prefab(view: &ZeroCheatView) -> String {
    for pref in ["armorruins", "armormarble", "armorwood", "armorgrass"] {
        if view.player.inv.items.iter().any(|it| it.prefab == pref) {
            return pref.to_string();
        }
    }
    "armorwood".to_string()
}

fn best_quick_heal_prefab(view: &ZeroCheatView) -> String {
    for pref in ["trailmix", "butterflymuffin", "blue_cap", "butterflywings"] {
        if view.player.inv.items.iter().any(|it| it.prefab == pref) {
            return pref.to_string();
        }
    }
    "blue_cap".to_string()
}

fn best_slow_heal_prefab(view: &ZeroCheatView) -> String {
    for pref in ["perogies", "meat_dried", "smallmeat_dried"] {
        if view.player.inv.items.iter().any(|it| it.prefab == pref) {
            return pref.to_string();
        }
    }
    "perogies".to_string()
}
