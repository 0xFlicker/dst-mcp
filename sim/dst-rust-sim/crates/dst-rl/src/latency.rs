//! Deterministic Lag-Comp-OFF FIFO RPC delay queue, sim-tick observation delay ring, and
//! **DST Native RL v1 (`dst_native_v1` v1.0 Final)** 9-verb GUID-addressed `ClientRpc` translator.
//!
//! Preserves exact operator requirement: **Lag Compensation OFF** (`SetMovementPredictionEnabled(false)`),
//! monotonic FIFO delivery (`deliver_tick = max(last_deliver_tick, tick + sample_ticks)`), and
//! `IsPointInRange` (`distsq <= 4096`, i.e., `<= 64.0u`) click clamping matching `networkclientrpc.lua:43`.

use std::collections::VecDeque;

use dst_core::{DeterministicRng, Guid, TICK_DT_F32};
use serde::{Deserialize, Serialize};

use crate::error::RlError;
use crate::zero_cheat::{
    validate_native_masks, ZeroCheatView, NATIVE_V1_MAX_ENT_SLOTS, NATIVE_V1_MAX_INV_SLOTS,
    NATIVE_V1_MAX_REC_SLOTS, NATIVE_V1_MOVE_ACTIONS, NATIVE_V1_VERB_ACTIONS,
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

    /// Live-matched Lag-Comp-OFF profile (`180 ± 25 ms`).
    pub const fn live_lag_comp_off() -> Self {
        Self {
            rtt_mean_ms: 180.0,
            rtt_jitter_ms: 25.0,
            obs_delay_ticks: 0,
        }
    }
}

/// Canonical `dst_native_v1` (v1.0 Final) high-level action verbs (`0..9`).
///
/// Move-active verbs (`move_dir` emitted): `None` (`0`), `InvEquip` (`3`), `InvDrop` (`5`).
/// Buffered verbs (`move_dir` ignored so `DirectWalking` never cancels the action):
/// `WorldPrimary` (`1`), `WorldSecondary` (`2`), `InvUse` (`4`), `InvApplyInv` (`6`),
/// `InvApplyWorld` (`7`), `Craft` (`8`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NativeVerb {
    #[default]
    None = 0,
    WorldPrimary = 1,
    WorldSecondary = 2,
    InvEquip = 3,
    InvUse = 4,
    InvDrop = 5,
    InvApplyInv = 6,
    InvApplyWorld = 7,
    Craft = 8,
}

impl NativeVerb {
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::None),
            1 => Some(Self::WorldPrimary),
            2 => Some(Self::WorldSecondary),
            3 => Some(Self::InvEquip),
            4 => Some(Self::InvUse),
            5 => Some(Self::InvDrop),
            6 => Some(Self::InvApplyInv),
            7 => Some(Self::InvApplyWorld),
            8 => Some(Self::Craft),
            _ => None,
        }
    }

    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "NONE",
            Self::WorldPrimary => "WORLD_PRIMARY",
            Self::WorldSecondary => "WORLD_SECONDARY",
            Self::InvEquip => "INV_EQUIP",
            Self::InvUse => "INV_USE",
            Self::InvDrop => "INV_DROP",
            Self::InvApplyInv => "INV_APPLY_INV",
            Self::InvApplyWorld => "INV_APPLY_WORLD",
            Self::Craft => "CRAFT",
        }
    }

    /// `true` iff `move_dir` is active for this verb (`NONE`, `INV_EQUIP`, `INV_DROP`).
    #[inline]
    pub const fn is_move_active(self) -> bool {
        matches!(self, Self::None | Self::InvEquip | Self::InvDrop)
    }
}

/// Fixed 4-byte C-ABI `dst_native_v1` action tuple (`move_dir`, `verb`, `arg1`, `arg2`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct NativeAction {
    /// `0 = STOP`, `1..=8 = E, NE, N, NW, W, SW, S, SE`.
    pub move_dir: u8,
    /// `NativeVerb` discriminant (`0..9`).
    pub verb: u8,
    /// Primary pointer argument (`ent_slot`, `inv_slot`, `src_inv_slot`, or `rec_slot`).
    pub arg1: u8,
    /// Secondary pointer argument (`dst_inv_slot` or `dst_ent_slot` for `INV_APPLY_*`).
    pub arg2: u8,
}

impl NativeAction {
    pub const fn move_only(move_dir: u8) -> Self {
        Self {
            move_dir,
            verb: NativeVerb::None as u8,
            arg1: 0,
            arg2: 0,
        }
    }
}

/// Typed, GUID-addressed real DST client-to-server RPCs (`scripts/networkclientrpc.lua`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ClientRpc {
    DirectWalking {
        dx: f32,
        dz: f32,
    },
    StopWalking,
    LeftClick {
        action: String,
        x: f32,
        z: f32,
        target: Option<Guid>,
    },
    RightClick {
        action: String,
        x: f32,
        z: f32,
        target: Option<Guid>,
    },
    UseItemFromInvTile {
        action: String,
        item_guid: Guid,
    },
    DropItemFromInvTile {
        item_guid: Guid,
        single: bool,
    },
    ControllerUseItemOnItemFromInvTile {
        action: String,
        dst_guid: Guid,
        src_guid: Guid,
    },
    ControllerUseItemOnSceneFromInvTile {
        action: String,
        src_guid: Guid,
        target_guid: Guid,
    },
    MakeRecipeFromMenu {
        recipe: String,
    },
}

impl ClientRpc {
    /// Returns the DST `RPC.<Name>` identifier matching `scripts/networkclientrpc.lua`.
    pub fn rpc_name(&self) -> &'static str {
        match self {
            Self::DirectWalking { .. } => "DirectWalking",
            Self::StopWalking => "StopWalking",
            Self::LeftClick { .. } => "LeftClick",
            Self::RightClick { .. } => "RightClick",
            Self::UseItemFromInvTile { .. } => "UseItemFromInvTile",
            Self::DropItemFromInvTile { .. } => "DropItemFromInvTile",
            Self::ControllerUseItemOnItemFromInvTile { .. } => "ControllerUseItemOnItemFromInvTile",
            Self::ControllerUseItemOnSceneFromInvTile { .. } => {
                "ControllerUseItemOnSceneFromInvTile"
            }
            Self::MakeRecipeFromMenu { .. } => "MakeRecipeFromMenu",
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

    pub(crate) fn pending(&self) -> impl Iterator<Item = &QueuedRpc> {
        self.queue.iter()
    }

    pub fn pending_len(&self) -> usize {
        self.queue.len()
    }

    /// Returns `true` iff any in-flight client inventory/craft RPC is awaiting delivery,
    /// mirroring Build `768999` `inventory_classified:IsBusy()` / `builder_replica:IsBusy()` (`F-007`).
    pub fn has_pending_inventory_rpc(&self) -> bool {
        self.queue.iter().any(|q| {
            matches!(
                q.rpc,
                ClientRpc::UseItemFromInvTile { .. }
                    | ClientRpc::DropItemFromInvTile { .. }
                    | ClientRpc::ControllerUseItemOnItemFromInvTile { .. }
                    | ClientRpc::ControllerUseItemOnSceneFromInvTile { .. }
                    | ClientRpc::MakeRecipeFromMenu { .. }
            )
        })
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

    /// Consumes and returns the same snapshot as [`Self::read_at`], avoiding `.clone()` once the
    /// next periodic decision tick (`current_tick + next_step_ticks`) moves past this snapshot.
    ///
    /// Precondition: the caller pushes snapshots at every tick `t` where
    /// `(t + delay_ticks) % next_step_ticks == 0` (so the next read at `current_tick + next_step_ticks`
    /// is guaranteed to have a fresh entry at `next_target` once `next_target > front_tick`).
    pub fn take_at(&mut self, current_tick: u64, next_step_ticks: u64) -> Option<T> {
        if self.ring.is_empty() {
            return None;
        }
        if self.delay_ticks == 0 {
            return self.ring.pop_back().map(|(_, v)| v);
        }
        let target_tick = current_tick.saturating_sub(self.delay_ticks);
        while self.ring.len() >= 2 && self.ring[1].0 <= target_tick {
            self.ring.pop_front();
        }
        let next_target = current_tick
            .saturating_add(next_step_ticks)
            .saturating_sub(self.delay_ticks);
        let front_tick = self.ring[0].0;
        if next_step_ticks == 0 || next_target <= front_tick {
            Some(self.ring[0].1.clone())
        } else {
            self.ring.pop_front().map(|(_, v)| v)
        }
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

/// Converts a 9-way `dst_native_v1` movement index (`0 = STOP`, `1..=8 = E, NE, N, NW, W, SW, S, SE`)
/// to a unit `(dx, dz)` vector aligned with `clr8[move_dir - 1]`.
pub fn move_dir_to_vec(move_dir: u8) -> (f32, f32) {
    const DIAG: f32 = std::f32::consts::FRAC_1_SQRT_2;
    match move_dir {
        1 => (1.0, 0.0),     // E  (0 deg)
        2 => (DIAG, DIAG),   // NE (45 deg)
        3 => (0.0, 1.0),     // N  (90 deg)
        4 => (-DIAG, DIAG),  // NW (135 deg)
        5 => (-1.0, 0.0),    // W  (180 deg)
        6 => (-DIAG, -DIAG), // SW (225 deg)
        7 => (0.0, -1.0),    // S  (270 deg)
        8 => (DIAG, -DIAG),  // SE (315 deg)
        _ => (0.0, 0.0),     // STOP or out-of-range
    }
}

/// Clamps click coordinates `(x, z)` inside DST's `IsPointInRange` `64.0u` radius of `(px, pz)`.
pub fn clamp_click_to_range(px: f32, pz: f32, x: f32, z: f32) -> (f32, f32) {
    let dx = x - px;
    let dz = z - pz;
    let d2 = dx * dx + dz * dz;
    let max_d = MAX_CLICK_RANGE - 0.5;
    if d2 <= max_d * max_d || d2 <= 1e-12 {
        (x, z)
    } else {
        let scale = max_d / d2.sqrt();
        (px + dx * scale, pz + dz * scale)
    }
}

fn push_move_rpc(move_dir: u8, rpcs: &mut Vec<ClientRpc>) {
    if move_dir == 0 {
        rpcs.push(ClientRpc::StopWalking);
    } else {
        let (dx, dz) = move_dir_to_vec(move_dir);
        rpcs.push(ClientRpc::DirectWalking { dx, dz });
    }
}

/// Strictly validates `action` against `view.masks` and translates it into typed, GUID-addressed
/// real DST [`ClientRpc`] commands following the locked `dst_native_v1` v1.0 Final 9-verb rules:
/// - `NONE` (`0`): emits `DirectWalking` / `StopWalking` only.
/// - `INV_EQUIP` (`3`) & `INV_DROP` (`5`): instant inventory RPCs — emit movement RPC plus
///   inventory RPC (`move_active = true`).
/// - Buffered verbs (`WORLD_PRIMARY=1`, `WORLD_SECONDARY=2`, `INV_USE=4`, `INV_APPLY_INV=6`,
///   `INV_APPLY_WORLD=7`, `CRAFT=8`): emit ONLY the buffered-action RPC (ignoring `move_dir` on
///   that tick so `DirectWalking` never cancels the action; `move_active = false`).
pub fn translate_native_action(
    action: &NativeAction,
    view: &ZeroCheatView,
) -> Result<Vec<ClientRpc>, RlError> {
    // Share exact canonical mask validation with `encode_native_v1_into` (`F-016`).
    validate_native_masks(view)?;

    let move_idx = usize::from(action.move_dir);
    if move_idx >= NATIVE_V1_MOVE_ACTIONS {
        return Err(RlError::InvalidArg(format!(
            "move_dir {} out of range 0..{NATIVE_V1_MOVE_ACTIONS}",
            action.move_dir
        )));
    }
    if view.masks.move_mask[move_idx] == 0 {
        return Err(RlError::InvalidArg(format!(
            "move_dir {} is masked illegal",
            action.move_dir
        )));
    }

    let verb = NativeVerb::from_u8(action.verb).ok_or_else(|| {
        RlError::InvalidArg(format!(
            "verb {} out of range 0..{NATIVE_V1_VERB_ACTIONS}",
            action.verb
        ))
    })?;
    if view.masks.verb_mask[verb as usize] == 0 {
        return Err(RlError::InvalidArg(format!(
            "verb {} ({}) is masked illegal",
            verb.name(),
            action.verb
        )));
    }

    // F-017: Strictly require zero for all unused argument bytes per locked 4-byte NativeAction ABI.
    match verb {
        NativeVerb::None => {
            if action.arg1 != 0 || action.arg2 != 0 {
                return Err(RlError::InvalidArg(format!(
                    "verb NONE requires arg1 == 0 and arg2 == 0, got ({}, {})",
                    action.arg1, action.arg2
                )));
            }
        }
        NativeVerb::WorldPrimary
        | NativeVerb::WorldSecondary
        | NativeVerb::InvEquip
        | NativeVerb::InvUse
        | NativeVerb::InvDrop
        | NativeVerb::Craft => {
            if action.arg2 != 0 {
                return Err(RlError::InvalidArg(format!(
                    "verb {} requires unused arg2 == 0, got {}",
                    verb.name(),
                    action.arg2
                )));
            }
        }
        NativeVerb::InvApplyInv | NativeVerb::InvApplyWorld => {}
    }

    let mut rpcs = Vec::with_capacity(2);
    match verb {
        NativeVerb::None => {
            push_move_rpc(action.move_dir, &mut rpcs);
        }
        NativeVerb::WorldPrimary => {
            let slot = usize::from(action.arg1);
            if slot >= NATIVE_V1_MAX_ENT_SLOTS || view.masks.world_primary_mask[slot] == 0 {
                return Err(RlError::InvalidArg(format!(
                    "WORLD_PRIMARY entity slot {} is illegal or masked out",
                    action.arg1
                )));
            }
            let ent = view.entities.get(slot).ok_or_else(|| {
                RlError::InvalidArg(format!(
                    "WORLD_PRIMARY entity slot {} is empty",
                    action.arg1
                ))
            })?;
            let act = ent
                .primary_action
                .as_deref()
                .filter(|s| !s.is_empty() && *s == s.trim())
                .ok_or_else(|| {
                    RlError::InvalidArg(format!(
                        "WORLD_PRIMARY entity slot {} has no valid primary_action",
                        action.arg1
                    ))
                })?;
            let (cx, cz) = clamp_click_to_range(view.player.x, view.player.z, ent.x, ent.z);
            rpcs.push(ClientRpc::LeftClick {
                action: act.to_owned(),
                x: cx,
                z: cz,
                target: Some(ent.guid),
            });
        }
        NativeVerb::WorldSecondary => {
            let slot = usize::from(action.arg1);
            if slot >= NATIVE_V1_MAX_ENT_SLOTS || view.masks.world_secondary_mask[slot] == 0 {
                return Err(RlError::InvalidArg(format!(
                    "WORLD_SECONDARY entity slot {} is illegal or masked out",
                    action.arg1
                )));
            }
            let ent = view.entities.get(slot).ok_or_else(|| {
                RlError::InvalidArg(format!(
                    "WORLD_SECONDARY entity slot {} is empty",
                    action.arg1
                ))
            })?;
            let act = ent
                .secondary_action
                .as_deref()
                .filter(|s| !s.is_empty() && *s == s.trim())
                .ok_or_else(|| {
                    RlError::InvalidArg(format!(
                        "WORLD_SECONDARY entity slot {} has no valid secondary_action",
                        action.arg1
                    ))
                })?;
            let (cx, cz) = clamp_click_to_range(view.player.x, view.player.z, ent.x, ent.z);
            rpcs.push(ClientRpc::RightClick {
                action: act.to_owned(),
                x: cx,
                z: cz,
                target: Some(ent.guid),
            });
        }
        NativeVerb::InvEquip => {
            let slot = usize::from(action.arg1);
            if slot >= NATIVE_V1_MAX_INV_SLOTS || view.masks.inv_equip_mask[slot] == 0 {
                return Err(RlError::InvalidArg(format!(
                    "INV_EQUIP inventory slot {} is illegal or masked out",
                    action.arg1
                )));
            }
            let item = view
                .inv
                .get(slot)
                .and_then(|o| o.as_ref())
                .ok_or_else(|| {
                    RlError::InvalidArg(format!(
                        "INV_EQUIP inventory slot {} is empty",
                        action.arg1
                    ))
                })?;
            let act = view.masks.inv_equip_actions[slot]
                .as_deref()
                .or(item.equip_action.as_deref())
                .filter(|s| !s.is_empty() && *s == s.trim())
                .ok_or_else(|| {
                    RlError::InvalidArg(format!(
                        "INV_EQUIP inventory slot {} has no valid equip_action",
                        action.arg1
                    ))
                })?;
            push_move_rpc(action.move_dir, &mut rpcs);
            rpcs.push(ClientRpc::UseItemFromInvTile {
                action: act.to_owned(),
                item_guid: item.guid,
            });
        }
        NativeVerb::InvUse => {
            let slot = usize::from(action.arg1);
            if slot >= NATIVE_V1_MAX_INV_SLOTS || view.masks.inv_use_mask[slot] == 0 {
                return Err(RlError::InvalidArg(format!(
                    "INV_USE inventory slot {} is illegal or masked out",
                    action.arg1
                )));
            }
            let item = view
                .inv
                .get(slot)
                .and_then(|o| o.as_ref())
                .ok_or_else(|| {
                    RlError::InvalidArg(format!(
                        "INV_USE inventory slot {} is empty",
                        action.arg1
                    ))
                })?;
            let act = view.masks.inv_use_actions[slot]
                .as_deref()
                .or(item.use_action.as_deref())
                .filter(|s| !s.is_empty() && *s == s.trim())
                .ok_or_else(|| {
                    RlError::InvalidArg(format!(
                        "INV_USE inventory slot {} has no valid use_action",
                        action.arg1
                    ))
                })?;
            // Buffered action — NEVER emit movement RPC on this tick!
            if act == "TOSS" || (act == "CASTSPELL" && item.toss_target.is_some()) {
                let [tx, tz] = item.toss_target.ok_or_else(|| {
                    RlError::InvalidArg(format!(
                        "INV_USE inventory slot {} {act} missing client landing point",
                        action.arg1
                    ))
                })?;
                rpcs.push(ClientRpc::RightClick {
                    action: act.to_owned(),
                    x: tx,
                    z: tz,
                    target: None,
                });
            } else {
                rpcs.push(ClientRpc::UseItemFromInvTile {
                    action: act.to_owned(),
                    item_guid: item.guid,
                });
            }
        }
        NativeVerb::InvDrop => {
            let slot = usize::from(action.arg1);
            if slot >= NATIVE_V1_MAX_INV_SLOTS || view.masks.inv_drop_mask[slot] == 0 {
                return Err(RlError::InvalidArg(format!(
                    "INV_DROP inventory slot {} is illegal or masked out",
                    action.arg1
                )));
            }
            let item = view
                .inv
                .get(slot)
                .and_then(|o| o.as_ref())
                .ok_or_else(|| {
                    RlError::InvalidArg(format!(
                        "INV_DROP inventory slot {} is empty",
                        action.arg1
                    ))
                })?;
            push_move_rpc(action.move_dir, &mut rpcs);
            rpcs.push(ClientRpc::DropItemFromInvTile {
                item_guid: item.guid,
                single: true,
            });
        }
        NativeVerb::InvApplyInv => {
            let src = usize::from(action.arg1);
            let dst = usize::from(action.arg2);
            if src >= NATIVE_V1_MAX_INV_SLOTS || dst >= NATIVE_V1_MAX_INV_SLOTS || src == dst {
                return Err(RlError::InvalidArg(format!(
                    "INV_APPLY_INV pair ({}, {}) is invalid",
                    action.arg1, action.arg2
                )));
            }
            let flat_idx = src * NATIVE_V1_MAX_INV_SLOTS + dst;
            if view.masks.inv_apply_inv_mask[flat_idx] == 0 {
                return Err(RlError::InvalidArg(format!(
                    "INV_APPLY_INV pair ({}, {}) is masked out",
                    action.arg1, action.arg2
                )));
            }
            let src_item = view
                .inv
                .get(src)
                .and_then(|o| o.as_ref())
                .ok_or_else(|| {
                    RlError::InvalidArg(format!(
                        "INV_APPLY_INV src slot {} is empty",
                        action.arg1
                    ))
                })?;
            let dst_item = view
                .inv
                .get(dst)
                .and_then(|o| o.as_ref())
                .ok_or_else(|| {
                    RlError::InvalidArg(format!(
                        "INV_APPLY_INV dst slot {} is empty",
                        action.arg2
                    ))
                })?;
            let act = view
                .masks
                .inv_apply_inv_actions
                .get(&(action.arg1, action.arg2))
                .filter(|s| !s.is_empty() && s.as_str() == s.trim())
                .ok_or_else(|| {
                    RlError::InvalidArg(format!(
                        "INV_APPLY_INV pair ({}, {}) has no valid registered action",
                        action.arg1, action.arg2
                    ))
                })?;
            rpcs.push(ClientRpc::ControllerUseItemOnItemFromInvTile {
                action: act.clone(),
                dst_guid: dst_item.guid,
                src_guid: src_item.guid,
            });
        }
        NativeVerb::InvApplyWorld => {
            let src = usize::from(action.arg1);
            let ent_idx = usize::from(action.arg2);
            if src >= NATIVE_V1_MAX_INV_SLOTS || ent_idx >= NATIVE_V1_MAX_ENT_SLOTS {
                return Err(RlError::InvalidArg(format!(
                    "INV_APPLY_WORLD pair ({}, {}) is out of bounds",
                    action.arg1, action.arg2
                )));
            }
            let flat_idx = src * NATIVE_V1_MAX_ENT_SLOTS + ent_idx;
            if view.masks.inv_apply_world_mask[flat_idx] == 0 {
                return Err(RlError::InvalidArg(format!(
                    "INV_APPLY_WORLD pair ({}, {}) is masked out",
                    action.arg1, action.arg2
                )));
            }
            let src_item = view
                .inv
                .get(src)
                .and_then(|o| o.as_ref())
                .ok_or_else(|| {
                    RlError::InvalidArg(format!(
                        "INV_APPLY_WORLD src slot {} is empty",
                        action.arg1
                    ))
                })?;
            let ent = view.entities.get(ent_idx).ok_or_else(|| {
                RlError::InvalidArg(format!(
                    "INV_APPLY_WORLD entity slot {} is empty",
                    action.arg2
                ))
            })?;
            let act = view
                .masks
                .inv_apply_world_actions
                .get(&(action.arg1, action.arg2))
                .filter(|s| !s.is_empty() && s.as_str() == s.trim())
                .ok_or_else(|| {
                    RlError::InvalidArg(format!(
                        "INV_APPLY_WORLD pair ({}, {}) has no valid registered action",
                        action.arg1, action.arg2
                    ))
                })?;
            rpcs.push(ClientRpc::ControllerUseItemOnSceneFromInvTile {
                action: act.clone(),
                src_guid: src_item.guid,
                target_guid: ent.guid,
            });
        }
        NativeVerb::Craft => {
            let slot = usize::from(action.arg1);
            if slot >= NATIVE_V1_MAX_REC_SLOTS || view.masks.craft_mask[slot] == 0 {
                return Err(RlError::InvalidArg(format!(
                    "CRAFT recipe slot {} is illegal or masked out",
                    action.arg1
                )));
            }
            let rec = view.recipes.get(slot).ok_or_else(|| {
                RlError::InvalidArg(format!(
                    "CRAFT recipe slot {} is empty",
                    action.arg1
                ))
            })?;
            if !rec.can_build || rec.name.is_empty() || rec.name != rec.name.trim() {
                return Err(RlError::InvalidArg(format!(
                    "CRAFT recipe slot {} ({:?}) is not currently buildable",
                    action.arg1, rec.name
                )));
            }
            rpcs.push(ClientRpc::MakeRecipeFromMenu {
                recipe: rec.name.clone(),
            });
        }
    }

    Ok(rpcs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zero_cheat::{ClientInvSlot, InvSlotKind};

    #[test]
    fn f017_translate_rejects_nonzero_unused_action_bytes() {
        let mut view = ZeroCheatView::default();
        view.inv[0] = Some(ClientInvSlot {
            guid: Guid(50),
            slot_kind: InvSlotKind::Hands,
            prefab: "axe".to_owned(),
            equip_action: Some("UNEQUIP".to_owned()),
            ..ClientInvSlot::default()
        });
        view.masks.inv_equip_mask[0] = 1;
        view.masks.inv_equip_actions[0] = Some("UNEQUIP".to_owned());
        view.masks.recompute_verb_mask();

        // NONE with nonzero arg1 or arg2 MUST fail (`F-017`).
        assert!(translate_native_action(
            &NativeAction {
                move_dir: 0,
                verb: 0,
                arg1: 1,
                arg2: 0,
            },
            &view
        )
        .is_err());
        assert!(translate_native_action(
            &NativeAction {
                move_dir: 0,
                verb: 0,
                arg1: 0,
                arg2: 255,
            },
            &view
        )
        .is_err());

        // 1-arg verb (INV_EQUIP) with nonzero arg2 MUST fail (`F-017`).
        assert!(translate_native_action(
            &NativeAction {
                move_dir: 1,
                verb: NativeVerb::InvEquip as u8,
                arg1: 0,
                arg2: 7,
            },
            &view
        )
        .is_err());

        // Exact zero unused bytes succeed!
        let rpcs = translate_native_action(
            &NativeAction {
                move_dir: 1,
                verb: NativeVerb::InvEquip as u8,
                arg1: 0,
                arg2: 0,
            },
            &view,
        )
        .unwrap();
        assert_eq!(rpcs.len(), 2);

        // F-016 (R3): Whitespace-padded action string MUST NOT pass translation!
        let mut padded = view.clone();
        padded.masks.inv_equip_actions[0] = Some(" UNEQUIP ".to_owned());
        assert!(translate_native_action(
            &NativeAction {
                move_dir: 0,
                verb: NativeVerb::InvEquip as u8,
                arg1: 0,
                arg2: 0,
            },
            &padded,
        )
        .is_err());
    }

    #[test]
    fn f001_inv_use_toss_translates_to_point_targeted_right_click() {
        let mut view = ZeroCheatView::default();
        view.player.has_torch_toss = true;
        view.inv[0] = Some(ClientInvSlot {
            guid: Guid(77),
            slot_kind: InvSlotKind::Hands,
            prefab: "torch".to_owned(),
            pct: 0.8,
            is_equippable: true,
            equip_slot: crate::zero_cheat::EquipSlotKind::Hands,
            can_toss_torch: true,
            toss_target: Some([2.25, -1.5]),
            use_action: Some("TOSS".to_owned()),
            ..ClientInvSlot::default()
        });
        view.masks.inv_use_mask[0] = 1;
        view.masks.inv_use_actions[0] = Some("TOSS".to_owned());
        view.masks.recompute_verb_mask();

        let rpcs = translate_native_action(
            &NativeAction {
                move_dir: 3, // Buffered InvUse must NOT emit DirectWalking!
                verb: NativeVerb::InvUse as u8,
                arg1: 0,
                arg2: 0,
            },
            &view,
        )
        .unwrap();
        assert_eq!(rpcs.len(), 1);
        match &rpcs[0] {
            ClientRpc::RightClick {
                action,
                x,
                z,
                target,
            } => {
                assert_eq!(action, "TOSS");
                assert!((*x - 2.25).abs() < 1e-6);
                assert!((*z - (-1.5)).abs() < 1e-6);
                assert_eq!(*target, None);
            }
            other => panic!("expected point-targeted RightClick TOSS, got {other:?}"),
        }

        // Missing client-resolved landing point must fail fast.
        let mut missing_target = view.clone();
        missing_target.inv[0].as_mut().unwrap().toss_target = None;
        assert!(translate_native_action(
            &NativeAction {
                move_dir: 0,
                verb: NativeVerb::InvUse as u8,
                arg1: 0,
                arg2: 0,
            },
            &missing_target,
        )
        .is_err());
    }
}
