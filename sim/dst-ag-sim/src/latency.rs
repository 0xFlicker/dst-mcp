//! Lag-Compensation-OFF FIFO RPC delay queue (150–250 ms round-trip with jitter).
//! Actions emitted at server tick `t` are held in this ring buffer and delivered
//! strictly in FIFO order at tick `t + delay_ticks`.

use std::collections::VecDeque;

use crate::config::{LatencyConfig, TICK_RATE_HZ};
use crate::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum VerbAction {
    None = 0,
    AttackAg = 1,
    AttackNearestBeak = 2,
    AttackNearestCrawler = 3,
    EquipHambat = 4,
    EquipLantern = 5,
    EquipTorch = 6,
    DropLantern = 7,
    PickupLantern = 8,
    EatGlowberry = 9,
    EatBluecap = 10,
    CraftFootballhat = 11,
    CraftTorch = 12,
    RefuelLantern = 13,
    TossTorch = 14,
    PickupTorch = 15,
    AttackNearestSpider = 16,
    OpenChest = 17,
}

impl VerbAction {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::AttackAg,
            2 => Self::AttackNearestBeak,
            3 => Self::AttackNearestCrawler,
            4 => Self::EquipHambat,
            5 => Self::EquipLantern,
            6 => Self::EquipTorch,
            7 => Self::DropLantern,
            8 => Self::PickupLantern,
            9 => Self::EatGlowberry,
            10 => Self::EatBluecap,
            11 => Self::CraftFootballhat,
            12 => Self::CraftTorch,
            13 => Self::RefuelLantern,
            14 => Self::TossTorch,
            15 => Self::PickupTorch,
            16 => Self::AttackNearestSpider,
            17 => Self::OpenChest,
            _ => Self::None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::None => "NONE",
            Self::AttackAg => "ATTACK_AG",
            Self::AttackNearestBeak => "ATTACK_NEAREST_BEAK",
            Self::AttackNearestCrawler => "ATTACK_NEAREST_CRAWLER",
            Self::EquipHambat => "EQUIP_HAMBAT",
            Self::EquipLantern => "EQUIP_LANTERN",
            Self::EquipTorch => "EQUIP_TORCH",
            Self::DropLantern => "DROP_LANTERN",
            Self::PickupLantern => "PICKUP_LANTERN",
            Self::EatGlowberry => "EAT_GLOWBERRY",
            Self::EatBluecap => "EAT_BLUECAP",
            Self::CraftFootballhat => "CRAFT_FOOTBALLHAT",
            Self::CraftTorch => "CRAFT_TORCH",
            Self::RefuelLantern => "REFUEL_LANTERN",
            Self::TossTorch => "TOSS_TORCH",
            Self::PickupTorch => "PICKUP_TORCH",
            Self::AttackNearestSpider => "ATTACK_NEAREST_SPIDER",
            Self::OpenChest => "OPEN_CHEST",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PolicyAction {
    /// 0 = STOP/HOLD, 1..=16 = 16 compass world-space directions `(cos θ, sin θ)`.
    pub move_dir: u8,
    pub verb: VerbAction,
}

impl PolicyAction {
    pub const HOLD: Self = Self {
        move_dir: 0,
        verb: VerbAction::None,
    };

    pub fn new(move_dir: u8, verb: VerbAction) -> Self {
        Self {
            move_dir: if move_dir > 16 { 0 } else { move_dir },
            verb,
        }
    }

    /// World-space unit direction `(cos θ, sin θ)` for `move_dir` in `1..=16`.
    #[inline]
    pub fn move_vec(move_dir: u8) -> Option<(f32, f32)> {
        if move_dir == 0 || move_dir > 16 {
            return None;
        }
        let ang = ((move_dir - 1) as f32) * (std::f32::consts::TAU / 16.0);
        Some((ang.cos(), ang.sin()))
    }

    /// Quantize any world-space vector `(dx, dz)` to the nearest `1..=16` compass bin.
    pub fn quantize_dir(dx: f32, dz: f32) -> u8 {
        if dx * dx + dz * dz < 1e-4 {
            return 0;
        }
        let mut ang = dz.atan2(dx);
        if ang < 0.0 {
            ang += std::f32::consts::TAU;
        }
        let bin = ((ang / (std::f32::consts::TAU / 16.0)).round() as u32) % 16;
        (bin as u8) + 1
    }
}

#[derive(Clone, Copy, Debug)]
struct PendingCmd {
    deliver_tick: u64,
    action: PolicyAction,
}

#[derive(Clone, Debug)]
pub struct LatencyQueue {
    cfg: LatencyConfig,
    episode_mean_ms: f32,
    queue: VecDeque<PendingCmd>,
    last_deliver_tick: u64,
}

impl LatencyQueue {
    pub fn new(cfg: LatencyConfig, rng: &mut Rng) -> Self {
        let episode_mean_ms = if cfg.max_ms > cfg.min_ms {
            rng.range_f32(cfg.min_ms.max(cfg.mean_ms - cfg.jitter_ms), cfg.max_ms.min(cfg.mean_ms + cfg.jitter_ms))
        } else {
            cfg.mean_ms
        };
        Self {
            cfg,
            episode_mean_ms,
            queue: VecDeque::with_capacity(16),
            last_deliver_tick: 0,
        }
    }

    pub fn episode_mean_ms(&self) -> f32 {
        self.episode_mean_ms
    }

    pub fn config(&self) -> &LatencyConfig {
        &self.cfg
    }

    pub fn sample_delay_ticks(&self, rng: &mut Rng) -> u64 {
        let ms = if self.cfg.jitter_ms > 0.0 {
            (self.episode_mean_ms + rng.range_f32(-self.cfg.jitter_ms, self.cfg.jitter_ms))
                .clamp(self.cfg.min_ms, self.cfg.max_ms)
        } else {
            self.episode_mean_ms.clamp(self.cfg.min_ms, self.cfg.max_ms)
        };
        if ms <= 0.0 {
            0
        } else {
            ((ms / 1000.0) * (TICK_RATE_HZ as f32)).round() as u64
        }
    }

    pub fn push(&mut self, current_tick: u64, action: PolicyAction, rng: &mut Rng) {
        let delay = self.sample_delay_ticks(rng);
        let deliver_tick = (current_tick + delay).max(self.last_deliver_tick);
        self.last_deliver_tick = deliver_tick;
        self.queue.push_back(PendingCmd {
            deliver_tick,
            action,
        });
    }

    /// Pop all commands whose delivery tick is `<= current_tick` in FIFO order.
    pub fn drain_ready(&mut self, current_tick: u64) -> Vec<PolicyAction> {
        let mut ready = Vec::new();
        while let Some(front) = self.queue.front() {
            if front.deliver_tick <= current_tick {
                ready.push(self.queue.pop_front().unwrap().action);
            } else {
                break;
            }
        }
        ready
    }

    pub fn pending_len(&self) -> usize {
        self.queue.len()
    }

    pub fn last_deliver_tick(&self) -> u64 {
        self.last_deliver_tick
    }

    /// Expose ordered pending commands strictly for deterministic `state_hash()` verification.
    pub fn iter_pending(&self) -> impl Iterator<Item = (u64, u8, u8)> + '_ {
        self.queue
            .iter()
            .map(|c| (c.deliver_tick, c.action.move_dir, c.action.verb as u8))
    }

    pub fn clear(&mut self) {
        self.queue.clear();
        self.last_deliver_tick = 0;
    }
}
