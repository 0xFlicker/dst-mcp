//! Lag-Compensation-OFF FIFO RPC delay ring buffer (`150-220 ms` eval, `120-260 ms` training)
//! and factored `combat_v1` action space (`move_17` + `verb_40`).
//!
//! Zero heap allocations on hot path: uses a fixed 32-slot circular buffer.

use crate::config::{LatencyConfig, TICK_RATE_HZ, UTILITY_VERBS, VERB_ACTIONS};
use crate::rng::Rng;

/// All 40 discrete verb actions (`0..=23` utility verbs + `24..=39` pointer `ATTACK(slot_k)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum VerbAction {
    None = 0,
    EquipHambat = 1,
    EquipSpear = 2,
    EquipAxe = 3,
    EquipPickaxe = 4,
    UnequipHands = 5,
    EquipFootballhat = 6,
    EquipArmorwood = 7,
    DetachHead = 8,
    PickupGroundGear = 9,
    EquipLantern = 10,
    EquipTorch = 11,
    DropLantern = 12,
    PickupLantern = 13,
    TossTorch = 14,
    PickupTorch = 15,
    RefuelLantern = 16,
    EatGlowberry = 17,
    EatHealQuick = 18,
    EatHealMeat = 19,
    PlayPanflute = 20,
    CraftTorch = 21,
    CraftFootballhat = 22,
    CraftArmorwood = 23,
    AttackSlot0 = 24,
    AttackSlot1 = 25,
    AttackSlot2 = 26,
    AttackSlot3 = 27,
    AttackSlot4 = 28,
    AttackSlot5 = 29,
    AttackSlot6 = 30,
    AttackSlot7 = 31,
    AttackSlot8 = 32,
    AttackSlot9 = 33,
    AttackSlot10 = 34,
    AttackSlot11 = 35,
    AttackSlot12 = 36,
    AttackSlot13 = 37,
    AttackSlot14 = 38,
    AttackSlot15 = 39,
}

impl VerbAction {
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        if (v as usize) < VERB_ACTIONS {
            // SAFETY: `VerbAction` is `#[repr(u8)]` covering contiguous values `0..=39`.
            unsafe { std::mem::transmute(v) }
        } else {
            Self::None
        }
    }

    #[inline]
    pub fn attack_slot(slot: usize) -> Self {
        if slot < 16 {
            Self::from_u8((UTILITY_VERBS + slot) as u8)
        } else {
            Self::None
        }
    }

    #[inline]
    pub fn pointer_slot(self) -> Option<usize> {
        let code = self as usize;
        if code >= UTILITY_VERBS && code < VERB_ACTIONS {
            Some(code - UTILITY_VERBS)
        } else {
            None
        }
    }

    #[inline]
    pub fn is_attack(self) -> bool {
        (self as usize) >= UTILITY_VERBS
    }

    #[inline]
    pub fn is_instant_equip(self) -> bool {
        matches!(
            self,
            Self::EquipHambat
                | Self::EquipSpear
                | Self::EquipAxe
                | Self::EquipPickaxe
                | Self::UnequipHands
                | Self::EquipFootballhat
                | Self::EquipArmorwood
                | Self::DetachHead
                | Self::EquipLantern
                | Self::EquipTorch
        )
    }

    pub fn name(self) -> &'static str {
        const NAMES: [&str; VERB_ACTIONS] = [
            "NONE",
            "EQUIP_HAMBAT",
            "EQUIP_SPEAR",
            "EQUIP_AXE",
            "EQUIP_PICKAXE",
            "UNEQUIP_HANDS",
            "EQUIP_FOOTBALLHAT",
            "EQUIP_ARMORWOOD",
            "DETACH_HEAD",
            "PICKUP_GROUND_GEAR",
            "EQUIP_LANTERN",
            "EQUIP_TORCH",
            "DROP_LANTERN",
            "PICKUP_LANTERN",
            "TOSS_TORCH",
            "PICKUP_TORCH",
            "REFUEL_LANTERN",
            "EAT_GLOWBERRY",
            "EAT_HEAL_QUICK",
            "EAT_HEAL_MEAT",
            "PLAY_PANFLUTE",
            "CRAFT_TORCH",
            "CRAFT_FOOTBALLHAT",
            "CRAFT_ARMORWOOD",
            "ATTACK_SLOT_0",
            "ATTACK_SLOT_1",
            "ATTACK_SLOT_2",
            "ATTACK_SLOT_3",
            "ATTACK_SLOT_4",
            "ATTACK_SLOT_5",
            "ATTACK_SLOT_6",
            "ATTACK_SLOT_7",
            "ATTACK_SLOT_8",
            "ATTACK_SLOT_9",
            "ATTACK_SLOT_10",
            "ATTACK_SLOT_11",
            "ATTACK_SLOT_12",
            "ATTACK_SLOT_13",
            "ATTACK_SLOT_14",
            "ATTACK_SLOT_15",
        ];
        NAMES[self as usize]
    }
}

/// Precomputed 16 compass unit vectors aligned 1:1 with `rays_16[0..16]`.
pub const COMPASS_16: [(f32, f32); 16] = [
    (1.000_000_0, 0.000_000_0),
    (0.923_879_5, 0.382_683_43),
    (0.707_106_77, 0.707_106_77),
    (0.382_683_43, 0.923_879_5),
    (0.000_000_0, 1.000_000_0),
    (-0.382_683_43, 0.923_879_5),
    (-0.707_106_77, 0.707_106_77),
    (-0.923_879_5, 0.382_683_43),
    (-1.000_000_0, 0.000_000_0),
    (-0.923_879_5, -0.382_683_43),
    (-0.707_106_77, -0.707_106_77),
    (-0.382_683_43, -0.923_879_5),
    (0.000_000_0, -1.000_000_0),
    (0.382_683_43, -0.923_879_5),
    (0.707_106_77, -0.707_106_77),
    (0.923_879_5, -0.382_683_43),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PolicyAction {
    /// `0` = STOP/HOLD, `1..=16` = 16 compass directions aligned 1:1 with `rays_16`.
    pub move_dir: u8,
    pub verb: VerbAction,
    /// Resolved client-visible entity GUID when `verb` is `ATTACK(slot_k)` at send time.
    /// `0` if not an attack or slot empty. Mirrors live pointer dispatch (`target_id` GUID!).
    pub target_guid: u32,
}

impl PolicyAction {
    pub const HOLD: Self = Self {
        move_dir: 0,
        verb: VerbAction::None,
        target_guid: 0,
    };

    #[inline]
    pub fn new(move_dir: u8, verb: VerbAction) -> Self {
        Self {
            move_dir: if move_dir > 16 { 0 } else { move_dir },
            verb,
            target_guid: 0,
        }
    }

    #[inline]
    pub fn with_target(move_dir: u8, verb: VerbAction, target_guid: u32) -> Self {
        Self {
            move_dir: if move_dir > 16 { 0 } else { move_dir },
            verb,
            target_guid,
        }
    }

    #[inline]
    pub fn move_vec(move_dir: u8) -> Option<(f32, f32)> {
        if move_dir == 0 || move_dir > 16 {
            None
        } else {
            Some(COMPASS_16[(move_dir - 1) as usize])
        }
    }

    #[inline]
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

const RING_CAP: usize = 32;

#[derive(Clone, Copy, Debug)]
struct PendingCmd {
    deliver_tick: u64,
    action: PolicyAction,
}

impl Default for PendingCmd {
    fn default() -> Self {
        Self {
            deliver_tick: 0,
            action: PolicyAction::HOLD,
        }
    }
}

/// Zero-allocation fixed-size FIFO RTT ring buffer.
#[derive(Clone, Debug)]
pub struct LatencyQueue {
    cfg: LatencyConfig,
    episode_mean_ms: f32,
    buf: [PendingCmd; RING_CAP],
    head: usize,
    len: usize,
    last_deliver_tick: u64,
}

impl LatencyQueue {
    pub fn new(cfg: LatencyConfig, rng: &mut Rng) -> Self {
        let episode_mean_ms = if cfg.max_ms > cfg.min_ms {
            let lo = cfg.min_ms.max(cfg.mean_ms - cfg.jitter_ms);
            let hi = cfg.max_ms.min(cfg.mean_ms + cfg.jitter_ms);
            if hi > lo {
                rng.range_f32(lo, hi)
            } else {
                cfg.mean_ms.clamp(cfg.min_ms, cfg.max_ms)
            }
        } else {
            cfg.mean_ms
        };
        Self {
            cfg,
            episode_mean_ms,
            buf: [PendingCmd::default(); RING_CAP],
            head: 0,
            len: 0,
            last_deliver_tick: 0,
        }
    }

    #[inline]
    pub fn episode_mean_ms(&self) -> f32 {
        self.episode_mean_ms
    }

    #[inline]
    pub fn config(&self) -> LatencyConfig {
        self.cfg
    }

    #[inline]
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

    #[inline]
    pub fn push(&mut self, current_tick: u64, action: PolicyAction, rng: &mut Rng) {
        let delay = self.sample_delay_ticks(rng);
        let deliver_tick = (current_tick + delay).max(self.last_deliver_tick);
        self.last_deliver_tick = deliver_tick;
        if self.len == RING_CAP {
            // Drop oldest if saturated (only possible if >32 un-drained actions stacked).
            self.head = (self.head + 1) % RING_CAP;
            self.len -= 1;
        }
        let tail = (self.head + self.len) % RING_CAP;
        self.buf[tail] = PendingCmd {
            deliver_tick,
            action,
        };
        self.len += 1;
    }

    /// Pop next ready command in FIFO order (zero heap allocation).
    #[inline]
    pub fn pop_ready(&mut self, current_tick: u64) -> Option<PolicyAction> {
        if self.len == 0 {
            return None;
        }
        let front = self.buf[self.head];
        if front.deliver_tick <= current_tick {
            self.head = (self.head + 1) % RING_CAP;
            self.len -= 1;
            Some(front.action)
        } else {
            None
        }
    }

    #[inline]
    pub fn pending_len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn last_deliver_tick(&self) -> u64 {
        self.last_deliver_tick
    }

    /// Iterate pending commands strictly for deterministic `state_hash()`.
    pub fn iter_pending(&self) -> impl Iterator<Item = (u64, u8, u8, u32)> + '_ {
        (0..self.len).map(move |i| {
            let c = self.buf[(self.head + i) % RING_CAP];
            (c.deliver_tick, c.action.move_dir, c.action.verb as u8, c.action.target_guid)
        })
    }

    pub fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
        self.last_deliver_tick = 0;
    }
}
