//! Complete 40-species Build `768999` 30 Hz mob stategraph & brain simulator (`combat_v1`).
//!
//! Enforces ALL 15 non-negotiable Build `768999` ground-truth rules from `docs/COMBAT_ONTOLOGY.md`,
//! cleanly separating authoritative server state from client-visible `UnifiedAnim` & replicated tags.

use crate::arena::{dist, dist_sq, ArenaState};
use crate::config::*;
use crate::hazards::{GroundLoot, HazardWorld, LootItem};
use crate::player::Player;
use crate::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MobState {
    Idle,
    Walk,
    Run,
    Taunt,
    Windup,
    Attack,
    AttackRecover,
    Hit,
    SleepPre,
    Sleeping,
    SleepPst,
    ShellHide,
    ShellEmerge,
    BurrowIdle,
    BurrowMove,
    Lure,
    TeleportDisappear,
    TeleportAppear,
    HornPincerDisappear,
    HornPincerHidden,
    RookPawLoop,
    RookCharge,
    RookCollide,
    RookSkid,
    SlurperHeadslurp,
    SlurperMiss,
    DropperEnter,
    MolePeek,
    MoleStunned,
    EatLoot,
    OtterSteal,
    Dead,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttackMode {
    Melee,
    WarriorLeap,
    SpitterSpit,
    MonkeyThrow,
    BishopCast,
    MovingMelee, // ruinsnightmare moving atk_walk_pre (F20 impact vs F16 static)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MobTarget {
    None,
    Player,
}

#[derive(Clone, Debug)]
pub struct Mob {
    pub id: u32,
    pub species: SpeciesId,
    pub x: f32,
    pub z: f32,
    pub vx: f32,
    pub vz: f32,
    pub rot_rad: f32,
    pub home_x: f32,
    pub home_z: f32,

    // Authoritative hidden server state (NEVER read by `obs.rs`!)
    pub hp: f32,
    pub max_hp: f32,
    pub state: MobState,
    pub state_ticks: u32,
    pub state_dur_ticks: u32,
    pub atk_mode: AttackMode,
    pub atk_hit_done: bool,
    pub atk_period: f32,
    pub atk_cd: f32,
    /// Exact integer tick attack cooldown (`CX-25a`: zero `f32` `1/30` `+1t` drift!).
    pub atk_cd_ticks: u32,
    pub target: MobTarget,
    pub chase_timer: f32,
    /// `CX-03`: tracks `ChaseAndAttack.startruntime != nil` (invalidated ONLY on outgoing hit/miss, NEVER `take_hit`!).
    pub chase_timer_armed: bool,
    pub hit_recovery_rem: f32,
    pub hitreact_count: u32,
    /// `rev 7`: exact tick of last hit reaction + monotonic tick counter since last hit reaction
    /// for dynamic retroactive `KNIGHT_DODGE_HIT_RECOVERY = 2.0s` (`commonstates.lua:106-143`, `knightbrain.lua:68-80`).
    pub last_hit_tick: Option<u64>,
    pub ticks_since_last_hit: u32,
    pub retarget_ticks: u32,
    pub walk_cycle_tick: u32,

    // Species-specific authoritative state (hidden from actor!)
    pub shell_dmg_taken: f32,
    pub shell_timer: f32,
    pub runcancels: u8,
    pub rook_charge_ticks: u32,
    pub rook_hit_player_cd: f32,
    pub rook_hit_mobs_mask: u32, // per-charge debounce bitmask across mob indices
    pub rook_hit_target: bool,   // CX-05: restarts CD on exit without halting before collateral sweep
    pub bishop_reticle_id: u32,
    pub bishop_locked_x: f32,
    pub bishop_locked_z: f32,
    pub bishop_tracking_speed: f32,
    pub franken_walk_secs: f32,
    pub franken_run_speed: f32,
    pub poop_ammo: u8,
    pub sleep_rem_secs: f32,
    pub sleeper_testperiod: f32,
    /// `rev 12`: `true` during natural nighttime sleep (NOT Pan Flute deep sleep), allowing Build `768999`
    /// `RetargetFn` to wake sleeping `Tallbird` and `LightningGoatCharged` when Wilson enters aggro range!
    pub natural_sleep: bool,
    /// `rev 12`: Normal `LightningGoat` `0.25s` (`8t`) face-player pause before fleeing (`lightninggoatbrain.lua:16-19,51-54`).
    pub goat_face_ticks: u32,
    pub burn_rem_secs: f32,
    pub ooc_secs: f32,
    pub regen_accum_ticks: u32, // CX-14 / P1-2: discrete regen cadence for bunnyman & surface chess
    pub panic_fleeing: bool,    // CX-14: bunnyman 6u->30u panic hysteresis
    pub fleeing_runaway: bool,  // rev 5: active `RunAway` hysteresis flag (separate from chase `Run`)
    pub battlecry_cd: f32,
    pub chase_active: bool,
    /// CX-07 (`combat.lua:829-843`, `chaseandattack.lua:96-117`): re-arms `startruntime` + `BattleCry`
    /// ONLY on a `0.125s` (`4t`) brain visit where `!is_attack_tag && atk_cd_ticks > 0`!
    pub need_rearm_chase_bc: bool,
    pub bt_visit_ticks: u8,
    pub buffered_doattack: bool, // CX-25f: buffers `doattack` during hit states (knight/bishop/rook/bat)
    pub shadow_deaggro_rem: f32,
    pub shadow_provoked_rem: f32,
    pub sane_since_tick: u64,        // CX-23b: overlapping sanity-shadow deaggro window
    pub last_was_attacked_tick: u64, // CX-23b: overlapping +6s provoked window
    pub coldness: f32,               // CX-22c: icehound AoE freeze on nearby freezable mobs
    pub cold_wearoff_rem: f32,
    pub frozen_ticks: u32,
    pub horn_reappear_rem: f32,
    pub frog_hop_tick: u32,
    pub butterfly_hover_ticks: u32,
    pub butterfly_wants_move: bool,
    pub mole_peek_cd: f32,
    pub team_orbit_ang: f32,
    pub team_attack_cd: f32,
    pub target_loot_id: u32,
    /// `rev 14`: Marotter (`otter`) `5 ± 2s` `StealCharacterFood` cooldown & hoarded items dropped on death.
    pub steal_cd_secs: f32,
    pub stolen_items: [Option<(LootItem, bool)>; 4],
    pub stolen_item_count: u8,
    /// `rev 15`: Build `768999` `SGBeefalo.lua:120-192,370-384,463-493` `idle -> graze/bellow` locomotion lock!
    /// Blocks `OnLocomote` (`tags = {"canrotate"}`, NO `"idle"` tag) while allowing `doattack`, `attacked -> hit`,
    /// and advancing `chase_timer` (maps cleanly to `UnifiedAnim::Idle`).
    pub beefalo_idle_ticks: u32,
    pub beefalo_idle_thresh_ticks: u32,
    pub beefalo_lock_ticks: u32,

    // Client-visible metadata & replicated tags (`SGTagsToEntTags` + pristine/component tags)
    pub is_goal_target: bool,
    pub is_variant_special: bool,
    pub hostile_flag: bool,
    pub unified_anim: UnifiedAnim,
    pub state_elapsed: f32,
    pub is_attack_tag: bool,
    pub is_busy_tag: bool,
    pub is_sleeping_tag: bool,
    pub is_hiding_tag: bool,
    pub is_invisible_tag: bool,
    pub is_noattack_tag: bool,
    pub is_burning_tag: bool,
    pub is_dead_tag: bool,
    /// `rev 13`: Strictly client-observable elapsed seconds since the rising edge of this mob's
    /// observable attack state (`is_attack_tag || Windup || AttackActive`), initialized to `12.0`
    /// ("ready / never seen attacking") and updated ONLY inside `sync_client_tags` (zero hidden-state leak!).
    pub obs_secs_since_last_attack: f32,
    pub obs_prev_in_attack: bool,
    /// When `true`, attached slurper has temporarily removed itself from the world into Wilson's HEAD.
    pub absorbed_on_head: bool,
}

#[derive(Clone, Debug, Default)]
pub struct MobTickEvents {
    pub share_aggro_from: Vec<(usize, f32, usize)>, // (mob_idx, radius, max_allies)
    pub rook_ram_mob_hits: Vec<(usize, f32, f32, f32, f32)>, // (rook_idx, rx, rz, dir_x, dir_z)
    pub slurtle_explosions: Vec<(f32, f32)>,
    pub firehound_deaths: Vec<(f32, f32)>,
    pub icehound_deaths: Vec<(f32, f32)>,
    /// `(species, x, z, was_burning)` for burn & slurtle burn-explosion deaths.
    pub env_deaths: Vec<(SpeciesId, f32, f32, bool)>,
    /// `rev 14`: `(x, z, item, reward_eligible)` hoarded items dropped on Marotter burn death.
    pub env_death_hoard: Vec<(f32, f32, LootItem, bool)>,
    pub frog_steal_pos: Vec<(f32, f32)>,
    pub otter_steal_pos: Vec<(f32, f32)>,
    pub slurper_attach_idx: Option<usize>,
    pub sanity_gain: f32,
    pub kills: u16,
}

#[inline]
fn angle_diff_abs(a: f32, b: f32) -> f32 {
    let mut d = (a - b) % std::f32::consts::TAU;
    if d > std::f32::consts::PI {
        d -= std::f32::consts::TAU;
    } else if d < -std::f32::consts::PI {
        d += std::f32::consts::TAU;
    }
    d.abs()
}

impl Mob {
    pub fn spawn(
        id: u32,
        species: SpeciesId,
        x: f32,
        z: f32,
        pre_aggro: bool,
        is_goal_target: bool,
        rng: &mut Rng,
    ) -> Self {
        let sp = species.spec();
        let atk_period = match species {
            SpeciesId::SpiderWarrior | SpeciesId::SpiderDropper => rng.range_f32(4.0, 6.0),
            SpeciesId::SpiderSpitter => rng.range_f32(5.0, 7.0),
            _ => sp.attack_period,
        };
        let initial_state = match species {
            SpeciesId::Worm => MobState::BurrowIdle,
            SpeciesId::Mole => MobState::BurrowIdle,
            _ => MobState::Idle,
        };
        let mut m = Self {
            id,
            species,
            x,
            z,
            vx: 0.0,
            vz: 0.0,
            rot_rad: 0.0,
            home_x: x,
            home_z: z,
            hp: sp.max_hp,
            max_hp: sp.max_hp,
            state: initial_state,
            state_ticks: 0,
            state_dur_ticks: 0,
            atk_mode: AttackMode::Melee,
            atk_hit_done: false,
            atk_period,
            atk_cd: 0.0,
            atk_cd_ticks: 0,
            target: if pre_aggro { MobTarget::Player } else { MobTarget::None },
            chase_timer: 0.0,
            chase_timer_armed: false,
            hit_recovery_rem: 0.0,
            hitreact_count: 0,
            last_hit_tick: None,
            ticks_since_last_hit: u32::MAX,
            retarget_ticks: rng.range_u32(((sp.retarget_period * (TICK_RATE_HZ as f32)).round() as u32).max(1)),
            walk_cycle_tick: 0,
            shell_dmg_taken: 0.0,
            shell_timer: 0.0,
            runcancels: 0,
            rook_charge_ticks: 0,
            rook_hit_player_cd: 0.0,
            rook_hit_mobs_mask: 0,
            rook_hit_target: false,
            bishop_reticle_id: 0,
            bishop_locked_x: x,
            bishop_locked_z: z,
            bishop_tracking_speed: 0.50,
            franken_walk_secs: 0.0,
            franken_run_speed: 0.8,
            poop_ammo: 3,
            sleep_rem_secs: 0.0,
            sleeper_testperiod: if matches!(
                species,
                SpeciesId::Hound
                    | SpeciesId::Firehound
                    | SpeciesId::Icehound
                    | SpeciesId::Tallbird
                    | SpeciesId::Otter
            ) {
                rng.range_f32(SLEEPER_HOUND_TEST_MIN, SLEEPER_HOUND_TEST_MAX)
            } else {
                SLEEPER_DEFAULT_TEST_PERIOD
            },
            natural_sleep: false,
            goat_face_ticks: 0,
            burn_rem_secs: 0.0,
            ooc_secs: 0.0,
            regen_accum_ticks: 0,
            panic_fleeing: false,
            fleeing_runaway: false,
            battlecry_cd: 0.0, // `combat.lua:28`: nextbattlecrytime = nil (fires immediately on first ChaseAndAttack!)
            chase_active: false,
            need_rearm_chase_bc: false,
            bt_visit_ticks: 4,
            buffered_doattack: false,
            shadow_deaggro_rem: 0.0,
            shadow_provoked_rem: 0.0,
            sane_since_tick: 0,
            last_was_attacked_tick: 0,
            coldness: 0.0,
            cold_wearoff_rem: 0.0,
            frozen_ticks: 0,
            horn_reappear_rem: 0.0,
            frog_hop_tick: 0,
            butterfly_hover_ticks: 44,
            butterfly_wants_move: false,
            mole_peek_cd: rng.range_f32(1.0, 3.0),
            team_orbit_ang: rng.range_f32(0.0, std::f32::consts::TAU),
            team_attack_cd: rng.range_f32(1.0, 3.0),
            target_loot_id: 0,
            steal_cd_secs: 0.0,
            stolen_items: [None; 4],
            stolen_item_count: 0,
            beefalo_idle_ticks: 0,
            beefalo_idle_thresh_ticks: if species == SpeciesId::Beefalo {
                30 + rng.range_u32(31)
            } else {
                0
            },
            beefalo_lock_ticks: 0,
            is_goal_target,
            is_variant_special: matches!(
                species,
                SpeciesId::Frankenpig
                    | SpeciesId::BunnymanBeardlord
                    | SpeciesId::KnightNightmare
                    | SpeciesId::BishopNightmare
                    | SpeciesId::RookNightmare
                    | SpeciesId::LightningGoatCharged
            ),
            hostile_flag: sp.default_hostile,
            unified_anim: UnifiedAnim::Idle,
            state_elapsed: 0.0,
            is_attack_tag: false,
            is_busy_tag: false,
            is_sleeping_tag: false,
            is_hiding_tag: false,
            is_invisible_tag: species == SpeciesId::Worm,
            is_noattack_tag: species == SpeciesId::Mole,
            is_burning_tag: false,
            is_dead_tag: false,
            obs_secs_since_last_attack: 12.0,
            obs_prev_in_attack: false,
            absorbed_on_head: false,
        };
        m.sync_client_tags(false);
        m
    }

    #[inline]
    pub fn alive(&self) -> bool {
        !self.is_dead_tag && self.hp > 0.0 && !self.absorbed_on_head
    }

    #[inline]
    pub fn phys_radius(&self) -> f32 {
        self.species.spec().phys_radius
    }

    #[inline]
    pub fn targeting_player(&self) -> bool {
        self.target == MobTarget::Player
    }

    #[inline]
    pub fn set_atk_cd(&mut self, secs: f32) {
        let ticks = (secs.max(0.0) * (TICK_RATE_HZ as f32)).round() as u32;
        self.atk_cd_ticks = ticks;
        self.atk_cd = (ticks as f32) * DT;
    }

    #[inline]
    pub fn in_atk_cd(&self) -> bool {
        self.atk_cd_ticks > 0 || self.atk_cd > 1e-4
    }

    /// CX-22c: Apply coldness (e.g. `+2` from nearby `icehound` death) to freezable mobs.
    pub fn add_coldness(&mut self, amt: f32) {
        if !self.alive()
            || self.species.is_shadow()
            || matches!(self.species, SpeciesId::Icehound | SpeciesId::Worm | SpeciesId::Butterfly)
        {
            return;
        }
        self.coldness += amt;
        self.cold_wearoff_rem = WILSON_COLDNESS_WEAROFF_SECS;
        let resist = match self.species {
            SpeciesId::Beefalo
            | SpeciesId::Knight
            | SpeciesId::KnightNightmare
            | SpeciesId::Bishop
            | SpeciesId::BishopNightmare
            | SpeciesId::Rook
            | SpeciesId::RookNightmare => 4.0,
            SpeciesId::Spider
            | SpeciesId::Bee
            | SpeciesId::Killerbee
            | SpeciesId::Frog
            | SpeciesId::Bat
            | SpeciesId::Mole => 1.0,
            _ => 2.0,
        };
        if self.coldness >= resist {
            self.coldness = 0.0;
            self.cold_wearoff_rem = 0.0;
            self.frozen_ticks = WILSON_FREEZE_DURATION_TICKS;
            self.vx = 0.0;
            self.vz = 0.0;
            self.enter_state(MobState::Idle, 0);
        }
    }

    /// Client-visible `CanTarget` check (`combat_replica.lua:457-492`).
    #[inline]
    pub fn can_be_targeted(&self, player: &Player) -> bool {
        if !self.alive() || self.is_invisible_tag || self.is_noattack_tag {
            return false;
        }
        // CX-23a (`combat_replica.lua:465-489`): sane Wilson cannot pre-attack ANY unengaged
        // `shadowcreature` OR `nightmarecreature` unless it is actively targeting Wilson!
        if self.species.is_shadow() && !player.insane && !self.targeting_player() {
            return false;
        }
        true
    }

    #[inline]
    pub fn is_hostile_to_player(&self, player: &Player) -> bool {
        if !self.alive() {
            return false;
        }
        if self.species.is_sanity_shadow() {
            return player.insane || self.targeting_player();
        }
        self.hostile_flag || self.targeting_player()
    }

    pub fn raw_anim_name(&self) -> &'static str {
        match self.state {
            MobState::Idle => "idle_loop",
            MobState::Walk => if self.species.is_lightning_goat() {
                "walk"
            } else if self.species == SpeciesId::Otter {
                "run_loop"
            } else {
                "walk_loop"
            },
            MobState::Run => if self.species.is_lightning_goat() { "walk" } else { "run_loop" },
            MobState::Taunt => "taunt",
            MobState::Windup => match self.atk_mode {
                AttackMode::BishopCast => {
                    if self.state_ticks < 9 { "atk2_pre" } else { "atk2_loop" }
                }
                AttackMode::MovingMelee => "atk_walk_pre",
                _ => match self.species {
                    SpeciesId::Werepig | SpeciesId::Frankenpig => "were_atk_pre",
                    _ => "atk_pre",
                },
            },
            MobState::Attack => match self.atk_mode {
                AttackMode::WarriorLeap => "warrior_atk",
                AttackMode::SpitterSpit => "spit",
                AttackMode::MonkeyThrow => "throw",
                _ => match self.species {
                    SpeciesId::Werepig | SpeciesId::Frankenpig => "were_atk",
                    SpeciesId::Otter => "bite",
                    _ => "atk",
                },
            },
            MobState::OtterSteal => "attack",
            MobState::AttackRecover => match self.species {
                SpeciesId::Bishop | SpeciesId::BishopNightmare => "atk2_pst",
                SpeciesId::Frankenpig => "halloween_atk_pst",
                SpeciesId::Werepig => "were_atk_pst",
                _ => "atk_pst",
            },
            MobState::Hit => "hit",
            MobState::SleepPre => "sleep_pre",
            MobState::Sleeping => "sleep_loop",
            MobState::SleepPst => "sleep_pst",
            MobState::ShellHide => "hide_loop",
            MobState::ShellEmerge => {
                if self.species == SpeciesId::SpiderHider { "unhide" } else { "emerge" }
            }
            MobState::BurrowIdle => {
                if self.species == SpeciesId::Mole { "idle_under" } else { "mound_idle" }
            }
            MobState::BurrowMove => "dirt_move",
            MobState::Lure => "lure",
            MobState::TeleportDisappear => "disappear",
            MobState::TeleportAppear => "appear",
            MobState::HornPincerDisappear | MobState::HornPincerHidden => "disappear",
            MobState::RookPawLoop => {
                if self.state_ticks < 7 { "atk_pre" } else { "paw_loop" }
            }
            MobState::RookCharge => "atk",
            MobState::RookCollide => "atk_collide",
            MobState::RookSkid => "atk_skid",
            MobState::SlurperHeadslurp => "headslurp",
            MobState::SlurperMiss => "headslurpmiss",
            MobState::DropperEnter => "enter",
            MobState::MolePeek => {
                if self.state_ticks < 28 { "enter" } else { "exit" }
            }
            MobState::MoleStunned => "stunned_loop",
            MobState::EatLoot => if self.species == SpeciesId::Otter { "pickup" } else { "eat" },
            MobState::Dead => "death",
        }
    }

    /// Map state to exact `combat_v1` `UnifiedAnim` and update replicated tags (`SGTagsToEntTags`).
    pub fn sync_client_tags(&mut self, advance_elapsed: bool) {
        self.is_dead_tag = self.state == MobState::Dead || self.hp <= 0.0;
        self.is_burning_tag = self.burn_rem_secs > 0.0 && !self.is_dead_tag;
        self.is_sleeping_tag = matches!(self.state, MobState::SleepPre | MobState::Sleeping);
        self.is_hiding_tag = self.state == MobState::ShellHide;
        self.is_invisible_tag = matches!(
            self.state,
            MobState::BurrowIdle | MobState::BurrowMove | MobState::Lure | MobState::HornPincerHidden
        ) && self.species != SpeciesId::Mole;
        // CX-06 (`SGshadowcreature.lua:160-217`, `SGruinsnightmare.lua:301-325`):
        // Ordinary shadow `disappear`/`appear` and Ruinsnightmare visible `horn_attack` (`disappear`,
        // `{"busy","hit"}`) do NOT carry `"noattack"`. Only Mole underground/stunned and
        // Ruinsnightmare `HornPincerHidden` (`"invisible"`) are untargetable!
        self.is_noattack_tag = (self.species == SpeciesId::Mole
            && matches!(self.state, MobState::BurrowIdle | MobState::BurrowMove | MobState::MoleStunned))
            || self.state == MobState::HornPincerHidden;

        // Exact Build `768999` replicated `attack` & `busy` tag drop windows!
        self.is_attack_tag = match self.state {
            MobState::Windup | MobState::Attack | MobState::RookCharge | MobState::SlurperHeadslurp | MobState::SlurperMiss => {
                if self.species == SpeciesId::Tallbird && self.state == MobState::Attack && self.state_ticks >= 4 {
                    false // Tallbird: 10f Windup + 4f Attack = total F14 drop of attack & busy tags!
                } else if self.species.is_bunnyman() && self.state == MobState::Attack && self.state_ticks >= 13 {
                    false // Bunnyman drops attack & busy at F13!
                } else if self.species == SpeciesId::Pigman && self.state == MobState::Attack && self.state_ticks >= 13 {
                    false
                } else if self.species.is_lightning_goat() && self.state == MobState::Attack && self.state_ticks >= 15 {
                    false // `SGlightninggoat.lua`: drops `"attack"` at F15, retains `"busy"` until F30!
                } else {
                    true
                }
            }
            // CX-17c (`SGbishop.lua:386`) & `rev 13` (`SGwerepig.lua:144-205`, `SGpig.lua:538-603`):
            // `atk2_pst`, `were_atk_pst`, and `halloween_atk_pst` remain inside the `"attack"` SG state
            // and retain the replicated `"attack"` tag while playing `UnifiedAnim::Recovery`!
            MobState::AttackRecover => matches!(
                self.species,
                SpeciesId::Bishop | SpeciesId::BishopNightmare | SpeciesId::Werepig | SpeciesId::Frankenpig
            ),
            _ => false,
        };

        self.is_busy_tag = if self.frozen_ticks > 0 {
            true
        } else {
            match self.state {
                MobState::Idle
                | MobState::Walk
                | MobState::Run
                | MobState::BurrowIdle
                | MobState::BurrowMove
                | MobState::Lure
                | MobState::OtterSteal => false,
                // Tallbird `{canrotate}`, Worm `{taunting}`, Slurtle `{}` lack `"busy"` during taunt!
                // CX-13 (`SGknight.lua:198`): Knight clears `"busy"` at F48; CX-17c (`SGbishop.lua`): Bishop clears at F39!
                MobState::Taunt => match self.species {
                    SpeciesId::Tallbird | SpeciesId::Worm | SpeciesId::Slurtle => false,
                    SpeciesId::Knight | SpeciesId::KnightNightmare => self.state_ticks < 48,
                    SpeciesId::Bishop | SpeciesId::BishopNightmare => self.state_ticks < 39,
                    _ => true,
                },
                MobState::Attack => {
                    if self.species == SpeciesId::Worm {
                        false // Worm attack is `{attack, nohit}` ONLY (NO busy tag!)
                    } else if self.species == SpeciesId::Tallbird && self.state_ticks >= 4 {
                        false
                    } else if (self.species.is_bunnyman() || self.species == SpeciesId::Pigman) && self.state_ticks >= 13 {
                        false
                    } else if matches!(self.species, SpeciesId::Bee | SpeciesId::Killerbee | SpeciesId::Frog) {
                        false
                    } else {
                        true
                    }
                }
                MobState::Hit => {
                    match self.species {
                        // Tagless `hit` (no busy): spider_warrior, spider_spitter, spider_dropper, tallbird, beefalo
                        SpeciesId::SpiderWarrior
                        | SpeciesId::SpiderSpitter
                        | SpeciesId::SpiderDropper
                        | SpeciesId::Tallbird
                        | SpeciesId::Beefalo => false,
                        // Rook hit clears busy at F7 (11f total)
                        SpeciesId::Rook | SpeciesId::RookNightmare => self.state_ticks < ROOK_HIT_BUSY_CLEAR_TICK,
                        // Bishop hit clears busy at F8 (17f total)
                        SpeciesId::Bishop | SpeciesId::BishopNightmare => self.state_ticks < 8,
                        // Knight hit clears busy at F11 (17f total)
                        SpeciesId::Knight | SpeciesId::KnightNightmare => self.state_ticks < 11,
                        // Bat hit clears busy at F10 (12f total)
                        SpeciesId::Bat => self.state_ticks < 10,
                        _ => true, // spider, hider, bunnyman, werepig, frankenpig, hound, merm, frog, slurtle, monkey, slurper, mole
                    }
                }
                MobState::AttackRecover => {
                    if matches!(self.species, SpeciesId::Bishop | SpeciesId::BishopNightmare) {
                        self.state_ticks < 14
                    } else {
                        true
                    }
                }
                MobState::RookSkid => self.state_ticks < 12,
                _ => true,
            }
        };

        // Slurtle/snurtle `is_variant_special` reflects replicated `HasTag("shell")` while hiding!
        if matches!(self.species, SpeciesId::Slurtle | SpeciesId::Snurtle) {
            self.is_variant_special = self.state == MobState::ShellHide;
        }

        // Priority override 1: underground invisible / mole+noattack -> BurrowOrTeleport
        let next_ua = if self.is_invisible_tag
            || (self.species == SpeciesId::Mole && self.is_noattack_tag && self.state != MobState::MoleStunned)
            || matches!(
                self.state,
                MobState::TeleportDisappear
                    | MobState::TeleportAppear
                    | MobState::HornPincerDisappear
                    | MobState::HornPincerHidden
            )
        {
            UnifiedAnim::BurrowOrTeleport
        } else {
            match self.state {
                MobState::Idle => UnifiedAnim::Idle,
                MobState::Walk | MobState::Run => UnifiedAnim::Move,
                MobState::Windup | MobState::RookPawLoop => UnifiedAnim::Windup,
                MobState::Attack | MobState::RookCharge | MobState::SlurperHeadslurp | MobState::OtterSteal => {
                    UnifiedAnim::AttackActive
                }
                MobState::AttackRecover
                | MobState::Taunt
                | MobState::RookCollide
                | MobState::RookSkid
                | MobState::SlurperMiss
                | MobState::ShellEmerge
                | MobState::DropperEnter => UnifiedAnim::Recovery,
                MobState::Hit | MobState::MoleStunned => UnifiedAnim::HitFlinch,
                MobState::SleepPre | MobState::Sleeping | MobState::SleepPst => UnifiedAnim::Sleep,
                MobState::ShellHide => UnifiedAnim::ShellHide,
                MobState::BurrowIdle | MobState::BurrowMove | MobState::Lure => {
                    UnifiedAnim::BurrowOrTeleport
                }
                MobState::MolePeek | MobState::EatLoot | MobState::Dead => UnifiedAnim::Other,
                MobState::TeleportDisappear
                | MobState::TeleportAppear
                | MobState::HornPincerDisappear
                | MobState::HornPincerHidden => UnifiedAnim::BurrowOrTeleport,
            }
        };

        if next_ua != self.unified_anim {
            self.unified_anim = next_ua;
            self.state_elapsed = 0.0;
        } else if advance_elapsed {
            self.state_elapsed += DT;
        }

        // `rev 13`: Client-observable seconds since rising edge of `(is_attack_tag || Windup || AttackActive)`.
        // Strictly derived from observable tags/anims ONLY (zero hidden-state leak, Truth Gate #4!).
        let in_obs_attack = self.is_attack_tag
            || matches!(self.unified_anim, UnifiedAnim::Windup | UnifiedAnim::AttackActive);
        if in_obs_attack && !self.obs_prev_in_attack {
            self.obs_secs_since_last_attack = 0.0;
        } else if advance_elapsed {
            self.obs_secs_since_last_attack = (self.obs_secs_since_last_attack + DT).min(12.0);
        }
        self.obs_prev_in_attack = in_obs_attack;
    }

    /// P2-3: Unified `anim.bin`-verified `sleep_pst` duration across all wake paths.
    #[inline]
    fn sleep_pst_ticks(species: SpeciesId) -> u32 {
        match species {
            SpeciesId::LightningGoat | SpeciesId::LightningGoatCharged => 56,
            SpeciesId::Tallbird => 46,
            SpeciesId::Bee | SpeciesId::Killerbee => 37,
            SpeciesId::Beefalo => 33,
            SpeciesId::Werepig
            | SpeciesId::Pigman
            | SpeciesId::Merm
            | SpeciesId::Bunnyman
            | SpeciesId::BunnymanBeardlord
            | SpeciesId::Otter => 32,
            SpeciesId::Hound | SpeciesId::Firehound | SpeciesId::Icehound => 27,
            SpeciesId::Slurper => 26,
            SpeciesId::Spider
            | SpeciesId::SpiderWarrior
            | SpeciesId::SpiderHider
            | SpeciesId::SpiderSpitter
            | SpeciesId::SpiderDropper
            | SpeciesId::Knight
            | SpeciesId::KnightNightmare
            | SpeciesId::Bishop
            | SpeciesId::BishopNightmare => 25,
            SpeciesId::Mole => 23,
            SpeciesId::Rook | SpeciesId::RookNightmare => 21,
            SpeciesId::Bat => 20,
            SpeciesId::Frog => 15,
            SpeciesId::MonkeyNormal | SpeciesId::MonkeyNightmare => 14,
            _ => 25,
        }
    }

    pub fn enter_state(&mut self, next: MobState, dur_ticks: u32) {
        // P1-4 (`SGpig.lua:426-536`): Frankenpig stores `hn_walk_t0` in `sg.statemem`, so exiting
        // walk/run into attack, hit, idle, or sleep resets its 3.0s `0.8 u/s` slow-walk!
        if self.species == SpeciesId::Frankenpig
            && matches!(
                next,
                MobState::Windup
                    | MobState::Attack
                    | MobState::Hit
                    | MobState::Idle
                    | MobState::SleepPre
                    | MobState::Sleeping
                    | MobState::SleepPst
            )
        {
            self.franken_walk_secs = 0.0;
            self.franken_run_speed = 0.8;
        }
        // `rev 7`: reset frame-gated stutter-step locomotion cycle whenever entering/exiting Walk/Run!
        let was_moving = matches!(self.state, MobState::Walk | MobState::Run);
        let now_moving = matches!(next, MobState::Walk | MobState::Run);
        if was_moving != now_moving {
            self.walk_cycle_tick = 0;
        }
        self.state = next;
        self.state_ticks = 0;
        self.state_dur_ticks = dur_ticks;
        self.atk_hit_done = false;
        self.buffered_doattack = false;
        self.fleeing_runaway = false;
        if next != MobState::EatLoot {
            self.target_loot_id = 0;
        }
        if next != MobState::Idle {
            self.beefalo_idle_ticks = 0;
            self.beefalo_lock_ticks = 0;
        }
        self.sync_client_tags(false);
    }

    /// `rev 10` (`P1-5`): Exact 3-way shared loot contestation scan radius (`obs.rs` = `dataset.py` = `modmain.lua`).
    /// `hound*`: `30.0u`; `werepig`/`spider*`/`pigman`/`monkey_normal`: `10.0u`; all others: `0.0`.
    #[inline]
    pub fn loot_contest_radius(&self) -> f32 {
        match self.species {
            SpeciesId::Hound | SpeciesId::Firehound | SpeciesId::Icehound => 30.0,
            SpeciesId::Werepig
            | SpeciesId::Spider
            | SpeciesId::SpiderWarrior
            | SpeciesId::SpiderHider
            | SpeciesId::SpiderSpitter
            | SpeciesId::SpiderDropper
            | SpeciesId::Pigman
            | SpeciesId::MonkeyNormal
            | SpeciesId::Otter => 10.0,
            _ => 0.0,
        }
    }

    /// True if this mob can currently approach & eat/steal `g` per Build `768999` (`#252` §4):
    /// - `werepig`: eats edible meat/carrot/froglegs EVEN while aggroed (preempts combat! Never pigskin!)
    /// - unaggroed `spider*` / `hound*`: eats meat/monstermeat/smallmeat/froglegs/batwing
    /// - unaggroed `pigman`: eats meat/veggie food (never pigskin)
    /// - unaggroed `monkey_normal`: steals ANY loose ground drop (incl. pigskin/gears!)
    /// - `monkey_nightmare`: NEVER eats or steals!
    #[inline]
    pub fn can_contest_loot(&self, g: &GroundLoot) -> bool {
        if !self.alive() || self.is_sleeping_tag || !g.alive {
            return false;
        }
        match self.species {
            SpeciesId::Werepig => g.item.is_edible_by_pig(),
            SpeciesId::Spider
            | SpeciesId::SpiderWarrior
            | SpeciesId::SpiderHider
            | SpeciesId::SpiderSpitter
            | SpeciesId::SpiderDropper
            | SpeciesId::Hound
            | SpeciesId::Firehound
            | SpeciesId::Icehound => !self.targeting_player() && g.item.is_edible_by_carnivore(),
            SpeciesId::Pigman => !self.targeting_player() && g.item.is_edible_by_pig(),
            SpeciesId::MonkeyNormal => !self.targeting_player(),
            SpeciesId::MonkeyNightmare => false,
            SpeciesId::Otter => {
                !self.targeting_player()
                    && g.item.is_edible_by_carnivore()
                    && (self.stolen_item_count as usize) < self.stolen_items.len()
            }
            _ => false,
        }
    }

    /// True if this mob is in a Build `768999` `"nosleep"` / invisible / non-sleepable state
    /// (`sleeper.lua:280` `entity:IsVisible()` + `SG*.lua` `"nosleep"` state tag audit).
    #[inline]
    pub fn has_nosleep_tag(&self) -> bool {
        !self.alive() || self.is_invisible_tag
    }

    /// Apply Pan Flute `+10` sleepiness (respecting explicit immunity set & `"nosleep"`/`IsVisible()`!).
    /// Returns `true` if the mob entered or refreshed `20.0 s` deep sleep.
    pub fn apply_panflute(&mut self, hazards: &mut HazardWorld) -> bool {
        if self.has_nosleep_tag() || self.species.is_panflute_immune() {
            return false;
        }
        if matches!(self.species, SpeciesId::Bishop | SpeciesId::BishopNightmare) {
            hazards.cancel_reticles_for_owner(self.id);
        }
        let was_asleep = matches!(self.state, MobState::SleepPre | MobState::Sleeping);
        // `sleeper.lua:289-306`: clears target, stops locomotor, refreshes 20s wake test;
        // only pushes `gotosleep` -> `SleepPre` when transitioning from awake!
        self.target = MobTarget::None;
        self.chase_active = false;
        self.chase_timer_armed = false;
        self.need_rearm_chase_bc = false;
        self.vx = 0.0;
        self.vz = 0.0;
        self.natural_sleep = false;
        self.sleep_rem_secs = PANFLUTE_SLEEP_SECS;
        if was_asleep {
            return true;
        }
        // CX-24: Mole adds 28f surfacing ONLY when currently burrowed!
        let mole_burrowed = matches!(self.state, MobState::BurrowIdle | MobState::BurrowMove);
        let pre_ticks = match self.species {
            SpeciesId::LightningGoat | SpeciesId::LightningGoatCharged => 79,
            SpeciesId::Spider
            | SpeciesId::SpiderWarrior
            | SpeciesId::SpiderHider
            | SpeciesId::SpiderSpitter
            | SpeciesId::SpiderDropper => 34,
            SpeciesId::Tallbird => 48,
            SpeciesId::Beefalo | SpeciesId::Bee | SpeciesId::Killerbee => 34,
            SpeciesId::Werepig | SpeciesId::Pigman | SpeciesId::Merm | SpeciesId::Bunnyman | SpeciesId::BunnymanBeardlord => 20,
            SpeciesId::Hound | SpeciesId::Firehound | SpeciesId::Icehound => 17,
            SpeciesId::MonkeyNormal | SpeciesId::MonkeyNightmare => 17,
            SpeciesId::Knight | SpeciesId::KnightNightmare => 21,
            SpeciesId::Bishop | SpeciesId::BishopNightmare => 39,
            SpeciesId::Rook | SpeciesId::RookNightmare => 16,
            SpeciesId::Bat => 30,
            SpeciesId::Slurper => 7,
            SpeciesId::Frog => 16,
            SpeciesId::Otter => 36,
            SpeciesId::Mole => if mole_burrowed { 28 + 24 } else { 24 },
            _ => 20,
        };
        self.enter_state(MobState::SleepPre, pre_ticks);
        true
    }

    /// Apply damage from Wilson (or another mob like Rook `90 dmg` ram!).
    /// Returns `(actual_damage_dealt, died_now, share_target_opt)`.
    #[allow(clippy::too_many_arguments)]
    pub fn take_hit(
        &mut self,
        raw_dmg: f32,
        from_player: bool,
        is_torch_ignite: bool,
        is_hammer: bool,
        attacker_x: f32,
        attacker_z: f32,
        spring_mod: f32,
        _arena: &ArenaState,
        hazards: &mut HazardWorld,
        rng: &mut Rng,
    ) -> (f32, bool, Option<(f32, usize)>) {
        self.take_hit_at(
            0,
            raw_dmg,
            from_player,
            is_torch_ignite,
            is_hammer,
            attacker_x,
            attacker_z,
            spring_mod,
            _arena,
            hazards,
            rng,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn take_hit_at(
        &mut self,
        cur_tick: u64,
        raw_dmg: f32,
        from_player: bool,
        is_torch_ignite: bool,
        is_hammer: bool,
        attacker_x: f32,
        attacker_z: f32,
        spring_mod: f32,
        _arena: &ArenaState,
        hazards: &mut HazardWorld,
        rng: &mut Rng,
    ) -> (f32, bool, Option<(f32, usize)>) {
        if !self.alive() || self.is_invisible_tag || self.is_noattack_tag {
            return (0.0, false, None);
        }

        // Hit breaks ice freeze immediately (`freezable.lua`)
        if self.frozen_ticks > 0 {
            self.frozen_ticks = 0;
            self.coldness = 0.0;
        }

        // Shell damage reduction (`spider_hider` 75%, `slurtle`/`snurtle` hardcoded 95%!)
        let dr = if self.state == MobState::ShellHide {
            match self.species {
                SpeciesId::SpiderHider => SPIDER_HIDER_SHELL_DR,
                SpeciesId::Slurtle | SpeciesId::Snurtle => SLURTLE_SHELL_DR,
                _ => 0.0,
            }
        } else {
            0.0
        };
        let dmg = raw_dmg * (1.0 - dr);
        let prev_hp = self.hp;
        self.hp = (self.hp - dmg).max(0.0);
        let actual_dmg = prev_hp - self.hp;
        self.ooc_secs = 0.0;

        // CX-16 (`torch.lua:205-208`, `spider.lua:657`, `standardcomponents.lua:254-281`):
        // Torch ignition rolls against per-species flammability (`0.33` spiders) with size-exact duration (`6/8/10s`)!
        let sp = self.species.spec();
        if is_torch_ignite
            && sp.burnable
            && self.burn_rem_secs <= 0.0
            && (sp.flammability >= 1.0 || rng.chance(sp.flammability))
        {
            self.burn_rem_secs = sp.burn_duration_secs;
            if matches!(self.species, SpeciesId::Slurtle | SpeciesId::Snurtle | SpeciesId::SpiderHider) {
                self.shell_timer = if self.species == SpeciesId::SpiderHider { 3.0 } else { 2.0 };
                if self.state != MobState::ShellHide {
                    self.enter_state(MobState::ShellHide, 9999);
                }
            }
        }

        // Reset shell timer if struck while hiding! CX-20d: accumulate shell dmg during `ShellEmerge` too!
        if self.state == MobState::ShellHide {
            self.shell_timer = if self.species == SpeciesId::SpiderHider { 3.0 } else { 2.0 };
        } else {
            self.shell_dmg_taken += dmg;
        }

        // CX-11 (`combat.lua:678-688`, `pigman.lua:195-229`): compute `ShareTarget` BEFORE lethal return
        // so one-shot kills still alert allies, and include `Pigman (30S, 5)`!
        let mut share_req: Option<(f32, usize)> = None;
        if from_player {
            share_req = match self.species {
                SpeciesId::Spider
                | SpeciesId::SpiderWarrior
                | SpeciesId::SpiderHider
                | SpeciesId::SpiderSpitter
                | SpeciesId::SpiderDropper => Some((30.0 * spring_mod, 10)),
                SpeciesId::Beefalo => Some((BEEFALO_SHARE_RANGE * spring_mod, 5)),
                SpeciesId::LightningGoat | SpeciesId::LightningGoatCharged => Some((20.0, 3)),
                SpeciesId::Werepig | SpeciesId::Pigman => Some((30.0 * spring_mod, 5)),
                SpeciesId::Frankenpig => None, // Frankenpig does NOT share target!
                SpeciesId::Hound | SpeciesId::Firehound | SpeciesId::Icehound => {
                    Some((30.0 * spring_mod, 5))
                }
                SpeciesId::Bunnyman | SpeciesId::BunnymanBeardlord => Some((30.0 * spring_mod, 5)),
                SpeciesId::Slurtle | SpeciesId::Snurtle => Some((40.0 * spring_mod, 5)),
                SpeciesId::Worm => Some((40.0 * spring_mod, 3)),
                SpeciesId::MonkeyNormal | SpeciesId::MonkeyNightmare => Some((30.0, 16)), // Uncapped 30u pack!
                SpeciesId::Knight
                | SpeciesId::KnightNightmare
                | SpeciesId::Bishop
                | SpeciesId::BishopNightmare
                | SpeciesId::Rook
                | SpeciesId::RookNightmare => Some((40.0 * spring_mod, 5)),
                SpeciesId::Frog => Some((30.0 * spring_mod, 5)),
                SpeciesId::Bee | SpeciesId::Killerbee => Some((30.0 * spring_mod, 10)),
                SpeciesId::Merm => Some((40.0 * spring_mod, 5)),
                SpeciesId::Bat => Some((40.0 * spring_mod, 5)),
                SpeciesId::CrawlingHorror
                | SpeciesId::CrawlingNightmare
                | SpeciesId::Terrorbeak
                | SpeciesId::Nightmarebeak
                | SpeciesId::RuinsNightmare => Some((30.0, 1)),
                SpeciesId::Otter => Some((OTTER_SHARE_RANGE, OTTER_SHARE_MAX_ALLIES)),
                _ => None,
            };
        }

        // Cancel bishop reticle if killed (still returns `share_req` per CX-11 and clamped `actual_dmg`!)
        if self.hp <= 0.0 {
            if matches!(self.species, SpeciesId::Bishop | SpeciesId::BishopNightmare) {
                hazards.cancel_reticles_for_owner(self.id);
            }
            self.target = MobTarget::None;
            self.vx = 0.0;
            self.vz = 0.0;
            let dead_dur = if self.species == SpeciesId::Otter { 42 } else { 30 };
            self.enter_state(MobState::Dead, dead_dur);
            return (actual_dmg, true, share_req);
        }

        // Aggro assignment on `attacked` — CX-03 (`chaseandattack.lua:30-34`): NEVER reset `chase_timer` here!
        if from_player {
            if self.species != SpeciesId::Snurtle
                && self.species != SpeciesId::Butterfly
                && self.species != SpeciesId::Mole
            {
                self.target = MobTarget::Player;
            }
            if self.species.is_sanity_shadow() {
                self.shadow_provoked_rem = 6.0;
                self.shadow_deaggro_rem = 0.0;
                self.last_was_attacked_tick = cur_tick;
            }
        }

        // CX-24b: Wake from sleep BEFORE Mole's hit branch so damaged sleeping moles wake up cleanly!
        let was_sleeping = matches!(self.state, MobState::SleepPre | MobState::Sleeping);
        if was_sleeping {
            self.sleep_rem_secs = 0.0;
            self.natural_sleep = false;
            // Mobs whose custom `attacked` ignores `busy` go straight to Hit; others go to `sleep_pst`!
            let direct_hit_wake = matches!(
                self.species,
                SpeciesId::Spider
                    | SpeciesId::SpiderWarrior
                    | SpeciesId::SpiderHider
                    | SpeciesId::SpiderSpitter
                    | SpeciesId::SpiderDropper
                    | SpeciesId::Beefalo
                    | SpeciesId::Hound
                    | SpeciesId::Firehound
                    | SpeciesId::Icehound
                    | SpeciesId::Bee
                    | SpeciesId::Killerbee
            );
            if !direct_hit_wake && !(self.species == SpeciesId::Mole && is_hammer) {
                let wake_ticks = Self::sleep_pst_ticks(self.species);
                self.enter_state(MobState::SleepPst, wake_ticks);
                return (actual_dmg, false, share_req);
            }
        }

        // Mole hammer stun vs regular hit
        if self.species == SpeciesId::Mole {
            if is_hammer {
                let dur = (rng.range_f32(4.0, 8.0) * 30.0) as u32;
                self.enter_state(MobState::MoleStunned, dur);
            } else if !self.is_busy_tag {
                self.enter_state(MobState::Hit, 19);
            }
            return (actual_dmg, false, share_req);
        }

        // Shadow teleport / Ruinsnightmare 75% double-horn pincer counterattack!
        // (`SGshadowcreature.lua:195-217`: `appear` carries `{"busy"}` only — hitting during `TeleportAppear` CAN react!)
        if self.species.is_shadow() {
            let in_protected = matches!(
                self.state,
                MobState::Windup
                    | MobState::Attack
                    | MobState::Hit
                    | MobState::TeleportDisappear
                    | MobState::HornPincerDisappear
                    | MobState::HornPincerHidden
            );
            if !in_protected {
                let _ = (attacker_x, attacker_z);
                self.vx = 0.0;
                self.vz = 0.0;
                if self.species == SpeciesId::RuinsNightmare && rng.chance(0.75) {
                    // P1-1 (`SGruinsnightmare.lua:301-325`): plays 14f `disappear` visible (`{"busy","hit"}`)
                    // FIRST, then at F14 `animover` teleports, spawns pincers at F14 player pos, and hides!
                    self.enter_state(MobState::HornPincerDisappear, 14);
                    return (actual_dmg, false, share_req);
                } else {
                    let d_ticks = if self.species == SpeciesId::RuinsNightmare { 14 } else { 13 };
                    self.enter_state(MobState::TeleportDisappear, d_ticks);
                    return (actual_dmg, false, share_req);
                }
            }
            return (actual_dmg, false, share_req);
        }

        // Shell hide trigger check (`spider_hider > 50`, `slurtle > 150`, `snurtle > 10`)
        let shell_thresh = match self.species {
            SpeciesId::SpiderHider => Some((50.0, 3.0)),
            SpeciesId::Slurtle => Some((150.0, 2.0)),
            SpeciesId::Snurtle => Some((10.0, 2.0)),
            _ => None,
        };
        if let Some((thresh, dur)) = shell_thresh {
            if self.state != MobState::ShellHide
                && self.state != MobState::ShellEmerge
                && self.shell_dmg_taken > thresh
            {
                self.shell_timer = dur;
                self.vx = 0.0;
                self.vz = 0.0;
                self.enter_state(MobState::ShellHide, 9999);
                return (actual_dmg, false, share_req);
            }
        }

        // Hit-reaction / Stunlock / Super-Armor rules (exact Build `768999`!)
        let can_flinch = self.check_can_flinch(cur_tick);
        if can_flinch {
            // Cancel rook run_start/run & increment runcancels (MAX_RUN_CANCELS = 3)
            if matches!(self.species, SpeciesId::Rook | SpeciesId::RookNightmare)
                && matches!(self.state, MobState::RookPawLoop | MobState::RookCharge)
            {
                self.runcancels = self.runcancels.saturating_add(1);
            }
            if matches!(self.species, SpeciesId::Bishop | SpeciesId::BishopNightmare)
                && self.state == MobState::Windup
            {
                hazards.cancel_reticles_for_owner(self.id);
            }
            let hit_dur = self.hit_state_ticks();
            self.vx = 0.0;
            self.vz = 0.0;
            self.update_hit_recovery(cur_tick);
            self.enter_state(MobState::Hit, hit_dur);
        }

        (actual_dmg, false, share_req)
    }

    fn check_can_flinch(&self, cur_tick: u64) -> bool {
        // CX-20b: `SpiderDropper` `enter` (`DropperEnter`) carries `"busy"` ONLY (NOT attack/moving),
        // so it IS flinch-interruptible!
        if matches!(
            self.state,
            MobState::ShellHide | MobState::ShellEmerge | MobState::Dead
        ) {
            return false;
        }
        match self.species {
            // 100% stunlockable (even interrupts `attack`!)
            SpeciesId::Spider | SpeciesId::SpiderHider | SpeciesId::Bee | SpeciesId::Killerbee => {
                true
            }
            // Spider Warrior / Spitter / Dropper: super-armor during attack AND moving!
            // Taunt & DropperEnter have `{busy}` ONLY (NOT attack/moving), so hitting cancels into tagless `hit`!
            SpeciesId::SpiderWarrior | SpeciesId::SpiderSpitter | SpeciesId::SpiderDropper => {
                !matches!(
                    self.state,
                    MobState::Windup | MobState::Attack | MobState::Walk | MobState::Run
                )
            }
            // Worm: `attack` has `{attack, nohit}` (unflinchable!); taunt vulnerable F0..19 only
            SpeciesId::Worm => self.state == MobState::Taunt && self.state_ticks < 20,
            // Beefalo: super-armor during attack; infinite melee hitreacts outside attack!
            SpeciesId::Beefalo => !matches!(self.state, MobState::Windup | MobState::Attack),
            // Hounds: super-armor during attack; no hit recovery outside attack!
            SpeciesId::Hound | SpeciesId::Firehound | SpeciesId::Icehound => {
                !matches!(self.state, MobState::Windup | MobState::Attack)
            }
            // Rook: `runcancels < 3` allows canceling paw_loop / charge; `taunt` `caninterrupt` F32+; melee `max_hitreacts = inf`
            SpeciesId::Rook | SpeciesId::RookNightmare => match self.state {
                MobState::RookPawLoop | MobState::RookCharge => self.runcancels < ROOK_MAX_RUN_CANCELS,
                MobState::RookCollide => self.state_ticks >= 12,
                MobState::RookSkid => true,
                MobState::Taunt => self.state_ticks >= 32,
                _ => !self.is_busy_tag,
            },
            // Bishop: melee `max_hitreacts = inf` whenever not busy, in `taunt` (`caninterrupt`), or `atk2_pst` F12+
            SpeciesId::Bishop | SpeciesId::BishopNightmare => {
                !self.is_busy_tag
                    || self.state == MobState::Taunt
                    || (self.state == MobState::AttackRecover && self.state_ticks >= 12)
            }
            // Tallbird: super-armor during attack F0..13; drops busy/attack at F14 (flinchable F14..30!), taunt flinchable!
            SpeciesId::Tallbird => {
                if self.is_busy_tag {
                    return false;
                }
                self.hit_recovery_rem <= 0.0 || (self.in_atk_cd() && self.state == MobState::Idle)
            }
            // Werepig / Frankenpig: max 2 stunlocks within 0.75s; P1-5 & `rev 13` (`SGwerepig.lua:192`, `SGpig.lua:591`)
            // `caninterrupt` starts at `AttackRecover` (`were_atk_pst`/`halloween_atk_pst`) local F4 (`15+7+4=26` / `11+7+4=22`)!
            SpeciesId::Werepig | SpeciesId::Frankenpig => {
                let can_int = self.state == MobState::AttackRecover && self.state_ticks >= 4;
                if self.is_busy_tag && !can_int {
                    return false;
                }
                self.hit_recovery_rem <= 0.0
                    || self.hitreact_count < 2
                    || (self.in_atk_cd() && self.state == MobState::Idle)
            }
            // CX-25f: evaluate hit-recovery budget cleanly before busy on pig/merm/bunnyman
            SpeciesId::Bunnyman | SpeciesId::BunnymanBeardlord | SpeciesId::Pigman | SpeciesId::Merm => {
                let recovery_ok = self.hit_recovery_rem <= 0.0
                    || self.hitreact_count < 2
                    || (self.in_atk_cd() && self.state == MobState::Idle);
                if !recovery_ok {
                    return false;
                }
                !self.is_busy_tag
            }
            // Knight: `rev 7` (`SGknight.lua:4-9`, `knightbrain.lua:68-80`, `commonstates.lua:106-143`):
            // Dynamically check `elapsed_ticks < hit_recovery_ticks`, where `ShouldDodge` (`in_atk_cd()`)
            // raises `hit_recovery` from `0.75s` (23t) to `2.0s` (60t) RETROACTIVELY on prior hits!
            // CX-13 (`SGknight.lua:194-196`): 54f `taunt` adds `"caninterrupt"` at F30!
            SpeciesId::Knight | SpeciesId::KnightNightmare => {
                let can_int_taunt = self.state == MobState::Taunt && self.state_ticks >= 30;
                if self.is_busy_tag && !can_int_taunt {
                    return false;
                }
                let req_ticks: u64 = if self.in_atk_cd() { 60 } else { 23 };
                match self.last_hit_tick {
                    Some(lt) => {
                        let elapsed = if cur_tick > 0 {
                            cur_tick.saturating_sub(lt).max(self.ticks_since_last_hit as u64)
                        } else {
                            self.ticks_since_last_hit as u64
                        };
                        elapsed >= req_ticks
                    }
                    None => true,
                }
            }
            // Frog / Slurtle / Snurtle / Monkey / Bat / Slurper / Unknown: standard 0.75s, max 1
            _ => {
                if self.is_busy_tag || matches!(self.state, MobState::Windup | MobState::Attack) {
                    return false;
                }
                self.hit_recovery_rem <= 0.0 || (self.in_atk_cd() && self.state == MobState::Idle)
            }
        }
    }

    fn update_hit_recovery(&mut self, cur_tick: u64) {
        let base_delay = if matches!(self.species, SpeciesId::Knight | SpeciesId::KnightNightmare)
            && self.in_atk_cd()
        {
            2.0
        } else {
            0.75
        };
        if self.hit_recovery_rem > 0.0 {
            self.hitreact_count += 1;
        } else {
            self.hitreact_count = 1;
        }
        self.hit_recovery_rem = base_delay;
        self.last_hit_tick = Some(cur_tick);
        self.ticks_since_last_hit = 0;
    }

    fn hit_state_ticks(&self) -> u32 {
        match self.species {
            SpeciesId::Spider
            | SpeciesId::SpiderWarrior
            | SpeciesId::SpiderHider
            | SpeciesId::SpiderSpitter
            | SpeciesId::SpiderDropper
            | SpeciesId::Tallbird => 16,
            SpeciesId::Beefalo => 15,
            SpeciesId::Werepig | SpeciesId::Frankenpig | SpeciesId::Pigman | SpeciesId::Merm => 14,
            SpeciesId::Hound | SpeciesId::Firehound | SpeciesId::Icehound => 13,
            SpeciesId::Bee | SpeciesId::Killerbee => 24,
            SpeciesId::Frog | SpeciesId::Rook | SpeciesId::RookNightmare | SpeciesId::Otter => 11,
            SpeciesId::Bunnyman | SpeciesId::BunnymanBeardlord => 10,
            SpeciesId::Slurtle | SpeciesId::Snurtle | SpeciesId::MonkeyNormal | SpeciesId::MonkeyNightmare | SpeciesId::Bat | SpeciesId::Slurper => 12,
            SpeciesId::Knight
            | SpeciesId::KnightNightmare
            | SpeciesId::Bishop
            | SpeciesId::BishopNightmare
            | SpeciesId::LightningGoat
            | SpeciesId::LightningGoatCharged => 17,
            SpeciesId::Worm => 43,
            SpeciesId::Mole => 19,
            _ => 12,
        }
    }

    /// Advance this mob by exactly one 30 Hz tick.
    #[allow(clippy::too_many_arguments)]
    pub fn tick(
        &mut self,
        cur_tick: u64,
        my_idx: usize,
        player: &mut Player,
        arena: &mut ArenaState,
        hazards: &mut HazardWorld,
        spring_mod: f32,
        bat_flock_size: usize,
        rng: &mut Rng,
        events: &mut MobTickEvents,
    ) {
        if self.absorbed_on_head || self.is_dead_tag {
            self.vx = 0.0;
            self.vz = 0.0;
            if self.state == MobState::Dead {
                self.state_ticks += 1;
            }
            return;
        }

        let sp = self.species.spec();

        // CX-25a: Exact integer-tick attack cooldown (syncs `atk_cd` seamlessly with external writes)
        if self.atk_cd_ticks > 0 {
            self.atk_cd_ticks -= 1;
            self.atk_cd = (self.atk_cd_ticks as f32) * DT;
        } else if self.atk_cd > 0.0 {
            self.atk_cd = (self.atk_cd - DT).max(0.0);
        }
        if self.hit_recovery_rem > 0.0 {
            self.hit_recovery_rem = (self.hit_recovery_rem - DT).max(0.0);
            if self.hit_recovery_rem <= 0.0 {
                self.hitreact_count = 0;
            }
        }
        if self.last_hit_tick.is_some() {
            self.ticks_since_last_hit = self.ticks_since_last_hit.saturating_add(1);
        }
        if self.battlecry_cd > 0.0 {
            self.battlecry_cd = (self.battlecry_cd - DT).max(0.0);
        }
        if self.steal_cd_secs > 0.0 {
            self.steal_cd_secs = (self.steal_cd_secs - DT).max(0.0);
        }
        if self.rook_hit_player_cd > 0.0 {
            self.rook_hit_player_cd = (self.rook_hit_player_cd - DT).max(0.0);
        }
        if self.shadow_provoked_rem > 0.0 {
            self.shadow_provoked_rem = (self.shadow_provoked_rem - DT).max(0.0);
        }
        // CX-22c: Coldness wear-off & freeze timer on freezable mobs
        if self.cold_wearoff_rem > 0.0 {
            self.cold_wearoff_rem = (self.cold_wearoff_rem - DT).max(0.0);
            if self.cold_wearoff_rem <= 0.0 && self.coldness > 0.0 {
                self.coldness = (self.coldness - 1.0).max(0.0);
                if self.coldness > 0.0 {
                    self.cold_wearoff_rem = WILSON_COLDNESS_WEAROFF_SECS;
                }
            }
        }
        if self.frozen_ticks > 0 {
            self.frozen_ticks -= 1;
            self.vx = 0.0;
            self.vz = 0.0;
            self.sync_client_tags(true);
            return;
        }
        // P1-2 (`clockwork_common.lua:293-332`): OOC regen ONLY runs when `target == None` for >= 6.0s!
        if self.target != MobTarget::None {
            self.ooc_secs = 0.0;
        } else {
            self.ooc_secs += DT;
        }
        if sp.regen_per_sec > 0.0 {
            if self.species.is_bunnyman() {
                // CX-14: Bunnyman discrete `8.333 HP / 5.0 s` (`150t`) regen pulse
                self.regen_accum_ticks += 1;
                if self.regen_accum_ticks >= 150 {
                    self.regen_accum_ticks = 0;
                    self.hp = (self.hp + (200.0 / 24.0)).min(self.max_hp);
                }
            } else if !sp.ooc_regen || (self.target == MobTarget::None && self.ooc_secs >= 6.0) {
                self.hp = (self.hp + sp.regen_per_sec * DT).min(self.max_hp);
            }
        }
        // CX-15b: Normal monkeys do NOT auto-refill poop ammo every 35s!

        // Burning & Slurtle/Snurtle 8s 300-dmg blast!
        if self.burn_rem_secs > 0.0 {
            self.burn_rem_secs = (self.burn_rem_secs - DT).max(0.0);
            if matches!(self.species, SpeciesId::Slurtle | SpeciesId::Snurtle) {
                if self.burn_rem_secs <= 0.0 {
                    // BOOM! 300 dmg in 3.0u radius, kills slurtle/snurtle (burnt)!
                    events.slurtle_explosions.push((self.x, self.z));
                    events.env_deaths.push((self.species, self.x, self.z, true));
                    self.hp = 0.0;
                    self.enter_state(MobState::Dead, 33);
                    events.kills += 1;
                    return;
                }
            } else {
                // Ordinary burn (~6 DPS)
                self.hp = (self.hp - 6.0 * DT).max(0.0);
                if self.hp <= 0.0 {
                    if self.species == SpeciesId::Firehound {
                        events.firehound_deaths.push((self.x, self.z));
                    } else if self.species == SpeciesId::Icehound {
                        events.icehound_deaths.push((self.x, self.z));
                    }
                    events.env_deaths.push((self.species, self.x, self.z, true));
                    for slot in self.stolen_items.iter_mut() {
                        if let Some((item, rew_elig)) = slot.take() {
                            events.env_death_hoard.push((self.x, self.z, item, rew_elig));
                        }
                    }
                    self.stolen_item_count = 0;
                    events.kills += 1;
                    let dead_dur = if self.species == SpeciesId::Otter { 42 } else { 30 };
                    self.enter_state(MobState::Dead, dead_dur);
                    return;
                }
            }
        }

        let prev_x = self.x;
        let prev_z = self.z;
        let d_player = dist(self.x, self.z, player.x, player.z);

        // Passive retarget & sanity-shadow deaggro rules
        // `rev 12` (`tallbird.lua:74-80`, `lightninggoat.lua:249-250`): natural nighttime sleep
        // (`!IsInDeepSleep()`) STILL runs `RetargetFn` and wakes into `SleepPst` when acquiring Wilson!
        let natural_sleep_retarget = self.state == MobState::Sleeping
            && self.natural_sleep
            && matches!(self.species, SpeciesId::Tallbird | SpeciesId::LightningGoatCharged);
        if !player.dead
            && (!matches!(
                self.state,
                MobState::SleepPre | MobState::Sleeping | MobState::SleepPst | MobState::Dead
            ) || natural_sleep_retarget)
        {
            if self.retarget_ticks > 0 {
                self.retarget_ticks -= 1;
            }
            if self.retarget_ticks == 0 {
                // CX-18b: exact per-species `SetRetargetFunction` period (`1/2/3s`, ±0.5s on Worm)
                let base_t = sp.retarget_period;
                let next_s = if self.species == SpeciesId::Worm {
                    (base_t + rng.range_f32(-0.5, 0.5)).max(0.5)
                } else {
                    base_t
                };
                self.retarget_ticks = ((next_s * (TICK_RATE_HZ as f32)).round() as u32).max(1);
                if self.target == MobTarget::None {
                    // `rev 9`: exact `clockwork_common.lua:96` passive retarget checks
                    // `dist(self, home) < retarget_range` (`10u` Knight / `12u` Bishop & Rook, NOT `40u`!).
                    let inside_home_leash = if self.species.is_chess() {
                        let retarget_r = match self.species {
                            SpeciesId::Knight | SpeciesId::KnightNightmare => 10.0,
                            _ => 12.0,
                        };
                        dist(self.x, self.z, self.home_x, self.home_z) < retarget_r
                    } else if sp.home_leash_dist > 0.0 {
                        let eff = if sp.spring_scales_chase {
                            sp.home_leash_dist * spring_mod
                        } else {
                            sp.home_leash_dist
                        };
                        dist(self.x, self.z, self.home_x, self.home_z) <= eff
                    } else {
                        true
                    };
                    if inside_home_leash && self.should_passive_aggro(player, d_player, spring_mod) {
                        self.target = MobTarget::Player;
                        self.chase_timer = 0.0;
                        if natural_sleep_retarget {
                            self.natural_sleep = false;
                            self.sleep_rem_secs = 0.0;
                            self.enter_state(MobState::SleepPst, Self::sleep_pst_ticks(self.species));
                        }
                        // Bunnyman meat detection calls `ShareTarget(30u, max 5)`!
                        if self.species.is_bunnyman() && player.carrying_meat() {
                            events.share_aggro_from.push((my_idx, 30.0 * spring_mod, 5));
                        } else if self.species == SpeciesId::Werepig {
                            events.share_aggro_from.push((my_idx, 30.0 * spring_mod, 5));
                        }
                    }
                }
            }

            // `rev 9`: exact `KeepTarget` home-leash rules:
            // - `tallbird.lua:60-72`: `dist(self, home) > 32u * spring_mod`.
            // - `clockwork_common.lua:146-154`: target-only `dist(player, home) >= 40u` (exempting Rook charge!).
            if self.target == MobTarget::Player
                && sp.home_leash_dist > 0.0
                && !matches!(
                    self.state,
                    MobState::Windup
                        | MobState::Attack
                        | MobState::AttackRecover
                        | MobState::RookPawLoop
                        | MobState::RookCharge
                        | MobState::RookCollide
                        | MobState::RookSkid
                )
            {
                let eff_leash = if sp.spring_scales_chase {
                    sp.home_leash_dist * spring_mod
                } else {
                    sp.home_leash_dist
                };
                let dropped_by_leash = if self.species.is_chess() {
                    dist(player.x, player.z, self.home_x, self.home_z) >= eff_leash
                } else {
                    dist(self.x, self.z, self.home_x, self.home_z) > eff_leash
                };
                if dropped_by_leash {
                    self.target = MobTarget::None;
                    self.chase_active = false;
                    self.chase_timer_armed = false;
                    self.need_rearm_chase_bc = false;
                    self.chase_timer = 0.0;
                    self.fleeing_runaway = false;
                }
            }

            // `rev 14` (`otter.lua`, `tuning.lua:8253-8263`): Marotter `KeepTarget` = `20.0u` from target!
            if self.species == SpeciesId::Otter
                && self.target == MobTarget::Player
                && self.state != MobState::Attack
                && d_player > OTTER_KEEPTARGET_DIST
            {
                self.target = MobTarget::None;
                self.chase_active = false;
                self.chase_timer_armed = false;
                self.need_rearm_chase_bc = false;
                self.chase_timer = 0.0;
                self.fleeing_runaway = false;
            }

            // CX-23b (`shadowcreature.lua:124-138`): sanity shadow deaggro timers OVERLAP (do NOT stack!)
            // Keep target while: insane || sane_since + 2.5s >= t || last_attacked + 6.0s >= t || (recent && last_swing + 5.0s >= t)
            if self.species.is_sanity_shadow() && self.target == MobTarget::Player {
                if player.insane {
                    self.sane_since_tick = cur_tick;
                    self.shadow_deaggro_rem = 0.0;
                } else {
                    if self.sane_since_tick == 0 {
                        self.sane_since_tick = cur_tick;
                    }
                    let sane_grace = cur_tick <= self.sane_since_tick.saturating_add(75); // 2.5s
                    let provoked = self.last_was_attacked_tick > 0
                        && cur_tick <= self.last_was_attacked_tick.saturating_add(180); // 6.0s
                    let recently_swung = player.last_combat_target_guid == self.id
                        && player.last_start_attack_tick > 0
                        && cur_tick <= player.last_start_attack_tick.saturating_add(150); // 5.0s
                    if !sane_grace && !provoked && !recently_swung {
                        self.target = MobTarget::None;
                        self.sane_since_tick = 0;
                        self.shadow_deaggro_rem = 0.0;
                    }
                }
            }
        } else if player.dead {
            self.target = MobTarget::None;
            self.chase_active = false;
            self.chase_timer_armed = false;
            self.need_rearm_chase_bc = false;
        }

        // CX-03 & P1-13 (`chaseandattack.lua:47,96-115`): `GetTime() - startruntime` advances continuously
        // ONLY while `startruntime != nil` (`chase_timer_armed`), which invalidates ONLY on outgoing hit/miss!
        if self.target == MobTarget::Player && !player.dead && self.chase_active && self.chase_timer_armed {
            self.chase_timer += DT;
        }

        // CX-07 (`combat.lua:829-843`, `chaseandattack.lua:96-117`):
        // `ChaseAndAttack:Visit()` ticks every `0.125s` (`4t`). `Combat:TryAttack()` checks
        // `HasStateTag("attack")` BEFORE cooldown -> returns `true` throughout Worm's full 64f bite!
        // Therefore `startruntime` re-arm + `BattleCry()` ONLY fires when `!self.is_attack_tag && in_atk_cd()`!
        // (For Tallbird, `is_attack_tag` & `is_busy_tag` drop at F14, so Tallbird DOES fire post-F14 taunt!)
        if self.target == MobTarget::Player && !player.dead && self.chase_active && self.need_rearm_chase_bc {
            if self.bt_visit_ticks > 0 {
                self.bt_visit_ticks -= 1;
            }
            if self.bt_visit_ticks == 0 {
                self.bt_visit_ticks = 4;
                if !self.is_attack_tag && self.in_atk_cd() {
                    self.need_rearm_chase_bc = false;
                    self.chase_timer = 0.0;
                    self.chase_timer_armed = true;
                    self.try_battle_cry(player, rng);
                }
            }
        }

        // Advance active state machine!
        self.state_ticks += 1;
        match self.state {
            MobState::SleepPre => {
                // `DoPeriodicTask` timer counts down immediately once `GoToSleep` / `StartTesting` runs!
                self.sleep_rem_secs = (self.sleep_rem_secs - DT).max(0.0);
                if self.state_ticks >= self.state_dur_ticks {
                    if self.sleep_rem_secs <= 0.0 {
                        if self.should_wake_test(player, arena) {
                            self.enter_state(MobState::SleepPst, Self::sleep_pst_ticks(self.species));
                        } else {
                            self.sleep_rem_secs =
                                (self.sleeper_testperiod + rng.range_f32(-0.5, 0.5)).max(0.1);
                            self.enter_state(MobState::Sleeping, 99999);
                        }
                    } else {
                        self.enter_state(MobState::Sleeping, 99999);
                    }
                }
            }
            MobState::Sleeping => {
                self.sleep_rem_secs = (self.sleep_rem_secs - DT).max(0.0);
                if self.sleep_rem_secs <= 0.0 {
                    // CX-24a (`sleeper.lua:310-321`): `20s` schedules a wake TEST; if predicate fails, reschedule!
                    if self.should_wake_test(player, arena) {
                        self.enter_state(MobState::SleepPst, Self::sleep_pst_ticks(self.species));
                    } else {
                        self.sleep_rem_secs =
                            (self.sleeper_testperiod + rng.range_f32(-0.5, 0.5)).max(0.1);
                    }
                }
            }
            MobState::SleepPst => {
                if self.state_ticks >= self.state_dur_ticks {
                    self.enter_state(MobState::Idle, 0);
                }
            }
            MobState::ShellHide => {
                self.shell_timer = (self.shell_timer - DT).max(0.0);
                if self.shell_timer <= 0.0 && self.burn_rem_secs <= 0.0 {
                    self.shell_dmg_taken = 0.0;
                    let emerge_t = if self.species == SpeciesId::SpiderHider { 18 } else { 23 };
                    self.enter_state(MobState::ShellEmerge, emerge_t);
                }
            }
            MobState::ShellEmerge => {
                if self.state_ticks >= self.state_dur_ticks {
                    self.enter_state(MobState::Idle, 0);
                }
            }
            MobState::DropperEnter => {
                // `enter` 79f -> `taunt` 31f = 110f total!
                if self.state_ticks >= self.state_dur_ticks {
                    self.enter_state(MobState::Taunt, 31);
                }
            }
            MobState::TeleportDisappear => {
                if self.state_ticks >= self.state_dur_ticks {
                    // P1-12 (`SGshadowcreature.lua:171-179`, `SGruinsnightmare.lua:97-112`):
                    // anchor teleport around SELF (`self.x, self.z`), NOT player!
                    let (x0, z0) = (self.x, self.z);
                    for k in 0..10 {
                        let (tx, tz) = if self.species == SpeciesId::RuinsNightmare {
                            let sx = if rng.chance(0.5) { 1.0 } else { -1.0 };
                            let sz = if rng.chance(0.5) { 1.0 } else { -1.0 };
                            let off_x = ((10 - k).max(1) as f32 + rng.range_f32(0.0, 5.0)) * sx;
                            let off_z = ((10 - k).max(1) as f32 + rng.range_f32(0.0, 5.0)) * sz;
                            ((x0 + off_x).clamp(-28.0, 28.0), (z0 + off_z).clamp(-28.0, 28.0))
                        } else {
                            (
                                (x0 + rng.range_f32(-10.0, 10.0)).clamp(-28.0, 28.0),
                                (z0 + rng.range_f32(-10.0, 10.0)).clamp(-28.0, 28.0),
                            )
                        };
                        if arena.is_passable(tx, tz) {
                            self.x = tx;
                            self.z = tz;
                            break;
                        }
                    }
                    let app_t = if matches!(self.species, SpeciesId::CrawlingHorror | SpeciesId::CrawlingNightmare) {
                        12
                    } else {
                        15
                    };
                    self.enter_state(MobState::TeleportAppear, app_t);
                }
            }
            MobState::TeleportAppear => {
                if self.state_ticks >= self.state_dur_ticks {
                    self.enter_state(MobState::Idle, 0);
                }
            }
            MobState::HornPincerDisappear => {
                // P1-1 (`SGruinsnightmare.lua:301-325`): 14f visible `disappear` completes -> teleport
                // around SELF, spawn double horn pincers at current `(player.x, player.z)`, and hide!
                if self.state_ticks >= self.state_dur_ticks {
                    let (x0, z0) = (self.x, self.z);
                    for k in 0..10 {
                        let sx = if rng.chance(0.5) { 1.0 } else { -1.0 };
                        let sz = if rng.chance(0.5) { 1.0 } else { -1.0 };
                        let off_x = ((10 - k).max(1) as f32 + rng.range_f32(0.0, 5.0)) * sx;
                        let off_z = ((10 - k).max(1) as f32 + rng.range_f32(0.0, 5.0)) * sz;
                        let tx = (x0 + off_x).clamp(-28.0, 28.0);
                        let tz = (z0 + off_z).clamp(-28.0, 28.0);
                        if arena.is_passable(tx, tz) {
                            self.x = tx;
                            self.z = tz;
                            break;
                        }
                    }
                    hazards.spawn_ruinsnightmare_pincers(self.id, player.x, player.z, rng);
                    self.horn_reappear_rem = 3.5;
                    self.enter_state(MobState::HornPincerHidden, 9999);
                }
            }
            MobState::HornPincerHidden => {
                // Reappears `1.0s` after pincers clash (already teleported at F14 `disappear` animover!).
                let has_active_pincers = hazards
                    .horn_pincers
                    .iter()
                    .any(|p| p.owner_id == self.id && p.alive && !p.clashing);
                if !has_active_pincers {
                    if self.horn_reappear_rem > 1.0 {
                        self.horn_reappear_rem = 1.0;
                    }
                    self.horn_reappear_rem -= DT;
                    if self.horn_reappear_rem <= 0.0 {
                        self.enter_state(MobState::TeleportAppear, 15);
                    }
                }
            }
            MobState::Taunt => {
                // Non-busy `taunt` states (`tallbird`, `worm`, `slurtle`) + CX-13 Knight F48 + CX-17 Bishop F39
                let knight_ready = matches!(self.species, SpeciesId::Knight | SpeciesId::KnightNightmare)
                    && self.state_ticks >= 48;
                let bishop_ready = matches!(self.species, SpeciesId::Bishop | SpeciesId::BishopNightmare)
                    && self.state_ticks >= 39;
                if (matches!(self.species, SpeciesId::Tallbird | SpeciesId::Worm | SpeciesId::Slurtle)
                    || knight_ready
                    || bishop_ready)
                    && self.target == MobTarget::Player
                    && !self.in_atk_cd()
                    && self.in_attack_trigger_range(d_player)
                {
                    self.start_attack(player, hazards);
                } else if (knight_ready || bishop_ready) && self.target == MobTarget::Player {
                    self.enter_state(MobState::Idle, 0);
                } else if self.state_ticks >= self.state_dur_ticks {
                    // Wild hounds: 1/3 chance to chain another 39f taunt!
                    if self.species.is_hound() && rng.chance(1.0 / 3.0) {
                        self.enter_state(MobState::Taunt, 39);
                    } else if self.species == SpeciesId::Worm {
                        self.enter_state(MobState::BurrowIdle, 0);
                    } else {
                        self.enter_state(MobState::Idle, 0);
                    }
                }
            }
            MobState::Hit => {
                // CX-25f: Clockworks (`knight` F11, `bishop` F8, `rook` F7) & `bat` (F10) buffer `doattack`
                // while `"busy"` in `hit` and execute immediately on busy-clear!
                let wants_attack = self.target == MobTarget::Player
                    && !self.in_atk_cd()
                    && self.in_attack_trigger_range(d_player);
                if wants_attack
                    && matches!(
                        self.species,
                        SpeciesId::Knight
                            | SpeciesId::KnightNightmare
                            | SpeciesId::Bishop
                            | SpeciesId::BishopNightmare
                            | SpeciesId::Rook
                            | SpeciesId::RookNightmare
                            | SpeciesId::Bat
                    )
                {
                    self.buffered_doattack = true;
                }
                // Check which species allow `doattack` to cancel `hit` immediately when CD ends!
                // CX-20e: `slurtle`/`snurtle`/`slurper` hit states permit `doattack` cancellation (`commonstates.lua:351-358`).
                let can_attack_cancel_hit = matches!(
                    self.species,
                    SpeciesId::SpiderWarrior
                        | SpeciesId::SpiderSpitter
                        | SpeciesId::SpiderDropper
                        | SpeciesId::Tallbird
                        | SpeciesId::Beefalo
                        | SpeciesId::Hound
                        | SpeciesId::Firehound
                        | SpeciesId::Icehound
                        | SpeciesId::Merm
                        | SpeciesId::Slurtle
                        | SpeciesId::Snurtle
                        | SpeciesId::Slurper
                ) || (matches!(self.species, SpeciesId::Rook | SpeciesId::RookNightmare)
                    && self.state_ticks >= ROOK_HIT_BUSY_CLEAR_TICK)
                    || (matches!(self.species, SpeciesId::Knight | SpeciesId::KnightNightmare)
                        && self.state_ticks >= 11)
                    || (matches!(self.species, SpeciesId::Bishop | SpeciesId::BishopNightmare)
                        && self.state_ticks >= 8)
                    || (self.species == SpeciesId::Bat && self.state_ticks >= 10);
                if can_attack_cancel_hit && (wants_attack || (self.buffered_doattack && self.target == MobTarget::Player && !self.in_atk_cd())) {
                    self.buffered_doattack = false;
                    self.start_attack(player, hazards);
                } else if matches!(
                    self.species,
                    SpeciesId::SpiderWarrior | SpeciesId::SpiderSpitter | SpeciesId::SpiderDropper
                ) && self.target == MobTarget::Player
                    && self.state_ticks >= 4
                {
                    // Tagless `hit` `{}` allows immediate locomote resume on next BT visit (~0.125s = 4t)!
                    self.enter_state(MobState::Idle, 0);
                } else if self.state_ticks >= self.state_dur_ticks {
                    if self.species == SpeciesId::Worm {
                        self.enter_state(MobState::BurrowIdle, 0);
                    } else {
                        self.enter_state(MobState::Idle, 0);
                    }
                }
            }
            MobState::Windup => {
                self.tick_windup(player, arena, hazards, rng);
            }
            MobState::Attack => {
                self.tick_attack(cur_tick, my_idx, player, arena, hazards, spring_mod, rng, events);
            }
            MobState::AttackRecover => {
                // Bishop `atk2_pst` F1 detonates `bishop_charge2_fx`!
                if matches!(self.species, SpeciesId::Bishop | SpeciesId::BishopNightmare)
                    && self.state_ticks == 1
                    && !self.atk_hit_done
                {
                    self.atk_hit_done = true;
                    self.chase_timer_armed = false;
                    self.need_rearm_chase_bc = true;
                    self.bt_visit_ticks = 4;
                    hazards.cancel_reticles_for_owner(self.id);
                    hazards.spawn_bishop_blast(self.id, self.bishop_locked_x, self.bishop_locked_z);
                }
                // P2-2 (`SGbishop.lua:423-425`): Bishop `atk2_pst` clears `"busy"` at F14!
                let done_t = if matches!(self.species, SpeciesId::Bishop | SpeciesId::BishopNightmare) {
                    14
                } else {
                    self.state_dur_ticks
                };
                if self.state_ticks >= done_t {
                    if self.species == SpeciesId::Werepig && self.target == MobTarget::None && rng.chance(0.30) {
                        self.enter_state(MobState::Taunt, 82); // howl (`SGwerepig.lua:193,203`)
                    } else {
                        self.enter_state(MobState::Idle, 0);
                    }
                }
            }
            MobState::RookPawLoop => {
                // Heading locks at F15 (`ROOK_LOCK_TICK`); launches charge at F30 (`ROOK_PAW_TIMEOUT_TICKS`)
                if self.state_ticks < ROOK_LOCK_TICK && !player.dead {
                    self.face_point(player.x, player.z);
                }
                if self.state_ticks >= ROOK_PAW_TIMEOUT_TICKS {
                    self.rook_charge_ticks = 0;
                    self.rook_hit_mobs_mask = 0;
                    self.rook_hit_target = false;
                    self.enter_state(MobState::RookCharge, 90);
                }
            }
            MobState::RookCharge => {
                self.rook_charge_ticks += 1;
                let dir_x = self.rot_rad.cos();
                let dir_z = self.rot_rad.sin();
                let step = ROOK_RAM_SPEED * DT;
                let nx = self.x + dir_x * step;
                let nz = self.z + dir_z * step;
                let hit_barrier = arena.rook_charge_obstacles(nx, nz, self.phys_radius(), ROOK_RAM_SPEED);
                let hit_cliff = !arena.is_passable(nx, nz);

                if !hit_cliff {
                    self.x = nx;
                    self.z = nz;
                }

                // CX-05 (`SGrook.lua:92-127,250-285`): `DoRamAOE` sweeps Wilson AND all collateral
                // victims in the SAME pass (strict `< 2.0 + r_target`, strict `< 75°` cone with coincident pass)
                // and does NOT unconditionally halt/return upon hitting Wilson!
                let dx_p = player.x - self.x;
                let dz_p = player.z - self.z;
                let dp_sq = dx_p * dx_p + dz_p * dz_p;
                let dp = dp_sq.sqrt();
                let r_p = 2.0 + WILSON_PHYSICS_RADIUS;
                let coincident_p = dp_sq < 1e-8;
                let in_ram_cone = coincident_p
                    || (dp_sq < r_p * r_p
                        && angle_diff_abs(self.rot_rad, dz_p.atan2(dx_p)) < 75.0_f32.to_radians());
                if !player.dead && self.rook_hit_player_cd <= 0.0 && in_ram_cone {
                    self.rook_hit_player_cd = 3.0;
                    self.rook_hit_target = true;
                    player.apply_damage_ext(cur_tick, ROOK_PLAYER_DAMAGE, false, false, false);
                }
                // Collateral `90 dmg` sweep against non-chess mobs on EVERY charge tick (incl. Wilson hit tick!)
                events
                    .rook_ram_mob_hits
                    .push((my_idx, self.x, self.z, dir_x, dir_z));

                // Abort charge if hit barrier/cliff, max dist (`25u` = ~47t), or target offset >60° at >=10u
                let ang_to_p = dz_p.atan2(dx_p);
                let overshot =
                    dp >= 10.0 && angle_diff_abs(self.rot_rad, ang_to_p) > 60.0_f32.to_radians();
                if hit_barrier || hit_cliff {
                    self.set_atk_cd(sp.attack_period);
                    self.runcancels = 0;
                    self.rook_hit_target = false;
                    self.enter_state(MobState::RookCollide, 18);
                } else if overshot || self.rook_charge_ticks >= 48 {
                    self.set_atk_cd(sp.attack_period);
                    self.runcancels = 0;
                    self.rook_hit_target = false;
                    self.enter_state(MobState::RookSkid, 18);
                }
            }
            MobState::RookCollide => {
                if self.state_ticks >= self.state_dur_ticks {
                    self.enter_state(MobState::Idle, 0);
                }
            }
            MobState::RookSkid => {
                let decel = match self.state_ticks {
                    0..=1 => 0.8,
                    2..=3 => 0.4,
                    4..=5 => 0.2,
                    6..=7 => 0.1,
                    _ => 0.0,
                };
                if decel > 0.0 {
                    let nx = self.x + self.rot_rad.cos() * ROOK_RAM_SPEED * decel * DT;
                    let nz = self.z + self.rot_rad.sin() * ROOK_RAM_SPEED * decel * DT;
                    let (rx, rz) = arena.resolve_move(self.x, self.z, nx, nz, self.phys_radius(), false);
                    self.x = rx;
                    self.z = rz;
                }
                // P2-2 (`SGrook.lua:317-325`): Rook `run_stop` (`atk_skid`) clears `"busy"` & adds `"idle"` at F12!
                if self.state_ticks >= 12 {
                    self.enter_state(MobState::Idle, 0);
                }
            }
            MobState::SlurperHeadslurp => {
                // P2-1 (`SGslurper.lua:107-124`): F8..22 (15t) `8 u/s` lunge; F24 strict `< 2.0u` (`CX-20a`) -> attaches!
                if (8..23).contains(&self.state_ticks) {
                    let nx = self.x + self.rot_rad.cos() * 8.0 * DT;
                    let nz = self.z + self.rot_rad.sin() * 8.0 * DT;
                    let (rx, rz) = arena.resolve_move(self.x, self.z, nx, nz, self.phys_radius(), false);
                    self.x = rx;
                    self.z = rz;
                }
                if self.state_ticks >= 24 {
                    // `rev 5` §6: reject a 2nd simultaneous slurper attach on the same tick!
                    if !player.dead
                        && !player.slurper_on_head
                        && events.slurper_attach_idx.is_none()
                        && dist(self.x, self.z, player.x, player.z) < 2.0
                    {
                        events.slurper_attach_idx = Some(my_idx);
                        self.absorbed_on_head = true;
                        self.vx = 0.0;
                        self.vz = 0.0;
                        return;
                    } else {
                        self.enter_state(MobState::SlurperMiss, 17);
                    }
                }
            }
            MobState::SlurperMiss => {
                if self.state_ticks >= self.state_dur_ticks {
                    self.enter_state(MobState::Taunt, 53); // 17 + 53 = 70f punish window!
                }
            }
            MobState::MolePeek => {
                if self.state_ticks >= self.state_dur_ticks {
                    self.mole_peek_cd = rng.range_f32(3.0, 6.0);
                    self.enter_state(MobState::BurrowIdle, 0);
                }
            }
            MobState::MoleStunned => {
                if self.state_ticks >= self.state_dur_ticks {
                    self.enter_state(MobState::Idle, 0);
                }
            }
            MobState::EatLoot => {
                if self.species == SpeciesId::Otter {
                    // `SGotter.lua`: `pickup` 27f, picks up target food at F10 into otter inventory!
                    if !self.atk_hit_done && hazards.find_loot_pos(self.target_loot_id).is_none() {
                        self.enter_state(MobState::Idle, 0);
                    } else {
                        if self.state_ticks == 10 && !self.atk_hit_done {
                            self.atk_hit_done = true;
                            if let Some(g) = hazards.take_loot_into_mob_inventory(self.target_loot_id) {
                                let idx = self.stolen_item_count as usize;
                                if idx < self.stolen_items.len() {
                                    self.stolen_items[idx] = Some((g.item, g.reward_eligible));
                                    self.stolen_item_count += 1;
                                }
                            }
                        }
                        if self.state_ticks >= self.state_dur_ticks {
                            self.enter_state(MobState::Idle, 0);
                        }
                    }
                } else if hazards.find_loot_pos(self.target_loot_id).is_none() {
                    // Verify target loot still exists on ground; if Wilson snatched it first, abort!
                    self.enter_state(MobState::Idle, 0);
                } else if self.state_ticks >= self.state_dur_ticks {
                    let lid = self.target_loot_id;
                    let _ = hazards.consume_loot_by_id(lid);
                    // `SGwerepig.lua:349`: howl if no target OR 30% chance; else return to idle!
                    if self.species == SpeciesId::Werepig
                        && (self.target == MobTarget::None || rng.chance(0.30))
                    {
                        self.enter_state(MobState::Taunt, 82);
                    } else {
                        self.enter_state(MobState::Idle, 0);
                    }
                }
            }
            MobState::OtterSteal => {
                // `SGotter.lua:162-173`, `actions.lua:812-829`: interruptible (`tags = {}`),
                // anim `"attack"` `17f`, fires `ACTIONS.STEAL` at `F10` if `d < 4.0u` (0 dmg) -> `taunt` `31f`!
                if self.state_ticks == 10 && !self.atk_hit_done {
                    self.atk_hit_done = true;
                    self.steal_cd_secs = rng.range_f32(OTTER_STEAL_CD_MIN, OTTER_STEAL_CD_MAX);
                    if !player.dead && dist(self.x, self.z, player.x, player.z) < OTTER_STEAL_VERIFY_DIST {
                        events.otter_steal_pos.push((self.x, self.z));
                    }
                }
                if self.state_ticks >= self.state_dur_ticks {
                    self.enter_state(MobState::Taunt, 31);
                }
            }
            MobState::BurrowIdle | MobState::BurrowMove | MobState::Lure => {
                self.tick_underground(player, arena, hazards, spring_mod, rng);
            }
            MobState::Idle | MobState::Walk | MobState::Run => {
                self.tick_brain_locomote(player, arena, hazards, spring_mod, bat_flock_size, rng);
            }
            MobState::Dead => {}
        }

        self.vx = (self.x - prev_x) / DT;
        self.vz = (self.z - prev_z) / DT;
        self.sync_client_tags(true);
    }

    /// Exact Build `768999` wake-test predicate (`sleeper.lua:75-158` + per-species `SetWakeTest`):
    /// evaluated after the `20.0 s` Pan Flute initial delay and periodically thereafter
    /// (`sleeper_testperiod + U(-0.5, +0.5)`). Fixes Cave/Ruins infinite sleep (`rev 6`).
    #[inline]
    fn should_wake_test(&self, player: &Player, arena: &ArenaState) -> bool {
        // StandardWakeChecks: active combat target, burning, or frozen always wakes!
        if self.target == MobTarget::Player || self.burn_rem_secs > 0.0 || self.frozen_ticks > 0 {
            return true;
        }
        if self.species.is_chess() {
            // `clockwork_common.lua:34-61`: INDEPENDENT of day/night/cave light!
            return dist(self.x, self.z, player.x, player.z) <= 20.0
                || dist(self.x, self.z, self.home_x, self.home_z) >= 1.0;
        }
        if self.species == SpeciesId::Slurper {
            // `slurper.lua:213-235`: INDEPENDENT of day/night/cave light!
            return dist(self.x, self.z, self.home_x, self.home_z) >= 5.0;
        }
        if self.species.is_spider() {
            // Nocturnal cavedweller (`spider.lua`): wakes on cave dusk/night or surface night / <=10u player
            return if arena.is_cave {
                !arena.cave_is_day
            } else {
                arena.needs_light || dist(self.x, self.z, player.x, player.z) <= 10.0
            };
        }
        if matches!(
            self.species,
            SpeciesId::MonkeyNormal
                | SpeciesId::MonkeyNightmare
                | SpeciesId::Bunnyman
                | SpeciesId::BunnymanBeardlord
                | SpeciesId::Bat
        ) {
            // Nocturnal `"cavedweller"` (`monkey.lua`, `bunnyman.lua`, `bat.lua`): cave dusk/night wakes!
            return if arena.is_cave {
                !arena.cave_is_day
            } else {
                arena.needs_light
            };
        }
        if matches!(self.species, SpeciesId::Merm | SpeciesId::Mole) {
            return arena.is_cave || arena.needs_light;
        }
        if self.species.is_panflute_immune() {
            return true;
        }
        // Diurnal surface mobs (`beefalo`, `hound*`, `pigman`, `werepig`, `tallbird`, `bee*`, `frog`, `unknown`)
        !arena.is_cave && !arena.needs_light
    }

    fn should_passive_aggro(&self, player: &Player, d_player: f32, spring_mod: f32) -> bool {
        match self.species {
            SpeciesId::Spider => d_player <= 4.0 * spring_mod,
            SpeciesId::SpiderWarrior
            | SpeciesId::SpiderHider
            | SpeciesId::SpiderSpitter
            | SpeciesId::SpiderDropper => d_player <= 10.0 * spring_mod,
            SpeciesId::Tallbird => {
                d_player <= 8.0 * spring_mod
                    || dist(player.x, player.z, self.home_x, self.home_z) <= 12.0 * spring_mod
            }
            SpeciesId::Beefalo => self.is_variant_special && d_player <= 5.0, // Mating mood only
            SpeciesId::Werepig => d_player <= 16.0 * spring_mod,
            SpeciesId::Frankenpig => d_player <= 8.0,
            SpeciesId::Pigman => false,
            SpeciesId::Hound | SpeciesId::Firehound | SpeciesId::Icehound => d_player <= 20.0,
            SpeciesId::Merm => d_player <= 10.0 * spring_mod,
            // CX-25e (`bee.lua:126-135`): Spring bees aggro whenever `spring_mod > 1.0`!
            SpeciesId::Bee => (self.is_variant_special || spring_mod > 1.0) && d_player <= 4.0 * spring_mod,
            SpeciesId::Killerbee => d_player <= 8.0 * spring_mod,
            SpeciesId::Frog => d_player <= 4.0,
            SpeciesId::Butterfly | SpeciesId::Mole | SpeciesId::Slurtle | SpeciesId::Snurtle => false,
            SpeciesId::Bunnyman | SpeciesId::BunnymanBeardlord => {
                player.carrying_meat() && d_player <= BUNNYMAN_MEAT_AGGRO_DIST
            }
            SpeciesId::Worm => d_player <= 20.0,
            SpeciesId::MonkeyNormal => false,
            SpeciesId::MonkeyNightmare => d_player <= 20.0,
            SpeciesId::Knight | SpeciesId::KnightNightmare => d_player <= 10.0,
            SpeciesId::Bishop | SpeciesId::BishopNightmare | SpeciesId::Rook | SpeciesId::RookNightmare => {
                d_player <= 12.0
            }
            SpeciesId::CrawlingHorror | SpeciesId::Terrorbeak => player.insane && d_player <= 20.0,
            SpeciesId::CrawlingNightmare | SpeciesId::Nightmarebeak | SpeciesId::RuinsNightmare => {
                d_player <= 20.0
            }
            SpeciesId::Bat => d_player <= 8.0,
            SpeciesId::Slurper => d_player <= 15.0,
            SpeciesId::LightningGoat => false,
            SpeciesId::LightningGoatCharged => d_player <= LIGHTNING_GOAT_TARGET_DIST,
            SpeciesId::Otter => false, // `otter.lua`: Retarget only auto-targets bird/cookiecutter/squid!
            SpeciesId::UnknownOther => d_player <= 8.0,
        }
    }

    #[inline]
    fn in_attack_trigger_range(&self, d_player: f32) -> bool {
        let sp = self.species.spec();
        match self.species {
            // P1-6 (`chaseandram.lua:109-147`, `SGrook.lua:22-34`): Rook starts `run_start` at any
            // chase distance (and quick-attacks at `<= 2.5u`) — no `< 2.0u` or `> 12.0u` gate!
            SpeciesId::Rook | SpeciesId::RookNightmare => true,
            // CX-15a,b (`monkey.lua:80-85,456-461`, `monkeybrain.lua:301-308`): normal monkey ONLY attacks
            // Wilson when `poop_ammo > 0`, with thrower reach `20.0 + 0.5 = 20.5u`!
            SpeciesId::MonkeyNormal => self.poop_ammo > 0 && d_player <= 20.0 + WILSON_PHYSICS_RADIUS,
            _ => d_player <= sp.attack_range + WILSON_PHYSICS_RADIUS,
        }
    }

    #[inline]
    fn face_point(&mut self, tx: f32, tz: f32) {
        let dx = tx - self.x;
        let dz = tz - self.z;
        if dx * dx + dz * dz > 1e-6 {
            self.rot_rad = dz.atan2(dx);
        }
    }

    fn start_attack(&mut self, player: &Player, hazards: &mut HazardWorld) {
        let sp = self.species.spec();
        let d = dist(self.x, self.z, player.x, player.z);
        let was_moving = matches!(self.state, MobState::Walk | MobState::Run);
        self.face_point(player.x, player.z);
        self.vx = 0.0;
        self.vz = 0.0;

        match self.species {
            SpeciesId::Rook | SpeciesId::RookNightmare => {
                // P1-6 (`SGrook.lua:22-34`): close target (`<= 2.5u`) or `runcancels >= 3` skips paw_loop!
                if self.runcancels >= ROOK_MAX_RUN_CANCELS || d <= 2.5 {
                    self.rook_charge_ticks = 0;
                    self.rook_hit_mobs_mask = 0;
                    self.rook_hit_target = false;
                    self.enter_state(MobState::RookCharge, 90);
                } else {
                    self.enter_state(MobState::RookPawLoop, ROOK_PAW_TIMEOUT_TICKS);
                }
            }
            SpeciesId::Bishop | SpeciesId::BishopNightmare => {
                self.set_atk_cd(sp.attack_period);
                self.atk_mode = AttackMode::BishopCast;
                self.bishop_reticle_id = 0;
                // P1-3 (`SGbishop.lua:56-83, 286-382`): initialize `trackingspeed = 0.50` at F0!
                self.bishop_tracking_speed = 0.50;
                let dx = player.x - self.x;
                let dz = player.z - self.z;
                let dist_p = dx.hypot(dz);
                let cd = dist_p.clamp(3.0, 12.0);
                if dist_p > 1e-4 {
                    self.bishop_locked_x = self.x + (dx / dist_p) * cd;
                    self.bishop_locked_z = self.z + (dz / dist_p) * cd;
                } else {
                    self.bishop_locked_x = self.x + 3.0;
                    self.bishop_locked_z = self.z;
                }
                self.enter_state(MobState::Windup, BISHOP_CAST_TICKS);
            }
            SpeciesId::SpiderWarrior | SpeciesId::SpiderDropper => {
                self.set_atk_cd(self.atk_period);
                // CX-20a (`entityscript.lua:1439-1440`): raw `IsNear(target, 3)` is strict `< 3.0`!
                if d < 3.0 {
                    // Raw `< 3.0u`: stationary melee `atk` 43f (F25)
                    self.atk_mode = AttackMode::Melee;
                    self.enter_state(MobState::Attack, 43);
                } else {
                    // `>= 3.0u`: leap `warrior_atk` 29f (20 u/s F8..20, F19 impact) -> taunt 31f
                    self.atk_mode = AttackMode::WarriorLeap;
                    self.enter_state(MobState::Attack, 29);
                }
            }
            SpeciesId::SpiderSpitter => {
                // CX-20a: raw `IsNear(target, 2)` is strict `< 2.0`!
                if d < 2.0 {
                    // Raw `< 2.0u`: melee `atk` 43f (F25) — starts 5..7s cooldown
                    self.set_atk_cd(self.atk_period);
                    self.atk_mode = AttackMode::Melee;
                    self.enter_state(MobState::Attack, 43);
                } else {
                    // Ranged `spit` 33f (F21 launch) -> `taunt` 31f = 64f. DOES NOT CALL StartAttack()!
                    self.atk_mode = AttackMode::SpitterSpit;
                    self.enter_state(MobState::Attack, 33);
                }
            }
            SpeciesId::MonkeyNormal => {
                // CX-15a (`SGmonkey.lua:30-35`): melee-vs-throw split at `d² <= 10.0` (`3.16228u`)!
                if d * d <= 10.0 {
                    self.set_atk_cd(sp.attack_period);
                    self.atk_mode = AttackMode::Melee;
                    self.enter_state(MobState::Attack, 34);
                } else if self.poop_ammo > 0 {
                    // `throw` 29f (F14 launch). DOES NOT CALL StartAttack()!
                    self.atk_mode = AttackMode::MonkeyThrow;
                    self.enter_state(MobState::Attack, 29);
                }
            }
            SpeciesId::Werepig => {
                self.set_atk_cd(sp.attack_period);
                self.atk_mode = AttackMode::Melee;
                // `were_atk_pre` 15f -> `were_atk` 7f + `were_atk_pst` 10f = 32f (impact F16!)
                self.enter_state(MobState::Windup, 15);
            }
            SpeciesId::Frankenpig => {
                self.set_atk_cd(sp.attack_period);
                self.atk_mode = AttackMode::Melee;
                // Skips 4f of `were_atk_pre`: 11f windup -> 17f atk+pst = 28f (impact F12!)
                self.enter_state(MobState::Windup, 11);
            }
            SpeciesId::Tallbird => {
                self.set_atk_cd(sp.attack_period);
                self.atk_mode = AttackMode::Melee;
                // `atk_pre` 10f + `atk` 21f = 31f (impact F12, drop tags F14!)
                self.enter_state(MobState::Windup, 10);
            }
            SpeciesId::Beefalo => {
                self.set_atk_cd(sp.attack_period);
                self.atk_mode = AttackMode::Melee;
                // `atk_pre` 5f + `atk` 21f = 26f (impact F15!)
                self.enter_state(MobState::Windup, 5);
            }
            SpeciesId::Hound | SpeciesId::Firehound | SpeciesId::Icehound => {
                self.set_atk_cd(sp.attack_period);
                self.atk_mode = AttackMode::Melee;
                // `atk_pre` 14f + `atk` 9f = 23f (impact F16!)
                self.enter_state(MobState::Windup, 14);
            }
            SpeciesId::Frog => {
                self.set_atk_cd(sp.attack_period);
                self.atk_mode = AttackMode::Melee;
                // `atk_pre` 17f + `atk` 28f = 45f (impact F25!)
                self.enter_state(MobState::Windup, 17);
            }
            SpeciesId::CrawlingHorror | SpeciesId::CrawlingNightmare => {
                self.set_atk_cd(sp.attack_period);
                self.atk_mode = AttackMode::Melee;
                // `atk_pre` 9f + `atk` 17f = 26f (impact F16!)
                self.enter_state(MobState::Windup, 9);
            }
            SpeciesId::Terrorbeak | SpeciesId::Nightmarebeak => {
                self.set_atk_cd(sp.attack_period);
                self.atk_mode = AttackMode::Melee;
                // `atk_pre` 6f + `atk` 16f = 22f (impact F16!)
                self.enter_state(MobState::Windup, 6);
            }
            SpeciesId::RuinsNightmare => {
                self.set_atk_cd(sp.attack_period);
                if was_moving {
                    // Moving `atk_walk_pre` 10f + `atk` 16f = 26f (impact F20!)
                    self.atk_mode = AttackMode::MovingMelee;
                    self.enter_state(MobState::Windup, 10);
                } else {
                    // Static `atk_pre` 6f + `atk` 16f = 22f (impact F16!)
                    self.atk_mode = AttackMode::Melee;
                    self.enter_state(MobState::Windup, 6);
                }
            }
            SpeciesId::Worm => {
                self.set_atk_cd(sp.attack_period);
                self.atk_mode = AttackMode::Melee;
                // Emerged `attack` 64f (`{attack, nohit}`, F25 impact, 39f punish!)
                self.enter_state(MobState::Attack, 64);
            }
            _ => {
                let _ = hazards;
                self.set_atk_cd(self.atk_period);
                self.atk_mode = AttackMode::Melee;
                let dur = match self.species {
                    SpeciesId::Spider | SpeciesId::SpiderHider => 43,
                    SpeciesId::Pigman | SpeciesId::Merm => 32,
                    SpeciesId::Bunnyman | SpeciesId::BunnymanBeardlord => 34,
                    SpeciesId::Bee | SpeciesId::Killerbee => 27,
                    SpeciesId::Slurtle | SpeciesId::Snurtle => 25,
                    SpeciesId::MonkeyNightmare => 34,
                    // P2-2 (`SGknight.lua:313-315`): Knight clears `"busy"` at F28 (2f early)!
                    SpeciesId::Knight | SpeciesId::KnightNightmare => 28,
                    SpeciesId::Bat => 21,
                    SpeciesId::Slurper => 37,
                    SpeciesId::LightningGoat | SpeciesId::LightningGoatCharged => 30,
                    SpeciesId::Otter => 24, // `SGotter.lua:175-199`: `"bite"` 24f (impact F15!)
                    _ => 30,
                };
                self.enter_state(MobState::Attack, dur);
            }
        }
    }

    fn tick_windup(
        &mut self,
        player: &Player,
        arena: &ArenaState,
        hazards: &mut HazardWorld,
        _rng: &mut Rng,
    ) {
        // P1-3 (`SGbishop.lua:56-83, 286-382`): tracking runs F1..F25 (`0.50 -> 0.02`, `-0.02/tick`),
        // locking at F25 (5 full locked frames before F30->F31 blast!). Visual `bishop_targeting_fx`
        // spawns at F6 at the live `(bishop_locked_x, bishop_locked_z)` and mirrors it through F30.
        if matches!(self.species, SpeciesId::Bishop | SpeciesId::BishopNightmare) {
            if self.bishop_tracking_speed > 0.02 && !player.dead {
                // CX-17 (`SGbishop.lua:65-83`): clamp candidate target to `[3, 12]`, lerp,
                // test `DiffAngle(dira, dir_lerped) < 90°`, then re-clamp `[3, 12]` post-lerp!
                let cur_ang = (self.bishop_locked_z - self.z).atan2(self.bishop_locked_x - self.x);
                let pdx = player.x - self.x;
                let pdz = player.z - self.z;
                let pd = pdx.hypot(pdz);
                let (tx1, tz1) = if pd > 1e-4 {
                    let cd0 = pd.clamp(3.0, 12.0);
                    (self.x + (pdx / pd) * cd0, self.z + (pdz / pd) * cd0)
                } else {
                    (self.bishop_locked_x, self.bishop_locked_z)
                };
                let alpha = self.bishop_tracking_speed.clamp(0.0, 1.0);
                let lx = self.bishop_locked_x + (tx1 - self.bishop_locked_x) * alpha;
                let lz = self.bishop_locked_z + (tz1 - self.bishop_locked_z) * alpha;
                let dx = lx - self.x;
                let dz = lz - self.z;
                let d = dx.hypot(dz);
                if d > 1e-4 && angle_diff_abs(cur_ang, dz.atan2(dx)) < std::f32::consts::FRAC_PI_2 {
                    let cd = d.clamp(3.0, 12.0);
                    self.bishop_locked_x = self.x + (dx / d) * cd;
                    self.bishop_locked_z = self.z + (dz / d) * cd;
                    self.rot_rad = dz.atan2(dx);
                }
                self.bishop_tracking_speed = (self.bishop_tracking_speed - 0.02).max(0.02);
            }
            if self.state_ticks == BISHOP_RETICLE_SPAWN_TICK {
                let rem = BISHOP_CAST_TICKS.saturating_sub(BISHOP_RETICLE_SPAWN_TICK) + 1;
                let rid = hazards.spawn_bishop_reticle(
                    self.id,
                    self.x,
                    self.z,
                    self.bishop_locked_x,
                    self.bishop_locked_z,
                    rem,
                );
                self.bishop_reticle_id = rid;
            }
            if let Some(ret) = hazards
                .bishop_reticles
                .iter_mut()
                .find(|r| r.id == self.bishop_reticle_id && r.alive)
            {
                ret.x = self.bishop_locked_x;
                ret.z = self.bishop_locked_z;
                ret.tracking_speed = self.bishop_tracking_speed;
            }
            if self.state_ticks >= BISHOP_CAST_TICKS {
                self.enter_state(MobState::AttackRecover, 19); // `atk2_pst` (F1 blast, F14 busy clear!)
            }
            return;
        }

        // Werepig / Frankenpig forward lunge during windup (`3.0 u/s` forward!)
        if matches!(self.species, SpeciesId::Werepig | SpeciesId::Frankenpig) {
            let nx = self.x + self.rot_rad.cos() * 3.0 * DT;
            let nz = self.z + self.rot_rad.sin() * 3.0 * DT;
            let (rx, rz) = arena.resolve_move(self.x, self.z, nx, nz, self.phys_radius(), false);
            self.x = rx;
            self.z = rz;
        }

        if self.state_ticks >= self.state_dur_ticks {
            let atk_dur = match self.species {
                // `rev 13` (`SGwerepig.lua:152-154`, `SGpig.lua:546-548`): exact 7f `were_atk` (`AttackActive`)
                // followed by 10f `were_atk_pst`/`halloween_atk_pst` (`AttackRecover` -> `UnifiedAnim::Recovery`)!
                SpeciesId::Werepig | SpeciesId::Frankenpig => 7,
                SpeciesId::Tallbird => 21,    // `atk` 21f (impact at local F2 = total F12!)
                SpeciesId::Beefalo => 21,     // `atk` 21f (impact at local F10 = total F15!)
                SpeciesId::Hound | SpeciesId::Firehound | SpeciesId::Icehound => 9, // impact at local F2 = total F16!
                SpeciesId::Frog => 28,        // impact at local F8 = total F25!
                SpeciesId::CrawlingHorror | SpeciesId::CrawlingNightmare => 17, // impact at local F7 = total F16!
                SpeciesId::Terrorbeak | SpeciesId::Nightmarebeak | SpeciesId::RuinsNightmare => 16, // impact at local F10 = total F16 / F20!
                _ => 16,
            };
            self.enter_state(MobState::Attack, atk_dur);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn tick_attack(
        &mut self,
        cur_tick: u64,
        my_idx: usize,
        player: &mut Player,
        arena: &ArenaState,
        hazards: &mut HazardWorld,
        spring_mod: f32,
        rng: &mut Rng,
        events: &mut MobTickEvents,
    ) {
        let sp = self.species.spec();

        // Special lunge velocities during Attack state! (P1-5 & P2-1 exact Build 768999 tick windows)
        match self.atk_mode {
            AttackMode::WarriorLeap => {
                // P2-1 (`SGspider.lua:358-361`): F8..19 = 12t at `20 u/s`
                if (8..20).contains(&self.state_ticks) {
                    let nx = self.x + self.rot_rad.cos() * 20.0 * DT;
                    let nz = self.z + self.rot_rad.sin() * 20.0 * DT;
                    let (rx, rz) = arena.resolve_move(self.x, self.z, nx, nz, self.phys_radius(), false);
                    self.x = rx;
                    self.z = rz;
                }
            }
            AttackMode::SpitterSpit => {
                // Tracks target facing every tick until F21 launch!
                if self.state_ticks < 21 && !player.dead {
                    self.face_point(player.x, player.z);
                }
                if self.state_ticks == 21 && !self.atk_hit_done {
                    self.atk_hit_done = true;
                    // CX-21b (`spider.lua:413-435`): F21 checks `3 + 9 + 0.5 = 12.5u` weapon range;
                    // fires miss event (invalidating chase startruntime) if out of range!
                    if !player.dead && dist(self.x, self.z, player.x, player.z) <= 12.5 {
                        hazards.spawn_spitter_spit(self.id, self.x, self.z, player.x, player.z);
                    }
                    self.chase_timer_armed = false;
                    self.need_rearm_chase_bc = true;
                    self.bt_visit_ticks = 4;
                }
                if self.state_ticks >= self.state_dur_ticks {
                    self.enter_state(MobState::Taunt, 31); // 33 + 31 = 64f!
                }
                return;
            }
            AttackMode::MonkeyThrow => {
                if self.state_ticks == 14 && !self.atk_hit_done {
                    self.atk_hit_done = true;
                    if self.poop_ammo > 0 {
                        self.poop_ammo -= 1;
                        hazards.spawn_monkey_poop(self.id, self.x, self.z, player.x, player.z);
                    }
                    self.chase_timer_armed = false;
                    self.need_rearm_chase_bc = true;
                    self.bt_visit_ticks = 4;
                }
                if self.state_ticks >= self.state_dur_ticks {
                    self.enter_state(MobState::Idle, 0);
                }
                return;
            }
            _ => {
                // P1-5 (`SGwerepig.lua:175-196`, `SGpig.lua:574-594`): `8 u/s` runs for 2 ticks before decay!
                if matches!(self.species, SpeciesId::Werepig | SpeciesId::Frankenpig) {
                    let spd = match self.state_ticks {
                        1..=2 => 8.0,
                        3 => 4.0,
                        4 => 2.0,
                        5 => 1.0,
                        6 => 0.5,
                        _ => 0.0,
                    };
                    if spd > 0.0 {
                        let nx = self.x + self.rot_rad.cos() * spd * DT;
                        let nz = self.z + self.rot_rad.sin() * spd * DT;
                        let (rx, rz) = arena.resolve_move(self.x, self.z, nx, nz, self.phys_radius(), false);
                        self.x = rx;
                        self.z = rz;
                    }
                } else if self.species == SpeciesId::Bat {
                    // P2-1 (`SGbat.lua:910-917`): `state_ticks` starts at 1 -> 5t at 1.5, 5t at 6.0, then 2/1/0.5
                    let spd = match self.state_ticks {
                        1..=5 => 1.5,
                        6..=10 => 6.0,
                        11 => 2.0,
                        12 => 1.0,
                        13 => 0.5,
                        _ => 0.0,
                    };
                    if spd > 0.0 {
                        let nx = self.x + self.rot_rad.cos() * spd * DT;
                        let nz = self.z + self.rot_rad.sin() * spd * DT;
                        let (rx, rz) = arena.resolve_move(self.x, self.z, nx, nz, self.phys_radius(), true);
                        self.x = rx;
                        self.z = rz;
                    }
                } else if self.species == SpeciesId::Slurper {
                    // P2-1 (`SGslurper.lua:107-115`): F20..29 = 10t at `20 u/s` roll!
                    if (20..30).contains(&self.state_ticks) {
                        let nx = self.x + self.rot_rad.cos() * 20.0 * DT;
                        let nz = self.z + self.rot_rad.sin() * 20.0 * DT;
                        let (rx, rz) = arena.resolve_move(self.x, self.z, nx, nz, self.phys_radius(), false);
                        self.x = rx;
                        self.z = rz;
                    }
                }
            }
        }

        // Determine exact impact frame within `Attack` state (accounting for prior `Windup` frames!)
        let impact_tick: u32 = match self.atk_mode {
            AttackMode::WarriorLeap => 19,
            _ => match self.species {
                SpeciesId::Spider
                | SpeciesId::SpiderWarrior
                | SpeciesId::SpiderHider
                | SpeciesId::SpiderSpitter
                | SpeciesId::SpiderDropper => 25,
                SpeciesId::Tallbird => 2,      // 10 windup + 2 = F12
                SpeciesId::Beefalo => 10,      // 5 windup + 10 = F15
                SpeciesId::Werepig => 1,       // 15 windup + 1 = F16
                SpeciesId::Frankenpig => 1,    // 11 windup + 1 = F12
                SpeciesId::Pigman | SpeciesId::Merm | SpeciesId::Bunnyman | SpeciesId::BunnymanBeardlord => 13,
                SpeciesId::Hound | SpeciesId::Firehound | SpeciesId::Icehound => 2, // 14 + 2 = F16
                SpeciesId::Bee | SpeciesId::Killerbee => 15,
                SpeciesId::Frog => 8,          // 17 + 8 = F25
                SpeciesId::Slurtle | SpeciesId::Snurtle => 9,
                SpeciesId::Worm => 25,         // F25 (of 64f!)
                SpeciesId::MonkeyNormal | SpeciesId::MonkeyNightmare => 17,
                SpeciesId::Knight | SpeciesId::KnightNightmare => 14,
                SpeciesId::CrawlingHorror | SpeciesId::CrawlingNightmare => 7, // 9 + 7 = F16
                SpeciesId::Terrorbeak | SpeciesId::Nightmarebeak => 10,        // 6 + 10 = F16
                SpeciesId::RuinsNightmare => 10, // 6 + 10 = F16 static, 10 + 10 = F20 moving!
                SpeciesId::Bat => 10,
                SpeciesId::Slurper => 30,
                SpeciesId::LightningGoat | SpeciesId::LightningGoatCharged => 12,
                SpeciesId::Otter => 15, // `SGotter.lua:175-199`: `"bite"` F15 (`0.50s`)
                _ => 15,
            },
        };

        if self.state_ticks == impact_tick && !self.atk_hit_done {
            self.atk_hit_done = true;
            // CX-03 & CX-07 (`chaseandattack.lua:30-34,96-117`): outgoing hit/miss invalidates
            // `startruntime = nil` (`chase_timer_armed = false`); re-arms + calls `BattleCry()`
            // ONLY on a future `4t` brain visit where `!is_attack_tag && in_atk_cd()`!
            self.chase_timer = 0.0;
            self.chase_timer_armed = false;
            self.need_rearm_chase_bc = true;
            self.bt_visit_ticks = 4;

            let dx_p = player.x - self.x;
            let dz_p = player.z - self.z;
            let dp = dx_p.hypot(dz_p);
            let hit_dist_ok = if self.species == SpeciesId::Slurper {
                dp < 2.0 // CX-20a: strict `< 2.0u` raw `IsNear`!
            } else {
                dp <= sp.hit_range + WILSON_PHYSICS_RADIUS
            };
            // CX-20a: coincident `(0, 0)` always passes `HitArc` without angular rejection!
            let arc_ok = if sp.hit_arc_deg < 359.0 && dp >= 1e-5 {
                let ang_to_p = dz_p.atan2(dx_p);
                angle_diff_abs(self.rot_rad, ang_to_p) <= (sp.hit_arc_deg * 0.5).to_radians()
            } else {
                true
            };
            if !player.dead && hit_dist_ok && arc_ok {
                let stunlock_rarely = matches!(self.species, SpeciesId::Bee | SpeciesId::Killerbee);
                let is_electric = self.species == SpeciesId::LightningGoatCharged;
                player.apply_damage_ext(cur_tick, sp.damage, is_electric, false, stunlock_rarely);
                // CX-04b (`hound.lua:253-260,606`): hounds share target on successful outgoing bite too!
                if self.species.is_hound() {
                    events.share_aggro_from.push((my_idx, 30.0 * spring_mod, 5));
                } else if self.species == SpeciesId::Otter {
                    // `otter.lua:62-79`: `on_attack_other` -> `ShareTarget(target, 20.0, otter, 1)`!
                    events.share_aggro_from.push((my_idx, OTTER_SHARE_RANGE, OTTER_SHARE_MAX_ALLIES));
                }
                if self.species == SpeciesId::Frog {
                    events.frog_steal_pos.push((self.x, self.z));
                }
                if self.species == SpeciesId::Bat {
                    // Bat flock drops target after landing a hit
                    self.team_attack_cd = 3.0;
                }
            }
            // CX-20c (`SGslurper.lua:98-131`): Slurper chains into `headslurp` WITHOUT re-facing player!
            if self.species == SpeciesId::Slurper && !player.dead && !player.slurper_on_head {
                self.enter_state(MobState::SlurperHeadslurp, 24);
                return;
            }
        }

        // Bunnyman clears `attack` & `busy` at F13 and can immediately flee if `< 33.3%` HP!
        if self.species.is_bunnyman()
            && self.state_ticks >= 13
            && (self.hp / self.max_hp) < BUNNYMAN_FLEE_HP_FRAC
        {
            self.enter_state(MobState::Idle, 0);
            return;
        }

        if self.state_ticks >= self.state_dur_ticks {
            match self.atk_mode {
                AttackMode::WarriorLeap => {
                    self.enter_state(MobState::Taunt, 31); // Mandatory 31f post-leap taunt!
                }
                _ => match self.species {
                    SpeciesId::Hound | SpeciesId::Firehound | SpeciesId::Icehound => {
                        if rng.chance(1.0 / 3.0) {
                            // 1/3 chance drops target and barks `39f`!
                            self.target = MobTarget::None;
                            self.enter_state(MobState::Taunt, 39);
                        } else {
                            self.enter_state(MobState::Idle, 0);
                        }
                    }
                    SpeciesId::CrawlingHorror | SpeciesId::CrawlingNightmare => {
                        if rng.chance(1.0 / 3.0) {
                            self.enter_state(MobState::Taunt, 59);
                        } else {
                            self.enter_state(MobState::Idle, 0);
                        }
                    }
                    SpeciesId::Terrorbeak | SpeciesId::Nightmarebeak => {
                        if rng.chance(1.0 / 3.0) {
                            self.enter_state(MobState::Taunt, 40);
                        } else {
                            self.enter_state(MobState::Idle, 0);
                        }
                    }
                    SpeciesId::RuinsNightmare => {
                        if rng.chance(1.0 / 3.0) {
                            self.enter_state(MobState::Taunt, 46);
                        } else {
                            self.enter_state(MobState::Idle, 0);
                        }
                    }
                    SpeciesId::Worm => {
                        self.enter_state(MobState::BurrowIdle, 0); // Submerges back underground!
                    }
                    SpeciesId::Werepig | SpeciesId::Frankenpig => {
                        self.enter_state(MobState::AttackRecover, 10); // `were_atk_pst` / `halloween_atk_pst` 10f!
                    }
                    _ => self.enter_state(MobState::Idle, 0),
                },
            }
        }
    }

    fn tick_underground(
        &mut self,
        player: &Player,
        arena: &ArenaState,
        hazards: &mut HazardWorld,
        spring_mod: f32,
        rng: &mut Rng,
    ) {
        if self.species == SpeciesId::Mole {
            if self.mole_peek_cd > 0.0 {
                self.mole_peek_cd -= DT;
            }
            if self.mole_peek_cd <= 0.0 {
                // Surface for `enter 28f + exit 60f = 88f` exposed window!
                self.enter_state(MobState::MolePeek, 88);
            } else {
                // Slow underground wander
                let ang = self.rot_rad + rng.range_f32(-0.08, 0.08);
                self.rot_rad = ang;
                let nx = self.x + ang.cos() * 2.75 * DT;
                let nz = self.z + ang.sin() * 2.75 * DT;
                if arena.is_passable(nx, nz) {
                    self.x = nx;
                    self.z = nz;
                }
                self.state = MobState::BurrowMove;
            }
            return;
        }

        // Depthworm (`worm`) `Lure` holds non-colliding inventory physics until duration expires!
        if self.state == MobState::Lure {
            if self.state_ticks >= self.state_dur_ticks {
                self.enter_state(MobState::BurrowIdle, 0);
            }
            return;
        }

        // Depthworm (`worm`) underground chase (`4.0 u/s` continuous, `"invisible"`, emerges into `taunt` 62f or `attack` 64f!)
        let sp = self.species.spec();
        let d = dist(self.x, self.z, player.x, player.z);
        if self.target == MobTarget::Player && !player.dead {
            if !self.chase_active {
                self.chase_active = true;
                self.chase_timer = 0.0;
                self.chase_timer_armed = true;
                if self.try_battle_cry(player, rng) {
                    return;
                }
            }
            // CX-18 & P2-4 (`wormbrain.lua:105`): `TUNING.WORM_CHASE_TIME = 20.0s`, `MAX_CHASE_DIST = 50.0u`
            let eff_time = if sp.spring_scales_chase { sp.max_chase_time * spring_mod } else { sp.max_chase_time };
            let eff_dist = if sp.spring_scales_chase { sp.max_chase_dist * spring_mod } else { sp.max_chase_dist };
            if (self.chase_timer_armed && self.chase_timer > eff_time)
                || (eff_dist > 0.0 && d >= eff_dist)
            {
                self.target = MobTarget::None;
                self.chase_active = false;
                self.chase_timer_armed = false;
                self.need_rearm_chase_bc = false;
                self.chase_timer = 0.0;
                self.state = MobState::BurrowIdle;
                return;
            }
            if !self.in_atk_cd() && d <= 3.0 + WILSON_PHYSICS_RADIUS {
                self.start_attack(player, hazards);
                return;
            }
            if d > self.phys_radius() + WILSON_PHYSICS_RADIUS + 0.1 {
                self.face_point(player.x, player.z);
                let nx = self.x + self.rot_rad.cos() * 4.0 * DT;
                let nz = self.z + self.rot_rad.sin() * 4.0 * DT;
                let (rx, rz) = arena.resolve_move(self.x, self.z, nx, nz, self.phys_radius(), false);
                self.x = rx;
                self.z = rz;
                self.state = MobState::BurrowMove;
            } else {
                self.state = MobState::BurrowIdle;
            }
        } else {
            self.chase_active = false;
            self.chase_timer_armed = false;
            self.need_rearm_chase_bc = false;
            self.state = MobState::BurrowIdle;
        }
    }

    /// Exact Build `768999` `ChaseAndAttack` / `ChaseAndRam` `BattleCry() -> taunt` frame table (`anim.bin` verified).
    /// Returns `None` for talkers (`pigman`/`werepig`/`frankenpig`/`merm`/`bunnyman`), no-taunt species
    /// (`beefalo`/`frog`), and passive mobs.
    #[inline]
    fn battlecry_taunt_ticks(species: SpeciesId) -> Option<u32> {
        match species {
            SpeciesId::Spider
            | SpeciesId::SpiderWarrior
            | SpeciesId::SpiderHider
            | SpeciesId::SpiderSpitter
            | SpeciesId::SpiderDropper => Some(31),
            SpeciesId::Tallbird => Some(64),
            SpeciesId::Hound | SpeciesId::Firehound | SpeciesId::Icehound => Some(39),
            SpeciesId::Bee | SpeciesId::Killerbee => Some(3),
            SpeciesId::Slurtle => Some(47),
            SpeciesId::Worm => Some(62),
            SpeciesId::MonkeyNormal | SpeciesId::MonkeyNightmare => Some(41),
            SpeciesId::Knight | SpeciesId::KnightNightmare => Some(54),
            SpeciesId::Bishop | SpeciesId::BishopNightmare => Some(42),
            // P1-6 (`chaseandram.lua:129`, `rook.zip`): Rook `ChaseAndRam` calls `BattleCry()` -> `40f` taunt!
            SpeciesId::Rook | SpeciesId::RookNightmare => Some(40),
            SpeciesId::CrawlingHorror | SpeciesId::CrawlingNightmare => Some(59),
            SpeciesId::Terrorbeak | SpeciesId::Nightmarebeak => Some(40),
            SpeciesId::RuinsNightmare => Some(46),
            SpeciesId::Bat => Some(48),
            SpeciesId::Slurper => Some(53),
            _ => None,
        }
    }

    /// Exact `Combat:BattleCry()` (`combat.lua:539-564`): when `battlecry_cd <= 0`, resets cooldown to
    /// `5.0..8.0 s` and transitions non-talker `taunt` species into `MobState::Taunt` if `!is_busy_tag`.
    fn try_battle_cry(&mut self, player: &Player, rng: &mut Rng) -> bool {
        if self.battlecry_cd > 0.0 {
            return false;
        }
        self.battlecry_cd = rng.range_f32(BATTLECRY_MIN_SECS, BATTLECRY_MAX_SECS);
        if let Some(taunt_ticks) = Self::battlecry_taunt_ticks(self.species) {
            if !self.is_busy_tag
                && self.alive()
                && !matches!(
                    self.state,
                    MobState::Taunt
                        | MobState::SleepPre
                        | MobState::Sleeping
                        | MobState::SleepPst
                        | MobState::Dead
                        | MobState::DropperEnter
                        | MobState::ShellHide
                        | MobState::ShellEmerge
                        | MobState::TeleportDisappear
                        | MobState::TeleportAppear
                        | MobState::HornPincerHidden
                )
            {
                self.vx = 0.0;
                self.vz = 0.0;
                self.face_point(player.x, player.z);
                self.enter_state(MobState::Taunt, taunt_ticks);
                return true;
            }
        }
        false
    }

    /// `rev 15` (`SGBeefalo.lua:120-192,370-384,463-493`): after `1.0..2.0s` (`30..=60t`) in `Idle`,
    /// Beefalo rolls `75% graze` (`1..6s` = `30..=180t`) / `10% bellow` (`51f = 1.70s`) blocking
    /// `OnLocomote` (`tags = {"canrotate"}`, no `"idle"` tag) vs `15% shake` (keeps `"idle"` tag).
    #[inline]
    fn tick_beefalo_idle_roll(&mut self, rng: &mut Rng) {
        if self.species != SpeciesId::Beefalo || self.beefalo_lock_ticks > 0 {
            return;
        }
        if self.beefalo_idle_thresh_ticks == 0 {
            self.beefalo_idle_thresh_ticks = 30 + rng.range_u32(31);
        }
        self.beefalo_idle_ticks = self.beefalo_idle_ticks.saturating_add(1);
        if self.beefalo_idle_ticks >= self.beefalo_idle_thresh_ticks {
            self.beefalo_idle_ticks = 0;
            self.beefalo_idle_thresh_ticks = 30 + rng.range_u32(31);
            let r = rng.next_f32();
            if r < 0.75 {
                self.beefalo_lock_ticks = 30 + rng.range_u32(151);
            } else if r < 0.85 {
                self.beefalo_lock_ticks = 51;
            }
        }
    }

    fn tick_brain_locomote(
        &mut self,
        player: &Player,
        arena: &ArenaState,
        hazards: &mut HazardWorld,
        spring_mod: f32,
        bat_flock_size: usize,
        rng: &mut Rng,
    ) {
        let sp = self.species.spec();
        let d = dist(self.x, self.z, player.x, player.z);

        // `rev 15` (`SGBeefalo.lua:120-192,370-384`): Beefalo `graze`/`bellow` locomotion lock!
        // Blocks `OnLocomote` (`run`) while still advancing `chase_timer`, permitting `doattack`
        // (if in range & off CD), and permitting `attacked -> hit` (`is_busy_tag == false`).
        if self.species == SpeciesId::Beefalo && self.beefalo_lock_ticks > 0 {
            self.beefalo_lock_ticks -= 1;
            if self.beefalo_lock_ticks == 0 {
                self.beefalo_idle_ticks = 0;
                self.beefalo_idle_thresh_ticks = 30 + rng.range_u32(31);
            }
            if self.target == MobTarget::Player && !player.dead {
                let eff_chase_time = if sp.spring_scales_chase {
                    sp.max_chase_time * spring_mod
                } else {
                    sp.max_chase_time
                };
                if self.chase_timer_armed && self.chase_timer > eff_chase_time {
                    self.target = MobTarget::None;
                    self.chase_active = false;
                    self.chase_timer_armed = false;
                    self.need_rearm_chase_bc = false;
                    self.chase_timer = 0.0;
                    self.state = MobState::Idle;
                    return;
                }
                if !self.chase_active {
                    self.chase_active = true;
                    self.chase_timer = 0.0;
                    self.chase_timer_armed = true;
                }
                if !self.in_atk_cd() && self.in_attack_trigger_range(d) {
                    self.beefalo_lock_ticks = 0;
                    self.start_attack(player, hazards);
                    return;
                }
                self.face_point(player.x, player.z);
            } else {
                self.chase_active = false;
                self.chase_timer_armed = false;
                self.need_rearm_chase_bc = false;
            }
            self.state = MobState::Idle;
            return;
        }

        // Passive / fleeing non-combat species
        if self.species == SpeciesId::Butterfly {
            if d < 5.0 {
                self.butterfly_wants_move = true;
            }
            if self.state == MobState::Idle {
                if self.butterfly_hover_ticks > 0 {
                    self.butterfly_hover_ticks -= 1;
                }
                if self.butterfly_hover_ticks == 0 && self.butterfly_wants_move {
                    self.enter_state(MobState::Walk, 30);
                }
            } else if d < 10.0 {
                self.move_away_from(player.x, player.z, sp.walk_speed, arena, true);
            } else {
                self.butterfly_wants_move = false;
                self.butterfly_hover_ticks = 44;
                self.enter_state(MobState::Idle, 0);
            }
            return;
        }

        if self.species == SpeciesId::Snurtle {
            if d < 14.0 {
                if !matches!(self.state, MobState::Walk | MobState::Run) {
                    self.walk_cycle_tick = 0;
                }
                let spd = self.stutter_speed(sp.walk_speed, true);
                self.move_away_from(player.x, player.z, spd, arena, true);
            } else {
                self.enter_state(MobState::Idle, 0);
            }
            return;
        }

        if self.species == SpeciesId::Mole {
            // Aboveground mole returns underground after hit/stun
            self.enter_state(MobState::BurrowIdle, 0);
            return;
        }

        // CX-14b (`bunnymanbrain.lua:176-179`): Low-HP (`< 0.333`) panic scans threats within `6u` and
        // runs to `30u`, INDEPENDENT of `10s` chase timer and even if not currently targeting!
        if self.species.is_bunnyman() && !player.dead && (self.hp / self.max_hp) < BUNNYMAN_FLEE_HP_FRAC {
            if d < 6.0 {
                self.panic_fleeing = true;
            }
            if self.panic_fleeing && d < 30.0 {
                self.chase_active = false;
                self.chase_timer_armed = false;
                if !matches!(self.state, MobState::Walk | MobState::Run) {
                    self.walk_cycle_tick = 0;
                }
                let spd = self.stutter_speed(sp.run_speed, false);
                self.move_away_from(player.x, player.z, spd, arena, false);
                return;
            }
            if d >= 30.0 {
                self.panic_fleeing = false;
            }
        } else {
            self.panic_fleeing = false;
        }

        if self.target != MobTarget::Player || player.dead {
            self.chase_active = false;
            self.chase_timer_armed = false;
            self.need_rearm_chase_bc = false;
            self.franken_walk_secs = 0.0;
            self.franken_run_speed = 0.8;

            // `#252` §4: Unaggroed scavengers (`spider*` 10u/20f, `hound*` 30u/16f, `pigman` 10u/10f,
            // `werepig` 10u/20f, `monkey_normal` 10u/25f) walk over and eat/steal ground drops!
            let scavenge_spec: Option<(f32, u32, bool)> = match self.species {
                SpeciesId::Werepig => Some((10.0, 20, true)),
                SpeciesId::Spider
                | SpeciesId::SpiderWarrior
                | SpeciesId::SpiderHider
                | SpeciesId::SpiderSpitter
                | SpeciesId::SpiderDropper => Some((10.0, 20, false)),
                SpeciesId::Hound | SpeciesId::Firehound | SpeciesId::Icehound => Some((30.0, 16, true)),
                SpeciesId::Pigman => Some((10.0, 10, false)),
                SpeciesId::MonkeyNormal => Some((10.0, 25, false)),
                SpeciesId::Otter => Some((10.0, 27, true)),
                _ => None,
            };
            if let Some((scan_r, eat_ticks, use_run)) = scavenge_spec {
                let target_loot = hazards.nearest_loot_matching(self.x, self.z, scan_r, |g| {
                    self.can_contest_loot(g)
                });
                if let Some((lid, lx, lz)) = target_loot {
                    let dl = dist(self.x, self.z, lx, lz);
                    if dl <= 1.2 + self.phys_radius() {
                        self.vx = 0.0;
                        self.vz = 0.0;
                        self.face_point(lx, lz);
                        self.enter_state(MobState::EatLoot, eat_ticks);
                        self.target_loot_id = lid;
                        return;
                    }
                    let mut spd = if use_run { sp.run_speed } else { sp.walk_speed };
                    if !self.species.ignores_web_creep() && arena.is_on_web(self.x, self.z) {
                        spd *= WILSON_WEB_MULT;
                    }
                    self.move_toward(lx, lz, spd, arena, false);
                    self.state = if use_run { MobState::Run } else { MobState::Walk };
                    return;
                }
            }

            // `rev 14` (`otterbrain.lua:264-305`): Marotter `StealCharacterFood` (`10u` scan,
            // `3.0u` trigger, `5 ± 2s` CD, run-only `6.0 u/s` toward meat-carrying Wilson)!
            if self.species == SpeciesId::Otter
                && !player.dead
                && self.steal_cd_secs <= 0.0
                && player.carrying_meat()
                && d <= OTTER_STEAL_SCAN_DIST
            {
                if d <= OTTER_STEAL_TRIGGER_DIST {
                    self.vx = 0.0;
                    self.vz = 0.0;
                    self.face_point(player.x, player.z);
                    self.enter_state(MobState::OtterSteal, 17);
                    return;
                }
                let mut spd = sp.run_speed;
                if arena.is_on_web(self.x, self.z) {
                    spd *= WILSON_WEB_MULT;
                }
                self.move_toward(player.x, player.z, spd, arena, false);
                self.state = MobState::Run;
                return;
            }

            // `rev 12` (`lightninggoatbrain.lua:16-19,51-54`): unaggroed Normal Volt Goat faces player
            // `<= 10u` (`keep 14u`) for `0.25s` (`8t`), then flees (`RunAway`) at `<= 8.0u` until `>= 12.0u`!
            if self.species == SpeciesId::LightningGoat && !player.dead {
                if self.fleeing_runaway {
                    if d < LIGHTNING_GOAT_FLEE_STOP_DIST {
                        let mut spd = self.stutter_speed(sp.walk_speed, true);
                        if arena.is_on_web(self.x, self.z) {
                            spd *= WILSON_WEB_MULT;
                        }
                        self.move_away_from(player.x, player.z, spd, arena, true);
                        return;
                    }
                    self.fleeing_runaway = false;
                    self.goat_face_ticks = 0;
                } else if d <= LIGHTNING_GOAT_FLEE_START_DIST {
                    self.face_point(player.x, player.z);
                    self.goat_face_ticks = self.goat_face_ticks.saturating_add(1);
                    if self.goat_face_ticks >= 8 {
                        self.fleeing_runaway = true;
                        self.walk_cycle_tick = 0;
                        let mut spd = self.stutter_speed(sp.walk_speed, true);
                        if arena.is_on_web(self.x, self.z) {
                            spd *= WILSON_WEB_MULT;
                        }
                        self.move_away_from(player.x, player.z, spd, arena, true);
                        return;
                    }
                    self.state = MobState::Idle;
                    return;
                } else if d <= 10.0 || (self.goat_face_ticks > 0 && d <= 14.0) {
                    self.face_point(player.x, player.z);
                    self.goat_face_ticks = self.goat_face_ticks.saturating_add(1);
                    self.state = MobState::Idle;
                    return;
                } else {
                    self.goat_face_ticks = 0;
                }
            }

            // `rev 7`: Idle walk-back toward `(home_x, home_z)` when leashed species (`Tallbird`, Clockworks)
            // drop target away from home (`tallbirdbrain.lua` / `clockwork` GoHome)!
            if sp.home_leash_dist > 0.0 {
                let d_home = dist(self.x, self.z, self.home_x, self.home_z);
                if d_home > 1.5 {
                    if !matches!(self.state, MobState::Walk | MobState::Run) {
                        self.walk_cycle_tick = 0;
                    }
                    let mut spd = self.stutter_speed(sp.walk_speed, true);
                    if !self.species.ignores_web_creep() && arena.is_on_web(self.x, self.z) {
                        spd *= WILSON_WEB_MULT;
                    }
                    self.move_toward(self.home_x, self.home_z, spd, arena, self.species.is_ghost_physics());
                    self.state = MobState::Walk;
                    return;
                }
            }
            if matches!(self.state, MobState::Walk | MobState::Run) {
                self.walk_cycle_tick = 0;
            }
            self.state = MobState::Idle;
            self.tick_beefalo_idle_roll(rng);
            return;
        }

        // CX-03 & CX-18 (`chaseandattack.lua:109-115`): strict `>` chase timeout + `>=` distance give-up
        // with exact selective Spring `1.33x` scaling!
        let eff_chase_time = if sp.spring_scales_chase {
            sp.max_chase_time * spring_mod
        } else {
            sp.max_chase_time
        };
        let eff_chase_dist = if sp.spring_scales_chase {
            sp.max_chase_dist * spring_mod
        } else {
            sp.max_chase_dist
        };
        if (self.chase_timer_armed && self.chase_timer > eff_chase_time)
            || (eff_chase_dist > 0.0 && d >= eff_chase_dist)
        {
            self.target = MobTarget::None;
            self.chase_active = false;
            self.chase_timer_armed = false;
            self.need_rearm_chase_bc = false;
            self.chase_timer = 0.0;
            self.state = MobState::Idle;
            return;
        }

        // Cooldown kite / RunAway species (`knight`, `rook`, `pigman` CX-12, `merm`, `bee`, `killerbee`)
        if self.in_atk_cd() {
            let kite_bounds: Option<(f32, f32, bool)> = match self.species {
                SpeciesId::Knight | SpeciesId::KnightNightmare => Some((5.0, 8.0, true)),
                SpeciesId::Rook | SpeciesId::RookNightmare => Some((5.0, 8.0, true)),
                SpeciesId::Pigman => Some((5.0, 8.0, false)), // CX-12 (`pigbrain.lua:25-26,404-412`)
                SpeciesId::Merm => Some((5.0, 8.0, false)),
                SpeciesId::Bee => Some((6.0, 10.0, true)),
                SpeciesId::Killerbee => Some((3.0, 6.0, true)),
                _ => None,
            };
            if let Some((min_d, max_d, use_walk)) = kite_bounds {
                if d < max_d && (d < min_d || self.fleeing_runaway) {
                    self.fleeing_runaway = true;
                    self.chase_active = false;
                    self.chase_timer_armed = false;
                    if !matches!(self.state, MobState::Walk | MobState::Run) {
                        self.walk_cycle_tick = 0;
                    }
                    let raw_spd = if use_walk { sp.walk_speed } else { sp.run_speed };
                    let spd = self.stutter_speed(raw_spd, use_walk);
                    self.move_away_from(player.x, player.z, spd, arena, use_walk);
                    return;
                }
                self.fleeing_runaway = false;
            }
            // `WhileNode(!InCooldown, ChaseAndAttack / RamAttack)` brains exit while on cooldown
            // (`FaceEntity` in place once past `RunAway` dist) and re-enter when `atk_cd <= 0`!
            if matches!(
                self.species,
                SpeciesId::Knight
                    | SpeciesId::KnightNightmare
                    | SpeciesId::Rook
                    | SpeciesId::RookNightmare
                    | SpeciesId::Pigman
                    | SpeciesId::Bee
                    | SpeciesId::Killerbee
                    | SpeciesId::Merm
            ) {
                self.chase_active = false;
                self.chase_timer_armed = false;
                self.face_point(player.x, player.z);
                self.state = MobState::Idle;
                return;
            }
        } else if self.species != SpeciesId::MonkeyNormal {
            self.fleeing_runaway = false;
        }

        // CX-15b (`monkeybrain.lua:298-335`, `SGmonkey.lua:161`):
        // When `MonkeyNormal` holds poop ammo and is off CD within trigger range (`<= 20.5u`),
        // attack FIRST (so `d² <= 10` melee AND `> 10` throw are both reachable!); when out of ammo
        // or on CD, flee `7..15u` via explicit `fleeing_runaway` hysteresis (NEVER melee at `poop_ammo == 0`)!
        if self.species == SpeciesId::MonkeyNormal {
            if self.poop_ammo > 0 && !self.in_atk_cd() && self.in_attack_trigger_range(d) {
                self.fleeing_runaway = false;
                if !self.chase_active {
                    self.chase_active = true;
                    self.chase_timer = 0.0;
                    self.chase_timer_armed = true;
                    if self.try_battle_cry(player, rng) {
                        return;
                    }
                }
                self.start_attack(player, hazards);
                return;
            }
            if d < 15.0 && (d < 7.0 || self.fleeing_runaway) {
                self.fleeing_runaway = true;
                self.chase_active = false;
                self.chase_timer_armed = false;
                self.move_away_from(player.x, player.z, sp.walk_speed, arena, true);
                return;
            }
            self.fleeing_runaway = false;
            if self.poop_ammo == 0 {
                self.chase_active = false;
                self.chase_timer_armed = false;
                if d > 15.0 {
                    self.move_toward(player.x, player.z, sp.walk_speed, arena, false);
                    self.state = MobState::Walk;
                } else {
                    self.face_point(player.x, player.z);
                    self.state = MobState::Idle;
                }
                return;
            }
        }

        // Bat `TeamLeader` `5u` orbit when `>= 3` bats!
        if self.species == SpeciesId::Bat && bat_flock_size >= 3 {
            if self.team_attack_cd > 0.0 {
                self.chase_active = false;
                self.chase_timer_armed = false;
                self.team_attack_cd -= DT;
                self.team_orbit_ang = (self.team_orbit_ang + 1.2 * DT) % std::f32::consts::TAU;
                let gx = player.x + self.team_orbit_ang.cos() * 5.0;
                let gz = player.z + self.team_orbit_ang.sin() * 5.0;
                self.move_toward(gx, gz, sp.walk_speed, arena, true);
                return;
            }
        }

        // `#252` §4 (`werepigbrain.lua:109-121`): Werepig `SEE_FOOD_DIST = 10u` edible meat/food
        // PREEMPTS combat (unless player is mid-swing at it) -> runs to food, eats `20f`, howls!
        if self.species == SpeciesId::Werepig
            && !(player.swing_active && player.swing_target_guid == self.id)
        {
            if let Some((lid, lx, lz)) = hazards.nearest_loot_matching(self.x, self.z, 10.0, |g| {
                g.item.is_edible_by_pig()
            }) {
                let dl = dist(self.x, self.z, lx, lz);
                if dl <= 1.2 + self.phys_radius() {
                    self.vx = 0.0;
                    self.vz = 0.0;
                    self.face_point(lx, lz);
                    self.enter_state(MobState::EatLoot, 20);
                    self.target_loot_id = lid;
                    return;
                }
                self.move_toward(lx, lz, sp.run_speed, arena, false);
                self.state = MobState::Run;
                return;
            }
        }

        // `ChaseAndAttack` / `ChaseAndRam` `READY -> RUNNING` entry calls `BattleCry()` immediately!
        if !self.chase_active {
            self.chase_active = true;
            self.chase_timer = 0.0;
            self.chase_timer_armed = true;
            if self.try_battle_cry(player, rng) {
                return;
            }
        }

        // Attack trigger check!
        if !self.in_atk_cd() && self.in_attack_trigger_range(d) {
            self.start_attack(player, hazards);
            return;
        }

        // Frankenpig 3s slow walk (`0.8 u/s`) -> asymptotic run ramp (`2.85 -> 5.93 -> 7.46 -> 8.23 -> 9.0`)!
        if self.species == SpeciesId::Frankenpig {
            if self.franken_walk_secs < 3.0 {
                self.franken_walk_secs += DT;
                self.franken_run_speed = 0.8;
                self.move_toward(player.x, player.z, 0.8, arena, false);
                self.state = MobState::Walk;
            } else {
                if self.franken_run_speed < 2.85 {
                    self.franken_run_speed = 2.85;
                } else if self.state_ticks % 16 == 0 {
                    self.franken_run_speed = 0.5 * (self.franken_run_speed + 9.0);
                }
                self.move_toward(player.x, player.z, self.franken_run_speed, arena, false);
                self.state = MobState::Run;
            }
            return;
        }

        // CX-19b (`chaseandattack.lua:85-94`, `bishopbrain.lua:62`, `rev 15`):
        // Walking `ChaseAndAttack` (`Bishop*`) stops at `CalcAttackRangeSq` (`attack_range + target_r = 8.5u`);
        // running `ChaseAndAttack` stops at `r_a + (r_t - 0.1) + 0.1 = r_a + r_t` (`+0.02` float-push tolerance)!
        let walk_chase_brain = matches!(self.species, SpeciesId::Bishop | SpeciesId::BishopNightmare);
        let stop_d = if walk_chase_brain {
            sp.attack_range + WILSON_PHYSICS_RADIUS
        } else {
            self.phys_radius() + WILSON_PHYSICS_RADIUS + 0.02
        };
        if d > stop_d {
            self.beefalo_idle_ticks = 0;
            let use_walk = matches!(
                self.species,
                SpeciesId::Bishop
                    | SpeciesId::BishopNightmare
                    | SpeciesId::Knight
                    | SpeciesId::KnightNightmare
                    | SpeciesId::Rook
                    | SpeciesId::RookNightmare
                    | SpeciesId::Slurtle
                    | SpeciesId::Tallbird
                    | SpeciesId::LightningGoat
                    | SpeciesId::LightningGoatCharged
            );
            if !matches!(self.state, MobState::Walk | MobState::Run) {
                self.walk_cycle_tick = 0;
            }
            let raw_spd = if use_walk { sp.walk_speed } else { sp.run_speed };
            let mut spd = self.stutter_speed(raw_spd, use_walk);
            // Web slow applies ONLY to mobs with `triggerscreep = true`!
            if !self.species.ignores_web_creep() && arena.is_on_web(self.x, self.z) {
                spd *= WILSON_WEB_MULT;
            }
            self.move_toward(player.x, player.z, spd, arena, self.species.is_ghost_physics());
            self.state = if use_walk { MobState::Walk } else { MobState::Run };
        } else {
            if matches!(self.state, MobState::Walk | MobState::Run) {
                self.walk_cycle_tick = 0;
            }
            self.face_point(player.x, player.z);
            self.state = MobState::Idle;
            self.tick_beefalo_idle_roll(rng);
        }
        let _ = rng;
    }

    /// Exact Build `768999` frame-gated stutter-step locomotion speeds!
    fn stutter_speed(&mut self, raw_speed: f32, is_walk: bool) -> f32 {
        match self.species {
            // All 6 Clockworks: explicit F0 stop, active F7..18 of `20f` `walk_loop` -> `3.00 u/s` effective
            SpeciesId::Knight
            | SpeciesId::KnightNightmare
            | SpeciesId::Bishop
            | SpeciesId::BishopNightmare
            | SpeciesId::Rook
            | SpeciesId::RookNightmare => {
                let f = self.walk_cycle_tick % 20;
                self.walk_cycle_tick += 1;
                if (7..=18).contains(&f) { raw_speed } else { 0.0 }
            }
            // CX-14a (`SGbunnyman.lua:537-563`, `commonstates.lua:615,715`):
            // `AddWalkStates`/`AddRunStates` enter moving at F0, reassert F4, stop F12/F8 ->
            // active F0..11/15 (`2.40 u/s` walk) and F0..7/10 (`4.80 u/s` run)!
            SpeciesId::Bunnyman | SpeciesId::BunnymanBeardlord => {
                if is_walk {
                    let f = self.walk_cycle_tick % 15;
                    self.walk_cycle_tick += 1;
                    if f < 12 { raw_speed } else { 0.0 }
                } else {
                    let f = self.walk_cycle_tick % 10;
                    self.walk_cycle_tick += 1;
                    if f < 8 { raw_speed } else { 0.0 }
                }
            }
            // Slurtle / Snurtle: explicit F0 stop, active F13..21 of `21f` (`1.14` / `1.52 u/s`)
            SpeciesId::Slurtle | SpeciesId::Snurtle => {
                let f = self.walk_cycle_tick % 21;
                self.walk_cycle_tick += 1;
                if f >= 13 { raw_speed } else { 0.0 }
            }
            // Frog: discrete `27f` hops (`15f` active F5..19 -> `2.22` / `4.44 u/s`)
            SpeciesId::Frog => {
                let f = self.frog_hop_tick % 27;
                self.frog_hop_tick += 1;
                if (5..20).contains(&f) { raw_speed } else { 0.0 }
            }
            // `rev 12` (`SGlightninggoat.lua:82-109`): 18f hop cycle: F0..1 = 4.0, F2..13 = 8.0, F14..17 = 4.0 -> avg 6.67 u/s!
            SpeciesId::LightningGoat | SpeciesId::LightningGoatCharged => {
                let sp = self.species.spec();
                let f = self.walk_cycle_tick % 18;
                self.walk_cycle_tick += 1;
                if (2..=13).contains(&f) { sp.run_speed } else { sp.walk_speed }
            }
            _ => raw_speed,
        }
    }

    fn move_toward(&mut self, tx: f32, tz: f32, speed: f32, arena: &ArenaState, ghost: bool) {
        let dx = tx - self.x;
        let dz = tz - self.z;
        let d = dx.hypot(dz);
        if d > 1e-4 {
            self.rot_rad = dz.atan2(dx);
            if speed > 0.0 {
                let step = (speed * DT).min(d);
                let nx = self.x + (dx / d) * step;
                let nz = self.z + (dz / d) * step;
                let (rx, rz) = arena.resolve_move(self.x, self.z, nx, nz, self.phys_radius(), ghost);
                self.x = rx;
                self.z = rz;
            }
        }
    }

    fn move_away_from(&mut self, fx: f32, fz: f32, speed: f32, arena: &ArenaState, use_walk: bool) {
        let dx = self.x - fx;
        let dz = self.z - fz;
        let d = dx.hypot(dz);
        let (ux, uz) = if d > 1e-4 { (dx / d, dz / d) } else { (1.0, 0.0) };
        self.rot_rad = uz.atan2(ux);
        if speed > 0.0 {
            let nx = self.x + ux * speed * DT;
            let nz = self.z + uz * speed * DT;
            let (rx, rz) = arena.resolve_move(
                self.x,
                self.z,
                nx,
                nz,
                self.phys_radius(),
                self.species.is_ghost_physics(),
            );
            self.x = rx;
            self.z = rz;
        }
        self.state = if use_walk { MobState::Walk } else { MobState::Run };
    }
}

/// Apply `ShareTarget` from an aggroed/hit mob to same-faction allies within `radius` (capped at `max_allies`).
///
/// Exact Build `768999`:
/// - `CX-04` (`hound.lua:168-172,586`): sleeping hounds (`hound`/`firehound`/`icehound`) wake **IMMEDIATELY**
///   on `newcombattarget` (`sleeper:WakeUp()` -> `SleepPst` `27f`)!
/// - `CX-24a` (`sleeper.lua:7-11,310-321`): other pack mobs restart wake test scheduling (`testperiod + U(-0.5, +0.5)`).
/// - `CX-23c` (`shadowcreature.lua:161`, `nightmarecreature.lua:53`): NO cross-family sharing between sanity & fissure shadows!
/// - `CX-11c` (`pigman.lua:174-179`): `Werepig` cascades `ShareTarget` on `newcombattarget`!
pub fn apply_share_target(
    mobs: &mut [Mob],
    src_idx: usize,
    radius: f32,
    max_allies: usize,
    rng: &mut Rng,
) {
    if src_idx >= mobs.len() {
        return;
    }
    let sx = mobs[src_idx].x;
    let sz = mobs[src_idx].z;
    let src_sp = mobs[src_idx].species;
    let r2 = radius * radius;
    let mut shared = 0usize;
    let mut werepig_cascades: Vec<usize> = Vec::new();
    for (i, m) in mobs.iter_mut().enumerate() {
        if i == src_idx || !m.alive() || m.target == MobTarget::Player {
            continue;
        }
        let same_faction = if src_sp.is_lightning_goat() {
            // `rev 12` (`lightninggoat.lua:133-158`): ONLY Charged Volt Goats assist within 20u (max 3)!
            m.species == SpeciesId::LightningGoatCharged
        } else {
            (src_sp.is_spider() && m.species.is_spider())
                || (src_sp.is_hound() && m.species.is_hound())
                || (src_sp.is_chess() && m.species.is_chess())
                || (src_sp.is_bunnyman() && m.species.is_bunnyman() && (m.hp / m.max_hp) >= BUNNYMAN_FLEE_HP_FRAC)
                || (src_sp.is_monkey() && m.species.is_monkey())
                || (src_sp.is_sanity_shadow() && m.species.is_sanity_shadow())
                || (src_sp.is_fissure_shadow() && m.species.is_fissure_shadow())
                || (matches!(src_sp, SpeciesId::Bee | SpeciesId::Killerbee)
                    && matches!(m.species, SpeciesId::Bee | SpeciesId::Killerbee))
                || (matches!(src_sp, SpeciesId::Slurtle | SpeciesId::Snurtle)
                    && m.species == SpeciesId::Slurtle)
                || src_sp == m.species
        };
        if same_faction && dist_sq(sx, sz, m.x, m.z) <= r2 {
            m.target = MobTarget::Player;
            m.chase_timer = 0.0;
            if matches!(m.state, MobState::SleepPre | MobState::Sleeping) {
                if m.species.is_hound() {
                    // CX-04 (`hound.lua:168-172,586`): `OnNewTarget` -> IMMEDIATE `sleeper:WakeUp()`!
                    m.sleep_rem_secs = 0.0;
                    m.enter_state(MobState::SleepPst, Mob::sleep_pst_ticks(m.species));
                } else {
                    // CX-24a (`sleeper.lua:310-321`): `newcombattarget` restarts test scheduling!
                    let wake_delay = (m.sleeper_testperiod + rng.range_f32(-0.5, 0.5)).max(0.1);
                    m.sleep_rem_secs = wake_delay;
                }
            }
            if m.species == SpeciesId::Werepig {
                werepig_cascades.push(i);
            }
            shared += 1;
            if shared >= max_allies {
                break;
            }
        }
    }
    // CX-11c: Werepig `newcombattarget` cascade (bounded to 1 hop to avoid redundant scans)
    for w_idx in werepig_cascades {
        let wx = mobs[w_idx].x;
        let wz = mobs[w_idx].z;
        let mut c = 0usize;
        for (j, m) in mobs.iter_mut().enumerate() {
            if j == w_idx || !m.alive() || m.species != SpeciesId::Werepig || m.target == MobTarget::Player {
                continue;
            }
            if dist_sq(wx, wz, m.x, m.z) <= r2 {
                m.target = MobTarget::Player;
                m.chase_timer = 0.0;
                if matches!(m.state, MobState::SleepPre | MobState::Sleeping) {
                    let wake_delay = (m.sleeper_testperiod + rng.range_f32(-0.5, 0.5)).max(0.1);
                    m.sleep_rem_secs = wake_delay;
                }
                c += 1;
                if c >= max_allies {
                    break;
                }
            }
        }
    }
}

/// Spawn exact Build `768999` mob death loot drops (`#252` §3) with `0.5..1.8u` passable scatter.
/// - Emits urgent `meat` / `pigskin` whenever `loot_mode_urgent` is active.
/// - Emits wanted mob drops whenever `loot_mode_wanted` is active.
/// - `rev 10` (`P1-7`, `lootdropper.lua:415-445`): when `was_burning == true`, cookable `Meat`
///   converts to `CookedMeat` (non-raw, `is_urgent = false`) and non-cookable items convert to `Ash`!
#[allow(clippy::too_many_arguments)]
pub fn spawn_death_loot(
    sp: SpeciesId,
    mx: f32,
    mz: f32,
    was_burning: bool,
    loot_mode_urgent: bool,
    loot_mode_wanted: bool,
    arena: &ArenaState,
    hazards: &mut HazardWorld,
    rng: &mut Rng,
) {
    if !loot_mode_urgent && !loot_mode_wanted {
        return;
    }
    let mut emit = |item: LootItem, count: usize, urgent_eligible: bool, rng: &mut Rng| {
        let (eff_item, eff_urgent_eligible) = if was_burning {
            match item {
                LootItem::Meat => (LootItem::CookedMeat, false),
                LootItem::MonsterMeat
                | LootItem::SmallMeat
                | LootItem::FrogLegs
                | LootItem::BatWing
                | LootItem::Carrot
                | LootItem::GoatMilk
                | LootItem::LightningGoatHorn => (item, false),
                _ => (LootItem::Ash, false),
            }
        } else {
            (item, urgent_eligible)
        };
        let is_urgent = eff_urgent_eligible && loot_mode_urgent;
        let is_wanted = if eff_item == LootItem::Ash {
            false
        } else {
            loot_mode_wanted || is_urgent
        };
        let keep_burnt_drop =
            was_burning && (loot_mode_wanted || (urgent_eligible && loot_mode_urgent));
        if !is_urgent && !is_wanted && !keep_burnt_drop {
            return;
        }
        for _ in 0..count {
            hazards.spawn_loot_scattered(mx, mz, eff_item, is_urgent, is_wanted, arena, rng);
        }
    };
    match sp {
        SpeciesId::Beefalo => {
            emit(LootItem::Meat, 4, true, rng);
        }
        SpeciesId::Werepig => {
            emit(LootItem::Meat, 2, true, rng);
            emit(LootItem::Pigskin, 1, true, rng);
        }
        SpeciesId::Frankenpig => {
            emit(LootItem::Pigskin, 1, true, rng);
            emit(LootItem::MonsterMeat, 2, false, rng);
        }
        SpeciesId::Pigman => {
            if rng.chance(0.25) {
                emit(LootItem::Pigskin, 1, true, rng);
            } else {
                emit(LootItem::Meat, 1, true, rng);
            }
        }
        SpeciesId::Tallbird => {
            emit(LootItem::Meat, 2, true, rng);
        }
        SpeciesId::Spider
        | SpeciesId::SpiderWarrior
        | SpeciesId::SpiderHider
        | SpeciesId::SpiderSpitter
        | SpeciesId::SpiderDropper => {
            let r = rng.next_f32();
            if r < 0.50 {
                emit(LootItem::MonsterMeat, 1, false, rng);
            } else if r < 0.75 {
                emit(LootItem::Silk, 1, false, rng);
            } else {
                emit(LootItem::SpiderGland, 1, false, rng);
            }
        }
        SpeciesId::Hound => {
            // `hound.lua:110-114`: 100% monstermeat, 12.5% houndstooth
            emit(LootItem::MonsterMeat, 1, false, rng);
            if rng.chance(0.125) {
                emit(LootItem::Houndstooth, 1, false, rng);
            }
        }
        SpeciesId::Firehound => {
            // `hound.lua:116-121`: 100% monstermeat, 100% 1x houndstooth, 20% redgem
            emit(LootItem::MonsterMeat, 1, false, rng);
            emit(LootItem::Houndstooth, 1, false, rng);
            if rng.chance(0.20) {
                emit(LootItem::RedGem, 1, false, rng);
            }
        }
        SpeciesId::Icehound => {
            // `hound.lua:123-129`: 100% monstermeat, 100% 2x houndstooth, 20% bluegem
            emit(LootItem::MonsterMeat, 1, false, rng);
            emit(LootItem::Houndstooth, 2, false, rng);
            if rng.chance(0.20) {
                emit(LootItem::BlueGem, 1, false, rng);
            }
        }
        SpeciesId::Knight | SpeciesId::KnightNightmare => {
            emit(LootItem::Gears, 2, false, rng);
        }
        SpeciesId::Bishop | SpeciesId::BishopNightmare => {
            emit(LootItem::Gears, 2, false, rng);
            emit(LootItem::PurpleGem, 1, false, rng);
        }
        SpeciesId::Rook | SpeciesId::RookNightmare => {
            emit(LootItem::Gears, 2, false, rng);
        }
        SpeciesId::CrawlingHorror
        | SpeciesId::CrawlingNightmare
        | SpeciesId::Terrorbeak
        | SpeciesId::Nightmarebeak
        | SpeciesId::RuinsNightmare => {
            emit(LootItem::NightmareFuel, 1, false, rng);
        }
        SpeciesId::Worm => {
            emit(LootItem::MonsterMeat, 4, false, rng);
            emit(LootItem::WormLight, 1, false, rng);
        }
        SpeciesId::Bunnyman => {
            // `bunnyman.lua:313-316`: 1 random loot weighted 3:3:2 (`carrot`, `meat`, `manrabbit_tail`)
            let r = rng.next_f32() * 8.0;
            if r < 3.0 {
                emit(LootItem::Carrot, 1, false, rng);
            } else if r < 6.0 {
                emit(LootItem::Meat, 1, true, rng);
            } else {
                emit(LootItem::ManrabbitTail, 1, false, rng);
            }
        }
        SpeciesId::BunnymanBeardlord => {
            // `bunnyman.lua:41`: 2x beardhair + 1x monstermeat
            emit(LootItem::BeardHair, 2, false, rng);
            emit(LootItem::MonsterMeat, 1, false, rng);
        }
        SpeciesId::Slurtle | SpeciesId::Snurtle => {
            emit(LootItem::SlurtleSlime, 2, false, rng);
        }
        SpeciesId::Slurper => {
            // `slurper.lua:20-25`: 2x lightbulb + 50% slurper_pelt
            emit(LootItem::LightBulb, 2, false, rng);
            if rng.chance(0.50) {
                emit(LootItem::SlurperPelt, 1, false, rng);
            }
        }
        SpeciesId::MonkeyNormal | SpeciesId::MonkeyNightmare => {
            emit(LootItem::SmallMeat, 1, false, rng);
        }
        SpeciesId::Frog | SpeciesId::Merm => {
            emit(LootItem::FrogLegs, 1, false, rng);
        }
        SpeciesId::Bat => {
            emit(LootItem::BatWing, 1, false, rng);
        }
        SpeciesId::Bee | SpeciesId::Killerbee => {
            if rng.chance(0.50) {
                emit(LootItem::Honey, 1, false, rng);
            } else {
                emit(LootItem::Stinger, 1, false, rng);
            }
        }
        SpeciesId::LightningGoat => {
            // `lightninggoat.lua:21-34`: 2x meat (100%), lightninggoathorn (25%)
            emit(LootItem::Meat, 2, true, rng);
            if rng.chance(0.25) {
                emit(LootItem::LightningGoatHorn, 1, false, rng);
            }
        }
        SpeciesId::LightningGoatCharged => {
            // `lightninggoat.lua:21-34`: 2x meat (100%), goatmilk (100%), lightninggoathorn (25%)
            emit(LootItem::Meat, 2, true, rng);
            emit(LootItem::GoatMilk, 1, false, rng);
            if rng.chance(0.25) {
                emit(LootItem::LightningGoatHorn, 1, false, rng);
            }
        }
        SpeciesId::Otter => {
            // `otter.lua:16-21`: 1x meat (100%) + 1x smallmeat (100%) (urgent meat loot!)
            emit(LootItem::Meat, 1, true, rng);
            emit(LootItem::SmallMeat, 1, true, rng);
        }
        _ => {}
    }
}
