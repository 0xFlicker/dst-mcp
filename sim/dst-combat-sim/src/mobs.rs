//! Complete 40-species Build `768999` 30 Hz mob stategraph & brain simulator (`combat_v1`).
//!
//! Enforces ALL 15 non-negotiable Build `768999` ground-truth rules from `docs/COMBAT_ONTOLOGY.md`,
//! cleanly separating authoritative server state from client-visible `UnifiedAnim` & replicated tags.

use crate::arena::{dist, dist_sq, ArenaState};
use crate::config::*;
use crate::hazards::HazardWorld;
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
    pub target: MobTarget,
    pub chase_timer: f32,
    pub hit_recovery_rem: f32,
    pub hitreact_count: u32,
    pub retarget_ticks: u32,
    pub walk_cycle_tick: u32,

    // Species-specific authoritative state (hidden from actor!)
    pub shell_dmg_taken: f32,
    pub shell_timer: f32,
    pub runcancels: u8,
    pub rook_charge_ticks: u32,
    pub rook_hit_player_cd: f32,
    pub rook_hit_mobs_mask: u32, // per-charge debounce bitmask across mob indices
    pub bishop_reticle_id: u32,
    pub bishop_locked_x: f32,
    pub bishop_locked_z: f32,
    pub franken_walk_secs: f32,
    pub franken_run_speed: f32,
    pub poop_ammo: u8,
    pub poop_regen_secs: f32,
    pub sleep_rem_secs: f32,
    pub burn_rem_secs: f32,
    pub ooc_secs: f32,
    pub battlecry_cd: f32,
    pub shadow_deaggro_rem: f32,
    pub shadow_provoked_rem: f32,
    pub horn_reappear_rem: f32,
    pub frog_hop_tick: u32,
    pub butterfly_hover_ticks: u32,
    pub butterfly_wants_move: bool,
    pub mole_peek_cd: f32,
    pub team_orbit_ang: f32,
    pub team_attack_cd: f32,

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
    pub frog_steal_pos: Option<(f32, f32)>,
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
            target: if pre_aggro { MobTarget::Player } else { MobTarget::None },
            chase_timer: 0.0,
            hit_recovery_rem: 0.0,
            hitreact_count: 0,
            retarget_ticks: rng.range_u32(30),
            walk_cycle_tick: 0,
            shell_dmg_taken: 0.0,
            shell_timer: 0.0,
            runcancels: 0,
            rook_charge_ticks: 0,
            rook_hit_player_cd: 0.0,
            rook_hit_mobs_mask: 0,
            bishop_reticle_id: 0,
            bishop_locked_x: x,
            bishop_locked_z: z,
            franken_walk_secs: 0.0,
            franken_run_speed: 0.8,
            poop_ammo: 3,
            poop_regen_secs: 35.0,
            sleep_rem_secs: 0.0,
            burn_rem_secs: 0.0,
            ooc_secs: 0.0,
            battlecry_cd: rng.range_f32(0.0, 2.0),
            shadow_deaggro_rem: 0.0,
            shadow_provoked_rem: 0.0,
            horn_reappear_rem: 0.0,
            frog_hop_tick: 0,
            butterfly_hover_ticks: 44,
            butterfly_wants_move: false,
            mole_peek_cd: rng.range_f32(1.0, 3.0),
            team_orbit_ang: rng.range_f32(0.0, std::f32::consts::TAU),
            team_attack_cd: rng.range_f32(1.0, 3.0),
            is_goal_target,
            is_variant_special: matches!(
                species,
                SpeciesId::Frankenpig
                    | SpeciesId::BunnymanBeardlord
                    | SpeciesId::KnightNightmare
                    | SpeciesId::BishopNightmare
                    | SpeciesId::RookNightmare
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

    /// Client-visible `CanTarget` check (`replica.combat:CanTarget` + `HostileToPlayerTest`).
    #[inline]
    pub fn can_be_targeted(&self, player: &Player) -> bool {
        if !self.alive() || self.is_invisible_tag || self.is_noattack_tag {
            return false;
        }
        // Sanity shadows cannot be targeted by sane players unless actively targeting the player!
        if self.species.is_sanity_shadow() && !player.insane && !self.targeting_player() {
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
            MobState::Walk => "walk_loop",
            MobState::Run => "run_loop",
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
                    _ => "atk",
                },
            },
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
            MobState::BurrowMove => "walk_loop",
            MobState::Lure => "lure",
            MobState::TeleportDisappear => "disappear",
            MobState::TeleportAppear => "appear",
            MobState::HornPincerHidden => "disappear",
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
        self.is_noattack_tag = (self.species == SpeciesId::Mole
            && matches!(self.state, MobState::BurrowIdle | MobState::BurrowMove | MobState::MoleStunned))
            || matches!(
                self.state,
                MobState::TeleportDisappear | MobState::TeleportAppear | MobState::HornPincerHidden
            );

        // Exact Build `768999` replicated `attack` & `busy` tag drop windows!
        self.is_attack_tag = match self.state {
            MobState::Windup | MobState::Attack | MobState::RookCharge | MobState::SlurperHeadslurp | MobState::SlurperMiss => {
                if self.species == SpeciesId::Tallbird && self.state == MobState::Attack && self.state_ticks >= 14 {
                    false // Tallbird drops attack & busy at F14!
                } else if self.species.is_bunnyman() && self.state == MobState::Attack && self.state_ticks >= 13 {
                    false // Bunnyman drops attack & busy at F13!
                } else if self.species == SpeciesId::Pigman && self.state == MobState::Attack && self.state_ticks >= 13 {
                    false
                } else {
                    true
                }
            }
            _ => false,
        };

        self.is_busy_tag = match self.state {
            MobState::Idle | MobState::Walk | MobState::Run | MobState::BurrowIdle | MobState::BurrowMove | MobState::Lure => false,
            MobState::Taunt => self.species != SpeciesId::Tallbird, // Tallbird taunt `{canrotate}` ONLY!
            MobState::Attack => {
                if self.species == SpeciesId::Worm {
                    false // Worm attack is `{attack, nohit}` ONLY (NO busy tag!)
                } else if self.species == SpeciesId::Tallbird && self.state_ticks >= 14 {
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
                MobState::TeleportDisappear | MobState::TeleportAppear | MobState::HornPincerHidden
            )
        {
            UnifiedAnim::BurrowOrTeleport
        } else {
            match self.state {
                MobState::Idle => UnifiedAnim::Idle,
                MobState::Walk | MobState::Run => UnifiedAnim::Move,
                MobState::Windup | MobState::RookPawLoop => UnifiedAnim::Windup,
                MobState::Attack | MobState::RookCharge | MobState::SlurperHeadslurp => {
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
                MobState::MolePeek | MobState::Dead => UnifiedAnim::Other,
                MobState::TeleportDisappear
                | MobState::TeleportAppear
                | MobState::HornPincerHidden => UnifiedAnim::BurrowOrTeleport,
            }
        };

        if next_ua != self.unified_anim {
            self.unified_anim = next_ua;
            self.state_elapsed = 0.0;
        } else if advance_elapsed {
            self.state_elapsed += DT;
        }
    }

    pub fn enter_state(&mut self, next: MobState, dur_ticks: u32) {
        self.state = next;
        self.state_ticks = 0;
        self.state_dur_ticks = dur_ticks;
        self.atk_hit_done = false;
        self.sync_client_tags(false);
    }

    /// Apply Pan Flute `+10` sleepiness (respecting explicit immunity set!).
    /// Returns `true` if the mob entered `20.0 s` deep sleep.
    pub fn apply_panflute(&mut self) -> bool {
        if !self.alive() || self.species.is_panflute_immune() {
            return false;
        }
        // Mole surfaces from underground when put to sleep by Pan Flute!
        self.target = MobTarget::None;
        self.vx = 0.0;
        self.vz = 0.0;
        self.sleep_rem_secs = PANFLUTE_SLEEP_SECS;
        let pre_ticks = match self.species {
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
            SpeciesId::Mole => 28 + 24, // surfaces (`enter` 28f + `sleep_pre` 24f)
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
        if !self.alive() || self.is_invisible_tag || self.is_noattack_tag {
            return (0.0, false, None);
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
        self.hp = (self.hp - dmg).max(0.0);
        self.ooc_secs = 0.0;

        // Torch 100% ignite on burnable mobs (triggers 8s 300-dmg fuse on slurtle/snurtle!)
        if is_torch_ignite && self.species.spec().burnable && self.burn_rem_secs <= 0.0 {
            self.burn_rem_secs = match self.species {
                SpeciesId::Slurtle | SpeciesId::Snurtle => SLURTLE_EXPLODE_FUSE_SECS,
                _ => 6.0,
            };
            if matches!(self.species, SpeciesId::Slurtle | SpeciesId::Snurtle | SpeciesId::SpiderHider) {
                self.shell_timer = if self.species == SpeciesId::SpiderHider { 3.0 } else { 2.0 };
                if self.state != MobState::ShellHide {
                    self.enter_state(MobState::ShellHide, 9999);
                }
            }
        }

        // Reset shell timer if struck while hiding!
        if self.state == MobState::ShellHide {
            self.shell_timer = if self.species == SpeciesId::SpiderHider { 3.0 } else { 2.0 };
        } else if self.state != MobState::ShellEmerge {
            self.shell_dmg_taken += dmg;
        }

        // Cancel bishop reticle if killed
        if self.hp <= 0.0 {
            if matches!(self.species, SpeciesId::Bishop | SpeciesId::BishopNightmare) {
                hazards.cancel_reticles_for_owner(self.id);
            }
            self.target = MobTarget::None;
            self.vx = 0.0;
            self.vz = 0.0;
            self.enter_state(MobState::Dead, 30);
            return (dmg, true, None);
        }

        // Aggro & ShareTarget (strictly on `attacked`!)
        let mut share_req: Option<(f32, usize)> = None;
        if from_player {
            if self.species != SpeciesId::Snurtle
                && self.species != SpeciesId::Butterfly
                && self.species != SpeciesId::Mole
            {
                self.target = MobTarget::Player;
                self.chase_timer = 0.0;
            }
            if self.species.is_sanity_shadow() {
                self.shadow_provoked_rem = 6.0;
                self.shadow_deaggro_rem = 0.0;
            }
            share_req = match self.species {
                SpeciesId::Spider
                | SpeciesId::SpiderWarrior
                | SpeciesId::SpiderHider
                | SpeciesId::SpiderSpitter
                | SpeciesId::SpiderDropper => Some((30.0 * spring_mod, 10)),
                SpeciesId::Beefalo => Some((BEEFALO_SHARE_RANGE * spring_mod, 5)),
                SpeciesId::Werepig => Some((30.0 * spring_mod, 5)),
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
                _ => None,
            };
        }

        // Mole hammer stun vs regular hit
        if self.species == SpeciesId::Mole {
            if is_hammer {
                let dur = (rng.range_f32(4.0, 8.0) * 30.0) as u32;
                self.enter_state(MobState::MoleStunned, dur);
            } else if !self.is_busy_tag {
                self.enter_state(MobState::Hit, 19);
            }
            return (dmg, false, share_req);
        }

        // Wake from sleep on hit!
        let was_sleeping = matches!(self.state, MobState::SleepPre | MobState::Sleeping);
        if was_sleeping {
            self.sleep_rem_secs = 0.0;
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
            if !direct_hit_wake {
                let wake_ticks = match self.species {
                    SpeciesId::Tallbird => 46,
                    SpeciesId::Werepig | SpeciesId::Pigman | SpeciesId::Merm | SpeciesId::Bunnyman | SpeciesId::BunnymanBeardlord => 32,
                    SpeciesId::Knight | SpeciesId::KnightNightmare | SpeciesId::Bishop | SpeciesId::BishopNightmare => 25,
                    SpeciesId::Rook | SpeciesId::RookNightmare => 21,
                    SpeciesId::MonkeyNormal | SpeciesId::MonkeyNightmare => 14,
                    SpeciesId::Bat => 20,
                    SpeciesId::Slurper => 26,
                    SpeciesId::Frog => 15,
                    _ => 20,
                };
                self.enter_state(MobState::SleepPst, wake_ticks);
                return (dmg, false, share_req);
            }
        }

        // Shadow teleport / Ruinsnightmare 75% double-horn pincer counterattack!
        if self.species.is_shadow() {
            let in_protected = matches!(
                self.state,
                MobState::Windup
                    | MobState::Attack
                    | MobState::Hit
                    | MobState::TeleportDisappear
                    | MobState::TeleportAppear
                    | MobState::HornPincerHidden
            );
            if !in_protected {
                if self.species == SpeciesId::RuinsNightmare && rng.chance(0.75) {
                    // 75% double-horn pincer counterattack (`invisible` until 1s after clash!)
                    hazards.spawn_ruinsnightmare_pincers(self.id, attacker_x, attacker_z, rng);
                    self.horn_reappear_rem = 3.5; // fallback timeout if pincers somehow never clash
                    self.vx = 0.0;
                    self.vz = 0.0;
                    self.enter_state(MobState::HornPincerHidden, 9999);
                    return (dmg, false, share_req);
                } else {
                    self.vx = 0.0;
                    self.vz = 0.0;
                    let d_ticks = if self.species == SpeciesId::RuinsNightmare { 14 } else { 13 };
                    self.enter_state(MobState::TeleportDisappear, d_ticks);
                    return (dmg, false, share_req);
                }
            }
            return (dmg, false, share_req);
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
                return (dmg, false, share_req);
            }
        }

        // Hit-reaction / Stunlock / Super-Armor rules (exact Build `768999`!)
        let can_flinch = self.check_can_flinch();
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
            self.update_hit_recovery();
            self.enter_state(MobState::Hit, hit_dur);
        }

        (dmg, false, share_req)
    }

    fn check_can_flinch(&self) -> bool {
        if matches!(
            self.state,
            MobState::ShellHide | MobState::ShellEmerge | MobState::Dead | MobState::DropperEnter
        ) {
            return false;
        }
        match self.species {
            // 100% stunlockable (even interrupts `attack`!)
            SpeciesId::Spider | SpeciesId::SpiderHider | SpeciesId::Bee | SpeciesId::Killerbee => {
                true
            }
            // Spider Warrior / Spitter / Dropper: super-armor during attack AND moving!
            // Taunt has `{busy}` ONLY (NOT attack/moving), so hitting during taunt cancels taunt into tagless `hit`!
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
            // Rook: `runcancels < 3` allows canceling paw_loop / charge; melee `max_hitreacts = inf`
            SpeciesId::Rook | SpeciesId::RookNightmare => match self.state {
                MobState::RookPawLoop | MobState::RookCharge => self.runcancels < ROOK_MAX_RUN_CANCELS,
                MobState::RookCollide => self.state_ticks >= 12,
                MobState::RookSkid => true,
                _ => !self.is_busy_tag,
            },
            // Bishop: melee `max_hitreacts = inf` whenever not busy (or atk2_pst F12+)
            SpeciesId::Bishop | SpeciesId::BishopNightmare => {
                !self.is_busy_tag || (self.state == MobState::AttackRecover && self.state_ticks >= 12)
            }
            // Tallbird: super-armor during attack F0..13; drops busy/attack at F14 (flinchable F14..30!), taunt flinchable!
            SpeciesId::Tallbird => {
                if self.is_busy_tag {
                    return false;
                }
                self.hit_recovery_rem <= 0.0 || (self.atk_cd > 0.0 && self.state == MobState::Idle)
            }
            // Werepig / Frankenpig / Bunnyman / Merm: max 2 stunlocks within 0.75s, super-armor in attack/busy
            SpeciesId::Werepig | SpeciesId::Frankenpig => {
                let can_int = self.state == MobState::AttackRecover
                    || (self.state == MobState::Attack
                        && self.state_ticks >= if self.species == SpeciesId::Frankenpig { 22 } else { 26 });
                if self.is_busy_tag && !can_int {
                    return false;
                }
                self.hit_recovery_rem <= 0.0
                    || self.hitreact_count < 2
                    || (self.atk_cd > 0.0 && self.state == MobState::Idle)
            }
            SpeciesId::Bunnyman | SpeciesId::BunnymanBeardlord | SpeciesId::Pigman | SpeciesId::Merm => {
                if self.is_busy_tag {
                    return false;
                }
                self.hit_recovery_rem <= 0.0
                    || self.hitreact_count < 2
                    || (self.atk_cd > 0.0 && self.state == MobState::Idle)
            }
            // Knight: 2.0s hit recovery while dodging (`atk_cd > 0`), 0.75s otherwise
            SpeciesId::Knight | SpeciesId::KnightNightmare => {
                if self.is_busy_tag {
                    return false;
                }
                let dodging = self.atk_cd > 0.0;
                self.hit_recovery_rem <= 0.0 || (!dodging && self.state == MobState::Idle)
            }
            // Frog / Slurtle / Snurtle / Monkey / Bat / Slurper / Unknown: standard 0.75s, max 1
            _ => {
                if self.is_busy_tag || matches!(self.state, MobState::Windup | MobState::Attack) {
                    return false;
                }
                self.hit_recovery_rem <= 0.0 || (self.atk_cd > 0.0 && self.state == MobState::Idle)
            }
        }
    }

    fn update_hit_recovery(&mut self) {
        let base_delay = if matches!(self.species, SpeciesId::Knight | SpeciesId::KnightNightmare)
            && self.atk_cd > 0.0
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
            SpeciesId::Frog | SpeciesId::Rook | SpeciesId::RookNightmare => 11,
            SpeciesId::Bunnyman | SpeciesId::BunnymanBeardlord => 10,
            SpeciesId::Slurtle | SpeciesId::Snurtle | SpeciesId::MonkeyNormal | SpeciesId::MonkeyNightmare | SpeciesId::Bat | SpeciesId::Slurper => 12,
            SpeciesId::Knight | SpeciesId::KnightNightmare | SpeciesId::Bishop | SpeciesId::BishopNightmare => 17,
            SpeciesId::Worm => 43,
            SpeciesId::Mole => 19,
            _ => 12,
        }
    }

    /// Advance this mob by exactly one 30 Hz tick.
    #[allow(clippy::too_many_arguments)]
    pub fn tick(
        &mut self,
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

        // Cooldowns & regen
        if self.atk_cd > 0.0 {
            self.atk_cd = (self.atk_cd - DT).max(0.0);
        }
        if self.hit_recovery_rem > 0.0 {
            self.hit_recovery_rem = (self.hit_recovery_rem - DT).max(0.0);
            if self.hit_recovery_rem <= 0.0 {
                self.hitreact_count = 0;
            }
        }
        if self.battlecry_cd > 0.0 {
            self.battlecry_cd = (self.battlecry_cd - DT).max(0.0);
        }
        if self.rook_hit_player_cd > 0.0 {
            self.rook_hit_player_cd = (self.rook_hit_player_cd - DT).max(0.0);
        }
        if self.shadow_provoked_rem > 0.0 {
            self.shadow_provoked_rem = (self.shadow_provoked_rem - DT).max(0.0);
        }
        self.ooc_secs += DT;
        if sp.regen_per_sec > 0.0 && (!sp.ooc_regen || self.ooc_secs >= 6.0) {
            self.hp = (self.hp + sp.regen_per_sec * DT).min(self.max_hp);
        }
        // Monkey poop ammo regen (max 3, every 35s)
        if self.species == SpeciesId::MonkeyNormal && self.poop_ammo < 3 {
            self.poop_regen_secs -= DT;
            if self.poop_regen_secs <= 0.0 {
                self.poop_ammo += 1;
                self.poop_regen_secs = 35.0;
            }
        }

        // Burning & Slurtle/Snurtle 8s 300-dmg blast!
        if self.burn_rem_secs > 0.0 {
            self.burn_rem_secs = (self.burn_rem_secs - DT).max(0.0);
            if matches!(self.species, SpeciesId::Slurtle | SpeciesId::Snurtle) {
                if self.burn_rem_secs <= 0.0 {
                    // BOOM! 300 dmg in 3.0u radius, kills slurtle/snurtle!
                    events.slurtle_explosions.push((self.x, self.z));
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
                    events.sanity_gain += sp.kill_sanity_reward;
                    events.kills += 1;
                    self.enter_state(MobState::Dead, 30);
                    return;
                }
            }
        }

        let prev_x = self.x;
        let prev_z = self.z;
        let d_player = dist(self.x, self.z, player.x, player.z);

        // Passive retarget & sanity-shadow deaggro rules
        if !player.dead && !matches!(self.state, MobState::SleepPre | MobState::Sleeping | MobState::SleepPst | MobState::Dead) {
            if self.retarget_ticks > 0 {
                self.retarget_ticks -= 1;
            }
            if self.retarget_ticks == 0 {
                self.retarget_ticks = 30; // 1.0s check
                if self.target == MobTarget::None {
                    if self.should_passive_aggro(player, d_player, spring_mod) {
                        self.target = MobTarget::Player;
                        self.chase_timer = 0.0;
                        // Bunnyman meat detection calls `ShareTarget(30u, max 5)`!
                        if self.species.is_bunnyman() && player.carrying_meat() {
                            events.share_aggro_from.push((my_idx, 30.0 * spring_mod, 5));
                        } else if self.species == SpeciesId::Werepig {
                            events.share_aggro_from.push((my_idx, 30.0 * spring_mod, 5));
                        }
                        // Tallbird hostility warmup `taunt` (64f) on fresh aggro
                        if self.species == SpeciesId::Tallbird
                            && self.battlecry_cd <= 0.0
                            && self.state == MobState::Idle
                        {
                            self.battlecry_cd = rng.range_f32(5.0, 8.0);
                            self.face_point(player.x, player.z);
                            self.enter_state(MobState::Taunt, 64);
                        }
                    }
                }
            }

            // Sanity shadow deaggro when Wilson becomes sane (`2.5s`, unless provoked `6s` or attacked `5s`)
            if self.species.is_sanity_shadow() && self.target == MobTarget::Player {
                let recently_swung =
                    player.last_combat_target_guid == self.id && player.last_start_attack_rem > 0.0;
                if !player.insane && self.shadow_provoked_rem <= 0.0 && !recently_swung {
                    self.shadow_deaggro_rem += DT;
                    if self.shadow_deaggro_rem >= 2.5 {
                        self.target = MobTarget::None;
                        self.shadow_deaggro_rem = 0.0;
                    }
                } else {
                    self.shadow_deaggro_rem = 0.0;
                }
            }
        } else if player.dead {
            self.target = MobTarget::None;
        }

        // Advance active state machine!
        self.state_ticks += 1;
        match self.state {
            MobState::SleepPre => {
                if self.state_ticks >= self.state_dur_ticks {
                    self.enter_state(MobState::Sleeping, 99999);
                }
            }
            MobState::Sleeping => {
                self.sleep_rem_secs = (self.sleep_rem_secs - DT).max(0.0);
                if self.sleep_rem_secs <= 0.0 {
                    let wake_t = match self.species {
                        SpeciesId::Tallbird => 46,
                        SpeciesId::Werepig | SpeciesId::Pigman | SpeciesId::Bunnyman | SpeciesId::BunnymanBeardlord | SpeciesId::Merm => 32,
                        SpeciesId::Rook | SpeciesId::RookNightmare => 21,
                        _ => 25,
                    };
                    self.enter_state(MobState::SleepPst, wake_t);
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
                    // Teleport 8..14u to a random passable spot around player
                    for _ in 0..8 {
                        let ang = rng.range_f32(0.0, std::f32::consts::TAU);
                        let r = rng.range_f32(8.0, 14.0);
                        let tx = (player.x + ang.cos() * r).clamp(-28.0, 28.0);
                        let tz = (player.z + ang.sin() * r).clamp(-28.0, 28.0);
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
            MobState::HornPincerHidden => {
                // Reappears `1.0s` after pincers clash (signaled by `horn_reappear_rem` countdown).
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
                        for _ in 0..8 {
                            let ang = rng.range_f32(0.0, std::f32::consts::TAU);
                            let r = rng.range_f32(7.0, 12.0);
                            let tx = (player.x + ang.cos() * r).clamp(-28.0, 28.0);
                            let tz = (player.z + ang.sin() * r).clamp(-28.0, 28.0);
                            if arena.is_passable(tx, tz) {
                                self.x = tx;
                                self.z = tz;
                                break;
                            }
                        }
                        self.enter_state(MobState::TeleportAppear, 15);
                    }
                }
            }
            MobState::Taunt => {
                // Tallbird `taunt` (`{canrotate}` ONLY): blocks walking, but instant `doattack` if Wilson enters `3.5u`!
                if self.species == SpeciesId::Tallbird
                    && self.target == MobTarget::Player
                    && self.atk_cd <= 0.0
                    && d_player <= sp.attack_range + WILSON_PHYSICS_RADIUS
                {
                    self.start_attack(player, hazards);
                } else if self.state_ticks >= self.state_dur_ticks {
                    // Wild hounds: 1/3 chance to chain another 39f taunt!
                    if self.species.is_hound() && rng.chance(1.0 / 3.0) {
                        self.enter_state(MobState::Taunt, 39);
                    } else {
                        self.enter_state(MobState::Idle, 0);
                    }
                }
            }
            MobState::Hit => {
                // Check which species allow `doattack` to cancel `hit` immediately when CD ends!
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
                ) || (matches!(self.species, SpeciesId::Rook | SpeciesId::RookNightmare)
                    && self.state_ticks >= ROOK_HIT_BUSY_CLEAR_TICK)
                    || (matches!(self.species, SpeciesId::Knight | SpeciesId::KnightNightmare)
                        && self.state_ticks >= 11)
                    || (matches!(self.species, SpeciesId::Bishop | SpeciesId::BishopNightmare)
                        && self.state_ticks >= 8)
                    || (self.species == SpeciesId::Bat && self.state_ticks >= 10);
                // NOTE: `bunnyman`/`bunnyman_beardlord`, `werepig`, `frankenpig`, `spider`, `spider_hider`,
                // `bee`/`killerbee`, `frog` CANNOT cancel `hit` with `doattack`!
                if can_attack_cancel_hit
                    && self.target == MobTarget::Player
                    && self.atk_cd <= 0.0
                    && self.in_attack_trigger_range(d_player)
                {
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
                    self.enter_state(MobState::Idle, 0);
                }
            }
            MobState::Windup => {
                self.tick_windup(player, arena, hazards, rng);
            }
            MobState::Attack => {
                self.tick_attack(my_idx, player, arena, hazards, rng, events);
            }
            MobState::AttackRecover => {
                // Bishop `atk2_pst` F1 detonates `bishop_charge2_fx`!
                if matches!(self.species, SpeciesId::Bishop | SpeciesId::BishopNightmare)
                    && self.state_ticks == 1
                    && !self.atk_hit_done
                {
                    self.atk_hit_done = true;
                    hazards.cancel_reticles_for_owner(self.id);
                    hazards.spawn_bishop_blast(self.id, self.bishop_locked_x, self.bishop_locked_z);
                }
                if self.state_ticks >= self.state_dur_ticks {
                    if self.species == SpeciesId::Werepig && self.target == MobTarget::None {
                        self.enter_state(MobState::Taunt, 82); // howl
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

                // `DoRamAOE`: `2.0 + r_target` (`2.5u` vs Wilson), front `±75°` cone!
                let dp = dist(self.x, self.z, player.x, player.z);
                if self.rook_hit_player_cd <= 0.0 && dp <= 2.0 + WILSON_PHYSICS_RADIUS {
                    let ang_to_p = (player.z - self.z).atan2(player.x - self.x);
                    if angle_diff_abs(self.rot_rad, ang_to_p) <= 75.0_f32.to_radians() {
                        self.rook_hit_player_cd = 3.0;
                        self.atk_cd = sp.attack_period;
                        player.apply_damage(ROOK_PLAYER_DAMAGE, false, false);
                        self.runcancels = 0;
                        self.enter_state(MobState::RookCollide, 18);
                        self.vx = 0.0;
                        self.vz = 0.0;
                        self.sync_client_tags(true);
                        return;
                    }
                }
                // Collateral `90 dmg` to non-chess mobs!
                events
                    .rook_ram_mob_hits
                    .push((my_idx, self.x, self.z, dir_x, dir_z));

                // Abort charge if hit barrier/cliff, max dist (`25u` = ~47t), or target offset >60° at >=10u
                let ang_to_p = (player.z - self.z).atan2(player.x - self.x);
                let overshot =
                    dp >= 10.0 && angle_diff_abs(self.rot_rad, ang_to_p) > 60.0_f32.to_radians();
                if hit_barrier || hit_cliff {
                    self.atk_cd = sp.attack_period;
                    self.runcancels = 0;
                    self.enter_state(MobState::RookCollide, 18);
                } else if overshot || self.rook_charge_ticks >= 48 {
                    self.atk_cd = sp.attack_period;
                    self.runcancels = 0;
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
                if self.state_ticks >= self.state_dur_ticks {
                    self.enter_state(MobState::Idle, 0);
                }
            }
            MobState::SlurperHeadslurp => {
                // `headslurp` 24f: F8..23 `8 u/s` lunge; F24 if `<= 2.0u` raw -> drops helmet & attaches!
                if (8..=23).contains(&self.state_ticks) {
                    let nx = self.x + self.rot_rad.cos() * 8.0 * DT;
                    let nz = self.z + self.rot_rad.sin() * 8.0 * DT;
                    let (rx, rz) = arena.resolve_move(self.x, self.z, nx, nz, self.phys_radius(), false);
                    self.x = rx;
                    self.z = rz;
                }
                if self.state_ticks >= 24 {
                    if !player.dead && !player.slurper_on_head && dist(self.x, self.z, player.x, player.z) <= 2.0 {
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
            MobState::BurrowIdle | MobState::BurrowMove | MobState::Lure => {
                self.tick_underground(player, arena, hazards, rng);
            }
            MobState::Idle | MobState::Walk | MobState::Run => {
                self.tick_brain_locomote(player, arena, hazards, bat_flock_size, rng);
            }
            MobState::Dead => {}
        }

        self.vx = (self.x - prev_x) / DT;
        self.vz = (self.z - prev_z) / DT;
        self.sync_client_tags(true);
    }

    fn should_passive_aggro(&self, player: &Player, d_player: f32, spring_mod: f32) -> bool {
        match self.species {
            SpeciesId::Spider => d_player <= 4.0 * spring_mod,
            SpeciesId::SpiderWarrior
            | SpeciesId::SpiderHider
            | SpeciesId::SpiderSpitter
            | SpeciesId::SpiderDropper => d_player <= 10.0 * spring_mod,
            SpeciesId::Tallbird => d_player <= 8.0 * spring_mod,
            SpeciesId::Beefalo => self.is_variant_special && d_player <= 5.0, // Mating mood only
            SpeciesId::Werepig => d_player <= 16.0 * spring_mod,
            SpeciesId::Frankenpig => d_player <= 8.0,
            SpeciesId::Pigman => false,
            SpeciesId::Hound | SpeciesId::Firehound | SpeciesId::Icehound => d_player <= 20.0,
            SpeciesId::Merm => d_player <= 10.0 * spring_mod,
            SpeciesId::Bee => self.is_variant_special && d_player <= 4.0, // Spring angry bee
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
            SpeciesId::UnknownOther => d_player <= 8.0,
        }
    }

    #[inline]
    fn in_attack_trigger_range(&self, d_player: f32) -> bool {
        let sp = self.species.spec();
        match self.species {
            SpeciesId::Rook | SpeciesId::RookNightmare => d_player <= 12.0 && d_player >= 2.0,
            SpeciesId::MonkeyNormal => {
                d_player <= 3.162 || (self.poop_ammo > 0 && d_player <= 17.0)
            }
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
                if self.runcancels >= ROOK_MAX_RUN_CANCELS {
                    // 4th charge skips paw_loop straight into charge!
                    self.rook_charge_ticks = 0;
                    self.rook_hit_mobs_mask = 0;
                    self.enter_state(MobState::RookCharge, 90);
                } else {
                    self.enter_state(MobState::RookPawLoop, ROOK_PAW_TIMEOUT_TICKS);
                }
            }
            SpeciesId::Bishop | SpeciesId::BishopNightmare => {
                self.atk_cd = sp.attack_period;
                self.atk_mode = AttackMode::BishopCast;
                self.bishop_reticle_id = 0;
                self.bishop_locked_x = player.x;
                self.bishop_locked_z = player.z;
                self.enter_state(MobState::Windup, BISHOP_CAST_TICKS);
            }
            SpeciesId::SpiderWarrior | SpeciesId::SpiderDropper => {
                self.atk_cd = self.atk_period;
                if d <= 3.0 {
                    // Raw `<= 3.0u`: stationary melee `atk` 43f (F25)
                    self.atk_mode = AttackMode::Melee;
                    self.enter_state(MobState::Attack, 43);
                } else {
                    // `> 3.0u`: leap `warrior_atk` 29f (20 u/s F8..20, F19 impact) -> taunt 31f
                    self.atk_mode = AttackMode::WarriorLeap;
                    self.enter_state(MobState::Attack, 29);
                }
            }
            SpeciesId::SpiderSpitter => {
                if d <= 2.0 {
                    // Raw `<= 2.0u`: melee `atk` 43f (F25) — starts 5..7s cooldown
                    self.atk_cd = self.atk_period;
                    self.atk_mode = AttackMode::Melee;
                    self.enter_state(MobState::Attack, 43);
                } else {
                    // Ranged `spit` 33f (F21 launch) -> `taunt` 31f = 64f. DOES NOT CALL StartAttack()!
                    self.atk_mode = AttackMode::SpitterSpit;
                    self.enter_state(MobState::Attack, 33);
                }
            }
            SpeciesId::MonkeyNormal => {
                if d <= 3.162 {
                    self.atk_cd = sp.attack_period;
                    self.atk_mode = AttackMode::Melee;
                    self.enter_state(MobState::Attack, 34);
                } else if self.poop_ammo > 0 {
                    // `throw` 29f (F14 launch). DOES NOT CALL StartAttack()!
                    self.atk_mode = AttackMode::MonkeyThrow;
                    self.enter_state(MobState::Attack, 29);
                }
            }
            SpeciesId::Werepig => {
                self.atk_cd = sp.attack_period;
                self.atk_mode = AttackMode::Melee;
                // `were_atk_pre` 15f -> `were_atk` 7f + `were_atk_pst` 10f = 32f (impact F16!)
                self.enter_state(MobState::Windup, 15);
            }
            SpeciesId::Frankenpig => {
                self.atk_cd = sp.attack_period;
                self.atk_mode = AttackMode::Melee;
                // Skips 4f of `were_atk_pre`: 11f windup -> 17f atk+pst = 28f (impact F12!)
                self.enter_state(MobState::Windup, 11);
            }
            SpeciesId::Tallbird => {
                self.atk_cd = sp.attack_period;
                self.atk_mode = AttackMode::Melee;
                // `atk_pre` 10f + `atk` 21f = 31f (impact F12, drop tags F14!)
                self.enter_state(MobState::Windup, 10);
            }
            SpeciesId::Beefalo => {
                self.atk_cd = sp.attack_period;
                self.atk_mode = AttackMode::Melee;
                // `atk_pre` 5f + `atk` 21f = 26f (impact F15!)
                self.enter_state(MobState::Windup, 5);
            }
            SpeciesId::Hound | SpeciesId::Firehound | SpeciesId::Icehound => {
                self.atk_cd = sp.attack_period;
                self.atk_mode = AttackMode::Melee;
                // `atk_pre` 14f + `atk` 9f = 23f (impact F16!)
                self.enter_state(MobState::Windup, 14);
            }
            SpeciesId::Frog => {
                self.atk_cd = sp.attack_period;
                self.atk_mode = AttackMode::Melee;
                // `atk_pre` 17f + `atk` 28f = 45f (impact F25!)
                self.enter_state(MobState::Windup, 17);
            }
            SpeciesId::CrawlingHorror | SpeciesId::CrawlingNightmare => {
                self.atk_cd = sp.attack_period;
                self.atk_mode = AttackMode::Melee;
                // `atk_pre` 9f + `atk` 17f = 26f (impact F16!)
                self.enter_state(MobState::Windup, 9);
            }
            SpeciesId::Terrorbeak | SpeciesId::Nightmarebeak => {
                self.atk_cd = sp.attack_period;
                self.atk_mode = AttackMode::Melee;
                // `atk_pre` 6f + `atk` 16f = 22f (impact F16!)
                self.enter_state(MobState::Windup, 6);
            }
            SpeciesId::RuinsNightmare => {
                self.atk_cd = sp.attack_period;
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
                self.atk_cd = sp.attack_period;
                self.atk_mode = AttackMode::Melee;
                // Emerged `attack` 64f (`{attack, nohit}`, F25 impact, 39f punish!)
                self.enter_state(MobState::Attack, 64);
            }
            _ => {
                let _ = hazards;
                self.atk_cd = self.atk_period;
                self.atk_mode = AttackMode::Melee;
                let dur = match self.species {
                    SpeciesId::Spider | SpeciesId::SpiderHider => 43,
                    SpeciesId::Pigman | SpeciesId::Merm => 32,
                    SpeciesId::Bunnyman | SpeciesId::BunnymanBeardlord => 34,
                    SpeciesId::Bee | SpeciesId::Killerbee => 27,
                    SpeciesId::Slurtle | SpeciesId::Snurtle => 25,
                    SpeciesId::MonkeyNightmare => 34,
                    SpeciesId::Knight | SpeciesId::KnightNightmare => 30,
                    SpeciesId::Bat => 21,
                    SpeciesId::Slurper => 37,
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
        // Bishop tracking reticle (`bishop_targeting_fx` spawned F6, tracks with decaying gain, detonates F31!)
        if matches!(self.species, SpeciesId::Bishop | SpeciesId::BishopNightmare) {
            if self.state_ticks == BISHOP_RETICLE_SPAWN_TICK {
                let rem = BISHOP_CAST_TICKS.saturating_sub(BISHOP_RETICLE_SPAWN_TICK) + 1;
                let rid = hazards.spawn_bishop_reticle(
                    self.id,
                    self.x,
                    self.z,
                    player.x,
                    player.z,
                    rem,
                );
                self.bishop_reticle_id = rid;
            }
            // Update reticle tracking (`trackingspeed = 0.50 -> 0.02`, `-0.02/tick`, abort if angle >= 90°)
            if let Some(ret) = hazards
                .bishop_reticles
                .iter_mut()
                .find(|r| r.id == self.bishop_reticle_id && r.alive)
            {
                if ret.tracking_speed > 0.02 && !player.dead {
                    let cur_ang = (ret.z - self.z).atan2(ret.x - self.x);
                    let tgt_ang = (player.z - self.z).atan2(player.x - self.x);
                    if angle_diff_abs(cur_ang, tgt_ang) < std::f32::consts::FRAC_PI_2 {
                        let dx = player.x - self.x;
                        let dz = player.z - self.z;
                        let d = dx.hypot(dz);
                        let cd = d.clamp(3.0, 12.0);
                        let (goal_x, goal_z) = if d > 1e-4 {
                            (self.x + (dx / d) * cd, self.z + (dz / d) * cd)
                        } else {
                            (ret.x, ret.z)
                        };
                        let alpha = ret.tracking_speed.clamp(0.0, 1.0);
                        ret.x += (goal_x - ret.x) * alpha;
                        ret.z += (goal_z - ret.z) * alpha;
                    }
                    ret.tracking_speed = (ret.tracking_speed - 0.02).max(0.02);
                }
                self.bishop_locked_x = ret.x;
                self.bishop_locked_z = ret.z;
            }
            if self.state_ticks >= BISHOP_CAST_TICKS {
                self.enter_state(MobState::AttackRecover, 19); // `atk2_pst` 19f (F1 blast!)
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
                SpeciesId::Werepig => 17,     // `were_atk` 7f + `were_atk_pst` 10f
                SpeciesId::Frankenpig => 17,  // `were_atk` 7f + `halloween_atk_pst` 10f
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

    fn tick_attack(
        &mut self,
        _my_idx: usize,
        player: &mut Player,
        arena: &ArenaState,
        hazards: &mut HazardWorld,
        rng: &mut Rng,
        events: &mut MobTickEvents,
    ) {
        let sp = self.species.spec();

        // Special lunge velocities during Attack state!
        match self.atk_mode {
            AttackMode::WarriorLeap => {
                if (8..=20).contains(&self.state_ticks) {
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
                    hazards.spawn_spitter_spit(self.id, self.x, self.z, player.x, player.z);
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
                }
                if self.state_ticks >= self.state_dur_ticks {
                    self.enter_state(MobState::Idle, 0);
                }
                return;
            }
            _ => {
                // Werepig & Frankenpig burst lunge `8 -> 4 -> 2 -> 1 -> 0.5`!
                if matches!(self.species, SpeciesId::Werepig | SpeciesId::Frankenpig) {
                    let spd = match self.state_ticks {
                        1 => 8.0,
                        2 => 4.0,
                        3 => 2.0,
                        4 => 1.0,
                        5 => 0.5,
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
                    // Bat swoop: F0..4 1.5, F5..9 6.0, F10 2.0, F11 1.0, F12 0.5
                    let spd = match self.state_ticks {
                        0..=4 => 1.5,
                        5..=9 => 6.0,
                        10 => 2.0,
                        11 => 1.0,
                        12 => 0.5,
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
                    // Slurper F20..30 `20 u/s` roll!
                    if (20..=30).contains(&self.state_ticks) {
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
                _ => 15,
            },
        };

        if self.state_ticks == impact_tick && !self.atk_hit_done {
            self.atk_hit_done = true;
            // `ChaseAndAttack` resets `chase_timer = 0` on BOTH `onattackother` AND `onmissother`!
            // (The exact engine law behind Beefalo herd splitting!)
            self.chase_timer = 0.0;

            let dp = dist(self.x, self.z, player.x, player.z);
            let max_hit_dist = if self.species == SpeciesId::Slurper {
                2.0 // Raw `<= 2.0u` without target phys_r!
            } else {
                sp.hit_range + WILSON_PHYSICS_RADIUS
            };
            let arc_ok = if sp.hit_arc_deg < 359.0 {
                let ang_to_p = (player.z - self.z).atan2(player.x - self.x);
                angle_diff_abs(self.rot_rad, ang_to_p) <= (sp.hit_arc_deg * 0.5).to_radians()
            } else {
                true
            };
            if !player.dead && dp <= max_hit_dist && arc_ok {
                player.apply_damage(sp.damage, false, false);
                if self.species == SpeciesId::Frog {
                    events.frog_steal_pos = Some((self.x, self.z));
                }
                if self.species == SpeciesId::Bat {
                    // Bat flock drops target after landing a hit
                    self.team_attack_cd = 3.0;
                }
            }
            // Slurper unconditionally chains into `headslurp` at F30 if player can wear hats!
            if self.species == SpeciesId::Slurper && !player.dead && !player.slurper_on_head {
                self.face_point(player.x, player.z);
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
                    SpeciesId::Werepig => {
                        if self.target == MobTarget::None && rng.chance(0.30) {
                            self.enter_state(MobState::Taunt, 82);
                        } else {
                            self.enter_state(MobState::Idle, 0);
                        }
                    }
                    _ => self.enter_state(MobState::Idle, 0),
                },
            }
        }
    }

    fn tick_underground(&mut self, player: &Player, arena: &ArenaState, hazards: &mut HazardWorld, rng: &mut Rng) {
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

        // Depthworm (`worm`) underground chase (`4.0 u/s` continuous, `"invisible"`, emerges into `attack` 64f!)
        let d = dist(self.x, self.z, player.x, player.z);
        if self.target == MobTarget::Player && !player.dead {
            self.chase_timer += DT;
            if self.atk_cd <= 0.0 && d <= 3.0 + WILSON_PHYSICS_RADIUS {
                self.start_attack(player, hazards);
                return;
            }
            if d > self.phys_radius() + WILSON_PHYSICS_RADIUS {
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
            self.state = MobState::BurrowIdle;
        }
    }

    fn tick_brain_locomote(
        &mut self,
        player: &Player,
        arena: &ArenaState,
        hazards: &mut HazardWorld,
        bat_flock_size: usize,
        rng: &mut Rng,
    ) {
        let sp = self.species.spec();
        let d = dist(self.x, self.z, player.x, player.z);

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
                self.move_away_from(player.x, player.z, sp.walk_speed, arena);
            } else {
                self.butterfly_wants_move = false;
                self.butterfly_hover_ticks = 44;
                self.enter_state(MobState::Idle, 0);
            }
            return;
        }

        if self.species == SpeciesId::Snurtle {
            if d < 14.0 {
                let spd = self.stutter_speed(sp.walk_speed, true);
                self.move_away_from(player.x, player.z, spd, arena);
            } else {
                self.state = MobState::Idle;
            }
            return;
        }

        if self.species == SpeciesId::Mole {
            // Aboveground mole returns underground after hit/stun
            self.enter_state(MobState::BurrowIdle, 0);
            return;
        }

        if self.target != MobTarget::Player || player.dead {
            self.state = MobState::Idle;
            self.franken_walk_secs = 0.0;
            self.franken_run_speed = 0.8;
            return;
        }

        // Chase timeout check (`beefalo`: EXACT `6.0 s`, reset on hit & miss!)
        self.chase_timer += DT;
        let max_chase_time = match self.species {
            SpeciesId::Beefalo => BEEFALO_CHASE_TIME,
            SpeciesId::Spider
            | SpeciesId::SpiderWarrior
            | SpeciesId::SpiderHider
            | SpeciesId::SpiderSpitter
            | SpeciesId::SpiderDropper
            | SpeciesId::Frog
            | SpeciesId::Bee => 8.0,
            SpeciesId::Tallbird => 20.0,
            SpeciesId::Werepig
            | SpeciesId::Bunnyman
            | SpeciesId::BunnymanBeardlord
            | SpeciesId::Merm
            | SpeciesId::Killerbee
            | SpeciesId::Knight
            | SpeciesId::KnightNightmare => 10.0,
            SpeciesId::Frankenpig => 30.0,
            SpeciesId::Hound | SpeciesId::Firehound | SpeciesId::Icehound => 100.0,
            _ => 60.0,
        };
        if self.chase_timer >= max_chase_time {
            self.target = MobTarget::None;
            self.chase_timer = 0.0;
            self.state = MobState::Idle;
            return;
        }

        // Bunnyman `< 33.3%` HP flee until `30u`!
        if self.species.is_bunnyman() && (self.hp / self.max_hp) < BUNNYMAN_FLEE_HP_FRAC {
            if d < 30.0 {
                let spd = self.stutter_speed(sp.run_speed, false);
                self.move_away_from(player.x, player.z, spd, arena);
            } else {
                self.state = MobState::Idle;
            }
            return;
        }

        // Cooldown kite / RunAway species (`knight`, `rook`, `merm`, `bee`, `killerbee`, `monkey_normal`)
        if self.atk_cd > 0.0 {
            let kite_bounds: Option<(f32, f32, bool)> = match self.species {
                SpeciesId::Knight | SpeciesId::KnightNightmare => Some((5.0, 8.0, true)),
                SpeciesId::Rook | SpeciesId::RookNightmare => Some((5.0, 8.0, true)),
                SpeciesId::Merm => Some((5.0, 8.0, false)),
                SpeciesId::Bee => Some((6.0, 10.0, true)),
                SpeciesId::Killerbee => Some((3.0, 6.0, true)),
                _ => None,
            };
            if let Some((min_d, max_d, use_walk)) = kite_bounds {
                if d < max_d && (d < min_d || matches!(self.state, MobState::Walk | MobState::Run)) {
                    let raw_spd = if use_walk { sp.walk_speed } else { sp.run_speed };
                    let spd = self.stutter_speed(raw_spd, use_walk);
                    self.move_away_from(player.x, player.z, spd, arena);
                    return;
                }
            }
        }

        // Ordinary monkey RunAway (`7..15u`) when player gets close
        if self.species == SpeciesId::MonkeyNormal && d < 7.0 && self.poop_ammo > 0 {
            self.move_away_from(player.x, player.z, sp.walk_speed, arena);
            return;
        }

        // Bat `TeamLeader` `5u` orbit when `>= 3` bats!
        if self.species == SpeciesId::Bat && bat_flock_size >= 3 {
            if self.team_attack_cd > 0.0 {
                self.team_attack_cd -= DT;
                self.team_orbit_ang = (self.team_orbit_ang + 1.2 * DT) % std::f32::consts::TAU;
                let gx = player.x + self.team_orbit_ang.cos() * 5.0;
                let gz = player.z + self.team_orbit_ang.sin() * 5.0;
                self.move_toward(gx, gz, sp.walk_speed, arena, true);
                return;
            }
        }

        // Attack trigger check!
        if self.atk_cd <= 0.0 && self.in_attack_trigger_range(d) {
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

        // Standard pursuit toward contact (`self_r + target_r`)
        let stop_d = self.phys_radius() + WILSON_PHYSICS_RADIUS;
        if d > stop_d {
            let use_walk = matches!(
                self.species,
                SpeciesId::Bishop | SpeciesId::BishopNightmare | SpeciesId::Knight | SpeciesId::KnightNightmare | SpeciesId::Rook | SpeciesId::RookNightmare | SpeciesId::Slurtle | SpeciesId::Tallbird
            );
            let raw_spd = if use_walk { sp.walk_speed } else { sp.run_speed };
            let mut spd = self.stutter_speed(raw_spd, use_walk);
            // Web slow applies ONLY to mobs with `triggerscreep = true`!
            if !self.species.ignores_web_creep() && arena.is_on_web(self.x, self.z) {
                spd *= WILSON_WEB_MULT;
            }
            self.move_toward(player.x, player.z, spd, arena, self.species.is_ghost_physics());
            self.state = if use_walk { MobState::Walk } else { MobState::Run };
        } else {
            self.state = MobState::Idle;
        }
        let _ = rng;
    }

    /// Exact Build `768999` frame-gated stutter-step locomotion speeds!
    fn stutter_speed(&mut self, raw_speed: f32, is_walk: bool) -> f32 {
        match self.species {
            // All 6 Clockworks: active F7..18 of `20f` `walk_loop` -> `3.00 u/s` effective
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
            // Bunnyman: walk F4..12/15 (`1.60 u/s`), run F4..8/10 (`2.40 u/s`)
            SpeciesId::Bunnyman | SpeciesId::BunnymanBeardlord => {
                if is_walk {
                    let f = self.walk_cycle_tick % 15;
                    self.walk_cycle_tick += 1;
                    if (4..12).contains(&f) { raw_speed } else { 0.0 }
                } else {
                    let f = self.walk_cycle_tick % 10;
                    self.walk_cycle_tick += 1;
                    if (4..8).contains(&f) { raw_speed } else { 0.0 }
                }
            }
            // Slurtle / Snurtle: active F13..21 of `21f` (`1.14` / `1.52 u/s`)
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

    fn move_away_from(&mut self, fx: f32, fz: f32, speed: f32, arena: &ArenaState) {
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
        self.state = MobState::Run;
    }
}

/// Apply `ShareTarget` from an aggroed/hit mob to same-faction allies within `radius` (capped at `max_allies`).
pub fn apply_share_target(mobs: &mut [Mob], src_idx: usize, radius: f32, max_allies: usize) {
    if src_idx >= mobs.len() {
        return;
    }
    let sx = mobs[src_idx].x;
    let sz = mobs[src_idx].z;
    let src_sp = mobs[src_idx].species;
    let r2 = radius * radius;
    let mut shared = 0usize;
    for (i, m) in mobs.iter_mut().enumerate() {
        if i == src_idx || !m.alive() || m.target == MobTarget::Player || m.is_sleeping_tag {
            continue;
        }
        let same_faction = (src_sp.is_spider() && m.species.is_spider())
            || (src_sp.is_hound() && m.species.is_hound())
            || (src_sp.is_chess() && m.species.is_chess())
            || (src_sp.is_bunnyman() && m.species.is_bunnyman() && (m.hp / m.max_hp) >= BUNNYMAN_FLEE_HP_FRAC)
            || (src_sp.is_monkey() && m.species.is_monkey())
            || (src_sp.is_shadow() && m.species.is_shadow())
            || (matches!(src_sp, SpeciesId::Bee | SpeciesId::Killerbee)
                && matches!(m.species, SpeciesId::Bee | SpeciesId::Killerbee))
            || (matches!(src_sp, SpeciesId::Slurtle | SpeciesId::Snurtle)
                && m.species == SpeciesId::Slurtle)
            || src_sp == m.species;
        if same_faction && dist_sq(sx, sz, m.x, m.z) <= r2 {
            m.target = MobTarget::Player;
            m.chase_timer = 0.0;
            shared += 1;
            if shared >= max_allies {
                break;
            }
        }
    }
}
