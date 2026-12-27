//! Zero-dependency C-ABI (`cdylib`) vectorized arena interface for Python / PyTorch training,
//! Behavior Runner telemetry, replay export (`SimReplay`), and scripted baseline benchmarking.
//!
//! Safety & isolation invariants:
//! - Actor observations (`OBS_DIM = 196`) are strictly client-visible (never read hidden server state).
//! - Optional `critic_extra` (`CRITIC_EXTRA_DIM = 16`) is strictly for training-time CTDE value critics.
//! - Persistent worker threads operate over strictly disjoint index ranges `[start..end]` and synchronize
//!   via lockstep barriers before returning to the caller, producing bit-identical results regardless of
//!   thread count (`num_threads = 1` vs `num_threads = N`).

use std::mem::align_of;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::slice;
use std::str;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use crate::baseline::ScriptedBaseline;
use crate::config::*;
use crate::guardian::{AgState, AgTarget};
use crate::latency::{PolicyAction, VerbAction};
use crate::replay::SimReplay;
use crate::{ArenaEnv, Outcome};

pub const FFI_ABI_VERSION: u32 = 3;
pub const CRITIC_EXTRA_DIM: usize = 16;

/// Flat C-compatible simulation configuration.
/// Negative float/signed values (`< 0`), `max_ticks == 0`, or `ticks_per_step == 0` fall back to preset defaults.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CSimConfig {
    pub randomize: u8,
    pub spawn_ruins_nightmare: u8,
    pub torch_skill: u8,
    pub spawn_spiders: u8,
    pub require_chest_open: u8,
    pub auto_reset: u8,
    pub ticks_per_step: u8,
    pub spawn_idle_wakeup: u8,
    pub max_ticks: u32,
    pub pillar_jitter: f32,
    pub rtt_mean_ms: f32,
    pub rtt_jitter_ms: f32,
    pub rtt_min_ms: f32,
    pub rtt_max_ms: f32,
    pub dense_reward_scale: f32,
    pub start_hambat_freshness: f32,
    pub start_bluecaps: i32,
    pub diverse_loadouts: u8,
    pub loadout_preset: u8,
    pub _pad0: u8,
    pub _pad1: u8,
}

impl Default for CSimConfig {
    fn default() -> Self {
        Self {
            randomize: 0,
            spawn_ruins_nightmare: 0,
            torch_skill: 1,
            spawn_spiders: 1,
            require_chest_open: 1,
            auto_reset: 1,
            ticks_per_step: 0,
            spawn_idle_wakeup: 0,
            max_ticks: 0,
            pillar_jitter: -1.0,
            rtt_mean_ms: -1.0,
            rtt_jitter_ms: -1.0,
            rtt_min_ms: -1.0,
            rtt_max_ms: -1.0,
            dense_reward_scale: 1.0,
            start_hambat_freshness: -1.0,
            start_bluecaps: -1,
            diverse_loadouts: 0,
            loadout_preset: 0,
            _pad0: 0,
            _pad1: 0,
        }
    }
}

impl CSimConfig {
    pub fn to_sim_config(&self) -> Result<SimConfig, &'static str> {
        let mut cfg = if self.randomize != 0 {
            SimConfig::randomized_training()
        } else {
            SimConfig::default()
        };
        cfg.spawn_ruins_nightmare = self.spawn_ruins_nightmare != 0;
        cfg.torch_skill = self.torch_skill != 0;
        cfg.spawn_spiders = self.spawn_spiders != 0;
        cfg.require_chest_open = self.require_chest_open != 0;
        cfg.spawn_idle_wakeup = self.spawn_idle_wakeup != 0;
        if self.ticks_per_step == 0 {
            cfg.ticks_per_step = TICKS_PER_ACTION;
        } else if (1..=6).contains(&self.ticks_per_step) {
            cfg.ticks_per_step = self.ticks_per_step as u32;
        } else {
            return Err("invalid ticks_per_step (must be 0 or 1..=6)");
        }
        if !self.start_hambat_freshness.is_finite() {
            return Err("invalid start_hambat_freshness");
        }
        if self.start_hambat_freshness >= 0.0 {
            if self.start_hambat_freshness < 0.01 || self.start_hambat_freshness > 1.0 {
                return Err("start_hambat_freshness must be < 0 or in [0.01, 1.0]");
            }
            cfg.start_hambat_freshness = self.start_hambat_freshness;
        } else {
            cfg.start_hambat_freshness = -1.0;
        }
        if self.start_bluecaps > 64 {
            return Err("start_bluecaps out of range (must be <= 64)");
        }
        cfg.start_bluecaps = if self.start_bluecaps >= 0 {
            self.start_bluecaps
        } else {
            -1
        };
        if self.loadout_preset > 5 {
            return Err("invalid loadout_preset (must be 0..=5)");
        }
        cfg.diverse_loadouts = self.diverse_loadouts != 0;
        cfg.loadout_preset = self.loadout_preset;
        if self.max_ticks > 0 {
            cfg.max_ticks = self.max_ticks;
        }
        if !self.pillar_jitter.is_finite() || self.pillar_jitter > 10.0 {
            return Err("invalid pillar_jitter");
        }
        if self.pillar_jitter >= 0.0 {
            cfg.pillar_jitter = self.pillar_jitter;
        }
        for (val, dst) in [
            (self.rtt_mean_ms, &mut cfg.latency.mean_ms),
            (self.rtt_jitter_ms, &mut cfg.latency.jitter_ms),
            (self.rtt_min_ms, &mut cfg.latency.min_ms),
            (self.rtt_max_ms, &mut cfg.latency.max_ms),
        ] {
            if !val.is_finite() || val > 2000.0 {
                return Err("invalid latency parameter");
            }
            if val >= 0.0 {
                *dst = val;
            }
        }
        if self.rtt_mean_ms >= 0.0
            && self.rtt_jitter_ms == 0.0
            && self.rtt_min_ms < 0.0
            && self.rtt_max_ms < 0.0
        {
            cfg.latency.min_ms = self.rtt_mean_ms;
            cfg.latency.max_ms = self.rtt_mean_ms;
        }
        if cfg.latency.min_ms > cfg.latency.max_ms {
            return Err("rtt_min_ms > rtt_max_ms");
        }
        if !self.dense_reward_scale.is_finite()
            || self.dense_reward_scale < 0.0
            || self.dense_reward_scale > 10.0
        {
            return Err("invalid dense_reward_scale");
        }
        Ok(cfg)
    }
}

/// Per-episode Behavior Runner forensics struct populated on terminal transitions
/// (or on demand via `dst_vec_env_get_stats`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CEpisodeStats {
    pub finished: u8,
    pub outcome: u8, // 0=Ongoing, 1=AgKilled, 2=ChestOpened, 3=WilsonDied, 4=Timeout
    pub entered_phase2: u8,
    pub spiders_enabled: u8,
    pub sim_secs: f32,
    pub episode_return: f32,
    pub ag_damage: f32,
    pub ag_hp_end: f32,
    pub wilson_hp_end: f32,
    pub wilson_san_end: f32,
    pub lantern_pct_end: f32,
    pub ag_hits_landed: u32,
    pub column_stuns: u32,
    pub leap_stuns: u32,
    pub shadow_kills: u32,
    pub spider_kills: u32,
    pub ag_hits_taken: u32,
    pub shadow_hits_taken: u32,
    pub spider_hits_taken: u32,
    pub cavein_hits_taken: u32,
    pub tentacle_hits_taken: u32,
    pub charlie_hits: u32,
    pub verbs_issued: u32,
    pub verbs_ok: u32,
    pub takeovers: u32,
    pub hats_left: u32,
    pub bulbs_left: u32,
    pub torches_left: u32,
    pub glows_left: u32,
    pub blues_left: u32,
    pub grass_left: u32,
    pub twigs_left: u32,
    pub skins_left: u32,
    pub charges_started: u32,
    pub _pad_stats: u32,
    pub seed: u64,
}

#[inline]
fn outcome_to_u8(o: Outcome) -> u8 {
    match o {
        Outcome::Ongoing => 0,
        Outcome::AgKilled => 1,
        Outcome::ChestOpened => 2,
        Outcome::WilsonDied => 3,
        Outcome::Timeout => 4,
    }
}

#[inline]
fn snapshot_stats(env: &ArenaEnv, episode_return: f32, finished: bool) -> CEpisodeStats {
    CEpisodeStats {
        finished: finished as u8,
        outcome: outcome_to_u8(env.outcome),
        entered_phase2: env.ag.phase2 as u8,
        spiders_enabled: env.arena.dropper_web.active as u8,
        sim_secs: env.sim_time(),
        episode_return,
        ag_damage: env.ag.total_damage_taken,
        ag_hp_end: env.ag.hp,
        wilson_hp_end: env.player.hp,
        wilson_san_end: env.player.sanity,
        lantern_pct_end: env.player.lantern_pct(),
        ag_hits_landed: env.ag_hits_landed,
        column_stuns: env.ag.column_stuns,
        leap_stuns: env.ag.leap_stuns,
        shadow_kills: env.shadow_kills,
        spider_kills: env.spider_kills,
        ag_hits_taken: env.ag_hits_taken,
        shadow_hits_taken: env.shadow_hits_taken,
        spider_hits_taken: env.spider_hits_taken,
        cavein_hits_taken: env.cavein_hits_taken,
        tentacle_hits_taken: env.tentacle_hits_taken,
        charlie_hits: env.player.charlie_hits,
        verbs_issued: env.total_verbs_issued,
        verbs_ok: env.total_verbs_ok,
        takeovers: env.takeovers,
        hats_left: env.player.total_hats(),
        bulbs_left: env.player.bulb_cnt,
        torches_left: env.player.torch_cnt(),
        glows_left: env.player.glow_cnt,
        blues_left: env.player.blue_cnt,
        grass_left: env.player.grass_cnt,
        twigs_left: env.player.twigs_cnt,
        skins_left: env.player.skin_cnt,
        charges_started: env.ag.charges_started,
        _pad_stats: 0,
        seed: env.seed,
    }
}

/// Fill the 16-float CTDE training-only privileged critic state vector.
/// NEVER exposed to the actor network.
#[inline]
pub fn fill_critic_extra(env: &ArenaEnv, out: &mut [f32; CRITIC_EXTRA_DIM]) {
    let stun_rem = if env.ag.state.is_stunned() {
        let rem_ticks = env.ag.stun_target_ticks.saturating_sub(env.ag.stun_total_ticks);
        ((rem_ticks as f32) * DT / 8.0).clamp(0.0, 1.5)
    } else {
        0.0
    };
    out[0] = (env.ag.hp / AG_MAX_HP).clamp(0.0, 1.0);
    out[1] = if env.ag.state == AgState::Dead { 1.0 } else { 0.0 };
    out[2] = (env.ag.burn_rem / AG_BURN_SECS).clamp(0.0, 1.0);
    out[3] = (env.ag.atk_cd / AG_MELEE_COOLDOWN_SECS).clamp(0.0, 1.5);
    out[4] = (env.ag.leap_cd / AG_LEAP_COOLDOWN_SECS).clamp(0.0, 1.5);
    out[5] = stun_rem;
    out[6] = if matches!(env.ag.target, AgTarget::Spider(_)) { 1.0 } else { 0.0 };
    out[7] = if env.ag.ring2_active { 1.0 } else { 0.0 };
    out[8] = (env.player.dark_timer / CHARLIE_FIRST_MAX_SECS).clamp(0.0, 1.5);
    out[9] = (env.player.charlie_target / CHARLIE_REPEAT_MAX_SECS).clamp(0.0, 1.5);
    out[10] = (env.latency.episode_mean_ms() / 260.0).clamp(0.0, 2.0);
    out[11] = ((env.tick as f32) / (env.config.max_ticks.max(1) as f32)).clamp(0.0, 1.0);
    out[12] = if env.chest_spawn_tick.is_some() { 1.0 } else { 0.0 };
    out[13] = ((env.shadow_target_pop as f32) / 2.0).clamp(0.0, 1.5);
    out[14] = ((env.spiders.len() as f32) / (MAX_SPIDERS as f32)).clamp(0.0, 1.0);
    out[15] = ((env.arena.dropper_web.children_inside as f32) / (DROPPERWEB_MAX_CHILDREN as f32))
        .clamp(0.0, 1.0);
}

#[inline]
fn next_auto_seed(cur: u64) -> u64 {
    // SplitMix64 golden-ratio Weyl step guarantees disjoint deterministic per-env seed streams.
    cur.wrapping_add(0x9e37_79b9_7f4a_7c15)
}

#[inline]
fn write_mask(env: &ArenaEnv, move_out: &mut [u8], verb_out: &mut [u8]) {
    let m = env.action_mask();
    for (dst, &ok) in move_out.iter_mut().zip(m.move_ok.iter()) {
        *dst = ok as u8;
    }
    for (dst, &ok) in verb_out.iter_mut().zip(m.verb_ok.iter()) {
        *dst = ok as u8;
    }
}

struct EnvSlot {
    env: ArenaEnv,
    next_seed: u64,
    ep_return: f32,
}

impl EnvSlot {
    fn reset_with_seed(&mut self, seed: u64) {
        self.env.reset(seed);
        self.next_seed = next_auto_seed(seed);
        self.ep_return = 0.0;
    }

    #[allow(clippy::too_many_arguments)]
    fn step_one(
        &mut self,
        move_dir: u8,
        verb: u8,
        auto_reset: bool,
        dense_reward_scale: f32,
        obs_dst: &mut [f32; OBS_DIM],
        critic_dst: Option<&mut [f32; CRITIC_EXTRA_DIM]>,
        move_mask_dst: &mut [u8],
        verb_mask_dst: &mut [u8],
        stats_dst: Option<&mut CEpisodeStats>,
    ) -> (f32, u8, u8) {
        let prev_dmg_paid = self.env.reward_damage_paid;
        let prev_sh_kills = self.env.shadow_kills;

        let act = PolicyAction::new(move_dir, VerbAction::from_u8(verb));
        let res = self.env.step(act);

        let reward = if (dense_reward_scale - 1.0).abs() > 1e-6 {
            let dmg_r = (self.env.reward_damage_paid - prev_dmg_paid).max(0.0);
            let sh_r = 0.05 * ((self.env.shadow_kills.saturating_sub(prev_sh_kills)) as f32);
            let dense = dmg_r + sh_r;
            res.reward + (dense_reward_scale - 1.0) * dense
        } else {
            res.reward
        };
        self.ep_return += reward;

        let done_u8 = res.done as u8;
        let outcome_u8 = outcome_to_u8(res.outcome);
        if let Some(st) = stats_dst {
            if res.done {
                *st = snapshot_stats(&self.env, self.ep_return, true);
            } else {
                st.finished = 0;
            }
        }

        if res.done && auto_reset {
            let seed = self.next_seed;
            self.reset_with_seed(seed);
            self.env.observe_into(obs_dst);
            if let Some(cd) = critic_dst {
                fill_critic_extra(&self.env, cd);
            }
            write_mask(&self.env, move_mask_dst, verb_mask_dst);
        } else {
            *obs_dst = res.obs;
            if let Some(cd) = critic_dst {
                fill_critic_extra(&self.env, cd);
            }
            for (dst, &ok) in move_mask_dst.iter_mut().zip(res.mask.move_ok.iter()) {
                *dst = ok as u8;
            }
            for (dst, &ok) in verb_mask_dst.iter_mut().zip(res.mask.verb_ok.iter()) {
                *dst = ok as u8;
            }
        }
        (reward, done_u8, outcome_u8)
    }
}

// Raw-pointer job payload shared across lockstep barriers for strictly disjoint worker slices.
// Safety invariant: the main thread sets `job` before `start_barrier.wait()`, does NOT touch the
// buffers until `end_barrier.wait()` completes, and each worker `w` accesses ONLY indices in its
// disjoint range `chunks[w]`.
#[derive(Clone, Copy)]
enum BatchJob {
    None,
    Reset {
        slots: *mut EnvSlot,
        seeds: *const u64,
        obs_out: *mut f32,
        critic_out: *mut f32,
        move_mask_out: *mut u8,
        verb_mask_out: *mut u8,
    },
    Step {
        slots: *mut EnvSlot,
        move_in: *const u8,
        verb_in: *const u8,
        obs_out: *mut f32,
        critic_out: *mut f32,
        reward_out: *mut f32,
        done_out: *mut u8,
        outcome_out: *mut u8,
        move_mask_out: *mut u8,
        verb_mask_out: *mut u8,
        stats_out: *mut CEpisodeStats,
        auto_reset: bool,
        dense_reward_scale: f32,
    },
    #[cfg(test)]
    TestPanic {
        panic_index: usize,
    },
}

// SAFETY: BatchJob carries disjoint buffer pointers only while the main thread blocks across
// work_cv -> done_cv. Every worker accesses strictly non-overlapping env indices.
unsafe impl Send for BatchJob {}

struct PoolState {
    generation: u64,
    job: BatchJob,
    expected_workers: usize,
    completed_workers: usize,
    shutdown: bool,
    poisoned: bool,
}

struct PoolShared {
    state: Mutex<PoolState>,
    work_cv: Condvar,
    done_cv: Condvar,
}

struct WorkerPool {
    shared: Arc<PoolShared>,
    handles: Vec<JoinHandle<()>>,
}

impl WorkerPool {
    fn new(ranges: Vec<(usize, usize)>) -> Result<Self, &'static str> {
        Self::new_with_spawner(ranges, |idx, f| {
            thread::Builder::new()
                .name(format!("dst-sim-w{idx}"))
                .spawn(f)
        })
    }

    fn new_with_spawner<S>(ranges: Vec<(usize, usize)>, mut spawner: S) -> Result<Self, &'static str>
    where
        S: FnMut(usize, Box<dyn FnOnce() + Send + 'static>) -> std::io::Result<JoinHandle<()>>,
    {
        let n_workers = ranges.len();
        let shared = Arc::new(PoolShared {
            state: Mutex::new(PoolState {
                generation: 0,
                job: BatchJob::None,
                expected_workers: n_workers,
                completed_workers: 0,
                shutdown: false,
                poisoned: false,
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
        });
        let mut handles = Vec::with_capacity(n_workers);
        for (idx, (start, end)) in ranges.into_iter().enumerate() {
            let sh = Arc::clone(&shared);
            let task: Box<dyn FnOnce() + Send + 'static> = Box::new(move || {
                let mut my_gen = 0u64;
                loop {
                    let job = {
                        let mut st = sh.state.lock().unwrap_or_else(|e| e.into_inner());
                        while !st.shutdown && st.generation == my_gen {
                            st = sh.work_cv.wait(st).unwrap_or_else(|e| e.into_inner());
                        }
                        if st.generation != my_gen {
                            my_gen = st.generation;
                            if st.poisoned {
                                // Another worker panicked in this generation before we woke:
                                // acknowledge completion without touching buffers so dispatch
                                // cannot deadlock, then wait cleanly for Drop shutdown.
                                st.completed_workers += 1;
                                if st.completed_workers >= st.expected_workers {
                                    sh.done_cv.notify_all();
                                }
                                continue;
                            }
                            st.job
                        } else {
                            break;
                        }
                    };
                    // SAFETY: [start..end) is disjoint across workers and caller holds buffers alive
                    // until done_cv signals that every worker completed this generation.
                    let res = catch_unwind(AssertUnwindSafe(|| unsafe {
                        execute_range(job, start, end);
                    }));
                    let mut st = sh.state.lock().unwrap_or_else(|e| e.into_inner());
                    let panicked = res.is_err();
                    if panicked {
                        st.poisoned = true;
                    }
                    st.completed_workers += 1;
                    if st.completed_workers >= st.expected_workers {
                        sh.done_cv.notify_all();
                    }
                    if panicked {
                        break;
                    }
                }
            });
            match spawner(idx, task) {
                Ok(handle) => handles.push(handle),
                Err(_) => {
                    {
                        let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                        st.shutdown = true;
                        shared.work_cv.notify_all();
                    }
                    for h in handles.drain(..) {
                        let _ = h.join();
                    }
                    return Err("failed to spawn worker thread");
                }
            }
        }
        Ok(Self { shared, handles })
    }

    /// Safety: Caller must keep every pointer inside `job` valid and unaliased for the duration of this call.
    unsafe fn dispatch(&self, job: BatchJob) -> Result<(), &'static str> {
        let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.poisoned || st.shutdown {
            return Err("worker pool is poisoned or shut down");
        }
        st.job = job;
        st.completed_workers = 0;
        st.generation = st.generation.wrapping_add(1);
        self.shared.work_cv.notify_all();
        while st.completed_workers < st.expected_workers {
            st = self.shared.done_cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        st.job = BatchJob::None;
        if st.poisoned {
            Err("worker thread panicked during batch execution")
        } else {
            Ok(())
        }
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        {
            let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            st.shutdown = true;
            self.shared.work_cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

unsafe fn execute_range(job: BatchJob, start: usize, end: usize) {
    match job {
        BatchJob::None => {}
        BatchJob::Reset {
            slots,
            seeds,
            obs_out,
            critic_out,
            move_mask_out,
            verb_mask_out,
        } => {
            for i in start..end {
                let slot = &mut *slots.add(i);
                let seed = *seeds.add(i);
                slot.reset_with_seed(seed);
                let obs_slice = &mut *(obs_out.add(i * OBS_DIM) as *mut [f32; OBS_DIM]);
                slot.env.observe_into(obs_slice);
                if !critic_out.is_null() {
                    let c_slice =
                        &mut *(critic_out.add(i * CRITIC_EXTRA_DIM) as *mut [f32; CRITIC_EXTRA_DIM]);
                    fill_critic_extra(&slot.env, c_slice);
                }
                let mm = slice::from_raw_parts_mut(move_mask_out.add(i * MOVE_ACTIONS), MOVE_ACTIONS);
                let vm = slice::from_raw_parts_mut(verb_mask_out.add(i * VERB_ACTIONS), VERB_ACTIONS);
                write_mask(&slot.env, mm, vm);
            }
        }
        BatchJob::Step {
            slots,
            move_in,
            verb_in,
            obs_out,
            critic_out,
            reward_out,
            done_out,
            outcome_out,
            move_mask_out,
            verb_mask_out,
            stats_out,
            auto_reset,
            dense_reward_scale,
        } => {
            for i in start..end {
                let slot = &mut *slots.add(i);
                let mv = *move_in.add(i);
                let vb = *verb_in.add(i);
                let obs_slice = &mut *(obs_out.add(i * OBS_DIM) as *mut [f32; OBS_DIM]);
                let c_opt = if critic_out.is_null() {
                    None
                } else {
                    Some(&mut *(critic_out.add(i * CRITIC_EXTRA_DIM) as *mut [f32; CRITIC_EXTRA_DIM]))
                };
                let mm = slice::from_raw_parts_mut(move_mask_out.add(i * MOVE_ACTIONS), MOVE_ACTIONS);
                let vm = slice::from_raw_parts_mut(verb_mask_out.add(i * VERB_ACTIONS), VERB_ACTIONS);
                let st_opt = if stats_out.is_null() {
                    None
                } else {
                    Some(&mut *stats_out.add(i))
                };
                let (r, d, o) = slot.step_one(
                    mv,
                    vb,
                    auto_reset,
                    dense_reward_scale,
                    obs_slice,
                    c_opt,
                    mm,
                    vm,
                    st_opt,
                );
                *reward_out.add(i) = r;
                *done_out.add(i) = d;
                *outcome_out.add(i) = o;
            }
        }
        #[cfg(test)]
        BatchJob::TestPanic { panic_index } => {
            if panic_index >= start && panic_index < end {
                panic!("injected worker panic at index {panic_index}");
            }
        }
    }
}

pub struct VecEnv {
    slots: Vec<EnvSlot>,
    auto_reset: bool,
    dense_reward_scale: f32,
    pool: Option<WorkerPool>,
}

impl VecEnv {
    pub fn new(num_envs: usize, num_threads: usize, cfg: CSimConfig) -> Result<Self, &'static str> {
        if num_envs == 0 || num_envs > 65_536 {
            return Err("num_envs must be in 1..=65536");
        }
        let sim_cfg = cfg.to_sim_config()?;
        let mut slots = Vec::with_capacity(num_envs);
        for i in 0..num_envs {
            let seed = (i as u64).wrapping_add(1);
            slots.push(EnvSlot {
                env: ArenaEnv::new(sim_cfg.clone(), seed),
                next_seed: next_auto_seed(seed),
                ep_return: 0.0,
            });
        }
        let effective_threads = num_threads.min(num_envs).min(64);
        let pool = if effective_threads > 1 {
            let mut ranges = Vec::with_capacity(effective_threads);
            let base = num_envs / effective_threads;
            let rem = num_envs % effective_threads;
            let mut cur = 0usize;
            for w in 0..effective_threads {
                let len = base + usize::from(w < rem);
                ranges.push((cur, cur + len));
                cur += len;
            }
            Some(WorkerPool::new(ranges)?)
        } else {
            None
        };
        Ok(Self {
            slots,
            auto_reset: cfg.auto_reset != 0,
            dense_reward_scale: cfg.dense_reward_scale,
            pool,
        })
    }

    pub fn num_envs(&self) -> usize {
        self.slots.len()
    }

    pub fn set_dense_reward_scale(&mut self, scale: f32) -> Result<(), &'static str> {
        if !scale.is_finite() || scale < 0.0 {
            return Err("invalid dense_reward_scale");
        }
        self.dense_reward_scale = scale;
        Ok(())
    }

    pub fn env(&self, idx: usize) -> Option<&ArenaEnv> {
        self.slots.get(idx).map(|s| &s.env)
    }

    /// Safety: Buffer pointers must have capacity matching `self.num_envs()` and be non-overlapping.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn reset_raw(
        &mut self,
        seeds: *const u64,
        obs_out: *mut f32,
        critic_out: *mut f32,
        move_mask_out: *mut u8,
        verb_mask_out: *mut u8,
    ) -> Result<(), &'static str> {
        let n = self.slots.len();
        let job = BatchJob::Reset {
            slots: self.slots.as_mut_ptr(),
            seeds,
            obs_out,
            critic_out,
            move_mask_out,
            verb_mask_out,
        };
        if let Some(pool) = &self.pool {
            pool.dispatch(job)
        } else {
            execute_range(job, 0, n);
            Ok(())
        }
    }

    /// Safety: Buffer pointers must have capacity matching `self.num_envs()` and be non-overlapping.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn step_raw(
        &mut self,
        move_in: *const u8,
        verb_in: *const u8,
        obs_out: *mut f32,
        critic_out: *mut f32,
        reward_out: *mut f32,
        done_out: *mut u8,
        outcome_out: *mut u8,
        move_mask_out: *mut u8,
        verb_mask_out: *mut u8,
        stats_out: *mut CEpisodeStats,
    ) -> Result<(), &'static str> {
        let n = self.slots.len();
        let job = BatchJob::Step {
            slots: self.slots.as_mut_ptr(),
            move_in,
            verb_in,
            obs_out,
            critic_out,
            reward_out,
            done_out,
            outcome_out,
            move_mask_out,
            verb_mask_out,
            stats_out,
            auto_reset: self.auto_reset,
            dense_reward_scale: self.dense_reward_scale,
        };
        if let Some(pool) = &self.pool {
            pool.dispatch(job)
        } else {
            execute_range(job, 0, n);
            Ok(())
        }
    }
}

// ---------------------------------------------------------------------------
// Exported C-ABI symbols
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn dst_sim_abi_version() -> u32 {
    FFI_ABI_VERSION
}

#[no_mangle]
pub extern "C" fn dst_sim_obs_dim() -> u32 {
    OBS_DIM as u32
}

#[no_mangle]
pub extern "C" fn dst_sim_critic_extra_dim() -> u32 {
    CRITIC_EXTRA_DIM as u32
}

#[no_mangle]
pub extern "C" fn dst_sim_move_actions() -> u32 {
    MOVE_ACTIONS as u32
}

#[no_mangle]
pub extern "C" fn dst_sim_verb_actions() -> u32 {
    VERB_ACTIONS as u32
}

#[no_mangle]
pub extern "C" fn dst_sim_obs_schema_hash() -> u64 {
    obs_schema_hash()
}

#[no_mangle]
pub extern "C" fn dst_sim_engine_fingerprint() -> u64 {
    engine_fingerprint()
}

#[inline]
fn is_aligned<T>(ptr: *const T) -> bool {
    (ptr as usize) % align_of::<T>() == 0
}

#[no_mangle]
pub unsafe extern "C" fn dst_vec_env_create(
    num_envs: u32,
    num_threads: u32,
    cfg: *const CSimConfig,
) -> *mut VecEnv {
    catch_unwind(AssertUnwindSafe(|| {
        if !cfg.is_null() && !is_aligned(cfg) {
            return std::ptr::null_mut();
        }
        let config = if cfg.is_null() {
            CSimConfig::default()
        } else {
            *cfg
        };
        match VecEnv::new(num_envs as usize, num_threads as usize, config) {
            Ok(ve) => Box::into_raw(Box::new(ve)),
            Err(_) => std::ptr::null_mut(),
        }
    }))
    .unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn dst_vec_env_destroy(handle: *mut VecEnv) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !handle.is_null() {
            drop(Box::from_raw(handle));
        }
    }));
}

#[no_mangle]
pub unsafe extern "C" fn dst_vec_env_set_dense_reward_scale(
    handle: *mut VecEnv,
    scale: f32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() {
            return -1;
        }
        match (*handle).set_dense_reward_scale(scale) {
            Ok(()) => 0,
            Err(_) => -2,
        }
    }))
    .unwrap_or(-99)
}

#[no_mangle]
pub unsafe extern "C" fn dst_vec_env_reset(
    handle: *mut VecEnv,
    seeds: *const u64,
    obs_out: *mut f32,
    critic_out: *mut f32,
    move_mask_out: *mut u8,
    verb_mask_out: *mut u8,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null()
            || seeds.is_null()
            || obs_out.is_null()
            || move_mask_out.is_null()
            || verb_mask_out.is_null()
        {
            return -1;
        }
        if !is_aligned(seeds)
            || !is_aligned(obs_out)
            || (!critic_out.is_null() && !is_aligned(critic_out))
        {
            return -3;
        }
        match (*handle).reset_raw(seeds, obs_out, critic_out, move_mask_out, verb_mask_out) {
            Ok(()) => 0,
            Err(_) => -4,
        }
    }))
    .unwrap_or(-99)
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dst_vec_env_step(
    handle: *mut VecEnv,
    move_in: *const u8,
    verb_in: *const u8,
    obs_out: *mut f32,
    critic_out: *mut f32,
    reward_out: *mut f32,
    done_out: *mut u8,
    outcome_out: *mut u8,
    move_mask_out: *mut u8,
    verb_mask_out: *mut u8,
    stats_out: *mut CEpisodeStats,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null()
            || move_in.is_null()
            || verb_in.is_null()
            || obs_out.is_null()
            || reward_out.is_null()
            || done_out.is_null()
            || outcome_out.is_null()
            || move_mask_out.is_null()
            || verb_mask_out.is_null()
        {
            return -1;
        }
        if !is_aligned(obs_out)
            || !is_aligned(reward_out)
            || (!critic_out.is_null() && !is_aligned(critic_out))
            || (!stats_out.is_null() && !is_aligned(stats_out))
        {
            return -3;
        }
        match (*handle).step_raw(
            move_in,
            verb_in,
            obs_out,
            critic_out,
            reward_out,
            done_out,
            outcome_out,
            move_mask_out,
            verb_mask_out,
            stats_out,
        ) {
            Ok(()) => 0,
            Err(_) => -4,
        }
    }))
    .unwrap_or(-99)
}

#[no_mangle]
pub unsafe extern "C" fn dst_vec_env_get_stats(
    handle: *const VecEnv,
    env_idx: u32,
    out: *mut CEpisodeStats,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() || out.is_null() {
            return -1;
        }
        if !is_aligned(out) {
            return -3;
        }
        let ve = &*handle;
        let Some(slot) = ve.slots.get(env_idx as usize) else {
            return -2;
        };
        *out = snapshot_stats(&slot.env, slot.ep_return, slot.env.done);
        0
    }))
    .unwrap_or(-99)
}

// ---------------------------------------------------------------------------
// Scripted baseline handle (for apples-to-apples Behavior Runner evaluation)
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn dst_baseline_create() -> *mut ScriptedBaseline {
    catch_unwind(|| Box::into_raw(Box::new(ScriptedBaseline::new())))
        .unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn dst_baseline_destroy(bot: *mut ScriptedBaseline) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !bot.is_null() {
            drop(Box::from_raw(bot));
        }
    }));
}

#[no_mangle]
pub unsafe extern "C" fn dst_baseline_reset(bot: *mut ScriptedBaseline) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if bot.is_null() {
            return -1;
        }
        *bot = ScriptedBaseline::new();
        0
    }))
    .unwrap_or(-99)
}

#[no_mangle]
pub unsafe extern "C" fn dst_baseline_act(
    bot: *mut ScriptedBaseline,
    obs: *const f32,
    out_move: *mut u8,
    out_verb: *mut u8,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if bot.is_null() || obs.is_null() || out_move.is_null() || out_verb.is_null() {
            return -1;
        }
        if !is_aligned(obs) {
            return -3;
        }
        let obs_arr = &*(obs as *const [f32; OBS_DIM]);
        let (act, _) = (*bot).act(obs_arr);
        *out_move = act.move_dir;
        *out_verb = act.verb as u8;
        0
    }))
    .unwrap_or(-99)
}

// ---------------------------------------------------------------------------
// Replay export handle (uses exact `SimReplay` verified by `sim/viewer/index.html`)
// ---------------------------------------------------------------------------

unsafe fn utf8_from_raw<'a>(ptr: *const u8, len: usize) -> Option<&'a str> {
    if len == 0 {
        return Some("");
    }
    if ptr.is_null() {
        return None;
    }
    str::from_utf8(slice::from_raw_parts(ptr, len)).ok()
}

#[no_mangle]
pub unsafe extern "C" fn dst_replay_create(
    vec_env: *const VecEnv,
    env_idx: u32,
    label_ptr: *const u8,
    label_len: usize,
) -> *mut SimReplay {
    catch_unwind(AssertUnwindSafe(|| {
        if vec_env.is_null() {
            return std::ptr::null_mut();
        }
        let Some(env) = (*vec_env).env(env_idx as usize) else {
            return std::ptr::null_mut();
        };
        let Some(label) = utf8_from_raw(label_ptr, label_len) else {
            return std::ptr::null_mut();
        };
        Box::into_raw(Box::new(SimReplay::start(label, env)))
    }))
    .unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn dst_replay_destroy(rep: *mut SimReplay) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !rep.is_null() {
            drop(Box::from_raw(rep));
        }
    }));
}

#[no_mangle]
pub unsafe extern "C" fn dst_replay_capture(
    rep: *mut SimReplay,
    vec_env: *const VecEnv,
    env_idx: u32,
    move_dir: u8,
    verb: u8,
    note_ptr: *const u8,
    note_len: usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if rep.is_null() || vec_env.is_null() {
            return -1;
        }
        let Some(env) = (*vec_env).env(env_idx as usize) else {
            return -2;
        };
        let Some(note) = utf8_from_raw(note_ptr, note_len) else {
            return -3;
        };
        (*rep).capture_frame(env, move_dir, VerbAction::from_u8(verb), note);
        0
    }))
    .unwrap_or(-99)
}

#[no_mangle]
pub unsafe extern "C" fn dst_replay_record_event(
    rep: *mut SimReplay,
    vec_env: *const VecEnv,
    env_idx: u32,
    kind_ptr: *const u8,
    kind_len: usize,
    detail_ptr: *const u8,
    detail_len: usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if rep.is_null() || vec_env.is_null() {
            return -1;
        }
        let Some(env) = (*vec_env).env(env_idx as usize) else {
            return -2;
        };
        let Some(kind) = utf8_from_raw(kind_ptr, kind_len) else {
            return -3;
        };
        let Some(detail) = utf8_from_raw(detail_ptr, detail_len) else {
            return -4;
        };
        (*rep).record_event(env.sim_time(), kind, detail);
        0
    }))
    .unwrap_or(-99)
}

#[no_mangle]
pub unsafe extern "C" fn dst_replay_write(
    rep: *mut SimReplay,
    outcome_ptr: *const u8,
    outcome_len: usize,
    path_ptr: *const u8,
    path_len: usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if rep.is_null() {
            return -1;
        }
        let Some(outcome) = utf8_from_raw(outcome_ptr, outcome_len) else {
            return -2;
        };
        let Some(path_str) = utf8_from_raw(path_ptr, path_len) else {
            return -3;
        };
        if path_str.is_empty() {
            return -4;
        }
        (*rep).outcome = outcome.to_string();
        match (*rep).write_to(Path::new(path_str)) {
            Ok(()) => 0,
            Err(_) => -5,
        }
    }))
    .unwrap_or(-99)
}

#[cfg(test)]
mod ffi_pool_tests {
    use super::*;
    use std::io;
    use std::sync::mpsc;
    use std::time::Duration;

    #[test]
    fn worker_pool_startup_failure_cleans_up_partial_threads() {
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let mut spawned = 0usize;
            let res = WorkerPool::new_with_spawner(
                vec![(0, 4), (4, 8), (8, 12), (12, 16)],
                |idx, task| {
                    if idx == 2 {
                        return Err(io::Error::new(io::ErrorKind::WouldBlock, "injected spawn fail"));
                    }
                    spawned += 1;
                    thread::Builder::new().name(format!("test-w{idx}")).spawn(task)
                },
            );
            let _ = tx.send((res.is_err(), spawned));
        });
        let (failed, spawned) = rx
            .recv_timeout(Duration::from_secs(3))
            .expect("partial pool startup cleanup must complete promptly without deadlock");
        assert!(failed, "Pool creation must return Err on spawn failure");
        assert_eq!(spawned, 2);
    }

    #[test]
    fn worker_pool_panic_completes_dispatch_and_poisons_cleanly() {
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let pool = WorkerPool::new(vec![(0, 4), (4, 8), (8, 12), (12, 16)])
                .expect("pool creation");
            let r1 = unsafe { pool.dispatch(BatchJob::TestPanic { panic_index: 5 }) };
            let r2 = unsafe { pool.dispatch(BatchJob::None) };
            drop(pool);
            let _ = tx.send((r1.is_err(), r2.is_err()));
        });
        let (r1_err, r2_err) = rx
            .recv_timeout(Duration::from_secs(3))
            .expect("worker panic must unblock dispatcher and clean up promptly");
        assert!(r1_err, "Dispatch encountering worker panic must return Err");
        assert!(r2_err, "Subsequent dispatch on poisoned pool must return Err");
    }

    #[test]
    fn worker_pool_panic_with_delayed_late_worker_never_deadlocks() {
        // F-008 deterministic interleaving: hold worker 0 before it ever acquires generation 1
        // until worker 1 has already panicked and poisoned the pool, then release worker 0.
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let release_late = Arc::new((Mutex::new(false), Condvar::new()));
            let release_for_w0 = Arc::clone(&release_late);
            let pool = WorkerPool::new_with_spawner(
                vec![(0, 4), (4, 8), (8, 12), (12, 16)],
                |idx, task| {
                    let gate = Arc::clone(&release_for_w0);
                    thread::Builder::new().name(format!("late-w{idx}")).spawn(move || {
                        if idx == 0 {
                            let (lk, cv) = &*gate;
                            let mut go = lk.lock().unwrap();
                            while !*go {
                                go = cv.wait(go).unwrap();
                            }
                        }
                        task();
                    })
                },
            )
            .expect("pool creation");

            let shared_probe = Arc::clone(&pool.shared);
            let release_trigger = Arc::clone(&release_late);
            let releaser = thread::spawn(move || {
                // Spin-wait with tiny sleep until worker 1 has panicked & set poisoned=true.
                loop {
                    {
                        let st = shared_probe.state.lock().unwrap_or_else(|e| e.into_inner());
                        if st.poisoned {
                            break;
                        }
                    }
                    thread::sleep(Duration::from_millis(1));
                }
                let (lk, cv) = &*release_trigger;
                *lk.lock().unwrap() = true;
                cv.notify_all();
            });

            let r1 = unsafe { pool.dispatch(BatchJob::TestPanic { panic_index: 5 }) };
            let r2 = unsafe { pool.dispatch(BatchJob::None) };
            releaser.join().unwrap();
            drop(pool);
            let _ = tx.send((r1.is_err(), r2.is_err()));
        });
        let (r1_err, r2_err) = rx
            .recv_timeout(Duration::from_secs(3))
            .expect("late worker waking after another worker panicked must never deadlock dispatch");
        assert!(r1_err);
        assert!(r2_err);
    }
}
