//! Zero-dependency, zero-copy multi-threaded C-ABI (`cdylib`) vectorized pool for `combat_v1`.
//!
//! Matches `docs/COMBAT_ONTOLOGY.md` §4.5 and `sim/combat_train/env.py` byte-for-byte:
//! - `combat_schema_hash() -> u64`
//! - `combat_engine_fingerprint() -> u64`
//! - `combat_abi_dims(*mut AbiDims)`
//! - `combat_pool_create(cfg_json, cfg_len, arena_bank, bank_len, num_envs, num_threads) -> *mut CombatPool`
//! - `combat_pool_destroy(*mut CombatPool)`
//! - `combat_pool_set_config(*mut CombatPool, cfg_json, cfg_len) -> i32`
//! - `combat_pool_reset(*mut CombatPool, seeds, obs_out, move_mask_out, verb_mask_out) -> i32`
//! - `combat_pool_step(*mut CombatPool, moves_in, verbs_in, obs_out, move_mask_out, verb_mask_out, rew_out, done_out, info_out) -> i32`
//! - `combat_baseline_act(*mut CombatPool, moves_out, verbs_out) -> i32`
//! - `combat_export_replay_json(*mut CombatPool, env_idx, path_ptr, path_len) -> i32`
//!
//! Persistent lockstep worker threads operate over strictly disjoint index ranges `[start..end)`,
//! producing bit-identical outputs regardless of `num_threads` (`1` vs `N`).

use std::mem::align_of;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::slice;
use std::str;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use crate::arena::ArenaBank;
use crate::baseline::ScriptedBaseline;
use crate::config::*;
use crate::latency::{PolicyAction, VerbAction};
use crate::replay::SimReplay;
use crate::scenarios::{
    scenario_def, scenario_shard_mask, SCENARIO_COUNT, SHARD_CAVES, SHARD_SURFACE,
};
use crate::{CombatEnv, StepInfo};

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AbiDims {
    pub obs_dim: u32,
    pub move_actions: u32,
    pub verb_actions: u32,
    pub num_species: u32,
    pub num_hazard_kinds: u32,
    pub num_unified_anims: u32,
}

#[inline]
fn next_auto_seed(cur: u64) -> u64 {
    cur.wrapping_add(0x9e37_79b9_7f4a_7c15)
}

#[inline]
fn write_mask(env: &CombatEnv, move_out: &mut [u8], verb_out: &mut [u8]) {
    let m = env.action_mask();
    for (dst, &ok) in move_out.iter_mut().zip(m.move_ok.iter()) {
        *dst = ok as u8;
    }
    for (dst, &ok) in verb_out.iter_mut().zip(m.verb_ok.iter()) {
        *dst = ok as u8;
    }
}

struct EnvSlot {
    env: CombatEnv,
    next_seed: u64,
    baseline: ScriptedBaseline,
    replay: Option<SimReplay>,
    record_replay: bool,
}

impl EnvSlot {
    fn reset_with_seed(&mut self, seed: u64) {
        self.env.reset(seed);
        self.next_seed = next_auto_seed(seed);
        self.baseline = ScriptedBaseline::with_timing(
            self.env.config.effective_ticks_per_step(),
            self.env.config.latency.mean_ms,
        );
        if self.record_replay {
            let mut rep = SimReplay::start(&format!("seed_{seed}"), &self.env);
            rep.capture_frame(&self.env, PolicyAction::HOLD, 0.0);
            self.replay = Some(rep);
        } else {
            self.replay = None;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_one(
        &mut self,
        move_dir: u8,
        verb: u8,
        auto_reset: bool,
        obs_dst: &mut [f32; OBS_DIM],
        move_mask_dst: &mut [u8],
        verb_mask_dst: &mut [u8],
        info_dst: Option<&mut StepInfo>,
    ) -> (f32, u8) {
        let act = PolicyAction::new(move_dir, VerbAction::from_u8(verb));
        // `rev 9` (`P2`): resolve pointer GUID against pre-step `last_obs_meta` BEFORE `step()` overwrites it!
        let mut pre_target_guid = 0u32;
        if let Some(sl) = act.verb.pointer_slot() {
            pre_target_guid = self.env.last_obs_meta.slot_guids[sl];
        } else if let Some(sl) = act.verb.loot_slot() {
            pre_target_guid = self.env.last_obs_meta.loot_guids[sl];
        }
        let res = self.env.step(act);

        if let Some(ref mut rep) = self.replay {
            let mut rec_act = act;
            rec_act.target_guid = pre_target_guid;
            rep.capture_frame(&self.env, rec_act, res.reward);
            if res.done {
                rep.outcome = res.outcome.name().to_string();
                rep.record_event(self.env.sim_time(), "done", rep.outcome.clone());
            }
        }

        if let Some(info) = info_dst {
            *info = self.env.step_info();
        }

        let done_u8 = res.done as u8;
        if res.done && auto_reset {
            let seed = self.next_seed;
            self.reset_with_seed(seed);
            self.env.observe_into(obs_dst);
            write_mask(&self.env, move_mask_dst, verb_mask_dst);
        } else {
            *obs_dst = res.obs;
            for (dst, &ok) in move_mask_dst.iter_mut().zip(res.mask.move_ok.iter()) {
                *dst = ok as u8;
            }
            for (dst, &ok) in verb_mask_dst.iter_mut().zip(res.mask.verb_ok.iter()) {
                *dst = ok as u8;
            }
        }
        (res.reward, done_u8)
    }
}

#[derive(Clone, Copy)]
enum BatchJob {
    None,
    Reset {
        slots: *mut EnvSlot,
        seeds: *const u64,
        obs_out: *mut f32,
        move_mask_out: *mut u8,
        verb_mask_out: *mut u8,
    },
    Step {
        slots: *mut EnvSlot,
        moves_in: *const u8,
        verbs_in: *const u8,
        obs_out: *mut f32,
        move_mask_out: *mut u8,
        verb_mask_out: *mut u8,
        rew_out: *mut f32,
        done_out: *mut u8,
        info_out: *mut StepInfo,
        auto_reset: bool,
    },
    Baseline {
        slots: *mut EnvSlot,
        moves_out: *mut u8,
        verbs_out: *mut u8,
    },
}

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
            let res = thread::Builder::new()
                .name(format!("dst-combat-w{idx}"))
                .spawn(move || {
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
                        let r = catch_unwind(AssertUnwindSafe(|| unsafe {
                            execute_range(job, start, end);
                        }));
                        let mut st = sh.state.lock().unwrap_or_else(|e| e.into_inner());
                        let panicked = r.is_err();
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
            match res {
                Ok(h) => handles.push(h),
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
            move_mask_out,
            verb_mask_out,
        } => {
            for i in start..end {
                let slot = &mut *slots.add(i);
                let seed = *seeds.add(i);
                slot.reset_with_seed(seed);
                let obs_slice = &mut *(obs_out.add(i * OBS_DIM) as *mut [f32; OBS_DIM]);
                slot.env.observe_into(obs_slice);
                let mm = slice::from_raw_parts_mut(move_mask_out.add(i * MOVE_ACTIONS), MOVE_ACTIONS);
                let vm = slice::from_raw_parts_mut(verb_mask_out.add(i * VERB_ACTIONS), VERB_ACTIONS);
                write_mask(&slot.env, mm, vm);
            }
        }
        BatchJob::Step {
            slots,
            moves_in,
            verbs_in,
            obs_out,
            move_mask_out,
            verb_mask_out,
            rew_out,
            done_out,
            info_out,
            auto_reset,
        } => {
            for i in start..end {
                let slot = &mut *slots.add(i);
                let mv = *moves_in.add(i);
                let vb = *verbs_in.add(i);
                let obs_slice = &mut *(obs_out.add(i * OBS_DIM) as *mut [f32; OBS_DIM]);
                let mm = slice::from_raw_parts_mut(move_mask_out.add(i * MOVE_ACTIONS), MOVE_ACTIONS);
                let vm = slice::from_raw_parts_mut(verb_mask_out.add(i * VERB_ACTIONS), VERB_ACTIONS);
                let info_opt = if info_out.is_null() {
                    None
                } else {
                    Some(&mut *info_out.add(i))
                };
                let (r, d) = slot.step_one(mv, vb, auto_reset, obs_slice, mm, vm, info_opt);
                *rew_out.add(i) = r;
                *done_out.add(i) = d;
            }
        }
        BatchJob::Baseline {
            slots,
            moves_out,
            verbs_out,
        } => {
            let mut tmp_obs = [0.0f32; OBS_DIM];
            for i in start..end {
                let slot = &mut *slots.add(i);
                slot.env.observe_into(&mut tmp_obs);
                let mask = slot.env.action_mask();
                let act = slot.baseline.act(&tmp_obs, &mask.move_ok, &mask.verb_ok);
                *moves_out.add(i) = act.move_dir;
                *verbs_out.add(i) = act.verb as u8;
            }
        }
    }
}

pub struct CombatPool {
    slots: Vec<EnvSlot>,
    config: SimConfig,
    pool: Option<WorkerPool>,
}

impl CombatPool {
    pub fn new(
        config: SimConfig,
        bank: Arc<ArenaBank>,
        num_envs: usize,
        num_threads: usize,
    ) -> Result<Self, &'static str> {
        if num_envs == 0 || num_envs > 65_536 {
            return Err("num_envs must be in 1..=65536");
        }
        let rec_replay = config.record_replay || (num_envs == 1 && !config.auto_reset);
        let mut slots = Vec::with_capacity(num_envs);
        for i in 0..num_envs {
            let seed = (i as u64).wrapping_add(1);
            let env = CombatEnv::new(Arc::clone(&bank), config.clone(), seed);
            let replay = if rec_replay {
                let mut r = SimReplay::start(&format!("seed_{seed}"), &env);
                r.capture_frame(&env, PolicyAction::HOLD, 0.0);
                Some(r)
            } else {
                None
            };
            slots.push(EnvSlot {
                env,
                next_seed: next_auto_seed(seed),
                baseline: ScriptedBaseline::with_timing(
                    config.effective_ticks_per_step(),
                    config.latency.mean_ms,
                ),
                replay,
                record_replay: rec_replay,
            });
        }
        let eff_threads = num_threads.min(num_envs).min(64);
        let pool = if eff_threads > 1 {
            let mut ranges = Vec::with_capacity(eff_threads);
            let base = num_envs / eff_threads;
            let rem = num_envs % eff_threads;
            let mut cur = 0usize;
            for w in 0..eff_threads {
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
            config,
            pool,
        })
    }

    pub fn num_envs(&self) -> usize {
        self.slots.len()
    }

    pub fn set_config_json(&mut self, json_str: &str) -> Result<(), String> {
        self.config.apply_json(json_str)?;
        for s in &mut self.slots {
            s.env.config = self.config.clone();
            s.baseline.set_timing(
                self.config.effective_ticks_per_step(),
                self.config.latency.mean_ms,
            );
        }
        Ok(())
    }

    pub unsafe fn reset_raw(
        &mut self,
        seeds: *const u64,
        obs_out: *mut f32,
        move_mask_out: *mut u8,
        verb_mask_out: *mut u8,
    ) -> Result<(), &'static str> {
        let n = self.slots.len();
        let job = BatchJob::Reset {
            slots: self.slots.as_mut_ptr(),
            seeds,
            obs_out,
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

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn step_raw(
        &mut self,
        moves_in: *const u8,
        verbs_in: *const u8,
        obs_out: *mut f32,
        move_mask_out: *mut u8,
        verb_mask_out: *mut u8,
        rew_out: *mut f32,
        done_out: *mut u8,
        info_out: *mut StepInfo,
    ) -> Result<(), &'static str> {
        let n = self.slots.len();
        let job = BatchJob::Step {
            slots: self.slots.as_mut_ptr(),
            moves_in,
            verbs_in,
            obs_out,
            move_mask_out,
            verb_mask_out,
            rew_out,
            done_out,
            info_out,
            auto_reset: self.config.auto_reset,
        };
        if let Some(pool) = &self.pool {
            pool.dispatch(job)
        } else {
            execute_range(job, 0, n);
            Ok(())
        }
    }

    pub unsafe fn baseline_act_raw(
        &mut self,
        moves_out: *mut u8,
        verbs_out: *mut u8,
    ) -> Result<(), &'static str> {
        let n = self.slots.len();
        let job = BatchJob::Baseline {
            slots: self.slots.as_mut_ptr(),
            moves_out,
            verbs_out,
        };
        if let Some(pool) = &self.pool {
            pool.dispatch(job)
        } else {
            execute_range(job, 0, n);
            Ok(())
        }
    }

    pub fn export_replay_json(&self, env_idx: usize, path: &Path) -> Result<(), String> {
        let slot = self
            .slots
            .get(env_idx)
            .ok_or_else(|| format!("env_idx {env_idx} out of bounds"))?;
        if let Some(ref rep) = slot.replay {
            rep.write_to(path).map_err(|e| e.to_string())
        } else {
            let mut rep = SimReplay::start(&format!("snapshot_seed_{}", slot.env.seed), &slot.env);
            rep.outcome = slot.env.outcome.name().to_string();
            rep.capture_frame(&slot.env, PolicyAction::HOLD, 0.0);
            rep.write_to(path).map_err(|e| e.to_string())
        }
    }
}

// ---------------------------------------------------------------------------
// Exported C-ABI Symbols (`docs/COMBAT_ONTOLOGY.md` §4.5 & `sim/combat_train/env.py`)
// ---------------------------------------------------------------------------

#[inline]
fn is_aligned<T>(ptr: *const T) -> bool {
    (ptr as usize) % align_of::<T>() == 0
}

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
pub extern "C" fn combat_schema_hash() -> u64 {
    obs_schema_hash()
}

#[no_mangle]
pub extern "C" fn combat_engine_fingerprint() -> u64 {
    engine_fingerprint()
}

#[no_mangle]
pub unsafe extern "C" fn combat_abi_dims(out: *mut AbiDims) {
    if out.is_null() || !is_aligned(out) {
        return;
    }
    *out = AbiDims {
        obs_dim: OBS_DIM as u32,
        move_actions: MOVE_ACTIONS as u32,
        verb_actions: VERB_ACTIONS as u32,
        num_species: SPECIES_COUNT as u32,
        num_hazard_kinds: HAZARD_KINDS as u32,
        num_unified_anims: NUM_UNIFIED_ANIMS as u32,
    };
}

#[no_mangle]
pub unsafe extern "C" fn combat_pool_create(
    cfg_json_ptr: *const u8,
    cfg_json_len: usize,
    arena_bank_ptr: *const u8,
    arena_bank_len: usize,
    num_envs: usize,
    num_threads: usize,
) -> *mut CombatPool {
    catch_unwind(AssertUnwindSafe(|| {
        let mut cfg = SimConfig::default();
        if cfg_json_len > 0 {
            let Some(json_s) = utf8_from_raw(cfg_json_ptr, cfg_json_len) else {
                return std::ptr::null_mut();
            };
            if cfg.apply_json(json_s).is_err() {
                return std::ptr::null_mut();
            }
        }
        let bank = if arena_bank_len > 0 && !arena_bank_ptr.is_null() {
            let bytes = slice::from_raw_parts(arena_bank_ptr, arena_bank_len);
            match ArenaBank::from_bytes(bytes) {
                Ok(b) => Arc::new(b),
                Err(_) => return std::ptr::null_mut(),
            }
        } else {
            Arc::new(ArenaBank::fallback())
        };
        match CombatPool::new(cfg, bank, num_envs, num_threads) {
            Ok(p) => Box::into_raw(Box::new(p)),
            Err(_) => std::ptr::null_mut(),
        }
    }))
    .unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn combat_pool_destroy(pool: *mut CombatPool) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !pool.is_null() {
            drop(Box::from_raw(pool));
        }
    }));
}

#[no_mangle]
pub unsafe extern "C" fn combat_pool_set_config(
    pool: *mut CombatPool,
    cfg_json_ptr: *const u8,
    cfg_json_len: usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if pool.is_null() {
            return -1;
        }
        let Some(json_s) = utf8_from_raw(cfg_json_ptr, cfg_json_len) else {
            return -2;
        };
        match (*pool).set_config_json(json_s) {
            Ok(()) => 0,
            Err(_) => -3,
        }
    }))
    .unwrap_or(-99)
}

#[no_mangle]
pub unsafe extern "C" fn combat_pool_reset(
    pool: *mut CombatPool,
    seeds_ptr: *const u64,
    obs_out: *mut f32,
    move_mask_out: *mut u8,
    verb_mask_out: *mut u8,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if pool.is_null()
            || seeds_ptr.is_null()
            || obs_out.is_null()
            || move_mask_out.is_null()
            || verb_mask_out.is_null()
        {
            return -1;
        }
        if !is_aligned(seeds_ptr) || !is_aligned(obs_out) {
            return -3;
        }
        match (*pool).reset_raw(seeds_ptr, obs_out, move_mask_out, verb_mask_out) {
            Ok(()) => 0,
            Err(_) => -4,
        }
    }))
    .unwrap_or(-99)
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn combat_pool_step(
    pool: *mut CombatPool,
    moves_in: *const u8,
    verbs_in: *const u8,
    obs_out: *mut f32,
    move_mask_out: *mut u8,
    verb_mask_out: *mut u8,
    rew_out: *mut f32,
    done_out: *mut u8,
    info_out: *mut StepInfo,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if pool.is_null()
            || moves_in.is_null()
            || verbs_in.is_null()
            || obs_out.is_null()
            || move_mask_out.is_null()
            || verb_mask_out.is_null()
            || rew_out.is_null()
            || done_out.is_null()
        {
            return -1;
        }
        if !is_aligned(obs_out)
            || !is_aligned(rew_out)
            || (!info_out.is_null() && !is_aligned(info_out))
        {
            return -3;
        }
        match (*pool).step_raw(
            moves_in,
            verbs_in,
            obs_out,
            move_mask_out,
            verb_mask_out,
            rew_out,
            done_out,
            info_out,
        ) {
            Ok(()) => 0,
            Err(_) => -4,
        }
    }))
    .unwrap_or(-99)
}

#[no_mangle]
pub unsafe extern "C" fn combat_baseline_act(
    pool: *mut CombatPool,
    moves_out: *mut u8,
    verbs_out: *mut u8,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if pool.is_null() || moves_out.is_null() || verbs_out.is_null() {
            return -1;
        }
        match (*pool).baseline_act_raw(moves_out, verbs_out) {
            Ok(()) => 0,
            Err(_) => -4,
        }
    }))
    .unwrap_or(-99)
}

#[no_mangle]
pub unsafe extern "C" fn combat_export_replay_json(
    pool: *const CombatPool,
    env_idx: usize,
    path_ptr: *const u8,
    path_len: usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if pool.is_null() || path_ptr.is_null() || path_len == 0 {
            return -1;
        }
        let Some(pstr) = utf8_from_raw(path_ptr, path_len) else {
            return -2;
        };
        match (*pool).export_replay_json(env_idx, Path::new(pstr)) {
            Ok(()) => 0,
            Err(_) => -3,
        }
    }))
    .unwrap_or(-99)
}

#[no_mangle]
pub extern "C" fn combat_scenario_count() -> u32 {
    SCENARIO_COUNT as u32
}

#[no_mangle]
pub unsafe extern "C" fn combat_scenario_name(
    scenario_id: u32,
    buf: *mut u8,
    cap: usize,
) -> i32 {
    if buf.is_null() || cap == 0 || (scenario_id as usize) >= SCENARIO_COUNT {
        return -1;
    }
    let name = scenario_def(scenario_id).name.as_bytes();
    let n = name.len().min(cap);
    std::ptr::copy_nonoverlapping(name.as_ptr(), buf, n);
    n as i32
}

/// Number of scenarios in a canonical shard (`shard == 0` -> `SHARD_SURFACE`, `shard == 1` -> `SHARD_CAVES`).
#[no_mangle]
pub extern "C" fn combat_shard_scenario_count(shard: u32) -> u32 {
    match shard {
        0 => SHARD_SURFACE.len() as u32,
        1 => SHARD_CAVES.len() as u32,
        _ => 0,
    }
}

/// Copy canonical shard scenario IDs (`shard == 0` -> `SHARD_SURFACE`, `shard == 1` -> `SHARD_CAVES`)
/// into `out_buf[0..cap]`. Returns number of IDs written, or total length if `out_buf` is null & `cap == 0`,
/// or `-1` on invalid shard / misaligned pointer.
#[no_mangle]
pub unsafe extern "C" fn combat_shard_scenario_ids(
    shard: u32,
    out_buf: *mut u32,
    cap: usize,
) -> i32 {
    let list: &[u32] = match shard {
        0 => SHARD_SURFACE,
        1 => SHARD_CAVES,
        _ => return -1,
    };
    if out_buf.is_null() {
        return if cap == 0 { list.len() as i32 } else { -1 };
    }
    if !is_aligned(out_buf) {
        return -1;
    }
    let n = list.len().min(cap);
    std::ptr::copy_nonoverlapping(list.as_ptr(), out_buf, n);
    n as i32
}

/// Return bitmask of canonical shards containing `scenario_id` (`bit 0 = Surface`, `bit 1 = Caves`, `0` if invalid).
#[no_mangle]
pub extern "C" fn combat_scenario_shard_mask(scenario_id: u32) -> u32 {
    scenario_shard_mask(scenario_id)
}
