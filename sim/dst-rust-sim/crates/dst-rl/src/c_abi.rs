//! Flat C-ABI (`cdylib`) bridge exposing **DST Native RL v1** (`dst_native_v1`) [`SimPool`] to
//! Python/PyTorch vectorized trainers (`docs/RL_NATIVE_V1_SPEC.md` §4).
//!
//! # Global FFI Safety & Synchronization Contract (`F-041`)
//! - **Handle lifetime & thread safety:** Every [`DstPoolHandle`] returned by [`dst_pool_create`]
//!   is NOT internally locked; callers MUST synchronize external access so no two threads invoke
//!   any `dst_pool_*` function concurrently on the same handle.
//! - **Buffer invalidation:** Pointers returned by [`dst_pool_obs_ptr`], [`dst_pool_id_ptr`],
//!   [`dst_pool_mask_ptr`], [`dst_pool_priv_ptr`] and [`dst_pool_outcomes_ptr`] remain valid while the handle is alive and not
//!   currently inside [`dst_pool_reset`] or [`dst_pool_step`]. They become invalid once
//!   [`dst_pool_destroy`] is called.
//! - **Alignment, initialization & non-overlap:**
//!   - All non-null pointers passed to `dst_pool_obs_spec`, `dst_pool_reset`, and `dst_pool_step`
//!     MUST be properly aligned for their element type and point to a single allocated object
//!     spanning the required number of contiguous elements.
//!   - Input arrays (`env_mask_ptr`, `seeds_ptr`, `actions_ptr`) MUST be fully initialized for all
//!     `num_envs` elements before entry.
//!   - Output buffers (`out`, `rewards_out`, `dones_out`) MAY be uninitialized on entry (e.g. fresh
//!     `malloc` allocations) and are written exclusively through `ptr::write` / `MaybeUninit<T>` —
//!     NEVER turned into initialized `&mut [T]` slices prior to writing (`F-041`). On return `0`,
//!     all output elements are fully initialized; on return `-1`, outputs may remain uninitialized
//!     and invalid input leaves all environments unmodified. A worker crash
//!     closes the whole real-Lua pool, since delivered RPCs cannot be retried.
//!   - Output buffers MUST NOT overlap each other, any input buffer, the handle, or the pool's own
//!     internal `obs`/`id`/`mask`/`priv`/`outcomes` buffers. Computable alignment, range-overflow, and overlap
//!     violations are rejected with `-1`.
//! - **Panic containment:** Every `extern "C"` entry point catches Rust unwinds so panics never
//!   cross the FFI boundary.

use std::ffi::{c_char, CStr};
use std::mem::{align_of, size_of, MaybeUninit};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;

use serde::{Deserialize, Serialize};

use crate::latency::{LatencyConfig, NativeAction};
use crate::pool::{PoolScenario, SimPool, SimPoolConfig, MAX_POOL_ENVS};
use crate::priv_obs::{PRIV_DIM, PRIV_ENT_DIM, PRIV_GLOBAL_DIM};
use crate::zero_cheat::{
    NATIVE_V1_ENT_FEAT_DIM, NATIVE_V1_FLAT_ID_DIM, NATIVE_V1_FLAT_MASK_DIM, NATIVE_V1_FLAT_OBS_DIM,
    NATIVE_V1_INV_FEAT_DIM, NATIVE_V1_MAX_ENT_SLOTS, NATIVE_V1_MAX_INV_SLOTS,
    NATIVE_V1_MAX_REC_SLOTS, NATIVE_V1_MOVE_ACTIONS, NATIVE_V1_REC_FEAT_DIM, NATIVE_V1_SELF_DIM,
    NATIVE_V1_VERB_ACTIONS,
};
use crate::RlError;

/// Locked 52-byte C-ABI tensor layout descriptor matching `docs/RL_NATIVE_V1_SPEC.md` §4.2.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DstPoolObsSpec {
    /// Numeric schema revision (`3` = `"dst_native_v1.2"`).
    pub schema_version: u32,
    pub move_actions: u32,
    pub verb_actions: u32,
    pub self_dim: u32,
    pub max_inv_slots: u32,
    pub inv_feat_dim: u32,
    pub max_ent_slots: u32,
    pub ent_feat_dim: u32,
    pub max_rec_slots: u32,
    pub rec_feat_dim: u32,
    pub flat_obs_dim: u32,
    pub flat_id_dim: u32,
    pub flat_mask_dim: u32,
}

impl DstPoolObsSpec {
    pub const fn native_v1() -> Self {
        Self {
            schema_version: 3,
            move_actions: NATIVE_V1_MOVE_ACTIONS as u32,
            verb_actions: NATIVE_V1_VERB_ACTIONS as u32,
            self_dim: NATIVE_V1_SELF_DIM as u32,
            max_inv_slots: NATIVE_V1_MAX_INV_SLOTS as u32,
            inv_feat_dim: NATIVE_V1_INV_FEAT_DIM as u32,
            max_ent_slots: NATIVE_V1_MAX_ENT_SLOTS as u32,
            ent_feat_dim: NATIVE_V1_ENT_FEAT_DIM as u32,
            max_rec_slots: NATIVE_V1_MAX_REC_SLOTS as u32,
            rec_feat_dim: NATIVE_V1_REC_FEAT_DIM as u32,
            flat_obs_dim: NATIVE_V1_FLAT_OBS_DIM as u32,
            flat_id_dim: NATIVE_V1_FLAT_ID_DIM as u32,
            flat_mask_dim: NATIVE_V1_FLAT_MASK_DIM as u32,
        }
    }
}

const _: () = {
    assert!(size_of::<DstPoolObsSpec>() == 52);
    assert!(align_of::<DstPoolObsSpec>() == 4);
    assert!(size_of::<NativeAction>() == 4);
    assert!(align_of::<NativeAction>() == 1);
    let spec = DstPoolObsSpec::native_v1();
    assert!(spec.schema_version == 3);
    assert!(spec.move_actions == 9);
    assert!(spec.verb_actions == 9);
    assert!(spec.self_dim == 75);
    assert!(spec.ent_feat_dim == 33);
    assert!(spec.flat_obs_dim == 2347);
    assert!(spec.flat_id_dim == 120);
    assert!(spec.flat_mask_dim == 2250);
};

/// Independent, additive training-only descriptor. The actor descriptor remains 52 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DstPoolPrivSpec {
    pub schema_version: u32,
    pub global_dim: u32,
    pub max_ent_slots: u32,
    pub ent_feat_dim: u32,
    pub flat_priv_dim: u32,
}

impl DstPoolPrivSpec {
    pub const fn native_v1() -> Self {
        Self {
            schema_version: 1,
            global_dim: PRIV_GLOBAL_DIM as u32,
            max_ent_slots: NATIVE_V1_MAX_ENT_SLOTS as u32,
            ent_feat_dim: PRIV_ENT_DIM as u32,
            flat_priv_dim: PRIV_DIM as u32,
        }
    }
}

const _: () = {
    assert!(size_of::<DstPoolPrivSpec>() == 20);
    assert!(align_of::<DstPoolPrivSpec>() == 4);
    assert!(PRIV_DIM == 528);
};

/// JSON accepted by the Python wrapper. Missing and misspelled constructor
/// fields are errors, in particular a typo must never change the backend.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PoolOptions {
    pub num_envs: u32,
    pub scenario: u32,
    pub seed: u64,
    #[serde(default)]
    pub real_lua: bool,
    pub num_workers: Option<usize>,
    pub ticks_per_step: Option<u32>,
    pub max_episode_steps: Option<u32>,
    pub enable_priv_obs: Option<bool>,
    pub rtt_mean_ms: Option<f32>,
    pub rtt_jitter_ms: Option<f32>,
    pub obs_delay_ticks: Option<u32>,
    pub scripts_zip: Option<String>,
    pub data_dir: Option<String>,
    pub arena_bank_path: Option<String>,
    pub shard: Option<String>,
    pub scenario_mix: Option<Vec<String>>,
    pub lane_scenarios: Option<Vec<String>>,
    pub torch_toss_skill: Option<bool>,
}

impl PoolOptions {
    pub(crate) fn validate(&self) -> Result<PoolScenario, RlError> {
        let scenario = PoolScenario::from_u32(self.scenario)?;
        let n = self.num_envs as usize;
        if !(1..=MAX_POOL_ENVS).contains(&n)
            || self
                .num_workers
                .is_some_and(|w| !(1..=n.min(256)).contains(&w))
            || !(1..=60).contains(&self.ticks_per_step.unwrap_or(2))
            || !(1..=1_000_000).contains(&self.max_episode_steps.unwrap_or(900))
            || self.obs_delay_ticks.unwrap_or(0) > 300
            || [self.rtt_mean_ms, self.rtt_jitter_ms]
                .into_iter()
                .flatten()
                .any(|ms| !(0.0..=10_000.0).contains(&ms))
        {
            return Err(RlError::Pool(
                "pool size, latency or horizon out of range".into(),
            ));
        }
        if !self.real_lua
            && (self.num_workers.is_some()
                || self.scripts_zip.is_some()
                || self.data_dir.is_some()
                || self.arena_bank_path.is_some()
                || self.shard.is_some()
                || self.scenario_mix.is_some()
                || self.lane_scenarios.is_some()
                || self.torch_toss_skill.is_some())
        {
            return Err(RlError::Pool(
                "worker, asset and scenario bank options require real_lua".into(),
            ));
        }
        Ok(scenario)
    }

    pub(crate) fn latency(&self) -> LatencyConfig {
        LatencyConfig {
            rtt_mean_ms: self.rtt_mean_ms.unwrap_or(0.0),
            rtt_jitter_ms: self.rtt_jitter_ms.unwrap_or(0.0),
            obs_delay_ticks: self.obs_delay_ticks.unwrap_or(0),
        }
    }
}

/// Opaque FFI handle owning the pool.
pub struct DstPoolHandle {
    pool: Backend,
}

#[cfg(all(test, unix))]
impl DstPoolHandle {
    pub(crate) fn from_fixture(pool: crate::MpSimPool) -> Self {
        Self {
            pool: Backend::Real(pool),
        }
    }
}

enum Backend {
    Synthetic(SimPool),
    #[cfg(unix)]
    Real(crate::MpSimPool),
}

impl Backend {
    fn num_envs(&self) -> usize {
        match self {
            Self::Synthetic(pool) => pool.num_envs(),
            #[cfg(unix)]
            Self::Real(pool) => pool.num_envs(),
        }
    }

    fn obs_flat(&self) -> &[f32] {
        match self {
            Self::Synthetic(pool) => pool.obs_flat(),
            #[cfg(unix)]
            Self::Real(pool) => pool.obs_flat(),
        }
    }

    fn id_flat(&self) -> &[u32] {
        match self {
            Self::Synthetic(pool) => pool.id_flat(),
            #[cfg(unix)]
            Self::Real(pool) => pool.id_flat(),
        }
    }

    fn mask_flat(&self) -> &[u8] {
        match self {
            Self::Synthetic(pool) => pool.mask_flat(),
            #[cfg(unix)]
            Self::Real(pool) => pool.mask_flat(),
        }
    }

    fn priv_flat(&self) -> Option<&[f32]> {
        match self {
            Self::Synthetic(pool) => pool.priv_flat(),
            #[cfg(unix)]
            Self::Real(pool) => pool.priv_flat(),
        }
    }

    fn step_damage(&self) -> &[f32] {
        match self {
            Self::Synthetic(pool) => pool.step_damage(),
            #[cfg(unix)]
            Self::Real(pool) => pool.step_damage(),
        }
    }

    fn step_charlie_hits(&self) -> &[u32] {
        match self {
            Self::Synthetic(pool) => pool.step_charlie_hits(),
            #[cfg(unix)]
            Self::Real(pool) => pool.step_charlie_hits(),
        }
    }

    fn reset(&mut self, mask: Option<&[u8]>, seeds: Option<&[u64]>) -> Result<(), RlError> {
        match self {
            Self::Synthetic(pool) => pool.reset(mask, seeds),
            #[cfg(unix)]
            Self::Real(pool) => pool.reset(mask, seeds),
        }
    }

    fn step_into_uninit(
        &mut self,
        actions: &[NativeAction],
        rewards: &mut [MaybeUninit<f32>],
        dones: &mut [MaybeUninit<u8>],
    ) -> Result<(), RlError> {
        match self {
            Self::Synthetic(pool) => pool.step_into_uninit(actions, rewards, dones),
            #[cfg(unix)]
            Self::Real(pool) => pool.step_into_uninit(actions, rewards, dones),
        }
    }

    fn step_with_next_seeds_into_uninit(
        &mut self,
        actions: &[NativeAction],
        next_seeds: Option<&[u64]>,
        rewards: &mut [MaybeUninit<f32>],
        dones: &mut [MaybeUninit<u8>],
    ) -> Result<(), RlError> {
        match self {
            Self::Synthetic(pool) => {
                pool.step_with_next_seeds_into_uninit(actions, next_seeds, rewards, dones)
            }
            #[cfg(unix)]
            Self::Real(pool) => {
                pool.step_with_next_seeds_into_uninit(actions, next_seeds, rewards, dones)
            }
        }
    }

    fn step_masked_into_uninit(
        &mut self,
        actions: &[NativeAction],
        active_mask: &[u8],
        rewards: &mut [MaybeUninit<f32>],
        dones: &mut [MaybeUninit<u8>],
    ) -> Result<(), RlError> {
        match self {
            Self::Synthetic(pool) => {
                pool.step_masked_into_uninit(actions, active_mask, rewards, dones)
            }
            #[cfg(unix)]
            Self::Real(pool) => pool.step_masked_into_uninit(actions, active_mask, rewards, dones),
        }
    }
}

#[inline]
fn check_aligned<T>(p: *const T) -> bool {
    !p.is_null() && (p as usize).is_multiple_of(align_of::<T>())
}

#[inline]
fn byte_range<T>(p: *const T, len: usize) -> Option<(usize, usize)> {
    if !check_aligned(p) {
        return None;
    }
    let bytes = len.checked_mul(size_of::<T>())?;
    let start = p as usize;
    let end = start.checked_add(bytes)?;
    Some((start, end))
}

#[inline]
fn ranges_overlap(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

#[inline]
fn internal_pool_ranges(handle: *const DstPoolHandle, pool: &Backend) -> [(usize, usize); 8] {
    let h_start = handle as usize;
    let obs_start = pool.obs_flat().as_ptr() as usize;
    let id_start = pool.id_flat().as_ptr() as usize;
    let mask_start = pool.mask_flat().as_ptr() as usize;
    [
        (h_start, h_start + size_of::<DstPoolHandle>()),
        (
            obs_start,
            obs_start + std::mem::size_of_val(pool.obs_flat()),
        ),
        (id_start, id_start + std::mem::size_of_val(pool.id_flat())),
        (mask_start, mask_start + pool.mask_flat().len()),
        pool.priv_flat()
            .and_then(|p| byte_range(p.as_ptr(), p.len()))
            .unwrap_or_default(),
        byte_range(pool.step_damage().as_ptr(), pool.step_damage().len()).unwrap_or_default(),
        byte_range(
            pool.step_charlie_hits().as_ptr(),
            pool.step_charlie_hits().len(),
        )
        .unwrap_or_default(),
        // Protect all shared memory, including outcomes, step_damage, step_charlie_hits, action, reset, reward and control segments too.
        match pool {
            Backend::Synthetic(_) => (0, 0),
            #[cfg(unix)]
            Backend::Real(real) => real.shared_range(),
        },
    ]
}

/// Writes the locked `dst_native_v1.2` layout constants into `*out`.
/// Returns `0` on success, `-1` if `out` is null, misaligned, or wraps address space.
///
/// # Safety
/// `out` must be null or point to a writable, 4-byte-aligned `DstPoolObsSpec` (which MAY be
/// uninitialized on entry).
#[no_mangle]
pub unsafe extern "C" fn dst_pool_obs_spec(out: *mut DstPoolObsSpec) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if byte_range(out as *const DstPoolObsSpec, 1).is_none() {
            return -1;
        }
        ptr::write(out, DstPoolObsSpec::native_v1());
        0
    }))
    .unwrap_or(-1)
}

/// Write the additive privileged tensor layout.
///
/// # Safety
/// `out` must be null or writable for one aligned, possibly uninitialized descriptor.
#[no_mangle]
pub unsafe extern "C" fn dst_pool_priv_spec(out: *mut DstPoolPrivSpec) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if byte_range(out, 1).is_none() {
            return -1;
        }
        ptr::write(out, DstPoolPrivSpec::native_v1());
        0
    }))
    .unwrap_or(-1)
}

/// Read-only [num_envs, 528] critic labels, or null when disabled.
///
/// # Safety
/// Same handle and synchronization contract as [`dst_pool_obs_ptr`].
#[no_mangle]
pub unsafe extern "C" fn dst_pool_priv_ptr(handle: *const DstPoolHandle) -> *const f32 {
    catch_unwind(AssertUnwindSafe(|| {
        if !check_aligned(handle) {
            return ptr::null();
        }
        (*handle)
            .pool
            .priv_flat()
            .map_or(ptr::null(), <[f32]>::as_ptr)
    }))
    .unwrap_or(ptr::null())
}

/// Stable read-only per-lane terminal results through automatic reset. Zero for ongoing
/// or explicitly reset lanes, 1 victory, 2 death, 3 survived, 4 timeout. Null for synthetic pools.
///
/// # Safety
/// Same handle and synchronization contract as [`dst_pool_obs_ptr`].
#[no_mangle]
pub unsafe extern "C" fn dst_pool_outcomes_ptr(handle: *const DstPoolHandle) -> *const u8 {
    catch_unwind(AssertUnwindSafe(|| {
        if !check_aligned(handle) {
            return ptr::null();
        }
        match &(*handle).pool {
            Backend::Synthetic(_) => ptr::null(),
            #[cfg(unix)]
            Backend::Real(pool) => pool.outcomes().as_ptr(),
        }
    }))
    .unwrap_or(ptr::null())
}

/// Stable read-only per-lane authoritative HP damage taken during the most recent step,
/// retained through automatic reset and zeroed on explicit reset.
///
/// # Safety
/// Same handle and synchronization contract as [`dst_pool_obs_ptr`].
#[no_mangle]
pub unsafe extern "C" fn dst_pool_step_damage_ptr(handle: *const DstPoolHandle) -> *const f32 {
    catch_unwind(AssertUnwindSafe(|| {
        if !check_aligned(handle) {
            return ptr::null();
        }
        (*handle).pool.step_damage().as_ptr()
    }))
    .unwrap_or(ptr::null())
}

/// Stable read-only per-lane authoritative Charlie (`attackedbygrue`) strike count during the
/// most recent step, retained through automatic reset and zeroed on explicit reset. Independent
/// of `enable_priv_obs`.
///
/// # Safety
/// Same handle and synchronization contract as [`dst_pool_obs_ptr`].
#[no_mangle]
pub unsafe extern "C" fn dst_pool_step_charlie_hits_ptr(
    handle: *const DstPoolHandle,
) -> *const u32 {
    catch_unwind(AssertUnwindSafe(|| {
        if !check_aligned(handle) {
            return ptr::null();
        }
        (*handle).pool.step_charlie_hits().as_ptr()
    }))
    .unwrap_or(ptr::null())
}

fn configured_pool(options: PoolOptions) -> Result<*mut DstPoolHandle, RlError> {
    let scenario = options.validate()?;
    let pool = if options.real_lua {
        #[cfg(unix)]
        {
            Backend::Real(crate::MpSimPool::new(options)?)
        }
        #[cfg(not(unix))]
        return Err(RlError::Pool("real Lua workers require Unix".into()));
    } else {
        Backend::Synthetic(SimPool::with_priv_obs(
            SimPoolConfig {
                num_envs: options.num_envs as usize,
                scenario,
                base_seed: options.seed,
                ticks_per_step: options.ticks_per_step.unwrap_or(2),
                max_episode_steps: options.max_episode_steps.unwrap_or(900),
                latency: options.latency(),
            },
            options.enable_priv_obs.unwrap_or(false),
        )?)
    };
    Ok(Box::into_raw(Box::new(DstPoolHandle { pool })))
}

/// Create a real-Lua process pool, or return null if it cannot start.
///
/// # Safety
/// A non-null returned handle must be destroyed once with [`dst_pool_destroy`].
#[no_mangle]
pub unsafe extern "C" fn dst_pool_create_real_lua(
    num_envs: u32,
    scenario: u32,
    seed: u64,
) -> *mut DstPoolHandle {
    catch_unwind(|| {
        configured_pool(PoolOptions {
            num_envs,
            scenario,
            seed,
            real_lua: true,
            ..PoolOptions::default()
        })
        .unwrap_or_else(|error| {
            eprintln!("dst_pool_create_real_lua: {error}");
            ptr::null_mut()
        })
    })
    .unwrap_or(ptr::null_mut())
}

/// Create an explicitly configured pool. Invalid options return null.
///
/// # Safety
/// `cfg_json` is null or a valid NUL-terminated UTF-8 JSON string for this call.
#[no_mangle]
pub unsafe extern "C" fn dst_pool_create_with_config(
    cfg_json: *const c_char,
) -> *mut DstPoolHandle {
    catch_unwind(|| {
        if cfg_json.is_null() {
            return ptr::null_mut();
        }
        let bytes = CStr::from_ptr(cfg_json).to_bytes();
        if bytes.len() > 65536 || bytes.iter().find(|b| !b.is_ascii_whitespace()) != Some(&b'{') {
            return ptr::null_mut();
        }
        let result = serde_json::from_slice(bytes)
            .map_err(RlError::from)
            .and_then(configured_pool);
        result.unwrap_or_else(|error| {
            eprintln!("dst_pool_create_with_config: {error}");
            ptr::null_mut()
        })
    })
    .unwrap_or(ptr::null_mut())
}

/// Creates a new parallel `SimPool` (`scenario`: `0=OverworldSurvival`, `1=SpiderCombat`,
/// `2=CavesSurvival`, `3=AncientGuardian`).
/// Returns null on invalid parameters, oversized `num_envs`, or allocation failure.
#[no_mangle]
pub extern "C" fn dst_pool_create(num_envs: u32, scenario: u32, seed: u64) -> *mut DstPoolHandle {
    catch_unwind(|| {
        let Ok(pool_scenario) = PoolScenario::from_u32(scenario) else {
            return ptr::null_mut();
        };
        let cfg = SimPoolConfig {
            num_envs: num_envs as usize,
            scenario: pool_scenario,
            base_seed: seed,
            ticks_per_step: 2,
            max_episode_steps: 900,
            latency: LatencyConfig::headless_zero(),
        };
        match SimPool::new(cfg) {
            Ok(pool) => Box::into_raw(Box::new(DstPoolHandle {
                pool: Backend::Synthetic(pool),
            })),
            Err(_) => ptr::null_mut(),
        }
    })
    .unwrap_or(ptr::null_mut())
}

/// Resets selected environments (`env_mask_ptr == null` resets all; `seeds_ptr == null` uses deterministic seeds).
/// Returns `0` on success, `-1` on invalid handle, misaligned/overlapping pointer, or error.
///
/// # Safety
/// - `handle` must be a valid, aligned pointer from [`dst_pool_create`] with exclusive access.
/// - Any non-null `env_mask_ptr` (`*const u8`) or `seeds_ptr` (`*const u64`, 8-byte aligned)
///   must point to `num_envs` initialized elements valid for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn dst_pool_reset(
    handle: *mut DstPoolHandle,
    env_mask_ptr: *const u8,
    seeds_ptr: *const u64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if !check_aligned(handle) {
            return -1;
        }
        let Some(h) = handle.as_mut() else {
            return -1;
        };
        let n = h.pool.num_envs();
        let mask_range = if env_mask_ptr.is_null() {
            None
        } else {
            let Some(r) = byte_range(env_mask_ptr, n) else {
                return -1;
            };
            Some(r)
        };
        let seeds_range = if seeds_ptr.is_null() {
            None
        } else {
            let Some(r) = byte_range(seeds_ptr, n) else {
                return -1;
            };
            Some(r)
        };
        let internal = internal_pool_ranges(handle as *const DstPoolHandle, &h.pool);
        for r in [mask_range, seeds_range].into_iter().flatten() {
            if internal.iter().any(|&ir| ranges_overlap(r, ir)) {
                return -1;
            }
        }
        let mask = mask_range.map(|_| slice::from_raw_parts(env_mask_ptr, n));
        let seeds = seeds_range.map(|_| slice::from_raw_parts(seeds_ptr, n));
        match h.pool.reset(mask, seeds) {
            Ok(()) => 0,
            Err(_) => -1,
        }
    }))
    .unwrap_or(-1)
}

/// Steps all `num_envs` environments in parallel using packed 4-byte `actions_ptr[0..num_envs]`.
/// Returns `0` on success, `-1` on null/misaligned/overlapping pointers or illegal action.
///
/// # Safety
/// - `handle` must be a valid, aligned pointer from [`dst_pool_create`] with exclusive access.
/// - `actions_ptr` must be a non-null pointer to `num_envs` initialized [`NativeAction`] structs.
/// - `rewards_out` (4-byte aligned `*mut f32`) and `dones_out` (`*mut u8`) must be non-null,
///   exclusively writable buffers of `num_envs` elements (which MAY be uninitialized on entry,
///   such as raw `malloc` storage) that do not overlap each other, `actions_ptr`, the handle, or
///   the pool's internal buffers. On `0` return, all `num_envs` elements are initialized.
#[no_mangle]
pub unsafe extern "C" fn dst_pool_step(
    handle: *mut DstPoolHandle,
    actions_ptr: *const NativeAction,
    rewards_out: *mut f32,
    dones_out: *mut u8,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if !check_aligned(handle) {
            return -1;
        }
        let Some(h) = handle.as_mut() else {
            return -1;
        };
        let n = h.pool.num_envs();
        let (Some(r_act), Some(r_rw), Some(r_dn)) = (
            byte_range(actions_ptr, n),
            byte_range(rewards_out as *const f32, n),
            byte_range(dones_out as *const u8, n),
        ) else {
            return -1;
        };
        // Output buffers MUST be mutually disjoint and disjoint from actions & internal pool buffers.
        if ranges_overlap(r_rw, r_dn) || ranges_overlap(r_rw, r_act) || ranges_overlap(r_dn, r_act)
        {
            return -1;
        }
        let internal = internal_pool_ranges(handle as *const DstPoolHandle, &h.pool);
        for r in [r_act, r_rw, r_dn] {
            if internal.iter().any(|&ir| ranges_overlap(r, ir)) {
                return -1;
            }
        }
        // F-041: Wrap caller output pointers in `&mut [MaybeUninit<T>]` (never `&mut [T]`) so
        // uninitialized C buffers from `malloc` never violate Rust's slice validity invariant!
        let actions = slice::from_raw_parts(actions_ptr, n);
        let rewards = slice::from_raw_parts_mut(rewards_out.cast::<MaybeUninit<f32>>(), n);
        let dones = slice::from_raw_parts_mut(dones_out.cast::<MaybeUninit<u8>>(), n);
        match h.pool.step_into_uninit(actions, rewards, dones) {
            Ok(()) => 0,
            Err(_) => -1,
        }
    }))
    .unwrap_or(-1)
}

/// Steps only lanes where `active_mask_ptr[i] == 1`, leaving inactive lanes untouched and
/// writing zero reward/done/outcome/step_damage for them. When `active_mask_ptr` is null,
/// steps all lanes identically to [`dst_pool_step`].
///
/// # Safety
/// Same handle, alignment, initialization, and non-overlap contract as [`dst_pool_step`];
/// any non-null `active_mask_ptr` must point to `num_envs` initialized `u8` values (`0` or `1`).
#[no_mangle]
pub unsafe extern "C" fn dst_pool_step_masked(
    handle: *mut DstPoolHandle,
    actions_ptr: *const NativeAction,
    active_mask_ptr: *const u8,
    rewards_out: *mut f32,
    dones_out: *mut u8,
) -> i32 {
    if active_mask_ptr.is_null() {
        return dst_pool_step(handle, actions_ptr, rewards_out, dones_out);
    }
    catch_unwind(AssertUnwindSafe(|| {
        if !check_aligned(handle) {
            return -1;
        }
        let Some(h) = handle.as_mut() else {
            return -1;
        };
        let n = h.pool.num_envs();
        let (Some(r_act), Some(r_mask), Some(r_rw), Some(r_dn)) = (
            byte_range(actions_ptr, n),
            byte_range(active_mask_ptr, n),
            byte_range(rewards_out as *const f32, n),
            byte_range(dones_out as *const u8, n),
        ) else {
            return -1;
        };
        if ranges_overlap(r_rw, r_dn)
            || ranges_overlap(r_rw, r_act)
            || ranges_overlap(r_dn, r_act)
            || ranges_overlap(r_rw, r_mask)
            || ranges_overlap(r_dn, r_mask)
        {
            return -1;
        }
        let internal = internal_pool_ranges(handle as *const DstPoolHandle, &h.pool);
        for r in [r_act, r_mask, r_rw, r_dn] {
            if internal.iter().any(|&ir| ranges_overlap(r, ir)) {
                return -1;
            }
        }
        let actions = slice::from_raw_parts(actions_ptr, n);
        let active_mask = slice::from_raw_parts(active_mask_ptr, n);
        let rewards = slice::from_raw_parts_mut(rewards_out.cast::<MaybeUninit<f32>>(), n);
        let dones = slice::from_raw_parts_mut(dones_out.cast::<MaybeUninit<u8>>(), n);
        match h
            .pool
            .step_masked_into_uninit(actions, active_mask, rewards, dones)
        {
            Ok(()) => 0,
            Err(_) => -1,
        }
    }))
    .unwrap_or(-1)
}

/// Steps all lanes, using `next_seeds_ptr[i]` directly for any lane `i` that terminates and
/// auto-resets during this step (eliminating double-reset overhead for PLR training).
/// When `next_seeds_ptr` is null, behaves identically to [`dst_pool_step`].
///
/// # Safety
/// Same handle, alignment, initialization, and non-overlap contract as [`dst_pool_step`];
/// any non-null `next_seeds_ptr` must be 8-byte aligned and point to `num_envs` initialized `u64`s.
#[no_mangle]
pub unsafe extern "C" fn dst_pool_step_with_next_seeds(
    handle: *mut DstPoolHandle,
    actions_ptr: *const NativeAction,
    next_seeds_ptr: *const u64,
    rewards_out: *mut f32,
    dones_out: *mut u8,
) -> i32 {
    if next_seeds_ptr.is_null() {
        return dst_pool_step(handle, actions_ptr, rewards_out, dones_out);
    }
    catch_unwind(AssertUnwindSafe(|| {
        if !check_aligned(handle) {
            return -1;
        }
        let Some(h) = handle.as_mut() else {
            return -1;
        };
        let n = h.pool.num_envs();
        let (Some(r_act), Some(r_seeds), Some(r_rw), Some(r_dn)) = (
            byte_range(actions_ptr, n),
            byte_range(next_seeds_ptr, n),
            byte_range(rewards_out as *const f32, n),
            byte_range(dones_out as *const u8, n),
        ) else {
            return -1;
        };
        if ranges_overlap(r_rw, r_dn)
            || ranges_overlap(r_rw, r_act)
            || ranges_overlap(r_dn, r_act)
            || ranges_overlap(r_rw, r_seeds)
            || ranges_overlap(r_dn, r_seeds)
        {
            return -1;
        }
        let internal = internal_pool_ranges(handle as *const DstPoolHandle, &h.pool);
        for r in [r_act, r_seeds, r_rw, r_dn] {
            if internal.iter().any(|&ir| ranges_overlap(r, ir)) {
                return -1;
            }
        }
        let actions = slice::from_raw_parts(actions_ptr, n);
        let next_seeds = slice::from_raw_parts(next_seeds_ptr, n);
        let rewards = slice::from_raw_parts_mut(rewards_out.cast::<MaybeUninit<f32>>(), n);
        let dones = slice::from_raw_parts_mut(dones_out.cast::<MaybeUninit<u8>>(), n);
        match h
            .pool
            .step_with_next_seeds_into_uninit(actions, Some(next_seeds), rewards, dones)
        {
            Ok(()) => 0,
            Err(_) => -1,
        }
    }))
    .unwrap_or(-1)
}

/// Returns a read-only pointer to the contiguous `[num_envs, 2347]` float32 observation buffer.
/// Valid until [`dst_pool_destroy`] (do not read concurrently with `dst_pool_step`/`dst_pool_reset`).
///
/// # Safety
/// `handle` must be a valid, aligned pointer from [`dst_pool_create`] or null.
#[no_mangle]
pub unsafe extern "C" fn dst_pool_obs_ptr(handle: *const DstPoolHandle) -> *const f32 {
    catch_unwind(AssertUnwindSafe(|| {
        if !check_aligned(handle) {
            return ptr::null();
        }
        handle
            .as_ref()
            .map(|h| h.pool.obs_flat().as_ptr())
            .unwrap_or(ptr::null())
    }))
    .unwrap_or(ptr::null())
}

/// Returns a read-only pointer to the contiguous `[num_envs, 120]` uint32 `klei_hash` ID buffer.
/// Valid until [`dst_pool_destroy`] (do not read concurrently with `dst_pool_step`/`dst_pool_reset`).
///
/// # Safety
/// `handle` must be a valid, aligned pointer from [`dst_pool_create`] or null.
#[no_mangle]
pub unsafe extern "C" fn dst_pool_id_ptr(handle: *const DstPoolHandle) -> *const u32 {
    catch_unwind(AssertUnwindSafe(|| {
        if !check_aligned(handle) {
            return ptr::null();
        }
        handle
            .as_ref()
            .map(|h| h.pool.id_flat().as_ptr())
            .unwrap_or(ptr::null())
    }))
    .unwrap_or(ptr::null())
}

/// Returns a read-only pointer to the contiguous `[num_envs, 2250]` uint8 legal action mask buffer.
/// Valid until [`dst_pool_destroy`] (do not read concurrently with `dst_pool_step`/`dst_pool_reset`).
///
/// # Safety
/// `handle` must be a valid, aligned pointer from [`dst_pool_create`] or null.
#[no_mangle]
pub unsafe extern "C" fn dst_pool_mask_ptr(handle: *const DstPoolHandle) -> *const u8 {
    catch_unwind(AssertUnwindSafe(|| {
        if !check_aligned(handle) {
            return ptr::null();
        }
        handle
            .as_ref()
            .map(|h| h.pool.mask_flat().as_ptr())
            .unwrap_or(ptr::null())
    }))
    .unwrap_or(ptr::null())
}

/// Destroys a `SimPool` created by [`dst_pool_create`]. Safe to call with null.
///
/// # Safety
/// `handle` must be null or a valid, aligned pointer returned by [`dst_pool_create`] that is not
/// concurrently accessed and has not already been destroyed.
#[no_mangle]
pub unsafe extern "C" fn dst_pool_destroy(handle: *mut DstPoolHandle) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if check_aligned(handle) {
            drop(Box::from_raw(handle));
        }
    }));
}
