//! Flat C-ABI (`cdylib`) bridge exposing **DST Native RL v1** (`dst_native_v1`) [`SimPool`] to
//! Python/PyTorch vectorized trainers (`docs/RL_NATIVE_V1_SPEC.md` §4).
//!
//! # Global FFI Safety & Synchronization Contract (`F-041`)
//! - **Handle lifetime & thread safety:** Every [`DstPoolHandle`] returned by [`dst_pool_create`]
//!   is NOT internally locked; callers MUST synchronize external access so no two threads invoke
//!   any `dst_pool_*` function concurrently on the same handle.
//! - **Buffer invalidation:** Pointers returned by [`dst_pool_obs_ptr`], [`dst_pool_id_ptr`], and
//!   [`dst_pool_mask_ptr`] remain valid for read-only inspection while the handle is alive and not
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
//!     and worker environments are left unmodified.
//!   - Output buffers MUST NOT overlap each other, any input buffer, the handle, or the pool's own
//!     internal `obs`/`id`/`mask` buffers. Computable alignment, range-overflow, and overlap
//!     violations are rejected with `-1`.
//! - **Panic containment:** Every `extern "C"` entry point catches Rust unwinds so panics never
//!   cross the FFI boundary.

use std::mem::{align_of, size_of, MaybeUninit};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;

use crate::latency::{LatencyConfig, NativeAction};
use crate::pool::{PoolScenario, SimPool, SimPoolConfig};
use crate::zero_cheat::{
    NATIVE_V1_ENT_FEAT_DIM, NATIVE_V1_FLAT_ID_DIM, NATIVE_V1_FLAT_MASK_DIM,
    NATIVE_V1_FLAT_OBS_DIM, NATIVE_V1_INV_FEAT_DIM, NATIVE_V1_MAX_ENT_SLOTS,
    NATIVE_V1_MAX_INV_SLOTS, NATIVE_V1_MAX_REC_SLOTS, NATIVE_V1_MOVE_ACTIONS,
    NATIVE_V1_REC_FEAT_DIM, NATIVE_V1_SELF_DIM, NATIVE_V1_VERB_ACTIONS,
};

/// Locked 52-byte C-ABI tensor layout descriptor matching `docs/RL_NATIVE_V1_SPEC.md` §4.2.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DstPoolObsSpec {
    /// Numeric schema revision (`1` = `"dst_native_v1"`).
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
            schema_version: 1,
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
    assert!(spec.schema_version == 1);
    assert!(spec.move_actions == 9);
    assert!(spec.verb_actions == 9);
    assert!(spec.self_dim == 73);
    assert!(spec.flat_obs_dim == 2313);
    assert!(spec.flat_id_dim == 120);
    assert!(spec.flat_mask_dim == 2250);
};

/// Opaque FFI handle owning a heap-allocated [`SimPool`].
pub struct DstPoolHandle {
    pool: SimPool,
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
fn internal_pool_ranges(handle: *const DstPoolHandle, pool: &SimPool) -> [(usize, usize); 4] {
    let h_start = handle as usize;
    let obs_start = pool.obs_ptr() as usize;
    let id_start = pool.id_ptr() as usize;
    let mask_start = pool.mask_ptr() as usize;
    [
        (h_start, h_start + size_of::<DstPoolHandle>()),
        (obs_start, obs_start + std::mem::size_of_val(pool.obs_flat())),
        (id_start, id_start + std::mem::size_of_val(pool.id_flat())),
        (mask_start, mask_start + pool.mask_flat().len()),
    ]
}

/// Writes the locked `dst_native_v1` layout constants into `*out`.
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
            Ok(pool) => Box::into_raw(Box::new(DstPoolHandle { pool })),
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
        if ranges_overlap(r_rw, r_dn)
            || ranges_overlap(r_rw, r_act)
            || ranges_overlap(r_dn, r_act)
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

/// Returns a read-only pointer to the contiguous `[num_envs, 2313]` float32 observation buffer.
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
            .map(|h| h.pool.obs_ptr())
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
            .map(|h| h.pool.id_ptr())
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
            .map(|h| h.pool.mask_ptr())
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
