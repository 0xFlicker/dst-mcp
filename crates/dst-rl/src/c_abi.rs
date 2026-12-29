//! Flat C-ABI (`cdylib`) bridge exposing [`SimPool`] to Python/PyTorch vectorized trainers.
//!
//! # Global FFI Safety & Synchronization Contract (`F-041`)
//! - **Handle lifetime & thread safety:** Every [`DstPoolHandle`] returned by [`dst_pool_create`]
//!   is NOT internally locked; callers MUST synchronize external access so no two threads invoke
//!   any `dst_pool_*` function concurrently on the same handle.
//! - **Buffer invalidation:** Pointers returned by [`dst_pool_obs_ptr`], [`dst_pool_mask_ptr`],
//!   and [`dst_pool_move_mask_ptr`] remain valid for read-only inspection while the handle is alive
//!   and not currently inside [`dst_pool_reset`] or [`dst_pool_step`]. They become invalid once
//!   [`dst_pool_destroy`] is called.
//! - **Alignment, initialization & non-overlap:**
//!   - All non-null pointers passed to `dst_pool_reset` and `dst_pool_step` MUST be properly
//!     aligned for their element type and point to a single allocated object spanning at least
//!     `num_envs` contiguous elements.
//!   - Input arrays (`env_mask_ptr`, `seeds_ptr`, `move_actions_ptr`, `verb_actions_ptr`) MUST be
//!     fully initialized for all `num_envs` elements before entry.
//!   - Output buffers (`rewards_out`, `dones_out`) MAY be uninitialized on entry (e.g. fresh
//!     `malloc` allocations) and are written exclusively through `MaybeUninit<T>` — NEVER turned
//!     into initialized `&mut [T]` slices prior to writing (`F-041`). On return `0`, all
//!     `num_envs` elements of both output buffers are fully initialized; on return `-1`, outputs
//!     may remain uninitialized and worker environments are left unmodified.
//!   - Output buffers MUST NOT overlap each other, any input buffer, or the pool's own internal
//!     observation/mask buffers. Computable alignment, range-overflow, and overlap violations are
//!     rejected with `-1`.
//! - **Panic containment:** Every `extern "C"` entry point catches Rust unwinds so panics never
//!   cross the FFI boundary.

use std::mem::{align_of, size_of, MaybeUninit};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;

use crate::latency::LatencyConfig;
use crate::pool::{PoolMode, SimPool, SimPoolConfig};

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

/// Creates a new parallel `SimPool` (`mode`: `0 = CombatV2`, `1 = AgV2`).
/// Returns null on invalid parameters, oversized `num_envs`, or allocation failure.
#[no_mangle]
pub extern "C" fn dst_pool_create(num_envs: u32, mode: u32, seed: u64) -> *mut DstPoolHandle {
    catch_unwind(|| {
        let Ok(pool_mode) = PoolMode::from_u32(mode) else {
            return ptr::null_mut();
        };
        let cfg = SimPoolConfig {
            num_envs: num_envs as usize,
            mode: pool_mode,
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
        // Reject input slices that alias internal pool buffers being mutated during reset.
        let obs_range = (
            h.pool.obs_buffer().as_ptr() as usize,
            h.pool.obs_buffer().as_ptr() as usize + std::mem::size_of_val(h.pool.obs_buffer()),
        );
        let mm_range = (
            h.pool.move_mask_buffer().as_ptr() as usize,
            h.pool.move_mask_buffer().as_ptr() as usize + h.pool.move_mask_buffer().len(),
        );
        let vm_range = (
            h.pool.verb_mask_buffer().as_ptr() as usize,
            h.pool.verb_mask_buffer().as_ptr() as usize + h.pool.verb_mask_buffer().len(),
        );
        for r in [mask_range, seeds_range].into_iter().flatten() {
            if ranges_overlap(r, obs_range)
                || ranges_overlap(r, mm_range)
                || ranges_overlap(r, vm_range)
            {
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

/// Steps all `num_envs` environments in parallel.
/// Returns `0` on success, `-1` on null/misaligned/overlapping pointers or invalid action/error.
///
/// # Safety
/// - `handle` must be a valid, aligned pointer from [`dst_pool_create`] with exclusive access.
/// - `move_actions_ptr` and `verb_actions_ptr` must be non-null pointers to `num_envs` initialized `u8`s.
/// - `rewards_out` (4-byte aligned `*mut f32`) and `dones_out` (`*mut u8`) must be non-null,
///   exclusively writable buffers of `num_envs` elements (which MAY be uninitialized on entry,
///   such as raw `malloc` storage) that do not overlap each other, either input buffer, or the
///   pool's internal buffers. On `0` return, all `num_envs` elements are initialized.
#[no_mangle]
pub unsafe extern "C" fn dst_pool_step(
    handle: *mut DstPoolHandle,
    move_actions_ptr: *const u8,
    verb_actions_ptr: *const u8,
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
        let (Some(r_mv), Some(r_vb), Some(r_rw), Some(r_dn)) = (
            byte_range(move_actions_ptr, n),
            byte_range(verb_actions_ptr, n),
            byte_range(rewards_out as *const f32, n),
            byte_range(dones_out as *const u8, n),
        ) else {
            return -1;
        };
        // Output buffers MUST be mutually disjoint and disjoint from both input arrays and internal buffers.
        let obs_range = (
            h.pool.obs_buffer().as_ptr() as usize,
            h.pool.obs_buffer().as_ptr() as usize + std::mem::size_of_val(h.pool.obs_buffer()),
        );
        let mm_range = (
            h.pool.move_mask_buffer().as_ptr() as usize,
            h.pool.move_mask_buffer().as_ptr() as usize + h.pool.move_mask_buffer().len(),
        );
        let vm_range = (
            h.pool.verb_mask_buffer().as_ptr() as usize,
            h.pool.verb_mask_buffer().as_ptr() as usize + h.pool.verb_mask_buffer().len(),
        );
        if ranges_overlap(r_rw, r_dn)
            || ranges_overlap(r_rw, r_mv)
            || ranges_overlap(r_rw, r_vb)
            || ranges_overlap(r_dn, r_mv)
            || ranges_overlap(r_dn, r_vb)
        {
            return -1;
        }
        for r in [r_mv, r_vb, r_rw, r_dn] {
            if ranges_overlap(r, obs_range)
                || ranges_overlap(r, mm_range)
                || ranges_overlap(r, vm_range)
            {
                return -1;
            }
        }
        // F-041: Wrap caller output pointers in `&mut [MaybeUninit<T>]` (never `&mut [T]`) so
        // uninitialized C buffers from `malloc` never violate Rust's slice validity invariant!
        let moves = slice::from_raw_parts(move_actions_ptr, n);
        let verbs = slice::from_raw_parts(verb_actions_ptr, n);
        let rewards = slice::from_raw_parts_mut(rewards_out.cast::<MaybeUninit<f32>>(), n);
        let dones = slice::from_raw_parts_mut(dones_out.cast::<MaybeUninit<u8>>(), n);
        match h.pool.step_into_uninit(moves, verbs, rewards, dones) {
            Ok(()) => 0,
            Err(_) => -1,
        }
    }))
    .unwrap_or(-1)
}

/// Returns the per-environment observation dimension (`965` for `CombatV2`, `196` for `AgV2`).
///
/// # Safety
/// `handle` must be a valid, aligned pointer from [`dst_pool_create`] (not concurrently mutated) or null.
#[no_mangle]
pub unsafe extern "C" fn dst_pool_obs_dim(handle: *const DstPoolHandle) -> u32 {
    catch_unwind(AssertUnwindSafe(|| {
        if !check_aligned(handle) {
            return 0;
        }
        handle
            .as_ref()
            .map(|h| h.pool.obs_dim() as u32)
            .unwrap_or(0)
    }))
    .unwrap_or(0)
}

/// Returns a read-only pointer to the contiguous `[num_envs, obs_dim]` float32 observation buffer.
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
            .map(|h| h.pool.obs_buffer().as_ptr())
            .unwrap_or(ptr::null())
    }))
    .unwrap_or(ptr::null())
}

/// Returns a read-only pointer to the contiguous `[num_envs, verb_dim]` uint8 verb-mask buffer.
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
            .map(|h| h.pool.verb_mask_buffer().as_ptr())
            .unwrap_or(ptr::null())
    }))
    .unwrap_or(ptr::null())
}

/// Returns a read-only pointer to the contiguous `[num_envs, move_dim]` uint8 move-mask buffer.
///
/// # Safety
/// `handle` must be a valid, aligned pointer from [`dst_pool_create`] or null.
#[no_mangle]
pub unsafe extern "C" fn dst_pool_move_mask_ptr(handle: *const DstPoolHandle) -> *const u8 {
    catch_unwind(AssertUnwindSafe(|| {
        if !check_aligned(handle) {
            return ptr::null();
        }
        handle
            .as_ref()
            .map(|h| h.pool.move_mask_buffer().as_ptr())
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
