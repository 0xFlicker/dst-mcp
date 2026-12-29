//! Flat C-ABI (`cdylib`) bridge exposing [`SimPool`] to Python/PyTorch vectorized trainers.

use std::ptr;
use std::slice;

use crate::latency::LatencyConfig;
use crate::pool::{PoolMode, SimPool, SimPoolConfig};

/// Opaque FFI handle owning a heap-allocated [`SimPool`].
pub struct DstPoolHandle {
    pool: SimPool,
}

/// Creates a new parallel `SimPool` (`mode`: `0 = CombatV2`, `1 = AgV2`).
/// Returns null on invalid parameters.
#[no_mangle]
pub extern "C" fn dst_pool_create(num_envs: u32, mode: u32, seed: u64) -> *mut DstPoolHandle {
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
}

/// Resets selected environments (`env_mask_ptr == null` resets all; `seeds_ptr == null` uses deterministic seeds).
/// Returns `0` on success, `-1` on invalid handle/error.
///
/// # Safety
/// Caller must ensure `handle` is valid and any non-null pointer spans `num_envs` elements.
#[no_mangle]
pub unsafe extern "C" fn dst_pool_reset(
    handle: *mut DstPoolHandle,
    env_mask_ptr: *const u8,
    seeds_ptr: *const u64,
) -> i32 {
    let Some(h) = handle.as_mut() else {
        return -1;
    };
    let n = h.pool.num_envs();
    let mask = if env_mask_ptr.is_null() {
        None
    } else {
        Some(slice::from_raw_parts(env_mask_ptr, n))
    };
    let seeds = if seeds_ptr.is_null() {
        None
    } else {
        Some(slice::from_raw_parts(seeds_ptr, n))
    };
    match h.pool.reset(mask, seeds) {
        Ok(()) => 0,
        Err(_) => -1,
    }
}

/// Steps all `num_envs` environments in parallel.
/// Returns `0` on success, `-1` on invalid pointer/error.
///
/// # Safety
/// Caller must ensure `handle` and all four array pointers are non-null and span `num_envs` elements.
#[no_mangle]
pub unsafe extern "C" fn dst_pool_step(
    handle: *mut DstPoolHandle,
    move_actions_ptr: *const u8,
    verb_actions_ptr: *const u8,
    rewards_out: *mut f32,
    dones_out: *mut u8,
) -> i32 {
    let Some(h) = handle.as_mut() else {
        return -1;
    };
    if move_actions_ptr.is_null()
        || verb_actions_ptr.is_null()
        || rewards_out.is_null()
        || dones_out.is_null()
    {
        return -1;
    }
    let n = h.pool.num_envs();
    let moves = slice::from_raw_parts(move_actions_ptr, n);
    let verbs = slice::from_raw_parts(verb_actions_ptr, n);
    let rewards = slice::from_raw_parts_mut(rewards_out, n);
    let dones = slice::from_raw_parts_mut(dones_out, n);
    match h.pool.step(moves, verbs, rewards, dones) {
        Ok(()) => 0,
        Err(_) => -1,
    }
}

/// Returns the per-environment observation dimension (`965` for `CombatV2`, `196` for `AgV2`).
///
/// # Safety
/// `handle` must be a valid pointer from [`dst_pool_create`] or null.
#[no_mangle]
pub unsafe extern "C" fn dst_pool_obs_dim(handle: *const DstPoolHandle) -> u32 {
    handle
        .as_ref()
        .map(|h| h.pool.obs_dim() as u32)
        .unwrap_or(0)
}

/// Returns a pointer to the contiguous `[num_envs, obs_dim]` float32 observation buffer.
///
/// # Safety
/// `handle` must be a valid pointer from [`dst_pool_create`] or null.
#[no_mangle]
pub unsafe extern "C" fn dst_pool_obs_ptr(handle: *const DstPoolHandle) -> *const f32 {
    handle
        .as_ref()
        .map(|h| h.pool.obs_buffer().as_ptr())
        .unwrap_or(ptr::null())
}

/// Returns a pointer to the contiguous `[num_envs, verb_dim]` uint8 verb-mask buffer.
///
/// # Safety
/// `handle` must be a valid pointer from [`dst_pool_create`] or null.
#[no_mangle]
pub unsafe extern "C" fn dst_pool_mask_ptr(handle: *const DstPoolHandle) -> *const u8 {
    handle
        .as_ref()
        .map(|h| h.pool.verb_mask_buffer().as_ptr())
        .unwrap_or(ptr::null())
}

/// Returns a pointer to the contiguous `[num_envs, move_dim]` uint8 move-mask buffer.
///
/// # Safety
/// `handle` must be a valid pointer from [`dst_pool_create`] or null.
#[no_mangle]
pub unsafe extern "C" fn dst_pool_move_mask_ptr(handle: *const DstPoolHandle) -> *const u8 {
    handle
        .as_ref()
        .map(|h| h.pool.move_mask_buffer().as_ptr())
        .unwrap_or(ptr::null())
}

/// Destroys a `SimPool` created by [`dst_pool_create`]. Safe to call with null.
///
/// # Safety
/// `handle` must have been returned by [`dst_pool_create`] and must not be freed twice.
#[no_mangle]
pub unsafe extern "C" fn dst_pool_destroy(handle: *mut DstPoolHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}
