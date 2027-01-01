//! `dst-rl`: Strict zero-cheat client observation adapter (`ZeroCheatView`) and **DST Native RL v1**
//! (`dst_native_v1` **v1.0 Final**) encoder, Lag-Comp-OFF FIFO `RpcDelayQueue` driving typed
//! GUID-addressed DST `networkclientrpc.lua` actions, isolated client-sandboxed Lua runtime
//! (`client_lua`) for `MapOracle` (`HttpMapUNetOracle` / `LuaMobileUNetOracle`), real DST save
//! loader (`load-save`), and the C-ABI for synthetic `SimPool` and real-Lua `MpSimPool`.

pub mod c_abi;
pub mod client_lua;
pub mod client_snapshot;
pub mod error;
pub mod latency;
pub mod map_oracle;
#[cfg(unix)]
pub mod mp_pool;
pub mod pool;
pub mod priv_obs;
pub mod real_lua_env;
pub mod sim_bridge;
pub mod zero_cheat;

pub use c_abi::{
    dst_encode_client_snapshot_json, dst_pool_create, dst_pool_create_real_lua,
    dst_pool_create_with_config, dst_pool_destroy, dst_pool_id_ptr, dst_pool_mask_ptr,
    dst_pool_obs_ptr, dst_pool_obs_spec, dst_pool_outcomes_ptr, dst_pool_priv_ptr,
    dst_pool_priv_spec, dst_pool_reset, dst_pool_step, dst_pool_step_charlie_hits_ptr,
    dst_pool_step_damage_ptr, dst_pool_step_masked, dst_pool_step_with_next_seeds, DstPoolHandle,
    DstPoolObsSpec, DstPoolPrivSpec, PoolOptions,
};
pub use client_snapshot::{
    build_zero_cheat_view_from_snapshot, encode_client_snapshot_json, ClientSnapshotDispatchMeta,
    ClientSnapshotEntity, ClientSnapshotInput, ClientSnapshotInvItem, ClientSnapshotPlayer,
    ClientSnapshotRecipe, ClientSnapshotTask, ClientSnapshotWorld, DispatchEntityEntry,
    DispatchInvEntry, DispatchRecipeEntry, MAX_CLIENT_SNAPSHOT_ENTITIES,
    MAX_CLIENT_SNAPSHOT_JSON_BYTES, MAX_CLIENT_SNAPSHOT_RECIPES,
};
pub use client_lua::{create_isolated_client_lua, json_to_lua};
pub use error::RlError;
pub use latency::{
    clamp_click_to_range, move_dir_to_vec, translate_native_action, ClientRpc, LatencyConfig,
    NativeAction, NativeVerb, ObsDelayRing, QueuedRpc, RpcDelayQueue, MAX_CLICK_RANGE,
};
pub use map_oracle::{
    compute_geodesic_tiles, extract_frontiers_from_explorer, extract_frontiers_from_revealed,
    is_loopback_http_url, parse_map_predict_response, FrontierCandidate, HeuristicFrontierOracle,
    HttpMapUNetOracle, LuaMobileUNetOracle, MapOracle, MapPeak, MapPredictRequest,
    MapPredictResponse, OracleHeatCell, RankedFrontier, TargetPrediction, VisitedBranch,
    MAX_FRONTIERS, MAX_TARGETS,
};
#[cfg(unix)]
pub use mp_pool::MpSimPool;
pub use real_lua_env::{RealLuaAssets, RealLuaEnv};
pub use pool::{PoolScenario, SimPool, SimPoolConfig, MAX_POOL_BUFFER_BYTES, MAX_POOL_ENVS};
pub use sim_bridge::{
    build_synthetic_anim_bin, client_rpc_to_sim_rpc, dispatch_client_rpc,
    extract_native_zero_cheat_view, load_rl_anim_catalog, resolve_explicit_scripts_zip,
    run_dst_save_session, run_mapunet_sim_trial, run_native_sim_trial, spawn_mapunet_sim_world,
    spawn_mapunet_sim_world_with_options, spawn_native_sim_world, DstSaveRunConfig,
    DstSaveRunSummary, MapUNetSimSummary, NativeScenario, NativeSimTrialSummary,
    SavePopulationMode, StagedTrialWorld, WitnessedPoiMemory,
};
pub use zero_cheat::{
    encode_native_v1, encode_native_v1_into, validate_native_masks, ClientEntitySnap,
    ClientInvSlot, ClientPlayerSnap, ClientRecipeSnap, ClientRevealedTile, ClientWitnessedPoi,
    ClientWorldEnv, EntitySelectMeta, EquipSlotKind, FoodTypeKind, FuelTypeKind, InvSlotKind,
    LocalObstacle, NativeActionMasks, NativeV1Encoded, PrimaryActionKind, TaskConditioning,
    TaskMode, ZeroCheatView, CLEARANCE_MAX_DIST, DEFAULT_ENTITY_OBS_RANGE, NATIVE_V1_ENT_FEAT_DIM,
    NATIVE_V1_FLAT_ID_DIM, NATIVE_V1_FLAT_MASK_DIM, NATIVE_V1_FLAT_OBS_DIM,
    NATIVE_V1_ID_ENT_ANIM_OFFSET, NATIVE_V1_ID_ENT_PREFAB_OFFSET, NATIVE_V1_ID_INV_PREFAB_OFFSET,
    NATIVE_V1_ID_REC_NAME_OFFSET, NATIVE_V1_INV_FEAT_DIM, NATIVE_V1_LIGHT_CUTOFF,
    NATIVE_V1_MASK_CRAFT_OFFSET, NATIVE_V1_MASK_INV_APPLY_INV_OFFSET,
    NATIVE_V1_MASK_INV_APPLY_WORLD_OFFSET, NATIVE_V1_MASK_INV_DROP_OFFSET,
    NATIVE_V1_MASK_INV_EQUIP_OFFSET, NATIVE_V1_MASK_INV_USE_OFFSET, NATIVE_V1_MASK_MOVE_OFFSET,
    NATIVE_V1_MASK_VERB_OFFSET, NATIVE_V1_MASK_WORLD_PRIMARY_OFFSET,
    NATIVE_V1_MASK_WORLD_SECONDARY_OFFSET, NATIVE_V1_MAX_ENT_SLOTS, NATIVE_V1_MAX_INV_SLOTS,
    NATIVE_V1_MAX_REC_SLOTS, NATIVE_V1_MOVE_ACTIONS, NATIVE_V1_OBS_ENT_OFFSET,
    NATIVE_V1_OBS_INV_OFFSET, NATIVE_V1_OBS_REC_OFFSET, NATIVE_V1_OBS_SELF_OFFSET,
    NATIVE_V1_RAY_RANGE, NATIVE_V1_REC_FEAT_DIM, NATIVE_V1_SCHEMA_VERSION, NATIVE_V1_SELF_DIM,
    NATIVE_V1_VERB_ACTIONS, SANDSTORM_VISION_RANGE_SQ,
};
