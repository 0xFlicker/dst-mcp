//! `dst-rl`: Strict zero-cheat client observation adapter (`ZeroCheatView`), Lag-Comp-OFF FIFO
//! `RpcDelayQueue` driving real DST `networkclientrpc.lua` `RPC_HANDLERS`, physically isolated
//! client-sandboxed Lua policy runners for unmodified `dst-mcp` `combat_lua_runtime.lua` &
//! `ag_lua_runtime.lua`, dual-backend `MapOracle` (loopback `127.0.0.1:8768` HTTP 1:1 UNet &
//! in-Lua `MobileUNet-64`), and multi-threaded C-ABI `SimPool`.

pub mod c_abi;
pub mod error;
pub mod latency;
pub mod lua_policy;
pub mod map_oracle;
pub mod pool;
pub mod sim_bridge;
pub mod zero_cheat;

pub use c_abi::{
    dst_pool_create, dst_pool_destroy, dst_pool_mask_ptr, dst_pool_move_mask_ptr, dst_pool_obs_dim,
    dst_pool_obs_ptr, dst_pool_reset, dst_pool_step, DstPoolHandle,
};
pub use error::RlError;
pub use latency::{
    clamp_click_to_range, combat_verb, move_dir_to_vec, translate_ag_action,
    translate_combat_action, try_translate_ag_action, try_translate_combat_action, ClientRpc,
    LatencyConfig, ObsDelayRing, QueuedRpc, RpcDelayQueue, MAX_CLICK_RANGE,
};
pub use lua_policy::{
    create_isolated_client_lua, AgLuaPolicy, CombatLuaPolicy, PolicyDecision, PolicyInfo,
};
pub use map_oracle::{
    compute_geodesic_tiles, extract_frontiers_from_explorer, extract_frontiers_from_revealed,
    is_loopback_http_url, parse_map_predict_response, FrontierCandidate, HeuristicFrontierOracle,
    HttpMapUNetOracle, LuaMobileUNetOracle, MapOracle, MapPeak, MapPredictRequest,
    MapPredictResponse, OracleHeatCell, RankedFrontier, TargetPrediction, VisitedBranch,
    MAX_FRONTIERS, MAX_TARGETS,
};
pub use pool::{PoolMode, SimPool, SimPoolConfig, MAX_POOL_BUFFER_BYTES, MAX_POOL_ENVS};
pub use sim_bridge::{
    build_synthetic_anim_bin, client_rpc_to_sim_rpc, dispatch_client_rpc, extract_zero_cheat_view,
    extract_zero_cheat_view_with_memory, load_rl_anim_catalog, run_ag_sim_trial,
    run_combat_sim_trial, run_dst_save_session, run_mapunet_sim_trial, spawn_ag_sim_world,
    spawn_ag_sim_world_with_options, spawn_combat_sim_world, spawn_combat_sim_world_with_options,
    spawn_mapunet_sim_world, spawn_mapunet_sim_world_with_options, DstSaveRunConfig,
    DstSaveRunSummary, MapUNetSimSummary, SavePopulationMode, SimTrialSummary, WitnessedPoiMemory,
};
pub use zero_cheat::{
    AgV2ObsTracker, ClientCraftSnap, ClientEntitySnap, ClientHazardSnap, ClientInvItem,
    ClientInventorySnap, ClientLootSnap, ClientPlayerSnap, ClientRevealedTile, ClientWitnessedPoi,
    ClientWorldEnv, CombatV2ObsTracker, LocalObstacle, ZeroCheatView, AG_V2_ENGINE_FP,
    AG_V2_MOVE_ACTIONS, AG_V2_OBS_DIM, AG_V2_SCHEMA_HASH, AG_V2_SCHEMA_VERSION, AG_V2_VERB_ACTIONS,
    CLEARANCE_MAX_DIST, COMBAT_V2_ATTACK_SLOT_OFFSET, COMBAT_V2_ENGINE_FP,
    COMBAT_V2_LOOT_SLOT_OFFSET, COMBAT_V2_MOVE_ACTIONS, COMBAT_V2_NUM_SPECIES, COMBAT_V2_OBS_DIM,
    COMBAT_V2_SCHEMA_HASH, COMBAT_V2_SCHEMA_VERSION, COMBAT_V2_VERB_ACTIONS,
    DEFAULT_ENTITY_OBS_RANGE,
};
