//! `dst-sim-cli`: CLI runner for Combat RL trials, Ancient Guardian trials, MapUNet frontier
//! exploration trials, vectorized pool benchmarks, and truth-gate checks.

use std::path::PathBuf;
use std::time::Instant;

use clap::{Parser, Subcommand, ValueEnum};
use dst_core::{Guid, Vec3, PLAYER_REVEAL_RADIUS};
use dst_rl::{
    combat_verb, create_isolated_client_lua, is_loopback_http_url, parse_map_predict_response,
    run_ag_sim_trial, run_combat_sim_trial, run_dst_save_session, run_mapunet_sim_trial,
    spawn_ag_sim_world_with_options, spawn_combat_sim_world_with_options,
    spawn_mapunet_sim_world_with_options, try_translate_ag_action, try_translate_combat_action,
    AgLuaPolicy, AgV2ObsTracker, ClientEntitySnap, ClientHazardSnap, ClientLootSnap, ClientRpc,
    CombatLuaPolicy, CombatV2ObsTracker, DstSaveRunConfig, HeuristicFrontierOracle,
    HttpMapUNetOracle, LatencyConfig, LocalObstacle, LuaMobileUNetOracle, MapOracle,
    MapPredictRequest, ObsDelayRing, PoolMode, RpcDelayQueue, SavePopulationMode, SimPool,
    SimPoolConfig, ZeroCheatView, AG_V2_MOVE_ACTIONS, AG_V2_OBS_DIM, AG_V2_VERB_ACTIONS,
    COMBAT_V2_MOVE_ACTIONS, COMBAT_V2_OBS_DIM, COMBAT_V2_VERB_ACTIONS,
};
use dst_world::{
    world_tiles, GroundCreep, LightEmitter, LightWorld, MapExplorer, NpzMapData, RoadManager,
    ShardKind, WorldMap, WorldSource, TAXONOMY_HASH,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum CliShard {
    Surface,
    Caves,
}

impl From<CliShard> for ShardKind {
    fn from(value: CliShard) -> Self {
        match value {
            CliShard::Surface => ShardKind::Surface,
            CliShard::Caves => ShardKind::Caves,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum CliPopulation {
    Roi,
    Full,
}

impl From<CliPopulation> for SavePopulationMode {
    fn from(value: CliPopulation) -> Self {
        match value {
            CliPopulation::Roi => SavePopulationMode::Roi,
            CliPopulation::Full => SavePopulationMode::Full,
        }
    }
}

fn parse_positive_finite_f32(raw: &str) -> Result<f32, String> {
    let val: f32 = raw
        .parse()
        .map_err(|e| format!("invalid float {raw:?}: {e}"))?;
    if !val.is_finite() || val <= 0.0 {
        return Err(format!("must be finite and > 0.0, got {val}"));
    }
    Ok(val)
}

#[derive(Parser)]
#[command(name = "dst-sim-cli", about = "DST Rust Sim RL & MapUNet Trial Runner")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run a zero-cheat `combat_v2` trial using unmodified `combat_lua_runtime.lua`.
    CombatTrial {
        #[arg(long)]
        runtime: PathBuf,
        #[arg(long)]
        weights: PathBuf,
        /// Optional DST `scripts.zip` to run against full authoritative `dst_sim::Simulation`.
        #[arg(long)]
        scripts_zip: Option<PathBuf>,
        /// Optional installed DST `data/` directory (requires `--scripts-zip`; falls back to
        /// `DST_DATA_DIR` env var when `--scripts-zip` is provided without `--data-dir`).
        #[arg(long, requires = "scripts_zip")]
        data_dir: Option<PathBuf>,
        /// Optional `.dstreplay` output path (used with `--scripts-zip`).
        #[arg(long)]
        replay: Option<PathBuf>,
        #[arg(long, default_value_t = 30)]
        steps: u32,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 0.0)]
        rtt_ms: f32,
    },
    /// Run a zero-cheat `ag_v2` trial using unmodified `ag_lua_runtime.lua`.
    AgTrial {
        #[arg(long)]
        runtime: PathBuf,
        #[arg(long)]
        weights: PathBuf,
        /// Optional DST `scripts.zip` to run against full authoritative `dst_sim::Simulation`.
        #[arg(long)]
        scripts_zip: Option<PathBuf>,
        /// Optional installed DST `data/` directory (requires `--scripts-zip`; falls back to
        /// `DST_DATA_DIR` env var when `--scripts-zip` is provided without `--data-dir`).
        #[arg(long, requires = "scripts_zip")]
        data_dir: Option<PathBuf>,
        /// Optional `.dstreplay` output path (used with `--scripts-zip`).
        #[arg(long)]
        replay: Option<PathBuf>,
        #[arg(long, default_value_t = 30)]
        steps: u32,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 0.0)]
        rtt_ms: f32,
    },
    /// Run a fog-gated MapUNet frontier prediction trial on a `.npz` map.
    MapunetTrial {
        #[arg(long)]
        npz: PathBuf,
        /// Optional DST `scripts.zip` to walk real Wilson via `dst_sim::Simulation`.
        #[arg(long)]
        scripts_zip: Option<PathBuf>,
        /// Optional installed DST `data/` directory (requires `--scripts-zip`; falls back to
        /// `DST_DATA_DIR` env var when `--scripts-zip` is provided without `--data-dir`).
        #[arg(long, requires = "scripts_zip")]
        data_dir: Option<PathBuf>,
        /// Optional `.dstreplay` output path (used with `--scripts-zip`).
        #[arg(long)]
        replay: Option<PathBuf>,
        /// Optional directory containing `map_unet_client.lua` + `map_unet_{surface,caves}.lua`.
        #[arg(long)]
        lua_dir: Option<PathBuf>,
        /// Optional loopback HTTP MapUNet URL (e.g. `http://127.0.0.1:8768`).
        #[arg(long)]
        http_url: Option<String>,
        #[arg(long, default_value = "poi_pigking")]
        target: String,
        #[arg(long, default_value_t = 20)]
        steps: u32,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 0.0)]
        rtt_ms: f32,
    },
    /// Load a real DST Overworld or Caves save snapshot (read-only), step simulation, and
    /// optionally record a `DSTRPL01` v2 `.dstreplay` ready for `dst-viewer serve`.
    LoadSave {
        /// Path to a real DST `Master` or `Caves` session snapshot file (opened read-only).
        #[arg(long)]
        save: PathBuf,
        /// Optional path to a real DST `SerializeUserSession` player save file (opened read-only).
        #[arg(long)]
        player: Option<PathBuf>,
        /// Target shard (`surface` or `caves`).
        #[arg(long, value_enum, default_value_t = CliShard::Surface)]
        shard: CliShard,
        /// Path to installed DST `scripts.zip`.
        #[arg(long)]
        scripts_zip: PathBuf,
        /// Optional installed DST `data/` directory (falls back to `DST_DATA_DIR` env var).
        #[arg(long)]
        data_dir: Option<PathBuf>,
        /// Entity hydration scope (`roi` crops around player/portal anchor; `full` hydrates entire shard).
        #[arg(long, value_enum, default_value_t = CliPopulation::Roi)]
        population: CliPopulation,
        /// Circular ROI crop radius in world units (finite, > 0.0; used when `--population roi`).
        #[arg(long, default_value_t = 64.0, allow_hyphen_values = true, value_parser = parse_positive_finite_f32)]
        roi_radius: f32,
        /// Number of 30 Hz simulation ticks to advance (`0` inspects & snapshots initial frame).
        #[arg(long, default_value_t = 60)]
        steps: u32,
        /// Deterministic simulation seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Spawn and equip a lit lantern on Wilson (recommended for night/Caves saves).
        #[arg(long, default_value_t = false)]
        equip_lantern: bool,
        /// Optional `.dstreplay` (`DSTRPL01` v2) output path ready for `dst-viewer serve`.
        #[arg(long)]
        replay: Option<PathBuf>,
    },
    /// Benchmark multi-threaded `SimPool` throughput.
    Bench {
        #[arg(long, default_value_t = 16)]
        envs: usize,
        #[arg(long, default_value_t = 500)]
        steps: u32,
        #[arg(long, default_value = "combat")]
        mode: String,
    },
    /// Run offline truth-gate self-checks (zero-cheat projection, Lag-Comp-OFF FIFO, encoders).
    TruthGate,
}

fn main() {
    let cli = Cli::parse();
    if let Err(err) = run(cli) {
        eprintln!("dst-sim-cli error: {err}");
        std::process::exit(1);
    }
}

fn run(cli: Cli) -> Result<(), Box<dyn std::error::Error>> {
    match cli.command {
        Commands::CombatTrial {
            runtime,
            weights,
            scripts_zip,
            data_dir,
            replay,
            steps,
            seed,
            rtt_ms,
        } => {
            let policy = CombatLuaPolicy::load(&runtime, &weights)?;
            let latency = LatencyConfig {
                rtt_mean_ms: rtt_ms,
                rtt_jitter_ms: if rtt_ms > 0.0 { 25.0 } else { 0.0 },
                obs_delay_ticks: 0,
            };
            if let Some(zip_path) = scripts_zip {
                let (mut sim, pg) = spawn_combat_sim_world_with_options(
                    &zip_path,
                    data_dir.as_deref(),
                    false,
                    seed,
                    replay,
                )?;
                let sum = run_combat_sim_trial(&mut sim, pg, &policy, latency, seed, steps, 2)?;
                println!(
                    "combat-trial [dst-sim] complete: schema={} steps={} ticks={} rpcs={}/{} hp={:.1}->{:.1} pos=({:.2},{:.2}) mean_policy={:.2}ms",
                    sum.policy_schema,
                    sum.steps_run,
                    sum.ticks_run,
                    sum.rpcs_delivered,
                    sum.rpcs_enqueued,
                    sum.player_start_hp,
                    sum.player_end_hp,
                    sum.player_end_pos[0],
                    sum.player_end_pos[1],
                    sum.mean_policy_ms
                );
                return Ok(());
            }
            let mut pool = SimPool::new(SimPoolConfig {
                num_envs: 1,
                mode: PoolMode::CombatV2,
                base_seed: seed,
                ticks_per_step: 2,
                max_episode_steps: steps,
                latency,
            })?;
            policy.reset()?;
            let mut total_reward = 0.0f32;
            let mut moves = [0u8; 1];
            let mut verbs = [0u8; 1];
            let mut rews = [0.0f32; 1];
            let mut dones = [0u8; 1];
            for _ in 0..steps {
                let view = pool.env_view(0).unwrap();
                let dec = policy.step_frame(view, &[])?;
                moves[0] = dec.move_dir;
                verbs[0] = dec.verb;
                pool.step(&moves, &verbs, &mut rews, &mut dones)?;
                total_reward += rews[0];
                if dones[0] != 0 {
                    break;
                }
            }
            println!(
                "combat-trial complete: schema={} steps={} reward={:.3}",
                policy.info().schema_version,
                steps,
                total_reward
            );
        }
        Commands::AgTrial {
            runtime,
            weights,
            scripts_zip,
            data_dir,
            replay,
            steps,
            seed,
            rtt_ms,
        } => {
            let policy = AgLuaPolicy::load(&runtime, &weights)?;
            let latency = LatencyConfig {
                rtt_mean_ms: rtt_ms,
                rtt_jitter_ms: if rtt_ms > 0.0 { 25.0 } else { 0.0 },
                obs_delay_ticks: 0,
            };
            if let Some(zip_path) = scripts_zip {
                let (mut sim, pg) = spawn_ag_sim_world_with_options(
                    &zip_path,
                    data_dir.as_deref(),
                    false,
                    seed,
                    replay,
                )?;
                let sum = run_ag_sim_trial(&mut sim, pg, &policy, latency, seed, steps, 2)?;
                println!(
                    "ag-trial [dst-sim] complete: schema={} steps={} ticks={} rpcs={}/{} hp={:.1}->{:.1} pos=({:.2},{:.2}) mean_policy={:.2}ms",
                    sum.policy_schema,
                    sum.steps_run,
                    sum.ticks_run,
                    sum.rpcs_delivered,
                    sum.rpcs_enqueued,
                    sum.player_start_hp,
                    sum.player_end_hp,
                    sum.player_end_pos[0],
                    sum.player_end_pos[1],
                    sum.mean_policy_ms
                );
                return Ok(());
            }
            let mut pool = SimPool::new(SimPoolConfig {
                num_envs: 1,
                mode: PoolMode::AgV2,
                base_seed: seed,
                ticks_per_step: 2,
                max_episode_steps: steps,
                latency,
            })?;
            policy.reset()?;
            let mut moves = [0u8; 1];
            let mut verbs = [0u8; 1];
            let mut rews = [0.0f32; 1];
            let mut dones = [0u8; 1];
            for _ in 0..steps {
                let view = pool.env_view(0).unwrap();
                let dec = policy.step_frame(view, &[])?;
                moves[0] = dec.move_dir;
                verbs[0] = dec.verb;
                pool.step(&moves, &verbs, &mut rews, &mut dones)?;
                if dones[0] != 0 {
                    break;
                }
            }
            println!(
                "ag-trial complete: schema={} steps={}",
                policy.info().schema_version,
                steps
            );
        }
        Commands::MapunetTrial {
            npz,
            scripts_zip,
            data_dir,
            replay,
            lua_dir,
            http_url,
            target,
            steps,
            seed,
            rtt_ms,
        } => {
            if let Some(zip_path) = scripts_zip {
                let (mut sim, pg) = spawn_mapunet_sim_world_with_options(
                    &zip_path,
                    data_dir.as_deref(),
                    false,
                    &npz,
                    seed,
                    replay,
                )?;
                let latency = LatencyConfig {
                    rtt_mean_ms: rtt_ms,
                    rtt_jitter_ms: if rtt_ms > 0.0 { 25.0 } else { 0.0 },
                    obs_delay_ticks: 0,
                };
                let mut oracle: Box<dyn MapOracle> = if let Some(url) = http_url {
                    Box::new(HttpMapUNetOracle::new(url, 5)?)
                } else if let Some(dir) = lua_dir {
                    Box::new(LuaMobileUNetOracle::load(&dir)?)
                } else {
                    Box::new(HeuristicFrontierOracle)
                };
                let sum = run_mapunet_sim_trial(
                    &mut sim,
                    pg,
                    oracle.as_mut(),
                    &target,
                    latency,
                    seed,
                    steps,
                    6,
                    5,
                )?;
                println!(
                    "mapunet-trial [dst-sim] complete: backend={} shard={} queries={} revealed={}->{} travel={:.2}u",
                    sum.backend,
                    sum.shard,
                    sum.oracle_queries,
                    sum.revealed_tiles_start,
                    sum.revealed_tiles_end,
                    sum.travel_distance_u
                );
                return Ok(());
            }
            let data = NpzMapData::load(&npz)?;
            let mut world = dst_world::load_world(&WorldSource::MapDatasetNpz {
                npz_path: npz,
                seed,
            })?;
            world
                .map_explorer
                .reveal_area(&world.map, world.spawn_pos, PLAYER_REVEAL_RADIUS);
            let lights = if data.shard == ShardKind::Caves {
                let mut lw = LightWorld::new_dark();
                lw.upsert_emitter(LightEmitter {
                    guid: Guid(1),
                    enabled: true,
                    pos: world.spawn_pos,
                    radius: 4.5,
                    intensity: 0.75,
                    falloff: 0.5,
                    colour: [1.0, 0.9, 0.75],
                    disable_on_scene_removal: true,
                });
                lw
            } else {
                LightWorld::new()
            };
            let pois_ref: Vec<(Vec3, &str)> = world
                .entities
                .iter()
                .map(|e| (e.pos, e.prefab.as_str()))
                .collect();
            // F-004: Use strictly distance- + light- + fog-gated witnessed POI projection rather
            // than projecting every authoritative world entity standing on a revealed tile.
            let (revealed_tiles, witnessed_pois) = ZeroCheatView::collect_witnessed_map_state(
                &world.map,
                &world.roads,
                &world.map_explorer,
                &lights,
                world.spawn_pos,
                PLAYER_REVEAL_RADIUS,
                &pois_ref,
            );
            let mut view = ZeroCheatView::default();
            view.player.x = world.spawn_pos.x;
            view.player.z = world.spawn_pos.z;
            view.revealed_tiles = revealed_tiles;
            view.witnessed_pois = witnessed_pois;

            let req = MapPredictRequest::from_delayed_view(
                data.shard,
                world.map.width,
                world.map.height,
                &view,
                vec![target.clone()],
            )
            .with_top_k(5)
            .with_oracle_overlay(true);
            let resp = if let Some(url) = http_url {
                let mut oracle = HttpMapUNetOracle::new(url, 5)?;
                oracle.predict(&req)?
            } else if let Some(dir) = lua_dir {
                let mut oracle = LuaMobileUNetOracle::load(&dir)?;
                oracle.predict(&req)?
            } else {
                let mut oracle = HeuristicFrontierOracle;
                oracle.predict(&req)?
            };
            let top_frontiers = resp
                .predictions
                .get(&target)
                .map(|p| p.ranked_frontiers.len())
                .unwrap_or(0);
            println!(
                "mapunet-trial complete: backend={} shard={} revealed={} frontiers={} latency_ms={:.2}",
                resp.backend, resp.shard, resp.revealed_tiles, top_frontiers, resp.latency_ms
            );
        }
        Commands::LoadSave {
            save,
            player,
            shard,
            scripts_zip,
            data_dir,
            population,
            roi_radius,
            steps,
            seed,
            equip_lantern,
            replay,
        } => {
            let cfg = DstSaveRunConfig {
                save_path: save,
                player_path: player,
                shard: shard.into(),
                scripts_zip,
                data_dir,
                require_real_anims: false,
                population: population.into(),
                roi_radius,
                steps,
                seed,
                equip_lantern,
                replay_path: replay,
            };
            let sum = run_dst_save_session(&cfg)?;
            let shard_name = match sum.shard {
                ShardKind::Surface => "surface",
                ShardKind::Caves => "caves",
                ShardKind::Arena => "arena",
            };
            let pop_desc = match cfg.population {
                SavePopulationMode::Roi => format!("roi(r={:.1}u)", cfg.roi_radius),
                SavePopulationMode::Full => "full".to_owned(),
            };
            println!(
                "load-save complete: shard={} dims={}x{} session={} population={} ticks={}",
                shard_name,
                sum.width,
                sum.height,
                if sum.session_identifier.is_empty() {
                    "-"
                } else {
                    sum.session_identifier.as_str()
                },
                pop_desc,
                sum.ticks_run,
            );
            println!(
                "  clock: cycles={} phase={} season={}",
                sum.world_cycles, sum.world_phase, sum.world_season
            );
            println!(
                "  entities: source={} cropped={} hydrated={} (full_prefabs={} lightweight_records={})",
                sum.total_source_entities,
                sum.cropped_source_entities,
                sum.hydrated_entities,
                sum.full_prefabs,
                sum.lightweight_records,
            );
            println!(
                "  player_session: loaded={} identity_verified={} prefab={} spawned={} hp_restored={} saved_ghost={} recorded_maps={}/{} unmatched_maps={} inflated_bytes={} restored_fog_tiles={} seeable_tiles={}->{}",
                sum.player_session_loaded,
                sum.player_session_identity_verified,
                sum.player_prefab.as_deref().unwrap_or("-"),
                sum.spawned_prefab,
                sum.player_hp_restored,
                sum.player_saved_is_ghost,
                sum.recorded_maps_matched,
                sum.recorded_maps_total,
                sum.recorded_maps_unmatched,
                sum.recorded_map_inflated_bytes,
                sum.restored_fog_tiles,
                sum.seeable_tiles_start,
                sum.seeable_tiles_end,
            );
            println!(
                "  wilson: pos=({:.2},{:.2},{:.2})->({:.2},{:.2},{:.2}) hp={:.1}->{:.1} lantern={} lantern_light_guid={}",
                sum.player_start_pos[0],
                sum.player_start_pos[1],
                sum.player_start_pos[2],
                sum.player_end_pos[0],
                sum.player_end_pos[1],
                sum.player_end_pos[2],
                sum.player_start_hp,
                sum.player_end_hp,
                sum.lantern_equipped,
                sum.lantern_light_guid
                    .map(|g| g.0.to_string())
                    .unwrap_or_else(|| "-".to_owned()),
            );
            if let Some(ref rpath) = sum.replay_path {
                println!("  replay: {}", rpath.display());
            }
        }
        Commands::Bench { envs, steps, mode } => {
            let pool_mode = if mode.eq_ignore_ascii_case("ag") {
                PoolMode::AgV2
            } else {
                PoolMode::CombatV2
            };
            let mut pool = SimPool::new(SimPoolConfig {
                num_envs: envs,
                mode: pool_mode,
                base_seed: 1,
                ticks_per_step: 2,
                max_episode_steps: steps + 10,
                latency: LatencyConfig::headless_zero(),
            })?;
            let moves = vec![1u8; envs];
            let verbs = vec![0u8; envs];
            let mut rews = vec![0.0f32; envs];
            let mut dones = vec![0u8; envs];
            let t0 = Instant::now();
            for _ in 0..steps {
                pool.step(&moves, &verbs, &mut rews, &mut dones)?;
            }
            let elapsed = t0.elapsed().as_secs_f64();
            let total_ticks = (envs as f64) * (steps as f64) * 2.0;
            let sim_secs = total_ticks / 30.0;
            println!(
                "bench: envs={} steps={} wall={:.4}s throughput={:.0} ticks/s ({:.1}x RT)",
                envs,
                steps,
                elapsed,
                total_ticks / elapsed.max(1e-9),
                sim_secs / elapsed.max(1e-9)
            );
        }
        Commands::TruthGate => {
            run_truth_gate_checks()?;
        }
    }
    Ok(())
}

fn check_gate(name: &str, f: impl FnOnce() -> Result<(), String>) -> Result<(), String> {
    match f() {
        Ok(()) => {
            println!("[PASS] {name}");
            Ok(())
        }
        Err(reason) => {
            eprintln!("[FAIL] {name}: {reason}");
            Err(format!("truth-gate check '{name}' failed: {reason}"))
        }
    }
}

fn run_truth_gate_checks() -> Result<(), Box<dyn std::error::Error>> {
    let mut failures = Vec::new();

    // 1. 16-ray clearance open + obstacle occlusion
    if let Err(e) = check_gate("clearance_rays", || {
        let map = WorldMap::new(16, 16, world_tiles::GRASS);
        let open = ZeroCheatView::compute_clr16(&map, 0.0, 0.0, &[]);
        if !open.iter().all(|&d| (d - 12.0).abs() < 1e-4) {
            return Err(format!("open grass clearance != 12.0: {open:?}"));
        }
        let obs = [LocalObstacle {
            x: 3.0,
            z: 0.0,
            radius: 1.0,
        }];
        let blocked = ZeroCheatView::compute_clr16(&map, 0.0, 0.0, &obs);
        if blocked[0] > 2.0 || (blocked[8] - 12.0).abs() > 1e-4 {
            return Err(format!(
                "obstacle ray mismatch: +X={} -X={}",
                blocked[0], blocked[8]
            ));
        }
        Ok(())
    }) {
        failures.push(e);
    }

    // 2. Zero-cheat darkness & invisible entity exclusion across encoders & JSON frames (F-006)
    if let Err(e) = check_gate("zero_cheat_darkness_exclusion", || {
        let map = WorldMap::new(32, 32, world_tiles::TILES);
        let roads = RoadManager::new();
        let creep = GroundCreep::new(32, 32);
        let dark = LightWorld::new_dark();
        let mut view = ZeroCheatView::default();
        view.world.is_caves = true;
        view.world.shard = "caves".to_owned();
        view.mobs.push(ClientEntitySnap {
            guid: Guid(501),
            prefab: "minotaur".to_owned(),
            x: 8.0,
            y: 0.0,
            z: 2.0,
            vx: -3.0,
            vz: 1.0,
            rot_rad: 1.0,
            phys_radius: 1.75,
            anim: "walk_loop".to_owned(),
            anim_frame: 4,
            tags: vec!["epic".to_owned(), "hostile".to_owned()],
            light_radius: 0.0,
            is_hostile: true,
            is_targeting_player: true,
            is_attacking: true,
            is_burning: false,
            is_sleeping: false,
            is_dead: false,
            can_see: false,
            can_attack: true,
        });
        view.pillars.push(ClientEntitySnap {
            guid: Guid(502),
            prefab: "pillar_ruins".to_owned(),
            x: 6.0,
            y: 0.0,
            z: 6.0,
            vx: 0.0,
            vz: 0.0,
            rot_rad: 0.0,
            phys_radius: 1.5,
            anim: "idle".to_owned(),
            anim_frame: 0,
            tags: vec!["pillar".to_owned()],
            light_radius: 0.0,
            is_hostile: false,
            is_targeting_player: false,
            is_attacking: false,
            is_burning: false,
            is_sleeping: false,
            is_dead: false,
            can_see: false,
            can_attack: false,
        });
        view.loot.push(ClientLootSnap {
            guid: Guid(503),
            prefab: "pigskin".to_owned(),
            x: 5.0,
            y: 0.0,
            z: 0.0,
            stack_size: 1,
            can_see: false,
        });

        // Direct encoding of a view with `can_see == false` MUST zero all mob/pillar/loot slots.
        let mut obs_c = [0.0f32; COMBAT_V2_OBS_DIM];
        let mut mm_c = [0u8; COMBAT_V2_MOVE_ACTIONS];
        let mut vm_c = [0u8; COMBAT_V2_VERB_ACTIONS];
        view.encode_combat_v2(&mut obs_c, &mut mm_c, &mut vm_c);
        if obs_c[85..901].iter().any(|&v| v != 0.0) {
            return Err("combat_v2 leaked invisible mob/hazard/loot into obs[85..901]".to_owned());
        }
        if vm_c[20..44].iter().any(|&m| m != 0) {
            return Err("combat_v2 enabled attack/loot mask for invisible entities".to_owned());
        }
        let mut obs_a = [0.0f32; AG_V2_OBS_DIM];
        let mut mm_a = [0u8; AG_V2_MOVE_ACTIONS];
        let mut vm_a = [0u8; AG_V2_VERB_ACTIONS];
        view.encode_ag_v2(&mut obs_a, &mut mm_a, &mut vm_a);
        if obs_a[36..194].iter().any(|&v| v != 0.0) || (obs_a[195] - 2.0).abs() > 1e-4 {
            return Err("ag_v2 leaked invisible AG/pillar/entity into obs[36..196]".to_owned());
        }
        let cj = view.to_combat_frame_json(&[]);
        if !cj["mobs"].as_array().is_none_or(|a| a.is_empty())
            || !cj["loot"].as_array().is_none_or(|a| a.is_empty())
        {
            return Err("to_combat_frame_json leaked invisible entities".to_owned());
        }
        let aj = view.to_ag_frame_json("gate", &[]);
        if !aj["ag"].is_null()
            || !aj["pillars"].as_array().is_none_or(|a| a.is_empty())
        {
            return Err("to_ag_frame_json leaked invisible AG or pillar".to_owned());
        }

        // Refresh against dark LightWorld also drops all unlit entities.
        view.mobs[0].can_see = true;
        view.refresh_world_sensors(ShardKind::Caves, &map, &roads, &creep, &dark, &[]);
        if !view.mobs.is_empty() || !view.pillars.is_empty() || !view.loot.is_empty() {
            return Err("refresh_world_sensors retained unlit entities in darkness".to_owned());
        }
        Ok(())
    }) {
        failures.push(e);
    }

    // 3. Fog-of-war gating (MapExplorer + MapPredictRequest::from_delayed_view)
    if let Err(e) = check_gate("fog_of_war_gating", || {
        let map = WorldMap::new(32, 32, world_tiles::GRASS);
        let roads = RoadManager::new();
        let mut explorer = MapExplorer::new(32, 32);
        explorer.reveal_area(&map, Vec3::ZERO, 12.0);
        let pois = vec![
            (Vec3::new(4.0, 0.0, 0.0), "pighouse"),
            (Vec3::new(48.0, 0.0, 0.0), "pigking"),
        ];
        let (rev, wit) = ZeroCheatView::collect_fog_gated_map_state(&map, &roads, &explorer, &pois);
        if wit.len() != 1 || wit[0].prefab != "pighouse" {
            return Err(format!("fog leaked hidden POI: {wit:?}"));
        }
        if rev.iter().any(|t| !explorer.is_tile_seeable(i32::from(t.tx), i32::from(t.ty))) {
            return Err("unrevealed tile leaked into revealed_tiles".to_owned());
        }
        let view = ZeroCheatView {
            revealed_tiles: rev,
            witnessed_pois: wit,
            ..Default::default()
        };
        let req = MapPredictRequest::from_delayed_view(
            ShardKind::Surface,
            map.width,
            map.height,
            &view,
            vec!["poi_pigking".to_owned()],
        );
        if req.frontiers.is_empty() {
            return Err("expected boundary frontiers from delayed revealed tiles".to_owned());
        }
        Ok(())
    }) {
        failures.push(e);
    }

    // 4. Lag-Comp-OFF FIFO monotonicity + sim-tick ObsDelayRing scheduling (F-009)
    if let Err(e) = check_gate("lag_comp_off_fifo_and_obs_ring", || {
        let mut q = RpcDelayQueue::new(
            LatencyConfig {
                rtt_mean_ms: 150.0,
                rtt_jitter_ms: 50.0,
                obs_delay_ticks: 3,
            },
            99,
        );
        let mut prev = 0u64;
        for t in 0..80u64 {
            let d = q.enqueue(t, ClientRpc::DirectWalking { dx: 1.0, dz: 0.0 });
            if d < prev || d < t {
                return Err(format!("FIFO violation at tick {t}: deliver={d} prev={prev}"));
            }
            prev = d;
        }
        // Odd delay 3 at decision stride 2 must return exact `tick - 3`.
        let mut ring = ObsDelayRing::new(3);
        for t in 0..=10u64 {
            ring.push(t, t);
            if t % 2 == 0 {
                let got = *ring.read_at(t).ok_or("empty ObsDelayRing")?;
                let want = t.saturating_sub(3);
                if got != want {
                    return Err(format!("tick {t}: expected obs tick {want}, got {got}"));
                }
            }
        }
        Ok(())
    }) {
        failures.push(e);
    }

    // 5. Pool authoritative-vs-delayed separation & exact tick-boundary delivery (F-007, F-008, F-010)
    if let Err(e) = check_gate("pool_auth_separation_and_tick_boundary", || {
        // Walking > 34u away hides mob from view without falsely terminating episode.
        let mut pool_far = SimPool::new(SimPoolConfig {
            num_envs: 1,
            mode: PoolMode::CombatV2,
            base_seed: 11,
            ticks_per_step: 2,
            max_episode_steps: 200,
            latency: LatencyConfig::headless_zero(),
        })
        .map_err(|e| e.to_string())?;
        let mut r = [0.0f32; 1];
        let mut d = [0u8; 1];
        for _ in 0..105 {
            pool_far
                .step(&[9], &[0], &mut r, &mut d)
                .map_err(|e| e.to_string())?;
            if d[0] != 0 {
                return Err("episode terminated prematurely when walking away from living mob".to_owned());
            }
        }
        if !pool_far.env_view(0).unwrap().mobs.is_empty() {
            return Err("mob beyond 34u should not remain in visible env_view".to_owned());
        }
        if pool_far.eval_alive_mob_count(0) != Some(1) {
            return Err("authoritative living mob should still be alive when out of sight".to_owned());
        }

        // Fixed command stream produces identical authoritative trajectory for obs_delay=0 vs 3.
        let mut p0 = SimPool::new(SimPoolConfig {
            num_envs: 1,
            mode: PoolMode::CombatV2,
            base_seed: 22,
            ticks_per_step: 2,
            max_episode_steps: 50,
            latency: LatencyConfig {
                rtt_mean_ms: 0.0,
                rtt_jitter_ms: 0.0,
                obs_delay_ticks: 0,
            },
        })
        .map_err(|e| e.to_string())?;
        let mut p3 = SimPool::new(SimPoolConfig {
            num_envs: 1,
            mode: PoolMode::CombatV2,
            base_seed: 22,
            ticks_per_step: 2,
            max_episode_steps: 50,
            latency: LatencyConfig {
                rtt_mean_ms: 0.0,
                rtt_jitter_ms: 0.0,
                obs_delay_ticks: 3,
            },
        })
        .map_err(|e| e.to_string())?;
        for step in 0..10u8 {
            let mv = [1 + (step % 4)];
            p0.step(&mv, &[0], &mut r, &mut d).map_err(|e| e.to_string())?;
            p3.step(&mv, &[0], &mut r, &mut d).map_err(|e| e.to_string())?;
            let pos0 = p0.eval_player_pos(0).unwrap();
            let pos3 = p3.eval_player_pos(0).unwrap();
            if (pos0.0 - pos3.0).abs() > 1e-5 || (pos0.1 - pos3.1).abs() > 1e-5 {
                return Err(format!(
                    "obs_delay corrupted authoritative trajectory at step {step}: {pos0:?} vs {pos3:?}"
                ));
            }
        }

        // Exact tick-boundary delivery for delays 0, 1, 2 ticks (1 tick per step).
        let mut first_move_tick = [0usize; 3];
        for (delay_ticks, slot) in first_move_tick.iter_mut().enumerate() {
            let rtt_ms = (delay_ticks as f32) * (1000.0 / 30.0);
            let mut p = SimPool::new(SimPoolConfig {
                num_envs: 1,
                mode: PoolMode::CombatV2,
                base_seed: 33,
                ticks_per_step: 1,
                max_episode_steps: 20,
                latency: LatencyConfig {
                    rtt_mean_ms: rtt_ms,
                    rtt_jitter_ms: 0.0,
                    obs_delay_ticks: 0,
                },
            })
            .map_err(|e| e.to_string())?;
            for s in 0..5usize {
                p.step(&[1], &[0], &mut r, &mut d).map_err(|e| e.to_string())?;
                if p.eval_player_pos(0).unwrap().0 > 1e-4 {
                    *slot = s;
                    break;
                }
            }
        }
        if first_move_tick != [0, 1, 2] {
            return Err(format!(
                "RPC tick-boundary mismatch for delays 0/1/2: got {first_move_tick:?}"
            ));
        }
        Ok(())
    }) {
        failures.push(e);
    }

    // 6. Canonical CombatV2 (965D) + AgV2 (196D) layouts, verbs, and target_id validation (F-011..F-014)
    if let Err(e) = check_gate("canonical_encoders_and_verbs", || {
        let mut view = ZeroCheatView::default();
        view.player.hands = Some("axe".to_owned());
        view.player.inv.has_lantern_carried = true;
        view.player.inv.lantern_pct = 0.8;
        view.player.inv.quick_heal_cnt = 1;
        view.player.inv.panflute_uses = 3;
        view.clr16 = [12.0; 16];
        view.clr8 = [12.0; 8];
        view.mobs.push(ClientEntitySnap {
            guid: Guid(100),
            prefab: "spider".to_owned(),
            x: 10.0,
            y: 0.0,
            z: 0.0,
            vx: 0.0,
            vz: 0.0,
            rot_rad: 0.0,
            phys_radius: 0.5,
            anim: "idle".to_owned(),
            anim_frame: 0,
            tags: vec!["hostile".to_owned()],
            light_radius: 0.0,
            is_hostile: true,
            is_targeting_player: false,
            is_attacking: false,
            is_burning: false,
            is_sleeping: false,
            is_dead: false,
            can_see: true,
            can_attack: true,
        });
        view.mobs.push(ClientEntitySnap {
            guid: Guid(150),
            prefab: "tallbird".to_owned(),
            x: 5.0,
            y: 0.0,
            z: 0.0,
            vx: 0.0,
            vz: 0.0,
            rot_rad: 0.0,
            phys_radius: 0.6,
            anim: "walk_loop".to_owned(),
            anim_frame: 1,
            tags: vec!["hostile".to_owned()],
            light_radius: 0.0,
            is_hostile: true,
            is_targeting_player: true,
            is_attacking: false,
            is_burning: false,
            is_sleeping: false,
            is_dead: false,
            can_see: true,
            can_attack: true,
        });
        view.mobs.push(ClientEntitySnap {
            guid: Guid(200),
            prefab: "minotaur".to_owned(),
            x: 4.0,
            y: 0.0,
            z: 0.0,
            vx: 0.0,
            vz: 0.0,
            rot_rad: 0.0,
            phys_radius: 1.75,
            anim: "jump_atk_pre".to_owned(),
            anim_frame: 2,
            tags: vec!["epic".to_owned(), "hostile".to_owned()],
            light_radius: 0.0,
            is_hostile: true,
            is_targeting_player: true,
            is_attacking: false,
            is_burning: false,
            is_sleeping: false,
            is_dead: false,
            can_see: true,
            can_attack: true,
        });
        view.pillars.push(ClientEntitySnap {
            guid: Guid(300),
            prefab: "pillar_ruins".to_owned(),
            x: 6.0,
            y: 0.0,
            z: 6.0,
            vx: 0.0,
            vz: 0.0,
            rot_rad: 0.0,
            phys_radius: 1.5,
            anim: "idle".to_owned(),
            anim_frame: 0,
            tags: vec!["pillar".to_owned()],
            light_radius: 0.0,
            is_hostile: false,
            is_targeting_player: false,
            is_attacking: false,
            is_burning: false,
            is_sleeping: false,
            is_dead: false,
            can_see: true,
            can_attack: false,
        });
        view.hazards.push(ClientHazardSnap {
            guid: Guid(301),
            prefab: "lantern".to_owned(),
            x: -2.0,
            y: 0.0,
            z: 0.0,
            vx: 0.0,
            vz: 0.0,
            radius: 5.5,
            is_damaging: false,
            is_light_source: true,
            is_active_or_landed: true,
            is_interactable: true,
            is_destructible: false,
            can_see: true,
        });

        let mut c_tracker = CombatV2ObsTracker::new();
        let mut obs_c = [0.0f32; COMBAT_V2_OBS_DIM];
        let mut mm_c = [0u8; COMBAT_V2_MOVE_ACTIONS];
        let mut vm_c = [0u8; COMBAT_V2_VERB_ACTIONS];
        view.world.sim_t = 0.0;
        c_tracker.encode_frame(&view, &mut obs_c, &mut mm_c, &mut vm_c);
        view.world.sim_t = 1.0;
        c_tracker.encode_frame(&view, &mut obs_c, &mut mm_c, &mut vm_c);
        // Mob slot 0 starts at 85 (tallbird, present=1.0, elapsed=1.0/4.0), slot 1 at 118 (spider; minotaur excluded!), rays at 901.
        if (obs_c[85] - 1.0).abs() > 1e-4
            || (obs_c[85 + 26] - 0.25).abs() > 1e-4
            || (obs_c[118] - 1.0).abs() > 1e-4
            || (obs_c[901] - (12.0 / 20.0)).abs() > 1e-4
        {
            return Err(format!(
                "combat_v2 offsets/stateful elapsed wrong: [85]={} [111]={} [118]={} [901]={}",
                obs_c[85], obs_c[111], obs_c[118], obs_c[901]
            ));
        }
        // Verbs 6/14/16 canonical dispatch & out-of-range rejection.
        let r6 = try_translate_combat_action(0, combat_verb::EQUIP_LANTERN, None, None, &view)
            .map_err(|e| e.to_string())?;
        let r16 = try_translate_combat_action(0, combat_verb::PLAY_PANFLUTE, None, None, &view)
            .map_err(|e| e.to_string())?;
        if !matches!(
            r6.get(1),
            Some(ClientRpc::UseItemFromInvTile { action, item_prefab, .. })
                if action == "EQUIP" && item_prefab == "lantern"
        ) || !matches!(
            r16.get(1),
            Some(ClientRpc::UseItemFromInvTile { action, item_prefab, .. })
                if action == "PLAY" && item_prefab == "panflute"
        ) {
            return Err(format!("canonical verb mapping mismatch: r6={r6:?} r16={r16:?}"));
        }
        if try_translate_combat_action(0, 44, None, None, &view).is_ok()
            || try_translate_ag_action(0, 18, &view).is_ok()
        {
            return Err("out-of-range verb accepted".to_owned());
        }
        // F-014: Explicit target_id must override GUID order and reject unseen/minotaur IDs.
        let r_tgt = try_translate_combat_action(0, 20, Some("150"), None, &view)
            .map_err(|e| e.to_string())?;
        if !matches!(
            r_tgt.get(1),
            Some(ClientRpc::LeftClick {
                target: Some(Guid(150)),
                ..
            })
        ) {
            return Err(format!("target_id not preserved: {r_tgt:?}"));
        }
        if try_translate_combat_action(0, 20, Some("200"), None, &view).is_ok()
            || try_translate_combat_action(0, 20, Some("9999"), None, &view).is_ok()
        {
            return Err("ineligible target_id (minotaur or unseen) was accepted".to_owned());
        }

        // AgV2 canonical offsets + stateful 1.00s leap-lock verification: AG at 36, elapsed at 56, leap at 57..58, pillar 0 at 59.
        let mut ag_tracker = AgV2ObsTracker::new();
        let mut obs_a = [0.0f32; AG_V2_OBS_DIM];
        let mut mm_a = [0u8; AG_V2_MOVE_ACTIONS];
        let mut vm_a = [0u8; AG_V2_VERB_ACTIONS];
        view.world.sim_t = 0.0;
        ag_tracker.encode_frame(&view, &mut obs_a, &mut mm_a, &mut vm_a);
        view.world.sim_t = 1.05;
        ag_tracker.encode_frame(&view, &mut obs_a, &mut mm_a, &mut vm_a);
        if (obs_a[36] - 1.0).abs() > 1e-4
            || (obs_a[56] - 0.105).abs() > 1e-4
            || (obs_a[57] - (-2.0 / 25.0)).abs() > 1e-4
            || (obs_a[59] - 1.0).abs() > 1e-4
        {
            return Err(format!(
                "ag_v2 canonical offsets/leap-lock wrong: [36]={} [56]={} [57]={} [59]={}",
                obs_a[36], obs_a[56], obs_a[57], obs_a[59]
            ));
        }
        Ok(())
    }) {
        failures.push(e);
    }

    // 7. Isolated Lua sandbox strips filesystem loaders & rejects bytecode (F-043)
    if let Err(e) = check_gate("isolated_lua_policy_sandbox", || {
        let lua = create_isolated_client_lua().map_err(|e| e.to_string())?;
        let leaked: bool = lua
            .load("return loadfile ~= nil or dofile ~= nil or io ~= nil or os ~= nil or package ~= nil or debug ~= nil")
            .eval()
            .map_err(|e| e.to_string())?;
        if leaked {
            return Err("filesystem or debug global escaped isolated client Lua sandbox".to_owned());
        }
        let bc_ok: bool = lua
            .load("local f, _ = loadstring('\\27LuaQ'); return f ~= nil")
            .eval()
            .map_err(|e| e.to_string())?;
        let lj_ok: bool = lua
            .load("local f, _ = loadstring('\\27LJ\\2'); return f ~= nil")
            .eval()
            .map_err(|e| e.to_string())?;
        if bc_ok || lj_ok {
            return Err("loadstring accepted binary Lua/LuaJIT bytecode".to_owned());
        }
        Ok(())
    }) {
        failures.push(e);
    }

    // 8. Loopback URL & MapUNet response validation (F-002, F-044)
    if let Err(e) = check_gate("loopback_and_oracle_response_guard", || {
        for bad in [
            "http://127.0.0.1@evil.example:8768",
            "http://localhost:80@1.2.3.4:8768",
            "http://127.0.0.1:0",
            "http://[::1/",
            "https://127.0.0.1:8768",
        ] {
            if is_loopback_http_url(bad) {
                return Err(format!("loopback guard accepted forbidden URL: {bad}"));
            }
        }
        let bad_resp = serde_json::json!({
            "backend": "pytorch_1to1",
            "shard": "surface",
            "taxonomy_hash": "WRONG_HASH",
            "predictions": { "poi_pigking": { "peaks": [], "ranked_frontiers": [] } }
        });
        if parse_map_predict_response(&bad_resp, "http", "surface", 10).is_ok() {
            return Err("oracle parser accepted mismatched taxonomy_hash".to_owned());
        }
        let good_resp = serde_json::json!({
            "backend": "pytorch_1to1",
            "shard": "surface",
            "taxonomy_hash": TAXONOMY_HASH,
            "predictions": {
                "poi_pigking": {
                    "channel": "poi_pigking",
                    "kind": "poi",
                    "max_fog_prob": 0.8,
                    "peaks": [{"x": 1e300, "z": 0.0, "tile_x": 1, "tile_y": 1, "probability": 0.8}],
                    "ranked_frontiers": []
                }
            }
        });
        if parse_map_predict_response(&good_resp, "http", "surface", 10).is_ok() {
            return Err("oracle parser accepted f32-overflowing peak coordinate".to_owned());
        }
        Ok(())
    }) {
        failures.push(e);
    }

    if !failures.is_empty() {
        return Err(format!("{} truth-gate check(s) failed", failures.len()).into());
    }
    println!("truth-gate: all 8 independent invariants PASSED");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f076_cli_rejects_data_dir_without_scripts_zip_for_all_trial_subcommands() {
        for args in [
            vec![
                "dst-sim-cli",
                "combat-trial",
                "--runtime",
                "rt.lua",
                "--weights",
                "w.lua",
                "--data-dir",
                "/nonexistent",
            ],
            vec![
                "dst-sim-cli",
                "ag-trial",
                "--runtime",
                "rt.lua",
                "--weights",
                "w.lua",
                "--data-dir",
                "/nonexistent",
            ],
            vec![
                "dst-sim-cli",
                "mapunet-trial",
                "--npz",
                "map.npz",
                "--data-dir",
                "/nonexistent",
            ],
        ] {
            let err = Cli::try_parse_from(&args)
                .err()
                .expect("F-076: --data-dir without --scripts-zip must fail CLI parsing");
            let msg = err.to_string();
            assert!(
                msg.contains("--scripts-zip"),
                "expected --scripts-zip requirement error for {args:?}, got: {msg}"
            );
        }

        // Passing --data-dir together with --scripts-zip parses cleanly across all 3 subcommands.
        for args in [
            vec![
                "dst-sim-cli",
                "combat-trial",
                "--runtime",
                "rt.lua",
                "--weights",
                "w.lua",
                "--scripts-zip",
                "scripts.zip",
                "--data-dir",
                "/some/data",
            ],
            vec![
                "dst-sim-cli",
                "ag-trial",
                "--runtime",
                "rt.lua",
                "--weights",
                "w.lua",
                "--scripts-zip",
                "scripts.zip",
                "--data-dir",
                "/some/data",
            ],
            vec![
                "dst-sim-cli",
                "mapunet-trial",
                "--npz",
                "map.npz",
                "--scripts-zip",
                "scripts.zip",
                "--data-dir",
                "/some/data",
            ],
        ] {
            assert!(
                Cli::try_parse_from(&args).is_ok(),
                "F-076: --data-dir with --scripts-zip must parse cleanly for {args:?}"
            );
        }
    }

    #[test]
    fn load_save_cli_parses_defaults_and_explicit_options() {
        let parsed = Cli::try_parse_from([
            "dst-sim-cli",
            "load-save",
            "--save",
            "master_save",
            "--scripts-zip",
            "scripts.zip",
        ])
        .expect("minimal load-save args should parse");
        match parsed.command {
            Commands::LoadSave {
                save,
                player,
                shard,
                scripts_zip,
                data_dir,
                population,
                roi_radius,
                steps,
                seed,
                equip_lantern,
                replay,
            } => {
                assert_eq!(save, PathBuf::from("master_save"));
                assert!(player.is_none());
                assert_eq!(shard, CliShard::Surface);
                assert_eq!(scripts_zip, PathBuf::from("scripts.zip"));
                assert!(data_dir.is_none());
                assert_eq!(population, CliPopulation::Roi);
                assert_eq!(roi_radius, 64.0);
                assert_eq!(steps, 60);
                assert_eq!(seed, 42);
                assert!(!equip_lantern);
                assert!(replay.is_none());
            }
            _ => panic!("expected Commands::LoadSave"),
        }

        let explicit = Cli::try_parse_from([
            "dst-sim-cli",
            "load-save",
            "--save",
            "caves_save",
            "--player",
            "wilson_session",
            "--shard",
            "caves",
            "--scripts-zip",
            "scripts.zip",
            "--data-dir",
            "data",
            "--population",
            "full",
            "--roi-radius",
            "96.5",
            "--steps",
            "0",
            "--seed",
            "768999",
            "--equip-lantern",
            "--replay",
            "out.dstreplay",
        ])
        .expect("explicit load-save args should parse");
        match explicit.command {
            Commands::LoadSave {
                shard,
                population,
                roi_radius,
                steps,
                seed,
                equip_lantern,
                player,
                data_dir,
                replay,
                ..
            } => {
                assert_eq!(shard, CliShard::Caves);
                assert_eq!(population, CliPopulation::Full);
                assert_eq!(roi_radius, 96.5);
                assert_eq!(steps, 0);
                assert_eq!(seed, 768999);
                assert!(equip_lantern);
                assert_eq!(player, Some(PathBuf::from("wilson_session")));
                assert_eq!(data_dir, Some(PathBuf::from("data")));
                assert_eq!(replay, Some(PathBuf::from("out.dstreplay")));
            }
            _ => panic!("expected Commands::LoadSave"),
        }
    }

    #[test]
    fn load_save_cli_fails_fast_on_invalid_flags() {
        let bad_cases: &[(&str, &[&str])] = &[
            (
                "missing --save",
                &["dst-sim-cli", "load-save", "--scripts-zip", "scripts.zip"],
            ),
            (
                "missing --scripts-zip",
                &["dst-sim-cli", "load-save", "--save", "master_save"],
            ),
            (
                "invalid --shard",
                &[
                    "dst-sim-cli",
                    "load-save",
                    "--save",
                    "master_save",
                    "--scripts-zip",
                    "scripts.zip",
                    "--shard",
                    "arena",
                ],
            ),
            (
                "invalid --population",
                &[
                    "dst-sim-cli",
                    "load-save",
                    "--save",
                    "master_save",
                    "--scripts-zip",
                    "scripts.zip",
                    "--population",
                    "partial",
                ],
            ),
            (
                "zero --roi-radius",
                &[
                    "dst-sim-cli",
                    "load-save",
                    "--save",
                    "master_save",
                    "--scripts-zip",
                    "scripts.zip",
                    "--roi-radius",
                    "0",
                ],
            ),
            (
                "negative --roi-radius",
                &[
                    "dst-sim-cli",
                    "load-save",
                    "--save",
                    "master_save",
                    "--scripts-zip",
                    "scripts.zip",
                    "--roi-radius",
                    "-12.5",
                ],
            ),
            (
                "NaN --roi-radius",
                &[
                    "dst-sim-cli",
                    "load-save",
                    "--save",
                    "master_save",
                    "--scripts-zip",
                    "scripts.zip",
                    "--roi-radius",
                    "NaN",
                ],
            ),
            (
                "inf --roi-radius",
                &[
                    "dst-sim-cli",
                    "load-save",
                    "--save",
                    "master_save",
                    "--scripts-zip",
                    "scripts.zip",
                    "--roi-radius",
                    "inf",
                ],
            ),
        ];
        for &(label, args) in bad_cases {
            assert!(
                Cli::try_parse_from(args).is_err(),
                "load-save CLI must reject {label}: {args:?}"
            );
        }
    }
}
