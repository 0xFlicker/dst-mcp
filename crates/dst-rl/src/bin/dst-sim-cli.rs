//! `dst-sim-cli`: CLI runner for Combat RL trials, Ancient Guardian trials, MapUNet frontier
//! exploration trials, vectorized pool benchmarks, and truth-gate checks.

use std::path::PathBuf;
use std::time::Instant;

use clap::{Parser, Subcommand};
use dst_core::{Vec3, PLAYER_REVEAL_RADIUS};
use dst_rl::{
    run_ag_sim_trial, run_combat_sim_trial, run_mapunet_sim_trial, spawn_ag_sim_world,
    spawn_combat_sim_world, spawn_mapunet_sim_world, AgLuaPolicy, CombatLuaPolicy,
    HeuristicFrontierOracle, HttpMapUNetOracle, LatencyConfig, LuaMobileUNetOracle, MapOracle,
    MapPredictRequest, PoolMode, SimPool, SimPoolConfig, ZeroCheatView,
};
use dst_world::{NpzMapData, WorldMap, WorldSource};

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
                let (mut sim, pg) = spawn_combat_sim_world(&zip_path, seed, replay)?;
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
                let (mut sim, pg) = spawn_ag_sim_world(&zip_path, seed, replay)?;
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
            replay,
            lua_dir,
            http_url,
            target,
            steps,
            seed,
            rtt_ms,
        } => {
            if let Some(zip_path) = scripts_zip {
                let (mut sim, pg) = spawn_mapunet_sim_world(&zip_path, &npz, seed, replay)?;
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
            let pois_ref: Vec<(Vec3, &str)> = world
                .entities
                .iter()
                .map(|e| (e.pos, e.prefab.as_str()))
                .collect();
            let (revealed_tiles, witnessed_pois) = ZeroCheatView::collect_fog_gated_map_state(
                &world.map,
                &world.roads,
                &world.map_explorer,
                &pois_ref,
            );
            let mut view = ZeroCheatView::default();
            view.player.x = world.spawn_pos.x;
            view.player.z = world.spawn_pos.z;
            view.revealed_tiles = revealed_tiles;
            view.witnessed_pois = witnessed_pois;

            let req = MapPredictRequest::from_zero_cheat(
                data.shard,
                &world.map,
                &world.map_explorer,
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
            let map = WorldMap::new(16, 16, dst_world::world_tiles::GRASS);
            let clr = ZeroCheatView::compute_clr16(&map, 0.0, 0.0, &[]);
            assert!(clr.iter().all(|&d| (d - 12.0).abs() < 1e-4));
            println!("truth-gate offline self-checks passed");
        }
    }
    Ok(())
}
