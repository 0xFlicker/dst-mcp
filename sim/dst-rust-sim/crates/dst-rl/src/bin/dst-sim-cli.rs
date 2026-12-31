//! `dst-sim-cli`: CLI runner for **DST Native RL v1** (`dst_native_v1` v1.0 Final) trials,
//! MapUNet frontier exploration trials, real DST save loading (`load-save`), vectorized `SimPool`
//! benchmarks, and offline truth-gate self-checks.

use std::mem::MaybeUninit;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use clap::{Parser, Subcommand, ValueEnum};
use dst_core::{klei_hash, Guid, Vec3, PLAYER_REVEAL_RADIUS};
use dst_rl::sim_bridge::{extract_native_actor_view, update_darkness_ticks};
use dst_rl::{
    create_isolated_client_lua, dst_pool_create, dst_pool_destroy, dst_pool_id_ptr,
    dst_pool_mask_ptr, dst_pool_obs_ptr, dst_pool_obs_spec, dst_pool_step, encode_native_v1,
    is_loopback_http_url, parse_map_predict_response, run_dst_save_session, run_mapunet_sim_trial,
    run_native_sim_trial, spawn_mapunet_sim_world_with_options, spawn_native_sim_world,
    translate_native_action, ClientEntitySnap, ClientInvSlot, ClientRecipeSnap, ClientRpc,
    DstPoolObsSpec, DstSaveRunConfig, EquipSlotKind, FoodTypeKind, FuelTypeKind,
    HeuristicFrontierOracle, HttpMapUNetOracle, InvSlotKind, LatencyConfig, LocalObstacle,
    LuaMobileUNetOracle, MapOracle, MapPredictRequest, NativeAction, NativeScenario, NativeVerb,
    ObsDelayRing, PoolScenario, PrimaryActionKind, RpcDelayQueue, SavePopulationMode, SimPool,
    SimPoolConfig, TaskConditioning, TaskMode, ZeroCheatView, NATIVE_V1_ENT_FEAT_DIM,
    NATIVE_V1_FLAT_ID_DIM, NATIVE_V1_FLAT_MASK_DIM, NATIVE_V1_FLAT_OBS_DIM,
    NATIVE_V1_INV_FEAT_DIM, NATIVE_V1_MASK_INV_APPLY_INV_OFFSET,
    NATIVE_V1_MASK_INV_APPLY_WORLD_OFFSET, NATIVE_V1_MASK_MOVE_OFFSET, NATIVE_V1_MASK_VERB_OFFSET,
    NATIVE_V1_MAX_ENT_SLOTS, NATIVE_V1_MAX_INV_SLOTS, NATIVE_V1_OBS_ENT_OFFSET,
    NATIVE_V1_OBS_INV_OFFSET, NATIVE_V1_RAY_RANGE, NATIVE_V1_SCHEMA_VERSION,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum CliScenario {
    OverworldSurvival,
    SpiderCombat,
    CavesSurvival,
    AncientGuardian,
}

impl From<CliScenario> for NativeScenario {
    fn from(value: CliScenario) -> Self {
        match value {
            CliScenario::OverworldSurvival => NativeScenario::OverworldSurvival,
            CliScenario::SpiderCombat => NativeScenario::SpiderCombat,
            CliScenario::CavesSurvival => NativeScenario::CavesSurvival,
            CliScenario::AncientGuardian => NativeScenario::AncientGuardian,
        }
    }
}

impl From<CliScenario> for PoolScenario {
    fn from(value: CliScenario) -> Self {
        match value {
            CliScenario::OverworldSurvival => PoolScenario::OverworldSurvival,
            CliScenario::SpiderCombat => PoolScenario::SpiderCombat,
            CliScenario::CavesSurvival => PoolScenario::CavesSurvival,
            CliScenario::AncientGuardian => PoolScenario::AncientGuardian,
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

fn parse_non_negative_finite_latency_ms(raw: &str) -> Result<f32, String> {
    let val: f32 = raw
        .parse()
        .map_err(|e| format!("invalid float {raw:?}: {e}"))?;
    if !val.is_finite() || !(0.0..=60_000.0).contains(&val) {
        return Err(format!(
            "latency must be finite and in 0.0..=60000.0 ms, got {val}"
        ));
    }
    Ok(val)
}

#[derive(Parser)]
#[command(
    name = "dst-sim-cli",
    about = "DST Rust Sim Native RL v1, MapUNet & Save Runner"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Record a real-Lua episode driven by a JSON-lines policy on stdin/stdout.
    RecordPolicy(dst_rl::real_lua_env::RecordPolicy),
    /// Run a zero-cheat `dst_native_v1` trial using strictly `NativeAction` & legal `ZeroCheatView` masks.
    NativeTrial {
        /// Built-in training/evaluation scenario.
        #[arg(long, value_enum, default_value_t = CliScenario::OverworldSurvival)]
        scenario: CliScenario,
        /// Optional DST `scripts.zip` to run against full authoritative `dst_sim::Simulation`.
        #[arg(long)]
        scripts_zip: Option<PathBuf>,
        /// Optional installed DST `data/` directory (requires `--scripts-zip`; falls back to
        /// `DST_DATA_DIR` env var when `--scripts-zip` is provided without `--data-dir`).
        #[arg(long, requires = "scripts_zip")]
        data_dir: Option<PathBuf>,
        /// Number of 15 Hz policy steps (`ticks_per_step = 2`).
        #[arg(long, default_value_t = 60)]
        steps: u32,
        /// Deterministic seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Mean Lag-Comp-OFF command RTT latency in milliseconds (`0.0` = zero-latency headless).
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true, value_parser = parse_non_negative_finite_latency_ms)]
        latency_ms: f32,
        /// Optional `.dstreplay` output path (requires `--scripts-zip`, `F-028`).
        #[arg(long, requires = "scripts_zip")]
        replay: Option<PathBuf>,
        /// Also write the viewer's <stem>.rl.jsonl decision stream beside --replay.
        #[arg(long, requires = "replay")]
        telemetry: bool,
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
        /// Optional `.dstreplay` output path (requires `--scripts-zip`, `F-028`).
        #[arg(long, requires = "scripts_zip")]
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
        /// Mean Lag-Comp-OFF command RTT latency in milliseconds (`0.0` = zero-latency headless).
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true, value_parser = parse_non_negative_finite_latency_ms)]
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
    /// Profile the authoritative 15 Hz loop, without boot, replay I/O or policy inference.
    ProfileStep {
        #[arg(long, value_enum, default_value_t = CliScenario::OverworldSurvival)]
        scenario: CliScenario,
        /// Path to the local game archive (defaults to DST_SCRIPTS_ZIP).
        #[arg(long)]
        scripts_zip: Option<PathBuf>,
        /// Installed game data (defaults to DST_DATA_DIR, otherwise synthetic animation fixtures).
        #[arg(long)]
        data_dir: Option<PathBuf>,
        #[arg(long, default_value_t = 120, value_parser = clap::value_parser!(u32).range(1..))]
        steps: u32,
        #[arg(long, default_value_t = 30)]
        warmup: u32,
    },
    /// Compare in-process and multi-process real-Lua decisions (2 x 30 Hz ticks).
    #[cfg(unix)]
    MpBench {
        #[arg(long, value_delimiter = ',', default_value = "1,4,8,12,16")]
        workers: Vec<usize>,
        /// Number of independent VMs per worker, including the in-process baseline.
        #[arg(long, default_value_t = 4)]
        envs_per_worker: u32,
        #[arg(long, default_value_t = 500)]
        steps: u32,
        #[arg(long, default_value_t = 64)]
        warmup: u32,
        #[arg(long, value_enum, default_value_t = CliScenario::SpiderCombat)]
        scenario: CliScenario,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long)]
        scripts_zip: Option<String>,
        #[arg(long)]
        data_dir: Option<String>,
        #[arg(long)]
        arena_bank_path: Option<String>,
        #[arg(long)]
        enable_priv_obs: bool,
        #[arg(long)]
        max_episode_steps: Option<u32>,
    },
    /// Benchmark multi-threaded `dst_native_v1` `SimPool` throughput.
    Bench {
        #[arg(long, default_value_t = 16)]
        envs: usize,
        #[arg(long, default_value_t = 500)]
        steps: u32,
        #[arg(long, value_enum, default_value_t = CliScenario::OverworldSurvival)]
        scenario: CliScenario,
    },
    /// Run offline `dst_native_v1` (v1.0 Final) truth-gate self-checks.
    TruthGate,
}

fn compass_dir_toward(dx: f32, dz: f32) -> u8 {
    if dx.hypot(dz) < 1e-4 {
        return 0;
    }
    let mut ang = dz.atan2(dx);
    if ang < 0.0 {
        ang += std::f32::consts::TAU;
    }
    let sector = ((ang / std::f32::consts::FRAC_PI_4).round() as usize) % 8;
    (sector as u8) + 1
}

/// Simple baseline policy operating strictly on `ZeroCheatView` properties and `view.masks`.
/// Zero hardcoded item/food/mob whitelists — selects legal `NativeAction`s solely from
/// engine-derived component properties and masks.
fn baseline_native_policy(view: &ZeroCheatView) -> NativeAction {
    let m = &view.masks;
    if !view.player.alive {
        return NativeAction::move_only(0);
    }

    // 1. Refuel any low-condition carried fueled item if a legal fuel pair exists.
    if m.verb_mask[NativeVerb::InvApplyInv as usize] != 0 {
        for src in 0..NATIVE_V1_MAX_INV_SLOTS {
            for dst in 0..NATIVE_V1_MAX_INV_SLOTS {
                if m.inv_apply_inv_mask[src * NATIVE_V1_MAX_INV_SLOTS + dst] != 0 {
                    let low_dst = view.inv[dst].as_ref().is_some_and(|d| d.pct < 0.55);
                    if low_dst {
                        return NativeAction {
                            move_dir: 0,
                            verb: NativeVerb::InvApplyInv as u8,
                            arg1: src as u8,
                            arg2: dst as u8,
                        };
                    }
                }
            }
        }
    }

    // 2. Refuel any dim visible world light/fire (strictly via client-visible `light_radius`!).
    if m.verb_mask[NativeVerb::InvApplyWorld as usize] != 0 {
        for src in 0..NATIVE_V1_MAX_INV_SLOTS {
            for (ent_idx, ent) in view.entities.iter().enumerate() {
                if m.inv_apply_world_mask[src * NATIVE_V1_MAX_ENT_SLOTS + ent_idx] != 0
                    && ent.light_radius < 2.0
                {
                    return NativeAction {
                        move_dir: 0,
                        verb: NativeVerb::InvApplyWorld as u8,
                        arg1: src as u8,
                        arg2: ent_idx as u8,
                    };
                }
            }
        }
    }

    // 3. Heal via positive-HP edible/healer slot when hurt.
    if view.player.hp < view.player.hp_max * 0.7 && m.verb_mask[NativeVerb::InvUse as usize] != 0 {
        if let Some((slot, _)) = view.inv.iter().enumerate().find(|(i, opt)| {
            m.inv_use_mask[*i] != 0
                && opt
                    .as_ref()
                    .is_some_and(|s| s.eat_hp > 0.0 || s.healer_hp > 0.0)
        }) {
            return NativeAction {
                move_dir: 0,
                verb: NativeVerb::InvUse as u8,
                arg1: slot as u8,
                arg2: 0,
            };
        }
    }

    // 4. Interact with nearest priority visible entity that has a legal primary action (within 3.5u),
    //    or walk toward it via compass locomotion.
    if let Some((idx, ent)) = view
        .entities
        .iter()
        .enumerate()
        .find(|(i, _)| m.world_primary_mask[*i] != 0)
    {
        let dx = ent.x - view.player.x;
        let dz = ent.z - view.player.z;
        let dist = dx.hypot(dz);
        if dist <= 3.5 && m.verb_mask[NativeVerb::WorldPrimary as usize] != 0 {
            return NativeAction {
                move_dir: 0,
                verb: NativeVerb::WorldPrimary as u8,
                arg1: idx as u8,
                arg2: 0,
            };
        }
        let dir = compass_dir_toward(dx, dz);
        if m.move_mask[usize::from(dir)] != 0 {
            return NativeAction::move_only(dir);
        }
    }

    // 5. Fallback: walk along the clearest legal 8-way compass direction.
    let mut best_dir = 0u8;
    let mut best_clr = 0.0f32;
    for (k, &clr) in view.env.clr8.iter().enumerate() {
        let dir = (k as u8) + 1;
        if m.move_mask[usize::from(dir)] != 0 && clr > best_clr {
            best_clr = clr;
            best_dir = dir;
        }
    }
    NativeAction::move_only(best_dir)
}

/// Use the same bounded walk for every run, with one typed movement RPC per decision.
fn profile_steps(
    scenario: NativeScenario,
    scripts_zip: Option<PathBuf>,
    data_dir: Option<PathBuf>,
    steps: u32,
    warmup: u32,
) -> Result<(), Box<dyn std::error::Error>> {
    let archive = scripts_zip
        .or_else(|| std::env::var_os("DST_SCRIPTS_ZIP").map(PathBuf::from))
        .ok_or("profile-step requires --scripts-zip or DST_SCRIPTS_ZIP")?;
    let mut world =
        spawn_native_sim_world(scenario, &archive, data_dir.as_deref(), false, 42, None)?;
    let player = world.player_guid();
    let sim = world.sim_mut().expect("profiling has no replay recorder");
    let task = TaskConditioning {
        mode: scenario.default_task_mode(),
        waypoint: None,
    };
    let mut darkness = 0;
    let mut tick_time = Duration::ZERO;
    let mut dispatch = Duration::ZERO;
    let mut extraction = Duration::ZERO;
    let mut encoding = Duration::ZERO;
    let mut validation = Duration::ZERO;
    let mut total = Duration::ZERO;
    for i in 0..u64::from(warmup) + u64::from(steps) {
        let dx = if (i / 15) % 2 == 0 { 1.0 } else { -1.0 };
        let rpc = ClientRpc::DirectWalking { dx, dz: 0.0 };
        let start = Instant::now();
        dst_rl::dispatch_client_rpc(sim, &rpc)?;
        let dispatched = Instant::now();
        for _ in 0..2 {
            sim.step_tick()?;
            darkness = update_darkness_ticks(sim, player, darkness);
        }
        let stepped = Instant::now();
        let view = extract_native_actor_view(sim, player, darkness, task)?;
        let extracted = Instant::now();
        std::hint::black_box(encode_native_v1(&view));
        let encoded = Instant::now();
        dst_rl::validate_native_masks(&view)?;
        let end = Instant::now();
        if i >= u64::from(warmup) {
            dispatch += dispatched - start;
            tick_time += stepped - dispatched;
            extraction += extracted - stepped;
            encoding += encoded - extracted;
            validation += end - encoded;
            total += end - start;
        }
    }
    let micros = |d: Duration| d.as_secs_f64() * 1e6 / f64::from(steps);
    println!(
        "profile-step scenario={} warmup={warmup} steps={steps} ticks={} seed=42 \
         step_tick_x2_us={:.3} dispatch_rpc_us={:.3} extract_view_us={:.3} \
         encode_v1_us={:.3} validate_masks_us={:.3} total_us={:.3} steps_per_sec={:.2}",
        scenario.id(),
        u64::from(steps) * 2,
        micros(tick_time),
        micros(dispatch),
        micros(extraction),
        micros(encoding),
        micros(validation),
        micros(total),
        f64::from(steps) / total.as_secs_f64(),
    );
    Ok(())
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
        Commands::RecordPolicy(args) => args.run()?,
        Commands::ProfileStep {
            scenario,
            scripts_zip,
            data_dir,
            steps,
            warmup,
        } => {
            profile_steps(scenario.into(), scripts_zip, data_dir, steps, warmup)?;
        }
        Commands::NativeTrial {
            scenario,
            scripts_zip,
            data_dir,
            steps,
            seed,
            latency_ms,
            replay,
            telemetry,
        } => {
            let latency = LatencyConfig {
                rtt_mean_ms: latency_ms.max(0.0),
                rtt_jitter_ms: if latency_ms > 0.0 { 25.0 } else { 0.0 },
                obs_delay_ticks: 0,
            };
            if let Some(zip_path) = scripts_zip {
                let native_scenario: NativeScenario = scenario.into();
                let mut world = spawn_native_sim_world(
                    native_scenario,
                    &zip_path,
                    data_dir.as_deref(),
                    false,
                    seed,
                    replay,
                )?;
                if telemetry {
                    world.enable_telemetry(native_scenario)?;
                }
                let sum = run_native_sim_trial(
                    world,
                    latency,
                    seed,
                    steps,
                    2,
                    TaskConditioning {
                        mode: native_scenario.default_task_mode(),
                        waypoint: None,
                    },
                    baseline_native_policy,
                )?;
                println!(
                    "native-trial [dst-sim] complete: schema={} scenario={} steps={} ticks={} rpcs={}/{} hp={:.1}->{:.1} pos=({:.2},{:.2}) vis_ents={}->{} mean_policy={:.3}ms",
                    sum.schema_version,
                    native_scenario.id(),
                    sum.steps_run,
                    sum.ticks_run,
                    sum.rpcs_delivered,
                    sum.rpcs_enqueued,
                    sum.player_start_hp,
                    sum.player_end_hp,
                    sum.player_end_pos[0],
                    sum.player_end_pos[1],
                    sum.visible_entities_start,
                    sum.visible_entities_end,
                    sum.mean_policy_ms
                );
                return Ok(());
            }
            let pool_scenario: PoolScenario = scenario.into();
            let mut pool = SimPool::new(SimPoolConfig {
                num_envs: 1,
                scenario: pool_scenario,
                base_seed: seed,
                ticks_per_step: 2,
                max_episode_steps: steps.max(1),
                latency,
            })?;
            let mut total_reward = 0.0f32;
            let mut rews = [0.0f32; 1];
            let mut dones = [0u8; 1];
            let mut steps_done = 0u32;
            for _ in 0..steps {
                let view = pool.env_view(0).unwrap();
                let act = baseline_native_policy(view);
                pool.step(&[act], &mut rews, &mut dones)?;
                total_reward += rews[0];
                steps_done += 1;
                if dones[0] != 0 {
                    break;
                }
            }
            println!(
                "native-trial [pool] complete: schema={} scenario={} steps={} reward={:.3}",
                NATIVE_V1_SCHEMA_VERSION,
                pool_scenario.id(),
                steps_done,
                total_reward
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
                let world = spawn_mapunet_sim_world_with_options(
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
                    world,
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
        #[cfg(unix)]
        Commands::MpBench {
            workers,
            envs_per_worker,
            steps,
            warmup,
            scenario,
            seed,
            scripts_zip,
            data_dir,
            arena_bank_path,
            enable_priv_obs,
            max_episode_steps,
        } => {
            let options = dst_rl::PoolOptions {
                num_envs: envs_per_worker,
                scenario: NativeScenario::from(scenario) as u32,
                real_lua: true,
                seed,
                scripts_zip,
                data_dir,
                arena_bank_path,
                max_episode_steps,
                enable_priv_obs: Some(enable_priv_obs),
                ..Default::default()
            };
            mp_bench(options, &workers, steps, warmup)?;
        }
        Commands::Bench {
            envs,
            steps,
            scenario,
        } => {
            let pool_scenario: PoolScenario = scenario.into();
            let mut pool = SimPool::new(SimPoolConfig {
                num_envs: envs,
                scenario: pool_scenario,
                base_seed: 1,
                ticks_per_step: 2,
                max_episode_steps: steps + 10,
                latency: LatencyConfig::headless_zero(),
            })?;
            let actions = vec![NativeAction::move_only(1); envs];
            let mut rews = vec![0.0f32; envs];
            let mut dones = vec![0u8; envs];
            let t0 = Instant::now();
            for _ in 0..steps {
                pool.step(&actions, &mut rews, &mut dones)?;
            }
            let elapsed = t0.elapsed().as_secs_f64();
            let total_ticks = (envs as f64) * (steps as f64) * 2.0;
            let sim_secs = total_ticks / 30.0;
            println!(
                "bench [{}]: envs={} steps={} wall={:.4}s throughput={:.0} ticks/s ({:.1}x RT)",
                pool_scenario.id(),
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

#[cfg(unix)]
fn mp_bench(
    options: dst_rl::PoolOptions,
    workers: &[usize],
    steps: u32,
    warmup: u32,
) -> Result<(), dst_rl::RlError> {
    use dst_rl::{MpSimPool, RealLuaAssets, RealLuaEnv, RlError};
    use std::sync::Arc;

    let per_worker = options.num_envs as usize;
    if steps == 0
        || per_worker == 0
        || per_worker > dst_rl::MAX_POOL_ENVS
        || workers.is_empty()
        || workers
            .iter()
            .any(|&w| !(1..=256).contains(&w) || w * per_worker > dst_rl::MAX_POOL_ENVS)
    {
        return Err(RlError::InvalidArg(
            "invalid benchmark batch size, worker count or steps".into(),
        ));
    }
    println!("mp-bench scenario={} seed={} warmup={} batches={} ticks_per_step=2 critic={} arena_bank={}",
        NativeScenario::from_u8(options.scenario as u8).unwrap().id(), options.seed, warmup, steps,
        options.enable_priv_obs.unwrap_or(false), options.arena_bank_path.is_some());
    println!(
        "backend,workers,envs,decisions,terminals,startup_s,wall_s,steps_per_s,relative_to_direct"
    );
    let mut baseline = 0.0;
    let mut run = |w: usize,
                   startup: Duration,
                   tick: &mut dyn FnMut() -> Result<usize, RlError>|
     -> Result<(), RlError> {
        for _ in 0..warmup {
            tick()?;
        }
        let mut terminals = 0;
        let start = Instant::now();
        for _ in 0..steps {
            terminals += tick()?;
        }
        let elapsed = start.elapsed().as_secs_f64();
        let n = w.max(1) * per_worker;
        let decisions = n as u64 * u64::from(steps);
        let rate = decisions as f64 / elapsed;
        if w == 0 {
            baseline = rate;
        }
        println!(
            "{},{},{n},{decisions},{terminals},{:.6},{elapsed:.6},{rate:.2},{:.3}",
            if w == 0 { "direct" } else { "mp" },
            w.max(1),
            startup.as_secs_f64(),
            rate / baseline
        );
        Ok(())
    };
    // STOP/NONE is legal even while dead or stunned. Both paths include
    // action translation, two real Lua ticks, reward, reset and full encoding.
    {
        let start = Instant::now();
        let scripts = Arc::new(dst_rl::mp_pool::load_scripts(&options)?);
        let assets = RealLuaAssets::new(options.clone(), scripts)?;
        let mut envs = (0..per_worker)
            .map(|i| RealLuaEnv::new(assets.clone(), i))
            .collect::<Result<Vec<_>, _>>()?;
        let mut obs = vec![0.0; NATIVE_V1_FLAT_OBS_DIM];
        let mut ids = vec![0; NATIVE_V1_FLAT_ID_DIM];
        let mut masks = vec![0; NATIVE_V1_FLAT_MASK_DIM];
        let mut critic = options
            .enable_priv_obs
            .unwrap_or(false)
            .then(|| vec![0.0; dst_rl::priv_obs::PRIV_DIM]);
        run(0, start.elapsed(), &mut || {
            let mut terminals = 0;
            for env in &mut envs {
                let (reward, done) = env.step(NativeAction::default())?;
                env.encode(&mut obs, &mut ids, &mut masks, critic.as_deref_mut())?;
                std::hint::black_box((&obs, &ids, &masks, &critic, reward));
                terminals += usize::from(done);
            }
            Ok(terminals)
        })?;
    }
    for &w in workers {
        let start = Instant::now();
        let n = w * per_worker;
        let mut pool = MpSimPool::new(dst_rl::PoolOptions {
            num_envs: n as u32,
            num_workers: Some(w),
            ..options.clone()
        })?;
        let actions = vec![NativeAction::default(); n];
        let mut rewards = vec![0.0; n];
        let mut dones = vec![0; n];
        run(w, start.elapsed(), &mut || {
            pool.step(&actions, &mut rewards, &mut dones)?;
            Ok(dones.iter().map(|&d| d as usize).sum())
        })?;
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

    // 1. 20u directional 8-ray sensors: clr8, light8 (with nightvision), and web8
    if let Err(e) = check_gate("rays_20u_clr8_light8_web8", || {
        let map = WorldMap::new(32, 32, world_tiles::GRASS);
        let creep = GroundCreep::new(32, 32);
        let open = ZeroCheatView::compute_clr8(&map, 0.0, 0.0, &[]);
        if !open.iter().all(|&d| (d - NATIVE_V1_RAY_RANGE).abs() < 1e-4) {
            return Err(format!("open grass clr8 != 20.0: {open:?}"));
        }
        let obs = [LocalObstacle {
            x: 3.0,
            z: 0.0,
            radius: 1.0,
        }];
        let blocked = ZeroCheatView::compute_clr8(&map, 0.0, 0.0, &obs);
        if blocked[0] > 2.0 || (blocked[4] - 20.0).abs() > 1e-4 {
            return Err(format!(
                "clr8 obstacle ray mismatch: E={} W={}",
                blocked[0], blocked[4]
            ));
        }

        // Light8: emitter at (+10, 0) lights E ray > W ray in pitch black; nightvision sets all 1.0!
        let mut dark = LightWorld::new_dark();
        dark.upsert_emitter(LightEmitter {
            guid: Guid(50),
            enabled: true,
            pos: Vec3::new(10.0, 0.0, 0.0),
            radius: 2.0,
            intensity: 0.65,
            falloff: 0.7,
            colour: [1.0, 0.9, 0.75],
            disable_on_scene_removal: true,
        });
        let l8 = ZeroCheatView::compute_light8(&dark, 0.0, 0.0, false);
        if l8[0] <= l8[4] || l8[0] <= 0.1 || l8[4] > 0.05 {
            return Err(format!("light8 directional gradient failed: E={} W={}", l8[0], l8[4]));
        }
        let l8_nv = ZeroCheatView::compute_light8(&dark, 0.0, 0.0, true);
        if !l8_nv.iter().all(|&v| (v - 1.0).abs() < 1e-5) {
            return Err(format!("light8 with nightvision != 1.0: {l8_nv:?}"));
        }

        // Web8: hazard circle `(10, 0, r=5)` blocks E ray near 5u/20u = 0.25 while W stays 1.0!
        let w8 = ZeroCheatView::compute_web8(&map, &creep, 0.0, 0.0, &[(10.0, 0.0, 5.0)]);
        if w8[0] >= 0.30 || (w8[4] - 1.0).abs() > 1e-5 {
            return Err(format!("web8 hazard circle clearance failed: E={} W={}", w8[0], w8[4]));
        }
        Ok(())
    }) {
        failures.push(e);
    }

    // 2. Zero-cheat darkness + nightvision + 2-tier priority sort + is_aggroed + F-004/F-007 separation
    if let Err(e) = check_gate("zero_cheat_darkness_2tier_and_nightvision", || {
        let dark = LightWorld::new_dark();
        // `F-004`: ZERO 2u dark proximity exception! Even 1.0u unlit point must be invisible!
        if ZeroCheatView::can_see_point_with_nv(&dark, Vec3::ZERO, Vec3::new(1.0, 0.0, 0.0), false)
            || ZeroCheatView::can_see_point_with_nv(
                &dark,
                Vec3::ZERO,
                Vec3::new(10.0, 0.0, 0.0),
                false,
            )
        {
            return Err("unlit dark point visible without nightvision (F-004)".to_owned());
        }
        if !ZeroCheatView::can_see_point_with_nv(&dark, Vec3::ZERO, Vec3::new(25.0, 0.0, 0.0), true)
        {
            return Err("molehat nightvision failed to see 25u point in darkness".to_owned());
        }
        // `F-024`: beyond locked 34u range must be invisible even with nightvision!
        if ZeroCheatView::can_see_point_with_nv(&dark, Vec3::ZERO, Vec3::new(36.0, 0.0, 0.0), true)
        {
            return Err("point beyond 34u obs range visible (F-024)".to_owned());
        }
        // `F-004`: inked actor sees nothing; storm without goggles caps range to < 5.0u (`dist_sq < 25`)!
        let day = LightWorld::new();
        if ZeroCheatView::can_see_point_with_vision(
            &day,
            Vec3::ZERO,
            Vec3::new(1.0, 0.0, 0.0),
            true,
            true,
            false,
        ) {
            return Err("inked player must not see nearby target (F-004)".to_owned());
        }
        if !ZeroCheatView::can_see_point_with_vision(
            &day,
            Vec3::ZERO,
            Vec3::new(4.0, 0.0, 0.0),
            false,
            false,
            true,
        ) || ZeroCheatView::can_see_point_with_vision(
            &day,
            Vec3::ZERO,
            Vec3::new(5.5, 0.0, 0.0),
            false,
            false,
            true,
        ) {
            return Err("storm vision range check failed (< 5.0u visible, >= 5.0u hidden, F-004)".to_owned());
        }

        // 2-tier priority classifier: fern is Tier 1, combat/light/hazard/item is Tier 0!
        let fern = ClientEntitySnap {
            prefab: "cave_fern".to_owned(),
            is_pickable: true,
            ..ClientEntitySnap::default()
        };
        let spider = ClientEntitySnap {
            prefab: "spider".to_owned(),
            has_combat: true,
            is_hostile: true,
            is_aggroed: true,
            ..ClientEntitySnap::default()
        };
        let lantern = ClientEntitySnap {
            prefab: "lantern".to_owned(),
            light_radius: 5.0,
            accepts_fuel_type: FuelTypeKind::Cave,
            ..ClientEntitySnap::default()
        };
        if ZeroCheatView::entity_priority_tier(&fern) != 1
            || ZeroCheatView::entity_priority_tier(&spider) != 0
            || ZeroCheatView::entity_priority_tier(&lantern) != 0
        {
            return Err("2-tier entity priority classifier mismatch".to_owned());
        }

        // AncientGuardian dark pool hides unlit minotaur at 8u (`F-006`).
        let pool_ag = SimPool::new(SimPoolConfig {
            num_envs: 1,
            scenario: PoolScenario::AncientGuardian,
            base_seed: 7,
            ticks_per_step: 2,
            max_episode_steps: 50,
            latency: LatencyConfig::headless_zero(),
        })
        .map_err(|e| e.to_string())?;
        let v_ag = pool_ag.env_view(0).unwrap();
        if !v_ag.player.in_light || v_ag.entities.iter().any(|ent| ent.prefab == "minotaur") {
            return Err("F-006: darkness gating violated in AncientGuardian pool".to_owned());
        }

        // Walking > 48u away hides living spider without terminating episode (`F-007`).
        let mut pool_far = SimPool::new(SimPoolConfig {
            num_envs: 1,
            scenario: PoolScenario::SpiderCombat,
            base_seed: 11,
            ticks_per_step: 2,
            max_episode_steps: 300,
            latency: LatencyConfig::headless_zero(),
        })
        .map_err(|e| e.to_string())?;
        let mut r = [0.0f32; 1];
        let mut d = [0u8; 1];
        for _ in 0..160 {
            pool_far
                .step(&[NativeAction::move_only(1)], &mut r, &mut d)
                .map_err(|e| e.to_string())?;
            if d[0] != 0 {
                return Err("F-007: episode terminated when walking out of mob sight".to_owned());
            }
        }
        if pool_far
            .env_view(0)
            .unwrap()
            .entities
            .iter()
            .any(|ent| ent.prefab == "spider")
            || pool_far.eval_alive_mob_count(0) != Some(1)
        {
            return Err("F-007: authoritative-vs-view separation violated".to_owned());
        }
        Ok(())
    }) {
        failures.push(e);
    }

    // 3. Engine-derived inventory + TaskConditioning + is_aggroed/effect_radius + molehat NV
    if let Err(e) = check_gate("engine_derived_inventory_task_and_nightvision", || {
        let mut view = ZeroCheatView::default();
        view.player.has_nightvision = true;
        view.player.has_overflow_container = true;
        view.player.task = TaskConditioning {
            mode: TaskMode::DefendOnly,
            waypoint: Some([16.0, 0.0]),
        };
        view.inv[1] = Some(ClientInvSlot {
            guid: Guid(10),
            slot_kind: InvSlotKind::Head,
            prefab: "molehat".to_owned(),
            prefab_hash: klei_hash("molehat"),
            count: 1,
            max_stack: 1,
            pct: 0.8,
            is_equippable: true,
            equip_slot: EquipSlotKind::Head,
            has_nightvision: true,
            speed_mult: 1.0,
            equip_action: Some("UNEQUIP".to_owned()),
            ..ClientInvSlot::default()
        });
        view.inv[4] = Some(ClientInvSlot {
            guid: Guid(11),
            slot_kind: InvSlotKind::Main,
            prefab: "blue_cap_cooked".to_owned(),
            prefab_hash: klei_hash("blue_cap_cooked"),
            count: 1,
            max_stack: 40,
            pct: 1.0,
            is_edible: true,
            food_type: FoodTypeKind::Veggie,
            eat_hp: -3.0,
            eat_sanity: 10.0,
            speed_mult: 1.0,
            use_action: Some("EAT".to_owned()),
            ..ClientInvSlot::default()
        });
        view.inv[5] = Some(ClientInvSlot {
            guid: Guid(12),
            slot_kind: InvSlotKind::Main,
            prefab: "perogies".to_owned(),
            prefab_hash: klei_hash("perogies"),
            count: 2,
            max_stack: 40,
            pct: 1.0,
            is_edible: true,
            food_type: FoodTypeKind::Meat,
            is_meat_aggro: true,
            eat_hp: 40.0,
            speed_mult: 1.0,
            use_action: Some("EAT".to_owned()),
            ..ClientInvSlot::default()
        });
        view.inv[18] = Some(ClientInvSlot {
            guid: Guid(13),
            slot_kind: InvSlotKind::Overflow,
            prefab: "dragonpie".to_owned(),
            prefab_hash: klei_hash("dragonpie"),
            count: 1,
            max_stack: 40,
            pct: 1.0,
            is_edible: true,
            food_type: FoodTypeKind::Veggie,
            eat_hp: 40.0,
            eat_hunger: 75.0,
            speed_mult: 1.0,
            use_action: Some("EAT".to_owned()),
            ..ClientInvSlot::default()
        });
        view.entities.push(ClientEntitySnap {
            guid: Guid(200),
            prefab: "spiderden".to_owned(),
            prefab_hash: klei_hash("spiderden"),
            x: 6.0,
            z: 0.0,
            phys_radius: 1.0,
            effect_radius: 5.0,
            is_hostile: true,
            is_aggroed: false,
            is_hazard_or_web: true,
            ..ClientEntitySnap::default()
        });
        view.entities.push(ClientEntitySnap {
            guid: Guid(201),
            prefab: "spider".to_owned(),
            prefab_hash: klei_hash("spider"),
            x: 3.0,
            z: 0.0,
            phys_radius: 0.5,
            effect_radius: 0.5,
            is_hostile: true,
            is_aggroed: true,
            has_combat: true,
            ..ClientEntitySnap::default()
        });

        let enc = encode_native_v1(&view);
        if enc.obs.len() != NATIVE_V1_FLAT_OBS_DIM
            || enc.ids.len() != NATIVE_V1_FLAT_ID_DIM
            || enc.masks.len() != NATIVE_V1_FLAT_MASK_DIM
        {
            return Err("v1.0 Final encoded tensor dimensions mismatch".to_owned());
        }
        // self_obs[29] = has_nightvision, [42] = DefendOnly, [46..50] = waypoint (1, 0.5, 0, 0.5)
        if enc.obs[29] != 1.0
            || enc.obs[42] != 1.0
            || enc.obs[46] != 1.0
            || (enc.obs[47] - 0.5).abs() > 1e-5
            || (enc.obs[49] - 0.5).abs() > 1e-5
        {
            return Err("self_obs nightvision/task_mode/waypoint encoding mismatch".to_owned());
        }
        let inv_row = |slot: usize| -> &[f32] {
            let off = NATIVE_V1_OBS_INV_OFFSET + slot * NATIVE_V1_INV_FEAT_DIM;
            &enc.obs[off..off + NATIVE_V1_INV_FEAT_DIM]
        };
        if inv_row(1)[31] != 1.0
            || (inv_row(4)[15] - (-3.0 / 50.0)).abs() > 1e-5
            || inv_row(5)[13] != 1.0
            || inv_row(18)[5] != 1.0
            || enc.ids[18] != klei_hash("dragonpie")
        {
            return Err("inv_obs molehat/blue_cap/perogies/overflow mismatch".to_owned());
        }
        let ent0 = &enc.obs[NATIVE_V1_OBS_ENT_OFFSET..NATIVE_V1_OBS_ENT_OFFSET + NATIVE_V1_ENT_FEAT_DIM];
        let ent1 = &enc.obs[NATIVE_V1_OBS_ENT_OFFSET + NATIVE_V1_ENT_FEAT_DIM
            ..NATIVE_V1_OBS_ENT_OFFSET + 2 * NATIVE_V1_ENT_FEAT_DIM];
        // ent0 (spiderden): is_aggroed=0 (idx 14), effect_radius=5/10=0.5 (idx 27)
        // ent1 (spider): is_aggroed=1 (idx 14)
        if ent0[14] != 0.0 || (ent0[27] - 0.5).abs() > 1e-5 || ent1[14] != 1.0 {
            return Err("ent_obs is_aggroed/effect_radius mismatch".to_owned());
        }
        Ok(())
    }) {
        failures.push(e);
    }

    // 4. Native 9-verb legal masks & translator (`InvEquip=3` instant vs `InvUse=4` buffered!)
    if let Err(e) = check_gate("native_9_verb_masks_and_translator", || {
        let mut view = ZeroCheatView::default();
        view.inv[0] = Some(ClientInvSlot {
            guid: Guid(100),
            slot_kind: InvSlotKind::Hands,
            prefab: "lantern".to_owned(),
            accepts_fuel_type: FuelTypeKind::Cave,
            accepts_fuel_tags: vec!["CAVE".to_owned()],
            pct: 0.4,
            is_equippable: true,
            equip_slot: EquipSlotKind::Hands,
            equip_action: Some("UNEQUIP".to_owned()),
            ..ClientInvSlot::default()
        });
        view.inv[1] = Some(ClientInvSlot {
            guid: Guid(101),
            slot_kind: InvSlotKind::Head,
            prefab: "minerhat".to_owned(),
            accepts_fuel_type: FuelTypeKind::Cave,
            accepts_fuel_tags: vec!["CAVE".to_owned()],
            pct: 0.3,
            is_equippable: true,
            equip_slot: EquipSlotKind::Head,
            equip_action: Some("UNEQUIP".to_owned()),
            ..ClientInvSlot::default()
        });
        view.inv[3] = Some(ClientInvSlot {
            guid: Guid(103),
            slot_kind: InvSlotKind::Main,
            prefab: "lightbulb".to_owned(),
            fuel_type: FuelTypeKind::Cave,
            fuel_tag: Some("CAVE".to_owned()),
            is_edible: true,
            use_action: Some("EAT".to_owned()),
            ..ClientInvSlot::default()
        });
        view.inv[4] = Some(ClientInvSlot {
            guid: Guid(104),
            slot_kind: InvSlotKind::Main,
            prefab: "log".to_owned(),
            fuel_type: FuelTypeKind::Burnable,
            fuel_tag: Some("BURNABLE".to_owned()),
            ..ClientInvSlot::default()
        });
        view.inv[5] = Some(ClientInvSlot {
            guid: Guid(105),
            slot_kind: InvSlotKind::Main,
            prefab: "axe".to_owned(),
            is_equippable: true,
            equip_slot: EquipSlotKind::Hands,
            equip_action: Some("EQUIP".to_owned()),
            ..ClientInvSlot::default()
        });
        view.entities.push(ClientEntitySnap {
            guid: Guid(200),
            prefab: "lantern".to_owned(),
            x: 1.0,
            z: 0.0,
            accepts_fuel_type: FuelTypeKind::Cave,
            accepts_fuel_tags: vec!["CAVE".to_owned()],
            light_radius: 5.0,
            primary_action: Some("PICKUP".to_owned()),
            primary_kind: PrimaryActionKind::Pickup,
            secondary_action: Some("TURNOFF".to_owned()),
            ..ClientEntitySnap::default()
        });
        view.entities.push(ClientEntitySnap {
            guid: Guid(201),
            prefab: "campfire".to_owned(),
            x: -1.0,
            z: 0.0,
            is_cooker_or_fire: true,
            accepts_fuel_type: FuelTypeKind::Burnable,
            accepts_fuel_tags: vec!["BURNABLE".to_owned()],
            light_radius: 4.5,
            ..ClientEntitySnap::default()
        });
        view.recipes.push(ClientRecipeSnap {
            name: "torch".to_owned(),
            name_hash: klei_hash("torch"),
            can_build: true,
            knows_recipe: true,
            num_ingredients: 2,
            is_light_or_fire: true,
            ..ClientRecipeSnap::default()
        });

        view.masks.world_primary_mask[0] = 1;
        view.masks.world_secondary_mask[0] = 1;
        view.masks.inv_equip_mask[5] = 1;
        view.masks.inv_equip_actions[5] = Some("EQUIP".to_owned());
        view.masks.inv_use_mask[3] = 1;
        view.masks.inv_use_actions[3] = Some("EAT".to_owned());
        view.masks.inv_drop_mask[0] = 1;
        view.masks.inv_apply_inv_mask[3 * 32] = 1;
        view.masks.inv_apply_inv_actions.insert((3, 0), "ADDFUEL".to_owned());
        view.masks.inv_apply_inv_mask[3 * 32 + 1] = 1;
        view.masks.inv_apply_inv_actions.insert((3, 1), "ADDFUEL".to_owned());
        view.masks.inv_apply_world_mask[3 * 32] = 1;
        view.masks.inv_apply_world_actions.insert((3, 0), "ADDFUEL".to_owned());
        view.masks.inv_apply_world_mask[4 * 32 + 1] = 1;
        view.masks.inv_apply_world_actions.insert((4, 1), "ADDFUEL".to_owned());
        view.masks.craft_mask[0] = 1;
        view.masks.recompute_verb_mask();

        // InvEquip (verb=3) is move-active; InvUse (verb=4) is buffered (move-inactive); InvDrop (verb=5) is move-active!
        if !NativeVerb::InvEquip.is_move_active()
            || NativeVerb::InvUse.is_move_active()
            || !NativeVerb::InvDrop.is_move_active()
        {
            return Err("NativeVerb::is_move_active split mismatch".to_owned());
        }
        let r_eq = translate_native_action(
            &NativeAction {
                move_dir: 1,
                verb: NativeVerb::InvEquip as u8,
                arg1: 5,
                arg2: 0,
            },
            &view,
        )
        .map_err(|e| e.to_string())?;
        if r_eq.len() != 2 || r_eq[0].rpc_name() != "DirectWalking" || r_eq[1].rpc_name() != "UseItemFromInvTile" {
            return Err(format!("InvEquip must emit move + UseItemFromInvTile: {r_eq:?}"));
        }
        let r_eat = translate_native_action(
            &NativeAction {
                move_dir: 1,
                verb: NativeVerb::InvUse as u8,
                arg1: 3,
                arg2: 0,
            },
            &view,
        )
        .map_err(|e| e.to_string())?;
        if r_eat.len() != 1 || r_eat[0].rpc_name() != "UseItemFromInvTile" {
            return Err(format!("InvUse must suppress DirectWalking: {r_eat:?}"));
        }
        let r_inv_hat = translate_native_action(
            &NativeAction {
                move_dir: 2,
                verb: NativeVerb::InvApplyInv as u8,
                arg1: 3,
                arg2: 1,
            },
            &view,
        )
        .map_err(|e| e.to_string())?;
        if r_inv_hat
            != vec![ClientRpc::ControllerUseItemOnItemFromInvTile {
                action: "ADDFUEL".to_owned(),
                dst_guid: Guid(101),
                src_guid: Guid(103),
            }]
        {
            return Err(format!("lightbulb->minerhat RPC mismatch: {r_inv_hat:?}"));
        }
        let r_w_fire = translate_native_action(
            &NativeAction {
                move_dir: 1,
                verb: NativeVerb::InvApplyWorld as u8,
                arg1: 4,
                arg2: 1,
            },
            &view,
        )
        .map_err(|e| e.to_string())?;
        if r_w_fire
            != vec![ClientRpc::ControllerUseItemOnSceneFromInvTile {
                action: "ADDFUEL".to_owned(),
                src_guid: Guid(104),
                target_guid: Guid(201),
            }]
        {
            return Err(format!("log->campfire RPC mismatch: {r_w_fire:?}"));
        }
        if translate_native_action(
            &NativeAction {
                move_dir: 0,
                verb: 9,
                arg1: 0,
                arg2: 0,
            },
            &view,
        )
        .is_ok()
        {
            return Err("out-of-range verb 9 was erroneously accepted".to_owned());
        }
        // `F-017`: nonzero unused action bytes MUST be rejected!
        if translate_native_action(
            &NativeAction {
                move_dir: 1,
                verb: NativeVerb::None as u8,
                arg1: 1,
                arg2: 0,
            },
            &view,
        )
        .is_ok()
            || translate_native_action(
                &NativeAction {
                    move_dir: 0,
                    verb: NativeVerb::WorldPrimary as u8,
                    arg1: 0,
                    arg2: 1,
                },
                &view,
            )
            .is_ok()
        {
            return Err("F-017: nonzero unused action byte was accepted".to_owned());
        }
        Ok(())
    }) {
        failures.push(e);
    }

    // 5. Lag-Comp-OFF FIFO monotonicity + sim-tick ObsDelayRing + tick-boundary delivery (F-008..F-010)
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
        let mut first_move_tick: [Option<usize>; 3] = [None; 3];
        let mut r = [0.0f32; 1];
        let mut d = [0u8; 1];
        for (delay_ticks, slot) in first_move_tick.iter_mut().enumerate() {
            let rtt_ms = (delay_ticks as f32) * (1000.0 / 30.0);
            let mut p = SimPool::new(SimPoolConfig {
                num_envs: 1,
                scenario: PoolScenario::OverworldSurvival,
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
                p.step(&[NativeAction::move_only(1)], &mut r, &mut d)
                    .map_err(|e| e.to_string())?;
                if p.eval_player_pos(0).unwrap().0 > 1e-4 {
                    *slot = Some(s);
                    break;
                }
            }
        }
        if first_move_tick != [Some(0), Some(1), Some(2)] {
            return Err(format!(
                "RPC tick-boundary mismatch for delays 0/1/2 (F-035): got {first_move_tick:?}"
            ));
        }
        Ok(())
    }) {
        failures.push(e);
    }

    // 6. Fog-of-war gating + loopback URL & MapUNet response guards (F-002, F-004, F-044)
    if let Err(e) = check_gate("fog_of_war_and_map_oracle_guards", || {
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
        let overflow_resp = serde_json::json!({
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
        if parse_map_predict_response(&overflow_resp, "http", "surface", 10).is_ok() {
            return Err("oracle parser accepted f32-overflowing peak coordinate".to_owned());
        }
        Ok(())
    }) {
        failures.push(e);
    }

    // 7. Isolated Lua sandbox strips filesystem loaders & rejects bytecode (F-043)
    if let Err(e) = check_gate("isolated_client_lua_sandbox", || {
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

    // 8. `SimPool` & `C-ABI` `dst_pool_*` round-trip (`DstPoolObsSpec` v1.0 Final, 4 scenarios)
    if let Err(e) = check_gate("sim_pool_and_c_abi_native_v1", || unsafe {
        let mut spec_uninit = MaybeUninit::<DstPoolObsSpec>::uninit();
        if dst_pool_obs_spec(spec_uninit.as_mut_ptr()) != 0 {
            return Err("dst_pool_obs_spec failed on valid pointer".to_owned());
        }
        let spec = spec_uninit.assume_init();
        if spec != DstPoolObsSpec::native_v1()
            || spec.verb_actions != 9
            || spec.self_dim != 75
            || spec.ent_feat_dim != 33
            || spec.flat_obs_dim != 2347
            || spec.flat_id_dim != 120
            || spec.flat_mask_dim != 2250
        {
            return Err(format!("DstPoolObsSpec v1.2 mismatch: {spec:?}"));
        }
        if dst_pool_obs_spec(std::ptr::null_mut()) != -1 {
            return Err("dst_pool_obs_spec accepted null pointer".to_owned());
        }
        for scenario_id in 0..4u32 {
            let h = dst_pool_create(2, scenario_id, 42 + u64::from(scenario_id));
            if h.is_null() {
                return Err(format!(
                    "dst_pool_create returned null for scenario {scenario_id}"
                ));
            }
            let obs_p = dst_pool_obs_ptr(h);
            let id_p = dst_pool_id_ptr(h);
            let mask_p = dst_pool_mask_ptr(h);
            if obs_p.is_null() || id_p.is_null() || mask_p.is_null() {
                dst_pool_destroy(h);
                return Err("null buffer pointer from live DstPoolHandle".to_owned());
            }
            let acts = [NativeAction::move_only(1), NativeAction::move_only(0)];
            let mut rews = [MaybeUninit::<f32>::uninit(); 2];
            let mut dones = [MaybeUninit::<u8>::uninit(); 2];
            if dst_pool_step(h, acts.as_ptr(), obs_p.cast_mut(), dones.as_mut_ptr().cast()) != -1 {
                dst_pool_destroy(h);
                return Err("dst_pool_step accepted aliased internal obs_ptr".to_owned());
            }
            if dst_pool_step(
                h,
                acts.as_ptr(),
                rews.as_mut_ptr().cast(),
                dones.as_mut_ptr().cast(),
            ) != 0
            {
                dst_pool_destroy(h);
                return Err(format!("dst_pool_step failed on scenario {scenario_id}"));
            }
            let obs = std::slice::from_raw_parts(obs_p, 2 * NATIVE_V1_FLAT_OBS_DIM);
            let masks = std::slice::from_raw_parts(mask_p, 2 * NATIVE_V1_FLAT_MASK_DIM);
            if !obs.iter().all(|v| v.is_finite()) {
                dst_pool_destroy(h);
                return Err("non-finite float in C-ABI obs buffer".to_owned());
            }
            if !masks.iter().all(|&b| b <= 1) {
                dst_pool_destroy(h);
                return Err("mask byte outside {0, 1} in C-ABI mask buffer".to_owned());
            }
            if masks[NATIVE_V1_MASK_MOVE_OFFSET] != 1 || masks[NATIVE_V1_MASK_VERB_OFFSET] != 1 {
                dst_pool_destroy(h);
                return Err("STOP/NONE mask not 1 in C-ABI mask buffer".to_owned());
            }
            if scenario_id == 2
                && !masks[NATIVE_V1_MASK_INV_APPLY_INV_OFFSET
                    ..NATIVE_V1_MASK_INV_APPLY_INV_OFFSET + 1024]
                    .contains(&1)
            {
                dst_pool_destroy(h);
                return Err("CavesSurvival missing legal INV_APPLY_INV fuel pair".to_owned());
            }
            if scenario_id == 3
                && !masks[NATIVE_V1_MASK_INV_APPLY_WORLD_OFFSET
                    ..NATIVE_V1_MASK_INV_APPLY_WORLD_OFFSET + 1024]
                    .contains(&1)
            {
                dst_pool_destroy(h);
                return Err("AncientGuardian missing legal INV_APPLY_WORLD fuel pair".to_owned());
            }
            dst_pool_destroy(h);
        }
        Ok(())
    }) {
        failures.push(e);
    }

    if !failures.is_empty() {
        return Err(format!("{} truth-gate check(s) failed", failures.len()).into());
    }
    println!("truth-gate: all 8 independent dst_native_v1 (v1.0 Final) invariants PASSED");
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
                "native-trial",
                "--scenario",
                "spider-combat",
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

        for args in [
            vec![
                "dst-sim-cli",
                "native-trial",
                "--scenario",
                "ancient-guardian",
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
    fn profile_step_parses_all_scenarios_and_rejects_empty_measurements() {
        for name in [
            "overworld-survival",
            "spider-combat",
            "caves-survival",
            "ancient-guardian",
        ] {
            let cli = Cli::try_parse_from([
                "dst-sim-cli",
                "profile-step",
                "--scenario",
                name,
                "--warmup",
                "0",
                "--steps",
                "7",
            ])
            .unwrap();
            assert!(matches!(
                cli.command,
                Commands::ProfileStep {
                    steps: 7,
                    warmup: 0,
                    ..
                }
            ));
        }
        assert!(Cli::try_parse_from(["dst-sim-cli", "profile-step", "--steps", "0"]).is_err());
    }

    #[test]
    fn native_trial_cli_parses_all_scenarios() {
        for (raw, expected) in [
            ("overworld-survival", CliScenario::OverworldSurvival),
            ("spider-combat", CliScenario::SpiderCombat),
            ("caves-survival", CliScenario::CavesSurvival),
            ("ancient-guardian", CliScenario::AncientGuardian),
        ] {
            let parsed = Cli::try_parse_from([
                "dst-sim-cli",
                "native-trial",
                "--scenario",
                raw,
                "--steps",
                "25",
                "--seed",
                "99",
                "--latency-ms",
                "120.5",
            ])
            .unwrap_or_else(|e| panic!("failed parsing native-trial --scenario {raw}: {e}"));
            match parsed.command {
                Commands::NativeTrial {
                    scenario,
                    steps,
                    seed,
                    latency_ms,
                    ..
                } => {
                    assert_eq!(scenario, expected);
                    assert_eq!(steps, 25);
                    assert_eq!(seed, 99);
                    assert!((latency_ms - 120.5).abs() < 1e-4);
                }
                _ => panic!("expected Commands::NativeTrial"),
            }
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

    #[test]
    fn f028_f029_f030_trial_cli_rejects_replay_without_scripts_invalid_latency_and_matches_task_modes()
    {
        // `F-028`: `--replay` without `--scripts-zip` must fail CLI parsing for BOTH trial subcommands.
        for args in [
            vec![
                "dst-sim-cli",
                "native-trial",
                "--scenario",
                "overworld-survival",
                "--replay",
                "out.dstreplay",
            ],
            vec![
                "dst-sim-cli",
                "mapunet-trial",
                "--npz",
                "map.npz",
                "--replay",
                "out.dstreplay",
            ],
        ] {
            let err = Cli::try_parse_from(&args)
                .err()
                .expect("F-028: --replay without --scripts-zip must fail CLI parsing");
            assert!(
                err.to_string().contains("--scripts-zip"),
                "expected --scripts-zip error for {args:?}, got: {err}"
            );
        }
        // With `--scripts-zip`, `--replay` parses cleanly.
        assert!(Cli::try_parse_from([
            "dst-sim-cli",
            "native-trial",
            "--scenario",
            "spider-combat",
            "--scripts-zip",
            "scripts.zip",
            "--replay",
            "out.dstreplay",
        ])
        .is_ok());
        assert!(Cli::try_parse_from([
            "dst-sim-cli",
            "mapunet-trial",
            "--npz",
            "map.npz",
            "--scripts-zip",
            "scripts.zip",
            "--replay",
            "out.dstreplay",
        ])
        .is_ok());

        // `F-029`: reject NaN, inf, -inf, negative, and huge saturating latency values on BOTH commands.
        for bad_val in ["NaN", "inf", "-inf", "-1.0", "-0.01", "1e9"] {
            assert!(
                Cli::try_parse_from(["dst-sim-cli", "native-trial", "--latency-ms", bad_val])
                    .is_err(),
                "F-029: native-trial must reject --latency-ms {bad_val}"
            );
            assert!(
                Cli::try_parse_from([
                    "dst-sim-cli",
                    "mapunet-trial",
                    "--npz",
                    "map.npz",
                    "--rtt-ms",
                    bad_val,
                ])
                .is_err(),
                "F-029: mapunet-trial must reject --rtt-ms {bad_val}"
            );
        }

        // `F-030`: NativeScenario and PoolScenario share identical default TaskModes across all 4 scenarios.
        for (cli_sc, want) in [
            (CliScenario::OverworldSurvival, TaskMode::ForageSurvive),
            (CliScenario::CavesSurvival, TaskMode::ForageSurvive),
            (CliScenario::SpiderCombat, TaskMode::FightClear),
            (CliScenario::AncientGuardian, TaskMode::FightClear),
        ] {
            let native: NativeScenario = cli_sc.into();
            let pool: PoolScenario = cli_sc.into();
            assert_eq!(native.default_task_mode(), want);
            assert_eq!(pool.default_task_mode(), want);
        }
    }
}
