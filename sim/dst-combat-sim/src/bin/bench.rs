//! Pure-Rust 1-thread & multi-thread throughput benchmark (`steps/sec` at 10 Hz & `ticks/sec` at 30 Hz)
//! and CLI replay exporter (`dst_combat_sim_replay` for `sim/combat_viewer/index.html`).
//!
//! Usage:
//!   cargo run --release --bin bench
//!   cargo run --release --bin bench -- --export-replay ../../.local/combat-replay.json --scenario 46 --seed 7

use std::env;
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use dst_combat_sim::arena::ArenaBank;
use dst_combat_sim::baseline::ScriptedBaseline;
use dst_combat_sim::config::*;
use dst_combat_sim::replay::SimReplay;
use dst_combat_sim::{CombatEnv, Outcome};

#[derive(Default)]
struct BenchStats {
    wins: usize,
    escapes: usize,
    deaths: usize,
    timeouts: usize,
    kills: usize,
}

fn run_worker(bank: Arc<ArenaBank>, num_steps: usize, seed_base: u64, stage: u8) -> BenchStats {
    let cfg = SimConfig::training(stage);
    let mut env = CombatEnv::new(bank, cfg, seed_base);
    let mut bot = ScriptedBaseline::new();
    let mut st = BenchStats::default();
    let mut obs = env.observe();
    let mut mask = env.action_mask();
    let mut ep = 0u64;
    for _ in 0..num_steps {
        let act = bot.act(&obs, &mask.move_ok, &mask.verb_ok);
        let res = env.step(act);
        obs = res.obs;
        mask = res.mask;
        if res.done {
            st.kills += env.kills as usize;
            match res.outcome {
                Outcome::Won => st.wins += 1,
                Outcome::Escaped => st.escapes += 1,
                Outcome::WilsonDied => st.deaths += 1,
                Outcome::Timeout => st.timeouts += 1,
                Outcome::Ongoing => {}
            }
            ep += 1;
            bot = ScriptedBaseline::new();
            obs = env.reset(seed_base.wrapping_add(ep));
            mask = env.action_mask();
        }
    }
    st
}

fn export_replay(out_path: &PathBuf, scenario_id: u32, seed: u64, rtt_ms: f32) -> Result<(), String> {
    let bank = ArenaBank::try_load_default_split("val");
    let mut cfg = SimConfig::default();
    cfg.scenario_id = Some(scenario_id);
    cfg.latency = LatencyConfig::fixed_ms(rtt_ms);
    let mut env = CombatEnv::new(bank, cfg, seed);
    let mut bot = ScriptedBaseline::new();
    let mut rep = SimReplay::start(&format!("baseline_sc{scenario_id}_seed{seed}"), &env);
    let mut obs = env.observe();
    let mut mask = env.action_mask();
    rep.capture_frame(&env, dst_combat_sim::latency::PolicyAction::HOLD, 0.0);

    for _ in 0..2400 {
        let mut act = bot.act(&obs, &mask.move_ok, &mask.verb_ok);
        if let Some(sl) = act.verb.pointer_slot() {
            act.target_guid = env.last_obs_meta.slot_guids[sl];
        } else if let Some(sl) = act.verb.loot_slot() {
            act.target_guid = env.last_obs_meta.loot_guids[sl];
        }
        let res = env.step(act);
        obs = res.obs;
        mask = res.mask;
        rep.capture_frame(&env, act, res.reward);
        if res.done {
            rep.outcome = res.outcome.name().to_string();
            rep.record_event(env.sim_time(), "done", rep.outcome.clone());
            break;
        }
    }
    rep.write_to(out_path).map_err(|e| e.to_string())?;
    println!(
        "Exported replay -> {} ({} frames, outcome={}, t={:.1}s, kills={}, hp={:.1}, hits_taken={})",
        out_path.display(),
        rep.frames.len(),
        rep.outcome,
        env.sim_time(),
        env.kills,
        env.player.hp,
        env.player.hits_taken
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if !args.is_empty() {
        let mut out_path: Option<PathBuf> = None;
        let mut scenario_id = 46u32;
        let mut seed = 7u64;
        let mut rtt = 185.0f32;
        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--export-replay" if i + 1 < args.len() => {
                    out_path = Some(PathBuf::from(&args[i + 1]));
                    i += 2;
                }
                "--scenario" if i + 1 < args.len() => {
                    scenario_id = args[i + 1].parse().unwrap_or(46);
                    i += 2;
                }
                "--seed" if i + 1 < args.len() => {
                    seed = args[i + 1].parse().unwrap_or(7);
                    i += 2;
                }
                "--rtt" if i + 1 < args.len() => {
                    rtt = args[i + 1].parse().unwrap_or(185.0);
                    i += 2;
                }
                _ => {
                    eprintln!("usage: bench [--export-replay <path> --scenario <id> --seed <u64> --rtt <ms>]");
                    std::process::exit(2);
                }
            }
        }
        if let Some(p) = out_path {
            if let Err(e) = export_replay(&p, scenario_id, seed, rtt) {
                eprintln!("export error: {e}");
                std::process::exit(1);
            }
            return;
        }
    }

    let bank = ArenaBank::try_load_default_split("train");
    println!(
        "dst-combat-sim (combat_v2) | arenas={} | OBS_SCHEMA_HASH=0x{:016x} | ENGINE_FINGERPRINT=0x{:016x}",
        bank.arenas.len(),
        obs_schema_hash(),
        engine_fingerprint()
    );

    let steps_per_thread = 100_000usize;
    let t0 = Instant::now();
    let s1 = run_worker(Arc::clone(&bank), steps_per_thread, 1000, 3);
    let dt1 = t0.elapsed().as_secs_f64();
    let sps_10hz_1t = steps_per_thread as f64 / dt1;
    let sps_30hz_1t = (steps_per_thread * TICKS_PER_ACTION as usize) as f64 / dt1;
    println!(
        "1 thread  : {:9.0} env-steps/s (10 Hz) | {:10.0} sim-ticks/s (30 Hz) | wins={} esc={} deaths={} to={} kills={} ({dt1:.3}s)",
        sps_10hz_1t, sps_30hz_1t, s1.wins, s1.escapes, s1.deaths, s1.timeouts, s1.kills
    );

    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let t1 = Instant::now();
    let mut handles = Vec::new();
    for tid in 0..n_threads {
        let b = Arc::clone(&bank);
        handles.push(thread::spawn(move || {
            run_worker(b, steps_per_thread, 10_000 + (tid as u64) * 1000, 3)
        }));
    }
    let mut st = BenchStats::default();
    for h in handles {
        let w = h.join().unwrap();
        st.wins += w.wins;
        st.escapes += w.escapes;
        st.deaths += w.deaths;
        st.timeouts += w.timeouts;
        st.kills += w.kills;
    }
    let dt_n = t1.elapsed().as_secs_f64();
    let total_steps = steps_per_thread * n_threads;
    let sps_10hz_n = total_steps as f64 / dt_n;
    let sps_30hz_n = (total_steps * TICKS_PER_ACTION as usize) as f64 / dt_n;
    println!(
        "{n_threads:2} threads: {:9.0} env-steps/s (10 Hz) | {:10.0} sim-ticks/s (30 Hz) | wins={} esc={} deaths={} to={} kills={} ({dt_n:.3}s)",
        sps_10hz_n, sps_30hz_n, st.wins, st.escapes, st.deaths, st.timeouts, st.kills
    );
}
