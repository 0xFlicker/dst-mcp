//! Throughput benchmark (`steps/sec`, 1 vs N threads) and optional replay exporter
//! for `sim/viewer/index.html`.
//!
//! Usage:
//!   cargo run --release --bin bench
//!   cargo run --release --bin bench -- --export-replay ../../.local/sim-rollout-baseline.json --seed 7

use std::env;
use std::path::PathBuf;
use std::thread;
use std::time::Instant;

use dst_ag_sim::baseline::ScriptedBaseline;
use dst_ag_sim::config::{SimConfig, TICKS_PER_ACTION};
use dst_ag_sim::guardian::AgState;
use dst_ag_sim::replay::SimReplay;
use dst_ag_sim::{ArenaEnv, Outcome};

#[derive(Default)]
struct BenchStats {
    ag_kills: usize,
    chest_wins: usize,
    deaths: usize,
    timeouts: usize,
}

fn run_worker(num_steps: usize, seed_base: u64) -> BenchStats {
    let mut env = ArenaEnv::new(SimConfig::default(), seed_base);
    let mut bot = ScriptedBaseline::new();
    let mut st = BenchStats::default();
    let mut obs = env.observe();
    let mut ep = 0u64;
    for _ in 0..num_steps {
        let (act, _) = bot.act(&obs);
        let res = env.step(act);
        obs = res.obs;
        if res.done {
            if env.ag.state == AgState::Dead {
                st.ag_kills += 1;
            }
            match res.outcome {
                Outcome::ChestOpened => st.chest_wins += 1,
                Outcome::WilsonDied => st.deaths += 1,
                Outcome::Timeout => st.timeouts += 1,
                Outcome::AgKilled | Outcome::Ongoing => {}
            }
            ep += 1;
            bot = ScriptedBaseline::new();
            obs = env.reset(seed_base.wrapping_add(ep));
        }
    }
    st
}

fn export_replay(out_path: &PathBuf, seed: u64, rtt_ms: f32) -> Result<(), String> {
    let mut cfg = SimConfig::default();
    cfg.latency = dst_ag_sim::config::LatencyConfig::fixed_ms(rtt_ms);
    let mut env = ArenaEnv::new(cfg, seed);
    let mut bot = ScriptedBaseline::new();
    let mut rep = SimReplay::start(&format!("baseline_seed_{seed}_rtt{rtt_ms:.0}ms"), &env);
    let mut obs = env.observe();
    let mut prev_ag_anim = env.ag.state.anim_name();
    let mut prev_p2 = false;
    let mut prev_hp = env.player.hp;

    rep.capture_frame(&env, 0, dst_ag_sim::latency::VerbAction::None, "start");
    for step_i in 0..9000u32 {
        let (act, phase) = bot.act(&obs);
        let res = env.step(act);
        obs = res.obs;

        let cur_anim = env.ag.state.anim_name();
        if cur_anim != prev_ag_anim {
            rep.record_event(env.sim_time(), "ag_anim", cur_anim);
            prev_ag_anim = cur_anim;
        }
        if env.ag.phase2 && !prev_p2 {
            prev_p2 = true;
            rep.record_event(env.sim_time(), "phase2", "AG <= 6000 HP (shadow_aligned)");
        }
        if env.player.hp + 0.5 < prev_hp {
            rep.record_event(
                env.sim_time(),
                "wilson_hit",
                format!("-{:.1} HP -> {:.1}", prev_hp - env.player.hp, env.player.hp),
            );
        }
        prev_hp = env.player.hp;

        // Capture at 5 Hz (every 2 policy steps) or on terminal frame for crisp compact replays.
        if step_i % 2 == 0 || res.done || env.ag.state == AgState::Dead {
            rep.capture_frame(&env, act.move_dir, act.verb, phase);
        }
        if res.done {
            rep.outcome = format!("{:?}", res.outcome);
            rep.record_event(env.sim_time(), "done", &rep.outcome.clone());
            break;
        }
    }
    rep.write_to(out_path)
        .map_err(|e| format!("failed to write replay {}: {e}", out_path.display()))?;
    println!(
        "Exported replay to {} ({} frames, outcome={}, t={:.1}s, ag_hp={:.0}, wilson_hp={:.1}, col_stuns={}, leap_stuns={})",
        out_path.display(),
        rep.frames.len(),
        rep.outcome,
        env.sim_time(),
        env.ag.hp,
        env.player.hp,
        env.ag.column_stuns,
        env.ag.leap_stuns
    );
    Ok(())
}

fn parse_args(args: &[String]) -> Result<Option<(PathBuf, u64, f32)>, String> {
    if args.is_empty() {
        return Ok(None);
    }
    let mut export_path: Option<PathBuf> = None;
    let mut seed: Option<u64> = None;
    let mut rtt: Option<f32> = None;
    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        let next_val = |idx: usize, flag: &str| -> Result<&str, String> {
            let v = args
                .get(idx + 1)
                .ok_or_else(|| format!("missing value for {flag}"))?;
            if v.starts_with("--") {
                return Err(format!("missing value for {flag} (got flag '{v}')"));
            }
            Ok(v.as_str())
        };
        match arg {
            "--export-replay" => {
                export_path = Some(PathBuf::from(next_val(i, arg)?));
                i += 2;
            }
            "--seed" => {
                let raw = next_val(i, arg)?;
                seed = Some(
                    raw.parse::<u64>()
                        .map_err(|_| format!("invalid --seed value '{raw}' (expected u64)"))?,
                );
                i += 2;
            }
            "--rtt" => {
                let raw = next_val(i, arg)?;
                let v = raw
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --rtt value '{raw}' (expected finite ms in 0..=2000)"))?;
                if !v.is_finite() || !(0.0..=2000.0).contains(&v) {
                    return Err(format!("invalid --rtt value '{raw}' (expected finite ms in 0..=2000)"));
                }
                rtt = Some(v);
                i += 2;
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
    }
    match export_path {
        Some(path) => Ok(Some((path, seed.unwrap_or(7), rtt.unwrap_or(180.0)))),
        None => Err("--seed/--rtt require --export-replay <path>".to_string()),
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    match parse_args(&args) {
        Ok(Some((path, seed, rtt))) => {
            if let Err(e) = export_replay(&path, seed, rtt) {
                eprintln!("bench error: {e}");
                std::process::exit(1);
            }
            return;
        }
        Ok(None) => {}
        Err(e) => {
            eprintln!("usage error: {e}\nusage: bench [--export-replay <path> [--seed <u64>] [--rtt <0..2000>]]");
            std::process::exit(2);
        }
    }

    let steps_per_thread = 100_000usize;
    let t0 = Instant::now();
    let s1 = run_worker(steps_per_thread, 1000);
    let dt1 = t0.elapsed().as_secs_f64();
    let sps_10hz_1t = steps_per_thread as f64 / dt1;
    let sps_30hz_1t = (steps_per_thread * TICKS_PER_ACTION as usize) as f64 / dt1;
    println!(
        "1 thread : {:.0} env-steps/s (10 Hz) | {:.0} sim-ticks/s (30 Hz) | ag_kills={} chest_wins={} deaths={} timeouts={} ({dt1:.3}s)",
        sps_10hz_1t, sps_30hz_1t, s1.ag_kills, s1.chest_wins, s1.deaths, s1.timeouts
    );

    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let t1 = Instant::now();
    let mut handles = Vec::new();
    for tid in 0..n_threads {
        handles.push(thread::spawn(move || {
            run_worker(steps_per_thread, 10_000 + tid as u64 * 100)
        }));
    }
    let mut st = BenchStats::default();
    for h in handles {
        let w = h.join().unwrap();
        st.ag_kills += w.ag_kills;
        st.chest_wins += w.chest_wins;
        st.deaths += w.deaths;
        st.timeouts += w.timeouts;
    }
    let dt_n = t1.elapsed().as_secs_f64();
    let total_steps = steps_per_thread * n_threads;
    let sps_10hz_n = total_steps as f64 / dt_n;
    let sps_30hz_n = (total_steps * TICKS_PER_ACTION as usize) as f64 / dt_n;
    println!(
        "{n_threads} threads: {:.0} env-steps/s (10 Hz) | {:.0} sim-ticks/s (30 Hz) | ag_kills={} chest_wins={} deaths={} timeouts={} ({dt_n:.3}s)",
        sps_10hz_n, sps_30hz_n, st.ag_kills, st.chest_wins, st.deaths, st.timeouts
    );
}
