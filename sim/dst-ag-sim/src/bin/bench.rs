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

fn run_worker(num_steps: usize, seed_base: u64) -> (usize, usize) {
    let mut env = ArenaEnv::new(SimConfig::default(), seed_base);
    let mut bot = ScriptedBaseline::new();
    let mut kills = 0usize;
    let mut deaths = 0usize;
    let mut obs = env.observe();
    let mut ep = 0u64;
    for _ in 0..num_steps {
        let (act, _) = bot.act(&obs);
        let res = env.step(act);
        obs = res.obs;
        if res.done {
            match res.outcome {
                Outcome::AgKilled => kills += 1,
                Outcome::WilsonDied | Outcome::Timeout => deaths += 1,
                Outcome::Ongoing => {}
            }
            ep += 1;
            bot = ScriptedBaseline::new();
            obs = env.reset(seed_base.wrapping_add(ep));
        }
    }
    (kills, deaths)
}

fn export_replay(out_path: &PathBuf, seed: u64, rtt_ms: f32) {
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
    rep.write_to(out_path).expect("write replay");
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
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if let Some(pos) = args.iter().position(|a| a == "--export-replay") {
        let path = PathBuf::from(args.get(pos + 1).expect("missing output path"));
        let seed: u64 = args
            .iter()
            .position(|a| a == "--seed")
            .and_then(|i| args.get(i + 1))
            .and_then(|s| s.parse().ok())
            .unwrap_or(7);
        let rtt: f32 = args
            .iter()
            .position(|a| a == "--rtt")
            .and_then(|i| args.get(i + 1))
            .and_then(|s| s.parse().ok())
            .unwrap_or(180.0);
        export_replay(&path, seed, rtt);
        return;
    }

    let steps_per_thread = 100_000usize;
    let t0 = Instant::now();
    let (k1, d1) = run_worker(steps_per_thread, 1000);
    let dt1 = t0.elapsed().as_secs_f64();
    let sps_10hz_1t = steps_per_thread as f64 / dt1;
    let sps_30hz_1t = (steps_per_thread * TICKS_PER_ACTION as usize) as f64 / dt1;
    println!(
        "1 thread : {:.0} env-steps/s (10 Hz) | {:.0} sim-ticks/s (30 Hz) | kills={k1} deaths={d1} ({dt1:.3}s)",
        sps_10hz_1t, sps_30hz_1t
    );

    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let t1 = Instant::now();
    let mut handles = Vec::new();
    for tid in 0..n_threads {
        handles.push(thread::spawn(move || {
            run_worker(steps_per_thread, 10_000 + tid as u64 * 100)
        }));
    }
    let mut kt = 0usize;
    let mut dt = 0usize;
    for h in handles {
        let (k, d) = h.join().unwrap();
        kt += k;
        dt += d;
    }
    let dt_n = t1.elapsed().as_secs_f64();
    let total_steps = steps_per_thread * n_threads;
    let sps_10hz_n = total_steps as f64 / dt_n;
    let sps_30hz_n = (total_steps * TICKS_PER_ACTION as usize) as f64 / dt_n;
    println!(
        "{n_threads} threads: {:.0} env-steps/s (10 Hz) | {:.0} sim-ticks/s (30 Hz) | kills={kt} deaths={dt} ({dt_n:.3}s)",
        sps_10hz_n, sps_30hz_n
    );
}
