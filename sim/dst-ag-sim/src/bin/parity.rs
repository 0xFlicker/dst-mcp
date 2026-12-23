//! Snippet parity benchmark comparing `dst-ag-sim` against real recorded traces:
//! - `.local/human-demos/*.jsonl` (20 Hz native client RPCs & full arena entities)
//! - `.local/guardian-fight-01/*-trace.json` (~1.25 Hz heuristic traces #192/#194/#195/#199/#200)

use std::fs;
use std::path::{Path, PathBuf};

use dst_ag_sim::arena::dist;
use dst_ag_sim::config::*;
use dst_ag_sim::latency::{PolicyAction, VerbAction};
use dst_ag_sim::replay::{load_heuristic_trace_json, load_human_demo_jsonl};
use dst_ag_sim::ArenaEnv;

fn repo_root() -> PathBuf {
    // src/bin/parity.rs -> crate root is sim/dst-ag-sim -> repo root is ../..
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest
        .parent()
        .and_then(Path::parent)
        .unwrap_or(&manifest)
        .to_path_buf()
}

fn collect_files(dir: &Path, suffix: &str) -> Vec<PathBuf> {
    let Ok(rd) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out: Vec<PathBuf> = rd
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map_or(false, |n| n.ends_with(suffix))
        })
        .collect();
    out.sort();
    out
}

fn check_human_demos(dir: &Path) -> (usize, f32, f32) {
    let files = collect_files(dir, ".jsonl");
    if files.is_empty() {
        println!("[human-demos] No .jsonl files found in {}", dir.display());
        println!("              Status: PENDING live human demos (record with `node scripts/play-arena.mjs`).");
        return (0, 0.0, 0.0);
    }

    let mut total_snippets = 0usize;
    let mut sum_mean_err = 0.0f32;
    let mut max_err = 0.0f32;

    for path in &files {
        match load_human_demo_jsonl(path) {
            Ok(frames) if frames.len() >= 10 => {
                let name = path.file_name().unwrap().to_string_lossy();
                let mut cfg = SimConfig::default();
                cfg.latency = LatencyConfig::fixed_ms(180.0);
                let mut file_err_sum = 0.0f32;
                let mut file_max = 0.0f32;
                let mut file_n = 0usize;

                // Evaluate 5-second non-overlapping snippets (100 frames at ~20 Hz).
                for start in (0..frames.len().saturating_sub(20)).step_by(100) {
                    let end = (start + 100).min(frames.len() - 1);
                    let f0 = &frames[start];
                    cfg.kit.start_x = f0.px;
                    cfg.kit.start_z = f0.pz;
                    cfg.kit.hp = f0.hp.max(1.0);
                    cfg.kit.hunger = f0.hun;
                    cfg.kit.sanity = f0.san;
                    if let Some((gx, gz)) = f0.ag_pos {
                        cfg.kit.ag_x = gx;
                        cfg.kit.ag_z = gz;
                    }
                    let mut env = ArenaEnv::new(cfg.clone(), 42);
                    let mut snip_err = 0.0f32;
                    let mut cur_dir: Option<(f32, f32)> = None;
                    for i in start..end {
                        let fr = &frames[i];
                        let fnxt = &frames[i + 1];
                        for rpc in &fr.rpcs {
                            match rpc.rpc.as_str() {
                                "DirectWalking" | "DragWalking" => {
                                    if let (Some(dx), Some(dz)) = (rpc.x, rpc.z) {
                                        cur_dir = Some((dx, dz));
                                    }
                                }
                                "StopWalking" => cur_dir = None,
                                _ => {}
                            }
                        }
                        let dt = (fnxt.sim_t - fr.sim_t).clamp(0.0, 0.25);
                        let ticks = ((dt * TICK_RATE_HZ as f32).round() as usize).max(1);
                        env.set_free_walk_dir(cur_dir);
                        for _ in 0..ticks {
                            env.step_single_tick();
                        }
                        snip_err += dist(env.player.x, env.player.z, fnxt.px, fnxt.pz);
                    }
                    let mean_snip = snip_err / ((end - start) as f32);
                    file_err_sum += mean_snip;
                    file_max = file_max.max(mean_snip);
                    file_n += 1;
                    total_snippets += 1;
                    sum_mean_err += mean_snip;
                    max_err = max_err.max(mean_snip);
                }

                println!(
                    "[human-demos] {name}: {} frames, {file_n} snippets, mean_pos_drift={:.2}u, worst_snip={:.2}u",
                    frames.len(),
                    if file_n > 0 { file_err_sum / file_n as f32 } else { 0.0 },
                    file_max
                );
            }
            Ok(frames) => {
                println!(
                    "[human-demos] {}: skipped ({} frames < 10)",
                    path.display(),
                    frames.len()
                );
            }
            Err(e) => eprintln!("[human-demos] ERROR {e}"),
        }
    }

    let global_mean = if total_snippets > 0 {
        sum_mean_err / total_snippets as f32
    } else {
        0.0
    };
    (total_snippets, global_mean, max_err)
}

fn check_heuristic_traces(dir: &Path) {
    let files = collect_files(dir, "-trace.json");
    if files.is_empty() {
        println!("[traces] No *-trace.json files found in {}", dir.display());
        return;
    }

    let kit0 = StartingKit::world7_day974();
    println!(
        "\n[traces] Checking {} heuristic live traces against Day 9.74 World 7 kit & 30 Hz sim:",
        files.len()
    );

    let mut all_dmg_quanta = [0usize; 6]; // [4, 8, 10, 14, 20, other]
    let mut hun_err_sum = 0.0f32;
    let mut hun_n = 0usize;
    let mut san_gain_matches = 0usize;
    let mut san_gain_total = 0usize;
    let mut speed_ok = 0usize;
    let mut speed_total = 0usize;
    let mut track_err_sum = 0.0f32;
    let mut track_n = 0usize;
    let mut out_of_bounds = 0usize;
    let mut pts_total = 0usize;

    for path in &files {
        let name = path.file_name().unwrap().to_string_lossy();
        let tr = match load_heuristic_trace_json(path) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("[traces] ERROR {e}");
                continue;
            }
        };
        if tr.samples.len() < 2 {
            continue;
        }
        let s0 = &tr.samples[0];
        let start_d = dist(s0.px, s0.pz, kit0.start_x, kit0.start_z);
        let init_ag_d = dist(s0.px, s0.pz, kit0.ag_x, kit0.ag_z);

        // Configure sim matching trace sample 0 for kinematic & hunger tracking.
        let mut cfg = SimConfig::default();
        cfg.latency = LatencyConfig::fixed_ms(180.0);
        cfg.kit.start_x = s0.px;
        cfg.kit.start_z = s0.pz;
        cfg.kit.hp = s0.hp.max(1.0);
        cfg.kit.hunger = s0.hunger;
        cfg.kit.sanity = s0.sanity;
        let mut env = ArenaEnv::new(cfg, 1);

        let mut trace_err = 0.0f32;
        let mut trace_steps = 0usize;
        let mut max_obs_spd = 0.0f32;

        for i in 0..(tr.samples.len() - 1) {
            let a = &tr.samples[i];
            let b = &tr.samples[i + 1];
            pts_total += 1;
            if !env.arena.is_passable(a.px, a.pz) {
                out_of_bounds += 1;
            }
            let dt = (b.t_sec - a.t_sec).max(0.05);
            let seg_d = dist(a.px, a.pz, b.px, b.pz);
            let obs_spd = seg_d / dt;
            if obs_spd > max_obs_spd {
                max_obs_spd = obs_spd;
            }
            speed_total += 1;
            // Allow small RTT/interpolation burst margin over 6.0 u/s across 800 ms samples.
            if obs_spd <= WILSON_MOVE_SPEED * 1.15 {
                speed_ok += 1;
            }

            // Drive sim from current sim position toward target sample `b` using 10 Hz / 30 Hz physics.
            let dir_x = b.px - env.player.x;
            let dir_z = b.pz - env.player.z;
            let goal_d = (dir_x * dir_x + dir_z * dir_z).sqrt();
            let qdir = if goal_d > 0.25 {
                PolicyAction::quantize_dir(dir_x, dir_z)
            } else {
                0
            };
            let ticks = ((dt * TICK_RATE_HZ as f32).round() as usize).clamp(1, 60);
            env.latency.push(env.tick, PolicyAction::new(qdir, VerbAction::None), &mut env.rng);
            for _ in 0..ticks {
                env.step_single_tick();
            }
            // Snap comparison for pure 0.8s snippet drift, then re-sync to avoid multi-minute divergence.
            let err = dist(env.player.x, env.player.z, b.px, b.pz);
            trace_err += err;
            trace_steps += 1;
            track_err_sum += err;
            track_n += 1;
            env.player.x = b.px;
            env.player.z = b.pz;
            env.player.dead = false;
            env.done = false;

            // HP drop quanta check (armored 80% football helmet -> 4, 8, 10, 14, 20, 40)
            let dh = (a.hp - b.hp).round() as i32;
            if dh > 0 && b.hp > 0.0 {
                match dh {
                    4 => all_dmg_quanta[0] += 1,
                    8 => all_dmg_quanta[1] += 1,
                    10 => all_dmg_quanta[2] += 1,
                    14 => all_dmg_quanta[3] += 1,
                    20 => all_dmg_quanta[4] += 1,
                    _ => all_dmg_quanta[5] += 1,
                }
            }

            // Sanity kill gains (+15 crawler, +33 terrorbeak, +/-1 for tick rounding)
            let ds = (b.sanity - a.sanity).round() as i32;
            if ds >= 10 {
                san_gain_total += 1;
                if (13..=16).contains(&ds) || (31..=34).contains(&ds) {
                    san_gain_matches += 1;
                }
            }
        }

        // Hunger drain parity across entire run
        let slast = &tr.samples[tr.samples.len() - 1];
        let total_dur = slast.t_sec - s0.t_sec;
        let expected_hun = (s0.hunger - WILSON_HUNGER_DRAIN_PER_SEC * total_dur).max(0.0);
        // Live trace hunger can be +12.5 per blue_cap/glowberry eaten, so report raw delta honestly.
        let hun_residual = (slast.hunger - expected_hun).abs();
        hun_err_sum += hun_residual;
        hun_n += 1;

        // Initial sanity drain rate parity (until first gain or blue_cap drop).
        let mut san_rate_str = String::from("n/a");
        for smp in &tr.samples[1..] {
            if smp.sanity > s0.sanity || smp.sanity <= 20.0 {
                let sdt = (smp.t_sec - s0.t_sec).max(1.0);
                let live_spm = (s0.sanity - smp.sanity) / sdt * 60.0;
                // Compare against sim lit-cave + AG inverse-square aura at nominal 9.5u spacing.
                let sim_spm = (WILSON_CAVE_SANITY_DRAIN_PER_SEC
                    + AG_SANITY_AURA_PER_SEC * (4.0 / 9.5f32.powi(2)).min(1.0))
                    * 60.0;
                san_rate_str = format!("{live_spm:.1} vs sim {sim_spm:.1}/m");
                break;
            }
        }

        println!(
            "  {name}: dur={total_dur:.1}s, n={}, start_off={start_d:.2}u, ag_d0={init_ag_d:.2}u (trace={:.2}u), max_spd={max_obs_spd:.2}u/s, snip_err={:.2}u, san_drain={san_rate_str}, hun_end={:.0} (base_pred={expected_hun:.1})",
            tr.samples.len(),
            s0.mino_dist,
            if trace_steps > 0 { trace_err / trace_steps as f32 } else { 0.0 },
            slast.hunger,
        );
    }

    println!(
        "\n[parity-summary] bounds_contained={}/{pts_total}, speed<=6.9u/s={speed_ok}/{speed_total}, mean_0.8s_snip_err={:.2}u",
        pts_total - out_of_bounds,
        if track_n > 0 { track_err_sum / track_n as f32 } else { 0.0 }
    );
    println!(
        "[parity-summary] armored_dmg_quanta [4,8,10,14,20,other] = {:?}",
        all_dmg_quanta
    );
    println!(
        "[parity-summary] shadow_kill_sanity_gains (+15/+33 +/-2) = {san_gain_matches}/{san_gain_total}"
    );
    if hun_n > 0 {
        println!(
            "[parity-summary] mean_hunger_residual_vs_nodiet = {:.1} (positive residuals reflect eaten blue_caps/glowberries)",
            hun_err_sum / hun_n as f32
        );
    }

    // Verify 40->80% armor wear formula matches dst-ag-sim Player::apply_damage.
    let mut p_check = ArenaEnv::new(SimConfig::default(), 1);
    let d_crawler = p_check.player.apply_damage(CRAWLER_RAW_DAMAGE);
    let d_beak = p_check.player.apply_damage(BEAK_RAW_DAMAGE);
    let d_ag = p_check.player.apply_damage(AG_CHARGE_RAW_DAMAGE);
    let d_rock = p_check.player.apply_damage(PILLAR_FALLING_RAW_DAMAGE);
    println!(
        "[parity-summary] sim armored hit quanta: crawler={d_crawler:.1} beak={d_beak:.1} ag={d_ag:.1} cavein={d_rock:.1}"
    );
}

fn main() {
    let root = repo_root();
    println!("=== dst-ag-sim Snippet Parity Benchmark ===");
    println!(
        "Engine: {ENGINE_NAME} v{ENGINE_VERSION} | target DST build: {DST_TARGET_BUILD} | obs_schema={:016x} | fingerprint={:016x}\n",
        obs_schema_hash(),
        engine_fingerprint()
    );

    let (demo_n, demo_mean, demo_max) = check_human_demos(&root.join(".local/human-demos"));
    if demo_n > 0 {
        println!(
            "[human-demos] Aggregate: {demo_n} snippets, mean_drift={demo_mean:.2}u, max_drift={demo_max:.2}u"
        );
    }
    check_heuristic_traces(&root.join(".local/guardian-fight-01"));
    println!("\nNote: Live DST scripts.zip in-memory verification is pending on the Windows PC (DST is not installed on this workstation).");
}
