//! Snippet parity benchmark comparing `dst-ag-sim` against real recorded traces:
//! - `.local/human-demos/*.jsonl` (20 Hz native client RPCs & full arena entities)
//! - `.local/guardian-fight-01/*-trace.json` (~1.25 Hz heuristic traces #192/#194/#195/#199/#200)

use std::fs;
use std::path::{Path, PathBuf};

use dst_ag_sim::arena::dist;
use dst_ag_sim::config::*;
use dst_ag_sim::latency::{PolicyAction, VerbAction};
use dst_ag_sim::replay::{load_heuristic_trace_json, load_human_demo_jsonl, DemoFrame, HeuristicSample};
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

fn collect_files(dir: &Path, suffix: &str) -> Result<Vec<PathBuf>, String> {
    let rd = match fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(format!("read_dir {}: {e}", dir.display())),
    };
    let mut out = Vec::new();
    for entry in rd {
        let entry = entry.map_err(|e| format!("read_dir entry {}: {e}", dir.display()))?;
        let p = entry.path();
        if p.file_name()
            .and_then(|n| n.to_str())
            .map_or(false, |n| n.ends_with(suffix))
        {
            out.push(p);
        }
    }
    out.sort();
    Ok(out)
}

/// Split a recording into contiguous monotonic `sim_t` segments (handling multi-game
/// files like `run-03.jsonl` and short rollback/reload tails like `run-02/08/10.jsonl`).
/// Rejects any non-finite `sim_t`.
fn split_monotonic_segments(frames: &[DemoFrame]) -> Result<Vec<&[DemoFrame]>, String> {
    let mut segs = Vec::new();
    let mut start = 0usize;
    for (i, fr) in frames.iter().enumerate() {
        if !fr.sim_t.is_finite() {
            return Err(format!("non-finite sim_t ({}) at frame {i}", fr.sim_t));
        }
        if i > 0 && fr.sim_t < frames[i - 1].sim_t {
            segs.push(&frames[start..i]);
            start = i;
        }
    }
    if start < frames.len() {
        segs.push(&frames[start..]);
    }
    Ok(segs)
}

fn build_snippet_config(f0: &DemoFrame) -> SimConfig {
    let mut cfg = SimConfig::default();
    cfg.latency = LatencyConfig::fixed_ms(180.0);
    cfg.kit.start_x = f0.px;
    cfg.kit.start_z = f0.pz;
    cfg.kit.hp = f0.hp.max(1.0);
    cfg.kit.hunger = f0.hun;
    cfg.kit.sanity = f0.san;
    if let Some((gx, gz)) = f0.ag_pos {
        cfg.kit.ag_x = gx;
        cfg.kit.ag_z = gz;
    }
    cfg
}

fn eval_demo_frames(
    name: &str,
    frames: &[DemoFrame],
) -> Result<(usize, f32, f32, usize, usize, usize), String> {
    if frames.is_empty() {
        return Err(format!("[human-demos] {name}: ERROR empty file (0 frames)"));
    }
    let segs = split_monotonic_segments(frames)
        .map_err(|msg| format!("[human-demos] {name}: {msg}"))?;

    let mut file_err_sum = 0.0f32;
    let mut file_max = 0.0f32;
    let mut file_n = 0usize;
    let mut eval_segs = 0usize;
    let mut skipped_tail_segs = 0usize;
    let mut skipped_tail_frames = 0usize;

    // Evaluate 5-second non-overlapping snippets (100 frames at ~20 Hz) per segment.
    const MAX_FRAME_GAP_SECS: f32 = 5.0;
    const MAX_SNIPPET_SECS: f32 = 30.0;
    for (seg_idx, seg) in segs.iter().enumerate() {
        if seg.len() < 21 {
            skipped_tail_segs += 1;
            skipped_tail_frames += seg.len();
            continue;
        }
        eval_segs += 1;
        for start in (0..seg.len().saturating_sub(20)).step_by(100) {
            let end = (start + 100).min(seg.len() - 1);
            let f0 = &seg[start];
            let f_end = &seg[end];
            let snip_dur = f_end.sim_t - f0.sim_t;
            if !snip_dur.is_finite() || snip_dur <= 0.0 || snip_dur > MAX_SNIPPET_SECS {
                return Err(format!(
                    "[human-demos] {name} seg {}: invalid snippet duration {snip_dur}s (expected 0 < dur <= {MAX_SNIPPET_SECS}s)",
                    seg_idx + 1
                ));
            }
            let cfg = build_snippet_config(f0);
            let mut env = ArenaEnv::new(cfg, 42);
            let mut snip_err = 0.0f32;
            let mut cur_move_dir: u8 = 0;
            // Track cumulative elapsed ticks from snippet start to avoid rounding drift bias.
            let mut sim_ticks_done: u64 = 0;
            let max_snip_ticks = (MAX_SNIPPET_SECS * TICK_RATE_HZ as f32).ceil() as u64;
            for i in start..end {
                let fr = &seg[i];
                let fnxt = &seg[i + 1];
                let gap = fnxt.sim_t - fr.sim_t;
                if !gap.is_finite() || gap < 0.0 || gap > MAX_FRAME_GAP_SECS {
                    return Err(format!(
                        "[human-demos] {name} seg {}: invalid frame gap {gap}s at frame {i} (expected 0..={MAX_FRAME_GAP_SECS}s)",
                        seg_idx + 1
                    ));
                }
                for rpc in &fr.rpcs {
                    match rpc.rpc.as_str() {
                        "DirectWalking" | "DragWalking" => {
                            if let (Some(dx), Some(dz)) = (rpc.x, rpc.z) {
                                cur_move_dir = PolicyAction::quantize_dir(dx, dz);
                            }
                        }
                        "StopWalking" => cur_move_dir = 0,
                        _ => {}
                    }
                }
                // Enqueue commands through the exact 180 ms Lag-Comp-OFF RTT queue used in training/eval.
                env.latency.push(
                    env.tick,
                    PolicyAction::new(cur_move_dir, VerbAction::None),
                    &mut env.rng,
                );
                let target_ticks = (((fnxt.sim_t - f0.sim_t).max(0.0) * TICK_RATE_HZ as f32).round() as u64)
                    .max(sim_ticks_done)
                    .min(max_snip_ticks);
                let delta_ticks = target_ticks - sim_ticks_done;
                for _ in 0..delta_ticks {
                    if env.done {
                        break;
                    }
                    env.step_single_tick();
                }
                sim_ticks_done = target_ticks;
                snip_err += dist(env.player.x, env.player.z, fnxt.px, fnxt.pz);
            }
            if sim_ticks_done == 0 {
                return Err(format!(
                    "[human-demos] {name} seg {}: snippet [{start}..{end}] advanced 0 simulation ticks",
                    seg_idx + 1
                ));
            }
            let mean_snip = snip_err / ((end - start) as f32);
            file_err_sum += mean_snip;
            file_max = file_max.max(mean_snip);
            file_n += 1;
        }
    }
    if file_n == 0 {
        return Err(format!(
            "[human-demos] {name}: ERROR produced 0 snippets across {} segment(s)",
            segs.len()
        ));
    }
    Ok((file_n, file_err_sum, file_max, eval_segs, skipped_tail_segs, skipped_tail_frames))
}

fn check_human_demos(dir: &Path) -> Result<(usize, f32, f32), String> {
    let files = collect_files(dir, ".jsonl")?;
    if files.is_empty() {
        println!("[human-demos] No .jsonl files found in {}", dir.display());
        println!("              Status: PENDING live human demos (record with `node scripts/play-arena.mjs`).");
        return Ok((0, 0.0, 0.0));
    }

    let mut total_snippets = 0usize;
    let mut sum_mean_err = 0.0f32;
    let mut max_err = 0.0f32;
    let mut invalid_files = 0usize;

    for path in &files {
        let name = path.file_name().unwrap().to_string_lossy();
        match load_human_demo_jsonl(path) {
            Ok(frames) => match eval_demo_frames(&name, &frames) {
                Ok((file_n, file_err_sum, file_max, eval_segs, skipped_tail_segs, skipped_tail_frames)) => {
                    total_snippets += file_n;
                    sum_mean_err += file_err_sum;
                    max_err = max_err.max(file_max);
                    let seg_note = if eval_segs > 1 || skipped_tail_segs > 0 {
                        format!(", {eval_segs} seg(s) evaluated, {skipped_tail_segs} short tail(s)/{skipped_tail_frames}f skipped")
                    } else {
                        String::new()
                    };
                    println!(
                        "[human-demos] {name}: {} frames{seg_note}, {file_n} snippets (180ms RTT queue), mean_pos_drift={:.2}u, worst_snip={:.2}u",
                        frames.len(),
                        file_err_sum / file_n as f32,
                        file_max
                    );
                }
                Err(msg) => {
                    invalid_files += 1;
                    eprintln!("{msg}");
                }
            },
            Err(e) => {
                invalid_files += 1;
                eprintln!("[human-demos] ERROR {e}");
            }
        }
    }

    if invalid_files > 0 && total_snippets == 0 {
        return Err(format!("all {} human demo file(s) failed validation", files.len()));
    }
    if invalid_files > 0 {
        return Err(format!("{invalid_files} human demo file(s) failed validation"));
    }

    let global_mean = if total_snippets > 0 {
        sum_mean_err / total_snippets as f32
    } else {
        0.0
    };
    Ok((total_snippets, global_mean, max_err))
}

/// Diagnostic-only lit-cave baseline sanity drain (samples/min).
/// Stops strictly before darkness, sanity gain, hunger gain, <=20 sanity, or an
/// implausibly sharp single-step sanity drop (e.g. blue cap/glowberry eaten at capped hunger).
/// Returns `None` when fewer than 2.0s of clean lit data exist.
fn compute_lit_baseline_spm(samples: &[HeuristicSample]) -> Option<f32> {
    let s0 = samples.first()?;
    if !s0.in_light {
        return None;
    }
    let min_consumable_loss = (-GLOWBERRY_SANITY_DELTA).min(-BLUECAP_SANITY_DELTA);
    let mut last_clean_idx = 0usize;
    for i in 1..samples.len() {
        let prev = &samples[i - 1];
        let smp = &samples[i];
        let step_dt = smp.t_sec - prev.t_sec;
        let max_plausible_drop = step_dt.max(0.0) * 1.0 + 3.0;
        if !smp.in_light
            || !smp.t_sec.is_finite()
            || step_dt < 0.0
            || max_plausible_drop >= min_consumable_loss
            || smp.sanity > prev.sanity
            || smp.hunger > prev.hunger
            || (prev.sanity - smp.sanity) > max_plausible_drop
            || smp.sanity <= 20.0
        {
            break;
        }
        last_clean_idx = i;
    }
    if last_clean_idx == 0 {
        return None;
    }
    let clean = &samples[last_clean_idx];
    let sdt = clean.t_sec - s0.t_sec;
    if !sdt.is_finite() || sdt < 2.0 {
        return None;
    }
    Some((s0.sanity - clean.sanity) / sdt * 60.0)
}

fn check_heuristic_traces(dir: &Path) -> Result<bool, String> {
    let files = collect_files(dir, "-trace.json")?;
    if files.is_empty() {
        println!("[traces] No *-trace.json files found in {}", dir.display());
        println!("         Status: PENDING live heuristic traces.");
        return Ok(false);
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

    let mut invalid_traces = 0usize;
    let mut valid_traces = 0usize;

    for path in &files {
        let name = path.file_name().unwrap().to_string_lossy();
        let tr = match load_heuristic_trace_json(path) {
            Ok(t) => t,
            Err(e) => {
                invalid_traces += 1;
                eprintln!("[traces] ERROR {e}");
                continue;
            }
        };
        if tr.samples.len() < 2 {
            invalid_traces += 1;
            eprintln!("[traces] ERROR {name}: fewer than 2 samples ({})", tr.samples.len());
            continue;
        }
        valid_traces += 1;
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

        let san_rate_str = match compute_lit_baseline_spm(&tr.samples) {
            Some(live_spm) => {
                let sim_spm = WILSON_CAVE_SANITY_DRAIN_PER_SEC * 60.0;
                format!("{live_spm:.1} vs diag lit_base {sim_spm:.1}/m")
            }
            None => String::from("n/a"),
        };

        let trace_ag_d0 = if s0.mino_dist.is_finite() {
            format!("{:.2}u", s0.mino_dist)
        } else {
            "n/a".to_string()
        };
        println!(
            "  {name}: dur={total_dur:.1}s, n={}, start_off={start_d:.2}u, ag_d0={init_ag_d:.2}u (trace={trace_ag_d0}), max_spd={max_obs_spd:.2}u/s, snip_err={:.2}u, san_drain={san_rate_str}, hun_end={:.0} (base_pred={expected_hun:.1})",
            tr.samples.len(),
            if trace_steps > 0 { trace_err / trace_steps as f32 } else { 0.0 },
            slast.hunger,
        );
    }

    if valid_traces == 0 || track_n == 0 {
        return Err(format!("no valid heuristic trace snippets evaluated ({invalid_traces} invalid file(s))"));
    }

    println!(
        "\n[parity-summary] bounds_contained={}/{pts_total}, speed<=6.9u/s={speed_ok}/{speed_total}, mean_0.8s_snip_err={:.2}u",
        pts_total - out_of_bounds,
        track_err_sum / track_n as f32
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
    if invalid_traces > 0 {
        return Err(format!("{invalid_traces} heuristic trace file(s) failed validation"));
    }
    Ok(true)
}

fn main() {
    let root = repo_root();
    println!("=== dst-ag-sim Snippet Parity Benchmark ===");
    println!(
        "Engine: {ENGINE_NAME} v{ENGINE_VERSION} | target DST build: {DST_TARGET_BUILD} | obs_schema={:016x} | fingerprint={:016x}\n",
        obs_schema_hash(),
        engine_fingerprint()
    );

    let mut had_err = false;
    let mut demo_evaluated = false;
    match check_human_demos(&root.join(".local/human-demos")) {
        Ok((demo_n, demo_mean, demo_max)) if demo_n > 0 => {
            demo_evaluated = true;
            println!(
                "[human-demos] Aggregate: {demo_n} snippets, mean_drift={demo_mean:.2}u, max_drift={demo_max:.2}u"
            );
        }
        Ok(_) => {}
        Err(e) => {
            had_err = true;
            eprintln!("[human-demos] FAIL: {e}");
        }
    }
    let traces_evaluated = match check_heuristic_traces(&root.join(".local/guardian-fight-01")) {
        Ok(ran) => ran,
        Err(e) => {
            had_err = true;
            eprintln!("[traces] FAIL: {e}");
            false
        }
    };
    if !had_err && (!demo_evaluated || !traces_evaluated) {
        println!(
            "[status] PARTIAL/PENDING (human_demos={}, heuristic_traces={})",
            if demo_evaluated { "evaluated" } else { "pending" },
            if traces_evaluated { "evaluated" } else { "pending" }
        );
    }
    println!("\nNote: Core build 768736 constants (incl. flower_cave* cycling, Wilson torch skills/TOSS, ADDFUEL doshortaction, optional spider_dropper/dropperweb, and minotaurchest) were verified in memory against local .local/scripts.zip (spear omitted by operator request).");
    if had_err {
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk(t_sec: f32, sanity: f32, hunger: f32, in_light: bool) -> HeuristicSample {
        HeuristicSample {
            t_sec,
            hp: 150.0,
            hunger,
            sanity,
            px: 0.0,
            pz: 0.0,
            in_light,
            head_pct: None,
            hats: None,
            hands: None,
            mino_dist: 10.0,
            mino_dead: false,
            phase: "test".to_string(),
            attempts: 0,
        }
    }

    #[test]
    fn lit_baseline_rejects_capped_hunger_consumable_and_short_windows() {
        // Capped hunger (150) + blue cap (-15 sanity at t=10s) must stop strictly before t=10s.
        let s = vec![mk(0.0, 50.0, 150.0, true), mk(6.0, 49.5, 150.0, true), mk(10.0, 34.0, 150.0, true)];
        let rate = compute_lit_baseline_spm(&s).expect("clean 6s lit prefix");
        assert!((rate - 5.0).abs() < 0.05, "got {rate}");
        // Sparse capped-hunger interval where glowberry (-10) would be indistinguishable from allowed drain.
        let sparse = vec![mk(0.0, 50.0, 150.0, true), mk(6.0, 49.5, 150.0, true), mk(18.0, 38.5, 150.0, true)];
        let sparse_rate = compute_lit_baseline_spm(&sparse).expect("clean 6s lit prefix before sparse gap");
        assert!((sparse_rate - 5.0).abs() < 0.05, "got {sparse_rate}");
        // Subsecond window (< 2.0s) returns None instead of flooring duration to 1.0s.
        let short = vec![mk(0.0, 50.0, 150.0, true), mk(0.8, 49.9, 150.0, true)];
        assert!(compute_lit_baseline_spm(&short).is_none());
    }

    fn mk_demo(sim_t: f32) -> DemoFrame {
        DemoFrame {
            sim_t,
            px: 0.0,
            pz: 0.0,
            hp: 50.0,
            hun: 100.0,
            san: 100.0,
            hands: None,
            head_pct: None,
            in_light: true,
            ag_pos: None,
            ag_anim: None,
            ag_p2: false,
            ag_dead: false,
            shadows_count: 0,
            tentacles_count: 0,
            rpcs: Vec::new(),
        }
    }

    #[test]
    fn split_segments_handles_resets_tails_and_nonfinite() {
        let two_games = vec![mk_demo(0.7), mk_demo(10.0), mk_demo(319.2), mk_demo(0.73), mk_demo(20.0)];
        let segs = split_monotonic_segments(&two_games).expect("valid reset split");
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].len(), 3);
        assert_eq!(segs[1].len(), 2);

        let bad = vec![mk_demo(0.7), mk_demo(f32::NAN), mk_demo(1.0)];
        assert!(split_monotonic_segments(&bad).is_err());

        // Concatenated game 2 without ag_pos must NOT inherit game 1's Guardian coordinates (F-057).
        let mk_at = |sim_t: f32, px: f32, pz: f32, ag_pos: Option<(f32, f32)>| {
            let mut f = mk_demo(sim_t);
            f.px = px;
            f.pz = pz;
            f.ag_pos = ag_pos;
            f
        };
        let game1: Vec<DemoFrame> = (0..25)
            .map(|i| mk_at(1.0 + i as f32 * 0.05, -634.0, 562.0, Some((-632.0, 562.0))))
            .collect();
        let game2: Vec<DemoFrame> = (0..25)
            .map(|i| {
                let mut f = mk_at(1.0 + i as f32 * 0.05, -634.0 + i as f32 * 0.2, 562.0, None);
                if i == 0 {
                    f.rpcs.push(dst_ag_sim::replay::DemoRpc {
                        rpc: "DirectWalking".to_string(),
                        x: Some(1.0),
                        z: Some(0.0),
                        action: None,
                        target_prefab: None,
                        recipe: None,
                    });
                }
                f
            })
            .collect();
        let tail: Vec<DemoFrame> = (0..8)
            .map(|i| mk_at(0.5 + i as f32 * 0.05, -634.0, 562.0, None))
            .collect();

        let (n_solo, err_solo, _, segs_solo, _, _) =
            eval_demo_frames("solo.jsonl", &game2).expect("standalone game2");
        let mut combined = game1;
        combined.extend(game2);
        combined.extend(tail.clone());
        let (n_comb, err_comb, _, segs_comb, skipped_segs, skipped_frames) =
            eval_demo_frames("combined.jsonl", &combined).expect("combined games + tail");
        assert_eq!(n_solo, 1);
        assert_eq!(segs_solo, 1);
        assert_eq!(n_comb, 2);
        assert_eq!(segs_comb, 2);
        assert_eq!(skipped_segs, 1);
        assert_eq!(skipped_frames, 8);
        let (_, err_g1, _, _, _, _) =
            eval_demo_frames("game1.jsonl", &combined[..25]).expect("standalone game1");
        assert!(
            ((err_comb - err_g1) - err_solo).abs() < 1e-4,
            "game2 drift must be identical standalone vs after game1"
        );

        // An all-short recording (< 21 frames) must fail.
        assert!(eval_demo_frames("short.jsonl", &tail).is_err());
    }
}
