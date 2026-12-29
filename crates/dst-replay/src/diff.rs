//! Automated first-divergence comparator (`diff_replays`) for live-vs-sim and regression verification.

use std::collections::{HashMap, HashSet};

use dst_core::{anglediff_f32, Guid};
use serde::{Deserialize, Serialize};

use crate::reader::ReplayReader;
use crate::types::{EntitySnap, ReplayError, ReplayFrame};

/// Configuration options for [`diff_replays`] and [`compare_frames`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DiffOpts {
    /// Maximum allowed player XZ position error in world units before flagging divergence.
    pub pos_epsilon: f32,
    /// Maximum allowed matched entity/mob XZ position error in world units.
    pub mob_pos_epsilon: f32,
    /// Maximum allowed player HP error before flagging divergence.
    pub hp_epsilon: f32,
    /// Maximum allowed rotation difference in degrees (only enforced when `check_rot == true`).
    pub rot_epsilon_deg: f32,
    /// Whether to flag player rotation drift beyond `rot_epsilon_deg`.
    pub check_rot: bool,
    /// Whether to flag player animation clip mismatches (`ref.anim != cand.anim`).
    pub check_anim: bool,
    /// Whether to flag player stategraph state mismatches (`ref.sg_state != cand.sg_state`).
    pub check_sg: bool,
    /// Whether to flag mob HP mismatches (disable when comparing against zero-cheat live traces).
    pub check_mob_hp: bool,
    /// Optional time shift (`cand_sim_t = ref_sim_t + time_offset_secs`) when `align_by_sim_t == true`.
    pub time_offset_secs: f64,
    /// Align frames by nearest `sim_t` instead of frame index (useful for 15 Hz live vs 30 Hz sim).
    pub align_by_sim_t: bool,
}

impl Default for DiffOpts {
    fn default() -> Self {
        Self {
            pos_epsilon: 0.15,
            mob_pos_epsilon: 0.25,
            hp_epsilon: 0.05,
            rot_epsilon_deg: 15.0,
            check_rot: false,
            check_anim: true,
            check_sg: false,
            check_mob_hp: false,
            time_offset_secs: 0.0,
            align_by_sim_t: false,
        }
    }
}

/// Per-tick differential measurements between a reference frame and candidate frame.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TickDivergence {
    pub ref_tick: u32,
    pub cand_tick: u32,
    pub sim_t: f64,
    pub player_pos_err: f32,
    pub player_rot_err: f32,
    pub player_hp_err: f32,
    pub max_mob_pos_err: f32,
    pub anim_match: bool,
    pub sg_match: bool,
    pub hp_match: bool,
    pub diverged: bool,
    pub detail: String,
}

/// Automated first-divergence summary (`ARCHITECTURE_SPEC.md` §5.7).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct DivergenceReport {
    pub first_divergence_tick: Option<u32>,
    pub reason: String,
    pub max_player_pos_err: f32,
    pub max_mob_pos_err: f32,
    pub anim_mismatch_count: u32,
    pub hp_mismatch_count: u32,
    pub ticks_compared: u32,
    pub per_tick: Vec<TickDivergence>,
}

/// Compares a single pair of frames `(reference, candidate)` under `opts`.
pub fn compare_frames(
    r: &ReplayFrame,
    c: &ReplayFrame,
    opts: &DiffOpts,
) -> TickDivergence {
    let mut reasons: Vec<String> = Vec::new();
    let mut player_pos_err = 0.0f32;
    let mut player_rot_err = 0.0f32;
    let mut player_hp_err = 0.0f32;
    let mut anim_match = true;
    let mut sg_match = true;
    let mut hp_match = true;

    match (&r.player, &c.player) {
        (Some(rp), Some(cp)) => {
            player_pos_err = rp.pos.dist_xz(cp.pos);
            if player_pos_err > opts.pos_epsilon {
                reasons.push(format!(
                    "player pos Δ={player_pos_err:.3}u > {:.3}u",
                    opts.pos_epsilon
                ));
            }
            player_rot_err = anglediff_f32(rp.rot_deg, cp.rot_deg).abs();
            if opts.check_rot && player_rot_err > opts.rot_epsilon_deg {
                reasons.push(format!(
                    "player rot Δ={player_rot_err:.1}° > {:.1}°",
                    opts.rot_epsilon_deg
                ));
            }
            player_hp_err = (rp.hp - cp.hp).abs();
            if player_hp_err > opts.hp_epsilon {
                hp_match = false;
                reasons.push(format!(
                    "player HP {:.1} vs {:.1} (Δ={player_hp_err:.2})",
                    rp.hp, cp.hp
                ));
            }
            if opts.check_anim && !rp.anim.is_empty() && !cp.anim.is_empty() && rp.anim != cp.anim {
                anim_match = false;
                reasons.push(format!("player anim '{}' vs '{}'", rp.anim, cp.anim));
            }
            if opts.check_sg
                && !rp.sg_state.is_empty()
                && !cp.sg_state.is_empty()
                && rp.sg_state != cp.sg_state
            {
                sg_match = false;
                reasons.push(format!("player SG '{}' vs '{}'", rp.sg_state, cp.sg_state));
            }
        }
        (Some(_), None) => {
            hp_match = false;
            reasons.push("candidate missing player".to_string());
        }
        (None, Some(_)) => {
            hp_match = false;
            reasons.push("reference missing player".to_string());
        }
        (None, None) => {}
    }

    // Match entities by GUID first, then by prefab + nearest XZ neighbor for cross-session diffs.
    let cand_by_guid: HashMap<Guid, usize> = c
        .entities
        .iter()
        .enumerate()
        .map(|(i, e)| (e.guid, i))
        .collect();
    let mut used_cand: HashSet<usize> = HashSet::new();
    let mut max_mob_pos_err = 0.0f32;
    let mut worst_mob_desc = String::new();
    let mut mob_hp_mismatch = false;

    let mut pairs: Vec<(&EntitySnap, &EntitySnap)> = Vec::new();
    let mut unmatched_refs: Vec<&EntitySnap> = Vec::new();

    for re in &r.entities {
        if let Some(&ci) = cand_by_guid.get(&re.guid) {
            if c.entities[ci].prefab == re.prefab {
                used_cand.insert(ci);
                pairs.push((re, &c.entities[ci]));
                continue;
            }
        }
        unmatched_refs.push(re);
    }

    for re in unmatched_refs {
        let mut best: Option<(usize, f32)> = None;
        for (ci, ce) in c.entities.iter().enumerate() {
            if used_cand.contains(&ci) || ce.prefab != re.prefab {
                continue;
            }
            let d = re.pos.dist_xz(ce.pos);
            if best.is_none_or(|(_, bd)| d < bd) {
                best = Some((ci, d));
            }
        }
        if let Some((ci, _)) = best {
            used_cand.insert(ci);
            pairs.push((re, &c.entities[ci]));
        }
    }

    for (re, ce) in pairs {
        let d = re.pos.dist_xz(ce.pos);
        if d > max_mob_pos_err {
            max_mob_pos_err = d;
            worst_mob_desc = format!("{}({})", re.prefab, re.guid.0);
        }
        if opts.check_mob_hp {
            if let (Some(rhp), Some(chp)) = (re.hp, ce.hp) {
                if (rhp - chp).abs() > opts.hp_epsilon {
                    mob_hp_mismatch = true;
                    hp_match = false;
                    reasons.push(format!(
                        "{} HP {:.1} vs {:.1}",
                        re.prefab, rhp, chp
                    ));
                }
            }
        }
    }

    if max_mob_pos_err > opts.mob_pos_epsilon {
        reasons.push(format!(
            "mob {worst_mob_desc} pos Δ={max_mob_pos_err:.3}u > {:.3}u",
            opts.mob_pos_epsilon
        ));
    }

    let diverged = !reasons.is_empty() || mob_hp_mismatch;
    let detail = if reasons.is_empty() {
        "ok".to_string()
    } else {
        format!("tick {} ({:.2}s): {}", r.tick, r.sim_t, reasons.join("; "))
    };

    TickDivergence {
        ref_tick: r.tick,
        cand_tick: c.tick,
        sim_t: r.sim_t,
        player_pos_err,
        player_rot_err,
        player_hp_err,
        max_mob_pos_err,
        anim_match,
        sg_match,
        hp_match,
        diverged,
        detail,
    }
}

/// Runs an automated first-divergence comparison across two replays (`ARCHITECTURE_SPEC.md` §5.7).
pub fn diff_replays(
    reference: &mut ReplayReader,
    candidate: &mut ReplayReader,
    opts: DiffOpts,
) -> Result<DivergenceReport, ReplayError> {
    let ref_n = reference.total_ticks();
    let cand_n = candidate.total_ticks();
    if ref_n == 0 || cand_n == 0 {
        return Ok(DivergenceReport {
            first_divergence_tick: None,
            reason: "one or both replays contain 0 frames".to_string(),
            ..DivergenceReport::default()
        });
    }

    let mut report = DivergenceReport::default();

    // Pre-collect candidate sim_t timestamps when aligning by sim_t.
    let cand_times: Vec<f64> = if opts.align_by_sim_t {
        let mut ts = Vec::with_capacity(cand_n as usize);
        for i in 0..cand_n {
            ts.push(candidate.frame_by_index(i)?.sim_t);
        }
        ts
    } else {
        Vec::new()
    };

    let count = if opts.align_by_sim_t {
        ref_n
    } else {
        ref_n.min(cand_n)
    };

    for i in 0..count {
        let rf = reference.frame_by_index(i)?;
        let cf = if opts.align_by_sim_t {
            let target_t = rf.sim_t + opts.time_offset_secs;
            let pos = cand_times.partition_point(|&t| t < target_t);
            let ci = if pos == 0 {
                0
            } else if pos >= cand_times.len() {
                cand_times.len() - 1
            } else if (cand_times[pos] - target_t).abs() < (target_t - cand_times[pos - 1]).abs() {
                pos
            } else {
                pos - 1
            };
            candidate.frame_by_index(ci as u32)?
        } else {
            candidate.frame_by_index(i)?
        };

        let td = compare_frames(&rf, &cf, &opts);
        if td.player_pos_err > report.max_player_pos_err {
            report.max_player_pos_err = td.player_pos_err;
        }
        if td.max_mob_pos_err > report.max_mob_pos_err {
            report.max_mob_pos_err = td.max_mob_pos_err;
        }
        if !td.anim_match {
            report.anim_mismatch_count += 1;
        }
        if !td.hp_match {
            report.hp_mismatch_count += 1;
        }
        if td.diverged && report.first_divergence_tick.is_none() {
            report.first_divergence_tick = Some(td.ref_tick);
            report.reason = td.detail.clone();
        }
        report.ticks_compared += 1;
        report.per_tick.push(td);
    }

    if report.first_divergence_tick.is_none() {
        report.reason = format!(
            "no divergence across {} ticks (max Δpos={:.4}u, max mob Δpos={:.4}u)",
            report.ticks_compared, report.max_player_pos_err, report.max_mob_pos_err
        );
    }

    Ok(report)
}
