//! Automated first-divergence comparator (`diff_replays`) for live-vs-sim and regression verification.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use dst_core::{anglediff_f32, Guid};
use serde::{Deserialize, Serialize};

use crate::reader::ReplayReader;
use crate::types::{EntitySnap, ReplayError, ReplayFrame};

/// Maximum total `MatchedEntityDrift` records retained across a single [`DivergenceReport`]
/// when `DiffOpts::record_matched_drifts` is enabled (prevents multi-GB reports on huge replays).
pub const MAX_RECORDED_MATCHED_DRIFTS: usize = 100_000;
/// Maximum total heap bytes of `MatchedEntityDrift` records (struct + cloned prefab strings)
/// retained across a single [`DivergenceReport`] (`F-084`).
pub const MAX_RECORDED_DRIFT_BYTES: usize = 16 * 1024 * 1024;
/// Maximum total diagnostic text bytes (`detail` + `missing_entities` + `extra_entities`)
/// retained across a single [`DivergenceReport`] (`F-089`).
pub const MAX_REPORT_DIAGNOSTIC_BYTES: usize = 4 * 1024 * 1024;
/// Maximum UTF-8 bytes retained per tick in `TickDivergence::detail`.
const MAX_TICK_DETAIL_BYTES: usize = 2048;
/// Maximum prefab preview bytes formatted into diagnostic strings.
const MAX_PREFAB_PREVIEW_BYTES: usize = 64;
/// Maximum diagnostic examples per category inside a single tick's `detail` string.
const MAX_DETAIL_EXAMPLES_PER_TICK: usize = 4;
/// Maximum entity label strings retained in `missing_entities` / `extra_entities` per tick.
const MAX_ENTITY_LIST_EXAMPLES_PER_TICK: usize = 16;

fn truncate_preview(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn format_str_preview(s: &str) -> Cow<'_, str> {
    let p = truncate_preview(s, MAX_PREFAB_PREVIEW_BYTES);
    if p.len() < s.len() {
        Cow::Owned(format!("{p}..."))
    } else {
        Cow::Borrowed(p)
    }
}

fn format_entity_preview(prefab: &str, guid: u32) -> String {
    let p = truncate_preview(prefab, MAX_PREFAB_PREVIEW_BYTES);
    if p.len() < prefab.len() {
        format!("{p}...({guid})")
    } else {
        format!("{p}({guid})")
    }
}

/// Charges a single diagnostic detail string against `budget.detail_remaining_bytes`,
/// enforcing both `MAX_TICK_DETAIL_BYTES` and exact remaining byte budget (`F-089`).
/// Returns `(bounded_detail, was_truncated)`. When the budget is exhausted (`0` bytes
/// remaining), returns `(String::new(), true)` with zero heap allocation (`capacity() == 0`).
fn allocate_budgeted_detail(full: &str, budget: &mut DiffReportBudget) -> (String, bool) {
    if budget.detail_remaining_bytes == 0 {
        budget.diagnostics_truncated = true;
        return (String::new(), true);
    }
    let cap = MAX_TICK_DETAIL_BYTES.min(budget.detail_remaining_bytes);
    if full.len() > cap {
        budget.diagnostics_truncated = true;
        let bounded = if cap >= 3 {
            let prefix = truncate_preview(full, cap - 3);
            let mut s = String::with_capacity(prefix.len() + 3);
            s.push_str(prefix);
            s.push_str("...");
            s
        } else {
            truncate_preview(full, cap).to_owned()
        };
        budget.detail_remaining_bytes = budget.detail_remaining_bytes.saturating_sub(bounded.len());
        (bounded, true)
    } else {
        budget.detail_remaining_bytes = budget.detail_remaining_bytes.saturating_sub(full.len());
        (full.to_owned(), false)
    }
}

/// Shared memory & count budget enforced BEFORE cloning strings into [`DivergenceReport`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct DiffReportBudget {
    pub drifts_remaining_count: usize,
    pub drifts_remaining_bytes: usize,
    pub drifts_truncated: bool,
    pub detail_remaining_bytes: usize,
    pub diagnostics_truncated: bool,
}

impl Default for DiffReportBudget {
    fn default() -> Self {
        Self {
            drifts_remaining_count: MAX_RECORDED_MATCHED_DRIFTS,
            drifts_remaining_bytes: MAX_RECORDED_DRIFT_BYTES,
            drifts_truncated: false,
            detail_remaining_bytes: MAX_REPORT_DIAGNOSTIC_BYTES,
            diagnostics_truncated: false,
        }
    }
}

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
    /// Whether unmatched reference entities or unexpected candidate entities trigger divergence.
    pub check_entity_presence: bool,
    /// Whether mismatched/truncated timeline lengths or uncovered time spans trigger divergence.
    /// Set `false` for intentionally partial comparisons (sets `DivergenceReport::partial_comparison`).
    pub require_full_coverage: bool,
    /// Maximum allowed `|cand.sim_t - (ref.sim_t + time_offset_secs)|` in seconds when `align_by_sim_t == true`.
    pub max_sim_t_gap_secs: f64,
    /// Optional time shift (`cand_sim_t = ref_sim_t + time_offset_secs`) when `align_by_sim_t == true`.
    pub time_offset_secs: f64,
    /// Align frames by nearest `sim_t` instead of frame index (useful for 15 Hz live vs 30 Hz sim).
    pub align_by_sim_t: bool,
    /// Opt-in per-entity drift recording (`F-084`). When `false` (default), `matched_entity_drifts`
    /// is never populated (zero per-entity string allocations). When `true`, only entities with
    /// `!pos_err.is_finite() || pos_err > mob_pos_epsilon` are recorded (bounded across the report
    /// by `MAX_RECORDED_MATCHED_DRIFTS`).
    #[serde(default)]
    pub record_matched_drifts: bool,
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
            check_entity_presence: true,
            require_full_coverage: true,
            max_sim_t_gap_secs: 0.15,
            time_offset_secs: 0.0,
            align_by_sim_t: false,
            record_matched_drifts: false,
        }
    }
}

/// Per-entity matched displacement record for prefab-scoped parity checks (`F-018`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MatchedEntityDrift {
    pub prefab: String,
    pub guid: u32,
    pub pos_err: f32,
}

/// Per-tick differential measurements between a reference frame and candidate frame.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TickDivergence {
    pub ref_tick: u32,
    pub cand_tick: u32,
    pub sim_t: f64,
    pub cand_sim_t: f64,
    pub time_gap_secs: f64,
    pub player_pos_err: f32,
    pub player_rot_err: f32,
    pub player_hp_err: f32,
    pub max_mob_pos_err: f32,
    pub anim_match: bool,
    pub sg_match: bool,
    pub hp_match: bool,
    #[serde(default)]
    pub player_presence_mismatch: bool,
    #[serde(default)]
    pub invalid_entity_count: u32,
    #[serde(default)]
    pub unmatched_entity_count: u32,
    #[serde(default)]
    pub matched_entity_drifts: Vec<MatchedEntityDrift>,
    #[serde(default)]
    pub missing_entities: Vec<String>,
    #[serde(default)]
    pub extra_entities: Vec<String>,
    #[serde(default)]
    pub diagnostics_truncated: bool,
    #[serde(default)]
    pub matched_drifts_truncated: bool,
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
    #[serde(default)]
    pub player_presence_mismatch_count: u32,
    #[serde(default)]
    pub invalid_entity_count: u64,
    pub unmatched_entity_count: u64,
    pub coverage_mismatch: bool,
    pub partial_comparison: bool,
    #[serde(default)]
    pub matched_drifts_truncated: bool,
    #[serde(default)]
    pub diagnostics_truncated: bool,
    pub ref_total_ticks: u32,
    pub cand_total_ticks: u32,
    pub ticks_compared: u32,
    pub per_tick: Vec<TickDivergence>,
}

/// Finds the candidate index whose `sim_t` is closest to `target_t` on a non-decreasing
/// timestamp slice. Returns `(index, |cand_times[index] - target_t|)`.
///
/// Shared between [`diff_replays`] and `dst-viewer` `/api/frame` so per-frame comparisons
/// match summary alignment identically.
pub fn match_sim_t_index(cand_times: &[f64], target_t: f64) -> Option<(usize, f64)> {
    if cand_times.is_empty() {
        return None;
    }
    let pos = cand_times.partition_point(|&t| t < target_t);
    let idx = if pos == 0 {
        0
    } else if pos >= cand_times.len() {
        cand_times.len() - 1
    } else if (cand_times[pos] - target_t).abs() < (target_t - cand_times[pos - 1]).abs() {
        pos
    } else {
        pos - 1
    };
    Some((idx, (cand_times[idx] - target_t).abs()))
}

/// Unified candidate frame index selector shared by BOTH [`diff_replays`] and `dst-viewer`
/// `/api/frame` across BOTH `sim_t` alignment and index-based alignment modes.
///
/// - When `opts.align_by_sim_t == true`: matches nearest candidate timestamp to
///   `ref_sim_t + opts.time_offset_secs` via [`match_sim_t_index`].
/// - When `opts.align_by_sim_t == false`: pairs sample index `ref_index + index_offset`
///   clamped to `0..cand_total` (exact 1:1 index pairing when `index_offset == 0`).
pub fn resolve_candidate_index(
    ref_index: usize,
    ref_sim_t: f64,
    cand_times: &[f64],
    cand_total: usize,
    opts: &DiffOpts,
    index_offset: i64,
) -> Option<usize> {
    if cand_total == 0 {
        return None;
    }
    if opts.align_by_sim_t {
        match_sim_t_index(cand_times, ref_sim_t + opts.time_offset_secs).map(|(ci, _)| ci)
    } else {
        let shifted = (ref_index as i64).saturating_add(index_offset);
        Some(shifted.clamp(0, (cand_total - 1) as i64) as usize)
    }
}

/// Compares a single pair of frames `(reference, candidate)` under `opts`.
pub fn compare_frames(r: &ReplayFrame, c: &ReplayFrame, opts: &DiffOpts) -> TickDivergence {
    let mut budget = DiffReportBudget::default();
    compare_frames_with_budget(r, c, opts, &mut budget)
}

/// Budgeted single-frame comparison returning `TickDivergence` with exact `unmatched_entity_count`
/// and per-tick `diagnostics_truncated` / `matched_drifts_truncated` flags (`F-084`, `F-089`,
/// `F-091`, `F-093`). Enforces byte & count caps BEFORE cloning prefab strings.
pub(crate) fn compare_frames_with_budget(
    r: &ReplayFrame,
    c: &ReplayFrame,
    opts: &DiffOpts,
    budget: &mut DiffReportBudget,
) -> TickDivergence {
    let mut reasons: Vec<String> = Vec::new();
    let mut diverged = false;
    let mut player_pos_err = 0.0f32;
    let mut player_rot_err = 0.0f32;
    let mut player_hp_err = 0.0f32;
    let mut anim_match = true;
    let mut sg_match = true;
    let mut hp_match = true;
    let mut player_presence_mismatch = false;
    let time_gap_secs = (c.sim_t - (r.sim_t + opts.time_offset_secs)).abs();

    match (&r.player, &c.player) {
        (Some(rp), Some(cp)) => {
            player_pos_err = rp.pos.dist_xz(cp.pos);
            if !player_pos_err.is_finite() {
                diverged = true;
                if budget.detail_remaining_bytes > 0 {
                    reasons.push(format!("player pos non-finite ({player_pos_err})"));
                }
            } else if player_pos_err > opts.pos_epsilon {
                diverged = true;
                if budget.detail_remaining_bytes > 0 {
                    reasons.push(format!(
                        "player pos Δ={player_pos_err:.3}u > {:.3}u",
                        opts.pos_epsilon
                    ));
                }
            }
            player_rot_err = anglediff_f32(rp.rot_deg, cp.rot_deg).abs();
            if opts.check_rot && (!player_rot_err.is_finite() || player_rot_err > opts.rot_epsilon_deg)
            {
                diverged = true;
                if budget.detail_remaining_bytes > 0 {
                    reasons.push(format!(
                        "player rot Δ={player_rot_err:.1}° > {:.1}°",
                        opts.rot_epsilon_deg
                    ));
                }
            }
            player_hp_err = (rp.hp - cp.hp).abs();
            if !player_hp_err.is_finite() || player_hp_err > opts.hp_epsilon {
                diverged = true;
                hp_match = false;
                if budget.detail_remaining_bytes > 0 {
                    reasons.push(format!(
                        "player HP {:.1} vs {:.1} (Δ={player_hp_err:.2})",
                        rp.hp, cp.hp
                    ));
                }
            }
            if opts.check_anim && !rp.anim.is_empty() && !cp.anim.is_empty() && rp.anim != cp.anim {
                diverged = true;
                anim_match = false;
                if budget.detail_remaining_bytes > 0 {
                    reasons.push(format!(
                        "player anim '{}' vs '{}'",
                        format_str_preview(&rp.anim),
                        format_str_preview(&cp.anim)
                    ));
                }
            }
            if opts.check_sg
                && !rp.sg_state.is_empty()
                && !cp.sg_state.is_empty()
                && rp.sg_state != cp.sg_state
            {
                diverged = true;
                sg_match = false;
                if budget.detail_remaining_bytes > 0 {
                    reasons.push(format!(
                        "player SG '{}' vs '{}'",
                        format_str_preview(&rp.sg_state),
                        format_str_preview(&cp.sg_state)
                    ));
                }
            }
        }
        (Some(rp), None) => {
            diverged = true;
            player_presence_mismatch = true;
            player_hp_err = rp.hp.abs();
            hp_match = false;
            if budget.detail_remaining_bytes > 0 {
                reasons.push("candidate missing player".to_string());
            }
        }
        (None, Some(cp)) => {
            diverged = true;
            player_presence_mismatch = true;
            player_hp_err = cp.hp.abs();
            hp_match = false;
            if budget.detail_remaining_bytes > 0 {
                reasons.push("reference missing player".to_string());
            }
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
    let mut worst_mob: Option<(&str, u32)> = None;

    let mut pairs: Vec<(&EntitySnap, &EntitySnap)> = Vec::new();
    let mut unmatched_refs: Vec<&EntitySnap> = Vec::new();
    let mut missing_entities: Vec<String> = Vec::new();
    let mut extra_entities: Vec<String> = Vec::new();
    let mut missing_total: u32 = 0;
    let mut extra_total: u32 = 0;
    let mut diagnostics_truncated = false;
    let mut matched_drifts_truncated = false;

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
            if best.is_none_or(|(_, bd)| d.is_finite() && (!bd.is_finite() || d < bd)) {
                best = Some((ci, d));
            }
        }
        if let Some((ci, _)) = best {
            used_cand.insert(ci);
            pairs.push((re, &c.entities[ci]));
        } else {
            missing_total = missing_total.saturating_add(1);
            if missing_entities.len() < MAX_ENTITY_LIST_EXAMPLES_PER_TICK
                && budget.detail_remaining_bytes > 0
            {
                let label = format_entity_preview(&re.prefab, re.guid.0);
                if label.len() <= budget.detail_remaining_bytes {
                    budget.detail_remaining_bytes -= label.len();
                    missing_entities.push(label);
                } else {
                    diagnostics_truncated = true;
                    budget.diagnostics_truncated = true;
                }
            } else {
                diagnostics_truncated = true;
                budget.diagnostics_truncated = true;
            }
        }
    }

    for (ci, ce) in c.entities.iter().enumerate() {
        if !used_cand.contains(&ci) {
            extra_total = extra_total.saturating_add(1);
            if extra_entities.len() < MAX_ENTITY_LIST_EXAMPLES_PER_TICK
                && budget.detail_remaining_bytes > 0
            {
                let label = format_entity_preview(&ce.prefab, ce.guid.0);
                if label.len() <= budget.detail_remaining_bytes {
                    budget.detail_remaining_bytes -= label.len();
                    extra_entities.push(label);
                } else {
                    diagnostics_truncated = true;
                    budget.diagnostics_truncated = true;
                }
            } else {
                diagnostics_truncated = true;
                budget.diagnostics_truncated = true;
            }
        }
    }

    if opts.check_entity_presence {
        if missing_total > 0 {
            diverged = true;
            if budget.detail_remaining_bytes > 0 {
                let shown: Vec<&str> = missing_entities
                    .iter()
                    .take(MAX_DETAIL_EXAMPLES_PER_TICK)
                    .map(String::as_str)
                    .collect();
                let extra_more = (missing_total as usize).saturating_sub(shown.len());
                if shown.is_empty() {
                    reasons.push(format!("missing entities in candidate ({missing_total})"));
                } else if extra_more > 0 {
                    reasons.push(format!(
                        "missing entities in candidate ({missing_total}): [{}, ... (+{extra_more} more)]",
                        shown.join(", ")
                    ));
                } else {
                    reasons.push(format!("missing entities in candidate: [{}]", shown.join(", ")));
                }
            }
        }
        if extra_total > 0 {
            diverged = true;
            if budget.detail_remaining_bytes > 0 {
                let shown: Vec<&str> = extra_entities
                    .iter()
                    .take(MAX_DETAIL_EXAMPLES_PER_TICK)
                    .map(String::as_str)
                    .collect();
                let extra_more = (extra_total as usize).saturating_sub(shown.len());
                if shown.is_empty() {
                    reasons.push(format!("extra entities in candidate ({extra_total})"));
                } else if extra_more > 0 {
                    reasons.push(format!(
                        "extra entities in candidate ({extra_total}): [{}, ... (+{extra_more} more)]",
                        shown.join(", ")
                    ));
                } else {
                    reasons.push(format!("extra entities in candidate: [{}]", shown.join(", ")));
                }
            }
        }
    }

    let mut matched_entity_drifts = Vec::new();
    let mut invalid_entity_count: u32 = 0;
    let mut invalid_examples: Vec<String> = Vec::new();
    let mut mob_hp_mismatch_count: u32 = 0;
    let mut mob_hp_examples: Vec<String> = Vec::new();

    for (re, ce) in pairs {
        let d = re.pos.dist_xz(ce.pos);
        let non_finite = !d.is_finite();
        let exceeded = non_finite || d > opts.mob_pos_epsilon;
        if opts.record_matched_drifts && exceeded {
            let entry_bytes =
                std::mem::size_of::<MatchedEntityDrift>().saturating_add(re.prefab.len());
            if budget.drifts_remaining_count > 0 && entry_bytes <= budget.drifts_remaining_bytes {
                budget.drifts_remaining_count -= 1;
                budget.drifts_remaining_bytes -= entry_bytes;
                matched_entity_drifts.push(MatchedEntityDrift {
                    prefab: re.prefab.clone(),
                    guid: re.guid.0,
                    pos_err: d,
                });
            } else {
                matched_drifts_truncated = true;
                budget.drifts_truncated = true;
            }
        }
        if non_finite {
            diverged = true;
            max_mob_pos_err = f32::NAN;
            invalid_entity_count = invalid_entity_count.saturating_add(1);
            if budget.detail_remaining_bytes > 0
                && invalid_examples.len() < MAX_DETAIL_EXAMPLES_PER_TICK
            {
                invalid_examples.push(format_entity_preview(&re.prefab, re.guid.0));
            }
        } else if !max_mob_pos_err.is_nan() && d > max_mob_pos_err {
            max_mob_pos_err = d;
            worst_mob = Some((&re.prefab, re.guid.0));
        }
        if opts.check_mob_hp {
            if let (Some(rhp), Some(chp)) = (re.hp, ce.hp) {
                let hp_diff = (rhp - chp).abs();
                if !hp_diff.is_finite() || hp_diff > opts.hp_epsilon {
                    diverged = true;
                    hp_match = false;
                    mob_hp_mismatch_count = mob_hp_mismatch_count.saturating_add(1);
                    if budget.detail_remaining_bytes > 0
                        && mob_hp_examples.len() < MAX_DETAIL_EXAMPLES_PER_TICK
                    {
                        mob_hp_examples.push(format!(
                            "{} HP {:.1} vs {:.1}",
                            format_str_preview(&re.prefab),
                            rhp,
                            chp
                        ));
                    }
                }
            }
        }
    }

    if invalid_entity_count > 0 && budget.detail_remaining_bytes > 0 {
        let more = (invalid_entity_count as usize).saturating_sub(invalid_examples.len());
        if more > 0 {
            reasons.push(format!(
                "non-finite pos on {invalid_entity_count} entity(s): [{}, ... (+{more} more)]",
                invalid_examples.join(", ")
            ));
        } else {
            reasons.push(format!(
                "non-finite pos on {invalid_entity_count} entity(s): [{}]",
                invalid_examples.join(", ")
            ));
        }
    }
    if mob_hp_mismatch_count > 0 && budget.detail_remaining_bytes > 0 {
        let more = (mob_hp_mismatch_count as usize).saturating_sub(mob_hp_examples.len());
        if more > 0 {
            reasons.push(format!(
                "{} (+{more} more mob HP mismatches)",
                mob_hp_examples.join("; ")
            ));
        } else {
            reasons.push(mob_hp_examples.join("; "));
        }
    }

    if max_mob_pos_err.is_finite() && max_mob_pos_err > opts.mob_pos_epsilon {
        diverged = true;
        if budget.detail_remaining_bytes > 0 {
            let worst_mob_desc = worst_mob
                .map(|(prefab, guid)| format_entity_preview(prefab, guid))
                .unwrap_or_default();
            reasons.push(format!(
                "mob {worst_mob_desc} pos Δ={max_mob_pos_err:.3}u > {:.3}u",
                opts.mob_pos_epsilon
            ));
        }
    }

    if opts.align_by_sim_t
        && opts.require_full_coverage
        && (!time_gap_secs.is_finite() || time_gap_secs > opts.max_sim_t_gap_secs)
    {
        diverged = true;
        if budget.detail_remaining_bytes > 0 {
            reasons.push(format!(
                "sim_t coverage gap Δt={time_gap_secs:.3}s > {:.3}s (cand_t={:.3}s vs target={:.3}s)",
                opts.max_sim_t_gap_secs,
                c.sim_t,
                r.sim_t + opts.time_offset_secs
            ));
        }
    }

    let detail = if !diverged {
        String::new()
    } else if budget.detail_remaining_bytes == 0 {
        diagnostics_truncated = true;
        budget.diagnostics_truncated = true;
        String::new()
    } else {
        let full = format!("tick {} ({:.2}s): {}", r.tick, r.sim_t, reasons.join("; "));
        let (bounded, detail_truncated) = allocate_budgeted_detail(&full, budget);
        if detail_truncated {
            diagnostics_truncated = true;
        }
        bounded
    };

    let unmatched_entity_count = missing_total.saturating_add(extra_total);
    TickDivergence {
        ref_tick: r.tick,
        cand_tick: c.tick,
        sim_t: r.sim_t,
        cand_sim_t: c.sim_t,
        time_gap_secs,
        player_pos_err,
        player_rot_err,
        player_hp_err,
        max_mob_pos_err,
        anim_match,
        sg_match,
        hp_match,
        player_presence_mismatch,
        invalid_entity_count,
        unmatched_entity_count,
        matched_entity_drifts,
        missing_entities,
        extra_entities,
        diagnostics_truncated,
        matched_drifts_truncated,
        diverged,
        detail,
    }
}

/// Accumulates one tick's counters, peak errors, and truncation flags into `report`.
/// Aggregate entity counters use `u64` so valid replay dimensions (`10M frames * 65,536 entities`)
/// never saturate (`F-094`).
pub(crate) fn accumulate_tick_into_report(report: &mut DivergenceReport, td: &TickDivergence) {
    if !td.player_pos_err.is_finite()
        || (!report.max_player_pos_err.is_nan() && td.player_pos_err > report.max_player_pos_err)
    {
        report.max_player_pos_err = td.player_pos_err;
    }
    if !td.max_mob_pos_err.is_finite()
        || (!report.max_mob_pos_err.is_nan() && td.max_mob_pos_err > report.max_mob_pos_err)
    {
        report.max_mob_pos_err = td.max_mob_pos_err;
    }
    if !td.anim_match {
        report.anim_mismatch_count += 1;
    }
    if !td.hp_match {
        report.hp_mismatch_count += 1;
    }
    if td.player_presence_mismatch {
        report.player_presence_mismatch_count += 1;
    }
    report.invalid_entity_count = report
        .invalid_entity_count
        .saturating_add(u64::from(td.invalid_entity_count));
    report.unmatched_entity_count = report
        .unmatched_entity_count
        .saturating_add(u64::from(td.unmatched_entity_count));
    if td.matched_drifts_truncated {
        report.matched_drifts_truncated = true;
    }
    if td.diagnostics_truncated {
        report.diagnostics_truncated = true;
    }
    report.ticks_compared += 1;
}

/// Runs an automated first-divergence comparison across two replays (`ARCHITECTURE_SPEC.md` §5.7).
pub fn diff_replays(
    reference: &mut ReplayReader,
    candidate: &mut ReplayReader,
    opts: DiffOpts,
) -> Result<DivergenceReport, ReplayError> {
    diff_replays_with_budget(reference, candidate, opts, DiffReportBudget::default())
}

pub(crate) fn diff_replays_with_budget(
    reference: &mut ReplayReader,
    candidate: &mut ReplayReader,
    opts: DiffOpts,
    mut budget: DiffReportBudget,
) -> Result<DivergenceReport, ReplayError> {
    let ref_n = reference.total_ticks();
    let cand_n = candidate.total_ticks();
    let mut report = DivergenceReport {
        ref_total_ticks: ref_n,
        cand_total_ticks: cand_n,
        ..DivergenceReport::default()
    };

    if ref_n == 0 || cand_n == 0 {
        if ref_n != cand_n {
            report.coverage_mismatch = true;
            report.partial_comparison = !opts.require_full_coverage;
            let msg = format!(
                "timeline coverage mismatch: reference has {ref_n} ticks vs candidate {cand_n} ticks"
            );
            if opts.require_full_coverage {
                report.first_divergence_tick = Some(0);
            }
            report.reason = msg;
        } else {
            report.reason = "both replays contain 0 frames".to_string();
        }
        return Ok(report);
    }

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

    let mut matched_cand = if opts.align_by_sim_t {
        vec![false; cand_times.len()]
    } else {
        Vec::new()
    };
    let mut ref_times: Vec<f64> = if opts.align_by_sim_t {
        Vec::with_capacity(count as usize)
    } else {
        Vec::new()
    };
    let mut ref_ticks: Vec<u32> = if opts.align_by_sim_t {
        Vec::with_capacity(count as usize)
    } else {
        Vec::new()
    };

    let mut first_ref_sim_t: Option<f64> = None;
    let mut first_ref_tick: u32 = 0;
    let mut last_ref_sim_t = 0.0f64;
    let mut last_ref_tick = 0u32;
    // Aligned reference timestamp of the earliest recorded divergence so coverage gaps and
    // gameplay mismatches merge strictly in chronological order (`F-019`).
    let mut first_div_aligned_t: Option<f64> = None;

    for i in 0..count {
        let rf = reference.frame_by_index(i)?;
        if first_ref_sim_t.is_none() {
            first_ref_sim_t = Some(rf.sim_t);
            first_ref_tick = rf.tick;
            // Check unmatched leading candidate prefix BEFORE reporting later ticks so
            // leading coverage mismatches surface as the first divergence!
            if opts.align_by_sim_t {
                if let Some(&cand_first_t) = cand_times.first() {
                    let lead_excess = (rf.sim_t + opts.time_offset_secs) - cand_first_t;
                    if lead_excess > opts.max_sim_t_gap_secs {
                        report.coverage_mismatch = true;
                        report.partial_comparison = !opts.require_full_coverage;
                        if opts.require_full_coverage {
                            let aligned_t = cand_first_t - opts.time_offset_secs;
                            if first_div_aligned_t.is_none_or(|prev| aligned_t < prev) {
                                first_div_aligned_t = Some(aligned_t);
                                report.first_divergence_tick = Some(rf.tick);
                                report.reason = format!(
                                    "tick {}: candidate starts {lead_excess:.3}s before reference start (cand_start={cand_first_t:.3}s vs ref_start={:.3}s)",
                                    rf.tick, rf.sim_t
                                );
                            }
                        }
                    }
                }
            }
        }
        last_ref_sim_t = rf.sim_t;
        last_ref_tick = rf.tick;
        if opts.align_by_sim_t {
            ref_times.push(rf.sim_t);
            ref_ticks.push(rf.tick);
        }

        let ci = resolve_candidate_index(
            i as usize,
            rf.sim_t,
            &cand_times,
            cand_n as usize,
            &opts,
            0,
        )
        .expect("non-empty candidate checked above");
        if opts.align_by_sim_t {
            let gap = (cand_times[ci] - (rf.sim_t + opts.time_offset_secs)).abs();
            if gap <= opts.max_sim_t_gap_secs {
                matched_cand[ci] = true;
            } else {
                report.coverage_mismatch = true;
            }
        }
        let cf = candidate.frame_by_index(ci as u32)?;

        let td = compare_frames_with_budget(&rf, &cf, &opts, &mut budget);
        accumulate_tick_into_report(&mut report, &td);
        if td.diverged && first_div_aligned_t.is_none_or(|prev| rf.sim_t < prev) {
            first_div_aligned_t = Some(rf.sim_t);
            report.first_divergence_tick = Some(td.ref_tick);
            report.reason = if td.detail.is_empty() {
                format!(
                    "tick {} ({:.2}s): diverged (diagnostics truncated)",
                    td.ref_tick, td.sim_t
                )
            } else {
                td.detail.clone()
            };
        }
        report.per_tick.push(td);
    }

    // Check timeline length / tail / unpaired interior coverage mismatches explicitly.
    if !opts.align_by_sim_t && ref_n != cand_n {
        report.coverage_mismatch = true;
        report.partial_comparison = !opts.require_full_coverage;
        let first_uncovered_tick = if ref_n > count {
            reference.frame_by_index(count)?.tick
        } else {
            candidate.frame_by_index(count)?.tick
        };
        let msg = format!(
            "tick {first_uncovered_tick}: timeline truncated/length mismatch (reference {ref_n} ticks vs candidate {cand_n} ticks)"
        );
        if opts.require_full_coverage {
            if report.first_divergence_tick.is_none() {
                report.first_divergence_tick = Some(first_uncovered_tick);
                report.reason = msg.clone();
            }
            let (detail, detail_truncated) = allocate_budgeted_detail(&msg, &mut budget);
            report.per_tick.push(TickDivergence {
                ref_tick: first_uncovered_tick,
                cand_tick: first_uncovered_tick,
                sim_t: last_ref_sim_t,
                cand_sim_t: last_ref_sim_t,
                diagnostics_truncated: detail_truncated,
                diverged: true,
                detail,
                ..TickDivergence::default()
            });
        }
    } else if opts.align_by_sim_t {
        // Symmetric candidate-to-reference coverage check for any unpaired interior samples
        // (e.g. reference skips an interior interval where candidate has samples).
        // Merged in chronological aligned `sim_t` order so an earlier interior gap ALWAYS
        // supersedes a later gameplay mismatch!
        let ref_start = first_ref_sim_t.unwrap_or(0.0);
        for (ci, &was_matched) in matched_cand.iter().enumerate() {
            if was_matched {
                continue;
            }
            let cand_t = cand_times[ci];
            let aligned_cand_t = cand_t - opts.time_offset_secs;
            // Leading prefix before `ref_start` is already attributed at `i == 0`.
            if aligned_cand_t < ref_start - opts.max_sim_t_gap_secs {
                continue;
            }
            if let Some((ri, rev_gap)) = match_sim_t_index(&ref_times, aligned_cand_t) {
                if rev_gap > opts.max_sim_t_gap_secs {
                    report.coverage_mismatch = true;
                    report.partial_comparison = !opts.require_full_coverage;
                    if opts.require_full_coverage
                        && first_div_aligned_t.is_none_or(|prev| aligned_cand_t < prev)
                    {
                        let cand_tick = candidate.frame_by_index(ci as u32)?.tick;
                        let near_tick = ref_ticks.get(ri).copied().unwrap_or(first_ref_tick);
                        first_div_aligned_t = Some(aligned_cand_t);
                        report.first_divergence_tick = Some(cand_tick);
                        report.reason = format!(
                            "tick {cand_tick} (nearest ref tick {near_tick}): unpaired candidate sample at sim_t={cand_t:.3}s has gap {rev_gap:.3}s > {:.3}s from nearest reference sample",
                            opts.max_sim_t_gap_secs
                        );
                    }
                    break;
                }
            }
        }
        if let Some(&cand_last_t) = cand_times.last() {
            let tail_excess = cand_last_t - (last_ref_sim_t + opts.time_offset_secs);
            if tail_excess > opts.max_sim_t_gap_secs {
                report.coverage_mismatch = true;
                report.partial_comparison = !opts.require_full_coverage;
                let aligned_tail_t = cand_last_t - opts.time_offset_secs;
                if opts.require_full_coverage
                    && first_div_aligned_t.is_none_or(|prev| aligned_tail_t < prev)
                {
                    report.first_divergence_tick = Some(last_ref_tick);
                    report.reason = format!(
                        "tick {last_ref_tick}: candidate extends {tail_excess:.3}s past reference end (cand_end={cand_last_t:.3}s vs ref_end={last_ref_sim_t:.3}s)"
                    );
                }
            }
        }
        if report.coverage_mismatch && !opts.require_full_coverage {
            report.partial_comparison = true;
        }
    }

    report.matched_drifts_truncated |= budget.drifts_truncated;
    report.diagnostics_truncated |= budget.diagnostics_truncated;

    if report.first_divergence_tick.is_none() {
        let prefix = if report.partial_comparison {
            "partial comparison (coverage mismatch ignored): no divergence"
        } else {
            "no divergence"
        };
        report.reason = format!(
            "{prefix} across {} ticks (max Δpos={:.4}u, max mob Δpos={:.4}u)",
            report.ticks_compared, report.max_player_pos_err, report.max_mob_pos_err
        );
    }

    Ok(report)
}
