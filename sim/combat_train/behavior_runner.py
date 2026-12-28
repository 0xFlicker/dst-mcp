"""4-Table Behavior Runner (`game-autoresearch` Phase 5) for `combat_v2`.

Renders diagnostic 4-table evaluation scorecards over Val & Locked Test splits:
- **Table 1 — Execution & Takeover Health**: episode count, action_ok / illegal attempts,
  takeover rate (must be 0.00%), timeout rate, mean encounter duration, schema SHA lock.
- **Table 2 — Damage & Supply Drains by Species & Verb**: avg hits/dmg/armor lost, HP end,
  worst-hit species breakdown, and active utility vs pointer verb distribution.
- **Table 3 — Win / Low-Hit Attainment vs Target + Buried/Spammed Verbs**: PASS/FAIL gates
  against `docs/COMBAT_ONTOLOGY.md` §7.3 targets, buried verb alarms, spammed verb alarms.
- **Table 4 — Stratified Per-Scenario & Per-Tier Scorecard**: `singles`, `groups`, `herds`,
  `waves`, `ruins`, `escape`, worst-5 species watchlist, and failing-seed JSON replay dumps
  for `sim/combat_viewer/index.html`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional, Sequence

import torch

from . import (
    ATTACK_SLOT_OFFSET,
    EVAL_TIER_NAMES,
    MIN_PER_SPECIES_WIN_RATE,
    UTILITY_VERBS,
)
from .eval import evaluate_policy
from .model import CombatActorCritic, load_checkpoint


def format_behavior_runner_report(report: dict[str, Any]) -> str:
    """Format a structured `evaluate_policy` report into the 4-Table Behavior Runner text."""
    lines: list[str] = []
    ov = report["overall"]
    tiers = report.get("tiers") or {}
    by_species = report.get("by_species") or {}
    by_scenario = report.get("by_scenario") or {}
    verb_census = report.get("verb_census") or []
    buried = report.get("buried_verbs") or []
    spammed = report.get("spammed_verbs") or []
    failures = report.get("failing_seeds") or []
    replays = report.get("exported_replays") or []

    jit = float(report.get("rtt_jitter_ms", 40.0))
    tps = int(report.get("ticks_per_step", 3) or 3)
    hz = 30.0 / max(1, tps)
    rtt_tag = f"{report['rtt_ms']:.0f}±{jit:.0f}ms RTT" if jit > 0.0 else f"{report['rtt_ms']:.0f}ms RTT"
    lines.append(
        f"\n================ Behavior Runner (combat_v2): {report['label']} "
        f"({report['split']}, {hz:.0f}Hz, {rtt_tag}) ================"
    )
    lines.append(
        f"Schema lock: obs={report['obs_schema_hash']} | fp={report['engine_fingerprint']} | "
        f"det={report['deterministic']} | action_seed={report['action_seed']}"
    )

    # Table 1: Execution & Takeover Health
    lines.append("\n[Table 1] Execution, Takeover & Invariant Health")
    lines.append(
        f"  episodes={ov['n']} | action_ok={ov['action_ok_rate']*100:.2f}% "
        f"(illegal={ov['illegal_action_attempts']}) | "
        f"takeover_rate={ov['takeover_rate']*100:.2f}% | "
        f"death={ov['death_rate']*100:.1f}% | timeout={ov['timeout_rate']*100:.1f}% | "
        f"mean_t={ov['avg_sim_secs']:.1f}s"
    )
    if ov["takeover_rate"] > 0.0:
        lines.append("  [ALERT] NON-ZERO TAKEOVER RATE DETECTED — STOP TRAINING AND AUDIT SIM!")
    if ov["action_ok_rate"] < 0.99:
        lines.append("  [ALERT] ILLEGAL ACTION ATTEMPTS EXCEED 1% — AUDIT MASK PARITY!")

    # Table 2: Damage & Supply Drains by Species & Verb
    lines.append("\n[Table 2] Damage & Supply Drains by Species & Verb")
    lines.append(
        f"  overall: avg_hits_taken={ov['avg_hits_taken']:.2f} | avg_dmg={ov['avg_dmg_taken']:.1f} | "
        f"avg_armor_lost={ov['avg_armor_lost']:.1f} | avg_hp_end={ov['avg_hp_end']:.1f} | "
        f"avg_kills={ov['avg_kills']:.2f} | avg_hits_landed={ov['avg_hits_landed']:.1f}"
    )
    if by_species:
        worst_dmg = sorted(
            by_species.items(),
            key=lambda kv: (-kv[1]["avg_dmg_taken"], kv[1]["win_rate"]),
        )[:8]
        lines.append("  top_damage_species:")
        for sp_name, st in worst_dmg:
            lines.append(
                f"    {sp_name:20s} | n={st['n']:3d} | Win={st['win_rate']*100:5.1f}% | "
                f"Hits={st['avg_hits_taken']:4.2f} | Dmg={st['avg_dmg_taken']:5.1f} | "
                f"Armor={st['avg_armor_lost']:5.1f} | HP={st['avg_hp_end']:5.1f}"
            )
    top_util = sorted(
        [v for v in verb_census if 0 < v["verb_id"] < UTILITY_VERBS and v["count"] > 0],
        key=lambda x: x["count"],
        reverse=True,
    )[:10]
    ptr_cnt = int(report.get("pointer_attack_total", 0))
    loot_ptr_cnt = int(report.get("pointer_loot_total", 0))
    gcl = report.get("gear_craft_loot_census") or {}
    total_cnt = max(1, sum(int(v["count"]) for v in verb_census))
    util_str = ", ".join(f"{v['verb']}:{v['pct']:.1f}%" for v in top_util) or "none"
    lines.append(
        f"  pointer_attacks: {ptr_cnt} ({100.0 * ptr_cnt / total_cnt:.1f}% of steps) | "
        f"pointer_loot_pickups: {loot_ptr_cnt} ({100.0 * loot_ptr_cnt / total_cnt:.2f}%) | "
        f"equip_swaps: {int(gcl.get('equip_swaps', 0))} | crafts: {int(gcl.get('crafts_total', 0))}"
    )
    lines.append(f"  top_utility_verbs: {util_str}")

    # Table 3: Win / Low-Hit Attainment vs Target + Buried/Spammed Verbs
    lines.append("\n[Table 3] Win / Low-Hit Attainment vs Target & Verb Census")
    all_pass = True
    for tname in EVAL_TIER_NAMES:
        if tname not in tiers:
            continue
        ts = tiers[tname]
        w_ok = "PASS" if ts["win_pass"] else "FAIL"
        h_ok = "PASS" if ts["hits_pass"] else "FAIL"
        if not (ts["win_pass"] and ts["hits_pass"]):
            all_pass = False
        lines.append(
            f"  {tname:10s} | Win={ts['win_rate']*100:5.1f}% (tgt>={ts['target_win_rate']*100:4.0f}% {w_ok}) | "
            f"Hits={ts['avg_hits_taken']:4.2f} (tgt<={ts['target_avg_hits']:3.1f} {h_ok})"
        )
    if by_species:
        below_min = [
            f"{sp}({st['win_rate']*100:.0f}%)"
            for sp, st in sorted(by_species.items())
            if st["win_rate"] < MIN_PER_SPECIES_WIN_RATE
        ]
        if below_min:
            all_pass = False
            lines.append(
                f"  species_below_{int(MIN_PER_SPECIES_WIN_RATE*100)}%_floor ({len(below_min)}): "
                + ", ".join(below_min[:12])
            )
    if buried:
        lines.append(f"  [WARNING] buried_verbs (0 uses & deep negative logit): {', '.join(buried)}")
    else:
        lines.append("  buried_verbs: none")
    if spammed:
        lines.append(f"  [WARNING] spammed_utility_verbs (>35% non-NONE): {', '.join(spammed)}")
    else:
        lines.append("  spammed_utility_verbs: none")

    # Table 4: Stratified Per-Scenario & Per-Tier Scorecard + Failing Replays
    lines.append("\n[Table 4] Stratified Per-Tier & Per-Scenario Scorecard")
    lines.append(
        "  Tier/Slice   |   n |   Win% | Death% |  Hits |   Dmg | Armor |  HP_end |  Time"
    )
    lines.append(
        "  -------------+-----+--------+--------+-------+-------+-------+---------+------"
    )
    for tname in EVAL_TIER_NAMES:
        if tname not in tiers:
            continue
        ts = tiers[tname]
        lines.append(
            f"  {tname:12s} | {ts['n']:3d} | {ts['win_rate']*100:5.1f}% | "
            f"{ts['death_rate']*100:5.1f}% | {ts['avg_hits_taken']:5.2f} | "
            f"{ts['avg_dmg_taken']:5.1f} | {ts['avg_armor_lost']:5.1f} | "
            f"{ts['avg_hp_end']:7.1f} | {ts['avg_sim_secs']:4.1f}s"
        )
    lines.append(
        f"  {'OVERALL':12s} | {ov['n']:3d} | {ov['win_rate']*100:5.1f}% | "
        f"{ov['death_rate']*100:5.1f}% | {ov['avg_hits_taken']:5.2f} | "
        f"{ov['avg_dmg_taken']:5.1f} | {ov['avg_armor_lost']:5.1f} | "
        f"{ov['avg_hp_end']:7.1f} | {ov['avg_sim_secs']:4.1f}s"
    )

    if by_scenario:
        worst_sc = sorted(by_scenario.items(), key=lambda kv: (kv[1]["win_rate"], -kv[1]["avg_hits_taken"]))[:10]
        lines.append("  worst_scenarios:")
        for sc_name, st in worst_sc:
            lines.append(
                f"    scenario={sc_name:14s} | n={st['n']:3d} | Win={st['win_rate']*100:5.1f}% | "
                f"Hits={st['avg_hits_taken']:4.2f} | Dmg={st['avg_dmg_taken']:5.1f}"
            )

    lines.append(f"  failing_seeds: {len(failures)} total")
    if replays:
        lines.append("  exported_viewer_replays (open in sim/combat_viewer/index.html):")
        for rp in replays:
            lines.append(f"    - {rp}")
    lines.append(f"  verdict: {'ALL_GATES_PASS' if all_pass and not buried and not spammed else 'NEEDS_IMPROVEMENT'}")
    return "\n".join(lines)


def run_behavior_runner(
    label: str,
    agent_kind: str = "policy",
    model: Optional[CombatActorCritic] = None,
    *,
    device: torch.device | str = "cpu",
    split: str = "val",
    tiers: Sequence[str] = EVAL_TIER_NAMES,
    seeds_per_tier: int = 32,
    rtt_ms: float = 200.0,
    rtt_jitter_ms: float = 40.0,
    ticks_per_step: int = 3,
    deterministic: bool = True,
    replay_out_dir: Optional[Path | str] = None,
    max_failing_replays: int = 8,
    print_tables: bool = True,
    lib_path: Optional[Path | str] = None,
    env_factory=None,
    shard: str = "all",
) -> dict[str, Any]:
    report = evaluate_policy(
        label=label,
        agent_kind=agent_kind,
        model=model,
        device=device,
        split=split,
        tiers=tiers,
        seeds_per_tier=seeds_per_tier,
        rtt_ms=rtt_ms,
        rtt_jitter_ms=rtt_jitter_ms,
        ticks_per_step=ticks_per_step,
        deterministic=deterministic,
        replay_out_dir=replay_out_dir,
        max_failing_replays=max_failing_replays,
        lib_path=lib_path,
        env_factory=env_factory,
        shard=shard,
    )
    if print_tables:
        print(format_behavior_runner_report(report), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="4-Table Behavior Runner for combat_v2")
    parser.add_argument("--agent", required=True, help="'random', 'baseline', or checkpoint .pt")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--shard", default="all", choices=["all", "surface", "caves"])
    parser.add_argument("--tiers", nargs="+", default=list(EVAL_TIER_NAMES), choices=list(EVAL_TIER_NAMES))
    parser.add_argument("--seeds-per-tier", type=int, default=32)
    parser.add_argument("--rtt", type=float, default=200.0)
    parser.add_argument("--rtt-jitter", type=float, default=40.0)
    parser.add_argument("--ticks-per-step", type=int, default=3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--replay-dir", type=Path, default=Path(".local/combat_train/replays"))
    parser.add_argument("--max-replays", type=int, default=8)
    parser.add_argument("--save-json", type=Path, default=None)
    args = parser.parse_args()

    model = None
    if args.agent in ("random", "baseline"):
        kind = args.agent
        label = args.agent
    else:
        kind = "policy"
        raw_peek = torch.load(Path(args.agent), map_location="cpu", weights_only=True)
        if raw_peek.get("kind") == "combat_lua_student":
            from .lua_student import load_lua_student_checkpoint

            model, _ = load_lua_student_checkpoint(args.agent, device=args.device)
        else:
            model, _ = load_checkpoint(args.agent, device=args.device)
        del raw_peek
        label = Path(args.agent).name

    rep = run_behavior_runner(
        label=label,
        agent_kind=kind,
        model=model,
        shard=args.shard,
        device=args.device,
        split=args.split,
        tiers=args.tiers,
        seeds_per_tier=args.seeds_per_tier,
        rtt_ms=args.rtt,
        rtt_jitter_ms=args.rtt_jitter,
        ticks_per_step=args.ticks_per_step,
        deterministic=not args.stochastic,
        replay_out_dir=args.replay_dir,
        max_failing_replays=args.max_replays,
        print_tables=True,
    )
    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
