"""Four-table validation report for the native Wilson policy."""

from __future__ import annotations

import numpy as np

from . import OBS_SPEC, SCHEMA_VERSION, VERB_NAMES, VERBS

# Locked val.bin pass gates (min_win_rate, max_avg_hp_drops) for all 55 scenarios
# in docs/TRAINING_CURRICULUM_AND_POLICY_SPEC.md plus shard aggregates.
TIER_TARGETS = {
    # Base C-ABI scenarios (4)
    "overworld_survival": (0.90, 2.0),
    "spider_combat": (0.95, 0.25),
    "caves_survival": (0.90, 2.0),
    "ancient_guardian": (0.85, 3.5),
    # Shard aggregate pools
    "overworld_mix": (0.85, 2.5),
    "caves_mix": (0.82, 2.8),
    # Overworld Stage A — Fundamentals, Clean Kiting & Mode Discipline (14)
    "ow_s1_spider_zero_hit": (0.98, 0.15),
    "ow_s1_spider_warrior": (0.90, 1.5),
    "ow_s1_spider_den_t1": (0.88, 1.5),
    "ow_s1_tallbird": (0.90, 1.5),
    "ow_s1_beefalo": (0.90, 1.5),
    "ow_s1_hound_types": (0.90, 1.5),
    "ow_s1_pig_werepig": (0.90, 1.5),
    "ow_s1_merm_swamp": (0.90, 1.5),
    "ow_s1_tentacle_solo": (0.90, 0.35),
    "ow_s1_clockwork_single": (0.85, 2.0),
    "ow_s1_shadow_surface": (0.90, 1.5),
    "ow_s1_marotter": (0.90, 1.5),
    "ow_s1_catcoon_frog_bee": (0.92, 1.2),
    "ow_s1_voltgoat": (0.88, 1.8),
    # Overworld Stage B — Realistic Packs, Dens, Bystanders, Lighting, Gear Stress & Switching (15)
    "ow_s2_spider_pack_den": (0.85, 2.5),
    "ow_s2_spider_den_t2": (0.82, 2.5),
    "ow_s2_spider_den_t3": (0.78, 3.5),
    "ow_s2_beefalo_herd_split": (0.82, 2.5),
    "ow_s2_hounds_with_pigs": (0.85, 2.5),
    "ow_s2_clockwork_pair": (0.80, 3.0),
    "ow_s2_clockwork_trio_hambat": (0.75, 4.0),
    "ow_s2_swamp_tentacle_hazard": (0.85, 2.0),
    "ow_s2_marotter_coast_pair": (0.85, 2.5),
    "ow_s2_killerbee_frog_group": (0.82, 2.5),
    "ow_s2_shadow_pair": (0.80, 2.5),
    "ow_s2_midfight_gear_light": (0.82, 2.5),
    "ow_s2_stand_ground": (0.85, 2.0),
    "ow_s2_evade_overwhelmed": (0.85, 2.5),
    "ow_s2_forage_scavenge": (0.88, 1.5),
    # Caves Stage A — Cave Singles & Lighting Mastery (11)
    "cv_s1_cave_spiders": (0.88, 2.0),
    "cv_s1_bat_group": (0.90, 2.0),
    "cv_s1_slurtle_snurtle": (0.92, 1.0),
    "cv_s1_bunnyman_solo": (0.88, 1.8),
    "cv_s1_mushgnome": (0.85, 2.0),
    "cv_s1_molebat": (0.88, 1.8),
    "cv_s1_worm_single": (0.88, 2.0),
    "cv_s1_slurper": (0.88, 2.0),
    "cv_s1_shadow_monkey_single": (0.82, 2.5),
    "cv_s1_shadow_nightmare": (0.88, 2.0),
    "cv_s1_ruins_clockwork_single": (0.85, 2.2),
    # Caves Stage B — Realistic Cave/Ruins Encounters, Lighting, Stagger Escapes & Switching (11)
    "cv_s2_cave_spider_corridor": (0.82, 2.5),
    "cv_s2_dropperweb_avoid": (0.88, 1.5),
    "cv_s2_bunnyman_meat_avoid": (0.85, 2.0),
    "cv_s2_depthworm_wave": (0.78, 3.5),
    "cv_s2_ruins_clockwork_pair": (0.78, 3.0),
    "cv_s2_slurper_shadow": (0.80, 2.8),
    "cv_s2_shadow_pair": (0.78, 2.8),
    "cv_s2_dark_light_stress": (0.80, 2.5),
    "cv_s2_stand_ground_caves": (0.82, 2.2),
    "cv_s2_evade_ruins_disaster": (0.82, 2.8),
    "cv_s2_forage_caves": (0.88, 1.8),
}


class VerbCensus:
    def __init__(self):
        self.counts = np.zeros(VERBS, dtype=np.int64)
        self.legal = np.zeros_like(self.counts)
        self.gaps = np.zeros(VERBS, dtype=np.float64)
        self.logits = np.zeros_like(self.gaps)

    def observe(self, actions, verb_mask, logits):
        self.counts += np.bincount(actions[:, 1], minlength=VERBS)
        self.legal += verb_mask.sum(0, dtype=np.int64)
        logits = np.asarray(logits, dtype=np.float64)
        best = np.where(verb_mask, logits, -np.inf).max(1, keepdims=True)
        self.gaps += np.where(verb_mask, logits - best, 0).sum(0)
        self.logits += np.where(verb_mask, logits, 0).sum(0)

    def report(self):
        steps = int(self.counts.sum())
        non_idle = int(self.counts[1:].sum())
        census, buried, spammed = [], [], []
        for v, name in enumerate(VERB_NAMES):
            n, legal = int(self.counts[v]), int(self.legal[v])
            gap = float(self.gaps[v] / legal) if legal else None
            mean = float(self.logits[v] / legal) if legal else None
            if v and legal >= 20 and not n and (gap < -6 or mean < -12):
                buried.append(name)
            # Repeated primary attacks are ordinary combat. Check other utility verbs.
            if v >= 2 and non_idle >= 50 and n > 0.35 * non_idle:
                spammed.append(name)
            census.append(dict(verb=name, verb_id=v, count=n, legal_steps=legal,
                               pct=100 * n / max(1, steps), mean_legal_gap=gap,
                               mean_logit=mean, buried=name in buried, spammed=name in spammed))
        return census, buried, spammed


def _summarize(episodes):
    n = len(episodes)
    def mean(field):
        return sum(e[field] for e in episodes) / n
    progress = {}
    if all("guardian_preterminal_depletion" in e for e in episodes):
        progress["avg_guardian_preterminal_depletion"] = mean("guardian_preterminal_depletion")
    charlie_avail = all(bool(e.get("charlie_telemetry_available", False)) for e in episodes)
    if charlie_avail:
        charlie_hits = sum(int(e.get("charlie_hits", 0)) for e in episodes)
        charlie_episodes = sum(1 for e in episodes if int(e.get("charlie_hits", 0)) > 0)
        safe_wins = sum(1 for e in episodes if e["won"] and int(e.get("charlie_hits", 0)) == 0)
        safe_win_rate = safe_wins / n
        struck_wins = sum(1 for e in episodes if e["won"] and int(e.get("charlie_hits", 0)) > 0)
    else:
        charlie_hits = None
        charlie_episodes = None
        safe_wins = None
        safe_win_rate = None
        struck_wins = None
    return dict(n=n, win_rate=mean("won"), avg_return=mean("return"),
                clean_win_rate=sum(e["won"] and e["damage_taken"] == 0 for e in episodes) / n,
                avg_dmg_first_5s=mean("damage_first_5s"),
                death_rate=sum(e["outcome"] == "death" for e in episodes) / n,
                truncated=int(sum(e["outcome"] == "truncated" for e in episodes)),
                avg_dmg_taken=mean("damage_taken"), avg_hits_taken=mean("hp_drops"),
                avg_armor_lost=mean("armor_lost"), avg_food_lost=mean("food_lost"),
                avg_hp_last_seen=mean("last_visible_hp"), avg_steps=mean("steps"),
                charlie_hits=charlie_hits, charlie_episodes=charlie_episodes,
                safe_wins=safe_wins, safe_win_rate=safe_win_rate,
                struck_wins=struck_wins, charlie_telemetry_available=charlie_avail,
                **progress)


def build_report(episodes, census, standoff, *, spec, worst_k=3, label="validation",
                 illegal=0, takeovers=0, nonfinite=0, backend="SimPool",
                 split="validation_seeds", locked_test=False, locked_test_rerun=False,
                 arena_bank_name=None):
    if not episodes or worst_k < 1:
        raise ValueError("report requires episodes and positive worst_k")
    overall = _summarize(episodes)
    steps = sum(e["steps"] for e in episodes)
    overall.update(steps=steps, illegal_action_attempts=illegal, action_ok_rate=1 - illegal / steps,
                   takeover_rate=takeovers / steps, nonfinite_observations=nonfinite)
    health = (spec == OBS_SPEC and overall["action_ok_rate"] >= 0.99 and
              takeovers == 0 and nonfinite == 0)
    verbs, buried, spammed = census.report()
    tiers, worst = {}, {}
    for name in sorted({ep["scenario"] for ep in episodes}):
        group = [e for e in episodes if e["scenario"] == name]
        stats = _summarize(group)
        wins, hits = TIER_TARGETS.get(name, (None, None))
        stats.update(target_win_rate=wins, target_avg_hits=hits,
                     win_pass=wins is not None and stats["win_rate"] >= wins,
                     hits_pass=hits is not None and stats["avg_hits_taken"] <= hits)
        stats["passed"] = stats["win_pass"] and stats["hits_pass"] and not stats["truncated"]
        tiers[name] = stats
        worst[name] = sorted(group, key=lambda e: (
            e["won"], e["outcome"] != "death", e["return"], -e["damage_taken"], e["seed"]
        ))[:worst_k]
    passed = (health and not buried and not spammed and standoff["passed"] == standoff["total"] == 32
              and all(t["passed"] for t in tiers.values()))
    report = dict(label=label, backend=backend, split=split, locked_test=bool(locked_test),
                  deterministic=True,
                  schema_version=SCHEMA_VERSION, obs_spec=list(spec), health_pass=health,
                  overall=overall, verb_census=verbs, buried_verbs=buried, spammed_verbs=spammed,
                  tiers=tiers, standoff=standoff, worst_episodes=worst, episodes=episodes,
                  passed=passed, exported_replays=[e["telemetry"] for e in episodes if e.get("telemetry")])
    if locked_test:
        report["locked_test_rerun"] = bool(locked_test_rerun)
        report["locked_test_one_shot"] = not bool(locked_test_rerun)
    if arena_bank_name is not None:
        report["arena_bank_name"] = str(arena_bank_name)
    return report


def format_behavior_runner_report(report):
    o = report["overall"]
    def badge(ok):
        return "PASS" if ok else "FAIL"
    if report.get("locked_test") or report.get("split") == "locked_test":
        split_desc = (
            "LOCKED TEST (AUTHORIZED RERUN)"
            if report.get("locked_test_rerun")
            else "ONE-SHOT LOCKED TEST"
        )
    else:
        split_desc = "deterministic held-out seeds"
    lines = [
        f"Behavior Runner • {report['label']} • {report['backend']} • {split_desc}",
        f"[Table 1] Execution health & ABI lock [{badge(report['health_pass'])}]",
        f"  {report['schema_version']} {tuple(report['obs_spec'])} • 52 B spec • 4 B action",
        f"  Episodes {o['n']} | Steps {o['steps']} | Action OK {o['action_ok_rate']:.2%} | "
        f"Illegal {o['illegal_action_attempts']} | Takeovers {o['takeover_rate']:.2%} | "
        f"Nonfinite observations {o['nonfinite_observations']}",
        "[Table 2] Damage, supply & 9-verb census",
        f"  Mean damage {o['avg_dmg_taken']:.2f} | First 5s {o['avg_dmg_first_5s']:.2f} | "
        f"Clean wins {o['clean_win_rate']:.1%} of episodes",
        f"  HP drops {o['avg_hits_taken']:.2f} | "
        f"Armor condition lost {o['avg_armor_lost']:.2f} | Food stacks lost {o['avg_food_lost']:.2f}",
    ]
    if o.get("charlie_telemetry_available"):
        lines.append(
            f"  Charlie hits {o['charlie_hits']} ({o['charlie_episodes']} eps) | "
            f"Safe wins {o['safe_win_rate']:.1%} ({o['safe_wins']}/{o['n']}) | "
            f"Struck wins {o['struck_wins']}"
        )
    lines.append("  Verb                 Used    Legal    Share    Mean legal logit gap")
    for v in report["verb_census"]:
        gap = "—" if v["mean_legal_gap"] is None else f"{v['mean_legal_gap']:.2f}"
        lines.append(f"  {v['verb']:18} {v['count']:6} {v['legal_steps']:8} {v['pct']:7.2f}% {gap:12}")
    lines += [
        "  Buried verbs  " + (", ".join(report["buried_verbs"]) or "none"),
        "  Spammed verbs  " + (", ".join(report["spammed_verbs"]) or "none"),
        "[Table 3] Scenario tier gates",
        "  Clean wins require victory or survival with zero damage. HP drops count damaged steps.",
        "  Scenario                       Win / target   Clean wins   Damage   First 5s   HP drops / limit   Cut short   Gate",
    ]
    for name, t in report["tiers"].items():
        rated = t["target_win_rate"] is not None
        win_target = f"{t['target_win_rate']:5.1%}" if rated else "    —"
        hit_limit = f"{t['target_avg_hits']:5.2f}" if rated else "    —"
        gate = badge(t["passed"]) if rated else "UNRATED"
        lines.append(f"  {name:28} {t['win_rate']:6.1%} / {win_target}  {t['clean_win_rate']:9.1%}  "
                     f"{t['avg_dmg_taken']:8.2f}  {t['avg_dmg_first_5s']:9.2f}  "
                     f"{t['avg_hits_taken']:7.2f} / {hit_limit}     {t['truncated']:6}      [{gate}]")
        if "avg_guardian_preterminal_depletion" in t:
            lines.append(f"  Guardian preterminal HP depletion {t['avg_guardian_preterminal_depletion']:.2%} "
                         "(before the last action, all damage sources)")
    st = report["standoff"]
    lines += [f"  Synthetic Standoff approach or attack intent {st['passed']}/{st['total']} "
              f"[{badge(st['passed'] == st['total'] == 32)}]",
              "[Table 4] Stratified worst-K episodes",
              "  Scenario                       Seed       Outcome       Return    HP lost   Steps"]
    for name, episodes in report["worst_episodes"].items():
        for e in episodes:
            lines.append(f"  {name:28} {e['seed']:8}   {e['outcome']:12} {e['return']:8.2f}  "
                         f"{e['damage_taken']:8.2f} {e['steps']:7}")
    lines.append(f"Overall [{badge(report['passed'])}]")
    return "\n".join(lines)


if __name__ == "__main__":
    from .eval import main
    main()
