"""Four-table validation report for the native Wilson policy."""

from __future__ import annotations

import numpy as np

from . import OBS_SPEC, SCHEMA_VERSION, VERB_NAMES, VERBS

# Baseline gates for built-in pools. Damage events count visible HP decreases.
# SpiderCombat is a single. The Guardian uses the Ruins thresholds.
TIER_TARGETS = {
    "overworld_survival": (0.90, 2.0),
    "spider_combat": (0.95, 1.0),
    "caves_survival": (0.90, 2.0),
    "ancient_guardian": (0.85, 3.5),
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
    return dict(n=n, win_rate=mean("won"), avg_return=mean("return"),
                death_rate=sum(e["outcome"] == "death" for e in episodes) / n,
                truncated=sum(e["outcome"] == "truncated" for e in episodes),
                avg_dmg_taken=mean("damage_taken"), avg_hits_taken=mean("hp_drops"),
                avg_armor_lost=mean("armor_lost"), avg_food_lost=mean("food_lost"),
                avg_hp_last_seen=mean("last_visible_hp"), avg_steps=mean("steps"))


def build_report(episodes, census, standoff, *, spec, worst_k=3, label="validation",
                 illegal=0, takeovers=0, nonfinite=0, backend="SimPool"):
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
    return dict(label=label, backend=backend, split="validation_seeds", deterministic=True,
                schema_version=SCHEMA_VERSION, obs_spec=list(spec), health_pass=health,
                overall=overall, verb_census=verbs, buried_verbs=buried, spammed_verbs=spammed,
                tiers=tiers, standoff=standoff, worst_episodes=worst, episodes=episodes,
                passed=passed, exported_replays=[e["telemetry"] for e in episodes if e.get("telemetry")])


def format_behavior_runner_report(report):
    o = report["overall"]
    def badge(ok):
        return "PASS" if ok else "FAIL"
    lines = [
        f"Behavior Runner • {report['label']} • {report['backend']} • deterministic held-out seeds",
        f"[Table 1] Execution health & ABI lock [{badge(report['health_pass'])}]",
        f"  {report['schema_version']} {tuple(report['obs_spec'])} • 52 B spec • 4 B action",
        f"  Episodes {o['n']} | Steps {o['steps']} | Action OK {o['action_ok_rate']:.2%} | "
        f"Illegal {o['illegal_action_attempts']} | Takeovers {o['takeover_rate']:.2%} | "
        f"Nonfinite observations {o['nonfinite_observations']}",
        "[Table 2] Damage, supply & 9-verb census",
        f"  Mean visible HP lost {o['avg_dmg_taken']:.2f} | HP drops {o['avg_hits_taken']:.2f} | "
        f"Armor condition lost {o['avg_armor_lost']:.2f} | Food stacks lost {o['avg_food_lost']:.2f}",
        "  Verb                 Used    Legal    Share    Mean legal logit gap",
    ]
    for v in report["verb_census"]:
        gap = "—" if v["mean_legal_gap"] is None else f"{v['mean_legal_gap']:.2f}"
        lines.append(f"  {v['verb']:18} {v['count']:6} {v['legal_steps']:8} {v['pct']:7.2f}% {gap:12}")
    lines += [
        "  Buried verbs  " + (", ".join(report["buried_verbs"]) or "none"),
        "  Spammed verbs  " + (", ".join(report["spammed_verbs"]) or "none"),
        "[Table 3] Scenario tier gates",
        "  Outcomes inferred from terminal bonuses and the episode horizon",
        "  Scenario                 Win / target   HP drops / limit   Cut short   Gate",
    ]
    for name, t in report["tiers"].items():
        if t["target_win_rate"] is None:
            lines.append(f"  {name:22} {t['win_rate']:6.1%} /    —   {t['avg_hits_taken']:7.2f} /    —     "
                         f"{t['truncated']:6}      [UNRATED]")
            continue
        lines.append(f"  {name:22} {t['win_rate']:6.1%} / {t['target_win_rate']:4.0%}  "
                     f"{t['avg_hits_taken']:7.2f} / {t['target_avg_hits']:4.1f}     "
                     f"{t['truncated']:6}      [{badge(t['passed'])}]")
    st = report["standoff"]
    lines += [f"  Synthetic Standoff approach or attack intent {st['passed']}/{st['total']} "
              f"[{badge(st['passed'] == st['total'] == 32)}]",
              "[Table 4] Stratified worst-K episodes",
              "  Scenario                 Seed       Outcome       Return    HP lost   Steps"]
    for name, episodes in report["worst_episodes"].items():
        for e in episodes:
            lines.append(f"  {name:22} {e['seed']:8}   {e['outcome']:12} {e['return']:8.2f}  "
                         f"{e['damage_taken']:8.2f} {e['steps']:7}")
    lines.append(f"Overall [{badge(report['passed'])}]")
    return "\n".join(lines)


if __name__ == "__main__":
    from .eval import main
    main()
