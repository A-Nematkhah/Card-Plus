"""Descriptive joins and sensitivity analysis within the registered legacy cohort."""

from collections import defaultdict
from math import sqrt
from statistics import mean, variance

import numpy as np
from scipy.stats import rankdata

from research.gate1_v3.offline_benchmark.cps_scoring import top_mass
from research.gate1_v3.offline_benchmark.metrics import correlation, finite

OUTCOMES = ("success_rate", "collision_rate", "timeout_rate", "mean_progress")


def spearman(pairs):
    if len(pairs) < 2:
        return None
    x, y = zip(*pairs)
    if len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def subset(scores, labels, scope):
    valid = {key: s for key, s in scores.items() if key in scope and finite(s)}
    return {
        key: correlation([(s, labels[r][key]) for r, s in valid.items() if key in labels[r]])
        for key in sorted({metric for r in scope for metric in labels[r]})
    }


def leave_one_scenario_out(scene_values, labels):
    support = {}
    for reward, values in scene_values.items():
        valid = {scene: v for scene, v in values.items() if finite(v)}
        support[reward] = (sum(valid.values()), len(valid), valid)
    scenes = sorted({s for _, _, values in support.values() for s in values})
    by_scene = {}
    for omitted in scenes:
        pairs = {label: [] for label in OUTCOMES}
        for reward, (total, n, values) in support.items():
            if omitted in values:
                if n == 1:
                    continue
                remaining = [v for scene, v in values.items() if scene != omitted]
                score = (total - values[omitted]) / (n - 1)
                # Preserve exact ties for constant support under subtraction.
                if max(remaining) == min(remaining):
                    score = remaining[0]
            elif n:
                score = mean(values.values())
            else:
                continue
            for label in OUTCOMES:
                if label in labels[reward]:
                    pairs[label].append((score, labels[reward][label]))
        by_scene[omitted] = {key: {"spearman": spearman(p), "paired_rewards": len(p)} for key, p in pairs.items()}
    return by_scene


def compare_all(tables, labels, rewards, spec, safety_count):
    ids = {r["reward_id"] for r in rewards}
    families = defaultdict(set)
    for reward in rewards:
        families[reward["family"]].add(reward["reward_id"])
    scopes = {
        "all": ids,
        **{kind: {r["reward_id"] for r in rewards if r["kind"] == kind} for kind in ("llm", "control")},
        **{f"family/{f}": members for f, members in families.items()},
        **{f"omit_family/{f}": ids - members for f, members in families.items()},
    }
    comparisons = {}
    for name, (values, scenarios) in tables.items():
        valid = {r: v for r, v in values.items() if finite(v)}
        shortlist = top_mass(valid, spec["top_k"])
        observed = {r: labels[r] for r in shortlist}
        weighted = {}
        for key in sorted({m for row in observed.values() for m in row}):
            weights = {r: w for r, w in shortlist.items() if key in labels[r]}
            support = sum(weights.values())
            weighted[key] = sum(w * labels[r][key] for r, w in weights.items()) / support if support else None
        comparisons[name] = {
            "correlation": subset(values, labels, ids),
            "family_and_kind_sensitivity": {group: subset(values, labels, scope) for group, scope in scopes.items()
                                            if group != "all"},
            "scenario_sensitivity": leave_one_scenario_out(scenarios, labels) if scenarios else None,
            "upper_tail_fractional_shortlist": shortlist, "observed_shortlist": observed,
            "observed_weighted_means": weighted, "unscored_rewards": sorted(ids - valid.keys()),
        }
    reference = {}
    for group in ("all", "llm", "control"):
        scope = scopes[group]
        k = min(spec["top_k"], len(scope))
        reference[group] = {}
        for outcome in sorted({m for r in scope for m in labels[r]}):
            population = [labels[r][outcome] for r in scope if outcome in labels[r]]
            n = len(population)
            available = k > 0 and n == len(scope)
            reference[group][outcome] = {
                "population_n": n, "k": k,
                "expected_shortlist_mean": mean(population) if available else None,
                "shortlist_mean_sd": sqrt((1 - k / n) * variance(population) / k) if available and n > 1 else None,
            }
    status = "empty_feasible_set" if safety_count == 0 else "feasible_rows_counted_descriptively"
    return {"metrics": comparisons, "random_uniform_shortlist": reference,
            "safety_constrained": {"status": status, "feasible_rewards": safety_count}}
