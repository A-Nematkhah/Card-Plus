"""Descriptive and safety-constrained metrics for one compatible online cohort."""

from collections import defaultdict
from math import isfinite

import numpy as np
from scipy.stats import kendalltau, spearmanr

OUTCOMES = ("success_rate", "collision_rate", "mean_progress")


def finite(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and isfinite(value)


def cohort_trials(registry, protocol_id, reward_ids):
    protocol = registry["protocols"][protocol_id]
    expected_seeds = set(protocol["train_seeds"])
    scenarios = protocol["evaluation_scenarios"]
    expected = [(r["case"], r["initial_observation_sha256"]) for r in scenarios]
    if (not expected_seeds or len(expected_seeds) != len(protocol["train_seeds"])
            or not expected or len(expected) != len(set(expected))
            or any(not observation for _, observation in expected)
            or len(expected) != protocol["evaluation"]["episodes"]):
        raise ValueError("Invalid online cohort seeds or evaluation identities")
    rows = defaultdict(dict)
    for trial in registry["trials"]:
        if trial["protocol_id"] != protocol_id or trial["reward_id"] not in reward_ids:
            continue
        reward_id, seed = trial["reward_id"], trial["seed"]
        if trial.get("eval_rows") is None:
            continue
        actual = [(r["case"], r["initial_state_hash"]) for r in trial["eval_rows"]]
        if (seed not in expected_seeds or seed in rows[reward_id]
                or trial["budget_steps"] != protocol["budget_steps"] or actual != expected):
            raise ValueError(f"Incompatible evaluation trial: {reward_id}, seed {seed}")
        for metric, field in zip(OUTCOMES, ("success", "collision", "progress"), strict=True):
            value = trial["metrics"].get(metric)
            if value is None:
                continue
            values = [r.get(field) for r in trial["eval_rows"]]
            observed = all(finite(v) or isinstance(v, bool) for v in values)
            if field != "progress":
                observed = observed and all(v in (0, 1) for v in values)
            if not finite(value) or not observed or abs(value - float(np.mean(values))) > 1e-12:
                raise ValueError(f"Online aggregate disagrees with its episodes: {reward_id}, {seed}, {metric}")
        rows[reward_id][seed] = trial
    return {
        reward_id: [by_seed[seed] for seed in protocol["train_seeds"]]
        for reward_id, by_seed in rows.items() if by_seed.keys() == expected_seeds
    }


def means(trials):
    return {
        reward: {key: float(np.mean([r["metrics"][key] for r in rows]))
                 for key in OUTCOMES if all(finite(r["metrics"].get(key)) for r in rows)}
        for reward, rows in trials.items()
    }


def correlation(pairs):
    if len(pairs) < 2:
        return {"n": len(pairs), "spearman": None, "kendall_tau_b": None, "reason": "fewer than two paired labels"}
    x, y = zip(*pairs)
    if len(set(x)) == 1 or len(set(y)) == 1:
        return {"n": len(pairs), "spearman": None, "kendall_tau_b": None, "reason": "constant score or outcome"}
    return {"n": len(pairs), "spearman": float(spearmanr(x, y).statistic),
            "kendall_tau_b": float(kendalltau(x, y).statistic), "reason": None}


def oracle_mass(eligible, labels, k):
    """Assign fractional oracle membership to all success ties at the cutoff."""
    if not eligible:
        return {}
    top = sorted((labels[r]["success_rate"] for r in eligible), reverse=True)[:k]
    limit = top[-1]
    above = [r for r in eligible if labels[r]["success_rate"] > limit]
    tied = [r for r in eligible if labels[r]["success_rate"] == limit]
    fraction = (len(top) - len(above)) / len(tied)
    return {**dict.fromkeys(above, 1.0), **dict.fromkeys(tied, fraction)}


def membership_fraction(mass, selected):
    return sum(value for r, value in mass.items() if r in selected) / sum(mass.values())


def evaluate(scores, trials, k, collision_cap):
    labels = means(trials)
    ranked = sorted((r for r, s in scores.items() if s["keep"] and finite(s["score"])),
                    key=lambda r: (-scores[r]["score"], r))
    shortlist = ranked[:k]
    rejected = {r for r, s in scores.items() if s["keep"] is False}
    missing = sorted(r for r in scores if not {"success_rate", "collision_rate"} <= labels.get(r, {}).keys())
    result = {
        "candidates": len(scores), "top_k": k, "shortlist": shortlist,
        "known_keep": len(ranked), "known_rejection": len(rejected),
        "unavailable_decisions": sorted(r for r, s in scores.items() if s["keep"] is None),
        "missing_success_or_collision_labels": missing,
        "rank_correlations": {
            metric: correlation([(s["score"], labels[r][metric]) for r, s in scores.items()
                                 if finite(s["score"]) and metric in labels.get(r, {})])
            for metric in OUTCOMES
        },
        "raw_top_k_recall": None, "feasible_top_k_recall": None, "false_rejection_rate": None,
        "selection_regret": None, "oracle_best_feasible_success": None, "shortlist_best_feasible_success": None,
        "feasible_count": None, "shortlist_feasible_count": None, "selection_status": None,
        "shortlist_online": {r: labels.get(r) for r in shortlist},
        "archived_trial_wall_seconds": {
            "sum_known": sum(r["wall_seconds"] for rows in trials.values() for r in rows if finite(r.get("wall_seconds"))),
            "observations": sum(finite(r.get("wall_seconds")) for rows in trials.values() for r in rows),
        },
    }
    if not scores:
        result["selection_status"] = "empty_candidate_pool"
    elif missing:
        result["selection_status"] = "incomplete_online_labels"
    elif result["unavailable_decisions"]:
        result["selection_status"] = "incomplete_gate_decisions"
    else:
        raw = oracle_mass(scores, labels, k)
        result["raw_top_k_recall"] = membership_fraction(raw, shortlist)
        feasible = {r for r in scores if all(trial["metrics"]["collision_rate"] <= collision_cap for trial in trials[r])}
        selected = feasible.intersection(shortlist)
        result.update(
            feasible_count=len(feasible), shortlist_feasible_count=len(selected),
            shortlist_online={r: {**labels[r], "feasible": r in feasible} for r in shortlist},
        )
        if not feasible:
            result["selection_status"] = "empty_feasible_oracle"
            return result
        mass = oracle_mass(feasible, labels, k)
        best = max(labels[r]["success_rate"] for r in feasible)
        selected_best = max((labels[r]["success_rate"] for r in selected), default=None)
        result.update(
            feasible_top_k_recall=membership_fraction(mass, shortlist),
            false_rejection_rate=membership_fraction(mass, rejected),
            oracle_best_feasible_success=best, shortlist_best_feasible_success=selected_best,
            selection_regret=best-selected_best if selected_best is not None else None,
            selection_status="ok" if selected else "no_feasible_shortlisted_reward",
        )
    return result
