"""CPS return comparisons and descriptive online joins for a fixed reward panel."""

from collections import Counter, defaultdict
from math import fsum, isfinite
from statistics import mean

from card_plus.dataset.rescore import RewardEvaluationError, _scalar_reward, load_reward_fn_from_code
from research.gate1_v3.offline_benchmark.metrics import OUTCOMES, correlation, means

DIRECTION = {"preferred": 1, "dispreferred": -1}


def transition_rewards(source, payloads):
    try:
        fn = load_reward_fn_from_code(source)
    except ValueError as error:
        return {"compile_error": str(error), "branches": {}}
    branches = {}
    for branch, a in payloads.items():
        values, errors = [], []
        for index, (pre, action, post) in enumerate(zip(a["pre_obs"], a["action"], a["next_obs"], strict=True)):
            fn.set_pre_obs(pre)
            try:
                values.append(_scalar_reward(fn(action, post)))
            except RewardEvaluationError as error:
                values.append(None)
                errors.append({"index": index, "error": str(error)})
        branches[branch] = {"values": values, "errors": errors}
    return {"compile_error": None, "branches": branches}


def total(values, gamma, *, offset=0.0, scale=1.0, normalized=False, omit_terminal=False):
    if not values or any(value is None for value in values):
        return None
    terms = [(scale * value + offset) * gamma**i for i, value in enumerate(values)]
    if omit_terminal:
        terms[-1] = 0.0
    try:
        result = fsum(terms)
    except (OverflowError, ValueError):
        return None
    if normalized:
        result /= fsum(gamma**i for i in range(len(values)))
    return result if isfinite(result) else None


def comparison(left, right, tolerance):
    if left is None or right is None or not isfinite(left - right):
        return {"margin_left_minus_right": None, "prediction": None}
    margin = left - right
    return {"margin_left_minus_right": margin, "prediction": 0 if abs(margin) <= tolerance else (1 if margin > 0 else -1)}


def macro(samples):
    """Average indicators within anchor, then within scenario and across scenarios."""
    groups = defaultdict(lambda: defaultdict(list))
    for pair, value in samples:
        groups[pair["scenario"]][pair["anchor"]].append(value)
    scenarios = {scenario: mean(mean(values) for values in anchors.values()) for scenario, anchors in groups.items()}
    return {"value": mean(scenarios.values()) if scenarios else None,
            "scenarios": scenarios, "anchors": sum(len(anchors) for anchors in groups.values()),
            "pairs": sum(len(values) for anchors in groups.values() for values in anchors.values())}


def predictions_summary(rows, variant, axis="preference"):
    directional = [(p, DIRECTION[p[axis]]) for p in rows
                   if p["preference"] in DIRECTION and p[axis] in DIRECTION]
    available = [(p, p["returns"][variant]["prediction"], direction) for p, direction in directional
                 if p["returns"][variant]["prediction"] is not None]
    results = {
        "directional_pairs": len(directional), "missing_predictions": len(directional) - len(available),
        "agreement": macro((p, int(pred == direction)) for p, pred, direction in available),
        "disagreement": macro((p, int(pred == -direction)) for p, pred, direction in available),
        "predicted_tie": macro((p, int(pred == 0)) for p, pred, _ in available),
    }
    results["counts"] = dict(Counter("tie" if pred == 0 else "agree" if pred == direction else "disagree"
                                     for _, pred, direction in available))
    if axis == "preference":
        ties = [p for p in rows if p["preference"] == "tie" and p["returns"][variant]["prediction"] is not None]
        uncertain = [p for p in rows if p["preference"] == "uncertain"]
        results["tie_label_consistency"] = macro((p, int(p["returns"][variant]["prediction"] == 0)) for p in ties)
        results["uncertain"] = {
            "pairs": len(uncertain), "fraction_of_all_pairs": len(uncertain) / len(rows) if rows else None,
            "predictions_available": sum(p["returns"][variant]["prediction"] is not None for p in uncertain),
        }
    return results


def score_reward(raw, rows, labels, protocol):
    gamma, tolerance = protocol["gamma"], protocol["reward_tie_abs_tolerance"]
    by_branch = {r["branch_id"]: r for r in rows}
    values = {key: raw["branches"].get(key, {}).get("values", [None] * row["actual_branch_transitions"])
              for key, row in by_branch.items()}
    returns = {
        key: {h: {
            "discounted": total(values[key][:m["steps"]], gamma),
            "undiscounted": total(values[key][:m["steps"]], 1),
        } for h, m in row["metrics"].items()} for key, row in by_branch.items()
    }
    pairs = []
    for label in labels:
        left, right, h = label["left"], label["right"], str(label["horizon"])
        lm, rm = by_branch[left]["metrics"][h], by_branch[right]["metrics"][h]
        a, b = values[left][:lm["steps"]], values[right][:rm["steps"]]
        common = min(len(a), len(b))
        tests = {
            method: comparison(returns[left][h][method], returns[right][h][method], tolerance)
            for method in ("discounted", "undiscounted")
        }
        tests["equal_length_only"] = tests["discounted"] if len(a) == len(b) else comparison(None, None, tolerance)
        tests["common_prefix"] = comparison(total(a[:common], gamma), total(b[:common], gamma), tolerance)
        tests["discounted_mean"] = comparison(total(a, gamma, normalized=True), total(b, gamma, normalized=True), tolerance)
        tests["without_native_terminal_reward"] = comparison(
            total(a, gamma, omit_terminal=lm["terminated"]), total(b, gamma, omit_terminal=rm["terminated"]), tolerance,
        )
        for key, parameter in (("offsets", "offset"), ("scales", "scale")):
            for amount in protocol["sensitivity"][key]:
                tests[f"{parameter}_{amount:g}"] = comparison(
                    total(a, gamma, **{parameter: amount}), total(b, gamma, **{parameter: amount}), tolerance,
                )
        pairs.append({**label, "returns": tests})

    horizons = {}
    for h in protocol["horizons"]:
        panel = [p for p in pairs if p["horizon"] == h]
        baseline = predictions_summary(panel, "discounted")
        sensitivity = {}
        for method in panel[0]["returns"]:
            if method == "discounted":
                continue
            predictions = [(a["prediction"], p["returns"][method]["prediction"]) for p in panel
                           if (a := p["returns"]["discounted"])["prediction"] is not None
                           and p["returns"][method]["prediction"] is not None]
            sensitivity[method] = {
                "agreement": predictions_summary(panel, method)["agreement"],
                "predictions_changed": sum(a != b for a, b in predictions), "comparable_predictions": len(predictions),
            }
        horizons[str(h)] = {
            **baseline, "safety": predictions_summary(panel, "discounted", "safety"),
            "progress": predictions_summary(panel, "discounted", "progress"), "sensitivity": sensitivity,
            "leave_one_scenario_out": {
                scenario: predictions_summary([p for p in panel if p["scenario"] != scenario], "discounted")["agreement"]
                for scenario in sorted({p["scenario"] for p in panel})
            },
        }
    return returns, pairs, horizons


def top_mass(scores, k, *, descending=True):
    """Return fractional top-K membership where the cutoff has equal scores."""
    ordered = sorted(scores.values(), reverse=descending)
    if not ordered:
        return {}
    limit = ordered[min(k, len(ordered)) - 1]
    comparator = (lambda v: v > limit) if descending else (lambda v: v < limit)
    above = [reward for reward, value in scores.items() if comparator(value)]
    tied = [reward for reward, value in scores.items() if value == limit]
    share = (min(k, len(ordered)) - len(above)) / len(tied)
    return {**dict.fromkeys(sorted(above), 1.0), **dict.fromkeys(sorted(tied), share)}


def ranking_overlap(shortlist, reference):
    if not shortlist or not reference:
        return {"expected_overlap": None, "recall": None}
    overlap = fsum(weight * reference.get(reward, 0.0) for reward, weight in shortlist.items())
    return {"expected_overlap": overlap, "recall": overlap / fsum(reference.values())}


def online_comparison(scores, trials, k, cap):
    outcomes = means(trials)
    shortlist = top_mass(scores, k)
    labeled = {key: {r: row[key] for r, row in outcomes.items() if key in row} for key in OUTCOMES}
    result = {
        "candidates_scored": len(scores), "cohort_rewards_with_any_labels": len(outcomes), "shortlist": shortlist,
        "spearman": {key: correlation([(score, labels[r]) for r, score in scores.items() if r in labels])
                     for key, labels in labeled.items()},
        "top_k_unconstrained": {
            key: ranking_overlap(top_mass({r: s for r, s in scores.items() if r in labels}, k),
                                 top_mass(labels, k, descending=key != "collision_rate"))
            for key, labels in labeled.items()
        },
        "shortlist_observed": {r: outcomes.get(r) for r in shortlist},
        "shortlist_weighted_means": {
            key: fsum(weight * labels[r] for r, weight in shortlist.items() if r in labels) / support if support else None
            for key, labels in labeled.items() for support in [fsum(w for r, w in shortlist.items() if r in labels)]
        },
    }
    valid_safety = {r for r, row in outcomes.items() if {"success_rate", "collision_rate"} <= row.keys()}
    candidates = set(scores) | set(trials)
    if not candidates or not candidates <= valid_safety:
        result["safety_constrained"] = {"status": "empty_or_incomplete_online_labels", "recall": None, "regret": None}
        return result
    feasible = {r for r in valid_safety if all(t["metrics"]["collision_rate"] <= cap for t in trials[r])}
    # Tied cutoff rewards are possible shortlist occupants, not guaranteed placements.
    shortlist_feasible = {r for r in shortlist if r in feasible}
    oracle_value = max((outcomes[r]["success_rate"] for r in feasible), default=None)
    best = max((outcomes[r]["success_rate"] for r in shortlist_feasible), default=None)
    guaranteed = [outcomes[r]["success_rate"] for r in shortlist_feasible if shortlist[r] == 1]
    tied = {r for r, weight in shortlist.items() if weight < 1}
    slots = round(fsum(shortlist[r] for r in tied))
    for reward in tied & feasible:
        success = outcomes[reward]["success_rate"]
        below = sum(r not in feasible or outcomes[r]["success_rate"] < success for r in tied)
        if below < slots:
            guaranteed.append(success)
    certain = max(guaranteed, default=None)
    result["safety_constrained"] = {
        "status": ("ok" if certain is not None else "feasible_only_at_tied_cutoff" if best is not None
                   else "no_feasible_shortlisted_reward" if feasible else "empty_feasible_oracle"),
        "feasible_rewards": len(feasible),
        "expected_feasible_shortlist_count": fsum(shortlist[r] for r in shortlist_feasible),
        "recall": ranking_overlap(shortlist, top_mass({r: outcomes[r]["success_rate"] for r in feasible}, k))["recall"],
        "oracle_best_success": oracle_value, "best_guaranteed_shortlist_success": certain,
        "best_possible_shortlist_success": best,
        "regret": oracle_value - best if best is not None and certain == best else None,
    }
    return result
