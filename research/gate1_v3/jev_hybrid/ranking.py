"""Rank bidirectional decisions while retaining unknown and abstention mass."""

from itertools import combinations
from math import isclose
from random import Random

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .evidence import judge_state
from .metrics import pair_cases
from .provider import OPTIONS, Unavailable


def paired_evidence(first, second):
    a, b = (p["payload"]["micro_rl"] for p in (first, second))
    results = {}
    if len(a) != len(b):
        raise ValueError("Unpaired learner seed blocks")
    for left, right in zip(a, b, strict=True):
        x, y = left["checkpoints"], right["checkpoints"]
        if left["seed_block"] != right["seed_block"] or [p["steps"] for p in x] != [p["steps"] for p in y]:
            raise ValueError("Unpaired learner checkpoint schedule")
        results[str(left["seed_block"])] = {str(p["steps"]): pair_cases(p, q) for p, q in zip(x, y, strict=True)}
    return results


def round_robin(packages, judge, mode, remaining):
    pairs = []
    for a, b in combinations(sorted(packages), 2):
        pair = {"first": a, "second": b, "orders": [], "issues": []}
        for left, right in ((a, b), (b, a)):
            first, second = packages[left], packages[right]
            changes = paired_evidence(first, second) if mode in ("B6", "B7") else {}
            state = judge_state(first, second, mode, changes)
            if judge.provider.name == "cloudflare":
                from .clef import compact_pair

                state = compact_pair(state)
            try:
                response, key = judge.decide(state, remaining=remaining)
            except Unavailable as err:
                pair["issues"].append({"order": [left, right], "reason": str(err)})
                continue
            answers = {question: answer["probabilities"] for question, answer in response["answers"].items()}
            pair["orders"].append({"order": [left, right], "request": key, "probabilities": answers})
        if len(pair["orders"]) == 2:
            p, q = [r["probabilities"]["overall_v1"] for r in pair["orders"]]
            mapped = dict(zip(OPTIONS, (q["B"], q["A"], q["TIE"], q["INSUFFICIENT_EVIDENCE"]), strict=True))
            pair["symmetrized"] = {k: (p[k] + mapped[k])/2 for k in OPTIONS}
            pair["total_variation_between_orders"] = sum(abs(p[k]-mapped[k]) for k in OPTIONS)/2
            pair["inconsistent_direction"] = (p["A"]-p["B"])*(mapped["A"]-mapped["B"]) < -1e-12
        else:
            pair["symmetrized"] = None
        pairs.append(pair)
    return pairs


def rank_pairs(candidates, pairs):
    rows = {k: {"soft_borda": 0.0, "unknown": 0.0, "comparison_count": 0, "copeland": 0} for k in candidates}
    edges = set()
    for pair in pairs:
        a, b = pair["first"], pair["second"]
        p = pair["symmetrized"]
        uncertain = p is None or pair["inconsistent_direction"]
        if uncertain:
            for key in (a, b):
                rows[key]["unknown"] += 1
            continue
        for k, name in ((a, "A"), (b, "B")):
            rows[k]["soft_borda"] += p[name]+0.5*p["TIE"]
            rows[k]["unknown"] += p["INSUFFICIENT_EVIDENCE"]
            rows[k]["comparison_count"] += 1
        winner = max(OPTIONS, key=p.get)
        if winner in ("A", "B") and sum(isclose(v, p[winner], abs_tol=1e-12) for v in p.values()) == 1:
            top, other = (a, b) if winner == "A" else (b, a)
            rows[top]["copeland"] += 1
            rows[other]["copeland"] -= 1
            edges.add((top, other))
    n = len(rows) - 1
    cycles = []
    for a, b, c in combinations(sorted(rows), 3):
        if {(a, b), (b, c), (c, a)} <= edges or {(b, a), (a, c), (c, b)} <= edges:
            cycles.append([a, b, c])
    for row in rows.values():
        row["conditional_score_range"] = [row["soft_borda"]/n, (row["soft_borda"]+row["unknown"])/n] if n else None
        row["comparison_coverage"] = row["comparison_count"]/n if n else None
        row["soft_borda"] = row["soft_borda"]/n if n else None
        row["abstention_or_unknown_mass"] = row.pop("unknown")/n if n else None
    order = sorted(rows, key=lambda k: (-(rows[k]["soft_borda"] or 0), k))
    selected = order[0] if len(order) == 1 else None
    if len(order) > 1:
        first = rows[order[0]]["conditional_score_range"][0]
        if all(first > rows[k]["conditional_score_range"][1]+1e-12 for k in order[1:]) and not cycles:
            selected = order[0]
    if selected is not None:
        status = "selected"
    elif any(p["symmetrized"] is None for p in pairs):
        status = "api_unavailable"
    elif order and all(rows[k]["abstention_or_unknown_mass"] == 0 for k in order):
        status = "tied_or_cycle"
    else:
        status = "insufficient_evidence"
    return {"rows": rows, "order": order, "selected": selected, "status": status, "three_way_cycles": cycles,
            "bradley_terry": bradley_terry(rows, pairs)}


def bradley_terry(candidates, pairs):
    """Fit soft decisive mass only when the directed comparison graph identifies a finite fit."""
    keys = sorted(candidates)
    index = {k: i for i, k in enumerate(keys)}
    adjacency = {k: set() for k in keys}
    observations = []
    for pair in pairs:
        p = pair["symmetrized"]
        if p is None or pair["inconsistent_direction"] or p["INSUFFICIENT_EVIDENCE"] >= max(p["A"], p["B"]):
            continue
        a, b = pair["first"], pair["second"]
        observations.append((index[a], index[b], p["A"], p["B"]))
        if p["A"] > 0:
            adjacency[a].add(b)
        if p["B"] > 0:
            adjacency[b].add(a)
    for start in keys:
        seen, pending = {start}, [start]
        while pending:
            candidates_to_visit = adjacency[pending.pop()] - seen
            seen.update(candidates_to_visit)
            pending.extend(candidates_to_visit)
        if len(seen) != len(keys):
            return {"ranking": None, "reason": "directional_graph_not_strongly_connected"}
    if not observations or len(keys) < 2:
        return {"ranking": None, "reason": "no_decisive_observations"}

    def objective(weights):
        levels = np.append(weights, 0.0)
        cost = 0.0
        gradient = np.zeros(len(keys))
        for i, j, wins, losses in observations:
            delta = levels[i] - levels[j]
            mass = wins + losses
            cost += mass*np.logaddexp(0, delta) - wins*delta
            g = mass*expit(delta) - wins
            gradient[i] += g
            gradient[j] -= g
        return cost, gradient[:-1]

    fit = minimize(objective, np.zeros(len(keys)-1), jac=True, method="BFGS", options={"gtol": 1e-9})
    if not fit.success or not np.isfinite(fit.x).all():
        return {"ranking": None, "reason": "optimizer_did_not_converge"}
    levels = np.append(fit.x, 0.0)
    scores = dict(zip(keys, (levels-levels.mean()).tolist(), strict=True))
    return {"ranking": sorted(keys, key=lambda k: (-scores[k], k)), "log_ability": scores,
            "comparison_rows": len(observations), "reason": None}


def baselines(packages, dataset, seed, round_number, collision_cap):
    keys = sorted(packages)
    docs = {k: p["payload"] for k, p in packages.items()}
    seeded = Random(f"{seed}:{round_number}").choice(keys)

    def composite(k, profile):
        return docs[k]["offline"]["trajectory"][dataset]["profiles"][profile]["composite"]

    summaries = {}
    for k, doc in docs.items():
        last = [x["checkpoints"][-1]["outcomes"] for x in doc["micro_rl"] if x["checkpoints"]]
        summaries[k] = {
            "screened_seeds": len(last),
            "collision_rate_worst_seed": max((p["collided"]["rate"] for p in last), default=None),
            "success_rate_mean": sum(p["success"]["rate"] for p in last)/len(last) if last else None,
        }
    feasible = [k for k, v in summaries.items() if v["screened_seeds"] == 2
                and v["collision_rate_worst_seed"] <= collision_cap]
    ordered = sorted(feasible, key=lambda k: (-summaries[k]["success_rate_mean"], summaries[k]["collision_rate_worst_seed"], k))
    outcome = None
    status = "empty_feasible_set"
    if ordered:
        best = summaries[ordered[0]]
        tied = [k for k in ordered if summaries[k] == best]
        status = "all_zero_success" if best["success_rate_mean"] == 0 else "tied" if len(tied) > 1 else "selected"
        if status == "selected":
            outcome = ordered[0]
    return {
        "B0": {"selected": seeded},
        "B1": {"selected": max(keys, key=lambda k: (composite(k, "legacy_effective"), -docs[k]["provenance"]["slot"]))},
        "B2": {"selected": max(keys, key=lambda k: (composite(k, "v2"), -docs[k]["provenance"]["slot"]))},
        "B3": {"selected": outcome, "status": status, "feasible": ordered, "summaries": summaries},
    }
