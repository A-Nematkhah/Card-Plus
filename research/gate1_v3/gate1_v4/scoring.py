"""Join sealed nominations and retrospective labels in a local scoring process."""

import argparse
from collections import Counter
import csv
from fractions import Fraction
from itertools import combinations
from pathlib import Path

from card_plus.dataset.scenario_isolation import canonical_digest
from research.gate1_v3.jev_hybrid.comparative import endpoint_comparison
from research.gate1_v3.offline_benchmark.registry import read, write


LABEL_SCHEMA = "cardpp.evaluation_labels.v1"
PREDICTION_SCHEMA = "cardpp.frozen_predictions.v1"


def reconstruct_endpoint(cases):
    if (len(cases) != 100 or len({r["effective_seed"] for r in cases}) != 100
            or len({r["observation_sha256"] for r in cases}) != 100):
        raise ValueError("Incomplete or duplicated development endpoint")
    counts = Counter(row["outcome"] for row in cases)
    if not counts.keys() <= {"success", "collided", "timeout"}:
        raise ValueError("Unexpected endpoint outcome")
    if any((r["outcome"] == "success") != (r["arrival_seconds"] is not None)
           or r["outcome"] == "success" and r["arrival_seconds"] != r["steps"] * 0.25 for r in cases):
        raise ValueError("Endpoint arrival semantics mismatch")
    return {"success_rate": counts["success"] / 100, "collision_rate": counts["collided"] / 100,
            "timeout_rate": counts["timeout"] / 100, "success_within_20s_rate": sum(
                r["arrival_seconds"] is not None and r["arrival_seconds"] <= 20 for r in cases) / 100}


def roster(cases):
    return [(r["effective_seed"], r["observation_sha256"]) for r in cases]


def score(prediction, labels):
    if prediction.get("schema") != PREDICTION_SCHEMA or labels.get("schema") != LABEL_SCHEMA:
        raise ValueError("Incompatible prediction or label schema")
    if (prediction["cohort"] != labels["cohort"] or prediction["cohort"] != "cardpp_650k_development_v1"
            or labels["role"] != "retrospective_development" or labels["step"] != 650000
            or labels["learner_seeds"] != [22000000] or labels["collision_cap"] != 0.1):
        raise ValueError("Incompatible evaluation protocol")
    cases = {row["id"]: row for row in labels["candidates"]}
    if len(cases) != len(labels["candidates"]) or len(set(prediction["ids"])) != 3 or set(cases) != set(prediction["ids"]):
        raise ValueError("Incomplete or duplicate opaque-ID join")
    endpoints = {key: reconstruct_endpoint(row["cases"]) for key, row in cases.items()}
    for key, row in cases.items():
        if endpoints[key] != row["metrics"] or canonical_digest(roster(row["cases"])) != labels["ordered_roster_sha256"]:
            raise ValueError("Label metrics or ordered roster changed")
    methods = prediction["methods"]
    if any((row["selected"] is not None and row["selected"] not in cases)
           or not set(row["order"]) <= cases.keys() or len(set(row["order"])) != len(row["order"])
           for row in methods.values()):
        raise ValueError("Prediction nominates a foreign or duplicate candidate")
    result = endpoint_comparison(methods, {k: {"endpoint": v} for k, v in endpoints.items()}, labels["collision_cap"])
    ranks = result["feasible_endpoint_ranks"]
    if ranks != {k: row["feasible_rank"] for k, row in cases.items()}:
        raise ValueError("Frozen safety-constrained ranks do not reproduce")
    feasible = {k for k, rank in ranks.items() if rank is not None}
    n = len(endpoints)
    success = {k: Fraction(str(r["success_rate"])) for k, r in endpoints.items()}
    collision = {k: Fraction(str(r["collision_rate"])) for k, r in endpoints.items()}
    expected = {"success": sum(success.values()) / n, "collision": sum(collision.values()) / n,
                "observed_feasible_pick_probability": Fraction(len(feasible), n),
                "conditional_feasible_regret_pp": (max(success[k] for k in feasible)
                   - sum(success[k] for k in feasible) / len(feasible)) * 100 if feasible else None}
    contrasts = []
    for a, b in combinations(prediction["ids"], 2):
        for name, pred in (("success", lambda r: r["outcome"] == "success"),
                           ("collision", lambda r: r["outcome"] == "collided"),
                           ("success_by_20s", lambda r: r["arrival_seconds"] is not None and r["arrival_seconds"] <= 20)):
            counts = Counter((pred(left), pred(right)) for left, right in zip(cases[a]["cases"], cases[b]["cases"], strict=True))
            contrasts.append({"pair": [a, b], "metric": name, "both": counts[True, True], "left_only": counts[True, False],
                              "right_only": counts[False, True], "neither": counts[False, False],
                              "difference_pp": counts[True, False] - counts[False, True]})
    rows = []
    for method, row in result["methods"].items():
        regret = row["success_regret"]
        selected = row["selected"]
        admitted = methods[method].get("admitted")
        rows.append({"method": method, "scope": methods[method]["scope"], "status": methods[method]["status"],
                     "order": " ".join(row["order"]), "selected": selected,
                     "observed_success": row["selected_endpoint_success"], "observed_collision": row["selected_endpoint_collision"],
                     "observed_feasible": row["selected_endpoint_feasible"], "regret_pp": None if regret is None else regret * 100,
                     "hard_filter_feasible_false_rejection": (
                         len(feasible - set(admitted)) / len(feasible) if feasible and admitted is not None else None),
                     "decision_coverage": int(selected is not None),
                     "undefined_reason": ("abstention_or_no_nomination" if selected is None else
                                          "no_feasible_oracle" if not feasible else "infeasible_nomination"
                                          if regret is None else None)})
    rows.append({"method": "uniform_random_expectation", "scope": "uniform_over_three_v3_candidates",
                 "status": "expectation", "observed_success": float(expected["success"]),
                 "observed_collision": float(expected["collision"]),
                 "observed_feasible": float(expected["observed_feasible_pick_probability"]),
                 "regret_pp": float(expected["conditional_feasible_regret_pp"]) if feasible else None,
                 "decision_coverage": 1})
    return {"schema_version": 1, "cohort": labels["cohort"], "labels_manifest_sha256": canonical_digest(labels),
            "score_rows": rows, "paired_case_counts": contrasts,
            "uniform_random": {k: {"exact_fraction": str(v), "value": float(v)} if v is not None else None
                               for k, v in expected.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--products", type=Path, required=True)
    root = parser.parse_args().products
    json_path, csv_path = root / "scoring_replay.json", root / "baseline_replay.csv"
    if json_path.exists() or csv_path.exists():
        parser.error("Use fresh scoring output paths")
    result = score(read(root / "frozen_predictions.json"), read(root / "evaluation_labels.json"))
    write(json_path, result)
    with csv_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, result["score_rows"][0].keys())
        writer.writeheader()
        writer.writerows(result["score_rows"])


if __name__ == "__main__":
    main()
