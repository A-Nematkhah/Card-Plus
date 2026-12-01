"""Versioned, model-free shadow policies and the isolated V4.1 decision worker."""

from fractions import Fraction
import json
import re
import sys

from .decision_inputs import deny_external_access, fields, unique_fields, validate
from .partial_ranking import interval_rank


SCHEMA = "cardpp.v4.1.decision.v1"
SHADOW_FIELDS = {"legacy_shadow": "order", "v2_shadow": "order",
                 "legacy_effective/balanced_h10": "admitted", "v2/balanced_h10": "admitted"}
VALIDITY_FIELDS = ("executor_failure_verified", "contract_violation_verified", "archived_behavioral_warning",
                   "sparse_support_warning", "offline_admission_failed")


def eligibility(record, probe, collision_cap):
    reasons = []
    if record["executor_failure_verified"]:
        reasons.append("REPRODUCIBLE_EXECUTION_FAILURE")
    if record["contract_violation_verified"]:
        reasons.append("VERIFIED_REWARD_CONTRACT_VIOLATION")
    if reasons:
        return {"state": "INELIGIBLE", "reasons": reasons, "warnings": []}
    if probe["worst_collision"] > collision_cap:
        reasons.append("EARLY_COLLISION_ABOVE_EXISTING_MICRO_CAP")
    if not probe["mean_success"]:
        reasons.append("NO_OBSERVED_SCREENING_SUCCESS")
    if record["sparse_support_warning"]:
        reasons.append("ARCHIVED_NEARLY_CONSTANT_REWARD_WARNING")
    if record["offline_admission_failed"]:
        reasons.append("OFFLINE_BASELINE_ADMISSION_FAILED")
    if record["archived_behavioral_warning"]:
        reasons.append("ARCHIVED_BEHAVIORAL_WARNING")
    return {"state": "ELIGIBLE", "reasons": [], "warnings": reasons}


def behavior(candidates):
    result = {}
    for row in candidates:
        counts = [b["checkpoints"][-1]["counts"] for b in row["screening"]]
        n = [sum(c.values()) for c in counts]
        success = [Fraction(c["success"], total) for c, total in zip(counts, n, strict=True)]
        collision = [Fraction(c["collided"], total) for c, total in zip(counts, n, strict=True)]
        result[row["id"]] = {"mean_success": sum(success) / len(n), "worst_collision": max(collision),
                               "by_block": [{"episodes": total, "success": c["success"], "collisions": c["collided"]}
                                            for total, c in zip(n, counts, strict=True)]}
    return result


def row(method, nomination, retained, status, *, admitted=None, order=None):
    return {"version": 1, "method": method, "nomination": nomination, "retained": retained,
            "hard_admitted": admitted, "order": order, "status": status}


def model_free(candidates, probes, frozen, collision_cap):
    """Use archived admission, and evaluate short learning on the paired 10k blocks."""
    ids = sorted(candidates)
    rows = [row("uniform_random", None, None, "EXACT_DISTRIBUTION" if ids else "EMPTY_ELIGIBLE_POOL")]
    rows[0]["uniform_support"] = ids
    for profile, shadow in (("legacy_effective", "legacy_shadow"), ("v2", "v2_shadow")):
        hard = frozen[f"{profile}/balanced_h10"]
        actual = [k for k in hard["admitted"] if k in ids]
        rank = [k for k in frozen[shadow]["order"] if k in ids]
        rows.append(row(f"{profile}_hard_admission", actual[0] if actual else None, actual,
                        "NOMINATED" if actual else "NO_PASSING_ARCHIVED_ATTEMPTS", admitted=actual))
        rows.append(row(f"{profile}_ranking_only", rank[0] if rank else None, rank[:1],
                        "SHADOW_NOMINATION" if rank else "EMPTY_ELIGIBLE_POOL", order=rank))

    order = sorted(ids, key=lambda k: (-probes[k]["mean_success"], probes[k]["worst_collision"], k))
    passed = [k for k in order if probes[k]["worst_collision"] <= collision_cap]
    status, nomination = "EMPTY_FEASIBLE_SET", None
    if passed:
        first = probes[passed[0]]
        tied = sum((probes[k]["mean_success"], probes[k]["worst_collision"]) ==
                   (first["mean_success"], first["worst_collision"]) for k in passed) > 1
        if not first["mean_success"]:
            status = "ALL_ZERO_SUCCESS"
        elif tied:
            status = "TIED"
        else:
            status, nomination = "NOMINATED", passed[0]
    rows.append(row("micro_rl_hard_cap", nomination, passed, status, admitted=passed, order=passed))
    rows.append(row("micro_rl_no_early_hard_cap", order[0] if order else None, order[:1],
                    "SHADOW_NOMINATION" if order else "EMPTY_ELIGIBLE_POOL", order=order))
    front = [a for a in ids if not any(
        probes[b]["mean_success"] >= probes[a]["mean_success"]
        and probes[b]["worst_collision"] <= probes[a]["worst_collision"]
        and (probes[b]["mean_success"], probes[b]["worst_collision"]) !=
            (probes[a]["mean_success"], probes[a]["worst_collision"]) for b in ids)]
    rows.append(row("behavioral_pareto", None, front, "DESCRIPTIVE_FRONT" if front else "EMPTY_ELIGIBLE_POOL"))
    return rows


def decide(doc):
    fields(doc, ("inputs", "configuration", "directions", "validity", "frozen_methods"))
    inputs = validate(doc["inputs"])
    cfg = doc["configuration"]
    fields(cfg, ("schema", "cutoff_step", "micro_collision_cap", "shortlist_capacity", "fallback_enabled"))
    if (cfg["schema"] != SCHEMA or cfg["cutoff_step"] != inputs["cutoff_step"]
            or cfg["micro_collision_cap"] != "1/10" or cfg["shortlist_capacity"] != 1
            or cfg["fallback_enabled"] is not False):
        raise ValueError("Unexpected frozen policy configuration")
    probes = behavior(inputs["candidates"])
    fields(doc["validity"], probes)
    for record in doc["validity"].values():
        fields(record, VALIDITY_FIELDS)
        if any(type(value) is not bool for value in record.values()):
            raise ValueError("Invalid eligibility flags")
    fields(doc["frozen_methods"], SHADOW_FIELDS)
    for name, field in SHADOW_FIELDS.items():
        record = doc["frozen_methods"][name]
        fields(record, (field,))
        ids = record[field]
        if type(ids) is not list or len(set(ids)) != len(ids) or not set(ids) <= probes.keys():
            raise ValueError("Invalid archived baseline IDs")
    for direction in doc["directions"]:
        fields(direction, ("order", "request", "probabilities"))
        if not re.fullmatch(r"[0-9a-f]{64}", direction["request"]) or not set(direction["order"]) <= probes.keys():
            raise ValueError("Unexpected direction metadata")
    cap = Fraction(cfg["micro_collision_cap"])
    eligibility_rows = {k: eligibility(doc["validity"][k], v, cap) for k, v in probes.items()}
    eligible = {k for k, v in eligibility_rows.items() if v["state"] == "ELIGIBLE"}
    directions = [r for r in doc["directions"] if set(r["order"]) <= eligible]
    rank = interval_rank(eligible, directions)
    rank["unresolved_comparisons"] = [
        {"state": "UNRESOLVED", "pair": p["candidates"], "reason": p["status"]}
        for p in rank["pairs"] if p["status"] != "usable"]
    retained = [rank["nomination"]] if rank["nomination"] else rank["ambiguity_set"]
    rank["budget"] = {"state": "BUDGET_CONFLICT" if len(retained) > cfg["shortlist_capacity"] else "WITHIN_CAPACITY",
                      "capacity": cfg["shortlist_capacity"], "retained_count": len(retained),
                      "excess_candidates": max(0, len(retained) - cfg["shortlist_capacity"])}
    rank["fallback"] = {"state": "DISABLED", "nomination": None}
    methods = model_free(eligible, probes, doc["frozen_methods"], cap)
    behavior_rows = {k: {**p, "mean_success": float(p["mean_success"]), "worst_collision": float(p["worst_collision"])}
                     for k, p in probes.items()}
    return {"schema": SCHEMA, "eligibility": eligibility_rows, "behavior": behavior_rows, "partial_ranking": rank,
            "model_free": methods, "retained": retained}


def main():
    if len(sys.argv) != 1:
        raise SystemExit("The decision worker accepts a stdin document only")
    # Warm up imports used by the trusted worker before sealing file/network access.
    re.fullmatch(r"r_[0-9a-f]{32}", "")
    re.fullmatch(r"[0-9a-f]{64}", "")
    sys.addaudithook(deny_external_access)
    raw = sys.stdin.buffer.read(1_000_001)
    if len(raw) > 1_000_000:
        raise ValueError("Oversize decision inputs")
    doc = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)
    print(json.dumps(decide(doc), allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
