"""Freeze V4.1 decisions before a separate process opens endpoint labels."""

import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter, process_time

from card_plus.dataset.provenance import file_sha256
from card_plus.dataset.scenario_isolation import canonical_digest
from research.gate1_v3.offline_benchmark.registry import read, write

from . import partial_ranking, policy_v41, replay, scoring
from .archive import RESEARCH, check


HERE = Path(__file__).resolve().parent
V40 = RESEARCH / "gate1_v4/reports/v4_0"
CONFIG = HERE / "reports/v4_1/policy_configuration.json"
ACCEPTED_MANIFEST = "50b14c4cae31ec7803f42b5b934b4b849209aa51ce1d40dfcd3f47f74883c362"
PHASE0_DECISION_FILES = ("decision.json", "products/cohort_manifest.json", "products/decision_inputs.json",
                         "products/frozen_predictions.json", "products/clef_replay.json", "products/hard_admission.json")


def verified_v40(*, decision_only):
    manifest = V40 / "manifest.sha256"
    check(file_sha256(manifest) == ACCEPTED_MANIFEST, "V4.0 acceptance manifest drift")
    digests = {Path(path): digest for digest, path in
               (line.split("  ", 1) for line in manifest.read_text().splitlines())}
    files = [V40 / name for name in PHASE0_DECISION_FILES] if decision_only else list(digests)
    for name in files:
        check(file_sha256(name) == digests[name], f"V4.0 fingerprint mismatch: {name}")
    accepted = read(V40 / "decision.json")
    check(accepted["status"] == "GO" and accepted["next_phase"] == "V4.1" and not accepted["stage_A_released"],
          "V4.0 acceptance or Stage A status drift")
    return len(files)


def decision_document(cfg):
    packages, legacy_cfg, plan, ranking = replay.load_gate1()
    old = replay.clef_replay(packages, legacy_cfg, plan, ranking)
    check(old == read(V40 / "products/clef_replay.json"), "Archived V3 decision changed")
    cohort = read(V40 / "products/cohort_manifest.json")["current_650k"]
    inputs = read(V40 / "products/decision_inputs.json")
    frozen = read(V40 / "products/frozen_predictions.json")
    check(canonical_digest(inputs) == cohort["decision_inputs_sha256"] and
          canonical_digest(frozen) == cohort["frozen_predictions_sha256"], "V4.0 decision products changed")
    ids = cohort["identity_crosswalk_audit_only"]
    check(set(ids.values()) == {r["id"] for r in inputs["candidates"]} == set(frozen["ids"]), "Mismatched opaque IDs")
    check(cfg["micro_collision_cap"] == str(Fraction(str(legacy_cfg["hybrid"]["micro_collision_cap"])))
          and cfg["shortlist_capacity"] == legacy_cfg["hybrid"]["profile"]["finalists"],
          "V4.1 reference budget or safety threshold diverged from V3")
    validity = {}
    for k, package in packages.items():
        payload = package["payload"]
        state = payload["validity"]
        check(not state["defects"] and state["status"].startswith("eligible"), "Unverified candidate eligibility")
        offline = payload["offline"]
        validity[ids[k]] = {"executor_failure_verified": False, "contract_violation_verified": False,
                            "archived_behavioral_warning": bool(state["warnings"]),
                            "sparse_support_warning": any(
                                offline["research_signals"][dataset]["nearly_constant"] for dataset in replay.DATASETS),
                            "offline_admission_failed": any(
                                not p["keep"] for row in offline["trajectory"].values() for p in row["profiles"].values())}
    hard = read(V40 / "products/hard_admission.json")["profiles_and_datasets"]
    for entry in hard:
        comparison = frozen["methods"][f"{entry['profile']}/{replay.DATASETS[entry['dataset']]}"]
        accepted = {ids[a["candidate"]] for a in entry["attempts"] if a["keep"]}
        check(set(comparison["admitted"]) == accepted, "Historical hard-gate replay disagrees")
    directions = [{"order": [ids[k] for k in order["order"]], "request": order["request"],
                   "probabilities": order["probabilities"]["overall_v1"]}
                  for pair in old["pairs"] for order in pair["orders"]]
    references = {
        "v3_direct": policy_v41.row("v3_direct", ids.get(old["nomination"]), None, "ABSTAINED"),
        "v3_seeded_fallback": policy_v41.row("v3_seeded_fallback", ids[old["fallback_nomination"]],
                                                         [ids[old["fallback_nomination"]]], "FALLBACK_NOMINATED"),
        "v3_fixed_random_draw": policy_v41.row("v3_fixed_random_draw", frozen["methods"]["fixed_random_draw"]["selected"],
                                   [frozen["methods"]["fixed_random_draw"]["selected"]], "FROZEN_DRAW"),
    }
    settings = {k: cfg[k] for k in ("schema", "cutoff_step", "micro_collision_cap", "shortlist_capacity", "fallback_enabled")}
    return {"inputs": inputs, "configuration": settings, "directions": directions, "validity": validity,
            "frozen_methods": {k: {field: frozen["methods"][k][field]}
                               for k, field in policy_v41.SHADOW_FIELDS.items()}}, old, ids, references


def table(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: json.dumps(v, separators=(",", ":")) if isinstance(v, (list, dict)) else v
                          for k, v in row.items()} for row in rows)


def prepare(out):
    started, cpu = perf_counter(), process_time()
    check(not out.exists(), "Use a fresh Phase V4.1 output directory")
    count = verified_v40(decision_only=True)
    stage_path = RESEARCH / "prospective_step9_1/evidence.v1/freeze.v1.json"
    stage = read(stage_path)
    check(stage["decision"] == "blocked_stage_A_candidate_intake" and not stage["execution_authorized"], "Stage A drift")
    cfg = read(CONFIG)
    check(cfg["dominance_tolerance"] == cfg["direction_reversal_product_tolerance"] == partial_ranking.DOMINANCE_TOLERANCE
          and cfg["probability_sum_tolerance"] == partial_ranking.PROBABILITY_TOLERANCE, "Frozen tolerance mismatch")
    doc, old, ids, references = decision_document(cfg)
    process = subprocess.run([sys.executable, "-m", policy_v41.__name__], check=True, stdout=subprocess.PIPE,
                             input=json.dumps(doc, allow_nan=False).encode())
    result = json.loads(process.stdout)
    rank = result["partial_ranking"]
    for cid, archived in old["judge_ranking"]["rows"].items():
        current = rank["intervals"][ids[cid]]
        check(all(abs(current[k] - v) <= partial_ranking.DOMINANCE_TOLERANCE for k, v in
                  zip(("lower", "upper"), archived["conditional_score_range"], strict=True))
              and current["coverage"] == archived["comparison_coverage"], "Interval replay drift")
    check(rank["nomination"] is None and not rank["certified_dominance"] and set(rank["ambiguity_set"]) == set(ids.values()),
          "Archived ambiguity or abstention changed")
    check(result["model_free"][5]["nomination"] == old["baselines"]["B3"]["selected"], "Micro-RL baseline drift")
    result.update({"original_v3": {"judge_ranking_exact": old["judge_ranking"], "display_order_only": True,
                                  "fallback": references["v3_seeded_fallback"], "references": list(references.values())},
                   "archive_identity_crosswalk_audit_only": ids})
    out.mkdir(parents=True, exist_ok=False)
    path = out / "partial_ranking_replay.json"
    write(path, result)
    table(out / "model_free_baselines.csv", result["model_free"])
    freeze = {"schema_version": 1, "policy_configuration_sha256": file_sha256(CONFIG),
              "decision_inputs_sha256": canonical_digest(doc), "decision_artifact_sha256": file_sha256(path),
              "model_free_csv_sha256": file_sha256(out / "model_free_baselines.csv"),
              "v40_manifest_sha256": ACCEPTED_MANIFEST, "v40_decision_artifact_checks": count,
              "stage_A_freeze_sha256": file_sha256(stage_path), "labels_loaded": False,
              "source_sha256": {p.name: file_sha256(p) for p in (HERE / "partial_ranking.py", HERE / "policy_v41.py",
                                                                             HERE / "replay_v41.py", HERE / "decision_inputs.py")}}
    write(out / "policy_freeze.json", freeze)
    write(out / "prepare_cost.json", {"wall_seconds": perf_counter() - started, "cpu_seconds": process_time() - cpu})


def outcome_metrics(method, endpoints, feasible, nominal_cost):
    picked, retained = method["nomination"], method["retained"]
    support = method.get("uniform_support")
    hard = method["hard_admitted"]
    oracle = max((endpoints[k]["success_rate"] for k in feasible), default=None)
    picks = support if support is not None else ([picked] if picked else [])
    good_picks = [k for k in picks if k in feasible]
    if support:
        n_retained, recall = 1, float(Fraction(len(good_picks), len(support) * len(feasible))) if feasible else None
    else:
        n_retained = None if retained is None else len(retained)
        recall = None if retained is None or not feasible else len(feasible.intersection(retained)) / len(feasible)
    def average(key):
        return float(sum(Fraction(str(endpoints[k][key])) for k in picks) / len(picks)) if picks else None

    def exact_regret():
        values = [Fraction(str(endpoints[k]["success_rate"])) for k in good_picks]
        return float((Fraction(str(oracle)) - sum(values) / len(values)) * 100) if values else None

    return {"method": method["method"], "status": method["status"], "nomination": picked,
            "nomination_coverage": int(bool(picks)), "abstained": not picks, "retained_candidate_count": n_retained,
            "ambiguity_set_size": method.get("ambiguity_set_size"),
            "feasible_retention_recall": recall, "feasible_omission": None if recall is None else 1 - recall,
            "hard_filter_false_rejection": None if hard is None or not feasible else len(feasible - set(hard)) / len(feasible),
            "observed_success": average("success_rate"), "observed_collision": average("collision_rate"),
            "feasible_pick_probability": len(good_picks)/len(picks) if picks else None,
            "conditional_feasible_regret_pp": exact_regret(),
            "decision_complete": bool(picks), "decision_basis": "exact_expectation" if support is not None else "archived_or_replayed",
            "unresolved_next_milestone_steps": (n_retained * nominal_cost
                if not picks and n_retained else 0 if n_retained is not None else None)}


def evaluate(out):
    started, cpu = perf_counter(), process_time()
    path = out / "v3_vs_v4_comparison.csv"
    check(not path.exists(), "Scoring output already exists")
    freeze = read(out / "policy_freeze.json")
    check(freeze["labels_loaded"] is False and freeze["v40_manifest_sha256"] == ACCEPTED_MANIFEST
          and freeze["policy_configuration_sha256"] == file_sha256(CONFIG)
          and freeze["decision_artifact_sha256"] == file_sha256(out / "partial_ranking_replay.json")
          and freeze["model_free_csv_sha256"] == file_sha256(out / "model_free_baselines.csv"),
          "Frozen policy or decision outputs changed")
    check(all(file_sha256(HERE / name) == digest for name, digest in freeze["source_sha256"].items()), "Policy source drift")
    count = verified_v40(decision_only=False)
    archived = read(out / "partial_ranking_replay.json")
    cohort = read(V40 / "products/cohort_manifest.json")["current_650k"]
    labels = read(V40 / "products/evaluation_labels.json")
    check(canonical_digest(labels) == cohort["evaluation_labels_sha256"], "V4.0 endpoint label checksum changed")
    legacy_score = scoring.score(read(V40 / "products/frozen_predictions.json"), labels)
    endpoints = {r["id"]: r["metrics"] for r in labels["candidates"]}
    feasible = {r["id"] for r in labels["candidates"] if r["feasible_rank"] is not None}
    rank = archived["partial_ranking"]
    method = policy_v41.row("v4_1_interval", rank["nomination"], archived["retained"], rank["status"])
    method["ambiguity_set_size"] = len(rank["ambiguity_set"])
    methods = [*archived["original_v3"]["references"], method, *archived["model_free"]]
    cfg = read(CONFIG)
    cost = cfg["unresolved_cost_reference"]
    nominal_cost = (cost["next_archived_milestone"] - cfg["cutoff_step"]) * cost["learner_seeds_per_candidate"]
    rows = [outcome_metrics(m, endpoints, feasible, nominal_cost) for m in methods]
    uniform = next(r for r in rows if r["method"] == "uniform_random")
    for key, field in (("success", "observed_success"), ("collision", "observed_collision"),
                       ("observed_feasible_pick_probability", "feasible_pick_probability"),
                       ("conditional_feasible_regret_pp", "conditional_feasible_regret_pp")):
        check(uniform[field] == legacy_score["uniform_random"][key]["value"], "Uniform expectation drift")
    table(path, rows)
    write(out / "score_cost.json", {"wall_seconds": perf_counter() - started, "cpu_seconds": process_time() - cpu,
                                  "v40_fingerprints_verified": count, "scored_separately": True,
                                  "case_count": sum(len(r["cases"]) for r in labels["candidates"])})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "score"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    (prepare if args.command == "prepare" else evaluate)(args.out)


if __name__ == "__main__":
    main()
