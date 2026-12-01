"""Audit the 650k development archive and publish immutable V4.0 replay products."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter, process_time
from types import SimpleNamespace

from card_plus.dataset.candidate_loop import pick_best_accepted
from card_plus.dataset.gate import DatasetGateConfig, run_dataset_gate
from card_plus.dataset.provenance import file_sha256
from card_plus.dataset.scenario_isolation import canonical_digest
from research.gate1_v3.jev_hybrid.clef import decode
from research.gate1_v3.jev_hybrid.comparative import endpoint_comparison, freeze_predictions
from research.gate1_v3.jev_hybrid.evidence import model_code
from research.gate1_v3.jev_hybrid.pipeline import candidate_path
from research.gate1_v3.jev_hybrid.provider import Judge, OPTIONS
from research.gate1_v3.jev_hybrid.ranking import baselines, rank_pairs, round_robin
from research.gate1_v3.offline_benchmark.benchmark import implementation_fingerprint
from research.gate1_v3.offline_benchmark.metrics import cohort_trials
from research.gate1_v3.offline_benchmark.registry import DEFAULT_REGISTRY, ast_hash, read, write
from research.gate1_v3.phase0_audit import text_digest

from . import decision_inputs, scoring
from .archive import RESEARCH, REVIEW, RUN, archive_audit, check


LEGACY_PROTOCOL = "1c8b91bd98a605535e472f7c1dace68e9c5f9dae290bc70dc044f0045e9fd967"
GATE = RUN / "gate1_v3/0"
METHOD_COHORT = "cardpp_650k_development_v1"
DATASETS = dict(zip(("crowdnav_h10_v1", "crowdnav_ds_h10_balanced"), decision_inputs.DATASETS, strict=True))


class CacheOnly:
    name = "cloudflare"
    model = "clef"

    @staticmethod
    def decode(raw, batch):
        return decode(raw, batch, "clef")

    @staticmethod
    def send(*_args):
        raise RuntimeError("Transport is forbidden during V4.0 replay")


def load_gate1():
    cfg = read(RUN / "configuration.json")["gate1_v3"]
    plan = read(RUN / "comparative_plan.v1.json")
    ranking = read(GATE / "ranking.v1.json")
    check(cfg["role"] == "development" and not cfg["hybrid"]["gate2_enabled"], "Invalid comparative run profile")
    packages = {}
    for item in plan["inventory"]:
        winner = item["gate1_v3_decision"]["winner"]
        folder = candidate_path(RUN, 0, winner["slot"], winner["attempt"])
        package = read(folder / "evidence.v1.json")
        payload = package["payload"]
        cid = payload["candidate_id"]
        check(cid not in packages and canonical_digest(payload) == package["sha256"] == item["evidence_sha256"]
              == ranking["evidence_hashes"][cid], "Changed Gate 1 evidence")
        source = (folder / "reward.py").read_text(encoding="utf-8")
        archived = GATE / f"slot_{winner['slot']}_attempt_{winner['attempt']}.json"
        check(source == payload["reward_code"] and text_digest(source) == winner["reward_sha256"]
              == payload["reward_source_sha256"] and file_sha256(archived) == payload["provenance"]["offline_report_sha256"],
              "Candidate reward or offline evidence changed")
        check(model_code(source) == (payload["model_code"], payload["reward_canonical_ast_sha256"]),
              "Candidate compiled projection changed")
        check(all(x["panel"] == "development_screening" for b in payload["micro_rl"] for x in b["checkpoints"]),
              "Unexpected panel in Gate 1 package")
        packages[cid] = package
    check(len(packages) == 3 and freeze_predictions(RUN, cfg, read(RUN / "gate1_rounds.json")) == plan,
          "Frozen comparative plan drift")
    return packages, cfg, plan, ranking


def clef_replay(packages, cfg, plan, ranking):
    archive = read(GATE / "pairwise.v1.json")
    settings = cfg["hybrid"]
    check(archive["schema_version"] == 1 and archive["mode"] == settings["mode"]
          and canonical_digest(archive["pairs"]) == archive["sha256"], "Frozen Clef pair matrix drift")
    root = RUN / "jev_hybrid"
    # A cache miss must abort before any reservation or write path in Judge.
    pairs = round_robin(packages, Judge(root, CacheOnly(), settings), settings["mode"], remaining=lambda: 0)
    check(pairs == archive["pairs"] and len(pairs) == 3 and all(len(p["orders"]) == 2 for p in pairs),
          "Clef cache replay disagrees with the frozen pair matrix")
    check(sum(p["inconsistent_direction"] for p in pairs) == 2, "Unexpected reversal report")
    # The archived usable graph is disconnected. The existing ranker therefore never calls its fit routine.
    rebuilt = rank_pairs(packages, pairs)
    base = baselines(packages, "crowdnav_ds_h10_balanced", cfg["selection_seed"], 0, settings["micro_collision_cap"])
    selected = rebuilt["selected"]
    fallback = base[settings["fallback"]]["selected"] or base["B0"]["selected"]
    check(rebuilt == ranking["judge_ranking"] and base == ranking["baselines"] and selected is None
          and ranking["nominated"] is None and fallback == ranking["active"] and ranking["fell_back"]
          and fallback == plan["predictions"]["clef_hybrid"]["selected"], "Clef decision or fallback drift")
    directional = []
    for p in pairs:
        first, second = p["orders"]
        for q, values in first["probabilities"].items():
            reverse = second["probabilities"][q]
            aligned = {"A": reverse["B"], "B": reverse["A"], **{k: reverse[k] for k in OPTIONS[2:]}}
            directional.append({"pair": [p["first"], p["second"]], "question": q, "forward": values,
                                "reverse_raw": reverse, "reverse_aligned": aligned,
                                "mean": {k: (values[k] + aligned[k]) / 2 for k in OPTIONS},
                                "total_variation": sum(abs(values[k] - aligned[k]) for k in OPTIONS) / 2})
    return {"schema_version": 1, "cache_requests": 6, "outbound_requests": 0, "pairs": pairs,
            "question_alignment": directional, "judge_ranking": rebuilt, "baselines": base,
            "nomination": selected, "fallback_method": "B0_after_empty_B3", "fallback_nomination": fallback,
            "description": "Lower-bound display order. Zero comparison coverage is unresolved, not poor quality."}


def hard_admission(packages, plan):
    checked = []
    cid_by_attempt = {(p["payload"]["provenance"]["slot"], p["payload"]["provenance"]["attempt"]): k
                      for k, p in packages.items()}
    files = sorted(GATE.glob("attempt_*_*.json"))
    check(len(files) == 4 and set(cid_by_attempt) == {(0, 1), (1, 0), (2, 0)}, "Incomplete attempt lineage")
    outcomes = {}
    for dataset in DATASETS:
        for profile in decision_inputs.PROFILES:
            passed, results = [], []
            for attempt_path in files:
                slot, attempt = map(int, attempt_path.stem.split("_")[1:])
                archived = read(GATE / f"slot_{slot}_attempt_{attempt}.json")
                code = read(attempt_path)["source"]
                check(text_digest(code) == archived["reward_sha256"], "Archived generated source changed")
                gate = run_dataset_gate(DatasetGateConfig(use_dataset_rescore=True,
                                        dataset_path=f"results/datasets/{dataset}", dataset_mode="gate",
                                        dataset_weight_profile=profile), reward_code=code)
                cid = cid_by_attempt.get((slot, attempt))
                if cid:
                    ref = archived["trajectory"][dataset]["profiles"][profile]
                    check(gate.keep == ref["keep"] and gate.reasons == ref["reasons"]
                          and abs(gate.composite - ref["composite"]) <= 1e-12, "Operational gate replay drift")
                if gate.keep and not any(r.slot == slot for r in passed):
                    passed.append(SimpleNamespace(slot=slot, attempt=attempt, composite=gate.composite, gate=gate, cid=cid))
                row = {"candidate": cid, "slot": slot, "attempt": attempt, "keep": gate.keep,
                       "skip_rl": gate.skip_rl, "score": gate.composite, "reasons": gate.reasons,
                       "archived_v3_status": archived["status"]}
                results.append(row)
            ranked = sorted(passed, key=lambda r: (-r.composite, r.slot, r.attempt))
            winner = ranked[0].cid if ranked else None
            bonus_winner = pick_best_accepted(passed).cid if passed else None
            check(not passed, "Hard admission is no longer empty for this frozen replay")
            key = f"{profile}/{DATASETS[dataset]}"
            outcomes[key] = {"selected": winner, "order": [r.cid for r in ranked], "admitted": [r.cid for r in ranked],
                             "status": "no_passing_archived_attempts", "scope": "operational_gate_on_archived_v3_attempts"}
            checked.append({"profile": profile, "dataset": dataset, "attempts": results,
                            "hard_gate_nomination": winner, "learnability_bonus_nomination": bonus_winner})
    for profile in decision_inputs.PROFILES:
        expected = sorted(packages, key=lambda k: (
            -packages[k]["payload"]["offline"]["trajectory"]["crowdnav_ds_h10_balanced"]["profiles"][profile]["composite"],
            packages[k]["payload"]["provenance"]["slot"], packages[k]["payload"]["provenance"]["attempt"],
        ))
        check(expected == plan["predictions"][profile]["order"], "Frozen composite shadow order drift")
    return outcomes, {"profiles_and_datasets": checked,
                      "adaptive_pipeline": "Unobserved after first differing rejection; archived feedback was V3-specific.",
                      "fallback": "Gate mode has no soft acceptance on an exhausted slot. Warn mode is a different protocol."}


def historical(path, packages):
    report, registry, original = read(path), read(DEFAULT_REGISTRY), read(RESEARCH / "baseline_metrics.json")
    rewards = registry["rewards"]
    groups = cohort_trials(registry, LEGACY_PROTOCOL, {r["reward_id"] for r in rewards})
    check(report["role"] == "development" and report["protocol_id"] == LEGACY_PROTOCOL
          and report["protocol"] == registry["protocols"][LEGACY_PROTOCOL]
          and report["registry_sha256"] == file_sha256(DEFAULT_REGISTRY)
          and report["executor_sha256"] == implementation_fingerprint() and len(groups) == len(rewards) == 30
          and len(registry["trials"]) == sum(map(len, groups.values())) == 60 and all(len(g) == 2 for g in groups.values()),
          "Historical replay provenance or trial count drift")
    check(all(r["partition"] == "development" for r in rewards)
          and set(report["views"]) == set(original["views"]) and len(original["views"]) == 5,
          "Historical split or views drift")
    for view, doc in report["views"].items():
        check(all(doc[k] == original["views"][view][k] for k in ("episodes", "episode_paths", "transitions", "outcomes")),
              f"Historical view changed: {view}")
        for row in original["rewards"]:
            for profile in decision_inputs.PROFILES:
                got = doc["gate_scores"][profile][row["code_hash"]]
                expected = row["views"][view]["profiles"][profile]
                check(got["details"] == expected and got["keep"] == expected["keep"]
                      and got["score"] == expected["composite"], "Historical profile drift")
        check(all(doc["statistics"][p][k]["selection_status"] == "empty_feasible_oracle"
                  for p in decision_inputs.PROFILES for k in ("llm", "control")), "Unexpected historical feasibility")
    archived_asts = {ast_hash(r["source"]) for r in rewards}
    new_sources = {p["payload"]["reward_code"] for p in packages.values()}
    new_asts = {ast_hash(source) for source in new_sources}
    check(all(ast_hash(r["source"]) == r["canonical_ast_sha256"] for r in rewards) and len(new_asts) == 3
          and archived_asts.isdisjoint(new_asts) and new_sources.isdisjoint(r["source"] for r in rewards),
          "Unexpected historical source or common AST alias")
    return {"protocol": LEGACY_PROTOCOL, "role": "retrospective_development", "reward_count": 30, "trial_count": 60,
            "views": list(report["views"]), "exact_profile_rows": 300, "source_sha256": file_sha256(path),
            "reference_registry_sha256": report["registry_sha256"], "feasible_oracle": None, "micro_rl": None,
            "reward_family_review": "650k candidates share one generation round. Distinct ASTs do not establish independence.",
            "cost": report["cost"]}


def decision_products(packages, plan, hard, clef):
    ids = {k: "r_" + canonical_digest([METHOD_COHORT, v["sha256"]])[:32] for k, v in packages.items()}
    rows = []
    for cid, pack in packages.items():
        doc = pack["payload"]
        offline = {alias: {p: {key: doc["offline"]["trajectory"][name]["profiles"][p][key]
                               for key in ("keep", "composite")} for p in decision_inputs.PROFILES}
                   for name, alias in DATASETS.items()}
        screening = [{"block": i, "checkpoints": [
            {"step": v["steps"], "counts": {k: v["outcomes"][k]["count"] for k in decision_inputs.OUTCOMES},
             "optimizer_updates": v["gradient_updates"]} for v in trial["checkpoints"]]}
            for i, trial in enumerate(doc["micro_rl"], 1)]
        rows.append({"id": ids[cid], "reward_code": doc["reward_code"], "offline": offline, "screening": screening})
    product = {"schema": decision_inputs.SCHEMA, "cutoff_step": 10000, "candidates": sorted(rows, key=lambda v: v["id"])}
    passed = subprocess.run([sys.executable, "-m", decision_inputs.__name__], check=True,
                            input=json.dumps(product, allow_nan=False).encode(), stdout=subprocess.PIPE)
    check(json.loads(passed.stdout) == product, "Decision worker changed the published inputs")
    frozen = plan["predictions"]
    def method(order, selected, scope, status):
        return {"order": order, "selected": selected, "scope": scope, "status": status}

    methods = {
        "legacy_shadow": method(frozen["legacy_effective"]["order"], frozen["legacy_effective"]["selected"], "v3_eligible_pool", "shadow"),
        "v2_shadow": method(frozen["v2"]["order"], frozen["v2"]["selected"], "v3_eligible_pool", "shadow"),
        "clef_descriptive": method(clef["judge_ranking"]["order"], None, "lower_bound_display_only", "no_nomination"),
        "clef_direct": method([], clef["nomination"], "cached_judge_only", "abstained"),
        "seeded_fallback": method([], clef["fallback_nomination"], "B0_after_empty_B3", "nominated"),
        "fixed_random_draw": method(frozen["random"]["order"], frozen["random"]["selected"], "v3_eligible_pool", "nominated"),
        "micro_rl_hard_cap": {**method([], None, "both_screening_seeds", frozen["micro_rl"]["status"]), "admitted": []},
        **hard,
    }
    opaque = {}
    for name, m in methods.items():
        opaque[name] = {**m, "order": [ids[k] for k in m["order"]], "selected": ids.get(m["selected"])}
        if "admitted" in m:
            opaque[name]["admitted"] = [ids[k] for k in m["admitted"]]
    return product, {"schema": scoring.PREDICTION_SCHEMA, "cohort": METHOD_COHORT,
                     "ids": list(ids.values()), "methods": opaque}, ids


def label_product(packages, plan, ids, results):
    check(results["role"] == "development" and not results["gate2_enabled"]
          and results["endpoint_steps"] == 650000 and results["endpoint_learner_seeds"] == [plan["learner_seed"]] == [22000000]
          and results["plan_sha256"] == file_sha256(RUN / "comparative_plan.v1.json")
          and results["endpoint_panel_seed"] == read(RUN / "configuration.json")["test_seed"], "Incompatible endpoint cohort")
    expected = endpoint_comparison(plan["predictions"], results["trials"], results["collision_cap"])
    check(all(results[k] == val for k, val in expected.items()), "Frozen original selector metrics disagree")
    panels = {}
    def add_roster(name, point):
        rows = scoring.roster(point["cases"])
        size = 30 if name == "screening" else 100
        check(len(rows) == len({r[0] for r in rows}) == len({r[1] for r in rows}) == size
              and rows == panels.setdefault(name, rows), f"Unpaired {name} panel")

    rows = []
    for cid, trial in results["trials"].items():
        for block in packages[cid]["payload"]["micro_rl"]:
            for point in block["checkpoints"]:
                add_roster("screening", point)
        for point in trial["validation_history"]:
            add_roster("monitoring", point)
        endpoint = trial["endpoint"]
        add_roster("endpoint", endpoint)
        metrics = scoring.reconstruct_endpoint(endpoint["cases"])
        check(all(endpoint.get(k, 0) == v for k, v in metrics.items()), "Published endpoint rates disagree")
        rows.append({"id": ids[cid], "metrics": metrics, "cases": endpoint["cases"],
                     "feasible_rank": results["feasible_endpoint_ranks"][cid],
                     "final_model_sha256": trial["gate3"]["checkpoint_sha256"], "initial_simulator_state_sha256": None})
    label = {"schema": scoring.LABEL_SCHEMA, "cohort": METHOD_COHORT, "role": "retrospective_development",
             "step": 650000, "learner_seeds": [22000000], "collision_cap": results["collision_cap"],
             "ordered_roster_sha256": canonical_digest(panels["endpoint"]), "candidates": rows}
    return label, panels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh output directory")
    started, cpu = perf_counter(), process_time()
    packages, cfg, plan, ranking = load_gate1()
    old = historical(args.history, packages)
    clef = clef_replay(packages, cfg, plan, ranking)
    hard, admission = hard_admission(packages, plan)
    product, predictions, ids = decision_products(packages, plan, hard, clef)
    results = read(RUN / "comparative_results.v1.json")
    labels, panels = label_product(packages, plan, ids, results)
    print("Verifying report, checkpoint lineage and canonical recorder shards", flush=True)
    audit = archive_audit(packages, cfg, plan, results, panels)
    sealed = {"decision_inputs": product, "frozen_predictions": predictions, "evaluation_labels": labels,
              "archive_audit": audit, "clef_replay": clef, "hard_admission": admission,
              "cohort_manifest": {"schema_version": 1, "historical_50k": old,
                  "current_650k": {"cohort": METHOD_COHORT, "role": "retrospective_development", "cutoff_step": 10000,
                      "endpoint_step": 650000, "endpoint_learner_seeds": [22000000], "same_generation_round": 0,
                      "identity_crosswalk_audit_only": ids, "independent_testing": False,
                      "configuration_sha256": canonical_digest(cfg), "plan_sha256": results["plan_sha256"],
                      "decision_inputs_sha256": canonical_digest(product), "evaluation_labels_sha256": canonical_digest(labels),
                      "frozen_predictions_sha256": canonical_digest(predictions)},
                  "cross_protocol_pooling": False, "missing_values_imputed": False}}
    args.out.mkdir(parents=True, exist_ok=False)
    for name, body in sealed.items():
        write(args.out / f"{name}.json", body)
    subprocess.run([sys.executable, "-m", scoring.__name__, "--products", str(args.out)], check=True)
    score = read(args.out / "scoring_replay.json")
    expected = {"success": "11/12", "collision": "1/12", "observed_feasible_pick_probability": "2/3",
                "conditional_feasible_regret_pp": "1/2"}
    check({k: v["exact_fraction"] for k, v in score["uniform_random"].items()} == expected, "Uniform random replay drift")
    report = read(REVIEW / "RESULTS.json")
    alphabet = dict(zip(ids.values(), "ABC", strict=True))
    prior = {(row["pair"], row["metric"]): row for row in report["paired"]}
    for row in score["paired_case_counts"]:
        pair = "-".join(alphabet[k] for k in row["pair"])
        metric = "success_within_20s" if row["metric"] == "success_by_20s" else row["metric"]
        check(all(row[k] == prior[pair, metric][k] for k in ("both", "left_only", "right_only", "neither", "difference_pp")),
              "Paired counts disagree with the review report")
    write(args.out / "replay_cost.json", {"wall_seconds": perf_counter() - started, "main_process_cpu_seconds": process_time() - cpu,
          "historical_recompute_wall_seconds": old["cost"]["wall_seconds"], "network_requests": 0, "training_steps": 0,
          "optimizer_updates": 0, "simulator_transitions": 0, "model_downloads": 0, "locked_scenarios_accessed": 0,
          "scoring_subprocess_runs_serially": True})


if __name__ == "__main__":
    main()
