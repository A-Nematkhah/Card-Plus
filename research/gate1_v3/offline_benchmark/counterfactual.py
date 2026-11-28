"""Run the opt-in, development-only Counterfactual Preference Score adapter."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from card_plus.dataset.provenance import file_sha256
from card_plus.dataset.scenario_isolation import canonical_digest
from card_plus.io_utils import atomic_write_bytes
from research.gate1_v3.offline_benchmark import cps_data, cps_scoring
from research.gate1_v3.offline_benchmark.benchmark import (
    PROFILES, RESEARCH, Cache, implementation_fingerprint, load_registry, probability,
)
from research.gate1_v3.offline_benchmark.cps_data import PROTOCOL_PATH, audit_counts, audit_dataset
from research.gate1_v3.offline_benchmark.cps_scoring import (
    online_comparison, ranking_overlap, score_reward, top_mass, transition_rewards,
)
from research.gate1_v3.offline_benchmark.metrics import cohort_trials, correlation, finite
from research.gate1_v3.offline_benchmark.registry import DEFAULT_REGISTRY, read, write


def failures(rows, arrays, rewards, pairs):
    by_id = {r["branch_id"]: r for r in rows}
    observations = defaultdict(list)
    for branch, a in arrays.items():
        for index, value in enumerate(rewards.get(branch, {}).get("values", [])):
            if value is not None and value > 0 and a["geometric_overlap"][index] and not a["sim_collision"][index]:
                observations["positive_reward_on_overlap_before_native_event"].append({
                    "branch": branch, "step": index + 1, "reward": value,
                })
    by_pair = defaultdict(dict)
    for p in pairs:
        left, right, horizon = p["left"], p["right"], p["horizon"]
        desc = {"left": left, "right": right, "horizon": horizon}
        prediction = p["returns"]["discounted"]["prediction"]
        by_pair[left, right][horizon] = prediction
        favored = left if prediction == 1 else right if prediction == -1 else None
        if favored and p["native_collision_difference"] and by_id[favored]["metrics"][str(horizon)]["sim_collision"]:
            observations["collision_branch_ranked_higher"].append(desc)
        if favored and p["stalling"] == ("left" if favored == left else "right"):
            observations["stalling_ranked_over_collision_free_progress"].append(desc)
        flags = {
            "native_terminal_reward_removal_changes_order": ("without_native_terminal_reward", p["terminal"]),
            "common_prefix_changes_order": ("common_prefix", p["unequal_exposure"]),
            "negative_offset_changes_order": ("offset_-1", p["unequal_exposure"]),
            "positive_offset_changes_order": ("offset_1", p["unequal_exposure"]),
        }
        for name, (variant, eligible) in flags.items():
            adjusted = p["returns"][variant]["prediction"]
            if eligible and prediction is not None and adjusted is not None and adjusted != prediction:
                observations[name].append({**desc, "before": prediction, "after": adjusted})
    for (left, right), horizons in by_pair.items():
        if -1 in horizons.values() and 1 in horizons.values():
            observations["strict_order_reversal_across_horizons"].append(
                {"left": left, "right": right, "predictions": {str(h): v for h, v in horizons.items()}},
            )
    return {name: {"count": len(examples), "examples": examples[:5]} for name, examples in observations.items()}


def baseline_scores(historical, rewards):
    rows = {r["code_hash"]: r for r in historical["rewards"]}
    if set(rows) != {r["reward_id"] for r in rewards} or len(historical["views"]) != 5:
        raise ValueError("The frozen historical benchmark must contain the same 30 rewards and five views")
    return {
        f"{gate}/{view}": {
            rid: score for rid, row in rows.items()
            if finite(score := row["views"][view]["profiles"][gate]["composite"])
        } for gate in PROFILES for view in historical["views"]
    }


def historical_comparisons(scored, rewards, baselines, cohort, k, cap, horizons):
    candidates = {r["reward_id"] for r in rewards}
    families = defaultdict(set)
    for r in rewards:
        families[r["family"]].add(r["reward_id"])
    scopes = {"all": candidates,
              **{f"kind/{kind}": {r["reward_id"] for r in rewards if r["kind"] == kind}
                 for kind in ("llm", "control")},
              **{f"family/{family}": ids for family, ids in sorted(families.items())},
              **{f"omit_family/{family}": candidates - ids for family, ids in sorted(families.items())}}
    cps = {
        str(h): {rid: value for rid, r in scored.items() if finite(value := r["horizons"][str(h)]["agreement"]["value"])}
        for h in horizons
    }
    return {
        "baselines_vs_online": {name: online_comparison(values, cohort, k, cap) for name, values in baselines.items()},
        "horizons": {h: {
            "cps_vs_online": online_comparison(values, cohort, k, cap),
            "cps_vs_legacy": {name: {
                "correlations": correlation([(values[r], base[r]) for r in sorted(values.keys() & base.keys())]),
                "top_k": ranking_overlap(top_mass(values, k), top_mass(base, k)),
            } for name, base in baselines.items()},
            "reward_family_sensitivity": {scope: online_comparison(
                {r: v for r, v in values.items() if r in ids}, {r: v for r, v in cohort.items() if r in ids}, k, cap,
            ) for scope, ids in scopes.items() if scope != "all"},
            "leave_one_scenario_out": {scenario: online_comparison(
                {rid: value for rid, r in scored.items()
                 if finite(value := r["horizons"][h]["leave_one_scenario_out"][scenario]["value"])},
                cohort, k, cap,
            ) for scenario in next(iter(scored.values()))["horizons"][h]["leave_one_scenario_out"]},
        } for h, values in cps.items()},
    }


def evaluate(cache_path, protocol_id, k, cap):
    start = perf_counter()
    protocol, dataset_digest, rows, payloads, labels = audit_dataset()
    registry, rewards = load_registry(DEFAULT_REGISTRY, {}, "development")
    if len(rewards) != 30 or protocol_id not in registry["protocols"]:
        raise ValueError("Select the compatible historical SAC H10 protocol for the 30-reward registry")
    online = registry["protocols"][protocol_id]
    if (online["algorithm"], online["human_num"], online["gst"]) != ("sac", 10, False):
        raise ValueError("Only compatible SAC H10 without GST is supported")
    cohort = cohort_trials(registry, protocol_id, {r["reward_id"] for r in rewards})
    historical = RESEARCH / "baseline_metrics.json"
    baselines = baseline_scores(read(historical), rewards)
    executor = implementation_fingerprint()
    config = canonical_digest({
        "protocol": file_sha256(PROTOCOL_PATH),
        "adapter_sources": {p.name: file_sha256(p) for p in
                            (Path(cps_data.__file__), Path(cps_scoring.__file__), Path(__file__))},
    })
    cache = Cache(cache_path)
    scored = {}
    for reward in rewards:
        source = reward["source"]
        key = {"dataset": dataset_digest, "reward": canonical_digest(source),
               "executor": executor, "configuration": config, "computation": "cps_transition_rewards_v1"}
        values = cache.get(key, lambda: transition_rewards(source, payloads))
        returns, pairs, horizons = score_reward(values, rows, labels, protocol)
        scored[reward["reward_id"]] = {
            "name": reward["name"], "family": reward["family"], "kind": reward["kind"],
            "compile_error": values["compile_error"],
            "invalid_rows": sum(len(v["errors"]) for v in values["branches"].values()),
            "evaluated_rows": sum(len(v["values"]) for v in values["branches"].values()),
            "transition_rewards": values["branches"], "returns": returns, "pairs": pairs, "horizons": horizons,
            "failure_diagnostics": failures(rows, payloads, values["branches"], pairs),
        }
    comparisons = historical_comparisons(scored, rewards, baselines, cohort, k, cap, protocol["horizons"])
    cost = {
        "seconds": perf_counter() - start, "cache_hits": cache.hits, "cache_misses": cache.misses,
        "cache_bytes": sum(p.stat().st_size for p in cache_path.glob("*.json")),
        "new_simulator_transitions": 0, "new_training_steps": 0, "paid_llm_calls": 0,
    }
    return {
        "schema_version": 1, "partition": "development", "protocol": protocol, "top_k": k, "collision_cap_per_seed": cap,
        "fingerprints": {"dataset": dataset_digest, "configuration": config, "executor": executor,
                         "registry": file_sha256(DEFAULT_REGISTRY), "legacy_results": file_sha256(historical),
                         "labels": canonical_digest(labels)},
        "compatible_cohort": {"protocol_id": protocol_id, "trials": sum(map(len, cohort.values())),
                              "rewards": len(cohort), "archived_hyperparameters": online["hyperparameters"]},
        "dataset_audit": {"scenarios": 3, "anchors": 6, "branches": len(rows), "labels_match_step_5": True,
                          "human_motion_identical_on_shared_steps": True, "horizons": audit_counts(rows, labels, protocol)},
        "labels": labels, "branches": rows, "per_reward": scored, "historical_comparisons": comparisons,
        "failure_reward_counts": dict(Counter(name for r in scored.values() for name in r["failure_diagnostics"])),
        "cost": cost,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    protocols = read(DEFAULT_REGISTRY)["protocols"]
    parser.add_argument("--protocol", choices=list(protocols), default=next(iter(protocols)) if len(protocols) == 1 else None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--collision-cap", type=probability, default=0.10)
    parser.add_argument("--cache", type=Path, default=Path(".pytest_cache/offline-cps"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.top_k < 1 or args.out.exists() or args.protocol is None:
        parser.error("Use a positive top-K, a fresh report path, and one compatible protocol")
    result = evaluate(args.cache, args.protocol, args.top_k, args.collision_cap)
    if args.out.suffix == ".gz":
        data = json.dumps(result, allow_nan=False, separators=(",", ":")).encode()
        atomic_write_bytes(args.out, gzip.compress(data, compresslevel=6, mtime=0))
    else:
        write(args.out, result)
    cost = result["cost"]
    h20 = [r["horizons"]["20"]["agreement"]["value"] for r in result["per_reward"].values()
           if r["horizons"]["20"]["agreement"]["value"] is not None]
    print(f"Scored {len(result['per_reward'])} rewards in {cost['seconds']:.2f}s "
          f"({cost['cache_hits']} hits, {cost['cache_misses']} misses). Mean 20-step CPS {mean(h20) if h20 else None}.")
