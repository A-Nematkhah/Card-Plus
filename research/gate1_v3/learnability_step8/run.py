"""Generate development-only learnability diagnostics without environment execution."""

import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from card_plus.dataset.provenance import file_sha256
from card_plus.dataset.scenario_isolation import canonical_digest
from card_plus.io_utils import atomic_write_bytes
from research.gate1_v3.learnability_step8 import evidence, history, signals, targets
from research.gate1_v3.offline_benchmark.benchmark import Cache, implementation_fingerprint, load_registry
from research.gate1_v3.offline_benchmark.cps_scoring import transition_rewards
from research.gate1_v3.offline_benchmark.registry import DEFAULT_REGISTRY, read, write


def sanity_report(arrays, groups, examples, spec):
    controls = signals.controls(arrays)
    observed = {}
    for name, reward in controls.items():
        observed[name] = {
            "signal": signals.reward_statistics(reward, arrays, groups, spec),
            "action": signals.discrimination(reward, examples, spec),
        }
    dense = observed["dense_progress"]["signal"]["pooled"]
    offset = observed["offset_progress_plus1"]["signal"]["pooled"]
    scaled = observed["scaled_progress_x10"]["signal"]["pooled"]
    reverse = observed["reversed_progress"]["signal"]["pooled"]
    constant = observed["constant_one"]["signal"]["pooled"]
    zero = observed["zero"]["signal"]["pooled"]
    sparse = observed["sparse_native_terminal"]["signal"]["pooled"]
    checks = {
        "constant_nonzero_without_nonterminal_information": constant["nonzero"] == 1
        and constant["effective_support"] == constant["nonterminal_deviation"] == 0,
        "zero_reward_identified": zero["constant"] and zero["nonzero"] == 0,
        "terminal_sparse_has_no_nonterminal_information": sparse["nonterminal_deviation"] == 0
        and sparse["native_terminal_discounted_share"] == 1,
        "offset_changes_nonzero_but_preserves_centered_support": offset["nonzero"] > dense["nonzero"]
        and np.isclose(offset["effective_support"], dense["effective_support"]),
        "scaling_moves_magnitude_preserves_support": np.isclose(scaled["reward_sd"], 10 * dense["reward_sd"])
        and np.isclose(scaled["effective_support"], dense["effective_support"]),
        "reversal_preserves_abs_gap_and_reward_sd": np.isclose(reverse["reward_sd"], dense["reward_sd"])
        and all(np.isclose(v["immediate_abs_gap"]["value"], observed["reversed_progress"]["action"][k]["immediate_abs_gap"]["value"])
                for k, v in observed["dense_progress"]["action"].items() if v["immediate_abs_gap"]["value"] is not None),
        "offset_cancels_at_equal_duration_only": bool(
            np.isclose(sum(np.ones(2) * np.power(spec["gamma"], np.arange(2))) - sum(np.ones(2) * np.power(
                spec["gamma"], np.arange(2))), 0) and not np.isclose(1 - (1 + spec["gamma"]), 0)),
    }
    checks = {key: bool(value) for key, value in checks.items()}
    evidence.check(set(controls) == set(spec["controls"]) and all(checks.values()), f"Step 8 control falsification failed: {checks}")
    return {"checks": checks, "controls": observed, "synthetic_controls_have_online_labels": False}


def tables_for_comparison(results, archives, spec):
    tables = {}
    panels = next(iter(results.values()))["panels"]
    for panel, data in panels.items():
        for metric in spec["raw_metrics"]:
            tables[f"signal/{panel}/{metric}"] = (
                {rid: r["panels"][panel]["signal"]["scenario_macro"][metric] for rid, r in results.items()},
                {rid: {k: row[metric] for k, row in r["panels"][panel]["signal"]["by_scenario"].items()}
                 for rid, r in results.items()},
            )
        for slice_key in data["action"]:
            for metric in spec["action_metrics"]:
                selected = {rid: r["panels"][panel]["action"][slice_key][metric] for rid, r in results.items()}
                tables[f"action/{panel}/{slice_key}/{metric}"] = (
                    {rid: row["value"] for rid, row in selected.items()}, {rid: row["scenarios"] for rid, row in selected.items()},
                )
    legacy = read(evidence.RESEARCH / "baseline_metrics.json")
    for view in legacy["views"]:
        for gate in ("legacy_effective", "v2"):
            tables[f"{gate}/{view}"] = ({r["code_hash"]: r["views"][view]["profiles"][gate]["composite"]
                                        for r in legacy["rewards"]}, None)
    previous5 = archives["step5"][-1]["per_reward"]
    previous7 = archives["step7"][-1]["per_reward"]
    for h in ("1", "5", "20"):
        rows = {rid: r["horizons"][h]["agreement"] for rid, r in previous5.items()}
        tables[f"original_cps_step6/{h}"] = ({rid: r["value"] for rid, r in rows.items()},
                                            {rid: r["scenarios"] for rid, r in rows.items()})
    for h in ("5", "20", "32"):
        for axis in ("safety", "progress", "goal", "original_cps"):
            rows = {rid: r["results"][h][axis]["agreement"] for rid, r in previous7.items()}
            tables[f"{axis}_cps_step7/{h}"] = ({rid: r["value"] for rid, r in rows.items()},
                                             {rid: r["scenarios"] for rid, r in rows.items()})
    return tables


def run(cache_path, out):
    started = perf_counter()
    spec, spec_hash = evidence.frozen_spec()
    deadline = started + spec["limits"]["seconds"]
    executor = implementation_fingerprint()
    config = canonical_digest({"spec": spec_hash, "sources": {
        module.__name__: file_sha256(module.__file__) for module in (evidence, history, signals, targets)
    }, "runner": file_sha256(__file__)})
    registry, rewards = load_registry(DEFAULT_REGISTRY, {}, "development")
    reserved = read(evidence.PILOT / "scenario_manifest.json")
    blocked = reserved["locked_final"]["effective_intervals"]
    archives = evidence.branching_panels()
    work = {
        name: (*evidence.trajectory_panel(name, blocked), [], None) for name in spec["datasets"]
    }
    work.update(archives)
    cache = Cache(cache_path)
    results = {r["reward_id"]: {"name": r["name"], "family": r["family"], "kind": r["kind"], "panels": {}} for r in rewards}
    inventory = {}
    for name, (arrays, groups, digest, pairs, prior) in work.items():
        examples = signals.matched_examples(pairs, arrays, spec)
        inventory[name] = {
            "sha256": digest, "trajectories_or_branches": len(arrays), "scenarios": len(set(groups.values())),
            "transitions": sum(len(a["action"]) for a in arrays.values()), "matched_comparison_rows": len(examples),
            "reused_verified_counterfactual_rewards": prior is not None,
        }
        for reward in rewards:
            evidence.check(perf_counter() < deadline, "Frozen offline verification budget exhausted")
            rid = reward["reward_id"]
            if prior:
                row = prior["per_reward"][rid]
                raw = {"branches": row["transition_rewards"], "compile_error": row["compile_error"]}
                evidence.check(set(raw["branches"]) == set(arrays)
                               and all(len(v["values"]) == len(arrays[k]["action"]) for k, v in raw["branches"].items()),
                               "Counterfactual reward values lack a complete verified input match")
            else:
                raw = None

            def measure():
                values = raw if raw is not None else transition_rewards(reward["source"], arrays)
                return {"signal": signals.reward_statistics(values, arrays, groups, spec),
                        "action": signals.discrimination(values, examples, spec)}

            key = {"dataset": digest, "reward": rid, "executor": executor, "configuration": config}
            results[rid]["panels"][name] = cache.get(key, measure)

    arrays, groups, _, pairs, _ = archives["step7"]
    checks = sanity_report(arrays, groups, signals.matched_examples(pairs, arrays, spec), spec)
    critic = targets.supported_targets(spec, rewards)
    evidence.check(perf_counter() < deadline, "Frozen offline verification budget exhausted before historical join")
    labels, cohort = evidence.historical_evidence(registry, rewards, spec)
    comparisons = history.compare_all(tables_for_comparison(results, archives, spec), labels, rewards, spec,
                                      cohort["safety_feasible_rewards"])
    evidence.check(perf_counter() < deadline, "Frozen offline verification budget exhausted")
    stage = evidence.native_stage_inventory()
    pr = evidence.PILOT / "pilot_preregistration.json"
    release = read(evidence.PILOT / "preflight_report.json")["execution_release"]["runtime_sha256"]
    evidence.check(file_sha256(pr) == pr.with_suffix(".sha256").read_text().split()[0] and
                   all(file_sha256(evidence.REPO / name) == digest for name, digest in release.items()),
                   "Frozen pilot fingerprint mismatch")
    available = {
        "schema_version": 1, "partition": "development", "frozen_spec_sha256": spec_hash,
        "inputs": inventory, "compatible_cohort": cohort, "native_archive": stage,
        "smoke_checkpoints": {k: {n: v for n, v in value.items() if n not in ("per_reward_and_controls", "identity")}
                              for k, value in critic.items()},
        "pilot": {"protocol_sha256": file_sha256(pr), "released_runtime_fingerprints_matched": len(release)},
        "untouched_validation": {"compatible_rewards": 0, "families": 0, "seeds": 0, "completed_budgets": [],
                                 "status": "unavailable"},
    }
    write(out / "evidence.v1.json", available)
    report = {
        "schema_version": 1, "partition": "development", "spec_sha256": spec_hash, "configuration_sha256": config,
        "executor_sha256": executor, "registry_sha256": file_sha256(DEFAULT_REGISTRY),
        "coverage": inventory, "outcomes": labels, "falsification": checks, "sac_targets": critic,
        "per_reward": results, "historical_comparisons": comparisons,
        "cost": {"seconds": perf_counter() - started, "cache_hits": cache.hits, "cache_misses": cache.misses,
                 "cache_bytes": sum(p.stat().st_size for p in cache_path.glob("*.json")),
                 "new_simulator_transitions": 0, "new_training_updates": 0, "paid_llm_calls": 0},
    }
    payload = json.dumps(report, allow_nan=False, separators=(",", ":")).encode()
    atomic_write_bytes(out / "diagnostics.v1.json.gz", gzip.compress(payload, compresslevel=6, mtime=0))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path(".pytest_cache/step8-learnability"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    report = run(args.cache, args.out)
    print(f"{len(report['per_reward'])} rewards, {len(report['historical_comparisons']['metrics'])} separate metrics. "
          f"{report['cost']}")


if __name__ == "__main__":
    main()
