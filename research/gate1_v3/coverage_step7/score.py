"""Compare three uncombined behavioral diagnostics on the frozen development panel."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from time import perf_counter

from card_plus.dataset.provenance import file_sha256
from card_plus.dataset.scenario_isolation import canonical_digest
from card_plus.io_utils import atomic_write_bytes
from research.gate1_v3.coverage_step7 import panel
from research.gate1_v3.coverage_step7.collect import HERE, STEP6, check
from research.gate1_v3.offline_benchmark.benchmark import Cache, implementation_fingerprint, load_registry
from research.gate1_v3.offline_benchmark.cps_scoring import (
    DIRECTION, comparison, macro, online_comparison, total, transition_rewards,
)
from research.gate1_v3.offline_benchmark.metrics import cohort_trials, correlation, finite
from research.gate1_v3.offline_benchmark.registry import DEFAULT_REGISTRY, write


def grouping(pairs, rules):
    return {str(w): {"pairs": len(rows), "matched_duration": sum(len(set(p["durations"])) == 1 for p in rows),
                     "unequal_duration": sum(len(set(p["durations"])) != 1 for p in rows),
                     "scenarios": len({p["scenario"] for p in rows}), "anchors": len({p["anchor"] for p in rows}),
                     "labels": {axis: dict(Counter(p["label"][axis] for p in rows)) for axis in panel.AXES},
                     "same_duration_labels": {axis: dict(Counter(p["label"][axis] for p in rows
                                                                if len(set(p["durations"])) == 1))
                                              for axis in panel.AXES}}
            for w in rules["windows"] for rows in [[p for p in pairs if p["window"] == w]]}


def score_pairs(raw, pairs, rules, axis):
    values = {k: v["values"] for k, v in raw["branches"].items()}
    gamma, epsilon = rules["gamma"], rules["reward_tie_tolerance"]
    predictions = []
    for p in pairs:
        lengths = p["durations"] if axis in ("goal", "original_cps") else [p["common_duration"]] * 2
        sides = [values.get(p[key], []) for key in ("left", "right")]

        def compare(durations, discount, *, remove_terminal=False, **kwargs):
            returns = [total(values[:n], discount, omit_terminal=remove_terminal and t == n, **kwargs)
                       for values, n, t in zip(sides, durations, p["native_terminal_steps"], strict=True)]
            return comparison(*returns, epsilon)

        full = p["durations"]
        primary = compare(lengths, gamma)
        variants = {
            "undiscounted": compare(lengths, 1),
            "remove_native_terminal_reward": compare(lengths, gamma, remove_terminal=True),
            "whole_observed_window": compare(full, gamma),
            "common_prefix": compare([p["common_duration"]] * 2, gamma),
            "equal_length_only": primary if full[0] == full[1] else comparison(None, None, epsilon),
        }
        for key, parameter in (("offsets", "offset"), ("scales", "scale")):
            for amount in rules["sensitivity"][key]:
                variants[f"{parameter}_{amount:g}"] = compare(lengths, gamma, **{parameter: amount})
        predictions.append((p, primary, variants))
    return predictions


def summary(predictions, axis):
    counts = Counter()
    indicators, disagree, ties, label_ties = [], [], [], []
    sensitivity = defaultdict(list)
    for pair, primary, variants in predictions:
        label = pair["label"][axis]
        direction = DIRECTION.get(label)
        pred = primary["prediction"]
        counts["pairs"] += 1
        counts["uncertain_labels"] += label == "uncertain"
        counts["observed_directional_labels"] += direction is not None
        counts["invalid_directional_predictions"] += direction is not None and pred is None
        if label == "tie" and pred is not None:
            label_ties.append((pair, int(pred == 0)))
        if direction is None or pred is None:
            continue
        indicators.append((pair, int(pred == direction)))
        disagree.append((pair, int(pred == -direction)))
        ties.append((pair, int(pred == 0)))
        for name, variant in variants.items():
            alt = variant["prediction"]
            if alt is not None:
                sensitivity[name].append((pair, int(pred != alt), int(alt == direction)))
    agreement = macro(indicators)
    return {**counts, "agreement": agreement, "disagreement": macro(disagree), "predicted_ties": macro(ties),
            "tie_label_consistency": macro(label_ties),
            "sensitivity": {name: {"changes": sum(change for _, change, _ in data),
                                   "compared": len(data), "agreement": macro((p, agree) for p, _, agree in data)}
                            for name, data in sensitivity.items()},
            "leave_one_scenario_out": {
                scene: macro((p, v) for p, v in indicators if p["scenario"] != scene)["value"]
                for scene in sorted({p["scenario"] for p, _, _ in predictions})
            }}


def reference_comparison(results, panel_rewards, trials, previous, rules):
    families = defaultdict(set)
    for reward in panel_rewards:
        families[reward["family"]].add(reward["reward_id"])
    all_ids = {r["reward_id"] for r in panel_rewards}
    scopes = {**{f"family/{family}": ids for family, ids in families.items()},
              **{f"omit_family/{family}": all_ids - ids for family, ids in families.items()},
              **{f"kind/{kind}": {r["reward_id"] for r in panel_rewards if r["kind"] == kind}
                 for kind in ("llm", "control")}}
    original_scores = {
        h: {rid: r["horizons"][h]["agreement"]["value"] for rid, r in previous["per_reward"].items()}
        for h in ("1", "5", "20")
    }
    result = {}
    for window in map(str, rules["windows"]):
        result[window] = {}
        for axis in panel.AXES:
            values = {rid: r["results"][window][axis] for rid, r in results.items()}
            scores = {rid: score for rid, v in values.items() if finite(score := v["agreement"]["value"])}
            baseline = {rid: r["results"][window]["original_cps"]["agreement"]["value"] for rid, r in results.items()}
            scenarios = next(iter(values.values()))["leave_one_scenario_out"]
            result[window][axis] = {
                "vs_archived_online": online_comparison(scores, trials, 5, 0.1),
                "vs_original_rule_same_panel": correlation([(s, baseline[r]) for r, s in scores.items()
                                                            if finite(baseline[r])]),
                "vs_original_step6_same_horizon": (
                    correlation([(s, original_scores[window][r]) for r, s in scores.items()
                                 if finite(original_scores[window][r])]) if window in original_scores else None
                ),
                "family_sensitivity": {
                    scope: online_comparison({r: v for r, v in scores.items() if r in ids},
                                             {r: v for r, v in trials.items() if r in ids}, 5, 0.1)
                    for scope, ids in scopes.items()
                },
                "leave_one_scenario_out": {
                    scene: online_comparison({r: s for r, v in values.items()
                                              if finite(s := v["leave_one_scenario_out"][scene])}, trials, 5, 0.1)
                    for scene in scenarios
                },
            }
    return {"step6_original_scores": original_scores, "expanded_panel": result}


def run(dataset, cache_path, output):
    started = perf_counter()
    manifest, rules, anchors, arrays = panel.audit_panel(dataset)
    pairs = panel.pair_labels(manifest, rules, anchors, arrays)
    counts = grouping(pairs, rules)
    observed = panel.coverage(manifest, rules, anchors, arrays)
    labels_file = output / "labels.realized.v1.json"
    write(labels_file, {"schema_version": 1, "partition": "development", "rules_sha256": manifest["labels_sha256"],
                        "dataset_manifest_sha256": file_sha256(dataset / "manifest.json"),
                        "coverage": observed, "by_window": counts, "pairs": pairs})
    previous = json.loads(gzip.decompress(STEP6.read_bytes()))
    protocol_id = previous["compatible_cohort"]["protocol_id"]
    registry, rewards = load_registry(DEFAULT_REGISTRY, {}, "development")
    check(len(rewards) == 30, "Unexpected historical reward panel")
    cohort = cohort_trials(registry, protocol_id, {r["reward_id"] for r in rewards})
    check(len(cohort) == 30 and sum(map(len, cohort.values())) == 60, "Historical protocol mismatch")
    executor = implementation_fingerprint()
    configuration = canonical_digest({"rules": manifest["labels_sha256"],
                                      "score_source": file_sha256(__file__), "panel_source": file_sha256(panel.__file__)})
    cache = Cache(cache_path)
    scored = {}
    for reward in rewards:
        key = {"dataset": file_sha256(dataset / "manifest.json"), "reward": reward["reward_id"],
               "configuration": configuration, "executor": executor, "computation": "step7_transition_rewards_v1"}
        raw = cache.get(key, lambda: transition_rewards(reward["source"], arrays))
        summaries = defaultdict(dict)
        for axis in panel.AXES:
            predictions = score_pairs(raw, pairs, rules, axis)
            for window in rules["windows"]:
                summaries[str(window)][axis] = summary([row for row in predictions if row[0]["window"] == window], axis)
        scored[reward["reward_id"]] = {"name": reward["name"], "kind": reward["kind"], "family": reward["family"],
                                       "results": dict(summaries), "compile_error": raw["compile_error"],
                                       "evaluated_rows": sum(len(v["values"]) for v in raw["branches"].values()),
                                       "invalid_rows": sum(len(v["errors"]) for v in raw["branches"].values()),
                                       "transition_rewards": raw["branches"]}
    comparisons = reference_comparison(scored, rewards, cohort, previous, rules)
    result = {"schema_version": 1, "partition": "development", "protocol_id": protocol_id,
              "labels_file_sha256": file_sha256(labels_file), "configuration_sha256": configuration,
              "executor_sha256": executor, "registry_sha256": file_sha256(DEFAULT_REGISTRY),
              "rules": rules, "coverage": observed, "matched_duration": counts,
              "per_reward": scored, "comparisons": comparisons,
              "cost": {"seconds": perf_counter() - started, "cache_hits": cache.hits, "cache_misses": cache.misses,
                       "cache_bytes": sum(f.stat().st_size for f in cache_path.glob("*.json")), "new_simulator_transitions": 0}}
    payload = json.dumps(result, allow_nan=False, separators=(",", ":")).encode()
    atomic_write_bytes(output / "diagnostics.v1.json.gz", gzip.compress(payload, compresslevel=6, mtime=0))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=HERE / "dataset.v1")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path(".pytest_cache/step7-coverage-scores"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    result = run(args.dataset, args.cache, args.out)
    print(f"{len(result['per_reward'])} rewards. {result['cost']}")


if __name__ == "__main__":
    main()
