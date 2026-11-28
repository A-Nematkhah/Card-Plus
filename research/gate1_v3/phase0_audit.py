"""Reproduce the Phase 0 CrowdNav audit with the restricted reward executor."""

import argparse
import ast
from collections import Counter, defaultdict
from contextlib import redirect_stdout
import hashlib
from types import SimpleNamespace
from importlib.metadata import version
from io import StringIO
import json
from pathlib import Path
import subprocess
from time import perf_counter, process_time
import warnings

import numpy as np
from scipy.stats import ConstantInputWarning, kendalltau, spearmanr

from card_plus.dataset.anti_hack_probes import run_anti_hack_probes
from card_plus.dataset.candidate_loop import learnability_bonus
from card_plus.dataset.gate import (
    DatasetGateConfig, _dataset_digest, _gate_fingerprint, evaluate_pair_floors,
    run_dataset_gate,
)
from card_plus.dataset.rescore import (
    RewardEvaluationError, _finalize_report, episode_returns_for_reward,
    dataset_episode_paths, load_dataset_episodes, load_reward_fn_from_code,
)
from card_plus.dataset.reward_static import check_reward_code_static
from card_plus.dataset.scoring import build_calibrated_metrics, prepare_scenario_reference
from card_plus.io_utils import json_safe
from card_plus.labels_registry import reward_code_hash
from research.scripts.gate1_diagnosis_common import load_study

OUT = Path("research/gate1_v3")
DATA = Path("results/datasets")
OFFSETS = {"val": 0, "test": 1000, "train": 2000}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def text_digest(value):
    return digest(value.encode("utf-8"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    with path.open("x", encoding="utf-8") as target:
        json.dump(json_safe(data), target, allow_nan=False, indent=2)
        target.write("\n")


def load_data(name, validation_hashes):
    root = DATA / name
    paths = dataset_episode_paths(root)
    lfs_entries = subprocess.check_output(
        ["git", "lfs", "ls-files", "-l", "-I", f"{root.as_posix()}/**"], text=True,
    )
    expected = {line[67:]: line[:64] for line in lfs_entries.splitlines()}
    episode_hashes = {p: digest(p.read_bytes()) for p in paths}
    for path, actual in episode_hashes.items():
        if actual != expected.get(path.as_posix()):
            raise ValueError(f"Episode differs from tracked Git LFS content: {path}")
    episodes = load_dataset_episodes(root)
    scenes = defaultdict(set)
    seeds = {}
    for episode in episodes:
        spec = episode.scenario
        seeds[spec.scenario_id] = OFFSETS[spec.phase] + spec.this_seed + spec.test_case
        if episode.initial_obs is not None:
            scenes[spec.scenario_id].add(digest(episode.initial_obs.astype("<f4").tobytes()))
    all_scene_hashes = set().union(*scenes.values())
    collision_eps = [ep for ep in episodes if ep.steps[-1].collided]
    first_negative = Counter()
    for ep in collision_eps:
        negative = next((i for i, s in enumerate(ep.steps) if s.obs[7] < 0), None)
        flag = next(i for i, s in enumerate(ep.steps) if s.collided)
        first_negative["never" if negative is None else str(negative - flag)] += 1
    split_path = root / "scenario_split.json"
    split = read(split_path) if split_path.exists() else None
    groups = {"all": sorted(seeds)} if split is None else {k: split[k] for k in ("train", "val")}
    hashed_files = {
        "index.json": digest((root / "index.json").read_bytes()),
        **{p.relative_to(root).as_posix(): value for p, value in episode_hashes.items()},
    }
    initial = {
        "source": root.as_posix(),
        "metadata": read(root / "collect_meta.json"),
        "legacy_path_sensitive_digest": _dataset_digest(root),
        "portable_scoring_input_sha256": text_digest(json.dumps(hashed_files, sort_keys=True)),
        "manifest_sha256": digest((root / "manifest.json").read_bytes()),
        "split_sha256": digest(split_path.read_bytes()) if split is not None else None,
        "schema_counts": dict(Counter(str(ep.schema_version) for ep in episodes)),
        "tracked_lfs_episode_digests_verified": len(episode_hashes),
        "policy_counts": dict(Counter(ep.policy_name for ep in episodes)),
        "missing_initial_obs_episodes": sum(ep.initial_obs is None for ep in episodes),
        "scenario_count": len(seeds),
        "distinct_initial_observation_hashes": len(all_scene_hashes),
        "within_id_initial_hash_variants": {k: sorted(v) for k, v in scenes.items() if len(v) > 1},
        "effective_seed_by_scenario": seeds,
        "initial_observation_hashes_by_scenario": {k: sorted(v) for k, v in scenes.items()},
        "historical_validation_initial_hash_overlap": sorted(all_scene_hashes & validation_hashes),
        "split_sizes": {k: len(v) for k, v in groups.items()},
        "split_overlap": None,
        "collision_first_negative_obs7_minus_flag_step": dict(first_negative),
        "early_done_count": sum(any(step.done for step in ep.steps[:-1]) for ep in episodes),
        "out_of_box_action_steps": sum(
            int(np.count_nonzero(np.any(np.abs(ep.actions_array()) > 1, axis=1))) for ep in episodes
        ),
        "above_unit_norm_action_steps": sum(
            int(np.count_nonzero(np.linalg.norm(ep.actions_array(), axis=1) > 1.000001))
            for ep in episodes
        ),
    }
    if split is not None:
        train, val = (set(groups[k]) for k in ("train", "val"))
        initial["split_overlap"] = {
            "scenario": sorted(train & val),
            "missing_from_split": sorted(set(seeds) - train - val),
            "effective_seed": sorted({seeds[k] for k in train} & {seeds[k] for k in val}),
            "initial_obs": sorted(
                set().union(*(scenes[k] for k in train)) & set().union(*(scenes[k] for k in val))
            ),
        }
    return episodes, initial


def historical_rows(plan, trials):
    seen = set()
    rows = []
    for reward in plan["rewards"]:
        code = reward["code"]
        assert reward_code_hash(code) == reward["code_hash"]
        canonical = text_digest(ast.dump(ast.parse(code), include_attributes=False))
        key = reward["code_hash"]
        source = reward["source"]
        ok, reasons = check_reward_code_static(code)
        compile_error = None
        try:
            load_reward_fn_from_code(code)
        except ValueError as exc:
            compile_error = str(exc)
        rows.append({
            "name": reward["name"], "source": source,
            "kind": "control" if source == "control" else "llm",
            "archive_family": None if source == "control" else reward["name"].split("_code_")[0],
            "code_hash": key, "ast_sha256": canonical, "duplicate_ast": canonical in seen,
            "static_reasons": [] if ok else reasons, "compile_error": compile_error,
            "online": {metric: float(np.mean([trials[key, seed][metric] for seed in plan["train_seeds"]]))
                       for metric in ("mean_progress", "collision_rate", "success_rate")},
            "frozen_metrics": reward["offline_metrics"],
        })
        seen.add(canonical)
    return rows


def score_view(indices, episodes, returns, probe, reference, thresholds):
    subset = [episodes[i] for i in indices]
    values = [returns[i] for i in indices]
    report = _finalize_report(subset, values, threshold=0.8)
    _, reasons, rank, pairs = evaluate_pair_floors(report, thresholds)
    reasons = [*reasons, *(f"anti_hack: {reason}" for reason in probe.reasons if not probe.ok)]
    scores = {}
    for profile in ("legacy_effective", "v2"):
        composite, metrics = build_calibrated_metrics(
            report, subset, values, probe.metrics,
            offline_rank=rank, scenario_reference=reference, weight_profile=profile,
        )
        profile_reasons = list(reasons)
        for value, floor in (("composite", thresholds.min_composite),
                             ("anti_hack", thresholds.min_anti_hack),
                             ("separation", thresholds.min_separation)):
            if metrics[value] < floor:
                profile_reasons.append(f"{value}={metrics[value]:.4f} < {floor:.2f}")
        bonus = learnability_bonus(SimpleNamespace(metrics=metrics))
        scores[profile] = {
            "composite": composite, "bonus": bonus, "selection": composite + bonus,
            "keep": not profile_reasons, "reasons": profile_reasons, "metrics": metrics,
        }
    return {"profiles": scores, "pairs": pairs}


def analyze(rows, view, kind):
    eligible = [r for r in rows if r["kind"] == kind and "profiles" in r["views"].get(view, {})]
    if not eligible:
        return {"scored": 0, "reason": "No valid scores"}
    size = min(5, len(eligible))

    def top(value):
        return {r["code_hash"] for r in sorted(eligible, key=lambda r: (-value(r), r["code_hash"]))[:size]}

    progress_top = top(lambda r: r["online"]["mean_progress"])
    result = {"scored": len(eligible), "top_k": size, "saturation": {}}
    for metric in ("success/collided", "success/timeout", "timeout/collided", "progress_auc"):
        vals = [r["views"][view]["pairs"][metric] for r in eligible]
        finite = [v for v in vals if np.isfinite(v)]
        result["saturation"][metric] = {
            "defined": len(finite), "at_least_0_99": sum(v >= 0.99 for v in finite),
        }
    for profile in ("legacy_effective", "v2"):
        def scored(row, profile=profile):
            return row["views"][view]["profiles"][profile]

        accepted = [r for r in eligible if scored(r)["keep"]]
        result[profile] = {
            "keep": len(accepted), "reject": len(eligible) - len(accepted),
            "fixed_pool_winner_sac_h10_composite": min(
                accepted, key=lambda r: (-scored(r)["composite"], r["code_hash"]),
                default={"code_hash": None},
            )["code_hash"],
            "fixed_pool_winner_bonus_sensitivity": min(
                accepted, key=lambda r: (-scored(r)["selection"], r["code_hash"]),
                default={"code_hash": None},
            )["code_hash"],
        }
        for score in ("composite", "selection"):
            xs = [scored(r)[score] for r in eligible]
            stats = {}
            for target in ("mean_progress", "collision_rate", "success_rate"):
                ys = [r["online"][target] for r in eligible]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConstantInputWarning)
                    stats[target] = {
                        "spearman": float(spearmanr(xs, ys).statistic),
                        "kendall_tau_b": float(kendalltau(xs, ys).statistic),
                        "undefined_reason": "constant or insufficient observations"
                        if len(set(xs)) < 2 or len(set(ys)) < 2 else None,
                    }
            result[profile][score] = {
                "exploratory_historical_online": stats,
                "top_progress_overlap": len(top(lambda r: scored(r)[score]) & progress_top),
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for filename in ("baseline_metrics.json", "seed_split_audit.json"):
        if (args.out / filename).exists():
            parser.error(f"Output already exists: {args.out / filename}")
    started, cpu = perf_counter(), process_time()
    plan, summary, trials, provenance = load_study()
    rows = historical_rows(plan, trials)
    rule = read(OUT / "offline_comparison_rule.json")
    seed_report = {
        "seed_formula": "phase_offset + case_counter + thisSeed",
        "phase_offsets": OFFSETS,
        "historical_validation_effective_seeds": list(range(50)),
        "task_c_validation_effective_seeds": list(range(50)),
        "dedicated_card_sac_defaults_100_episodes": {
            "validation_inclusive": [20001, 20100],
            "test_inclusive": [11001, 11100],
            "train_starts": [2001, 2002],
            "training_seed_and_scene_ledger": None,
            "missing_reason": "Defaults do not prove an executed training case range.",
        },
        "generic_runner_legacy_final_test_first_effective_seed": 2001,
        "generic_runner_legacy_train_seed_1_first_effective_seed": 2001,
        "datasets": {},
    }
    summaries = {}
    parity = []
    for name in ("crowdnav_h10_v1", "crowdnav_ds_h10_balanced"):
        episodes, details = load_data(name, set(summary["matched_scenario_hashes"]))
        seed_report["datasets"][name] = details
        config = DatasetGateConfig(use_dataset_rescore=True, dataset_path=str(DATA / name))
        groups = defaultdict(list)
        for idx, ep in enumerate(episodes):
            groups[ep.scenario.scenario_id].append(idx)
        equal_n = [
            i for scenario, group in sorted(groups.items())
            for i in sorted(group, key=lambda i: text_digest(
                f"phase0-v1|{scenario}|{episodes[i].policy_name}"
            ))[:3]
        ]
        scenarios_40 = set(sorted(groups, key=lambda s: text_digest(f"phase0-v1|{s}"))[:40])
        views = {
            f"{name}_full": list(range(len(episodes))),
            f"{name}_120": [i for i in equal_n if episodes[i].scenario.scenario_id in scenarios_40],
        }
        if len(episodes) != len(equal_n):
            views[f"{name}_240"] = equal_n
        references = {
            key: prepare_scenario_reference([episodes[i] for i in indices])
            for key, indices in views.items()
        }
        paths = dataset_episode_paths(DATA / name)
        summaries.update({
            key: {
                "episodes": len(indices),
                "episode_paths": [paths[i].relative_to(DATA / name).as_posix()
                                  for i in indices],
                "transitions": sum(len(episodes[i].steps) for i in indices),
                "outcomes": dict(Counter(episodes[i].labels.outcome for i in indices)),
            } for key, indices in views.items()
        })
        for reward, row in zip(plan["rewards"], rows):
            row.setdefault("views", {})
            if row["static_reasons"] or row["compile_error"] or row["duplicate_ast"]:
                continue
            try:
                fn = load_reward_fn_from_code(reward["code"])
                returns = episode_returns_for_reward(episodes, fn)
                probe = run_anti_hack_probes(fn)
            except RewardEvaluationError as exc:
                for view in views:
                    row["views"][view] = {"runtime_error": str(exc)}
                continue
            for view, indices in views.items():
                row["views"][view] = score_view(
                    indices, episodes, returns, probe, references[view], config.thresholds,
                )
        for reward, row in zip(plan["rewards"][:1], rows[:1]):
            for profile in ("legacy_effective", "v2"):
                config.dataset_weight_profile = profile
                with redirect_stdout(StringIO()):
                    gate = run_dataset_gate(config, reward_code=reward["code"])
                expected = row["views"][f"{name}_full"]["profiles"][profile]
                assert gate.composite == expected["composite"] and gate.keep == expected["keep"]
                assert learnability_bonus(gate) == expected["bonus"]
                parity.append({"dataset": name, "profile": profile, "passed": True,
                               "fingerprint": _gate_fingerprint(config, reward["code"])})
        print(f"Scored {name}", flush=True)
    historical = {
        "plan_sha256": digest(Path("results/gate1_labeling_sac_h10_50k/plan.json").read_bytes()),
        "frozen_digest": sorted({r["dataset_digest"] for r in plan["rewards"]}),
        "repository_digest_equals_frozen": all(
            r["dataset_digest"] == seed_report["datasets"]["crowdnav_h10_v1"]["legacy_path_sensitive_digest"]
            for r in plan["rewards"]
        ),
        "online_protocol": plan["evaluation"],
        "trials_checked": len(trials),
        "provenance": provenance,
        "candidate_progress_seed_stability": summary["candidate_panel"]["progress_stability"],
        "candidate_frozen_score_vs_progress": summary["candidate_panel"]["offline_vs_mean_progress"],
        "max_abs_original_legacy_composite_drift": max(
            abs(row["frozen_metrics"]["composite"] -
                row["views"]["crowdnav_h10_v1_full"]["profiles"]["legacy_effective"]["composite"])
            for row in rows if "profiles" in row["views"].get("crowdnav_h10_v1_full", {})
        ),
        "success_target_validation": None,
        "success_target_missing_reason": "Old outcomes and anchor pilot are exploratory and use a different SAC stack.",
        "retries": None,
        "retries_missing_reason": "Fixed-panel study lacks a matched ordered rewrite stream on each dataset.",
    }
    assert rule["status"] == "frozen_phase0_offline_rule"
    write(args.out / "baseline_metrics.json", {
        "head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "rule_sha256": digest((OUT / "offline_comparison_rule.json").read_bytes()),
        "versions": {p: version(p) for p in ("numpy", "scipy", "torch", "stable-baselines3", "gymnasium", "pytest")},
        "historical": historical, "score_implementation_parity_smokes": parity,
        "actual_sac_h10_selection": "composite among accepted candidates; bonus is a sensitivity comparator",
        "missing_numeric_values": "Nulls in raw metrics are undefined for their input support. Association reasons are provided per estimate.",
        "views": {view: {**stats, "panels": {kind: analyze(rows, view, kind)
                                            for kind in ("llm", "control")}}
                  for view, stats in summaries.items()},
        "rewards": rows,
        "cost": {"wall_seconds": perf_counter() - started, "process_cpu_seconds": process_time() - cpu,
                 "new_simulator_transitions": 0, "optimizer_updates": 0, "llm_calls": 0, "llm_tokens": 0,
                 "gpu_seconds": 0},
    })
    old, balanced = seed_report["datasets"].values()
    seed_report["cross_dataset_overlap"] = {
        "effective_seeds": sorted(set(old["effective_seed_by_scenario"].values()) &
                                  set(balanced["effective_seed_by_scenario"].values())),
        "initial_observation_hashes": sorted(
            {h for group in old["initial_observation_hashes_by_scenario"].values() for h in group} &
            {h for group in balanced["initial_observation_hashes_by_scenario"].values() for h in group}
        ),
    }
    write(args.out / "seed_split_audit.json", seed_report)


if __name__ == "__main__":
    main()
