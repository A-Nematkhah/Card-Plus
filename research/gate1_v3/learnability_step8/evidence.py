"""Inventory verified development data and backed archived outcome or curve summaries."""

from collections import Counter
import csv
import gzip
from math import isfinite
from pathlib import Path
from statistics import mean, median

import numpy as np

from card_plus.dataset.provenance import file_sha256
from research.gate1_v3.coverage_step7 import panel
from research.gate1_v3.offline_benchmark.benchmark import REPO, RESEARCH, load_views
from research.gate1_v3.offline_benchmark.cps_data import audit_dataset
from research.gate1_v3.offline_benchmark.metrics import cohort_trials, means
from research.gate1_v3.offline_benchmark.registry import read

HERE = Path(__file__).resolve().parent
PILOT = RESEARCH / "phase_0_6"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def frozen_spec():
    path = HERE / "spec.v1.json"
    expected = (HERE / "spec.v1.json.sha256").read_text(encoding="ascii").split()[0]
    check(file_sha256(path) == expected, "Frozen Step 8 definition changed")
    spec = read(path)
    check(spec["version"] == 1 and spec["partition"] == "development", "Invalid Step 8 scope")
    for path, digest in spec["frozen_input_sha256"].items():
        check(file_sha256(RESEARCH / path) == digest, f"Frozen prior input changed: {path}")
    return spec, expected


def read_gzip(path):
    import json

    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def trajectory_panel(name, blocked):
    root = REPO / "results/datasets" / name
    episodes, paths, digest, scenes, roles, _ = load_views(root, {}, True)
    check(all(role == "development" for role in roles.values()) and not any(
        lo <= row["effective_seed"] <= hi for row in scenes.values() for lo, hi in blocked
    ), "Trajectory archive overlaps a locked interval")
    arrays, groups = {}, {}
    for p, ep in zip(paths, episodes, strict=True):
        key = p.relative_to(root).as_posix()
        nxt = ep._gate_obs
        pre = np.concatenate([ep._gate_initial.reshape(1, -1), nxt[:-1]])
        a = ep._gate_actions
        check(pre.shape == nxt.shape == (len(a), 116) and a.shape == (len(nxt), 2)
              and np.isfinite(np.c_[pre, nxt, a]).all(), "Invalid legacy trajectory reward inputs")
        timeout = np.array([s.timeout for s in ep.steps], dtype=bool)
        done = np.array([s.done for s in ep.steps], dtype=bool)
        arrays[key] = {
            "pre_obs": pre, "next_obs": nxt, "action": a, "simulator_reward": np.array([s.reward_raw for s in ep.steps]),
            "terminated": done & ~timeout, "truncated": done & timeout,
            "success": np.array([s.success for s in ep.steps], dtype=bool), "timeout": timeout,
            "sim_collision": np.array([s.collided for s in ep.steps], dtype=bool),
        }
        groups[key] = ep.scenario.scenario_id
    return arrays, groups, digest


def branching_panels():
    _, digest, rows, arrays, source_labels = audit_dataset()
    step5 = read_gzip(RESEARCH / "offline_benchmark/cps_results.v1.json.gz")
    row_lookup = {r["branch_id"]: r for r in rows}
    labels = []
    for p in source_labels:
        horizon = p["horizon"]
        lc, rc = (panel.completion(row_lookup[p[k]]["metrics"][str(horizon)]) for k in ("left", "right"))
        labels.append({**p, "window": horizon, "label": {
            "safety": p["safety"], "progress": p["progress"], "goal": panel.goal_preference(lc, rc),
        }})
    root = RESEARCH / "coverage_step7"
    manifest, rules, anchors, payloads = panel.audit_panel(root / "dataset.v1")
    step7 = read_gzip(root / "analysis.v1/diagnostics.v1.json.gz")
    label_file = root / "analysis.v1/labels.realized.v1.json"
    pairs = panel.pair_labels(manifest, rules, anchors, payloads)
    check(file_sha256(label_file) == step7["labels_file_sha256"] and pairs == read(label_file)["pairs"],
          "Step 7 label provenance mismatch")
    for p in pairs:
        p["label"] = {k: p["label"][k] for k in ("safety", "progress", "goal")}
    return {
        "step5": (arrays, {r["branch_id"]: r["scenario_group"] for r in rows}, digest, labels, step5),
        "step7": (payloads, {r["branch_id"]: r["scenario_group"] for r in manifest["branches"]},
                  file_sha256(root / "dataset.v1/manifest.json"), pairs, step7),
    }


def read_curves(directory, spec, budget):
    progress = directory / "progress.csv"
    evaluation = directory / "eval/evaluations.npz"
    output = {"files": {}, "values": {}, "support": {}, "final_callback": None}
    if progress.is_file():
        output["files"]["progress.csv"] = file_sha256(progress)
        with progress.open(encoding="utf-8", newline="") as stream:
            data = list(csv.DictReader(stream))
        for stage, (lo, hi) in spec["archive_learning_windows"].items():
            for field in spec["curve_fields"]:
                values = []
                for row in data:
                    step, value = row.get("time/total_timesteps"), row.get(field)
                    if step and value and lo <= float(step) <= hi:
                        value = float(value)
                        if isfinite(value):
                            values.append(value)
                key = f"{stage}:{field}"
                output["values"][key] = median(values) if values else None
                output["support"][key] = len(values)
    if evaluation.is_file():
        output["files"]["eval/evaluations.npz"] = file_sha256(evaluation)
        with np.load(evaluation, allow_pickle=False) as data:
            timesteps = data["timesteps"].tolist()
            check(timesteps == sorted(set(timesteps)) and all(0 < t <= budget for t in timesteps), "Invalid archived callback times")
            check(data["successes"].shape == data["ep_lengths"].shape and len(timesteps) == len(data["ep_lengths"]),
                  "Invalid archived callback shape")
            output["final_callback"] = {"steps": timesteps, "episodes_per_checkpoint": data["successes"].shape[1],
                                        "success_by_checkpoint": data["successes"].mean(axis=1).tolist()}
    return output


def historical_evidence(registry, rewards, spec):
    check(len(registry["protocols"]) == 1, "Expected one compatible historical cohort")
    protocol_id = next(iter(registry["protocols"]))
    protocol = registry["protocols"][protocol_id]
    check((protocol["algorithm"], protocol["human_num"], protocol["gst"]) == ("sac", 10, False),
          "Incompatible historical protocol")
    cohort = cohort_trials(registry, protocol_id, {r["reward_id"] for r in rewards})
    check(len(cohort) == 30 and sum(map(len, cohort.values())) == 60, "Historical cohort is incomplete")
    labels = means(cohort)
    inventory, coverage = {}, Counter()
    for rid, trials in cohort.items():
        rows, timeouts = [], []
        for trial in trials:
            src = REPO / trial["source_path"]
            check(file_sha256(src) == trial["source_sha256"], "Historical trial report hash mismatch")
            flags = [r["timeout"] for r in trial["eval_rows"]]
            check(all(f in (0, 1) for f in flags) and abs(mean(flags) - trial["metrics"]["timeout_rate"]) < 1e-12,
                  "Historical timeout aggregate mismatch")
            timeouts.append(mean(flags))
            policy = REPO / trial["checkpoint_path"]
            check(policy.resolve().is_relative_to(REPO / "logs/sac_h10_rank_50k"), "Historical trial outside fixed archive")
            curve = read_curves(policy.parent, spec, protocol["budget_steps"])
            inventory_key = f"{rid}/{trial['seed']}"
            inventory[inventory_key] = curve
            coverage.update({key: int(v) for key, v in {
                "models_present": policy.is_file(), "model_hashes_at_training_known": trial["checkpoint_sha256_at_training"] is not None,
                "vecnormalize_present": (policy.parent / "vecnormalize.pkl").is_file(),
                "replay_present": any(policy.parent.glob("*replay*")), "training_reset_ledgers": trial["training_reset_ledger"] is not None,
                "curve_csv_present": "progress.csv" in curve["files"], "eval_npz_present": curve["final_callback"] is not None,
            }.items()})
            rows.append(curve)
        labels[rid]["timeout_rate"] = mean(timeouts)
        for key in spec["curve_primary"]:
            values = [r["values"].get(key) for r in rows]
            if all(v is not None for v in values):
                labels[rid][key] = mean(values)
    safety = sum(all(t["metrics"]["collision_rate"] <= spec["collision_cap_per_seed"] for t in rows)
                 for rows in cohort.values())
    return labels, {
        "protocol_id": protocol_id, "protocol": {k: v for k, v in protocol.items() if k != "evaluation_scenarios"},
        "evaluation_scenarios": len(protocol["evaluation_scenarios"]), "trials": 60, "rewards": len(rewards),
        "llm_rewards": sum(r["kind"] == "llm" for r in rewards),
        "reward_families": dict(Counter(r["family"] for r in rewards)), "safety_feasible_rewards": safety,
        "untouched_reward_families_with_compatible_outcomes": 0,
        "historical_curve_coverage": dict(coverage), "curve_records": inventory,
        "sac_target_availability": "No verified historical replay links. Final VecNormalize files cannot recover per-update scale.",
    }


def native_stage_inventory():
    root = REPO / "logs/crowdnav_sac/h10_baseline_1m_single_seed1"
    report = read(root / "report.json")
    expected = "e37c8269dec9d644fb55a9dbe511be71b35496bc95a04c20b5dad34858486e22"
    check(file_sha256(root / "report.json") == expected, "Native baseline source report changed")
    available = []
    for row in report["history"]:
        model = root / row["checkpoint"]
        available.append({"steps": row["steps"], "model_present": model.is_file(),
                          "replay_present": (model.parent / "replay.pkl.gz").is_file(),
                          "archived_success_rate": row["success_rate"], "archived_collision_rate": row["collision_rate"]})
    return {
        "reward": "native simulator", "training_seeds": [report["train_seed"]],
        "protocol_separate_from_historical_50k": True, "report_sha256": expected,
        "curve_and_checkpoints": available, "permanent_training_archive": None,
        "advanced_td_status": "An advanced replay is present but lacks a contemporaneous integrity link and permanent training history; not loaded.",
        "phase_0_6": {"completed_trial_checkpoints": 0, "compatible_outcomes": 0,
                      "evidence": "archived stopped-pilot report; no active pilot state accessed"},
    }
