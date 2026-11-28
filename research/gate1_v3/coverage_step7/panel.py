"""Audit the Step 7 archive and derive independent behavioral labels."""

from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from card_plus.dataset.provenance import file_sha256
from card_plus.dataset.scenario_isolation import canonical_digest
from card_plus.dataset.training_transitions import iter_shards
from card_plus.dataset.transition_archive import read_json
from research.gate1_v3.branching_mvp.engine import load_numeric, metrics, preference, validate_partitions
from research.gate1_v3.coverage_step7.collect import COLLECTION, LABELS, admitted_scenarios, check, frozen
from research.gate1_v3.phase_0_6.pilot_checkpoint import fingerprint
from research.gate1_v3.state_anchors.anchors import load_anchor

AXES = ("safety", "progress", "goal", "original_cps")


def audit_panel(root):
    plan, plan_hash = frozen(COLLECTION)
    rules, rules_hash = frozen(LABELS)
    expected, _ = admitted_scenarios(plan)
    manifest = read_json(root / "manifest.json")
    check(manifest["schema_version"] == 1 and manifest["partition"] == "development"
          and manifest["collection_sha256"] == plan_hash and manifest["labels_sha256"] == rules_hash
          and manifest["configuration_sha256"] == canonical_digest(manifest["configuration"])
          and manifest["configuration"]["env"]["robot"]["visible"] is False
          and manifest["source_policy"]["checkpoint_sha256"] == plan["policy"]["sha256"]
          and manifest["source_policy"]["parameters_unchanged"]
          and file_sha256(root / "factual/manifest.json") == manifest["factual_manifest_sha256"],
          "Dataset version or provenance mismatch")
    scenes = {r["effective_seed"]: r for r in manifest["scenarios"]}
    check(set(scenes) == set(expected) and len(scenes) == len(manifest["scenarios"])
          and len({r["initial_state_sha256"] for r in scenes.values()}) == len(expected),
          "Development scenario inventory changed")
    source = list(iter_shards(root / "factual"))
    factual_seed = np.concatenate([batch["effective_seed"] for batch in source])
    check(Counter(factual_seed) == {seed: row["steps"] for seed, row in scenes.items()}, "Parent archive inventory differs")
    for seed, scene in scenes.items():
        parent = {name: np.concatenate([batch[name][batch["effective_seed"] == seed] for batch in source])
                  for name in ("success", "sim_collision", "timeout", "terminated", "truncated", "episode_id")}
        check(all(bool(parent[key][-1]) == scene[key] for key in ("success", "sim_collision", "timeout"))
              and (parent["terminated"][-1] or parent["truncated"][-1])
              and np.all(parent["episode_id"] == scene["episode_id"]), "Parent outcome or episode binding differs")
    anchors = {}
    for name, digest in manifest["capture_inventory"].items():
        path = root / "anchors" / name
        check(path.resolve().parent == (root / "anchors").resolve()
              and file_sha256(path) == digest, "Anchor checksum mismatch")
        anchors[name.removesuffix(".json.gz")] = load_anchor(path)
    for key, entry in manifest["anchors"].items():
        check(entry["file"] == f"anchors/{key}.json.gz"
              and entry["sha256"] == manifest["capture_inventory"][f"{key}.json.gz"], "Selected anchor inventory mismatch")

    rows = manifest["branches"]
    validate_partitions(rows)
    arrays = {}
    for row in rows:
        key = row["branch_id"]
        path = root / row["file"]
        check(path.resolve().parent == root.resolve() and key not in arrays, "Duplicate or out-of-scope branch")
        a = load_numeric(path, row["sha256"])
        anchor = anchors[row["anchor_id"]]
        state = anchor["state"]
        scene = scenes[row["effective_seed"]]
        check(scene["partition"] == "development" and row["partition"] == "development"
              and row["scenario_group"] == f"crowdnav-h10-effective-seed-{row['effective_seed']}"
              and row["effective_seed"] == anchor["origin"]["effective_seed"]
              and row["initial_episode_sha256"] == anchor["origin"]["initial_state_sha256"] == scene["initial_state_sha256"]
              and row["parent_episode_id"] == anchor["origin"]["episode_id"] == scene["episode_id"]
              and row["configuration_sha256"] == anchor["configuration_sha256"] == manifest["configuration_sha256"]
              and row["offset"] == anchor["offset"]
              and row["initial_state_sha256"] == canonical_digest(state)
              and row["initial_rng_sha256"] == canonical_digest(anchor["rng"])
              and row["initial_observation_sha256"] == state["observation_sha256"] == fingerprint(a["pre_obs"][0])
              and row["initial_clearance"] == state["minimum_clearance"]
              and row["trajectory_fingerprint"] == fingerprint(a), "Anchor or scenario lineage mismatch")
        n = row["rows"]
        check(a["pre_obs"].shape == a["next_obs"].shape == (n, 116)
              and a["action"].shape == (n, 2) and a["human_state"].shape == (n, 10, 7)
              and all(np.isfinite(a[name]).all() for name in ("pre_obs", "next_obs", "action", "human_state", "minimum_clearance"))
              and (np.abs(a["action"]) <= 1).all()
              and np.array_equal(a["pre_obs"][1:], a["next_obs"][:-1]), "Observation or action contract mismatch")
        pre_overlap = np.r_[row["initial_clearance"] < 0, a["geometric_overlap"][:-1]]
        h, robot = a["human_state"], a["next_obs"].astype(np.float64)
        distance = (np.linalg.norm(h[:, :, :2] - robot[:, None, :2], axis=-1) - h[:, :, 6] - robot[:, None, 6]).min(axis=1)
        check(np.allclose(distance, a["minimum_clearance"], rtol=0, atol=2e-6)
              and np.array_equal(a["geometric_overlap"], a["minimum_clearance"] < 0)
              and np.array_equal(a["sim_collision"], pre_overlap & ~a["timeout"])
              and np.array_equal(a["truncated"], a["timeout"])
              and np.array_equal(a["terminated"], a["sim_collision"] | a["success"])
              and not np.any((a["terminated"] | a["truncated"])[:-1]), "Collision or terminal semantics mismatch")
        stop = "timeout" if a["truncated"][-1] else "native_terminal" if a["terminated"][-1] else "horizon_exhausted"
        check(row["stop"] == stop and (stop != "horizon_exhausted" or row["horizon"] == n)
              and row["metrics"] == summarize(row, a, anchors, row["horizon"] or n), "Branch window summary differs")
        arrays[key] = a
    return manifest, rules, anchors, arrays


def summarize(row, a, anchors, horizon):
    state = anchors[row["anchor_id"]]["state"]
    humans = np.asarray(state["physical_agents"][1:])
    return metrics(a, state, humans, horizon, row["time_step"], row["discomfort_dist"])


def dominance(components):
    signs = {1 if delta > 0 else -1 for delta, tolerance in components if abs(delta) > tolerance}
    return {frozenset(): "tie", frozenset({1}): "preferred", frozenset({-1}): "dispreferred",
            frozenset({-1, 1}): "uncertain"}[frozenset(signs)]


def progress_indicators(value, rules):
    meters = value["goal_progress_m"]
    path = value["path_length_m"]
    return meters, meters / path if path > 0 else 0.0, (
        abs(meters) <= rules["stall_progress_m"] and path <= rules["stall_path_m"]
    )


def behavioral_axes(left, right, rules):
    safety = dominance((
        (int(right["sim_collision"]) - int(left["sim_collision"]), 0),
        (int(right["geometric_overlap"]) - int(left["geometric_overlap"]), 0),
        (left["minimum_clearance_m"] - right["minimum_clearance_m"], rules["clearance_tie_m"]),
        (right["discomfort_seconds"] - left["discomfort_seconds"], 0),
    ))
    lg, le, ls = progress_indicators(left, rules)
    rg, re, rs = progress_indicators(right, rules)
    progress = dominance(((lg - rg, rules["progress_tie_m"]), (le - re, rules["efficiency_tie"]), (int(rs) - int(ls), 0)))
    return safety, progress


def completion(metrics):
    if metrics["success"]:
        return "arrival"
    if metrics["timeout"]:
        return "timeout"
    if metrics["sim_collision"]:
        return "collision"
    if metrics["terminated"] or metrics["truncated"]:
        return "other_terminal_failure"
    return "incomplete" if metrics["incomplete"] else "censored"


def goal_preference(left, right):
    if {left, right} & {"censored", "incomplete"}:
        return "uncertain"
    if left == right:
        return "tie"
    if left == "arrival":
        return "preferred"
    if right == "arrival":
        return "dispreferred"
    return "uncertain"


def pair_labels(manifest, rules, anchors, arrays):
    by_anchor = defaultdict(list)
    for row in manifest["branches"]:
        if row["anchor_role"] != "timeout_probe":
            by_anchor[row["anchor_id"]].append(row)
    pairs = []
    for group in by_anchor.values():
        for left, right in combinations(group, 2):
            check(left["continuation"] == right["continuation"] and left["horizon"] == right["horizon"],
                  "Compared branches differ in continuation or scheduled exposure")
            a, b = (arrays[row["branch_id"]] for row in (left, right))
            common_human_steps = min(left["rows"], right["rows"])
            check(np.array_equal(a["human_state"][:common_human_steps], b["human_state"][:common_human_steps]),
                  "Observed stock H10 human trajectories differ")
            for horizon in (h for h in rules["windows"] if h <= left["horizon"]):
                lf, rf = summarize(left, a, anchors, horizon), summarize(right, b, anchors, horizon)
                common = min(lf["steps"], rf["steps"])
                lm, rm = summarize(left, a, anchors, common), summarize(right, b, anchors, common)
                safety, progress = behavioral_axes(lm, rm, rules)
                lc, rc = completion(lf), completion(rf)
                pairs.append({
                    "left": left["branch_id"], "right": right["branch_id"], "window": horizon,
                    "anchor": left["anchor_id"], "scenario": left["scenario_group"],
                    "label": {"safety": safety, "progress": progress, "goal": goal_preference(lc, rc),
                              "original_cps": preference(lf, rf)},
                    "completion": [lc, rc], "durations": [lf["steps"], rf["steps"]], "common_duration": common,
                    "native_terminal_steps": [lf["steps"] if lf["terminated"] else None,
                                              rf["steps"] if rf["terminated"] else None],
                })
    return pairs


def coverage(manifest, rules, anchors, arrays):
    hits = defaultdict(list)
    for row in manifest["branches"]:
        branch = row["branch_id"]
        a = arrays[branch]
        windows = {row["rows"]} | {h for h in rules["windows"] if h <= (row["horizon"] or row["rows"])}
        for h in sorted(windows):
            m = summarize(row, a, anchors, h)
            progress, efficiency, stall = progress_indicators(m, rules)
            observed_clear = not (m["sim_collision"] or m["geometric_overlap"])
            observations = {
                "goal_arrival": m["success"],
                "safe_progress_observed": progress >= 0.5 and m["minimum_clearance_m"] >= 0.2 and observed_clear,
                "risky_progress_observed": progress >= 0.5 and m["minimum_clearance_m"] < 0.2,
                "native_collision": m["sim_collision"],
                "geometric_overlap": m["geometric_overlap"],
                "near_collision_avoidance_observed": 0 <= row["initial_clearance"] <= 0.2 and observed_clear
                and a["minimum_clearance"][m["steps"] - 1] >= 0.2,
                "stalling_observed": m["steps"] >= 5 and stall,
                "inefficient_progress_observed": progress > 0.05 and efficiency < 0.4,
                "timeout": m["timeout"],
                "horizon_censored": m["horizon_exhausted"],
            }
            for category, met in observations.items():
                if met and all(entry["branch"] != branch for entry in hits[category]):
                    hits[category].append({"branch": branch, "scenario": row["scenario_group"], "first_window": h})
    plan, _ = frozen(COLLECTION)
    return {key: {"target": description, "branches": len(hits[key]),
                  "scenarios": len({r["scenario"] for r in hits[key]}), "examples": hits[key][:5]}
            for key, description in plan["behavior_targets"].items()}
