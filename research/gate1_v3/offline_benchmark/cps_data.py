"""Audit the frozen Step 5 dataset and derive candidate-independent CPS labels."""

from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from card_plus.dataset.provenance import file_sha256
from card_plus.dataset.scenario_isolation import canonical_digest
from card_plus.dataset.training_transitions import iter_shards
from research.gate1_v3.branching_mvp.engine import load_numeric, metrics, validate_partitions
from research.gate1_v3.offline_benchmark.benchmark import REPO, RESEARCH
from research.gate1_v3.offline_benchmark.registry import read
from research.gate1_v3.phase_0_6.pilot_checkpoint import fingerprint
from research.gate1_v3.state_anchors.anchors import load_anchor

EXAMPLE = RESEARCH / "branching_mvp/example"
PROTOCOL_PATH = Path(__file__).with_name("cps_protocol.v1.json")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def shard(root, entry):
    path = root / entry["file"]
    require(path.resolve().parent == root.resolve(), "Shard outside dataset directory")
    return load_numeric(path, entry["sha256"])


def axis(left, right, keys, tolerance):
    signs = set()
    for metric in keys:
        delta = float(left[metric]) - float(right[metric])
        threshold = tolerance if metric.endswith("_m") else 0
        if abs(delta) > threshold:
            maximize = metric in ("success", "goal_progress_m", "minimum_clearance_m")
            signs.add(1 if (delta > 0) == maximize else -1)
    return frozenset(signs)


def label_pairs(rows, protocol):
    names = {frozenset(): "tie", frozenset({1}): "preferred", frozenset({-1}): "dispreferred",
             frozenset({-1, 1}): "uncertain"}
    groups = defaultdict(list)
    for row in rows:
        groups[row["anchor_id"]].append(row)
    result = []
    for group in groups.values():
        for a, b in combinations(group, 2):
            require(a["continuation"] == b["continuation"], "Mixed continuation within anchor")
            for h in protocol["horizons"]:
                left, right = a["metrics"][str(h)], b["metrics"][str(h)]
                safety, progress = (
                    axis(left, right, protocol[key], protocol["distance_tie_m"])
                    for key in ("safety_benefits", "progress_benefits")
                )
                unequal = left["steps"] != right["steps"]
                incomparable = (left["incomplete"] or right["incomplete"]
                                or (unequal and (left["truncated"] or right["truncated"])))
                result.append({
                    "left": a["branch_id"], "right": b["branch_id"], "horizon": h,
                    "anchor": a["anchor_id"], "scenario": a["scenario_group"],
                    "preference": "uncertain" if incomparable else names[safety | progress],
                    "safety": names[safety], "progress": names[progress], "unequal_exposure": unequal,
                    "native_collision_difference": left["sim_collision"] != right["sim_collision"],
                    "terminal": left["terminated"] or right["terminated"],
                    "stalling": (
                        ("left" if right["goal_progress_m"] > left["goal_progress_m"] else "right")
                        if not (left["geometric_overlap"] or right["geometric_overlap"]
                                or left["sim_collision"] or right["sim_collision"])
                        and min(left["goal_progress_m"], right["goal_progress_m"]) <= protocol["distance_tie_m"]
                        and abs(left["goal_progress_m"] - right["goal_progress_m"]) > protocol["distance_tie_m"]
                        else None
                    ),
                })
    return result


def audit_dataset(root=EXAMPLE):
    protocol = read(PROTOCOL_PATH)
    manifest = read(root / "manifest.json")
    digest = canonical_digest(manifest)
    require(digest == protocol["dataset_manifest_content_sha256"], "CPS v1 requires the frozen Step 5 manifest")
    require(manifest["schema_version"] == 1 and manifest["status"] == "complete"
            and manifest["partition"] == "development", "Incomplete or incompatible dataset")
    reserved = read(RESEARCH / "phase_0_6/scenario_manifest.json")
    blocked = reserved["locked_final"]["effective_intervals"] + reserved["effective_seed_intervals"]["validation"]
    anchors, source_rows, parents = {}, {}, {}
    for key, entry in manifest["anchors"].items():
        path = REPO / entry["source_anchor"]
        archive = REPO / entry["source_archive"]
        require(file_sha256(path) == entry["source_anchor_file_sha256"]
                and file_sha256(archive / "manifest.json") == entry["source_archive_manifest_sha256"],
                "Anchor provenance digest mismatch")
        anchor = load_anchor(path)
        seed = anchor["origin"]["effective_seed"]
        require(not any(lo <= seed <= hi for lo, hi in blocked)
                and anchor["origin"] == entry["origin"]
                and anchor["configuration_sha256"] == entry["configuration_sha256"]
                and not anchor["configuration"]["env"]["robot"]["visible"], "Anchor provenance or scope mismatch")
        if archive not in source_rows:
            source_rows[archive] = list(iter_shards(archive))
        parent_key = entry["factual_episode_key"]
        if parent_key not in parents:
            parent = shard(root, manifest["factual_episodes"][parent_key])
            for name, data in parent.items():
                expected = np.concatenate([b[name][b["episode_id"] == anchor["origin"]["episode_id"]]
                                           for b in source_rows[archive]])
                require(np.array_equal(data, expected), "Factual payload differs from Step 3 recording")
            parents[parent_key] = parent
        anchors[key] = (anchor, parents[parent_key])

    rows = manifest["branches"]
    validate_partitions(rows)
    groups, payloads = defaultdict(list), {}
    for row in rows:
        key, branch = row["anchor_id"], row["branch_id"]
        anchor, parent = anchors[key]
        a = shard(root, row)
        state, offset = anchor["state"], anchor["offset"]
        seed = anchor["origin"]["effective_seed"]
        require(row["partition"] == "development" and row["effective_seed"] == seed
                and row["scenario_group"] == f"crowdnav-h10-effective-seed-{seed}"
                and row["parent_episode_id"] == anchor["origin"]["episode_id"]
                and row["initial_episode_sha256"] == anchor["origin"]["initial_state_sha256"]
                and row["configuration_sha256"] == anchor["configuration_sha256"]
                and row["initial_state_sha256"] == canonical_digest(state)
                and row["initial_rng_sha256"] == canonical_digest(anchor["rng"])
                and row["initial_observation_sha256"] == state["observation_sha256"]
                and row["initial_observation_sha256"] == fingerprint(a["pre_obs"][0])
                and row["reconstruction_transitions"] == offset, "Shared anchor or scenario mismatch")
        n = row["actual_branch_transitions"]
        require(1 <= n <= 20 and branch not in payloads and fingerprint(a) == row["trajectory_fingerprint"],
                "Invalid branch identity or length")
        for name, shape in (("pre_obs", (n, 116)), ("next_obs", (n, 116)), ("action", (n, 2)),
                            ("human_state", (n, 10, 7)), ("minimum_clearance", (n,))):
            require(a[name].shape == shape and a[name].dtype.kind == "f" and np.isfinite(a[name]).all(),
                    f"Invalid H10 payload {name}")
        require((np.abs(a["action"]) <= 1).all() and np.array_equal(a["pre_obs"][1:], a["next_obs"][:-1]),
                "Invalid action bounds or discontinuous observations")
        require(np.array_equal(a["pre_obs"][0], parent["pre_obs"][offset]), "Parent observation mismatch")
        if row["intervention"] == "factual":
            for name in ("action", "next_obs", "simulator_reward", "sac_reward", "sim_collision",
                         "terminated", "truncated", "success", "timeout"):
                require(np.array_equal(a[name][0], parent[name][offset]), f"Factual parity failure in {name}")
        for flag in ("sim_collision", "geometric_overlap", "terminated", "truncated", "success", "timeout"):
            require(a[flag].shape == (n,) and a[flag].dtype.kind == "b", f"Invalid flag {flag}")
        human = a["human_state"]
        robot = a["next_obs"].astype(np.float64)
        physical_clearance = (np.linalg.norm(human[:, :, :2] - robot[:, None, :2], axis=-1)
                              - human[:, :, 6] - robot[:, None, 6]).min(axis=1)
        require(np.allclose(physical_clearance, a["minimum_clearance"], rtol=0, atol=2e-6),
                "Stored clearance differs from physical coordinates")
        before_overlap = np.r_[state["minimum_clearance"] < 0, a["geometric_overlap"][:-1]]
        require(np.array_equal(a["geometric_overlap"], a["minimum_clearance"] < 0)
                and np.array_equal(a["sim_collision"], before_overlap & ~a["timeout"])
                and np.array_equal(a["terminated"], a["sim_collision"] | a["success"])
                and np.array_equal(a["truncated"], a["timeout"])
                and not (a["terminated"] & a["truncated"]).any()
                and not (a["terminated"] | a["truncated"])[:-1].any(), "Invalid collision or stop semantics")
        expected_stop = ("simulator_termination" if a["terminated"][-1] else "simulator_truncation"
                         if a["truncated"][-1] else "horizon_exhausted" if n == 20 else "incomplete")
        require(row["stop"] == expected_stop and set(row["metrics"]) == {"1", "5", "20"},
                "Invalid horizon or stop reason")
        config = anchor["configuration"]["env"]
        humans = np.asarray(state["physical_agents"][1:])
        for h in protocol["horizons"]:
            actual = metrics(a, state, humans, h, config["env"]["time_step"], config["reward"]["discomfort_dist"])
            require(actual == row["metrics"][str(h)], "Invalid recorded horizon summary")
        groups[key].append(a["human_state"])
        payloads[branch] = a

    require(len(groups) == 6 and len(payloads) == 36 and len(parents) == 3
            and len({r["scenario_group"] for r in rows}) == 3
            and all(len(g) == 6 for g in groups.values()), "Unexpected development sample size")
    require(all(np.array_equal(a[:min(len(a), len(b))], b[:min(len(a), len(b))])
                for group in groups.values() for a, b in combinations(group, 2)), "Human motion changed between interventions")
    labels = label_pairs(rows, protocol)
    expected = {(r["left"], r["right"], r["horizon"]): r["preference"] for r in manifest["preference_pairs"]}
    require(len(labels) == len(expected) == 270
            and all(expected[(r["left"], r["right"], r["horizon"])] == r["preference"] for r in labels),
            "Versioned rules did not preserve Step 5 labels")
    return protocol, digest, rows, payloads, labels


def audit_counts(rows, labels, protocol):
    return {
        str(h): {
            "labels": dict(Counter(p["preference"] for p in labels if p["horizon"] == h)),
            "unequal_pairs": sum(p["unequal_exposure"] for p in labels if p["horizon"] == h),
            "branch_outcomes": {flag: sum(r["metrics"][str(h)][flag] for r in rows) for flag in (
                "sim_collision", "geometric_overlap", "success", "horizon_exhausted", "terminated", "truncated",
            )},
        } for h in protocol["horizons"]
    }
