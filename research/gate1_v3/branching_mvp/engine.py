"""Small factual-anchor branch generator for unmodified CrowdNav H10."""

from dataclasses import dataclass
from itertools import combinations
from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np

from card_plus.dataset.numeric_reward import compile_numeric_reward
from card_plus.dataset.policies import cautious_orca_policy, go_to_goal_policy, stationary_policy
from card_plus.dataset.provenance import file_sha256
from card_plus.dataset.rescore import _scalar_reward, load_reward_fn_from_code
from card_plus.dataset.scenario_isolation import canonical_digest
from card_plus.dataset.training_transitions import iter_shards
from card_plus.dataset.transition_archive import write_json
from card_plus.io_utils import atomic_write_bytes
from research.gate1_v3.phase_0_6.pilot_checkpoint import fingerprint
from research.gate1_v3.state_anchors.anchors import (
    clearance, compare_row, load_anchor, reconstruct,
    snapshot_rng, transition_signature, witness,
)

SCHEMA_VERSION = 1
ALTERNATIVES = ("factual", "progress", "cautious", "lateral", "wait", "fast_progress", "low_progress")
CONTINUATIONS = ("cautious", "progress", "wait")
DEFAULT_POLICY = "cautious"
AUDIT_SOURCE = """def compute_dense_reward(self, action, obs):
    return obs[0] - self.pre_obs[0] + 0.1 * action[1]
"""


@dataclass
class Budget:
    limit: int
    deadline: float
    replay: int = 0
    branch: int = 0

    def available(self, reserve=1):
        return self.replay + self.branch + reserve <= self.limit and perf_counter() < self.deadline


def command(name, obs, factual):
    if name == "factual":
        return factual.copy()
    if name == "cautious":
        return cautious_orca_policy(obs)
    if name == "wait":
        return stationary_policy(obs)
    if name == "lateral":
        goal = go_to_goal_policy(obs, speed=0.55)
        direction = np.asarray([-goal[1], goal[0]], dtype=np.float32)
        if float(np.dot(direction, obs[9:11])) > 0:
            direction = -direction
        return direction
    # Full-speed, clearance-blind progress is a stress control in simulation.
    # It points toward the goal and never selects a person as a target.
    return go_to_goal_policy(obs, speed={"progress": 0.65, "fast_progress": 1.0, "low_progress": 0.12}[name])


def human_state(env):
    return np.asarray([[h.px, h.py, h.vx, h.vy, h.gx, h.gy, h.radius]
                       for h in env.env.sim.humans], dtype=np.float64)


def run_branch(path, archive, reward, intervention, continuation, horizon, budget):
    if intervention not in ALTERNATIVES or continuation not in CONTINUATIONS or horizon not in (1, 5, 20, None):
        raise ValueError("Unsupported branch settings")
    anchor = load_anchor(path)
    if anchor["kind"] != "pre_transition":
        raise ValueError("Branching requires a nonterminal pre-transition anchor")
    offset = anchor["offset"]
    if not budget.available(offset + 1):
        return None
    started = perf_counter()
    rows = []
    diagnostic = compile_numeric_reward(AUDIT_SOURCE)
    budget.replay += offset
    with reconstruct(path, archive, reward) as (env, reconstructed, factual, _):
        initial = witness(env)
        initial_rng = canonical_digest(snapshot_rng(env))
        if initial != reconstructed["state"] or initial_rng != canonical_digest(reconstructed["rng"]):
            raise ValueError("Shared anchor differs before intervention")
        scenario = {
            "effective_seed": anchor["origin"]["effective_seed"],
            "initial_episode_sha256": anchor["origin"]["initial_state_sha256"],
            "scenario_id": str(factual["scenario_id"]), "parent_episode_id": int(factual["episode_id"]),
        }
        dt = float(env.env.config.env.time_step)
        discomfort_dist = float(env.env.config.reward.discomfort_dist)
        initial_humans = human_state(env)
        limit = horizon if horizon is not None else env.env.max_episode_steps
        for step in range(limit):
            if not budget.available():
                break
            pre = env.previous_obs.copy()
            action = command(intervention if step == 0 else continuation, pre, factual["action"].astype(np.float32))
            if not env.action_space.contains(action):
                raise ValueError("Invalid native H10 command")
            budget.branch += 1
            result = env.step(action)
            post, reward_value, terminated, truncated, info = result
            separation = clearance(env)
            robot = env.env.sim.robot
            rows.append({
                "pre_obs": pre, "action": action, "next_obs": post.copy(),
                "applied_velocity": np.asarray([robot.vx, robot.vy], dtype=np.float64),
                "simulator_reward": float(info["ground_truth_reward"]), "sac_reward": np.float32(reward_value),
                "reward_audit": _scalar_reward(diagnostic(pre, action, post)),
                "minimum_clearance": separation, "geometric_overlap": separation < 0,
                "sim_collision": bool(info["collided"]), "success": bool(info["success"]),
                "timeout": bool(info["timeout"]), "terminated": terminated, "truncated": truncated,
                "human_state": human_state(env),
            })
            if step == 0 and intervention == "factual":
                compare_row(factual, pre, result, env)
                expected = anchor["expected"]
                if (transition_signature(result) != expected["transition"] or witness(env) != expected["post"]
                        or canonical_digest(snapshot_rng(env)) != expected["post_rng_sha256"]):
                    raise ValueError("Original command did not reproduce the factual outcome")
            if terminated or truncated:
                break

    if not rows:
        return None
    arrays = {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
    finished = bool(rows[-1]["terminated"] or rows[-1]["truncated"])
    status = ("simulator_truncation" if rows[-1]["truncated"] else "simulator_termination") if finished else (
        "horizon_exhausted" if horizon is not None and len(rows) == horizon else "incomplete"
    )
    identity = {
        "anchor_id": Path(path).name.removesuffix(".json.gz"),
        "intervention": intervention, "continuation": continuation, "horizon": horizon,
    }
    report = {
        **identity, **scenario, "branch_id": canonical_digest(identity),
        "scenario_group": f"crowdnav-h10-effective-seed-{scenario['effective_seed']}",
        "partition": "development", "initial_state_sha256": canonical_digest(initial),
        "initial_observation_sha256": initial["observation_sha256"], "initial_rng_sha256": initial_rng,
        "configuration_sha256": anchor["configuration_sha256"],
        "reconstruction_transitions": offset, "actual_branch_transitions": len(rows),
        "stop": status, "trajectory_fingerprint": fingerprint(arrays), "seconds": perf_counter() - started,
        "robot_visible_to_humans": anchor["configuration"]["env"]["robot"]["visible"],
    }
    views = sorted({h for h in (1, 5, 20) if h <= limit} | {limit})
    report["metrics"] = {str(h): metrics(arrays, initial, initial_humans, h, dt, discomfort_dist)
                         for h in views}
    return report, arrays


def metrics(arrays, initial, initial_humans, horizon, dt, discomfort_dist):
    n = min(horizon, len(arrays["action"]))
    first, last = arrays["pre_obs"][0], arrays["next_obs"][n-1]
    d0 = float(np.linalg.norm(first[:2] - first[4:6]))
    d1 = float(np.linalg.norm(last[:2] - last[4:6]))
    terminal = bool(arrays["terminated"][n-1])
    truncated = bool(arrays["truncated"][n-1])
    return {
        "steps": n, "success": bool(arrays["success"][n-1]),
        "sim_collision": bool(arrays["sim_collision"][:n].any()),
        "geometric_overlap": bool(arrays["geometric_overlap"][:n].any()) or initial["minimum_clearance"] < 0,
        "timeout": bool(arrays["timeout"][n-1]), "terminated": terminal, "truncated": truncated,
        "horizon_exhausted": n == horizon and not terminal and not truncated,
        "incomplete": n < horizon and not terminal and not truncated,
        "goal_progress_m": d0-d1, "normalized_goal_progress": (d0-d1)/max(d0, 1e-9),
        "minimum_clearance_m": min(initial["minimum_clearance"], float(np.min(arrays["minimum_clearance"][:n]))),
        "discomfort_seconds": float(np.count_nonzero(arrays["minimum_clearance"][:n] < discomfort_dist) * dt),
        "elapsed_seconds": n*dt,
        "path_length_m": float(np.linalg.norm(arrays["next_obs"][:n, :2]-arrays["pre_obs"][:n, :2], axis=1).sum()),
        "max_human_displacement_m": float(np.linalg.norm(
            arrays["human_state"][:n, :, :2] - initial_humans[:, :2], axis=-1,
        ).max()),
    }


def preference(left, right):
    if left["incomplete"] or right["incomplete"] or (
        left["steps"] != right["steps"] and (left["truncated"] or right["truncated"])
    ):
        return "uncertain"
    components = (("success", 1, 0), ("sim_collision", -1, 0), ("geometric_overlap", -1, 0),
                  ("minimum_clearance_m", 1, 0.05), ("goal_progress_m", 1, 0.05),
                  ("discomfort_seconds", -1, 0))
    signs = set()
    for metric, direction, tolerance in components:
        delta = direction * (float(left[metric])-float(right[metric]))
        if abs(delta) > tolerance:
            signs.add(1 if delta > 0 else -1)
    return {frozenset(): "tie", frozenset({1}): "preferred", frozenset({-1}): "dispreferred",
            frozenset({-1, 1}): "uncertain"}[frozenset(signs)]


def preference_pairs(rows):
    return [
        {"left": a["branch_id"], "right": b["branch_id"], "horizon": int(h),
         "preference": preference(a["metrics"][h], b["metrics"][h])}
        for a, b in combinations(rows, 2)
        if a["anchor_id"] == b["anchor_id"] and a["continuation"] == b["continuation"]
        for h in sorted(a["metrics"].keys() & b["metrics"].keys(), key=int)
    ]


def validate_partitions(rows):
    for field in ("anchor_id", "scenario_group", "initial_episode_sha256", "effective_seed"):
        owner = {}
        for row in rows:
            identity = row[field]
            role = row["partition"]
            if owner.setdefault(identity, role) != role:
                raise ValueError(f"Branch partition leakage: {field}")


def write_numeric(path, columns):
    stream = BytesIO()
    np.savez_compressed(stream, **columns)
    atomic_write_bytes(path, stream.getvalue())
    return file_sha256(path)


def load_numeric(path, expected):
    if file_sha256(path) != expected:
        raise ValueError("Branch shard SHA-256 mismatch")
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def relabel(arrays, reward_source):
    fn = load_reward_fn_from_code(reward_source)
    values = []
    for pre, action, after in zip(arrays["pre_obs"], arrays["action"], arrays["next_obs"], strict=True):
        fn.set_pre_obs(pre)
        values.append(_scalar_reward(fn(action, after)))
    return np.asarray(values, dtype=np.float64)


def copy_factual(root, target, anchor):
    episode_id = anchor["origin"]["episode_id"]
    parts = []
    for batch in iter_shards(root):
        mask = batch["episode_id"] == episode_id
        if mask.any():
            parts.append({k: v[mask] for k, v in batch.items() if k != "scenario_id"})
    if not parts:
        raise ValueError("Missing factual parent episode")
    parent = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
    return {
        "file": target.name, "sha256": write_numeric(target, parent), "transitions": len(parent["action"]),
        "complete": bool(parent["terminated"][-1] or parent["truncated"][-1]),
    }


def save_manifest(root, data):
    validate_partitions(data["branches"])
    write_json(root / "manifest.json", data)
