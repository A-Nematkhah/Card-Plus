"""Exact flat H10 anchor witnesses, backed by the permanent command archive."""

import argparse
from contextlib import contextmanager
import gzip
from hashlib import sha256
import json
from math import hypot
from pathlib import Path
import random
import re
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import rvo2
import torch

from card_plus.dataset.collision_semantics import COLLISION_SEMANTICS_VERSION
from card_plus.dataset.numeric_reward import compile_numeric_reward
from card_plus.dataset.provenance import file_sha256
from card_plus.dataset.scenario_isolation import canonical_digest
from card_plus.dataset import training_transitions
from card_plus.io_utils import atomic_write_bytes
from code_generation.self_reflection import crowdnav_sac_h10
from research.gate1_v3.phase_0_6 import pilot_checkpoint as checkpoint

VERSION = 1
HEX = re.compile(r"[0-9a-f]{64}")
NATIVE_GETTERS = (
    "getAgentPosition", "getAgentVelocity", "getAgentPrefVelocity", "getAgentRadius",
    "getAgentMaxNeighbors", "getAgentNeighborDist", "getAgentMaxSpeed",
    "getAgentTimeHorizon", "getAgentTimeHorizonObst",
)
COORDINATES = ("px", "py", "vx", "vy", "gx", "gy", "theta", "radius", "v_pref")
REPO = Path(__file__).resolve().parents[3]


def plain(value):
    if isinstance(value, SimpleNamespace):
        return plain(vars(value))
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def configuration(env):
    resolved = plain(env.env.config)
    # Agent construction and reset sample this value into the shared config.
    # Compare the realized value with the state witness instead of at construction.
    del resolved["orca"]["neighbor_dist"]
    return {
        "env": resolved, "max_episode_steps": env.env.max_episode_steps,
        "phase": env.env.sim.phase, "collision_semantics": COLLISION_SEMANTICS_VERSION,
        "software": checkpoint.resolve_identity(None, None, None),
        "native_orca_sha256": file_sha256(rvo2.__file__),
        "environment_adapter_sha256": file_sha256(crowdnav_sac_h10.__file__),
        "simulator_sources": {
            p.relative_to(REPO).as_posix(): file_sha256(p)
            for pattern in ("crowd_sim/envs/**/*.py", "crowd_nav/policy/*.py")
            for p in sorted((REPO / "CrowdNav_Prediction_AttnGraph").glob(pattern))
        },
    }


def native_policy_state(policy):
    native = getattr(policy, "sim", None)
    last = getattr(policy, "last_state", None)
    inspected = None
    if native is not None:
        inspected = [
            native.getGlobalTime(), native.getTimeStep(),
            [[getattr(native, getter)(i) for getter in NATIVE_GETTERS] + [
                [native.getAgentAgentNeighbor(i, j) for j in range(native.getAgentNumAgentNeighbors(i))],
                [native.getAgentORCALine(i, j) for j in range(native.getAgentNumORCALines(i))],
            ] for i in range(native.getNumAgents())],
        ]
    return plain({
        "name": policy.name, "last_state": last.to_flatten_list() if last is not None else None,
        "max_neighbors": getattr(policy, "max_neighbors", None), "radius": getattr(policy, "radius", None),
        "native": inspected,
    })


def clearance(env):
    sim = env.env.sim
    return min(hypot(sim.robot.px - h.px, sim.robot.py - h.py) - sim.robot.radius - h.radius
               for h in sim.humans)


def witness(env):
    sim = env.env.sim
    agents = (sim.robot, *sim.humans)
    physical = [[float(getattr(agent, key)) for key in COORDINATES] for agent in agents]
    return {
        "base_sha256": checkpoint.simulator_fingerprint(env),
        "observation_sha256": checkpoint.fingerprint(env.previous_obs),
        "physical_agents": physical,
        "policy_sha256": canonical_digest([native_policy_state(agent.policy) for agent in agents]),
        "case_counters": plain(sim.case_counter), "simulator_tick": int(sim.step_counter),
        "global_time": float(sim.global_time), "elapsed_steps": env.env._elapsed_steps,
        "realized_orca_neighbor_dist": float(env.env.config.orca.neighbor_dist),
        "minimum_clearance": clearance(env),
    }


def numpy_state():
    name, key, index, cached, value = np.random.get_state()
    if name != "MT19937":
        raise ValueError("Expected NumPy legacy MT19937 simulator RNG")
    return [key.tolist(), index, cached, value]


def restore_numpy(data):
    key, index, cached, value = data
    if len(key) != 624:
        raise ValueError("Invalid NumPy state")
    np.random.set_state(("MT19937", np.asarray(key, dtype=np.uint32), index, cached, value))


def generator_hosts(env):
    return (env, env.action_space, env.observation_space,
            env.env, env.env.action_space, env.env.observation_space)


def snapshot_rng(env):
    return {
        "python": plain(random.getstate()), "numpy": numpy_state(), "torch_cpu": torch.get_rng_state().tolist(),
        "gym": [plain(g.bit_generator.state) if (g := vars(host).get("_np_random")) else None
                for host in generator_hosts(env)],
        "gym_reset_seed": env._np_random_seed,
    }


def restore_snapshot(env, state):
    py = state["python"]
    random.setstate((py[0], tuple(py[1]), py[2]))
    restore_numpy(state["numpy"])
    torch.set_rng_state(torch.tensor(state["torch_cpu"], dtype=torch.uint8))
    for host, saved in zip(generator_hosts(env), state["gym"], strict=True):
        if saved is None:
            vars(host).pop("_np_random", None)
        else:
            if saved["bit_generator"] != "PCG64":
                raise ValueError("Unsupported independent Gym generator")
            # Explicit seed avoids system entropy without touching the process RNG.
            generator = np.random.Generator(np.random.PCG64(0))
            generator.bit_generator.state = saved
            host._np_random = generator
    env._np_random_seed = state["gym_reset_seed"]


def transition_signature(result):
    obs, reward, terminated, truncated, info = result
    return {
        "observation_sha256": checkpoint.fingerprint(obs),
        "reward": float(reward), "simulator_reward": float(info["ground_truth_reward"]),
        **{key: bool(info[key]) for key in ("collided", "success", "timeout")},
        "terminated": bool(terminated), "truncated": bool(truncated),
    }


def publish(root, document):
    payload = json.dumps(document, separators=(",", ":"), allow_nan=False).encode()
    key = sha256(payload).hexdigest()
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{key}.json.gz"
    if not path.exists():
        atomic_write_bytes(path, gzip.compress(payload, compresslevel=4, mtime=0))
    return path


class Capture:
    """Optional observer for a stock PilotEnvironment and supplied Step 3 writer."""

    def __init__(self, env, writer, root, steps, every=0, terminal=False, max_clearance=None):
        if env.env.sim.phase != "train" or env.human_num != 10:
            raise ValueError("Anchors only support flat training H10")
        self.env, self.writer, self.root = env, writer, Path(root)
        manifest, _ = training_transitions._read_manifest(writer.archive.root)
        self.run_id = manifest["run_id"]
        self.steps, self.every, self.terminal = frozenset(steps), every, terminal
        self.max_clearance = max_clearance
        self.config = configuration(env)
        self.origin = None
        self.rng_history = []
        self.reset_observer = env.reset_observer
        self.step = env.step
        env.reset_observer = self.on_reset
        env.step = self.on_step

    def on_reset(self, env, observation):
        if self.reset_observer:
            self.reset_observer(env, observation)
        sim = env.env.sim
        initial = witness(env)
        # With a resumed partial episode the beginning RNG history was not observed.
        self.origin = {
            "run_id": self.run_id, "first_training_step": self.writer.step,
            "episode_id": self.writer.archive.next_episode_id, "case": int(env.start_case),
            "nominal_seed": int(sim.thisSeed), "effective_seed": int(sim.rand_seed),
            "initial_state_sha256": canonical_digest(initial), "initial_counters": plain(sim.case_counter),
        }
        self.rng_history = []

    def on_step(self, action):
        if self.origin is None or self.env.reconstructing:
            return self.step(action)
        index = len(self.rng_history)
        selected = index in self.steps or (self.every and index % self.every == 0)
        if not selected and self.max_clearance is not None:
            selected = clearance(self.env) <= self.max_clearance
        step_rng = numpy_state()
        if selected:
            before = witness(self.env)
            anchor_rng = snapshot_rng(self.env)
        result = self.step(action)
        self.rng_history.append(step_rng)
        if selected or (self.terminal and any(result[2:4])):
            after = witness(self.env)
            expected = {"transition": transition_signature(result), "post": after,
                        "post_rng_sha256": canonical_digest(snapshot_rng(self.env))}
            common = {
                "version": VERSION, "origin": self.origin, "configuration": self.config,
                "configuration_sha256": canonical_digest(self.config),
                "recorded_action_sha256": checkpoint.fingerprint(np.asarray(action, dtype=np.float32)),
                "expected": expected,
            }
            if selected:
                publish(self.root, {**common, "kind": "pre_transition", "offset": index,
                                    "state": before, "rng": anchor_rng,
                                    "replay_numpy": self.rng_history[:-1]})
            if self.terminal and any(result[2:4]):
                publish(self.root, {**common, "kind": "terminal", "offset": index + 1,
                                    "state": after, "rng": snapshot_rng(self.env),
                                    "replay_numpy": self.rng_history})
        return result


def load_anchor(path):
    path = Path(path)
    key = path.name.removesuffix(".json.gz")
    raw = gzip.decompress(path.read_bytes())
    if not HEX.fullmatch(key) or sha256(raw).hexdigest() != key:
        raise ValueError("Anchor SHA-256 mismatch")
    anchor = json.loads(raw)
    offset = anchor.get("offset")
    if (anchor.get("version") != VERSION or anchor.get("kind") not in {"pre_transition", "terminal"}
            or type(offset) is not int or not 0 <= offset <= 200
            or offset != len(anchor.get("replay_numpy", []))
            or (anchor["kind"] == "terminal" and offset == 0)
            or canonical_digest(anchor["configuration"]) != anchor["configuration_sha256"]):
        raise ValueError("Invalid anchor manifest")
    return anchor


def archive_rows(root, anchor):
    manifest, _ = training_transitions._read_manifest(root)
    origin = anchor["origin"]
    if manifest["run_id"] != origin["run_id"]:
        raise ValueError("Archive identity does not match anchor")
    start = origin["first_training_step"]
    count = anchor["offset"] + (anchor["kind"] == "pre_transition")
    if start < 0 or start + count > manifest["rows"]:
        raise ValueError("Missing committed transition history or successor")
    rows = []
    for batch in training_transitions.iter_shards(root):
        for local in np.flatnonzero((batch["training_step"] >= start) & (batch["training_step"] < start + count)):
            rows.append({k: a[local] for k, a in batch.items()})
        if len(rows) == count:
            break
    scenario = f"circle-crossing-v0/H10/train/{origin['nominal_seed']}/{origin['case']}"
    if len(rows) != count or any(
        (row["training_step"], row["episode_step"], row["effective_seed"], row["episode_id"], row["scenario_id"])
        != (start + i, i, origin["effective_seed"], origin["episode_id"], scenario)
        for i, row in enumerate(rows)
    ):
        raise ValueError("Incomplete or inconsistent scenario/action history")
    if checkpoint.fingerprint(rows[-1]["action"].astype(np.float32)) != anchor["recorded_action_sha256"]:
        raise ValueError("Recorded action differs from anchor")
    return rows, manifest


def compare_row(row, before, result, env):
    obs, reward, terminated, truncated, info = result
    if (not np.array_equal(row["pre_obs"], before) or not np.array_equal(row["next_obs"], obs)
            or row["sac_reward"] != np.float32(reward)
            or row["simulator_reward"] != info["ground_truth_reward"]
            or (row["terminated"], row["truncated"]) != (terminated, truncated)
            or any(row[key] != bool(info[name]) for key, name in (
                ("sim_collision", "collided"), ("success", "success"), ("timeout", "timeout"),
            ))):
        raise ValueError("Reconstructed transition differs from recorded archive row")
    robot = env.env.sim.robot
    separation = clearance(env)
    if (separation != row["post_clearance"] or row["geometric_overlap"] != (separation < 0)
            or (row["applied_action_known"] and list(row["applied_action"]) != [robot.vx, robot.vy])):
        raise ValueError("Reconstructed geometry differs from recorded archive row")


@contextmanager
def reconstruct(path, archive, reward_source=None):
    """Yield the verified simulator state and restore the caller's RNG on exit."""
    anchor = load_anchor(path)
    rows, manifest = archive_rows(Path(archive), anchor)
    origin = anchor["origin"]
    sha = sha256((reward_source if reward_source is not None else "native simulator reward").encode()).hexdigest()
    if manifest["provenance"].get("reward_sha256") != sha:
        raise ValueError("Reward source differs from recorded run")
    caller_rng = checkpoint.rng_state()
    env = None
    try:
        reward = compile_numeric_reward(reward_source) if reward_source is not None else None
        env = checkpoint.PilotEnvironment("train", origin["nominal_seed"], reward)
        if configuration(env) != anchor["configuration"]:
            raise ValueError("Incompatible simulator configuration or runtime")
        env.env.sim.case_counter.update(origin["initial_counters"])
        env.env.sim.case_counter["train"] = origin["case"]
        env.reset()
        if env.env.sim.rand_seed != origin["effective_seed"] or canonical_digest(witness(env)) != origin["initial_state_sha256"]:
            raise ValueError("Initial simulator state differs")
        for i, state in enumerate(anchor["replay_numpy"]):
            restore_numpy(state)
            before = env.previous_obs
            result = env.step(rows[i]["action"].astype(np.float32))
            compare_row(rows[i], before, result, env)
            if any(result[2:4]) and not (anchor["kind"] == "terminal" and i == len(rows) - 1):
                raise ValueError("Episode terminated before anchor")
        if witness(env) != anchor["state"]:
            raise ValueError("Reconstructed physical, policy, or wrapper state differs")
        # Check simulator-side RNG before restoring learner-side differences.
        if anchor["kind"] == "terminal" and numpy_state() != anchor["rng"]["numpy"]:
            raise ValueError("Terminal NumPy state differs")
        restore_snapshot(env, anchor["rng"])
        if snapshot_rng(env) != anchor["rng"]:
            raise ValueError("Anchor RNG restoration differs")
        yield env, anchor, rows[-1], result if anchor["kind"] == "terminal" else None
    finally:
        if env is not None:
            env.close()
        checkpoint.restore_rng(caller_rng)


def verify(path, archive, reward_source=None):
    """Compare the reconstruction and the original recorded action without branching."""
    started = perf_counter()
    with reconstruct(path, archive, reward_source) as (env, anchor, row, result):
        if result is None:
            before = env.previous_obs
            result = env.step(row["action"].astype(np.float32))
            compare_row(row, before, result, env)
        if (transition_signature(result) != anchor["expected"]["transition"]
                or witness(env) != anchor["expected"]["post"]
                or canonical_digest(snapshot_rng(env)) != anchor["expected"]["post_rng_sha256"]):
            raise ValueError("Original transition, human policy state or post-transition RNG differs")
        return {"anchor": Path(path).name, "kind": anchor["kind"], "offset": anchor["offset"],
                "simulator_transitions": anchor["offset"] + (anchor["kind"] == "pre_transition"),
                "exact": True, "terminal": any(result[2:4]), "sim_collision": bool(result[4]["collided"]),
                "timeout": bool(result[4]["timeout"]), "seconds": perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--anchor", type=Path, nargs="+", required=True)
    parser.add_argument("--reward-file", type=Path)
    parser.add_argument("--torch-threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.torch_threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    source = args.reward_file.read_text(encoding="utf-8") if args.reward_file else None
    print(json.dumps([verify(p, args.archive, source) for p in args.anchor], indent=2))


if __name__ == "__main__":
    main()
