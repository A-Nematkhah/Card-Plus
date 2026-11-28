"""Exact CPU checkpoints for the single-environment Phase 0.6 SAC pilot."""

from copy import deepcopy
import gzip
import hashlib
from importlib.metadata import version
from io import BufferedReader, BufferedWriter
import json
from pathlib import Path
import pickle
import random
import subprocess
import sys
from time import perf_counter
from uuid import uuid4

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from card_plus.dataset.provenance import file_sha256
from code_generation.self_reflection.crowdnav_sac_h10 import SACEnvironment

SCHEMA_VERSION = 1
VEC_FIELDS = (
    "buf_obs", "buf_dones", "buf_rews", "buf_infos", "reset_infos", "_seeds", "_options", "actions",
)
MONITOR_FIELDS = (
    "rewards", "needs_reset", "episode_returns", "episode_lengths", "episode_times",
    "total_steps", "current_reset_info", "t_start",
)


def fingerprint(value):
    """Hash exact numeric bytes and structured state, independent of pickle memoization."""
    sha = hashlib.sha256()

    def add(part):
        if isinstance(part, torch.Tensor):
            add(part.detach().cpu().numpy())
        elif isinstance(part, np.ndarray):
            add((part.dtype.str, part.shape))
            sha.update(np.ascontiguousarray(part).tobytes())
        elif isinstance(part, dict):
            sha.update(b"{")
            for key, entry in part.items():
                add(key)
                add(entry)
            sha.update(b"}")
        elif isinstance(part, (tuple, list)):
            sha.update(b"[")
            for entry in part:
                add(entry)
            sha.update(b"]")
        elif isinstance(part, np.generic):
            add(np.asarray(part))
        else:
            sha.update(repr(part).encode("utf-8"))
            sha.update(b"\x00")

    add(value)
    return sha.hexdigest()


def rng_state():
    return {
        "python": random.getstate(), "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])


def resolve_identity(reward_sha, configuration_sha, manifest_sha):
    return {
        "reward_sha256": reward_sha,
        "configuration_sha256": configuration_sha,
        "scenario_manifest_sha256": manifest_sha,
        "repository_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "checkpoint_implementation_sha256": file_sha256(__file__),
        "runtime": {
            "python": sys.version,
            **{p: version(p) for p in ("numpy", "torch", "stable-baselines3", "gym", "gymnasium")},
            "threads": torch.get_num_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        },
    }


def simulator_fingerprint(env):
    sim = env.env.sim
    agents = [
        tuple(getattr(agent, field) for field in ("px", "py", "vx", "vy", "gx", "gy", "theta", "v_pref", "radius"))
        for agent in (sim.robot, *sim.humans)
    ]
    return fingerprint((
        sim.rand_seed, sim.case_counter, sim.global_time, sim.step_counter, agents,
        sim.last_human_states, sim.observed_human_ids, sim.potential, env.previous_obs,
    ))


class PilotEnvironment(SACEnvironment):
    """The deployed H10 environment with an action prefix for reconstructing hidden ORCA state."""

    def __init__(self, phase, seed, reward_fn=None, *, reset_observer=None, step_observer=None):
        super().__init__(phase, seed, reward_fn)
        self.reset_observer = reset_observer
        self.step_observer = step_observer
        self.prefix = []
        self.start_case = None
        self.reconstructing = False

    def reset(self, *, seed=None, options=None):
        sim = self.env.sim
        self.start_case = int(sim.case_counter[sim.phase])
        result = super().reset(seed=seed, options=options)
        self.prefix.clear()
        if self.reset_observer is not None:
            self.reset_observer(self, result[0])
        return result

    def step(self, action):
        result = super().step(action)
        self.prefix.append(np.asarray(action, dtype=np.float32).copy())
        if self.step_observer is not None:
            self.step_observer(self, action, result)
        return result


def components(model):
    vec = model.get_env()
    if type(vec) is not DummyVecEnv or vec.num_envs != 1 or type(vec.envs[0]) is not Monitor:
        raise ValueError("Pilot checkpoint requires one DummyVecEnv containing a Monitor")
    monitor = vec.envs[0]
    env = monitor.env
    if (type(env) is not PilotEnvironment or env.env.sim.phase != "train"
            or model.device.type != "cpu" or model.action_noise is not None or model.use_sde
            or model.n_steps != 1
            or model.train_freq.frequency != 1 or model.train_freq.unit.value != "step"
            or monitor.results_writer is not None or model._vec_normalize_env is not None):
        raise ValueError("Unsupported pilot continuation configuration")
    return vec, monitor, env


def advance(model, target, *, horizon, after_update=None):
    """Run SB3's one-step SAC training loop with one fixed cumulative schedule horizon."""
    vec, _, _ = components(model)
    if not model.num_timesteps < target <= horizon:
        raise ValueError("Invalid cumulative pilot training boundary")
    _, callback = model._setup_learn(horizon - model.num_timesteps, None, False, "pilot", False)
    callback.on_training_start(locals(), globals())
    while model.num_timesteps < target:
        rollout = model.collect_rollouts(
            vec, train_freq=model.train_freq, action_noise=None, callback=callback,
            learning_starts=model.learning_starts, replay_buffer=model.replay_buffer, log_interval=None,
        )
        if not rollout.continue_training:
            raise RuntimeError("Unexpected pilot callback stop")
        if model.num_timesteps > model.learning_starts and model.gradient_steps > 0:
            model.train(batch_size=model.batch_size, gradient_steps=model.gradient_steps)
        if after_update is not None:
            after_update(model)
    callback.on_training_end()


def save_checkpoint(model, directory, identity):
    """Save at a completed rollout/update boundary and publish by same-volume rename."""
    vec, monitor, env = components(model)
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError(directory)
    if env.start_case is None or model._last_obs is None or monitor.needs_reset:
        raise ValueError("Checkpoint requires a live post-rollout environment")
    state = rng_state()
    sim = env.env.sim
    payload = {
        "global_rng": state,
        "start_case": env.start_case, "this_seed": sim.thisSeed,
        "case_counter": dict(sim.case_counter), "effective_seed": sim.rand_seed,
        "prefix": env.prefix, "environment_digest": simulator_fingerprint(env),
        "monitor": {key: getattr(monitor, key) for key in MONITOR_FIELDS},
        "vector": {key: getattr(vec, key) for key in VEC_FIELDS},
        "gym_rng": {
            "env": env._np_random, "env_seed": env._np_random_seed,
            "action": env.action_space._np_random, "observation": env.observation_space._np_random,
            "model_action": model.action_space._np_random, "model_observation": model.observation_space._np_random,
            "inner_env_initialized": "_np_random" in vars(env.env),
            "inner_env": vars(env.env).get("_np_random"),
            "inner_action": vars(env.env.action_space).get("_np_random"),
            "inner_observation": vars(env.env.observation_space).get("_np_random"),
        },
    }
    staging = directory.with_name(f"{directory.name}.{uuid4().hex}.partial")
    staging.mkdir(parents=True)
    try:
        model.save(staging / "model.zip")
        with gzip.open(staging / "replay.pkl.gz", "wb", compresslevel=1) as stream:
            with BufferedWriter(stream) as buffered:
                model.save_replay_buffer(buffered)
        with (staging / "state.pkl").open("xb") as stream:
            pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
        manifest = {
            "version": SCHEMA_VERSION, "identity": identity,
            "training_steps": model.num_timesteps, "updates": model._n_updates,
            "schedule_horizon": model._total_timesteps,
            "files": {name: file_sha256(staging / name) for name in ("model.zip", "replay.pkl.gz", "state.pkl")},
        }
        (staging / "checkpoint.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staging.rename(directory)
        return manifest
    finally:
        restore_rng(state)


def restore_checkpoint(directory, env, identity):
    """Restore only a trusted pilot checkpoint, rejecting incomplete or incompatible state."""
    directory = Path(directory)
    manifest = json.loads((directory / "checkpoint.json").read_text(encoding="utf-8"))
    names = {"model.zip", "replay.pkl.gz", "state.pkl"}
    if (manifest.get("version") != SCHEMA_VERSION or manifest.get("identity") != identity
            or set(manifest.get("files", {})) != names):
        raise ValueError("Incompatible pilot checkpoint version, identity or file inventory")
    for name, expected in manifest["files"].items():
        if not (directory / name).is_file() or file_sha256(directory / name) != expected:
            raise ValueError(f"Missing or corrupt pilot checkpoint file: {name}")
    with (directory / "state.pkl").open("rb") as stream:
        payload = pickle.load(stream)
    vec = DummyVecEnv([lambda: Monitor(env)])
    model = SAC.load(directory / "model.zip", env=vec, device="cpu", force_reset=False)
    _, monitor, _ = components(model)
    with gzip.open(directory / "replay.pkl.gz", "rb") as stream:
        with BufferedReader(stream) as buffered:
            model.load_replay_buffer(buffered)
    if (model.num_timesteps, model._n_updates, model._total_timesteps) != (
        manifest["training_steps"], manifest["updates"], manifest["schedule_horizon"],
    ):
        raise ValueError("Pilot checkpoint counters do not match")
    sim = env.env.sim
    sim.thisSeed = payload["this_seed"]
    sim.case_counter.update(payload["case_counter"])
    sim.case_counter["train"] = payload["start_case"]
    env.reconstructing = True
    try:
        env.reset()
        for action in payload["prefix"]:
            _, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                raise ValueError("Unexpected termination during pilot checkpoint reconstruction")
    finally:
        env.reconstructing = False
    if (sim.rand_seed != payload["effective_seed"]
            or simulator_fingerprint(env) != payload["environment_digest"]
            or model._last_obs is None or not np.array_equal(env.previous_obs, model._last_obs[0])):
        raise ValueError("Pilot checkpoint simulator reconstruction differs")
    for key, value in payload["monitor"].items():
        setattr(monitor, key, value)
    for key, value in payload["vector"].items():
        setattr(vec, key, value)
    state = payload["gym_rng"]
    env._np_random = state["env"]
    env._np_random_seed = state["env_seed"]
    env.action_space._np_random = state["action"]
    env.observation_space._np_random = state["observation"]
    model.action_space._np_random = state["model_action"]
    model.observation_space._np_random = state["model_observation"]
    if state["inner_env_initialized"]:
        env.env._np_random = state["inner_env"]
    env.env.action_space._np_random = state["inner_action"]
    env.env.observation_space._np_random = state["inner_observation"]
    restore_rng(payload["global_rng"])
    return model


def isolated_evaluation(model, evaluator):
    """Run an evaluation on fresh environments without advancing training RNGs."""
    state = rng_state()
    before = simulator_fingerprint(components(model)[2])
    training_mode = model.policy.training
    started = perf_counter()
    try:
        value = evaluator()
    finally:
        model.policy.set_training_mode(training_mode)
        restore_rng(state)
    if simulator_fingerprint(components(model)[2]) != before:
        raise RuntimeError("Evaluation mutated the live pilot training environment")
    return value, perf_counter() - started


def replay_fingerprint(buffer):
    stop = buffer.buffer_size if buffer.full else buffer.pos
    return fingerprint((buffer.pos, buffer.full, [
        deepcopy(getattr(buffer, name)[:stop])
        for name in ("observations", "next_observations", "actions", "rewards", "dones", "timeouts")
    ]))

def evaluate_pilot(model, seed, episodes, *, reset_observer=None):
    """Evaluate native task outcomes and geometric diagnostics on separate validation cases."""
    from card_plus.dataset.recorder import min_separation
    from card_plus.dataset.scenarios import snapshot_agents

    def run():
        env = PilotEnvironment("val", seed, reset_observer=reset_observer)
        rows = []
        try:
            for _ in range(episodes):
                obs, _ = env.reset()
                initial = float(np.linalg.norm(obs[:2] - obs[4:6]))
                travel = 0.0
                overlaps = discomfort = steps = 0
                minimum = float("inf")
                task_return = 0.0
                while True:
                    action, _ = model.predict(obs, deterministic=True)
                    next_obs, reward, terminated, truncated, info = env.step(action)
                    travel += float(np.linalg.norm(next_obs[:2] - obs[:2]))
                    obs = next_obs
                    separation = min_separation(*snapshot_agents(env.env.sim))
                    minimum = min(minimum, separation)
                    overlaps += separation < 0
                    discomfort += separation < env.env.config.reward.discomfort_dist
                    task_return += reward
                    steps += 1
                    if terminated or truncated:
                        break
                dt = env.env.config.env.time_step
                final = float(np.linalg.norm(obs[:2] - obs[4:6]))
                rows.append({
                    "effective_seed": int(env.env.sim.rand_seed),
                    "success": bool(info["success"]), "collision": bool(info["collided"]),
                    "timeout": bool(info["timeout"]), "terminated": terminated, "truncated": truncated,
                    "normalized_goal_progress": (initial - final) / max(initial, 1e-9),
                    "discomfort_steps": int(discomfort), "discomfort_seconds": float(discomfort * dt),
                    "geometric_overlap_steps": int(overlaps), "minimum_clearance_m": minimum,
                    "navigation_seconds": steps * dt if info["success"] else None,
                    "path_efficiency": initial / travel if travel and info["success"] else None,
                    "steps": steps, "simulator_return": task_return,
                })
        finally:
            env.close()
        return rows

    return isolated_evaluation(model, run)
