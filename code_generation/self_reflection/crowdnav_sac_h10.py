"""Train and evaluate a plain SAC baseline on flat CrowdNav."""

import argparse
import gzip
import hashlib
from io import BufferedReader, BufferedWriter
import json
from time import perf_counter
from collections import Counter
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC

from card_plus.dataset.recorder import step_circle_gt
from card_plus.dataset.numeric_reward import compile_numeric_reward
from card_plus.dataset.rescore import _scalar_reward
from card_plus.dataset.scenario_isolation import CASE_SIZES, Reservation, check_configured_protocol, check_isolation
from code_generation.self_reflection.crowdnav_env_utils import MAX_HUMANS_PAD, make_crowdnav_env

DEFAULT_HUMAN_NUM = 10


class SACEnvironment(gym.Env):
    def __init__(self, phase, seed, reward_fn=None, *, human_num=DEFAULT_HUMAN_NUM):
        self.human_num = human_num
        self.env = make_crowdnav_env("circle-crossing-v0", {"human_num": human_num})
        self.env.sim.phase = phase
        self.env.seed(seed)
        self.reward_fn = reward_fn
        obs = self.env.observation_space
        action = self.env.action_space
        self.observation_space = gym.spaces.Box(obs.low, obs.high, dtype=obs.dtype)
        self.action_space = gym.spaces.Box(action.low, action.high, dtype=action.dtype)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.env.seed(seed)
        obs = self.env.reset()
        if len(self.env.sim.humans) != self.human_num:
            raise RuntimeError(f"Expected exactly {self.human_num} pedestrians")
        self.previous_obs = obs
        return obs, {}

    def step(self, action):
        if self.env.sim.phase == "val":
            obs, reward, done, info = step_circle_gt(self.env, action)
        else:
            obs, reward, done, info = self.env.step(action)
        if self.reward_fn is not None:
            reward = _scalar_reward(self.reward_fn(self.previous_obs, action, obs))
        self.previous_obs = obs
        truncated = done and bool(info["timeout"]) and not (info["success"] or info["collided"])
        return obs, reward, done and not truncated, truncated, info

    def close(self):
        self.env.close()


def evaluate(model, seed, episodes, phase, *, human_num=DEFAULT_HUMAN_NUM):
    # CrowdNav resets NumPy's global RNG when it generates a scenario.
    random_state = np.random.get_state()
    env = None
    counts = Counter()
    arrival_times = []
    try:
        env = SACEnvironment(phase, seed, human_num=human_num)
        for _ in range(episodes):
            obs, _ = env.reset()
            steps = 0
            while True:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, info = env.step(action)
                steps += 1
                if terminated or truncated:
                    outcome = next((key for key in ("success", "collided", "timeout") if info[key]), "other")
                    counts[outcome] += 1
                    if outcome == "success":
                        arrival_times.append(steps * float(env.env.config.env.time_step))
                    break
    finally:
        if env is not None:
            env.close()
        np.random.set_state(random_state)
    return {
        "outcomes": dict(counts),
        "success_rate": counts["success"] / episodes,
        "collision_rate": counts["collided"] / episodes,
        "mean_success_time_seconds": float(np.mean(arrival_times)) if arrival_times else None,
        "median_success_time_seconds": float(np.median(arrival_times)) if arrival_times else None,
        "success_within_20s_rate": sum(seconds <= 20 for seconds in arrival_times) / episodes,
    }


def write_report(path, report):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def checkpoint(model, directory, report):
    # A directory becomes visible to resume only after all three files exist.
    staging = directory.with_name(directory.name + ".partial")
    staging.mkdir(exist_ok=True)
    model.save(staging / "model.zip")
    with gzip.open(staging / "replay.pkl.gz", "wb", compresslevel=1) as replay:
        with BufferedWriter(replay) as stream:
            model.save_replay_buffer(stream)
    write_report(staging / "report.json", report)
    staging.rename(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--human-num", type=int, default=DEFAULT_HUMAN_NUM, help="Number of pedestrians")
    parser.add_argument("--steps", type=int, default=3000, help="Total target steps, including resumed steps")
    parser.add_argument("--eval-every", type=int, default=50_000)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval-seed", type=int, default=10001)
    parser.add_argument("--eval-phase", choices=("val", "test"), default="test")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--reward-file", type=Path)
    args = parser.parse_args()
    if min(args.steps, args.eval_every, args.eval_episodes, args.torch_threads) < 1:
        parser.error("step counts, evaluation counts and threads must be positive")
    if not 1 <= args.human_num <= MAX_HUMANS_PAD:
        parser.error(f"--human-num must be between 1 and {MAX_HUMANS_PAD}")
    if args.eval_episodes > CASE_SIZES[args.eval_phase]:
        parser.error("Evaluation episode count would wrap and reuse cases")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but PyTorch cannot use it")

    settings = {
        "train_seed": args.seed, "eval_seed": args.eval_seed,
        "eval_episodes": args.eval_episodes, "eval_phase": args.eval_phase, "human_num": args.human_num,
    }
    reward_fn = None
    if args.reward_file is not None:
        source = args.reward_file.read_text(encoding="utf-8")
        reward_fn = compile_numeric_reward(source)
        settings["reward_sha256"] = hashlib.sha256(source.encode("utf-8")).hexdigest()
    checkpoints = args.out / "checkpoints"
    previous = None
    if args.resume:
        candidates = sorted(
            p for p in checkpoints.glob("step_*")
            if p.name.removeprefix("step_").isdigit()
            and all((p / name).is_file() for name in ("model.zip", "replay.pkl.gz", "report.json"))
        )
        if not candidates:
            parser.error("no complete checkpoint found in --out")
        previous = candidates[-1]
        report = json.loads((previous / "report.json").read_text(encoding="utf-8"))
        if any(report.get(key) != value for key, value in settings.items()) or (
            report.get("reward_sha256") != settings.get("reward_sha256")
        ):
            parser.error("resume requires the original training and evaluation settings")
        history = report["history"]
        best = report["best"]
        if args.steps < history[-1]["steps"]:
            parser.error("--steps is a total target and cannot precede the checkpoint")
    role = "validation" if args.eval_phase == "val" else "final"
    next_case = report["next_train_case"] if previous else 0
    completed_steps = history[-1]["steps"] if previous else 0
    partitions = {
        "train": [Reservation("train", args.seed, 0, args.steps + 1, CASE_SIZES["train"]),
                  Reservation("train", args.seed, next_case, args.steps - completed_steps + 1,
                              CASE_SIZES["train"])],
        role: [Reservation(args.eval_phase, args.eval_seed, 0, args.eval_episodes, CASE_SIZES[args.eval_phase])],
    }
    try:
        check_isolation(partitions)
        check_configured_protocol(args.human_num, "with_random", partitions)
    except ValueError as exc:
        parser.error(str(exc))
    if previous is None:
        args.out.mkdir(parents=True, exist_ok=False)
        checkpoints.mkdir()
        history = []
        best = None

    torch.set_num_threads(args.torch_threads)
    train_env = SACEnvironment("train", args.seed, reward_fn, human_num=args.human_num)
    try:
        if previous is None:
            model = SAC("MlpPolicy", train_env, device=args.device, seed=args.seed, verbose=1)
        else:
            train_env.env.sim.case_counter["train"] = report["next_train_case"]
            model = SAC.load(previous / "model.zip", env=train_env, device=args.device)
            with gzip.open(previous / "replay.pkl.gz", "rb") as replay:
                with BufferedReader(replay) as stream:
                    model.load_replay_buffer(stream)
        while model.num_timesteps < args.steps:
            before = model.num_timesteps
            target = min(args.steps, (before // args.eval_every + 1) * args.eval_every)
            started = perf_counter()
            model.learn(total_timesteps=target - before, reset_num_timesteps=False, log_interval=5)
            trained = perf_counter()
            metrics = evaluate(model, args.eval_seed, args.eval_episodes, args.eval_phase, human_num=args.human_num)
            current = {
                "steps": model.num_timesteps, **metrics,
                "train_seconds": trained - started,
                "eval_seconds": perf_counter() - trained,
                "device": str(model.device), "torch_threads": args.torch_threads,
            }
            directory = checkpoints / f"step_{model.num_timesteps:012d}"
            current["checkpoint"] = (directory / "model.zip").relative_to(args.out).as_posix()
            if best is None or (current["success_rate"], -current["collision_rate"]) > (
                best["success_rate"], -best["collision_rate"]
            ):
                best = current
            history.append(current)
            report = {
                "algorithm": "SAC/MlpPolicy", "predictor": "none",
                "reward": "generated" if reward_fn is not None else "simulator", **settings, **metrics,
                "training_steps": model.num_timesteps, "history": history, "best": best,
                "next_train_case": train_env.env.sim.case_counter["train"],
            }
            checkpoint(model, directory, report)
            write_report(args.out / "report.json", report)
            if previous is not None:
                # Keep historical models for evaluation, and replay only for latest resume.
                (previous / "replay.pkl.gz").unlink(missing_ok=True)
            previous = directory
            print(json.dumps(current), flush=True)
        write_report(args.out / "report.json", report)
    finally:
        train_env.close()


if __name__ == "__main__":
    main()
