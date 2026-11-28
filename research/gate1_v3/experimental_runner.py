"""Run opt-in recorded SAC trials and isolated, per-case development evaluation."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, time
from uuid import uuid4

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.logger import configure
import torch

from card_plus.dataset.numeric_reward import compile_numeric_reward
from card_plus.dataset.provenance import file_sha256
from card_plus.dataset.scenario_isolation import CASE_SIZES, Reservation, canonical_digest, check_isolation
from card_plus.dataset.training_transitions import TransitionArchive
from card_plus.dataset.transition_archive import writer_lock
from card_plus.io_utils import atomic_write_bytes
from code_generation.self_reflection.crowdnav_sac_h10 import SACEnvironment
from research.gate1_v3.learnability_step8 import evidence
from research.gate1_v3.offline_benchmark.registry import read, write
from research.gate1_v3.phase_0_6.pilot_checkpoint import (
    PilotEnvironment, advance, isolated_evaluation, resolve_identity, restore_checkpoint,
)
from research.gate1_v3.state_anchors.anchors import Capture, restore_numpy
from research.gate1_v3.transition_recording.package_runner import PackageWriter
from research.gate1_v3.transition_recording.runner import TrainingObserver, checkpoint_link, publish_checkpoint


def settings(path):
    cfg = read(path)
    if (cfg.get("version") != 1 or cfg["selection"] not in ("seeded", "legacy")
            or cfg["role"] != "development" or cfg["torch_threads"] != 2
            or len(set(cfg["seeds"])) != 2
            or not all(type(cfg[k]) is bool for k in ("counterfactual", "learnability", "sac_targets", "record_transitions"))
            or not 0 <= cfg["anchor_every"] < 200 or cfg["shard_size"] < 1 or cfg["selection_seed"] < 0
            or (cfg["anchor_every"] and not cfg["record_transitions"])
            or cfg["max_training_steps"] < 1 or cfg["max_evaluation_steps"] < 1 or cfg["max_wall_seconds"] < 1):
        raise ValueError("Invalid experimental H10 development configuration")
    return cfg


def isolation(seeds, val_seed, test_seed, args, dataset_roots):
    partitions = {
        "train": [Reservation("train", s, 0, args.final_steps + 1, CASE_SIZES["train"]) for s in seeds],
        "validation": [Reservation("val", val_seed, 0, args.eval_episodes, 100)],
        "final": [Reservation("test", test_seed, 0, args.eval_episodes, 500)],
        "development": [Reservation(s["phase"], s["this_seed"], s["test_case"], 1, CASE_SIZES[s["phase"]])
                        for root in dataset_roots for s in read(root / "manifest.json")["scenarios"]],
    }
    intervals = check_isolation(partitions)
    reserved = read(evidence.PILOT / "scenario_manifest.json")
    excluded = reserved["locked_final"]["effective_intervals"] + [
        r for role in ("train", "validation", "calibration") for r in reserved["effective_seed_intervals"][role]
    ]
    # The sealed Step 9.1 roles are excluded by their published ranges, without reading endpoint payloads.
    excluded.extend([[15002000, 15502000], [16002000, 16502000], [17000000, 17000099],
                     [18000000, 18000099], [19000000, 19000099]])
    for artifact, key in (("coverage_step7/dataset.v1/manifest.json", "scenarios"),
                          ("branching_mvp/example/manifest.json", "branches")):
        excluded.extend([r["effective_seed"]] * 2 for r in read(evidence.RESEARCH / artifact)[key])
    for role in ("train", "validation", "final"):
        if any(max(lo, a) <= min(hi, b) for lo, hi in intervals[role] for a, b in excluded):
            raise ValueError(f"Experimental {role} overlaps a protected or previously collected scenario interval")
    train = [list(r.intervals()) for r in partitions["train"]]
    if any(max(lo, a) <= min(hi, b) for lo, hi in train[0] for a, b in train[1]):
        raise ValueError("Experimental learner reservations overlap")
    return intervals


def evaluate_cases(model, seed, episodes, phase, *, deadline=None):
    """Same deterministic SAC policy and task outcome ordering as the dedicated runner."""
    callers = np.random.get_state()
    env = SACEnvironment(phase, seed)
    rows = []
    try:
        for _ in range(episodes):
            obs, _ = env.reset()
            initial = sha256(obs.astype("<f4").tobytes()).hexdigest()
            steps = 0
            while True:
                if deadline is not None and time() >= deadline:
                    raise RuntimeError("Experimental evaluation wall budget exhausted")
                action, _ = model.predict(obs, deterministic=True)
                obs, _, terminal, truncated, info = env.step(action)
                steps += 1
                if terminal or truncated:
                    outcome = next((k for k in ("success", "collided", "timeout") if info[k]), "other")
                    rows.append({"effective_seed": env.env.sim.rand_seed, "observation_sha256": initial,
                                 "outcome": outcome, "terminated": terminal, "truncated": truncated, "steps": steps,
                                 "arrival_seconds": steps * float(env.env.config.env.time_step) if outcome == "success" else None})
                    break
    finally:
        env.close()
        np.random.set_state(callers)
    outcomes = Counter(r["outcome"] for r in rows)
    arrivals = [r["arrival_seconds"] for r in rows if r["arrival_seconds"] is not None]
    return {"outcomes": dict(outcomes), "success_rate": outcomes["success"] / episodes,
            "collision_rate": outcomes["collided"] / episodes,
            "mean_success_time_seconds": float(np.mean(arrivals)) if arrivals else None,
            "median_success_time_seconds": float(np.median(arrivals)) if arrivals else None,
            "success_within_20s_rate": sum(t <= 20 for t in arrivals) / episodes,
            "cases": rows, "simulator_transitions": sum(r["steps"] for r in rows)}


def recorded_trial(args):
    cfg = settings(args.config)
    if not cfg["record_transitions"] or not 0 < args.until <= args.horizon or args.eval_every < 1:
        raise ValueError("Incompatible recorded trial request")
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    source = args.reward.read_text(encoding="utf-8")
    reward_hash = sha256(source.encode()).hexdigest()
    identity = resolve_identity(reward_hash, canonical_digest({
        "settings": cfg, "schedule": [args.horizon, args.eval_every], "evaluation": [args.val_seed, args.eval_episodes],
        "source": file_sha256(__file__),
    }), canonical_digest({"train": args.seed, "validation": args.val_seed, "cases": args.eval_episodes}))
    report_path = root / "report.json"
    with writer_lock(root):
        history = read(report_path)["history"] if report_path.exists() else []
        if (root / "checkpoint_link.json").exists():
            parent, cursor = checkpoint_link(root)
            token = cursor["package_token"]
            run_id = token["run_id"]
        else:
            parent, token, run_id = None, None, uuid4().hex
        with TransitionArchive(root / "transitions", run_id=run_id, provenance=identity,
                               shard_rows=cfg["shard_size"], resume_token=token) as archive:
            env = PilotEnvironment("train", args.seed, compile_numeric_reward(source))
            try:
                episode = None
                if parent:
                    episode = read_episode_rng(root, cursor)
                    model = restore_recorded_checkpoint(parent, env, identity, episode)
                else:
                    model = SAC("MlpPolicy", env, seed=args.seed, device="cpu")
                writer = PackageWriter(archive, args.seed)
                if model.num_timesteps != writer.step or model.num_timesteps > args.until:
                    raise ValueError("Recorded checkpoint and horizon differ")
                # A fresh CSV segment on each resume preserves prior optimization evidence.
                model.set_logger(configure(str(root / "optimization" / f"{writer.step}_{uuid4().hex}"), ["csv"]))
                observer = TrainingObserver(writer)
                if parent:
                    observer.reset(env, env.previous_obs)
                env.reset_observer, env.step_observer = observer.reset, observer.step
                capture = Capture(env, writer, root / "anchors", [], every=cfg["anchor_every"])
                if episode:
                    capture.origin, capture.rng_history = episode["origin"], episode["states"]

                def publish(point, train_seconds):
                    if any(r["steps"] == model.num_timesteps for r in history):
                        return
                    observation, seconds = isolated_evaluation(
                        model, lambda: evaluate_cases(model, args.val_seed, args.eval_episodes, "val"),
                    )
                    model.logger.dump(model.num_timesteps)
                    history.append({**observation, "steps": model.num_timesteps, "checkpoint": str(point.relative_to(root) / "model.zip"),
                                    "checkpoint_sha256": file_sha256(point / "model.zip"), "gradient_updates": model._n_updates,
                                    "train_seconds": train_seconds, "eval_seconds": seconds})
                    write(report_path, {"reward_sha256": reward_hash, "training_steps": model.num_timesteps, "history": history})

                if parent:
                    publish(parent, None)
                while model.num_timesteps < args.until:
                    boundary = min(args.until, (model.num_timesteps // args.eval_every + 1) * args.eval_every)
                    start = perf_counter()
                    advance(model, boundary, horizon=args.horizon)
                    write_episode_rng(root, writer.flush(), capture)
                    publish(publish_checkpoint(model, root, identity, writer), perf_counter() - start)
            finally:
                env.close()


def episode_rng_path(root, cursor):
    return root / "episode_rng" / f"{cursor['step']:012d}_{cursor['head']}.json.gz"


def write_episode_rng(root, cursor, capture):
    if capture.origin is None or len(capture.rng_history) != len(capture.env.prefix):
        raise ValueError("Missing pre-step simulator RNG history at checkpoint")
    episode = {"version": 1, "cursor": cursor, "origin": capture.origin, "states": capture.rng_history}
    raw = json.dumps(episode, separators=(",", ":"), allow_nan=False).encode()
    path = episode_rng_path(root, cursor)
    path.parent.mkdir(exist_ok=True)
    blob = gzip.compress(raw, mtime=0)
    atomic_write_bytes(path, sha256(blob).hexdigest().encode("ascii") + b"\n" + blob)


def read_episode_rng(root, cursor):
    checksum, blob = episode_rng_path(root, cursor).read_bytes().split(b"\n", 1)
    if sha256(blob).hexdigest().encode("ascii") != checksum:
        raise ValueError("Corrupt checkpoint simulator RNG history")
    episode = json.loads(gzip.decompress(blob))
    if episode["version"] != 1 or episode["cursor"] != cursor or (
        episode["origin"]["first_training_step"] + len(episode["states"]) != cursor["step"]
    ):
        raise ValueError("Checkpoint simulator RNG history is incompatible with archive")
    return episode


def restore_recorded_checkpoint(parent, env, identity, episode):
    # After learning starts, SB3 samples its replay buffer using the same NumPy
    # RNG as the simulator. Replay the observed pre-step RNG without new draws.
    original_step = env.step
    states = iter(episode["states"])

    def replay_step(action):
        state = next(states, None)
        if state is None:
            raise ValueError("Checkpoint simulator RNG history is incomplete")
        restore_numpy(state)
        return original_step(action)

    env.step = replay_step
    try:
        model = restore_checkpoint(parent, env, identity)
    finally:
        env.step = original_step
    if next(states, None) is not None or env.env.sim.rand_seed != episode["origin"]["effective_seed"]:
        raise ValueError("Checkpoint simulator history did not match the reconstructed episode")
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "out", "reward"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("seed", "until", "horizon", "eval-every", "eval-episodes", "val-seed"):
        parser.add_argument(f"--{name}", type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    recorded_trial(args)


if __name__ == "__main__":
    main()
