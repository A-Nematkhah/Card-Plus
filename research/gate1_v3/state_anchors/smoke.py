"""Bounded anchor checks and timing on flat CrowdNav H10."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv

from card_plus.dataset.training_transitions import TransitionArchive
from card_plus.dataset.transition_archive import write_json
from research.gate1_v3.phase_0_6.pilot_checkpoint import (
    PilotEnvironment, advance, fingerprint, replay_fingerprint, rng_state, simulator_fingerprint,
)
from research.gate1_v3.state_anchors.anchors import Capture, load_anchor
from research.gate1_v3.transition_recording.package_runner import PackageWriter
from research.gate1_v3.transition_recording.runner import TrainingObserver

SEED = 6440000


def attach(env, archive):
    writer = PackageWriter(archive, SEED)
    observer = TrainingObserver(writer)
    env.reset_observer, env.step_observer = observer.reset, observer.step
    return writer


def collect(root):
    env = PilotEnvironment("train", SEED)
    vec = DummyVecEnv([lambda: env])
    try:
        with TransitionArchive(
            root / "transitions", run_id="anchor-smoke",
            provenance={"reward_sha256": hashlib.sha256(b"native simulator reward").hexdigest()},
            shard_rows=128,
        ) as archive:
            writer = attach(env, archive)
            Capture(env, writer, root / "anchors", [0, 19, 95, 145, 196], terminal=True, max_clearance=0.1)
            vec.reset()
            for i in range(600):
                _, _, done, info = vec.step(np.zeros((1, 2), dtype=np.float32))
                if done[0] and info[0]["TimeLimit.truncated"]:
                    return i + 1
        raise ValueError("Smoke did not reach native timeout")
    finally:
        vec.close()


def verify_both_orders(root):
    paths = sorted((root / "anchors").glob("*.json.gz"))
    records = [(p, load_anchor(p)) for p in paths]
    pre, terminal = ("pre_transition", "terminal")
    matches = {
        "early": lambda a: a["kind"] == pre and a["offset"] == 0,
        "stochastic_human_update": lambda a: a["kind"] == pre and a["offset"] == 19,
        "middle": lambda a: a["kind"] == pre and a["offset"] == 95,
        "late": lambda a: a["kind"] == pre and a["offset"] == 145,
        "before_timeout": lambda a: a["kind"] == pre and a["expected"]["transition"]["truncated"],
        "near_collision": lambda a: a["kind"] == pre and a["expected"]["transition"]["collided"],
        "collision_terminal": lambda a: a["kind"] == terminal and a["expected"]["transition"]["collided"],
        "timeout_terminal": lambda a: a["kind"] == terminal and a["expected"]["transition"]["truncated"],
    }
    selected = {key: next(p for p, anchor in records if pred(anchor)) for key, pred in matches.items()}
    command = [sys.executable, "-m", "research.gate1_v3.state_anchors.anchors",
               "--torch-threads", "1", "--archive", str(root / "transitions"), "--anchor"]
    ordered = tuple(selected.values())
    runs = [json.loads(subprocess.check_output(command + [str(p) for p in order], text=True))
            for order in (ordered, ordered[::-1])]
    stable = [{k: v for k, v in row.items() if k != "seconds"} for row in runs[0]]
    assert stable == [{k: v for k, v in row.items() if k != "seconds"} for row in runs[1][::-1]]
    return {
        "cases": {k: p.name for k, p in selected.items()}, "runs": runs,
        "median_reconstruction_seconds": median(r["seconds"] for run in runs for r in run),
        "simulator_transitions": sum(r["simulator_transitions"] for run in runs for r in run),
        "archive_anchor_count": len(paths), "anchor_bytes": sum(p.stat().st_size for p in paths),
    }


def time_training(root, enabled):
    env = PilotEnvironment("train", SEED)
    model = SAC("MlpPolicy", env, seed=SEED, device="cpu",
                buffer_size=512, batch_size=16, learning_starts=20)
    started = perf_counter()
    try:
        with TransitionArchive(root / "transitions", run_id="timing", provenance={}, shard_rows=128) as archive:
            writer = attach(env, archive)
            if enabled:
                Capture(env, writer, root / "anchors", [0, 39, 79, 119, 159], terminal=True)
            advance(model, 256, horizon=256)
        elapsed = perf_counter() - started
        state = fingerprint((model.get_parameters(), model.log_ent_coef, replay_fingerprint(model.replay_buffer),
                             rng_state(), simulator_fingerprint(env), model._n_updates))
        return {"seconds": elapsed, "state": state,
                "anchors": len(list((root / "anchors").glob("*.json.gz")))}
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    recorded = collect(root)
    result = verify_both_orders(root)
    pairs = []
    for i, order in enumerate(((False, True), (True, False), (False, True))):
        pair = {str(on): time_training(root / f"trial_{i}_{on}", on) for on in order}
        assert pair["True"]["state"] == pair["False"]["state"]
        pairs.append(pair)
    result.update(recording_transitions=recorded, training_pairs=pairs,
                  training_transitions=3 * 2 * 256,
                  median_relative_overhead=median(p["True"]["seconds"] / p["False"]["seconds"] - 1 for p in pairs))
    write_json(root / "report.json", result)


if __name__ == "__main__":
    main()
