"""Run the fixed-budget CrowdNav PPO reference experiment."""

import argparse
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import torch

from code_generation.self_reflection.crowdnav_ppo_train import (
    _eval_episodes,
    load_policy_adapter,
    read_checkpoint_meta,
    train_ppo,
)
from code_generation.self_reflection.utils import set_seed_everywhere

TASK = "circle-crossing-v0"
TRAIN_SEED = 1
EVAL_SEED = 1001
TRAIN_STEPS = 3_000
EVAL_EPISODES = 20
MAX_EPISODE_STEPS = 200


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="New directory for the checkpoint and report")
    args = parser.parse_args()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)

    os.environ["CARD_DEVICE"] = "cpu"
    os.environ["CARD_GST"] = "0"
    torch.set_num_threads(1)
    set_seed_everywhere(TRAIN_SEED)

    started = perf_counter()
    _, _, checkpoint = train_ppo(
        task_name=TASK,
        seed=TRAIN_SEED,
        total_steps=TRAIN_STEPS,
        use_ground_truth_reward=True,
        reward_code=None,
        save_dir=str(output),
        final_eval_episodes=0,
        max_episode_steps=MAX_EPISODE_STEPS,
    )
    trained = perf_counter()
    metadata = read_checkpoint_meta(checkpoint)
    if not metadata.get("complete") or metadata.get("steps") != TRAIN_STEPS:
        raise RuntimeError(f"Unexpected training completion metadata: {metadata}")

    set_seed_everywhere(EVAL_SEED)
    model, env = load_policy_adapter(
        checkpoint, task_name=TASK, seed=EVAL_SEED,
        phase="test", max_episode_steps=MAX_EPISODE_STEPS,
    )
    try:
        metrics = _eval_episodes(model.actor_critic, env, model.device, model.algo_args, EVAL_EPISODES)
    finally:
        env.close()
    finished = perf_counter()

    successes = metrics["successes"].astype(int).ravel()
    collisions = metrics["collided"].astype(int).ravel()
    lengths = metrics["ep_lengths"].astype(int).ravel()
    report = {
        "task": TASK,
        "algorithm": "PPO/selfAttn_merge_srnn",
        "reward": "simulator",
        "prediction": "const_vel",
        "device": "cpu",
        "torch_threads": 1,
        "train_seed": TRAIN_SEED,
        "eval_seed": EVAL_SEED,
        "eval_phase": "test",
        "max_episode_steps": MAX_EPISODE_STEPS,
        "training_step_budget": TRAIN_STEPS,
        "training_steps": metadata["steps"],
        "training_seconds": trained - started,
        "evaluation_seconds": finished - trained,
        "total_seconds": finished - started,
        "eval_episodes": EVAL_EPISODES,
        "success_count": int(successes.sum()),
        "collision_count": int(collisions.sum()),
        "success_rate": float(successes.mean()),
        "collision_rate": float(collisions.mean()),
        "evaluation_steps": int(lengths.sum()),
        "episode_successes": successes.tolist(),
        "episode_collisions": collisions.tolist(),
        "episode_lengths": lengths.tolist(),
        "versions": {"python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__},
        "checkpoint": Path(checkpoint).name,
    }
    (output / "baseline_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
