"""Opt-in recorded H10 runner. Without --record-transitions use the original CLI."""

import argparse
from hashlib import sha256
from math import hypot
from pathlib import Path
import sys

from stable_baselines3 import SAC
import torch

from card_plus.dataset import transition_archive
from card_plus.dataset.numeric_reward import compile_numeric_reward
from card_plus.dataset.provenance import file_sha256
from card_plus.dataset.scenario_isolation import CASE_SIZES, Reservation
from card_plus.dataset.transition_archive import EMPTY, open_recorder, read_json, write_json, writer_lock
from code_generation.self_reflection import crowdnav_sac_h10
from research.gate1_v3.phase_0_6.pilot_checkpoint import (
    PilotEnvironment, advance, fingerprint, resolve_identity, restore_checkpoint, save_checkpoint,
)


class TrainingObserver:
    """Capture the reward view before DummyVecEnv replaces a terminal observation."""

    def __init__(self, recorder):
        self.recorder = recorder
        self.previous = None

    def reset(self, env, observation):
        self.previous = observation.copy()

    def step(self, env, action, result):
        observation, reward, terminated, truncated, info = result
        if not env.reconstructing:
            sim = env.env.sim
            robot = sim.robot
            clearance = min(hypot(robot.px - h.px, robot.py - h.py) - robot.radius - h.radius
                            for h in sim.humans)
            step = self.recorder.step + 1
            self.recorder.append(
                training_step=step, episode_id=step - len(env.prefix) + 1,
                episode_step=len(env.prefix) - 1, scenario_case=env.start_case,
                effective_seed=sim.rand_seed, pre_obs=self.previous, action=action,
                executed_velocity=(robot.vx, robot.vy),
                next_obs=observation, simulator_reward=info["ground_truth_reward"],
                sac_reward=reward, terminated=terminated, truncated=truncated,
                success=bool(info["success"]), timeout=bool(info["timeout"]),
                sim_collision=bool(info["collided"]), geometric_overlap=clearance < 0,
                minimum_clearance=clearance,
            )
        self.previous = observation.copy()


def publish_checkpoint(model, root, identity, recorder):
    cursor = recorder.flush()
    if cursor["step"] != model.num_timesteps:
        raise ValueError("Recorded transition steps disagree with SAC checkpoint")
    path = root / "checkpoints" / f"step_{cursor['step']:012d}_{cursor['head'][:12]}"
    manifest = save_checkpoint(model, path, identity)
    if manifest["training_steps"] != cursor["step"]:
        raise ValueError("Checkpoint did not preserve the recorder boundary")
    write_json(root / "checkpoint_link.json", {
        "version": 1, "path": path.relative_to(root).as_posix(), "cursor": cursor,
        "checkpoint_sha256": file_sha256(path / "checkpoint.json"),
    })
    return path


def checkpoint_link(root):
    link = read_json(root / "checkpoint_link.json")
    path = (root / link["path"]).resolve()
    if (link["version"] != 1 or not path.is_relative_to((root / "checkpoints").resolve())
            or file_sha256(path / "checkpoint.json") != link["checkpoint_sha256"]
            or read_json(path / "checkpoint.json")["training_steps"] != link["cursor"]["step"]):
        raise ValueError("Invalid recorder/checkpoint link")
    return path, link["cursor"]


def run(args):
    until = args.steps if args.until is None else args.until
    if not 0 < until <= args.steps or min(args.checkpoint_every, args.shard_size, args.torch_threads) < 1:
        raise ValueError("Expected positive budgets and --until <= --steps")
    list(Reservation("train", args.seed, 0, args.steps + 1, CASE_SIZES["train"]).intervals())
    if args.resume and not args.out.is_dir():
        raise ValueError("Recorded run directory is missing on resume")
    if not args.resume:
        args.out.mkdir(parents=True, exist_ok=False)
    source = args.reward_file.read_text(encoding="utf-8") if args.reward_file else None
    reward_fn = compile_numeric_reward(source) if source is not None else None
    reward_sha = sha256((source if source is not None else "native simulator reward").encode()).hexdigest()
    torch.set_num_threads(args.torch_threads)
    torch.use_deterministic_algorithms(True)
    config = {
        "learner": "SB3 SAC/MlpPolicy defaults", "phase": "train", "task": "circle-crossing-v0",
        "human_num": 10, "seed": args.seed, "horizon": args.steps,
        "runner_sha256": file_sha256(__file__),
        "archive_sha256": file_sha256(transition_archive.__file__),
        "environment_adapter_sha256": file_sha256(crowdnav_sac_h10.__file__),
    }
    identity = resolve_identity(reward_sha, fingerprint(config), fingerprint(("train", args.seed, args.steps)))
    with writer_lock(args.out):
        train(args, until, reward_fn, config, identity)


def train(args, until, reward_fn, config, identity):
    link_path = args.out / "checkpoint_link.json"
    archive = args.out / "transitions"
    parent = None
    cursor = None
    if args.resume:
        if link_path.is_file():
            parent, cursor = checkpoint_link(args.out)
        elif (archive / "manifest.json").is_file():
            cursor = EMPTY
    env = PilotEnvironment("train", args.seed, reward_fn)
    try:
        if parent is not None:
            model = restore_checkpoint(parent, env, identity)
        else:
            model = SAC("MlpPolicy", env, seed=args.seed, device="cpu")
        if model.num_timesteps >= until:
            raise ValueError("Requested boundary must be after the current checkpoint")
        with open_recorder(archive, {**identity, "training_configuration": config},
                           shard_size=args.shard_size, resume_cursor=cursor) as recorder:
            observer = TrainingObserver(recorder)
            if parent is not None:
                observer.reset(env, env.previous_obs)
            env.reset_observer = observer.reset
            env.step_observer = observer.step
            while model.num_timesteps < until:
                boundary = min(until, (model.num_timesteps // args.checkpoint_every + 1) * args.checkpoint_every)
                advance(model, boundary, horizon=args.steps)
                saved = publish_checkpoint(model, args.out, identity, recorder)
                print(f"Recorded through step {boundary}, checkpoint {saved}", flush=True)
    finally:
        env.close()


def main():
    if "--record-transitions" not in sys.argv[1:] and not {"-h", "--help"}.intersection(sys.argv[1:]):
        crowdnav_sac_h10.main()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-transitions", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int, required=True, help="Fixed cumulative SAC horizon")
    parser.add_argument("--until", type=int, help="Stop cleanly and save at this cumulative training step")
    parser.add_argument("--checkpoint-every", type=int, default=50000)
    parser.add_argument("--shard-size", type=int, default=1024)
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--reward-file", type=Path)
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
