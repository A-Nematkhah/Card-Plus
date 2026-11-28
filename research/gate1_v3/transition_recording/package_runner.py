"""Explicit opt-in runner for the supplied Step 3 package format."""

import argparse
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import numpy as np
from stable_baselines3 import SAC
import torch

from card_plus.dataset import training_transitions
from card_plus.dataset.numeric_reward import compile_numeric_reward
from card_plus.dataset.provenance import file_sha256
from card_plus.dataset.scenario_isolation import CASE_SIZES, Reservation, check_configured_protocol
from card_plus.dataset.transition_archive import read_json, writer_lock
from code_generation.self_reflection import crowdnav_sac_h10
from research.gate1_v3.phase_0_6.pilot_checkpoint import (
    PilotEnvironment, advance, fingerprint, resolve_identity, restore_checkpoint,
)
from research.gate1_v3.transition_recording.runner import TrainingObserver, checkpoint_link, publish_checkpoint

STEP3_RUNNER_SHA256 = "357edc0c4c8f374eed3c0ad74db28d4d2562e0d2ded9cb9c63bbb12c4cf2ebd3"


class PackageWriter:
    """Translate the local observer's columns to the supplied archive contract."""

    def __init__(self, archive, seed):
        self.archive = archive
        self.seed = seed

    @property
    def step(self):
        return self.archive.next_step

    def append(self, **row):
        row["training_step"] -= 1
        row["episode_id"] = self.archive.next_episode_id
        case = row.pop("scenario_case")
        row["scenario_id"] = f"circle-crossing-v0/H10/train/{self.seed}/{case}"
        row["applied_action"] = row.pop("executed_velocity")
        row["post_clearance"] = row.pop("minimum_clearance")
        row.pop("geometric_overlap")  # Archive derives this from signed clearance.
        row["sac_reward"] = float(np.float32(row["sac_reward"]))  # DummyVecEnv reward storage.
        self.archive.append(**row)

    def flush(self):
        token = self.archive.checkpoint_token()
        return {"step": token["rows"], "head": token["manifest_sha256"], "package_token": token}


def train(args, until, configuration, identity, reward):
    root = args.out / "transitions"
    parent, token = None, None
    if args.resume:
        parent, cursor = checkpoint_link(args.out)
        if ("package_token" not in cursor
                or cursor["step"] != cursor["package_token"]["rows"]
                or cursor["head"] != cursor["package_token"]["manifest_sha256"]):
            raise ValueError("Resume requires a matching Step 3 package checkpoint")
        token = cursor["package_token"]
        run_id = token["run_id"]
    else:
        run_id = uuid4().hex
    provenance = {**identity, "configuration": configuration}
    with training_transitions.TransitionArchive(
        root, run_id=run_id, provenance=provenance, shard_rows=args.shard_size, resume_token=token,
    ) as archive:
        writer = PackageWriter(archive, args.seed)
        reward_fn = compile_numeric_reward(reward) if reward is not None else None
        env = PilotEnvironment("train", args.seed, reward_fn)
        try:
            if env.observation_space.shape != (116,) or env.action_space.shape != (2,):
                raise ValueError("Step 3 requires the flat SAC H10 observation/action contract")
            model = (restore_checkpoint(parent, env, identity) if parent
                     else SAC("MlpPolicy", env, seed=args.seed, device="cpu"))
            if model.num_timesteps != writer.step or model.num_timesteps >= until:
                raise ValueError("Requested boundary is inconsistent with the archive and learner")
            observer = TrainingObserver(writer)
            if parent:
                observer.reset(env, env.previous_obs)
            env.reset_observer = observer.reset
            env.step_observer = observer.step
            if settings := configuration.get("anchors"):
                from research.gate1_v3.state_anchors.anchors import Capture

                Capture(env, writer, args.out / "anchors", **settings)
            while model.num_timesteps < until:
                boundary = min(until, (model.num_timesteps // args.checkpoint_every + 1) * args.checkpoint_every)
                advance(model, boundary, horizon=args.steps)
                checkpoint = publish_checkpoint(model, args.out, identity, writer)
                print(f"Recorded {boundary} transitions. Checkpoint {checkpoint}", flush=True)
        finally:
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True, help="Fixed SAC schedule horizon")
    parser.add_argument("--until", type=int)
    parser.add_argument("--checkpoint-every", type=int, default=50000)
    parser.add_argument("--shard-size", type=int, default=2048)
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--reward-file", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--anchor-steps", type=int, nargs="+", default=[], help="Zero-based episode offsets")
    parser.add_argument("--anchor-every", type=int, default=0, help="Record every Nth episode offset")
    parser.add_argument("--anchor-terminal", action="store_true", help="Include terminal states")
    parser.add_argument("--anchor-clearance", type=float, help="Capture below this signed pre-step clearance in meters")
    args = parser.parse_args()
    until = args.steps if args.until is None else args.until
    if not 0 < until <= args.steps or min(args.checkpoint_every, args.shard_size, args.torch_threads) < 1:
        parser.error("Expected positive budgets and --until <= --steps")
    if args.anchor_every < 0 or any(not 0 <= step < 200 for step in args.anchor_steps):
        parser.error("Expected nonnegative anchor interval and episode offsets below 200")
    if args.anchor_clearance is not None and not np.isfinite(args.anchor_clearance):
        parser.error("Anchor clearance must be finite")
    reservation = Reservation("train", args.seed, 0, args.steps + 1, CASE_SIZES["train"])
    intervals = list(reservation.intervals())
    check_configured_protocol(10, "with_random", {"train": [reservation]})
    source = args.reward_file.read_text(encoding="utf-8") if args.reward_file else None
    reward_sha = sha256((source if source is not None else "native simulator reward").encode()).hexdigest()
    torch.set_num_threads(args.torch_threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    config = {
        "learner": "SB3 SAC/MlpPolicy defaults", "reward_mode": "generated" if source else "native",
        "human_num": 10, "seed": args.seed, "horizon": args.steps, "observation_schema": "crowdnav-flat-116",
        "action_schema": "holonomic-command-2", "reset_reservation": asdict(reservation),
        "effective_seed_intervals": intervals, "runner_sha256": file_sha256(__file__),
        "environment_sha256": file_sha256(crowdnav_sac_h10.__file__),
        "archive_sha256": file_sha256(training_transitions.__file__),
    }
    if args.anchor_steps or args.anchor_every or args.anchor_terminal or args.anchor_clearance is not None:
        config["anchors"] = {"steps": sorted(set(args.anchor_steps)), "every": args.anchor_every,
                             "terminal": args.anchor_terminal, "max_clearance": args.anchor_clearance}
    if args.resume:
        if not args.out.is_dir():
            parser.error("Recorded run directory does not exist")
    else:
        args.out.mkdir(parents=True, exist_ok=False)
    with writer_lock(args.out):
        if args.resume and "anchors" not in config:
            previous = read_json(args.out / "transitions" / "manifest.json")["provenance"]["configuration"]
            # Step 4 is additive on the default path. Keep the verified Step 3
            # identity for its existing archives without relaxing other checks.
            if previous["runner_sha256"] == STEP3_RUNNER_SHA256:
                config["runner_sha256"] = STEP3_RUNNER_SHA256
        identity = resolve_identity(reward_sha, fingerprint(config), fingerprint(asdict(reservation)))
        train(args, until, config, identity, source)


if __name__ == "__main__":
    main()
