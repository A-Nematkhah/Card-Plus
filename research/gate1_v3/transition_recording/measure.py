"""Bounded deterministic recorder-on/off timing for Phase 0 research tooling."""

import argparse
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from stable_baselines3 import SAC

from card_plus.dataset import training_transitions
from card_plus.dataset.transition_archive import iter_shards, open_recorder, write_json
from research.gate1_v3.phase_0_6.pilot_checkpoint import (
    PilotEnvironment, advance, fingerprint, replay_fingerprint, rng_state, save_checkpoint,
    simulator_fingerprint,
)
from research.gate1_v3.transition_recording.package_runner import PackageWriter
from research.gate1_v3.transition_recording.runner import TrainingObserver, publish_checkpoint

STEPS = 512
REPETITIONS = 3
SEED = 6_300_000


def execute(root, recorded, package):
    steps = STEPS + int(package)
    env = PilotEnvironment("train", SEED)
    model = SAC("MlpPolicy", env, device="cpu", seed=SEED, buffer_size=1024, batch_size=32,
                learning_starts=100)
    start = perf_counter()
    try:
        archive_root = root / "transitions" if package else root
        manager = nullcontext()
        if recorded:
            manager = (training_transitions.TransitionArchive(
                archive_root, run_id="timing", provenance={"seed": SEED}, shard_rows=128,
            ) if package else open_recorder(root, {"seed": SEED}, shard_size=128))
        with manager as recorder:
            if recorder is not None:
                writer = PackageWriter(recorder, SEED) if package else recorder
                observer = TrainingObserver(writer)
                env.reset_observer = observer.reset
                env.step_observer = observer.step
            advance(model, steps, horizon=steps)
            if package:
                trained = perf_counter()
                if recorded:
                    publish_checkpoint(model, root, {"smoke": True}, writer)
                else:
                    save_checkpoint(model, root / "checkpoint", {"smoke": True})
                checkpoint_seconds = perf_counter() - trained
            else:
                checkpoint_seconds = 0.0
        elapsed = perf_counter() - start - checkpoint_seconds
        state = fingerprint((
            model.get_parameters(), model.log_ent_coef, model._n_updates, replay_fingerprint(model.replay_buffer),
            rng_state(), simulator_fingerprint(env), model.action_space.np_random.bit_generator.state,
        ))
    finally:
        env.close()
    if not recorded:
        return {"seconds": elapsed, "checkpoint_seconds": checkpoint_seconds, "state": state}
    start = perf_counter()
    flags = Counter()
    count = 0
    batches = training_transitions.iter_shards(archive_root) if package else (b for _, b in iter_shards(root))
    for batch in batches:
        count += len(batch["training_step"])
        flags.update({name: int(batch[name].sum()) for name in ("terminated", "truncated", "sim_collision",
                                                                "geometric_overlap")})
    if count != steps:
        raise ValueError("Recorder timing run did not preserve the entire transition budget")
    if package and not flags["sim_collision"]:
        raise ValueError("Package acceptance requires an actual simulator collision")
    return {"seconds": elapsed, "state": state, "verified_read_seconds": perf_counter() - start,
            "checkpoint_seconds": checkpoint_seconds,
            "bytes": sum(path.stat().st_size for path in archive_root.iterdir() if path.is_file()),
            "flags": dict(flags)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--package", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    pairs = []
    for index in range(REPETITIONS):
        order = (False, True) if index % 2 == 0 else (True, False)
        results = {on: execute(args.out / f"trial_{index}_{on}", on, args.package) for on in order}
        if results[True]["state"] != results[False]["state"]:
            raise ValueError("Recorder changed the training state")
        pairs.append({"off": results[False], "on": results[True],
                      "relative_overhead": results[True]["seconds"] / results[False]["seconds"] - 1,
                      "total_relative_overhead": (
                          (results[True]["seconds"] + results[True]["checkpoint_seconds"])
                          / (results[False]["seconds"] + results[False]["checkpoint_seconds"]) - 1
                      )})
    steps = STEPS + int(args.package)
    report = {
        "archive_format": "supplied_package" if args.package else "local",
        "steps_per_run": steps, "aggregate_environment_transitions": steps * REPETITIONS * 2,
        "simulator": "flat H10 no GST, native simulator reward, stock dynamics",
        "smoke_overrides": {"threads": 1, "batch_size": 32, "buffer_size": 1024, "shard_rows": 128},
        "paired_runs": pairs, "median_paired_relative_overhead": median(p["relative_overhead"] for p in pairs),
        "median_total_relative_overhead": median(p["total_relative_overhead"] for p in pairs),
        "median_archive_bytes": median(p["on"]["bytes"] for p in pairs),
        "median_verified_read_seconds": median(p["on"]["verified_read_seconds"] for p in pairs),
    }
    write_json(args.out / "timings.json", report)
    print(f"Measured {report['aggregate_environment_transitions']} transitions across {REPETITIONS} pairs.")


if __name__ == "__main__":
    main()
