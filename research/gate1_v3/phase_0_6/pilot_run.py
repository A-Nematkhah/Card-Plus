"""Execute only the frozen Phase 0.6 pilot after all mandatory checks pass."""

import argparse
from collections import Counter
import gc
import json
import math
from pathlib import Path
import subprocess
import sys
from time import time

import numpy as np
from stable_baselines3 import SAC
import torch

from card_plus.dataset.numeric_reward import compile_numeric_reward
from card_plus.dataset.provenance import file_sha256
from card_plus.io_utils import atomic_write_text
from card_plus.labels_registry import reward_code_hash
from research.gate1_v3.phase_0_6.pilot_checkpoint import (
    PilotEnvironment, advance, components, evaluate_pilot, fingerprint,
    resolve_identity, restore_checkpoint, save_checkpoint,
)
from research.gate1_v3.phase_0_6.pilot_manifest import identity

HORIZON = 500_000
CAP = 9 * 3600
FINALIZATION_RESERVE = 180
R0_COMPONENTS = (
    "CrowdNav_Prediction_AttnGraph/crowd_sim/envs/crowd_sim_var_num.py",
    "code_generation/self_reflection/crowdnav_env_utils.py",
    "code_generation/self_reflection/crowdnav_sac_h10.py",
    "card_plus/dataset/recorder.py",
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, body):
    atomic_write_text(path, json.dumps(body, indent=2, allow_nan=False) + "\n")


def append(path, data):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(data, allow_nan=False) + "\n")


def load_design(root):
    path = root / "pilot_preregistration.json"
    checksum = file_sha256(path)
    if (root / "pilot_preregistration.sha256").read_text().split()[0] != checksum:
        raise ValueError("Frozen protocol digest does not match")
    manifest = read(root / "scenario_manifest.json")
    if manifest["protocol_sha256"] != checksum or manifest["locked_final"]["materialized"]:
        raise ValueError("Scenario manifest does not match the frozen protocol")
    report = read(root / "preflight_report.json")
    gate = report.get("execution_release", {})
    if (gate.get("ready") is not True or gate.get("protocol_sha256") != checksum
            or gate.get("manifest_sha256") != file_sha256(root / "scenario_manifest.json")):
        raise ValueError("Mandatory preflight has not released this pilot")
    for name, sha in gate["runtime_sha256"].items():
        if file_sha256(name) != sha:
            raise ValueError(f"Pilot source was modified after preflight: {name}")
    return read(path), manifest, gate


def reward_source(root, name):
    evidence = read(root / "reward_provenance.json")
    if name == "R0":
        files = {p: file_sha256(p) for p in R0_COMPONENTS}
        if files != evidence["R0"]["current_source_component_sha256"]:
            raise ValueError("Native reward components differ from audited source")
        return None, fingerprint(files)
    candidate = next(row for row in read(Path("results/gate1_labeling_sac_h10_50k/plan.json"))["rewards"]
                     if row["name"] == "progress_baseline")
    if reward_code_hash(candidate["code"]) != evidence["R1"]["registry_source_sha256"]:
        raise ValueError("Archived reference reward identity changed")
    return compile_numeric_reward(candidate["code"]), candidate["code_hash"]


class DeadlineReached(Exception):
    pass


def run_trial(root, name, seed, stage, deadline):
    protocol, manifest, gate = load_design(root)
    if (name, seed, stage) not in {(r, s, t) for r in ("R0", "R1") for s in (1, 2)
                                   for t in (200000, 500000)}:
        raise ValueError("Trial is outside the frozen budget")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    reward_fn, reward_sha = reward_source(root, name)
    config = dict(protocol["sac"])
    config["train_freq"] = config.pop("train_frequency_steps")
    directory = root / "trials" / f"{name}_seed{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    result_path = directory / f"result_{stage}.json"
    if result_path.exists():
        raise FileExistsError(result_path)
    ck = resolve_identity(reward_sha, fingerprint((config, name, seed, gate)),
                          file_sha256(root / "scenario_manifest.json"))
    val_rows = manifest["pilot_manifest"]["validation"]
    expected_val = {r["effective_seed"]: r for r in val_rows}
    protected = [r for group in ("validation", "development", "calibration")
                 for r in manifest["pilot_manifest"][group]]
    protected_obs = {r["initial_observation_sha256"] for r in protected}
    protected_obs.update(manifest["historical_development_observations"])
    protected_state = {r["initial_state_sha256"] for r in protected}
    forbidden_ranges = [pair for role, intervals in manifest["effective_seed_intervals"].items()
                        if role != "train" for pair in intervals]
    ledger = root / "reset_ledger.jsonl"
    trial_steps = stage - 300000 if stage == 500000 else 0

    def observe_train(env, obs):
        row = identity(env, obs)
        effective = row["effective_seed"]
        if (row["nominal_seed"] != seed or not 2000 + seed <= effective <= 2000 + seed + HORIZON
                or any(lo <= effective <= hi for lo, hi in forbidden_ranges)
                or row["initial_observation_sha256"] in protected_obs
                or row["initial_state_sha256"] in protected_state):
            raise ValueError("Training scenario identity violates the frozen partitions")
        append(ledger, {"role": "reconstruction" if env.reconstructing else "train",
                        "reward": name, "learner_seed": seed, "stage": stage,
                        "ledger_after_steps": trial_steps, **row})

    validation_count = 0

    def observe_validation(env, obs):
        nonlocal validation_count
        row = identity(env, obs)
        if row != val_rows[validation_count] or expected_val.get(row["effective_seed"]) != row:
            raise ValueError("Evaluation reset does not match frozen paired manifest")
        validation_count += 1
        append(ledger, {"role": "validation", "reward": name, "learner_seed": seed, "stage": stage, **row})

    def step_counter(env, action, result):
        nonlocal trial_steps
        if not env.reconstructing:
            trial_steps += 1

    start = time()
    checkpoint = directory / f"step_{stage}"
    parent = directory / "step_200000" if stage == 500000 else None
    registry = root / "trial_registry.jsonl"
    env = PilotEnvironment("train", seed, reward_fn, reset_observer=observe_train, step_observer=step_counter)
    try:
        if parent is not None:
            model = restore_checkpoint(parent, env, ck)
        else:
            model = SAC("MlpPolicy", env, seed=seed, device="cpu", verbose=0, **config)
        append(registry, {"event": "started", "reward": name, "seed": seed, "target": stage,
                          "start_steps": model.num_timesteps, "parent": parent.name if parent else None,
                          "identity": ck})
        rewards = []
        update_stats = []
        training_start = time()

        def after_update(model):
            vec, _, _ = components(model)
            value = float(vec.buf_rews[0])
            if not math.isfinite(value):
                raise FloatingPointError("Non-finite training reward")
            rewards.append(value)
            if model.num_timesteps % 100 == 0 or model.num_timesteps == stage:
                logs = model.logger.name_to_value
                values = {k.rsplit("/", 1)[-1]: float(v)
                          for k, v in logs.items() if k in {
                              "train/actor_loss", "train/critic_loss", "train/ent_coef", "train/ent_coef_loss",
                          }}
                if not all(math.isfinite(v) for v in values.values()):
                    raise FloatingPointError("Non-finite SAC diagnostic")
                update_stats.append({"steps": model.num_timesteps, **values})
            if time() >= deadline - FINALIZATION_RESERVE:
                raise DeadlineReached("Wall-clock reserve reached")

        interrupted = None
        try:
            advance(model, stage, horizon=HORIZON, after_update=after_update)
        except DeadlineReached as exc:
            interrupted = str(exc)
            checkpoint = directory / f"incomplete_{model.num_timesteps}"
        trained = time()
        ck_manifest = save_checkpoint(model, checkpoint, ck)
        saved = time()
        rows, eval_seconds = [], 0.0
        if interrupted is None and saved < deadline - 90:
            rows, eval_seconds = evaluate_pilot(
                model, protocol["scenarios"]["validation"]["this_seed"], 100,
                reset_observer=observe_validation,
            )
            if validation_count != 100 or len(rows) != 100:
                raise RuntimeError("Incomplete validation cohort")
        counts = Counter(k for r in rows for k in ("success", "collision", "timeout") if r[k])
        stats = {name: float(method(rewards)) for name, method in {
            "mean": np.mean, "std": np.std, "min": np.min, "max": np.max,
        }.items()} if rewards else {}
        if rewards:
            stats.update(dict(zip(("q01", "q10", "median", "q90", "q99"),
                                  np.quantile(rewards, [0.01, 0.1, 0.5, 0.9, 0.99]).tolist())))
            stats["nonzero_fraction"] = float(np.count_nonzero(rewards) / len(rewards))
        complete = bool(rows) and time() <= deadline
        result = {
            "status": "complete" if complete else "incomplete_resource_ceiling",
            "reward": name, "learner_seed": seed, "cumulative_training_steps": model.num_timesteps,
            "incremental_training_steps": len(rewards), "updates": model._n_updates,
            "train_seconds": trained - training_start, "checkpoint_seconds": saved - trained,
            "elapsed_seconds": time() - start, "eval_seconds": eval_seconds,
            "eval_steps": sum(r["steps"] for r in rows), "eval_counts": dict(counts),
            "eval_rows": rows,
            "success_rate": counts["success"] / len(rows) if rows else None,
            "collision_rate": counts["collision"] / len(rows) if rows else None,
            "reward_distribution": stats, "training_diagnostic_samples": update_stats,
            "checkpoint": checkpoint.relative_to(root).as_posix(), "checkpoint_manifest": ck_manifest,
            "parent_checkpoint_manifest_sha256": file_sha256(parent / "checkpoint.json") if parent else None,
        }
        write(result_path, result)
        append(registry, {"event": result["status"], "reward": name, "seed": seed,
                          "target": stage, "result": result_path.relative_to(root).as_posix()})
        if not complete:
            raise DeadlineReached("Pilot saved an incomplete trial before the deadline")
    except Exception as exc:
        append(registry, {"event": "stopped", "reward": name, "seed": seed, "stage": stage,
                          "observed_cumulative_steps": trial_steps, "error": repr(exc)})
        raise
    finally:
        env.close()
        gc.collect()


def passes(protocol, trial_rows):
    if len(trial_rows) != 4 or any(r["status"] != "complete" for r in trial_rows):
        raise ValueError("Expected four complete trials")
    return {
        name: all(row["success_rate"] >= criteria["minimum_success_per_seed"]
                  and row["collision_rate"] <= criteria["maximum_collision_per_seed"]
                  for row in trial_rows if row["reward"] == name)
        for name, criteria in protocol["rewards"].items()
    }


def run(root):
    protocol, _, _ = load_design(root)
    if (root / "trial_registry.jsonl").exists() or (root / "trials").exists():
        raise ValueError("Existing pilot artifacts require review before relaunch")
    start = time()
    deadline = start + CAP
    summaries = []
    status = "incomplete"
    try:
        for stage in (200000, 500000):
            rows = []
            for name in ("R0", "R1"):
                for seed in (1, 2):
                    if deadline - time() <= FINALIZATION_RESERVE:
                        raise DeadlineReached("Insufficient wall-clock budget for another trial")
                    command = [
                        sys.executable, "-u", "-m", "research.gate1_v3.phase_0_6.pilot_run",
                        "--root", str(root), "--reward", name, "--seed", str(seed),
                        "--stage", str(stage), "--deadline", str(deadline),
                    ]
                    with (root / f"pilot_{name}_seed{seed}_{stage}.log").open("x", encoding="utf-8") as stream:
                        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                       check=True, timeout=deadline - time())
                    rows.append(read(root / "trials" / f"{name}_seed{seed}" / f"result_{stage}.json"))
                    print(f"{name} seed {seed} finished {stage:,} steps", flush=True)
            qualification = passes(protocol, rows)
            summary = {"stage": stage, "qualification": qualification,
                       "trials": [{k: v for k, v in row.items() if k != "training_diagnostic_samples"} for row in rows]}
            write(root / f"stage_{stage // 1000}k_results.json", summary)
            summaries.append(summary)
            if stage == HORIZON or all(qualification.values()):
                status = "complete"
                break
    finally:
        results = [read(path) for path in (root / "trials").glob("*/result_*.json")]
        write(root / "computational_cost.json", {
            "status": status, "elapsed_seconds": time() - start,
            "training_steps_in_saved_results": sum(r["incremental_training_steps"] for r in results),
            "evaluation_steps_in_saved_results": sum(r["eval_steps"] for r in results),
            "checkpoint_seconds": sum(r["checkpoint_seconds"] for r in results),
            "completed_stages": [s["stage"] for s in summaries],
            "wall_limit_seconds": CAP, "paid_llm_calls": 0,
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reward", choices=("R0", "R1"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--stage", type=int)
    parser.add_argument("--deadline", type=float)
    args = parser.parse_args()
    if args.reward:
        run_trial(args.root, args.reward, args.seed, args.stage, args.deadline)
    else:
        run(args.root)


if __name__ == "__main__":
    main()
