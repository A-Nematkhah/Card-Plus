"""Run CARD reward search, short SAC training and finalist evaluation for CrowdNav H10."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import mean
from time import time

from card_plus.dataset.gate import dataset_gate_from_args, load_or_run_dataset_gate
from card_plus.dataset.scenario_isolation import (
    CASE_SIZES, Reservation, check_configured_protocol, check_isolation, state_digest,
)
from card_plus.loop_control import write_run_pickle
from code_generation.self_reflection.crowdnav_sac_h10 import evaluate, write_report
from code_generation.self_reflection.query_llm_crowdnav import read_llm_response
from stable_baselines3 import SAC
import torch


TRAIN_MODULE = "code_generation.self_reflection.crowdnav_sac_h10"
QUERY_MODULE = "code_generation.self_reflection.query_llm_crowdnav"
SEEDS = (1, 2)
TASK = "circle-crossing-v0"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare_dataset(dataset, val_seed, test_seed, *, training_steps, eval_episodes, seeds=SEEDS):
    specs = read_json(dataset / "manifest.json")["scenarios"]
    rows = read_json(dataset / "index.json")
    if not specs or any(s["human_num"] != 10 or s["task_name"] != TASK for s in specs):
        raise ValueError("The offline dataset must be from CrowdNav circle-crossing with ten pedestrians")
    ids = {s["scenario_id"] for s in specs}
    if {r["scenario_id"] for r in rows} != ids or any(not (dataset / r["path"]).is_file() for r in rows):
        raise ValueError("Dataset episode files and manifest must match")
    if not {"success", "collided", "timeout"} <= {r["outcome"] for r in rows}:
        raise ValueError("Dataset must contain successes, collisions and timeouts")
    if eval_episodes > CASE_SIZES["val"]:
        raise ValueError("Validation episode count would wrap and reuse cases")
    partitions = {
        "train": [Reservation("train", seed, 0, training_steps + 1, CASE_SIZES["train"])
                  for seed in seeds],
        "development": [Reservation(s["phase"], s["this_seed"], s["test_case"], 1,
                                    CASE_SIZES[s["phase"]]) for s in specs],
        "validation": [Reservation("val", val_seed, 0, eval_episodes, CASE_SIZES["val"])],
        "final": [Reservation("test", test_seed, 0, eval_episodes, CASE_SIZES["test"])],
    }
    identities = {"development": [
        {"initial_state_sha256": state_digest(s["initial_robot"], s["initial_humans"])}
        for s in specs
    ]}
    check_isolation(partitions, identities)
    check_configured_protocol(10, "with_random", partitions)


def train_pair(code_dir, reward, steps, args):
    cfg = getattr(args, "experimental", None)
    if cfg and cfg["record_transitions"]:
        return train_recorded_pair(code_dir, reward, steps, args)
    seeds = cfg["seeds"] if cfg else SEEDS
    processes = {}
    reward_hash = hashlib.sha256(reward.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    try:
        for seed in seeds:
            directory = code_dir / f"seed_{seed}"
            report_path = directory / "report.json"
            if report_path.is_file():
                saved = read_json(report_path)
                if saved.get("reward_sha256") != reward_hash:
                    raise RuntimeError(f"Reward changed after training started: {reward}")
                if saved["training_steps"] >= steps:
                    continue
            command = [
                sys.executable, "-u", "-m", TRAIN_MODULE, "--out", str(directory),
                "--reward-file", str(reward), "--steps", str(steps), "--seed", str(seed),
                "--eval-every", str(args.eval_every), "--eval-episodes", str(args.eval_episodes),
                "--eval-phase", "val", "--eval-seed", str(args.val_seed),
                "--device", "cpu", "--torch-threads", "2",
            ]
            if directory.exists():
                complete = any(
                    path.name.removeprefix("step_").isdigit()
                    and all((path / file).is_file() for file in ("model.zip", "replay.pkl.gz", "report.json"))
                    for path in (directory / "checkpoints").glob("step_*")
                )
                if complete:
                    command.append("--resume")
                else:
                    attempt = 1
                    while directory.with_name(f"{directory.name}_interrupted_{attempt}").exists():
                        attempt += 1
                    directory.rename(directory.with_name(f"{directory.name}_interrupted_{attempt}"))
            log = code_dir / f"seed_{seed}_training.log"
            if cfg:
                # Plain mode cannot prove a partial replay boundary. Charge a full attempt.
                reserve(args, steps, ((steps + args.eval_every - 1) // args.eval_every) * args.eval_episodes * 200)
            with log.open("ab") as stream:
                processes[seed] = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)

        while processes:
            for seed, process in list(processes.items()):
                status = process.poll()
                if status is not None:
                    if status:
                        raise RuntimeError(f"SAC seed {seed} exited with {status}. See {code_dir / f'seed_{seed}_training.log'}")
                    del processes[seed]
            if processes:
                try:
                    next(iter(processes.values())).wait(timeout=min(1, remaining(args)))
                except subprocess.TimeoutExpired:
                    pass
    finally:
        for process in processes.values():
            if process.poll() is None:
                process.terminate()
            process.wait()

    results = []
    for seed in seeds:
        directory = code_dir / f"seed_{seed}"
        report = read_json(directory / "report.json")
        point = next((row for row in report["history"] if row["steps"] == steps), None)
        if point is None:
            raise RuntimeError(f"Seed {seed} is missing its evaluation at step {steps}")
        results.append({"seed": seed, **point})
    return results


def remaining(args):
    deadline = getattr(args, "deadline", None)
    if deadline is None:
        return float("inf")
    seconds = deadline - time()
    if seconds <= 0:
        raise RuntimeError("Experimental run wall budget exhausted")
    return seconds


def reserve(args, training, evaluation):
    path = args.out / "experimental_budget.json"
    budget = read_json(path)
    for key, amount, maximum in (
        ("reserved_training_and_replay", training, args.experimental["max_training_steps"]),
        ("reserved_evaluation", evaluation, args.experimental["max_evaluation_steps"]),
    ):
        budget[key] += amount
        if budget[key] > maximum:
            raise RuntimeError(f"Experimental run resource ceiling reached: {key}")
    write_report(path, budget)


def train_recorded_pair(code_dir, reward, steps, args):
    rows = []
    reward_hash = hashlib.sha256(reward.read_text(encoding="utf-8").encode()).hexdigest()
    for seed in args.experimental["seeds"]:
        directory = code_dir / f"seed_{seed}"
        report = directory / "report.json"
        saved = read_json(report) if report.exists() else {}
        if saved and saved["reward_sha256"] != reward_hash:
            raise ValueError("Recorded reward has changed")
        point = next((r for r in saved.get("history", []) if r["steps"] == steps), None)
        if point is None:
            from research.gate1_v3.transition_recording.runner import checkpoint_link

            last = 0
            if (directory / "checkpoint_link.json").exists():
                _, cursor = checkpoint_link(directory)
                last = cursor["step"]
            elif (directory / "transitions/manifest.json").exists():
                from uuid import uuid4

                directory.rename(directory.with_name(f"{directory.name}_interrupted_{uuid4().hex}"))
            if last > steps:
                raise ValueError("Cannot backfill an earlier evaluation from a later checkpoint")
            due = ((steps + args.eval_every - 1) // args.eval_every - last // args.eval_every) if steps > last else 0
            due += int(bool(last) and not any(r["steps"] == last for r in saved.get("history", [])))
            # Reserve the whole attempted work before launching, including a native episode prefix on restore.
            reserve(args, steps - last + (200 if last else 0), due * args.eval_episodes * 200)
            command = [sys.executable, "-m", "research.gate1_v3.experimental_runner",
                       "--config", str(args.gate1_v3_config), "--out", str(directory), "--seed", str(seed),
                       "--reward", str(reward), "--horizon", str(args.final_steps), "--until", str(steps),
                       "--eval-every", str(args.eval_every), "--eval-episodes", str(args.eval_episodes),
                       "--val-seed", str(args.val_seed)]
            with (code_dir / f"seed_{seed}_training.log").open("ab") as log:
                subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=remaining(args))
            saved = read_json(report)
            point = next(r for r in saved["history"] if r["steps"] == steps)
        from card_plus.dataset.provenance import file_sha256

        if file_sha256(directory / point["checkpoint"]) != point["checkpoint_sha256"]:
            raise ValueError("Recorded policy checkpoint fingerprint changed")
        rows.append({"seed": seed, **point})
    return rows


def summarize(round_index, results):
    return {
        "round": round_index, "seeds": results,
        "success_rate": mean(r["success_rate"] for r in results),
        "collision_rate": mean(r["collision_rate"] for r in results),
    }


def rank(result):
    return (-result["success_rate"], result["collision_rate"], result["round"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model", default="grok-4.3")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--candidates", type=int, default=5)
    parser.add_argument("--candidate-retries", type=int, default=4)
    parser.add_argument("--short-steps", type=int, default=150_000)
    parser.add_argument("--final-steps", type=int, default=1_000_000)
    parser.add_argument("--eval-every", type=int, default=50_000)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--val-seed", type=int, default=20001)
    parser.add_argument("--test-seed", type=int, default=10001)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--gate1-v3-config", type=Path, help="Opt in to the experimental development run")
    parser.add_argument("--check-only", action="store_true", help="Validate experimental settings without running")
    parser.add_argument("--authorize-experimental-run", action="store_true", help="Enable execution after explicit approval")
    args = parser.parse_args()
    if args.rounds < 2 or args.final_steps <= args.short_steps or min(
        args.short_steps, args.candidates, args.candidate_retries, args.eval_every, args.eval_episodes,
    ) < 1:
        parser.error("Require at least two rounds, positive budgets and final steps greater than short steps")
    args.out = args.out.resolve()
    args.dataset = args.dataset.resolve()
    cfg = None
    if args.gate1_v3_config:
        from research.gate1_v3.experimental_runner import isolation, settings
        from research.gate1_v3.experimental_gate import DATASETS
        from card_plus.dataset.provenance import file_sha256

        args.gate1_v3_config = args.gate1_v3_config.resolve()
        cfg = settings(args.gate1_v3_config)
        matches = [Path("results/datasets") / name for name in DATASETS]
        if args.dataset not in [p.resolve() for p in matches]:
            parser.error("V3 requires an audited H10 dataset")
        intervals = isolation(cfg["seeds"], args.val_seed, args.test_seed, args, matches)
        short_points = (args.short_steps + args.eval_every - 1) // args.eval_every
        final_points = (args.final_steps + args.eval_every - 1) // args.eval_every - args.short_steps // args.eval_every
        train_upper = 2 * args.rounds * args.short_steps + 4 * (args.final_steps - args.short_steps)
        eval_upper = (2 * args.rounds * short_points + 4 * final_points + 4) * args.eval_episodes * 200
        if train_upper > cfg["max_training_steps"] or eval_upper > cfg["max_evaluation_steps"]:
            parser.error("Experimental schedule exceeds its configured environment budget")
        if args.check_only:
            print(json.dumps({"training_steps": train_upper, "evaluation_step_ceiling": eval_upper,
                              "max_wall_seconds": cfg["max_wall_seconds"], "reservations": intervals}, indent=2))
            return
        if not args.authorize_experimental_run:
            parser.error("Execution requires explicit experimental run authorization")
    elif args.check_only or args.authorize_experimental_run:
        parser.error("Experimental switches require --gate1-v3-config")
    prepare_dataset(
        args.dataset, args.val_seed, args.test_seed,
        training_steps=args.final_steps, eval_episodes=args.eval_episodes, seeds=cfg["seeds"] if cfg else SEEDS,
    )
    os.environ["CARD_GST"] = "0"
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items() if key not in (
                  "resume", "gate1_v3_config", "check_only", "authorize_experimental_run",
              )}
    if cfg:
        config["gate1_v3"] = cfg
        config["gate1_v3_sha256"] = file_sha256(args.gate1_v3_config)
    args.experimental = cfg
    config_path = args.out / "configuration.json"
    if args.resume:
        if read_json(config_path) != config:
            parser.error("resume requires the original pipeline settings")
    else:
        try:
            args.out.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            parser.error(f"Output already exists: {args.out}. Use --resume or choose a new --out.")
        write_report(config_path, config)
    if cfg:
        from card_plus.io_utils import atomic_write_bytes

        frozen_settings = args.out / "experimental_settings.json"
        if not args.resume:
            atomic_write_bytes(frozen_settings, args.gate1_v3_config.read_bytes())
        if file_sha256(frozen_settings) != config["gate1_v3_sha256"]:
            raise ValueError("Experimental settings snapshot changed")
        args.gate1_v3_config = frozen_settings
        budget_path = args.out / "experimental_budget.json"
        if not args.resume:
            write_report(budget_path, {"deadline": time() + cfg["max_wall_seconds"], "planned_training": train_upper,
                                       "planned_evaluation": eval_upper,
                                       "reserved_training_and_replay": 0, "reserved_evaluation": 0})
        args.deadline = read_json(budget_path)["deadline"]
    rl_args = argparse.Namespace(
        task_name=TASK, sac_h10=True, benchmark_name="crowdnav",
        llm_model_name=args.model, temperature=0.7, max_try_num=10, seed=1,
        max_episode_steps=200, use_dataset_rescore=True, dataset_path=str(args.dataset),
        dataset_mode="gate", llm_candidates=args.candidates, llm_candidate_retries=args.candidate_retries,
    )
    if cfg:
        rl_args.gate1_v3 = cfg
        from card_plus.dataset.transition_archive import writer_lock

        with writer_lock(args.out):
            run_pipeline(args, cfg, config, rl_args, intervals)
    else:
        run_pipeline(args, None, config, rl_args, None)


def run_pipeline(args, cfg, config, rl_args, intervals):
    gate_cfg = dataset_gate_from_args(rl_args)
    rounds = []
    history = []
    feedback = ""
    for step in range(args.rounds):
        print(f"Round {step + 1}/{args.rounds}: reward generation and offline gate", flush=True)
        question = args.out / f"rl_query_code_{step}.pkl"
        write_run_pickle(question, {
            "rl_args": rl_args, "step": step, "message_history": history,
            "trajectories_for_check_list": [], "feedback_str": feedback,
        })
        query = subprocess.run([
            sys.executable, "-u", "-m", QUERY_MODULE,
            "--resume-step", str(step), "--rl_question_file_path", str(question),
        ], **({"timeout": remaining(args)} if cfg else {}))
        if query.returncode:
            raise SystemExit(
                f"Reward generation stopped in round {step + 1}. "
                f"See {args.out / f'llm_response_code_{step}.log'}. "
                "After resolving the error, rerun with --resume."
            )
        response = read_llm_response(args.out / f"llm_response_code_{step}.pkl")
        directory = args.out / f"code_{step}"
        reward = directory / f"specific_{step}.py"
        if cfg:
            from research.gate1_v3.experimental_gate import ExperimentalResult

            folder = args.out / "gate1_v3" / str(step)
            decision = read_json(folder / "decision.json")
            winner = decision["winner"]
            if not winner or hashlib.sha256(reward.read_text(encoding="utf-8").encode()).hexdigest() != winner["reward_sha256"]:
                raise ValueError("Experimental winner is absent or differs from the Gate 1 decision")
            observed = read_json(folder / f"slot_{winner['slot']}_attempt_{winner['attempt']}.json")
            if (not observed["status"].startswith("eligible")
                    or observed["configuration_sha256"] != decision["configuration_sha256"]
                    or observed["reward_sha256"] != winner["reward_sha256"]):
                raise ValueError("Experimental winner has no bound eligibility evidence")
            gate = ExperimentalResult(True, False, "v3",
                                      observed["trajectory"][args.dataset.name]["profiles"]["legacy_effective"]["composite"],
                                      [], None, {})
            gate.experimental = observed
        else:
            gate = load_or_run_dataset_gate(
                gate_cfg, reward_code=reward.read_text(encoding="utf-8"), run_dir=args.out, reward_step=step,
            )
            if not gate.keep:
                raise RuntimeError(f"Round {step + 1} has no passing reward: {gate.reasons}")
        print(f"Round {step + 1}: training seeds 1 and 2, logs in {directory}", flush=True)
        entry = summarize(step, train_pair(directory, reward, args.short_steps, args))
        entry["offline_score"] = gate.composite
        if cfg:
            entry["gate1_v3_decision"] = decision
        rounds.append(entry)
        write_report(args.out / "short_rounds.json", rounds)
        history = response["message_history"]
        feedback = (
            f"SAC H10 held-out validation after {args.short_steps} training steps per seed. "
            f"Mean success rate {entry['success_rate']:.1%}; mean collision rate {entry['collision_rate']:.1%}.\n"
            + "\n".join(f"Seed {r['seed']}: success {r['success_rate']:.1%}, collision {r['collision_rate']:.1%}."
                        for r in entry["seeds"])
            + "\n" + gate.feedback_text()
        )

    finalists = []
    for entry in sorted(rounds, key=rank)[:2]:
        step = entry["round"]
        directory = args.out / f"code_{step}"
        print(f"Finalist round {step + 1}: continuing both seeds to {args.final_steps} steps", flush=True)
        results = train_pair(directory, directory / f"specific_{step}.py", args.final_steps, args)
        finalists.append(summarize(step, results))

    torch.set_num_threads(2)
    winner = min(finalists, key=rank)["round"]
    for finalist in finalists:
        for result in finalist["seeds"]:
            checkpoint = args.out / f"code_{finalist['round']}" / f"seed_{result['seed']}" / result["checkpoint"]
            if cfg:
                from research.gate1_v3.experimental_runner import evaluate_cases
                from card_plus.dataset.provenance import file_sha256

                remaining(args)
                held_out = checkpoint.parent / "experimental_test.json"
                binding = {"model_sha256": file_sha256(checkpoint), "seed": args.test_seed, "episodes": args.eval_episodes}
                if held_out.exists():
                    saved = read_json(held_out)
                    if saved["binding"] != binding:
                        raise ValueError("Development test result does not match the finalist checkpoint")
                    result["test"] = saved["result"]
                else:
                    reserve(args, 0, args.eval_episodes * 200)
                    model = SAC.load(checkpoint, device="cpu", custom_objects={"buffer_size": 1})
                    result["test"] = evaluate_cases(model, args.test_seed, args.eval_episodes, "test", deadline=args.deadline)
                    write_report(held_out, {"binding": binding, "result": result["test"]})
            else:
                model = SAC.load(checkpoint, device="cpu")
                result["test"] = evaluate(model, args.test_seed, args.eval_episodes, "test")
        for metric in ("success_rate", "collision_rate"):
            finalist[f"test_{metric}"] = mean(r["test"][metric] for r in finalist["seeds"])
    report = {"rounds": rounds, "finalists": finalists, "winner_round": winner, "test_seed": args.test_seed}
    write_report(args.out / "comparison.json", report)
    if cfg:
        write_report(args.out / "experimental_registry.json", {
            "schema_version": 1, "role": "development", "configuration": config,
            "scenario_reservations": intervals, "rounds": rounds, "finalists": finalists,
        })
    print(f"Validation winner: round {winner + 1}. Report: {args.out / 'comparison.json'}", flush=True)


if __name__ == "__main__":
    main()
