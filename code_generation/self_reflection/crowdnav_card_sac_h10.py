"""Run CARD reward search, short SAC training and finalist evaluation for CrowdNav H10."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import mean

from card_plus.dataset.gate import dataset_gate_from_args, load_or_run_dataset_gate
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


def prepare_dataset(dataset, val_seed, test_seed):
    specs = read_json(dataset / "manifest.json")["scenarios"]
    rows = read_json(dataset / "index.json")
    if not specs or any(s["human_num"] != 10 or s["task_name"] != TASK for s in specs):
        raise ValueError("The offline dataset must be from CrowdNav circle-crossing with ten pedestrians")
    ids = {s["scenario_id"] for s in specs}
    if {r["scenario_id"] for r in rows} != ids or any(not (dataset / r["path"]).is_file() for r in rows):
        raise ValueError("Dataset episode files and manifest must match")
    if not {"success", "collided", "timeout"} <= {r["outcome"] for r in rows}:
        raise ValueError("Dataset must contain successes, collisions and timeouts")
    # CrowdNav adds 1000 to the test case seed and 0 for validation.
    scenario_seeds = {1000 + s["this_seed"] + s["test_case"] for s in specs}
    evaluation_seeds = set(range(val_seed, val_seed + 1000))
    test_scenario_seeds = set(range(test_seed + 1000, test_seed + 2000))
    if scenario_seeds & (evaluation_seeds | test_scenario_seeds) or evaluation_seeds & test_scenario_seeds:
        raise ValueError("Offline, validation and final test scenarios must use separate seeds")


def train_pair(code_dir, reward, steps, args):
    processes = {}
    reward_hash = hashlib.sha256(reward.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    try:
        for seed in SEEDS:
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
                    next(iter(processes.values())).wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
    finally:
        for process in processes.values():
            if process.poll() is None:
                process.terminate()
            process.wait()

    results = []
    for seed in SEEDS:
        directory = code_dir / f"seed_{seed}"
        report = read_json(directory / "report.json")
        point = next((row for row in report["history"] if row["steps"] == steps), None)
        if point is None:
            raise RuntimeError(f"Seed {seed} is missing its evaluation at step {steps}")
        results.append({"seed": seed, **point})
    return results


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
    args = parser.parse_args()
    if args.rounds < 2 or args.final_steps <= args.short_steps or min(
        args.short_steps, args.candidates, args.candidate_retries, args.eval_every, args.eval_episodes,
    ) < 1:
        parser.error("Require at least two rounds, positive budgets and final steps greater than short steps")
    args.out = args.out.resolve()
    args.dataset = args.dataset.resolve()
    prepare_dataset(args.dataset, args.val_seed, args.test_seed)
    os.environ["CARD_GST"] = "0"
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items() if key != "resume"}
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
    rl_args = argparse.Namespace(
        task_name=TASK, sac_h10=True, benchmark_name="crowdnav",
        llm_model_name=args.model, temperature=0.7, max_try_num=10, seed=1,
        max_episode_steps=200, use_dataset_rescore=True, dataset_path=str(args.dataset),
        dataset_mode="gate", llm_candidates=args.candidates, llm_candidate_retries=args.candidate_retries,
    )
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
        ])
        if query.returncode:
            raise SystemExit(
                f"Reward generation stopped in round {step + 1}. "
                f"See {args.out / f'llm_response_code_{step}.log'}. "
                "After resolving the error, rerun with --resume."
            )
        response = read_llm_response(args.out / f"llm_response_code_{step}.pkl")
        directory = args.out / f"code_{step}"
        reward = directory / f"specific_{step}.py"
        gate = load_or_run_dataset_gate(
            gate_cfg, reward_code=reward.read_text(encoding="utf-8"), run_dir=args.out, reward_step=step,
        )
        if not gate.keep:
            raise RuntimeError(f"Round {step + 1} has no passing reward: {gate.reasons}")
        print(f"Round {step + 1}: training seeds 1 and 2, logs in {directory}", flush=True)
        entry = summarize(step, train_pair(directory, reward, args.short_steps, args))
        entry["offline_score"] = gate.composite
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
            model = SAC.load(checkpoint, device="cpu")
            result["test"] = evaluate(model, args.test_seed, args.eval_episodes, "test")
        for metric in ("success_rate", "collision_rate"):
            finalist[f"test_{metric}"] = mean(r["test"][metric] for r in finalist["seeds"])
    report = {"rounds": rounds, "finalists": finalists, "winner_round": winner, "test_seed": args.test_seed}
    write_report(args.out / "comparison.json", report)
    print(f"Validation winner: round {winner + 1}. Report: {args.out / 'comparison.json'}", flush=True)


if __name__ == "__main__":
    main()
