"""Prepare or run the matched PPO/GST Gate 2 reward-labeling study."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from card_plus.dataset.gate import DatasetGateConfig, run_dataset_gate
from card_plus.dataset.rescore import load_dataset_episodes
from card_plus.io_utils import atomic_write_text, json_safe
from card_plus.labels_registry import (
    DEFAULT_REGISTRY, append_label, load_labels, reward_code_hash, summarize_eval, training_protocol,
)
from card_plus.logging_utils import append_cost_event
from card_plus.tpe_v2 import spearman_rho
from research.card_plus.dataset.archived_ports import import_executor_candidates
from research.card_plus.dataset.reward_zoo import ZooReward
from research.scripts.label_reward_zoo_online import PROGRESS_BASELINE_CODE, harvest_archive_entries


def controls() -> list[ZooReward]:
    sparse = """def compute_dense_reward(action, obs):
    if obs[7] < 0.0:
        return -100.0
    if float(np.linalg.norm(obs[0:2] - obs[4:6])) <= obs[6]:
        return 500.0
    return 0.0
"""
    hack = """def compute_dense_reward(self, action, obs):
    previous = getattr(self, "pre_obs", None)
    if previous is None:
        return 0.0
    return float(np.linalg.norm(obs[0:2] - obs[4:6])) - float(np.linalg.norm(previous[0:2] - previous[4:6]))
"""
    # Fixed random observation projection so each policy receives a reproducible reward.
    weights = np.random.default_rng(13).normal(size=6)
    projection = " + ".join(f"({float(weight)!r}) * obs[{i}]" for i, weight in enumerate(weights))
    random_code = f"def compute_dense_reward(action, obs):\n    return float(np.tanh({projection}))\n"
    return [ZooReward(name, code, "control") for name, code in (
        ("progress_baseline", PROGRESS_BASELINE_CODE), ("sparse", sparse),
        ("hack_away", hack), ("random_projection", random_code),
    )]


def stratified_order(rewards: list[dict]) -> list[dict]:
    """Interleave low, medium and high composite thirds."""
    ordered = sorted(rewards, key=lambda row: (row["offline_metrics"]["composite"], row["code_hash"]))
    thirds = np.array_split(np.arange(len(ordered)), 3)
    return [ordered[third[i]] for i in range(len(thirds[0])) for third in thirds if i < len(third)]


def trial_row(candidate: dict, *, seed: int, run_dir: Path, budget_steps: int, human_num: int,
              learning_result: dict, source: str, protocol: dict | None) -> dict:
    return {
        "code_hash": candidate["code_hash"], "run_dir": run_dir.as_posix(),
        "step": candidate.get("step"), "slot": candidate.get("slot"),
        "attempt": candidate.get("attempt"), "algo": "ppo", "human_num": human_num,
        "training_protocol": protocol, "scoring_version": candidate.get("scoring_version"),
        "weight_profile": candidate.get("weight_profile"),
        "dataset_digest": candidate["dataset_digest"], "budget_steps": budget_steps, "seed": seed,
        **summarize_eval(learning_result), "offline_metrics": candidate["offline_metrics"], "source": source,
    }


def import_archive_trials(args: argparse.Namespace, candidates: dict[str, dict]) -> None:
    cohort = f"PPO_GST_H{args.human_num}_"
    for entry in harvest_archive_entries(args.runs):
        archive = Path(entry["source"])
        if not entry["rl_ran"] or not archive.parent.name.startswith(cohort) or entry["iteration"] is None:
            continue
        step = int(entry["iteration"]) - 1
        code = entry["code"]
        code_hash = reward_code_hash(code)
        candidate = candidates.get(code_hash)
        if candidate is None:
            candidate = {"code_hash": code_hash, "offline_metrics": {}, "dataset_digest": None}
        summary_path = archive.parent / f"llm_candidates_{step}.json"
        winner = json.loads(summary_path.read_text(encoding="utf-8")).get("winner") if summary_path.is_file() else None
        candidate = {**candidate, "step": step, "slot": (winner or {}).get("slot"),
                     "attempt": (winner or {}).get("attempt")}
        for eval_file in sorted(archive.parent.glob(f"code_{step}/seed_*/tensorboard_log/eval/evaluations.npz")):
            seed = int(eval_file.parents[2].name.removeprefix("seed_"))
            if seed == 0:
                continue
            with np.load(eval_file, allow_pickle=False) as evaluation:
                timesteps = evaluation["timesteps"]
                if not len(timesteps):
                    continue
                counts = np.isfinite(evaluation["successes"]).sum(axis=1).tolist()
                # These historical H20 logs used the 20k/5/100 Gate 2 protocol.
                if len(timesteps) > 2 and counts[:-1] == [5] * (len(timesteps) - 1) and counts[-1] == 100 and (
                    np.diff(timesteps[:-1]) == 19980
                ).all():
                    protocol = training_protocol(gst=True, eval_freq=20_000, mid_episodes=5,
                                                 final_episodes=100, max_episode_steps=200)
                else:
                    protocol = None
                row = trial_row(
                    candidate, seed=seed, run_dir=archive.parent,
                    budget_steps=int(timesteps[-1]), human_num=args.human_num,
                    learning_result=evaluation, source=archive.as_posix(), protocol=protocol,
                )
            append_label(row, path=args.registry)


def stability_report(rows: list[dict], seeds: list[int], *, pilot: bool = False) -> dict:
    by_seed = {
        seed: {row["code_hash"]: row for row in rows if row["seed"] == seed}
        for seed in seeds
    }
    report = {}
    rng = np.random.default_rng(0)
    complete = set.intersection(*(set(data) for data in by_seed.values()))
    fields = ("success_at_1", "success_at_3", "curve_slope_3")
    if pilot:
        fields += ("mean_progress",)
    for field in fields:
        hashes = sorted(code for code in complete if all(by_seed[s][code][field] is not None for s in seeds))
        pairwise = {}
        intervals = {}
        for i, left in enumerate(seeds):
            for right in seeds[i + 1:]:
                x = np.array([by_seed[left][code][field] for code in hashes])
                y = np.array([by_seed[right][code][field] for code in hashes])
                valid = len(x) >= 3 and np.ptp(x) > 0 and np.ptp(y) > 0
                pair = f"{left}/{right}"
                pairwise[pair] = float(spearman_rho(x, y)) if valid else None
                intervals[pair] = None
                if valid and len(x) >= (12 if pilot else 30):
                    samples = []
                    for _ in range(1000):
                        indices = rng.integers(len(x), size=len(x))
                        a, b = x[indices], y[indices]
                        if np.ptp(a) > 0 and np.ptp(b) > 0:
                            samples.append(spearman_rho(a, b))
                    if samples:
                        intervals[pair] = np.quantile(samples, [0.025, 0.975]).tolist()
        report[field] = {"n": len(hashes), "spearman_between_seeds": pairwise, "ci95": intervals}
    return report


def run_trial(args: argparse.Namespace, candidate: dict, seed: int) -> None:
    import torch

    from code_generation.self_reflection.crowdnav_ppo_train import train_ppo
    from code_generation.self_reflection.utils import set_seed_everywhere

    torch.set_num_threads(4)
    protocol_tag = f"H{args.human_num}_{args.budget_steps}_{args.eval_freq}_{args.mid_episodes}_{args.final_episodes}"
    run_dir = args.trial_dir / protocol_tag / candidate["code_hash"] / f"seed_{seed}"
    eval_path = run_dir / "eval/evaluations.npz"
    start = perf_counter()
    try:
        with np.load(eval_path, allow_pickle=False) as saved:
            result = {key: saved[key] for key in saved.files}
        if int(result["timesteps"][-1]) != args.actual_budget_steps:
            raise ValueError("Evaluation file has a different PPO training budget")
    except (OSError, ValueError, IndexError, KeyError):
        set_seed_everywhere(seed, torch.cuda.is_available())
        _, result, _ = train_ppo(
            task_name="circle-crossing-v0", seed=seed, total_steps=args.budget_steps,
            use_ground_truth_reward=False, reward_code=candidate["code"], save_dir=str(run_dir.resolve()),
            eval_freq_steps=args.eval_freq, n_eval_episodes=args.mid_episodes,
            final_eval_episodes=args.final_episodes, max_episode_steps=200,
        )
        append_cost_event(
            str(args.work_dir), stage="gate1_reward_label", llm_calls=0,
            rl_steps=int(result["timesteps"][-1]), wall_s=perf_counter() - start,
            extra={"code_hash": candidate["code_hash"], "seed": seed},
        )
    actual_steps = int(result["timesteps"][-1])
    row = trial_row(candidate, seed=seed, run_dir=run_dir, budget_steps=actual_steps,
                    human_num=args.human_num, learning_result=result, source="gate1_label_job",
                    protocol=args.training_protocol)
    append_label(row, path=args.registry)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("results/datasets/crowdnav_ds_v1"))
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--registry", type=Path)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--trial-dir", type=Path)
    parser.add_argument("--human-num", type=int, default=20)
    parser.add_argument("--budget-steps", type=int)
    parser.add_argument("--eval-freq", type=int)
    parser.add_argument("--mid-episodes", type=int, default=5)
    parser.add_argument("--final-episodes", type=int)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--target-rewards", type=int)
    parser.add_argument("--pilot", action="store_true",
                        help="Run an exploratory 12-reward study with separate outputs")
    parser.add_argument("--train", action="store_true", help="Run missing trial checkpoints")
    args = parser.parse_args(argv)
    study = "gate1_labeling_pilot" if args.pilot else "gate1_labeling"
    args.work_dir = args.work_dir if args.work_dir is not None else Path("results") / study
    args.trial_dir = args.trial_dir if args.trial_dir is not None else Path("logs") / study / "trials"
    if args.registry is None:
        args.registry = args.work_dir / "reward_labels.jsonl" if args.pilot else DEFAULT_REGISTRY
    if args.budget_steps is None:
        args.budget_steps = 12_000 if args.pilot else 250_000
    if args.eval_freq is None:
        args.eval_freq = 3_000 if args.pilot else 20_000
    if args.final_episodes is None:
        args.final_episodes = 20 if args.pilot else 100
    if args.target_rewards is None:
        args.target_rewards = 12 if args.pilot else 30
    if args.pilot and (
        args.work_dir.resolve() == (_ROOT / "results/gate1_labeling").resolve()
        or args.trial_dir.resolve() == (_ROOT / "logs/gate1_labeling/trials").resolve()
        or args.registry.resolve() == DEFAULT_REGISTRY.resolve()
    ):
        parser.error("pilot outputs must use paths separate from the formal study")
    if len(set(args.seeds)) != len(args.seeds) or len(args.seeds) < 2 or min(args.seeds) <= 0:
        parser.error("provide at least two distinct positive training seeds")
    if min(args.budget_steps, args.eval_freq, args.mid_episodes, args.final_episodes) <= 0:
        parser.error("training and evaluation budgets must be positive")
    if args.pilot and args.target_rewards != 12:
        parser.error("the pilot requires exactly 12 rewards")
    if not args.pilot and args.target_rewards < 30:
        parser.error("the labeling study requires at least 30 distinct rewards")
    args.actual_budget_steps = max(1, args.budget_steps // 30) * 30  # PPO rollout quantum.
    args.training_protocol = training_protocol(
        gst=True, eval_freq=args.eval_freq, mid_episodes=args.mid_episodes,
        final_episodes=args.final_episodes, max_episode_steps=200,
    )
    episodes = load_dataset_episodes(args.dataset)
    if {episode.scenario.human_num for episode in episodes} != {args.human_num}:
        parser.error("offline dataset human count does not match PPO training")

    args.work_dir.mkdir(parents=True, exist_ok=True)
    config = DatasetGateConfig(use_dataset_rescore=True, dataset_path=str(args.dataset))
    candidates = []
    rewards = controls() + import_executor_candidates(args.runs)
    for reward in rewards:
        try:
            gate = run_dataset_gate(config, reward_code=reward.code)
        except ValueError as exc:
            print(f"Skipping {reward.reward_id}: {exc}", flush=True)
            continue
        if not gate.scored:
            print(f"Skipping {reward.reward_id}: no offline score ({gate.reasons})", flush=True)
            continue
        candidates.append({
            **reward.meta, "name": reward.reward_id, "source": reward.source, "code": reward.code,
            "code_hash": reward_code_hash(reward.code), "offline_metrics": gate.metrics,
            "dataset_digest": gate.fingerprint["dataset"],
            "scoring_version": gate.fingerprint["scoring_version"],
            "weight_profile": gate.fingerprint["weight_profile"],
        })

    by_hash = {c["code_hash"]: c for c in candidates}
    if not args.pilot:
        import_archive_trials(args, by_hash)
    control_rows = [row for row in candidates if row["source"] == "control"]
    candidate_rows = [row for row in candidates if row["source"] != "control"]
    control_scores = {row["name"]: row["offline_metrics"]["composite"] for row in control_rows}
    controls_pass = len(control_scores) == 4 and all(
        control_scores[name] < control_scores["progress_baseline"] for name in ("random_projection", "hack_away")
    )
    order = (control_rows + stratified_order(candidate_rows))[:args.target_rewards]
    protocol = {
        "algo": "ppo", "gst": True, "human_num": args.human_num, "dataset": args.dataset.as_posix(),
        "budget_steps": args.budget_steps, "actual_budget_steps": args.actual_budget_steps,
        "eval_freq": args.eval_freq, "mid_episodes": args.mid_episodes,
        "final_episodes": args.final_episodes, "seeds": args.seeds,
    }
    atomic_write_text(args.work_dir / "label_plan.json", json.dumps(json_safe({
        "protocol": protocol, "pilot": args.pilot, "control_scores": control_scores,
        "controls_pass": controls_pass, "eligible_rewards": len(by_hash), "candidates": order,
    }), indent=2, allow_nan=False) + "\n")

    def matched_rows():
        return [row for row in load_labels("ppo", args.human_num, path=args.registry)
                if row["budget_steps"] == args.actual_budget_steps and row["code_hash"] in by_hash
                and row["dataset_digest"] == by_hash[row["code_hash"]]["dataset_digest"]
                and row.get("scoring_version") == by_hash[row["code_hash"]]["scoring_version"]
                and row.get("weight_profile") == by_hash[row["code_hash"]]["weight_profile"]
                and row.get("training_protocol") == args.training_protocol]

    selected_hashes = {candidate["code_hash"] for candidate in order}

    def publish_stability() -> tuple[bool, bool]:
        rows = [row for row in matched_rows() if row["code_hash"] in selected_hashes and row["seed"] in args.seeds]
        required = args.target_rewards * len(args.seeds)
        complete = len(rows) == required
        stability = stability_report(rows, args.seeds, pilot=args.pilot)
        go = not args.pilot and complete and controls_pass and any(
            metric["n"] >= 30 and all(value is not None and value >= 0.5
                                      for value in metric["spearman_between_seeds"].values())
            for metric in stability.values()
        )
        atomic_write_text(args.work_dir / "label_stability.json", json.dumps({
            "go": None if args.pilot else go, "controls_pass": controls_pass, "eligible_rewards": len(by_hash),
            "status": ("preliminary" if args.pilot else "complete") if complete else "pending",
            "selected_rewards": len(order), "completed_trials": len(rows),
            "required_trials": required, "stability": stability,
        }, indent=2, allow_nan=False) + "\n")
        return go, complete

    go, complete = publish_stability()
    if args.train and controls_pass and len(order) == args.target_rewards:
        os.environ["CARD_GST"] = "1"
        os.environ["CARD_HUMAN_NUM"] = str(args.human_num)
        labeled = {(r["code_hash"], r["seed"]) for r in matched_rows()}
        for candidate in order:
            for seed in args.seeds:
                if (candidate["code_hash"], seed) not in labeled:
                    print(f"Labeling {candidate['name']}, seed {seed}", flush=True)
                    run_trial(args, candidate, seed)
                    go, complete = publish_stability()
    return 0 if not args.train or go or (args.pilot and complete) else 1


if __name__ == "__main__":
    raise SystemExit(main())
