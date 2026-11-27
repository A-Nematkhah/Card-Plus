"""Check whether short-run SAC/H10 progress predicts longer-run performance."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from card_plus.io_utils import atomic_write_text  # noqa: E402
from research.scripts.gate1_diagnosis_common import (  # noqa: E402
    LABELS, OUTPUT, REGISTRY, ROOT, STUDY, benjamini_hochberg, check_scenarios, correlate, episode_means, evaluate_checkpoint,
    format_stat, load_study, provenance_path, read_json, sac_args, study_labels, summarize_labels, write_json,
)
from research.scripts.gate1_diagnosis_cluster import archive_groups  # noqa: E402
from research.scripts.gate1_diagnosis_partial import CONTROLS, SCORES, offline_features, partial_inference  # noqa: E402

PRIMARY = "success_rate"
SECONDARY = ("collision_free_rate", "collision_rate", "timeout_rate", "mean_progress", "mean_episode_length")
PRIMARY_PREDICTORS = ("composite", "mean_collided", "progress_50k", "collision_free_rate_50k")
BOOTSTRAP_SEED = 41
PARTIAL_PERMUTATIONS = 4999


def select_rewards(plan, trials, selection="progress_extremes"):
    def progress(reward):
        return float(np.mean([trials[reward["code_hash"], seed]["mean_progress"]
                              for seed in plan["train_seeds"]]))

    candidates = sorted(
        (dict(r, progress_50k=progress(r)) for r in plan["rewards"] if r["source"] != "control"),
        key=lambda r: (r["progress_50k"], r["name"]),
    )
    if len(candidates) != 26:
        raise ValueError("Expected the original 26 candidate rewards.")
    baseline = next(r for r in plan["rewards"] if r["name"] == "progress_baseline")
    if selection == "corners":
        return select_corners(candidates) + [
            dict(baseline, progress_50k=progress(baseline), selection="anchor", reason="Progress baseline anchor.")
        ]
    by_hash = {r["code_hash"]: r for r in ranked_candidates(candidates)}
    return ([dict(by_hash[r["code_hash"]], selection="highest", reason="Highest 50k progress.")
             for r in reversed(candidates[-5:])]
            + [dict(by_hash[r["code_hash"]], selection="lowest", reason="Lowest 50k progress.") for r in candidates[:5]]
            + [dict(baseline, progress_50k=progress(baseline), selection="anchor")])


def ranked_candidates(candidates: list[dict]) -> list[dict]:
    """Use descending ranks with reward-name tie breaking."""
    by_name = sorted(candidates, key=lambda r: r["name"])
    scores = [offline_features(r) for r in by_name]
    if len({r["code_hash"] for r in by_name}) != len(by_name):
        raise ValueError("Duplicate candidate code hashes.")
    if any(not np.isfinite([m["composite"], m["mean_collided"], r["progress_50k"]]).all()
           for r, m in zip(by_name, scores)):
        raise ValueError("Corners require finite composite, progress and mean_collided.")
    by_score = sorted(range(len(by_name)), key=lambda i: (-scores[i]["composite"], by_name[i]["name"]))
    by_progress = sorted(range(len(by_name)), key=lambda i: (-by_name[i]["progress_50k"], by_name[i]["name"]))
    composite_rank = {i: rank for rank, i in enumerate(by_score, 1)}
    progress_rank = {i: rank for rank, i in enumerate(by_progress, 1)}
    return [dict(r, composite_rank=composite_rank[i], progress_rank=progress_rank[i])
            for i, r in enumerate(by_name)]


def select_corners(candidates: list[dict]) -> list[dict]:
    ranked = ranked_candidates(candidates)
    n = len(ranked)
    third = n // 3
    corners = [(a, b) for a in ("high", "low") for b in ("high", "low") for _ in range(2)]

    def distance(r, directions):
        ranks = (r["composite_rank"], r["progress_rank"])
        tails = tuple(rank - 1 if side == "high" else n - rank for rank, side in zip(ranks, directions))
        outside = sum(max(0, rank - third + 1) for rank in tails)
        return outside, sum(tails)

    # Globally prefer strict corner seats, then minimize the distance outside the requested thirds.
    cost = []
    for corner in corners:
        row = []
        for r in ranked:
            outside, extreme = distance(r, corner)
            row.append(int(outside > 0) * 100_000 + 100 * outside + extreme)
        cost.append(row)
    slots, indices = linear_sum_assignment(cost)
    selected = []
    for slot, index in zip(slots, indices):
        r, (a, b) = ranked[index], corners[slot]
        outside, _ = distance(r, corners[slot])
        reason = (f"Fallback outside requested thirds by {outside} rank positions; joint nearest available assignment."
                  if outside else "Within both requested rank thirds.")
        selected.append(dict(r, selection=f"{a}_composite_{b}_progress", reason=reason))
    taken = {r["code_hash"] for r in selected}
    remaining = [r for r in ranked if r["code_hash"] not in taken]
    for label, direction in (("highest_mean_collided", -1), ("lowest_mean_collided", 1)):
        reward = min(remaining, key=lambda r: (direction * offline_features(r)["mean_collided"], r["name"]))
        selected.append(dict(reward, selection=label, reason="Most extreme mean_collided among unselected candidates."))
        remaining.remove(reward)
    return selected


def digest(payload) -> str:
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def selection_rows(selected):
    return [{
        "name": r["name"], "code_hash": r["code_hash"], "role": r["selection"],
        "composite": r["offline_metrics"]["composite"], "composite_rank": r.get("composite_rank"),
        "progress_50k": r["progress_50k"], "progress_rank": r.get("progress_rank"),
        "mean_collided": r["offline_metrics"]["mean_collided"], "reason": r.get("reason", "Progress baseline anchor."),
    } for r in selected]


def freeze_or_verify(path: Path, expected: dict, *, dry_run: bool) -> None:
    if path.is_file():
        if read_json(path) != expected:
            raise ValueError(f"Preregistration or selection hash does not match {path}. Use the original settings or a separate output directory.")
    elif dry_run:
        write_json(path, expected)
    else:
        raise ValueError(f"Missing preregistration or selection file {path}. Run the dry run first.")


def estimate_hours(summary, baseline_steps, budgets, n_rewards, n_seeds):
    return summary["seconds"] / 3600 / summary["completed_trials"] / baseline_steps * sum(budgets) * n_rewards * n_seeds


def preregister(args, plan, summary, selected, seeds, budgets):
    rows = selection_rows(selected)
    selection_hash = digest(rows)
    prefix = ("label_validity_pilot" if args.pilot else "label_validity"
              if args.selection == "corners" else "label_validity_progress_extremes")
    selection_path = args.output / f"{prefix}_selection.json"
    prereg_path = args.output / f"{prefix}_prereg.json"
    supplemental = [args.label] if args.label else list(LABELS)
    prereg = {
        "status": "EXPLORATORY", "mode": "pilot" if args.pilot else "full",
        "selection": "anchor_only" if args.pilot else args.selection,
        "selection_hash": selection_hash, "steps": budgets, "seeds": seeds,
        "evaluation": plan["evaluation"], "validation_case_hash": digest(summary["matched_scenario_hashes"]),
        "primary_outcome": PRIMARY, "secondary_outcomes": list(SECONDARY),
        "hypotheses": [] if args.pilot else [
            {"predictor": predictor, "outcome": PRIMARY, "statistics": ["Spearman", "Kendall tau-b"],
             "interval": "paired reward bootstrap 95% CI", "anchor_included": True}
            for predictor in PRIMARY_PREDICTORS
        ],
        "partial_analysis": None if args.pilot else {
            "predictors": list(SCORES), "outcomes": list(LABELS), "controls": [list(c) for c in CONTROLS],
            "target": "candidate-only; anchor has no archive group", "minimum_complete_candidates": 6,
            "statistics": ["partial Spearman", "iid and archive-bootstrap 95% CI",
                           "within-archive nuisance-residual permutation p", "BH q"],
            "permutations": PARTIAL_PERMUTATIONS,
        },
        "supplemental": {"50k_predictors": [] if args.pilot else supplemental,
                         "long_targets": ["mean_progress", "success_rate", "same predictor label"],
                         "anchor_excluded": True},
        "outcome_summary": "equal-weight seed mean per reward; percentile bootstrap across selected rewards",
        "bootstrap_draws": args.bootstrap, "random_seed": BOOTSTRAP_SEED,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    prereg["prereg_hash"] = digest(prereg)
    selection_doc = {"status": "EXPLORATORY", "selection_hash": selection_hash, "rewards": rows}
    # Check both files before either write, to avoid a partial registration when a path is occupied.
    for path, expected in ((selection_path, selection_doc), (prereg_path, prereg)):
        if path.exists() or not args.dry_run:
            freeze_or_verify(path, expected, dry_run=False)
    for path, expected in ((selection_path, selection_doc), (prereg_path, prereg)):
        freeze_or_verify(path, expected, dry_run=args.dry_run)
    return prereg, selection_path, prereg_path, selection_doc


def train_trial(reward, seed, steps, hashes, checkpoint_dir):
    """Use the study's SAC hyperparameters and reward executor, then evaluate only on validation."""
    import torch
    from stable_baselines3 import SAC
    from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecNormalize
    from code_generation.self_reflection.crowdnav_env_utils import make_env
    from code_generation.self_reflection.utils import set_seed_everywhere

    os.environ.update(CARD_GST="0", CARD_HUMAN_NUM="10", CARD_SAC_NORM_REWARD="1")
    args = sac_args(steps)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = checkpoint_dir / "latest_model.zip"
    start = perf_counter()
    finished = checkpoint.is_file() and SAC.load(str(checkpoint), device="cpu").num_timesteps == steps
    if not finished:
        env = DummyVecEnv([make_env(
            args, seed=seed, max_episode_steps=args.max_episode_steps,
            use_ground_truth_reward=False, reward_code=reward["code"],
        )])
        env = VecNormalize(VecMonitor(env), norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=0.99)
        try:
            env.seed(seed)
            env.reset()
            set_seed_everywhere(seed, torch.cuda.is_available())
            torch.set_num_threads(args.torch_threads)
            model = SAC(
                "MlpPolicy", env, policy_kwargs={"net_arch": [256, 256]}, verbose=1,
                batch_size=256, gamma=0.99, learning_rate=0.0003, tau=0.005,
                learning_starts=1000, ent_coef="auto_0.1", seed=seed,
            )
            model.learn(total_timesteps=steps)
            staged = checkpoint.with_name("latest_model.tmp.zip")
            model.save(str(staged))
            os.replace(staged, checkpoint)
        finally:
            env.close()
    episodes = evaluate_checkpoint(checkpoint, steps, hashes)
    return {
        "name": reward["name"], "code_hash": reward["code_hash"], "seed": seed, "steps": steps,
        "checkpoint": provenance_path(checkpoint), "seconds": perf_counter() - start,
        **episode_means(episodes), "episodes": episodes,
    }


def markdown(report):
    lines = [
        "# Gate 1 label validity (EXPLORATORY)", "",
        f"Budget: {report['steps']:,} steps from scratch. Seeds: {report['seeds']}.",
        f"Selection: {report['selection']}. n=11 gives low power; estimates are indicative. "
        "The anchor is included in the primary tests and excluded from the supplemental and grouped partial analyses.", "",
        "| Preregistered predictor | Long-run success Spearman [95% CI] | Kendall [95% CI] |",
        "|---|---|---|",
    ]
    for key, stats in report["primary_correlations"].items():
        lines.append(f"| {key} | {format_stat(stats['spearman'])} | {format_stat(stats['kendall'])} |")
    lines += ["", "| Long-run outcome | Mean across rewards | 95% bootstrap CI |", "|---|---:|---|"]
    for key, stats in report["outcomes"].items():
        ci = stats["ci95"]
        formatted = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "Undefined"
        value = stats["mean"]
        lines.append(f"| {key} | {f'{value:.3f}' if value is not None else 'Undefined'} | {formatted} |")
    lines += ["",
        "| 50k label | Long-run label | Spearman [95% CI] | Kendall [95% CI] |",
        "|---|---|---|---|",
    ]
    for label, outcomes in report["correlations"].items():
        for target, stats in outcomes.items():
            lines.append(f"| {label} | {target} | {format_stat(stats['spearman'])} | {format_stat(stats['kendall'])} |")
    lines += ["", "| Reward | Selection | Progress at 50k | Long-run progress | Long-run success |",
              "|---|---|---:|---:|---:|"]
    for row in report["rewards"]:
        lines.append(f"| {row['name']} | {row['selection']} | {row['progress_50k']:.4f} | "
                     f"{row['mean_progress']:.4f} | {row['success_rate']:.1%} |")
    lines += ["", "The JSON includes partial analysis and per-reward outcomes."]
    return "\n".join(lines) + "\n"


def trial_result(args, reward, seed, steps, summary):
    identity = Path(f"steps_{steps}") / reward["code_hash"] / f"seed_{seed}"
    path = args.output / "long_trials" / identity.with_suffix(".json")
    if path.is_file():
        row = read_json(path)
    else:
        print(f"Running {reward['name']} with seed {seed} at {steps:,} steps.", flush=True)
        row = train_trial(reward, seed, steps, summary["matched_scenario_hashes"],
                          ROOT / "logs/gate1_label_validity" / identity)
        write_json(path, row)
    if (row["code_hash"], row["seed"], row["steps"]) != (reward["code_hash"], seed, steps):
        raise ValueError(f"Cached trial metadata differs: {path}")
    check_scenarios(row["episodes"], summary["matched_scenario_hashes"])
    return row["episodes"]


def bootstrap_outcome(values, n_boot):
    x = np.array([v for v in values if v is not None and np.isfinite(v)])
    if not len(x):
        return {"n": 0, "mean": None, "ci95": None}
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(x), size=(n_boot, len(x)))
    return {"n": len(x), "mean": float(np.mean(x)), "ci95": np.quantile(x[draws].mean(axis=1), [0.025, 0.975]).tolist()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[3, 4])
    parser.add_argument("--selection", choices=("progress_extremes", "corners"), default="corners")
    parser.add_argument("--pilot", action="store_true", help="Evaluate the anchor at the pilot budgets only.")
    parser.add_argument("--pilot_steps", type=int, nargs="+", default=[200_000, 500_000])
    parser.add_argument("--allow_seed_reuse", action="store_true")
    parser.add_argument("--label", choices=("mean_progress", "progress_noncollided", "safe_progress", "success_rate"),
                        help="Restrict the 50k predictor label. By default report every label.")
    parser.add_argument("--bootstrap", type=int, default=2000)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry_run", dest="dry_run", action="store_true", default=True)
    mode.add_argument("--no_dry_run", dest="dry_run", action="store_false",
                      help="Explicitly authorize SAC training.")
    args = parser.parse_args(argv)
    if args.steps <= 50_000 or min(args.pilot_steps) <= 50_000 or len(set(args.pilot_steps)) != len(args.pilot_steps):
        parser.error("Long budgets must exceed 50,000 steps and pilot budgets must be distinct.")
    if min(args.seeds) <= 0 or len(args.seeds) != len(set(args.seeds)):
        parser.error("Provide distinct positive training seeds.")
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive.")
    plan, summary, trials, _ = load_study(args.study, args.registry)
    seeds = [3] if args.pilot else args.seeds
    budgets = args.pilot_steps if args.pilot else [args.steps]
    reused = sorted(set(seeds) & set(plan["train_seeds"]))
    if reused and not args.allow_seed_reuse:
        raise ValueError(f"Requested seeds overlap the 50k study: {reused}. Use fresh seeds or --allow_seed_reuse.")
    if args.allow_seed_reuse:
        print("WARNING: --allow_seed_reuse permits replaying part of the original training trajectory.")
    full_selection = select_rewards(plan, trials, args.selection)
    selected = [r for r in full_selection if r["selection"] == "anchor"] if args.pilot else full_selection
    prereg, selection_path, prereg_path, selection_doc = preregister(args, plan, summary, selected, seeds, budgets)
    full_hours = estimate_hours(summary, plan["training_steps"], [args.steps], len(full_selection), len(args.seeds))
    pilot_hours = estimate_hours(summary, plan["training_steps"], args.pilot_steps, 1, 1)
    print("EXPLORATORY label-validity check.")
    print(f"Selection: {prereg['selection']}.")
    print("Range caveat: deliberately sampling extremes can change associations relative to the full panel.")
    print(f"Seed policy: 50k seeds {plan['train_seeds']}, requested seeds {seeds}; overlap {reused}.")
    print(f"50k predictor labels: {args.label or ', '.join(LABELS)}.")
    print("Role | Reward | Composite (rank) | 50k progress (rank) | Mean collided | Reason")
    for row in selection_doc["rewards"]:
        print(f"{row['role']} | {row['name']} | {row['composite']:.5f} ({row['composite_rank']}) | "
              f"{row['progress_50k']:.5f} ({row['progress_rank']}) | {row['mean_collided']:.5f} | {row['reason']}")
    print(f"Full study: {len(full_selection) * len(args.seeds)} trials "
          f"({len(full_selection)} rewards x {len(args.seeds)} seeds {args.seeds}), "
          f"{args.steps:,} steps each; {full_hours:.1f} hours.")
    print(f"Pilot: {len(args.pilot_steps)} trials (1 reward x 1 seed [3] x {len(args.pilot_steps)} budgets), "
          f"steps {args.pilot_steps}; {pilot_hours:.1f} hours.", flush=True)
    print("Serial estimates scale the recorded per-trial time linearly by steps. Recorded time includes evaluation.")
    print(f"Selection hash: {prereg['selection_hash']}. Preregistration: {provenance_path(prereg_path)}.")
    if args.dry_run:
        print("DRY RUN: no training or checkpoint evaluation was started.")
        return 0

    result_prefix = "label_validity_pilot" if args.pilot else "label_validity"
    for name in (f"{result_prefix}.json", f"{result_prefix}.md"):
        if (args.output / name).exists():
            raise FileExistsError(f"Existing report must be preserved: {args.output / name}. Choose --output.")
    # Reuse the study-local compatibility package if it is available.
    deps = ROOT / "logs/sac_h10_rank_pilot/deps"
    if deps.is_dir():
        sys.path.append(str(deps))
    raw_trials = {
        (r["code_hash"], seed, budget): trial_result(args, r, seed, budget, summary)
        for r in selected for seed in seeds for budget in budgets
    }
    freeze_or_verify(selection_path, selection_doc, dry_run=False)
    freeze_or_verify(prereg_path, prereg, dry_run=False)
    if args.pilot:
        rows = [{"steps": budget, **episode_means(raw_trials[selected[0]["code_hash"], 3, budget])}
                for budget in budgets]
        write_json(args.output / "label_validity_pilot.json", {
            "status": "EXPLORATORY", "prereg_hash": prereg["prereg_hash"], "seed": 3, "budgets": rows,
        })
        content = ("# Task C budget pilot (EXPLORATORY)\n\n"
                   "| Steps | Success | Collision | Timeout | Mean progress |\n|---:|---:|---:|---:|---:|\n"
                   + "\n".join(f"| {r['steps']} | {r['success_rate']:.1%} | {r['collision_rate']:.1%} | "
                               f"{r['timeout_rate']:.1%} | {r['mean_progress']:.4f} |" for r in rows) + "\n")
        atomic_write_text(args.output / "label_validity_pilot.md", content)
        print(content)
        return 0
    baseline_labels = study_labels(plan, summary, trials, args.output / "checkpoint_replay.json")
    output_rows = []
    for reward in selected:
        episodes_by_seed = {seed: raw_trials[reward["code_hash"], seed, args.steps] for seed in seeds}
        per_seed = {str(seed): episode_means(episodes) for seed, episodes in episodes_by_seed.items()}
        long_labels = summarize_labels(episodes_by_seed)
        online_50k = baseline_labels[reward["code_hash"]]
        features = {key: float(value) if np.isfinite(value) else None
                    for key, value in offline_features(reward).items()}
        outcomes = {k: long_labels["seed_mean"][k]["value"] if k in LABELS
                    else float(np.mean([v[k] for v in per_seed.values()])) if all(k in v for v in per_seed.values())
                    else None for k in (PRIMARY, *SECONDARY)}
        output_rows.append({
            **{k: reward[k] for k in ("name", "selection", "progress_50k")}, "per_seed": per_seed,
            "labels_50k": online_50k, "labels_long": long_labels, **outcomes,
            "predictors": features | {"progress_50k": reward["progress_50k"],
                                      "collision_free_rate_50k": online_50k["seed_mean"]["collision_free_rate"]["value"]},
        })
    panel = [r for r in output_rows if r["selection"] != "anchor"]
    correlations = {
        label: {target: correlate(
            [r["labels_50k"]["seed_mean"][label]["value"] for r in panel],
            [r["labels_long"]["seed_mean"][target]["value"] for r in panel],
            n_boot=args.bootstrap, seed=BOOTSTRAP_SEED,
        ) for target in dict.fromkeys(("mean_progress", "success_rate", label))}
        for label in ((args.label,) if args.label else LABELS)
    }
    primary = {k: correlate([r["predictors"][k] for r in output_rows], [r[PRIMARY] for r in output_rows],
                            n_boot=args.bootstrap, seed=BOOTSTRAP_SEED) for k in PRIMARY_PREDICTORS}
    group_source = read_json(args.study / "gate1_grouped_redesign.json")
    groups = archive_groups(panel, group_source)
    partial = []
    for x in SCORES:
        for label in LABELS:
            for controls in CONTROLS:
                a = [r["predictors"][x] for r in panel]
                b = [r["labels_long"]["seed_mean"][label]["value"] for r in panel]
                z = np.array([[r["predictors"][k] for k in controls] for r in panel], dtype=float)
                complete = int(np.isfinite(np.column_stack([a, b, z]).astype(float)).all(axis=1).sum())
                stats = partial_inference(a, b, z, groups, n_boot=args.bootstrap,
                                          n_perm=PARTIAL_PERMUTATIONS, seed=BOOTSTRAP_SEED) if complete >= 6 else {
                    "n": complete, "rho": None, "grouped_p": None, "reason": "Fewer than six complete candidates.",
                }
                partial.append({"offline": x, "label": label, "controls": controls, **stats})
    for row, q in zip(partial, benjamini_hochberg([r["grouped_p"] for r in partial])):
        row["q_bh"] = q
    report = {"status": "EXPLORATORY", "n": len(output_rows), "steps": args.steps, "seeds": args.seeds,
              "prereg_hash": prereg["prereg_hash"], "selection": args.selection,
              "baseline_seeds": plan["train_seeds"], "evaluation": plan["evaluation"],
              "reused_seeds": reused, "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_draws": args.bootstrap,
              "limitation": "n=11 gives low power; estimates are indicative and conditional on selection.",
              "rewards": output_rows, "correlations": correlations, "primary_correlations": primary,
              "outcomes": {k: bootstrap_outcome([r[k] for r in output_rows], args.bootstrap) for k in (PRIMARY, *SECONDARY)},
              "candidate_only_partial": partial}
    write_json(args.output / "label_validity.json", report)
    content = markdown(report)
    atomic_write_text(args.output / "label_validity.md", content)
    print(content)
    return 0


if __name__ == "__main__":
    sys.exit(main())
