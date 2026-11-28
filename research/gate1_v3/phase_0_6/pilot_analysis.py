"""Summarize completed Phase 0.6 cohorts and paired scenario uncertainty."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from research.gate1_v3.phase_0_6.pilot_run import read, write


def wilson(n_positive, n, z=1.959963984540054):
    p = n_positive / n
    denom = 1 + z*z/n
    center = (p + z*z/(2*n)) / denom
    radius = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denom
    return [float(max(0.0, center-radius)), float(min(1.0, center+radius))]


def analyze(root):
    stages = [read(root / name) for name in ("stage_200k_results.json", "stage_500k_results.json")
              if (root / name).is_file()]
    rng = np.random.default_rng(4010)
    observations = []
    pairs = []
    for stage in stages:
        keyed = {(r["reward"], r["learner_seed"]): r for r in stage["trials"]}
        for (reward, seed), trial in keyed.items():
            rows = trial["eval_rows"]
            outcome = {k: sum(r[k] for r in rows) for k in ("success", "collision", "timeout")}
            assert len(rows) == 100 and sum(outcome.values()) == 100
            dest = {"stage": stage["stage"], "reward": reward, "learner_seed": seed}
            for outcome_name, count in outcome.items():
                dest[outcome_name] = {"count": count, "rate": count/100, "conditional_wilson95": wilson(count, 100)}
            for k in ("normalized_goal_progress", "discomfort_seconds", "geometric_overlap_steps",
                      "navigation_seconds", "path_efficiency", "steps"):
                finite = [r[k] for r in rows if r[k] is not None]
                dest[k] = {"mean": float(np.mean(finite)) if finite else None, "n": len(finite)}
            observations.append(dest)
        for seed in (1, 2):
            left = keyed["R0", seed]["eval_rows"]
            right = keyed["R1", seed]["eval_rows"]
            assert [r["effective_seed"] for r in left] == [r["effective_seed"] for r in right]
            draws = rng.integers(0, len(left), size=(10000, len(left)))
            result = {"stage": stage["stage"], "learner_seed": seed, "comparison": "R0 minus R1"}
            for key in ("success", "collision", "timeout", "normalized_goal_progress",
                        "discomfort_seconds", "geometric_overlap_steps", "steps"):
                diff = np.array([float(a[key])-float(b[key]) for a, b in zip(left, right, strict=True)])
                result[key] = {
                    "mean_difference": float(diff.mean()),
                    "paired_scenario_bootstrap95": np.quantile(diff[draws].mean(axis=1), [0.025, 0.975]).tolist(),
                    "by_scenario": diff.tolist(),
                }
            pairs.append(result)
    write(root / "paired_analysis.json", {
        "scope": "Intervals are conditional on each trained seed. Two seeds do not support general robustness claims.",
        "scenario_bootstrap_draws": 10000, "random_seed": 4010, "records": observations,
        "pairs": pairs, "locked_final_accessed": False,
        "qualification": {str(s["stage"]): s["qualification"] for s in stages},
    })
    if not observations:
        return
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True, layout="constrained")
    trade, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    for reward, color in (("R0", "#235798"), ("R1", "#b35423")):
        for seed, marker in ((1, "o"), (2, "s")):
            series = [r for r in observations if (r["reward"], r["learner_seed"]) == (reward, seed)]
            x = [r["stage"]/1000 for r in series]
            success = [100*r["success"]["rate"] for r in series]
            collision = [100*r["collision"]["rate"] for r in series]
            label = f"{reward} · seed {seed}"
            for axis, y in zip(axes, (success, collision), strict=True):
                axis.plot(x, y, color=color, marker=marker, label=label)
            ax.plot(collision, success, color=color, marker=marker, label=label)
            for s, c, n in zip(success, collision, x, strict=True):
                ax.annotate(f"{n:g}k", (c, s), xytext=(5, 4), textcoords="offset points", fontsize=8)
    for axis, label in zip(axes, ("Success (%)", "Collision (%)"), strict=True):
        axis.set(xlabel="Training steps (thousands)", ylabel=label, ylim=(-2, 102))
        axis.grid(alpha=.2)
    axes[0].legend()
    ax.set(xlabel="Collision (%)", ylabel="Success (%)", xlim=(-2,102), ylim=(-2,102))
    ax.axvline(10, color="0.5", linestyle="--", linewidth=1)
    ax.grid(alpha=.2)
    ax.legend()
    figure.savefig(root / "learning_curves.png", dpi=160)
    trade.savefig(root / "success_collision_tradeoff.png", dpi=160)
    plt.close("all")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.root)


if __name__ == "__main__":
    main()
