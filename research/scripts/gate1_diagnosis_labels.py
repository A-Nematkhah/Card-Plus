"""Compare prespecified safety-aware labels in the completed SAC/H10 study."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from card_plus.io_utils import atomic_write_text  # noqa: E402
from research.scripts.gate1_diagnosis_common import (  # noqa: E402
    LABELS, LABEL_LAMBDAS, OUTPUT, REGISTRY, STUDY, correlate, format_stat, load_study, study_labels, write_json,
)

SCORES = ("composite", "offline_rank", "separation", "anti_hack", "intra_scenario")
CONTROL_NAMES = ("hack_away", "sparse", "progress_baseline", "random_projection")


def control_order(controls: dict, candidates: list[dict]) -> dict:
    result = {}
    for label in LABELS:
        hack, sparse, baseline, random = [controls[k]["seed_mean"][label]["value"] for k in CONTROL_NAMES]
        panel = [r["seed_mean"][label]["value"] for r in candidates]
        known = [v for v in panel if v is not None]
        result[label] = {
            "hack_below_sparse_below_baseline_and_random": (
                hack < sparse < min(baseline, random) if None not in (hack, sparse, baseline, random) else None
            ),
            "baseline_above_random": baseline > random if None not in (baseline, random) else None,
            "n_candidates_above_baseline": sum(v > baseline for v in known) if baseline is not None else None,
            "n_candidates_defined": len(known),
        }
    original = result["mean_progress"]
    for row in result.values():
        row["improves_baseline_candidate_position"] = (
            row["n_candidates_above_baseline"] < original["n_candidates_above_baseline"]
            if row["n_candidates_defined"] == original["n_candidates_defined"]
            and row["n_candidates_above_baseline"] is not None
            and original["n_candidates_above_baseline"] is not None else None
        )
    return result


def render(report: dict) -> str:
    controls = report["controls"]
    ordering = report["control_order"]
    baseline = controls["progress_baseline"]["seed_mean"]["mean_progress"]["value"]
    random = controls["random_projection"]["seed_mean"]["mean_progress"]["value"]
    original = ordering["mean_progress"]
    lines = [
        "# Gate 1 safety-aware labels (EXPLORATORY)", "",
        "Seed means give equal weight to seeds and require a defined value for both. "
        "Episode counts are summed across seeds. Collision penalties are a fixed sensitivity analysis.",
        "", f"Original progress baseline {baseline:.3f}, random {random:.3f}. "
        f"Candidates above baseline {original['n_candidates_above_baseline']}/{original['n_candidates_defined']}.", "",
        "| Label | Hack | Sparse | Progress baseline | Random | Expected order | Baseline above random | "
        "Candidates above baseline | Improved baseline position |",
        "|---|---:|---:|---:|---:|---|---|---:|---|",
    ]
    for label in LABELS:
        measures = [controls[k]["seed_mean"][label] for k in CONTROL_NAMES]
        values = [f"{r['value']:.3f} (n={r['n_episodes']})" if r["value"] is not None else "Undefined"
                  for r in measures]
        r = ordering[label]
        lines.append("| " + " | ".join([
            label, *values, str(r["hack_below_sparse_below_baseline_and_random"]), str(r["baseline_above_random"]),
            f"{r['n_candidates_above_baseline']}/{r['n_candidates_defined']}",
            str(r["improves_baseline_candidate_position"]),
        ]) + " |")
    lines += ["", "| Label | Composite Spearman [95% iid CI] | Kendall [95% iid CI] |",
              "|---|---|---|"]
    for r in report["correlations"]:
        if r["scope"] == "seed_mean" and r["offline"] == "composite":
            lines.append(f"| {r['label']} | {format_stat(r['spearman'])} | {format_stat(r['kendall'])} |")
    lines += ["", "The JSON includes the full component matrix, per-seed control values, and episode counts. "
              "Use the cluster report for group-aware inference."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive.")
    plan, summary, trials, source = load_study(args.study, args.registry)
    labels = study_labels(plan, summary, trials, args.output / "checkpoint_replay.json")
    candidates = [r for r in plan["rewards"] if r["source"] != "control"]
    if len(candidates) != 26:
        raise ValueError("Expected 26 candidates.")
    panel = [labels[r["code_hash"]] for r in candidates]
    controls = {r["name"]: labels[r["code_hash"]] for r in plan["rewards"] if r["source"] == "control"}
    rows = []
    for scope in (*map(str, plan["train_seeds"]), "seed_mean"):
        for metric in SCORES:
            x = [r["offline_metrics"].get(metric) for r in candidates]
            for label in LABELS:
                y = [(r["seed_mean"] if scope == "seed_mean" else r["per_seed"][scope])[label]["value"] for r in panel]
                rows.append({"scope": scope, "offline": metric, "label": label,
                             **correlate(x, y, n_boot=args.bootstrap, seed=0)})
    report = {
        "status": "EXPLORATORY", "bootstrap_seed": 0, "bootstrap_draws": args.bootstrap,
        "penalty_sensitivity_lambdas": LABEL_LAMBDAS, "provenance": source, "n_candidates": len(candidates),
        "candidates": [{"name": r["name"], "code_hash": r["code_hash"], **v} for r, v in zip(candidates, panel)],
        "controls": controls, "control_order": control_order(controls, panel), "correlations": rows,
    }
    write_json(args.output / "labels.json", report)
    content = render(report)
    atomic_write_text(args.output / "labels.md", content)
    print(content)


if __name__ == "__main__":
    main()
