"""Compute exploratory offline and online rank correlations for Gate 1."""

import argparse
from itertools import combinations
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from card_plus.io_utils import atomic_write_text  # noqa: E402
from research.scripts.gate1_diagnosis_common import (  # noqa: E402
    EPISODE_FIELDS, OUTPUT, REGISTRY, STUDY, benjamini_hochberg, correlate, episode_means,
    format_stat, load_study, replay_missing, write_json,
)


def paired_rows(scope, left, right, pairs, n_boot):
    return [
        {"scope": scope, "x": a, "y": b, **correlate(left[a], right[b], n_boot=n_boot)}
        for a, b in pairs
    ]


def scatter_plots(rows, offline, online, output):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    by_metric = {}
    for row in sorted(rows, key=lambda r: abs(r["spearman"]["value"]), reverse=True):
        by_metric.setdefault(row["x"], row)
    paths = []
    for i, row in enumerate(list(by_metric.values())[:3], start=1):
        x, y = row["x"], row["y"]
        points = [(a, b) for a, b in zip(offline[x], online[y]) if a is not None and b is not None
                  and np.isfinite(a) and np.isfinite(b)]
        figure = Figure(figsize=(7.2, 4.6), layout="constrained")
        FigureCanvasAgg(figure)
        axis = figure.subplots()
        axis.scatter(*zip(*points), color="#145A85", edgecolor="white", s=56)
        axis.set(xlabel=f"Offline {x}", ylabel=f"Online {y}",
                 title=f"Exploratory | Spearman = {row['spearman']['value']:.2f} (n={row['n']})")
        axis.grid(alpha=0.2)
        path = output / f"scatter_{i:02d}.png"
        figure.savefig(path, dpi=150)
        paths.append({"file": path.name, "offline": x, "online": y})
    return paths


def render(report):
    lines = [
        "# Gate 1 component diagnosis (EXPLORATORY)", "",
        f"Candidates: **{report['n_candidates']}**. Four controls are reported separately.",
        f"Bootstrap: {report['bootstrap_draws']} paired candidate resamples. "
        f"Benjamini–Hochberg: {report['fdr_tests']} defined tests across all scopes and both statistics.",
        f"Offline provenance: {report['provenance']['compatible_registry_rows']} compatible registry rows. "
        "The study plan supplies the saved metrics when the registry lacks a matching reward.",
        f"Absent offline fields: {', '.join(report['not_stored_offline'])}.",
        f"Online fields absent from original trial JSON: {', '.join(report['missing_online_in_saved_trials']) or 'none'}.",
        f"Online fields unavailable after the requested replay: {', '.join(report['unavailable_online']) or 'none'}.", "",
        "| Offline metric | Online metric | n | Spearman [95% CI] | Kendall [95% CI] | BH q (rho / tau) |",
        "|---|---|---:|---|---|---|",
    ]
    means = [row for row in report["offline_online"] if row["scope"] == "seed_mean"]
    highlighted = [row for row in means if
                   (row["y"] == "mean_progress" and row["x"] in ("offline_rank", "separation", "anti_hack", "intra_scenario"))
                   or row["x"] == "composite"]
    highest = sorted(
        [r for r in means if r["spearman"]["value"] is not None],
        key=lambda r: abs(r["spearman"]["value"]), reverse=True,
    )
    for row in highest[:8] + highlighted:
        key = f"| {row['x']} | {row['y']} |"
        if any(line.startswith(key) for line in lines):
            continue
        q = " / ".join(f"{row[m]['q_bh']:.3g}" if row[m]["q_bh"] is not None else "—"
                       for m in ("spearman", "kendall"))
        lines.append(f"{key} {row['n']} | {format_stat(row['spearman'])} | {format_stat(row['kendall'])} | {q} |")
    lines += ["", "| Online pair (seed mean) | Spearman [95% CI] | Kendall [95% CI] |",
              "|---|---|---|"]
    for row in report["online_online"]:
        if row["scope"] == "seed_mean" and row["x"] == "mean_progress":
            lines.append(f"| {row['x']} vs {row['y']} | {format_stat(row['spearman'])} | "
                         f"{format_stat(row['kendall'])} |")
    lines += ["", "The three scatter plots show distinct offline metrics with the largest absolute "
              "seed-averaged Spearman association across online outcomes. The JSON has all pairs and per-seed rows."]
    lines.extend(f"- [{p['offline']} vs {p['online']}]({p['file']})" for p in report["plots"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--cluster", action="store_true", help="Write new group-aware reports alongside the iid diagnosis.")
    parser.add_argument("--iid_report", type=Path, default=OUTPUT / "components.json")
    parser.add_argument("--permutations", type=int, default=9999)
    parser.add_argument("--replay_missing", action="store_true",
                        help="Recover missing online measures from the saved 50k checkpoints without training.")
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive.")
    plan, summary, trials, provenance = load_study(args.study, args.registry)
    if args.cluster:
        if args.permutations < 1:
            parser.error("--permutations must be positive.")
        from research.scripts.gate1_diagnosis_cluster import run_cluster

        run_cluster(plan, summary, trials, provenance, args.study, args.output, args.iid_report,
                    args.bootstrap, args.permutations, seed=19)
        return
    candidates = [r for r in plan["rewards"] if r["source"] != "control"]
    if len(candidates) != 26:
        raise ValueError("Expected exactly 26 candidates, with controls excluded.")
    codes = {r["code_hash"] for r in candidates}
    trials = {key: row for key, row in trials.items() if key[0] in codes}
    missing = [field for field in EPISODE_FIELDS if any(field not in episode_means(r["episodes"])
                                                        for r in trials.values())]
    if missing:
        print(f"Original trial JSON lacks: {', '.join(missing)}.", flush=True)
    if missing:
        replay_missing(trials, summary["matched_scenario_hashes"], args.output / "checkpoint_replay.json",
                       allow_evaluation=args.replay_missing)
    recorded = sorted({
        name for reward in candidates for name, value in reward["offline_metrics"].items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    })
    offline = {key: [r["offline_metrics"].get(key) for r in candidates] for key in recorded}
    online = {}
    for seed in plan["train_seeds"]:
        measures = [episode_means(trials[r["code_hash"], seed]["episodes"]) for r in candidates]
        online[f"seed_{seed}"] = {k: [r.get(k) for r in measures] for k in EPISODE_FIELDS}
    seed_scopes = list(online.values())
    online["seed_mean"] = {
        k: [float(np.mean(v)) if all(i is not None for i in v) else None
            for v in zip(*(scope[k] for scope in seed_scopes))] for k in EPISODE_FIELDS
    }
    offline_online, online_online = [], []
    for scope, values in online.items():
        offline_online += paired_rows(scope, offline, values, ((x, y) for x in offline for y in values), args.bootstrap)
        online_online += paired_rows(scope, values, values, combinations(values, 2), args.bootstrap)
    stats = [r[m] for r in offline_online + online_online for m in ("spearman", "kendall")]
    for stat, q in zip(stats, benjamini_hochberg([stat["p"] for stat in stats])):
        stat["q_bh"] = q
        stat["exploratory_q_below_0_05"] = q is not None and q < 0.05
    args.output.mkdir(parents=True, exist_ok=True)
    plots = scatter_plots([r for r in offline_online if r["scope"] == "seed_mean"
                           and r["spearman"]["value"] is not None], offline, online["seed_mean"], args.output)
    unavailable = [k for k, values in online["seed_mean"].items() if any(v is None for v in values)]
    result = {
        "status": "EXPLORATORY", "n_candidates": len(candidates), "controls_excluded": len(plan["rewards"]) - len(candidates),
        "bootstrap_draws": args.bootstrap, "bootstrap_unit": "paired candidate, conditional on both seeds and the scenarios",
        "fdr_family": "all defined offline-online and online-online tests across both estimators and all seed scopes",
        "fdr_tests": sum(stat["p"] is not None for stat in stats), "provenance": provenance,
        "offline_metrics": recorded, "not_stored_offline": [k for k in
            ("learnability_bonus", "reward_density", "stationary_mean") if k not in recorded],
        "missing_online_in_saved_trials": missing,
        "unavailable_online": unavailable,
        "online_metric_provenance": {field: ("incomplete" if field in unavailable
                                             else "verified_checkpoint_replay" if field in missing
                                             else "saved_per_episode")
                                     for field in EPISODE_FIELDS},
        "offline_online": offline_online, "online_online": online_online, "plots": plots,
    }
    write_json(args.output / "components.json", result)
    atomic_write_text(args.output / "components.md", render(result))
    print(f"Exploratory report saved for {len(candidates)} candidates and {len(recorded)} offline metrics.")


if __name__ == "__main__":
    main()
