"""Exploratory rank-residual analysis of the completed Gate 1 diagnosis."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from card_plus.io_utils import atomic_write_text  # noqa: E402
from research.scripts.gate1_diagnosis_cluster import archive_groups  # noqa: E402
from research.scripts.gate1_diagnosis_common import (  # noqa: E402
    LABELS, OUTPUT, STUDY, benjamini_hochberg, cluster_resamples, correlate, permute_within_groups,
    provenance_path, read_json, write_json,
)
from research.scripts.gate1_diagnosis_labels import SCORES  # noqa: E402

CONTROLS = (("mean_collided",), ("return_std",), ("mean_collided", "return_std"), ("penalty_ratio",))


def numeric(value) -> float:
    return float(value) if value is not None else float("nan")


def offline_features(reward: dict) -> dict[str, float]:
    metrics = reward["offline_metrics"]
    scale = numeric(metrics.get("return_std"))
    return {key: numeric(metrics.get(key)) for key in (*SCORES, "mean_collided", "return_std")} | {
        "penalty_ratio": numeric(metrics.get("gap_success_collided")) / scale
        if np.isfinite(scale) and scale > 0 else float("nan"),
    }


def rank_residuals(data: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Regress the two outcome ranks on an intercept and average control ranks."""
    ranks = rankdata(data, axis=-2)
    design = np.concatenate([np.ones_like(ranks[..., :1]), ranks[..., 2:]], axis=-1)
    inverse = np.linalg.pinv(design)
    residuals = ranks[..., :2] - design @ (inverse @ ranks[..., :2])
    return residuals, design, inverse


def residual_correlation(residuals: np.ndarray, design: np.ndarray) -> np.ndarray:
    x, y = residuals[..., 0], residuals[..., 1]
    denom = np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1)
    valid = (
        (design.shape[-2] > np.linalg.matrix_rank(design) + 1)
        & (np.linalg.norm(x, axis=-1) > 1e-10) & (np.linalg.norm(y, axis=-1) > 1e-10)
    )
    return np.divide(np.sum(x * y, axis=-1), denom, out=np.full(np.shape(denom), np.nan), where=valid)


def partial_spearman(x, y, controls) -> float | None:
    z = np.asarray(controls, dtype=float)
    data = np.column_stack([x, y, z])
    data = data[np.isfinite(data).all(axis=1)]
    if len(data) < 3:
        return None
    residuals, design, _ = rank_residuals(data)
    value = float(residual_correlation(residuals, design))
    return value if np.isfinite(value) else None


def interval(values) -> list[float] | None:
    data = np.asarray(values, dtype=float)
    data = data[np.isfinite(data)]
    return np.quantile(data, [0.025, 0.975]).tolist() if len(data) else None


def partial_inference(x, y, controls, groups, *, n_boot: int = 2000, n_perm: int = 4999, seed: int = 41) -> dict:
    """Rerank and refit during bootstrap; permute reduced-model rank residuals within archives."""
    if n_boot < 1 or n_perm < 1:
        raise ValueError("Resampling counts must be positive.")
    data = np.column_stack([x, y, controls]).astype(float)
    groups = np.asarray(groups)
    if len(groups) != len(data) or any(g is None or not str(g).strip() for g in groups):
        raise ValueError("Every candidate needs an archive group.")
    valid = np.isfinite(data).all(axis=1)
    data, groups = data[valid], groups[valid]
    row = {"n": len(data), "n_missing": len(valid) - len(data), "rho": None, "iid_ci95": None,
           "cluster_ci95": None, "grouped_p": None, "iid_skipped": n_boot, "cluster_skipped": n_boot,
           "permutation_skipped": n_perm}
    if len(data) < 3:
        return row
    residual, design, inverse = rank_residuals(data)
    observed = float(residual_correlation(residual, design))
    if not np.isfinite(observed):
        return row
    draw = np.random.default_rng(seed).integers(len(data), size=(n_boot, len(data)))
    residual_boot, design_boot, _ = rank_residuals(data[draw])
    iid = residual_correlation(residual_boot, design_boot)
    cluster = []
    for indices, count in cluster_resamples(groups, n_boot, seed):
        z, d, _ = rank_residuals(data[indices])
        cluster.extend([float(residual_correlation(z, d))] * count)

    # Freedman–Lane: the fitted nuisance contribution cancels when residualized again.
    perm = permute_within_groups(residual[:, 1], groups, n_perm, seed)
    adj = perm - np.einsum("pi,ji->pj", perm, design @ inverse)
    denom = np.linalg.norm(residual[:, 0]) * np.linalg.norm(adj, axis=1)
    keep = denom > 1e-10
    null = np.abs(np.einsum("ij,j->i", adj[keep], residual[:, 0]) / denom[keep])
    p = float((1 + np.count_nonzero(null >= abs(observed) - 1e-12)) / (1 + len(null))) if len(null) else None
    return row | {
        "rho": observed, "iid_ci95": interval(iid), "cluster_ci95": interval(cluster), "grouped_p": p,
        "iid_skipped": int(np.count_nonzero(~np.isfinite(iid))),
        "cluster_skipped": int(np.count_nonzero(~np.isfinite(cluster))),
        "permutation_skipped": n_perm - len(null),
    }


def residual_plot(data: np.ndarray, path: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    residual, _, _ = rank_residuals(data[np.isfinite(data).all(axis=1)])
    fig = Figure(figsize=(7, 4.5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.scatter(*residual.T, color="#176587", edgecolor="white", s=58)
    ax.axhline(0, color="#ABB7C2", linewidth=1)
    ax.axvline(0, color="#ABB7C2", linewidth=1)
    ax.set(title="Exploratory | controlling for mean_collided",
           xlabel="Residual Gate 1 composite rank", ylabel="Residual online progress rank")
    fig.savefig(path, dpi=150)


def render(report: dict) -> str:
    def number(value):
        return "Undefined" if value is None else f"{value:.3g}"

    def ci(values):
        return "Undefined" if values is None else f"[{values[0]:.2f}, {values[1]:.2f}]"

    headline = next(r for r in report["partial"] if r["offline"] == "composite"
                    and r["label"] == "mean_progress" and r["controls"] == ("mean_collided",))
    intervals = (headline["iid_ci95"], headline["cluster_ci95"])
    if all(v is not None and v[1] < 0 for v in intervals):
        answer = "Both intervals are below zero, consistent with a remaining negative association."
    elif all(v is not None and v[0] > 0 for v in intervals):
        answer = "Both intervals are above zero, consistent with a remaining positive association."
    else:
        answer = "The intervals do not establish a remaining association in either direction."
    lines = [
        "# Gate 1 partial rank analysis (EXPLORATORY)", "",
        "**Is the composite still informative after removing penalty strength as proxied by mean_collided?** " + answer,
        "", "Penalty ratio is gap_success_collided divided by return_std. Missing inputs and nonpositive "
        "denominators yield undefined values.", "",
        f"BH family contains {report['fdr_tests']} defined grouped partial-correlation tests. "
        "Permutations shuffle residuals of ranked labels within archives and then adjust for the controls again. "
        "Whole-archive bootstrap intervals can be unstable with four archive groups.",
        "", "| Offline | Online | Controls | n | Partial rho | iid 95% CI | Cluster 95% CI | Grouped p | BH q |",
        "|---|---|---|---:|---:|---|---|---:|---:|",
    ]
    for row in report["partial"]:
        lines.append(f"| {row['offline']} | {row['label']} | {', '.join(row['controls'])} | {row['n']} | "
                     f"{number(row['rho'])} | {ci(row['iid_ci95'])} | {ci(row['cluster_ci95'])} | "
                     f"{number(row['grouped_p'])} | {number(row['q_bh'])} |")
    lines += ["", "| Raw comparison | Spearman | Kendall tau-b |", "|---|---:|---:|"]
    for row in report["raw"]:
        lines.append(f"| {row['x']} vs {row['y']} | {number(row['spearman']['value'])} | "
                     f"{number(row['kendall']['value'])} |")
    lines += ["", f"Missing or undefined input counts {report['missing_inputs']}.",
              "", "[Residual scatter](partial_residual_scatter.png)"]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--labels", type=Path, default=OUTPUT / "labels.json")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--permutations", type=int, default=4999)
    args = parser.parse_args()
    plan_path, group_path = args.study / "plan.json", args.study / "gate1_grouped_redesign.json"
    candidates = [r for r in read_json(plan_path)["rewards"] if r["source"] != "control"]
    label_rows = read_json(args.labels)["candidates"]
    labels = {r["code_hash"]: r for r in label_rows}
    if (len(candidates) != 26 or len(label_rows) != len(labels)
            or {r["code_hash"] for r in candidates} != set(labels)
            or any(labels[r["code_hash"]]["name"] != r["name"] for r in candidates)):
        raise ValueError("Expected exactly the 26 matched candidate rewards and labels.")
    groups = archive_groups(candidates, read_json(group_path))
    features = [offline_features(r) for r in candidates]
    offline = {key: np.array([r[key] for r in features]) for key in features[0]}
    online = {key: np.array([numeric(labels[r["code_hash"]]["seed_mean"].get(key, {}).get("value"))
                             for r in candidates]) for key in LABELS}
    partial = [
        {"offline": x, "label": y, "controls": cs,
         **partial_inference(offline[x], online[y], np.column_stack([offline[c] for c in cs]), groups,
                             n_boot=args.bootstrap, n_perm=args.permutations, seed=41)}
        for x in SCORES for y in LABELS for cs in CONTROLS
    ]
    for row, q in zip(partial, benjamini_hochberg([r["grouped_p"] for r in partial])):
        row["q_bh"] = q
    raw = [{"x": "composite", "y": z, **correlate(offline["composite"], offline[z], n_boot=args.bootstrap, seed=41)}
           for z in ("mean_collided", "return_std")]
    raw += [{"x": z, "y": y, **correlate(offline[z], online[y], n_boot=args.bootstrap, seed=41)}
            for z in ("mean_collided", "return_std") for y in LABELS]
    report = {
        "status": "EXPLORATORY", "n_candidates": len(candidates), "bootstrap_draws": args.bootstrap,
        "permutation_draws": args.permutations, "seed": 41,
        "group_sizes": {g: groups.count(g) for g in sorted(set(groups))},
        "sources": [provenance_path(p) for p in (plan_path, group_path, args.labels)],
        "missing_inputs": {key: int((~np.isfinite(v)).sum()) for key, v in (offline | online).items()},
        "fdr_tests": sum(r["grouped_p"] is not None for r in partial), "partial": partial, "raw": raw,
        "penalty_ratio_definition": "gap_success_collided / return_std for positive return_std",
    }
    write_json(args.output / "partial.json", report)
    residual_plot(np.column_stack([offline["composite"], online["mean_progress"], offline["mean_collided"]]),
                  args.output / "partial_residual_scatter.png")
    content = render(report)
    atomic_write_text(args.output / "partial.md", content)
    print(f"EXPLORATORY partial report written for {len(partial)} comparisons.")


if __name__ == "__main__":
    main()
