"""Group-aware sensitivity analysis for the Gate 1 diagnosis."""

from pathlib import Path

from card_plus.io_utils import atomic_write_text
from research.scripts.gate1_diagnosis_common import (
    LABELS, benjamini_hochberg, cluster_bootstrap_correlation, correlate,
    grouped_permutation_pvalue, proportional_metrics, provenance_path, read_json, study_labels,
    within_group_correlation, write_json,
)
from research.scripts.gate1_diagnosis_labels import SCORES


def archive_groups(candidates: list[dict], source: dict) -> list[str]:
    mapping = {}
    for fold in source["folds"]:
        group = fold["held_out_archive"]
        if not isinstance(group, str) or not group.strip():
            raise ValueError("Missing archive group identifier.")
        for row in fold["predictions"]:
            name = row["reward_id"]
            if name in mapping:
                raise ValueError(f"Multiple group assignments for {name}.")
            mapping[name] = group
    missing = {r["name"] for r in candidates} - mapping.keys()
    if missing:
        raise ValueError(f"Missing archive groups for {', '.join(sorted(missing))}.")
    return [mapping[r["name"]] for r in candidates]


def _ci(ci):
    return "Undefined" if ci is None else f"[{ci[0]:.2f}, {ci[1]:.2f}]"


def render(report: dict) -> str:
    lines = [
        "# Gate 1 cluster-aware statistics (EXPLORATORY)", "",
        f"Archive sizes {report['group_sizes']}. Cluster intervals resample intact archive runs.",
        "With only four groups, including two singletons, these intervals can be unstable. "
        "Grouped permutations preserve the within-group label multisets. "
        "The within-group summary is an arithmetic mean weighted by group size.", "",
        f"BH family size {report['fdr_tests']} defined grouped Spearman permutation tests. "
        "Kendall tau-b has a cluster interval and no permutation p-value in this report.",
        "The iid column uses a paired candidate bootstrap for the same metric and label. "
        "Mechanical rows include explicitly collision-linked offline measures.", "",
        "| Offline metric | Online label | Mechanical | Spearman | iid CI | cluster CI | Grouped p | BH q |",
        "|---|---|---|---:|---|---|---:|---:|",
    ]
    for row in report["comparisons"]:
        if row["offline"] != "composite" and row["label"] != "mean_progress":
            continue
        point = row["cluster"]["spearman"]["value"]
        p, q = row["grouped_p"], row["q_bh"]
        lines.append(f"| {row['offline']} | {row['label']} | {row['mechanical']} | "
                     f"{f'{point:.2f}' if point is not None else 'Undefined'} | "
                     f"{_ci(row['iid']['spearman']['ci95'])} | {_ci(row['cluster']['spearman']['ci95'])} | "
                     f"{f'{p:.3g}' if p is not None else '—'} | {f'{q:.3g}' if q is not None else '—'} |")
    lines += ["", "Proportional metric aliases (representative first)."]
    lines.extend(f"- {key}: {', '.join(aliases)}" for key, aliases in report["merged_metrics"].items())
    return "\n".join(lines) + "\n"


def run_cluster(plan: dict, summary: dict, trials: dict, provenance: dict, study: Path, output: Path,
                iid_path: Path, n_boot: int, n_perm: int, seed: int) -> None:
    # Use the top metrics selected by the existing diagnosis, without reselecting on new labels.
    prior = read_json(iid_path)
    top = [p["offline"] for p in prior["plots"]]
    diagnostics = ("timeout/collided",)
    candidates = [r for r in plan["rewards"] if r["source"] != "control"]
    if len(candidates) != 26:
        raise ValueError("Expected 26 candidates.")
    group_path = study / "gate1_grouped_redesign.json"
    groups = archive_groups(candidates, read_json(group_path))
    label_rows = study_labels(plan, summary, trials, output / "checkpoint_replay.json")
    available = sorted({k for r in candidates for k, v in r["offline_metrics"].items()
                        if isinstance(v, (int, float)) and not isinstance(v, bool)})
    ordered = tuple(dict.fromkeys((*SCORES, *top, *diagnostics, *available)))
    metrics = {k: [r["offline_metrics"].get(k) for r in candidates] for k in ordered}
    aliases = proportional_metrics(metrics)
    selected = set(SCORES) | set(top) | set(diagnostics)
    comparisons = []
    for key, merged in aliases.items():
        if not selected.intersection((key, *merged)):
            continue
        x = metrics[key]
        for label in LABELS:
            y = [label_rows[r["code_hash"]]["seed_mean"][label]["value"] for r in candidates]
            comparisons.append({
                "offline": key, "label": label, "mechanical": any("collid" in name or "collision" in name
                                                                   for name in (key, *merged)),
                "iid": correlate(x, y, n_boot=n_boot, seed=0),
                "cluster": cluster_bootstrap_correlation(x, y, groups, n_boot=n_boot, seed=seed),
                "grouped_p": grouped_permutation_pvalue(x, y, groups, n_perm=n_perm, seed=seed),
                "within_group": within_group_correlation(x, y, groups),
            })
    for row, q in zip(comparisons, benjamini_hochberg([r["grouped_p"] for r in comparisons])):
        row["q_bh"] = q
    result = {
        "status": "EXPLORATORY", "n_candidates": len(candidates), "scope": "seed_mean",
        "group_source": provenance_path(group_path), "iid_diagnosis_source": provenance_path(iid_path),
        "group_sizes": {g: groups.count(g) for g in sorted(set(groups))}, "provenance": provenance,
        "n_boot": n_boot, "iid_bootstrap_seed": 0, "n_perm": n_perm, "random_seed": seed,
        "top_metrics_source": top, "prespecified_collision_diagnostics": diagnostics,
        "merged_metrics": {k: v for k, v in aliases.items() if v},
        "fdr_tests": sum(r["grouped_p"] is not None for r in comparisons), "comparisons": comparisons,
    }
    write_json(output / "cluster_stats.json", result)
    content = render(result)
    atomic_write_text(output / "cluster_stats.md", content)
    print(content)
