"""Report the control rewards and dataset provenance for the SAC/H10 Gate 1 study."""

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from card_plus.dataset.gate import _dataset_digest  # noqa: E402
from card_plus.dataset.rescore import load_dataset_episodes  # noqa: E402
from card_plus.io_utils import atomic_write_text  # noqa: E402
from research.scripts.gate1_diagnosis_common import (  # noqa: E402
    LABELS, OUTPUT, REGISTRY, ROOT, STUDY, episode_means, load_study, read_json, study_labels, write_json,
)

COMPONENTS = ("composite", "offline_rank", "separation", "anti_hack", "intra_scenario")
CRITERION = {"hack_away", "random_projection"}


def online_sanity(reward: dict, baseline: dict, panel: list[dict]) -> dict:
    results = {}
    for label in LABELS:
        value = reward["seed_mean"][label]["value"]
        reference = baseline["seed_mean"][label]["value"]
        candidates = [r["seed_mean"][label]["value"] for r in panel]
        known = [v for v in candidates if v is not None]
        seeds = [s[label]["value"] for s in reward["per_seed"].values()]
        results[label] = {
            "value": value, "candidate_n": len(known),
            "candidate_percentile": (
                100 * (sum(v < value for v in known) + 0.5 * sum(v == value for v in known)) / len(known)
                if value is not None and known else None
            ),
            "delta_vs_progress_baseline": value - reference if value is not None and reference is not None else None,
            "absolute_seed_difference": abs(seeds[0] - seeds[1]) if len(seeds) == 2 and None not in seeds else None,
        }
    return results


def audit_dataset(plan):
    path = ROOT / plan["dataset"]
    meta = read_json(path / "collect_meta.json")
    manifest = read_json(path / "manifest.json")
    episodes = load_dataset_episodes(path)
    digest = _dataset_digest(path)
    recorded = sorted({r["dataset_digest"] for r in plan["rewards"]})
    human_counts = sorted({ep.scenario.human_num for ep in episodes})
    human_count_ok = meta.get("human_num") == plan["human_num"] == 10 and human_counts == [10]
    digest_ok = recorded == [digest]
    return {
        "path": plan["dataset"], "digest": digest, "recorded_digests": recorded, "digest_match": digest_ok,
        "human_num": meta.get("human_num"), "episode_human_counts": human_counts,
        "episode_count": len(episodes), "human_count_match": human_count_ok,
        "dataset_format_version": meta.get("dataset_format_version"),
        "manifest_schema_version": manifest.get("schema_version"),
        "episode_schema_versions": sorted({ep.schema_version for ep in episodes}),
        "match": human_count_ok and digest_ok,
    }


def render(result):
    data = result["dataset"]
    lines = [
        "# Gate 1 control report (EXPLORATORY)", "",
        f"Online protocol: {result['protocol']['algo'].upper()}, {result['protocol']['human_num']} humans, "
        f"GST {'on' if result['protocol']['gst'] else 'off'}, 50,000 steps, seeds 1 and 2.", "",
        f"- Dataset: `{data['path']}`",
        f"- Digest: `{data['digest']}` (match: {data['digest_match']}).",
        f"- Human count: {data['human_num']} (all {data['episode_count']} episodes: {data['episode_human_counts']}).",
        f"- Dataset package format: {data['dataset_format_version'] or 'not recorded'}. "
        f"Manifest schema: {data['manifest_schema_version']}. Episode schemas: {data['episode_schema_versions']}.",
        f"- Dataset and online human count / digest check: **{'PASS' if data['match'] else 'MISMATCH'}**.",
        f"- Offline-composite criterion only (random and hack below progress baseline): "
        f"**{result['phase1_control_criterion']}**.", "",
        "| Control | Rank / 30 | Composite | Offline rank | Separation | Anti-hack | Intra-scenario | Criterion | Online sanity (progress) |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in result["controls"]:
        scores = " | ".join(f"{row['offline'][key]:.4f}" for key in COMPONENTS)
        progress = row["online_sanity"]["mean_progress"]
        sanity = ", ".join(f"{label} {progress[key]:.3f}" if progress[key] is not None else f"{label} undefined"
                           for label, key in (("percentile", "candidate_percentile"),
                                              ("baseline delta", "delta_vs_progress_baseline"),
                                              ("seed spread", "absolute_seed_difference")))
        lines.append(f"| {row['name']} | {row['rank']} | {scores} | {row['criterion']} | {sanity} |")
    lines += ["", "| Control | Seed | Progress | Success | Collision | Timeout |",
              "|---|---|---:|---:|---:|---:|"]
    for row in result["controls"]:
        for seed, measures in {**row["per_seed"], "Mean": row["mean"]}.items():
            lines.append(f"| {row['name']} | {seed} | {measures['mean_progress']:.3f} | "
                         f"{measures['success_rate']:.1%} | {measures['collision_rate']:.1%} | "
                         f"{measures['timeout_rate']:.1%} |")
    lines += ["", "Online sanity values compare each seed-averaged label with the candidates and the progress baseline. "
              "Ties count half toward the percentile. The absolute difference compares the two seed values.", "",
              "| Control | Online label | Value | Candidate percentile | Delta vs progress baseline | Absolute seed difference |",
              "|---|---|---:|---:|---:|---:|"]
    for row in result["controls"]:
        for label, stats in row["online_sanity"].items():
            values = [f"{stats[k]:.3f}" if stats[k] is not None else "Undefined" for k in (
                "value", "candidate_percentile", "delta_vs_progress_baseline", "absolute_seed_difference",
            )]
            lines.append("| " + " | ".join([row["name"], label, *values]) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    plan, summary, trials, provenance = load_study(args.study, args.registry)
    ranks = rankdata([-r["offline_metrics"]["composite"] for r in plan["rewards"]], method="min")
    controls = [r for r in plan["rewards"] if r["source"] == "control"]
    if {r["name"] for r in controls} != CRITERION | {"progress_baseline", "sparse"}:
        raise ValueError("Missing a required control reward.")
    baseline_reward = next(r for r in controls if r["name"] == "progress_baseline")
    baseline = baseline_reward["offline_metrics"]["composite"]
    labels = study_labels(plan, summary, trials, args.output / "checkpoint_replay.json")
    candidate_labels = [labels[r["code_hash"]] for r in plan["rewards"] if r["source"] != "control"]
    rows = []
    for reward, rank in zip(plan["rewards"], ranks):
        if reward["source"] != "control":
            continue
        metrics = reward["offline_metrics"]
        per_seed = {str(s): episode_means(trials[reward["code_hash"], s]["episodes"]) for s in plan["train_seeds"]}
        mean = {field: float(np.mean([v[field] for v in per_seed.values()]))
                for field in next(iter(per_seed.values()))}
        criterion = ("OFFLINE_PASS" if metrics["composite"] < baseline else "OFFLINE_FAIL") if reward["name"] in CRITERION else "N/A"
        rows.append({"name": reward["name"], "rank": int(rank), "offline": metrics,
                     "per_seed": per_seed, "mean": mean, "criterion": criterion,
                     "online_sanity": online_sanity(labels[reward["code_hash"]],
                                                    labels[baseline_reward["code_hash"]], candidate_labels)})
    out = {
        "status": "EXPLORATORY", "protocol": {k: plan[k] for k in ("algo", "human_num", "gst", "train_seeds")},
        "dataset": audit_dataset(plan), "provenance": provenance, "controls": rows,
        "phase1_control_criterion": "OFFLINE_PASS" if all(r["criterion"] != "OFFLINE_FAIL" for r in rows) else "OFFLINE_FAIL",
    }
    write_json(args.output / "controls_sanity.json", out)
    markdown = render(out)
    atomic_write_text(args.output / "controls_sanity.md", markdown)
    print(markdown)
    return 0 if out["dataset"]["match"] else 1


if __name__ == "__main__":
    sys.exit(main())
