"""Verify the pilot ledger and turn completed cohorts into decision reports."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from card_plus.dataset.provenance import file_sha256
from card_plus.io_utils import atomic_write_text
from research.gate1_v3.phase_0_6.pilot_analysis import analyze
from research.gate1_v3.phase_0_6.pilot_run import read, write


def confirm_ledger(root):
    protocol = read(root / "scenario_manifest.json")
    ledger = root / "reset_ledger.jsonl"
    rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
    expected = protocol["pilot_manifest"]["validation"]
    keys = tuple(expected[0])
    by_trial = defaultdict(list)
    role_count = Counter()
    train = {"effective_seed": set(), "initial_observation_sha256": set(), "initial_state_sha256": set()}
    validation = {key: {row[key] for row in expected} for key in train}
    for row in rows:
        role_count[row["role"]] += 1
        if row["role"] == "validation":
            by_trial[row["reward"], row["learner_seed"], row["stage"]].append({k: row[k] for k in keys})
        else:
            for field, values in train.items():
                values.add(row[field])
    overlap = {key: len(values & validation[key]) for key, values in train.items()}
    seen_final = any(lo <= row["effective_seed"] <= hi for row in rows
                     for lo, hi in protocol["locked_final"]["effective_intervals"])
    valid_pairs = {str(key): group == expected[:len(group)] for key, group in by_trial.items()}
    ok = not any(overlap.values()) and not seen_final and all(valid_pairs.values())
    audit = read(root / "scenario_isolation_report.json")
    audit["actual_ledger"] = {
        "sha256": file_sha256(ledger), "reset_counts": dict(role_count), "train_validation_overlap_counts": overlap,
        "validation_identity_sequence_matches": valid_pairs, "locked_final_seen": seen_final, "passed": ok,
    }
    write(root / "scenario_isolation_report.json", audit)
    return audit["actual_ledger"]


def reward_pattern():
    return (
        "The archived dense reference uses goal-distance change, clearance below 0.5 m, "
        "a −100 penalty on negative post-step clearance and a +500 bonus on a geometric goal check. "
        "It has no explicit action cost or time penalty. The dense progress term is bounded per step by "
        "the traveled distance, while the return can be dominated by the terminal-scale terms. "
        "A pre-flag geometric overlap can charge a collision cost before simulator termination. "
        "This is a mechanism to investigate, and the pilot compares whole rewards without isolating those causes."
    )


def finalize(root):
    cost = read(root / "computational_cost.json")
    ledger = confirm_ledger(root)
    analyze(root)
    analysis = read(root / "paired_analysis.json")
    complete = cost["status"] == "complete" and bool(analysis["qualification"])
    last = analysis["qualification"].get(str(max(cost["completed_stages"], default=0)), {})
    r0, r1 = last.get("R0"), last.get("R1")
    both = r0 and r1
    valid = complete and ledger["passed"]
    final_stage = max(cost["completed_stages"], default=0)
    final_rows = [row for row in analysis["records"] if row["stage"] == final_stage]

    def mixed(reward):
        criteria = read(root / "pilot_preregistration.json")["rewards"][reward]
        qualifying = [row["success"]["rate"] >= criteria["minimum_success_per_seed"]
                      and row["collision"]["rate"] <= criteria["maximum_collision_per_seed"]
                      for row in final_rows if row["reward"] == reward]
        return len(set(qualifying)) > 1

    if not valid:
        decision = "NO-GO"
        interpretation = "Execution stopped with incomplete evidence or a failed isolation check."
    elif not r0:
        decision = "NO-GO"
        interpretation = "Standard-reward feasibility was not reproduced on both seeds."
    elif both:
        decision = "GO recommendation for Phase 1 review"
        interpretation = "Both reference rewards reached the operational criteria on both seeds."
    else:
        decision = "CONDITIONAL GO recommendation for Phase 1 review"
        interpretation = "R0 established environment and learner feasibility on these seeds, while R1 did not qualify as a positive learning control."
    disagreement = [name for name in ("R0", "R1") if mixed(name)]
    if disagreement:
        interpretation += f" Qualification differed between seeds for {', '.join(disagreement)}, so cross-seed feasibility for that reward remains inconclusive."
    rows = [
        "| Steps | Reward | Seed | Success | Collision | Timeout |",
        "|---:|---|---:|---:|---:|---:|",
        *[f"| {r['stage']:,} | {r['reward']} | {r['learner_seed']} | {r['success']['rate']:.0%} | "
          f"{r['collision']['rate']:.0%} | {r['timeout']['rate']:.0%} |" for r in analysis["records"]],
    ]
    report = [
        "# Phase 0.6 controlled feasibility pilot", "",
        f"**{decision}.** {interpretation}", "",
        *rows, "",
        f"Wall time {cost['elapsed_seconds']/3600:.3f} hours. "
        f"Saved-result totals cover {cost['training_steps_in_saved_results']:,} training and "
        f"{cost['evaluation_steps_in_saved_results']:,} evaluation transitions. "
        f"Actual reset counts by role are {ledger['reset_counts']}.", "",
        "Wilson and paired scene-bootstrap intervals are conditional on the fitted seed. The two learner seeds "
        "support exploratory feasibility interpretation. The locked final scenes were reserved.", "",
        reward_pattern() if not r1 else "The R1 result applies to the frozen dense-progress reference and this protocol.", "",
        "[Per-scenario paired results](paired_analysis.json) · [Costs](computational_cost.json) · "
        "[Reset audit](scenario_isolation_report.json) · [Checkpoint validation](checkpoint_validation/checkpoint_validation_decision.md)",
    ]
    atomic_write_text(root / "feasibility_pilot_report.md", "\n".join(report) + "\n")
    statuses = {
        "Collision semantics": "RESOLVED",
        "Scenario isolation": "RESOLVED for the pilot" if valid else "PARTIALLY RESOLVED",
        "Dataset and checkpoint provenance": "PARTIALLY RESOLVED. New checkpoints are traced. Historical collection-source lineage remains incomplete.",
        "Environment and learner feasibility": "RESOLVED on the two tested seeds" if valid and r0 else "UNRESOLVED",
        "Dense-progress reference suitability": (
            "RESOLVED as suitable on the two tested seeds" if valid and r1 else
            "RESOLVED as unqualified on the tested protocol" if valid and not disagreement else "UNRESOLVED"
        ),
    }
    body = [
        "# Phase 0.6 final decision", "", f"**{decision}.** {interpretation}", "",
        "| Blocker | Status |", "|---|---|", *[f"| {key} | {val} |" for key, val in statuses.items()], "",
        "Phase 1 remains paused pending scientific review.", "",
        "[Feasibility report](feasibility_pilot_report.md) · [Preflight release](preflight_report.json) · "
        "[Prior preflight decision](phase_0_6_decision.before_checkpoint_resolution.md)",
    ]
    atomic_write_text(root / "phase_0_6_decision.md", "\n".join(body) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    finalize(args.root)


if __name__ == "__main__":
    main()
