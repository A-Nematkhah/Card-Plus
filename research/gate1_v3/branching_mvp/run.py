"""Generate and verify a bounded, development-only H10 branching MVP."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from card_plus.dataset.provenance import file_sha256
from card_plus.dataset.transition_archive import read_json
from research.gate1_v3.branching_mvp.engine import (
    ALTERNATIVES, AUDIT_SOURCE, CONTINUATIONS, DEFAULT_POLICY, SCHEMA_VERSION, Budget,
    copy_factual, load_numeric, preference_pairs, relabel, run_branch, save_manifest, write_numeric,
)
from research.gate1_v3.state_anchors.anchors import load_anchor

HERE = Path(__file__).resolve().parent
RESERVATIONS = HERE.parent / "phase_0_6/scenario_manifest.json"


def inputs(config):
    if config.get("version") != 1 or config.get("partition") != "development":
        raise ValueError("Only versioned development manifests are admitted")
    reserved = read_json(RESERVATIONS)
    unavailable = reserved["locked_final"]["effective_intervals"] + reserved["effective_seed_intervals"]["validation"]
    cases = []
    seen = set()
    for source in config["anchors"]:
        path = Path(source["anchor"])
        anchor = load_anchor(path)
        seed = anchor["origin"]["effective_seed"]
        if source["partition"] != "development" or any(lo <= seed <= hi for lo, hi in unavailable):
            raise ValueError("Anchor is not in an approved development partition")
        if path.name in seen or anchor["kind"] != "pre_transition":
            raise ValueError("Duplicate or terminal anchor")
        seen.add(path.name)
        cases.append((path, Path(source["archive"]), source.get("reward_file"), anchor))
    if not cases:
        raise ValueError("Provide at least one approved anchor")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--interventions", nargs="+", choices=ALTERNATIVES, default=list(ALTERNATIVES[:6]))
    parser.add_argument("--continuation", choices=CONTINUATIONS, default=DEFAULT_POLICY)
    parser.add_argument("--horizon", choices=("1", "5", "20", "natural"), default="20")
    parser.add_argument("--budget", type=int, default=8000)
    parser.add_argument("--seconds", type=float, default=600)
    parser.add_argument("--verify-order", action="store_true")
    args = parser.parse_args()
    if (not 1 <= args.budget <= 10000 or not 0 < args.seconds <= 900
            or len(set(args.interventions)) != len(args.interventions)):
        parser.error("Budget, wall time or intervention list is invalid")
    config = read_json(args.selection)
    cases = inputs(config)
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    start = perf_counter()
    budget = Budget(args.budget, start + args.seconds)
    horizon = None if args.horizon == "natural" else int(args.horizon)
    manifest = {
        "schema_version": SCHEMA_VERSION, "partition": "development", "status": "in_progress",
        "selection_sha256": file_sha256(args.selection), "continuation": args.continuation,
        "requested_horizon": args.horizon, "anchors": {}, "factual_episodes": {}, "branches": [],
        "incomplete_branches": [], "preference_pairs": [],
        "preference_protocol": "provisional Pareto comparison across success, collision, overlap, proximity, progress and discomfort; 0.05m ties for distance axes",
        "audit_reward_sha256": sha256(AUDIT_SOURCE.encode()).hexdigest(),
        "audit_reward_used_for_preferences": False,
    }
    save_manifest(root, manifest)
    work = []
    for path, archive, reward_file, anchor in cases:
        archive_hash = file_sha256(archive / "manifest.json")
        factual_key = f"{archive_hash}-{anchor['origin']['episode_id']}"
        if factual_key not in manifest["factual_episodes"]:
            manifest["factual_episodes"][factual_key] = copy_factual(
                archive, root / f"factual-{factual_key}.npz", anchor,
            )
        manifest["anchors"][path.name.removesuffix(".json.gz")] = {
            "source_anchor": path.as_posix(), "source_anchor_file_sha256": file_sha256(path),
            "source_archive": archive.as_posix(), "source_archive_manifest_sha256": archive_hash,
            "origin": anchor["origin"], "configuration_sha256": anchor["configuration_sha256"],
            "factual_episode_key": factual_key,
        }
        reward = Path(reward_file).read_text(encoding="utf-8") if reward_file else None
        work.extend((path, archive, reward, label, args.continuation, horizon) for label in args.interventions)
    signatures = {}
    humans = {}
    motion = {}
    try:
        for item in work:
            result = run_branch(*item, budget)
            if result is None:
                manifest["incomplete_branches"].append({"anchor": item[0].name, "intervention": item[3],
                                                       "reason": "resource_limit_before_first_transition"})
                continue
            row, arrays = result
            key = row["branch_id"]
            name = f"branch-{key}.npz"
            row["file"] = name
            row["sha256"] = write_numeric(root / name, arrays)
            verified = load_numeric(root / name, row["sha256"])
            np.testing.assert_array_equal(relabel(verified, AUDIT_SOURCE), verified["reward_audit"])
            manifest["branches"].append(row)
            if row["stop"] == "incomplete":
                manifest["incomplete_branches"].append({"anchor": item[0].name, "intervention": item[3],
                                                       "reason": "resource_limit_during_branch"})
            signatures[key] = (row["trajectory_fingerprint"], row["initial_state_sha256"], row["initial_rng_sha256"])
            humans.setdefault(row["anchor_id"], []).append(arrays["human_state"])
            motion.setdefault(row["anchor_id"], []).append(arrays["next_obs"][:, :2])
            save_manifest(root, manifest)
        if args.verify_order and not manifest["incomplete_branches"]:
            for item in reversed(work):
                result = run_branch(*item, budget)
                if result is None or result[0]["stop"] == "incomplete":
                    raise RuntimeError("Reverse order verification exceeded resource budget")
                row, _ = result
                signature = (row["trajectory_fingerprint"], row["initial_state_sha256"], row["initial_rng_sha256"])
                if signatures[row["branch_id"]] != signature:
                    raise ValueError("Ordering changed reconstructed state or trajectory")
            manifest["reverse_order_exact"] = True
        manifest["preference_pairs"] = preference_pairs(manifest["branches"])
        manifest["status"] = "incomplete" if manifest["incomplete_branches"] else "complete"
        for anchor in manifest["anchors"]:
            rows = [r for r in manifest["branches"] if r["anchor_id"] == anchor]
            keys = {(r["initial_state_sha256"], r["initial_rng_sha256"]) for r in rows}
            if len(keys) > 1:
                raise ValueError("Different initial states or RNG across branches")
        manifest["human_dynamics"] = {
            "maximum_human_displacement_m": max((m["max_human_displacement_m"]
                                                 for b in manifest["branches"] for m in b["metrics"].values()), default=0),
            "different_human_trajectories_on_common_prefix": any(
                not np.array_equal(group[0][:min(len(group[0]), len(arr))], arr[:min(len(group[0]), len(arr))])
                for group in humans.values() for arr in group[1:]
            ),
            "different_robot_trajectories_on_common_prefix": any(
                not np.array_equal(group[0][:min(len(group[0]), len(arr))], arr[:min(len(group[0]), len(arr))])
                for group in motion.values() for arr in group[1:]
            ),
        }
    except BaseException:
        manifest["status"] = "incomplete"
        raise
    finally:
        manifest["cost"] = {
            "simulator_reconstruction_transitions": budget.replay,
            "simulator_branch_transitions": budget.branch, "simulator_transitions_total": budget.replay + budget.branch,
            "seconds": perf_counter() - start, "approved_cli_transition_cap": args.budget,
            "payload_bytes": sum(path.stat().st_size for path in root.glob("*.npz")),
            "new_training_steps": 0, "paid_llm_calls": 0,
        }
        manifest["stop_counts"] = dict(Counter(r["stop"] for r in manifest["branches"]))
        save_manifest(root, manifest)
    print(f"{len(manifest['branches'])} branches. {manifest['cost']['simulator_transitions_total']} simulator transitions.")


if __name__ == "__main__":
    main()
