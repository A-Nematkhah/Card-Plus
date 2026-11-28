"""Prepare Stage A evidence without simulator steps or learner execution."""

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np

from card_plus.dataset.provenance import file_sha256
from card_plus.dataset.scenario_isolation import CASE_SIZES, Reservation, canonical_digest, check_isolation, state_digest
from card_plus.dataset.scenarios import snapshot_agents
from card_plus.labels_registry import reward_code_hash
from code_generation.self_reflection.crowdnav_env_utils import _ensure_crowdnav_path
from research.gate1_v3.offline_benchmark.benchmark import REPO, RESEARCH
from research.gate1_v3.offline_benchmark.registry import DEFAULT_REGISTRY, ast_hash, read, write
from research.gate1_v3.phase_0_6.pilot_checkpoint import PilotEnvironment
from research.gate1_v3.phase_0_6.pilot_manifest import identity
from research.gate1_v3.state_anchors.anchors import configuration

HERE = Path(__file__).resolve().parent
PILOT = RESEARCH / "phase_0_6"
TRAIN = (15_000_000, 16_000_000)
PANELS = {"screening": 17_000_000, "endpoint": 18_000_000, "control_qualification": 19_000_000}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def candidate_audit():
    registry = read(DEFAULT_REGISTRY)
    rewards = registry["rewards"]
    hashes = {r["reward_id"] for r in rewards}
    asts = {r["canonical_ast_sha256"] for r in rewards}
    require(all(r["reward_id"] == reward_code_hash(r["source"])
                and r["canonical_ast_sha256"] == ast_hash(r["source"]) for r in rewards), "Archived reward digest mismatch")
    zoo = {}
    for name in ("reward_zoo.json", "reward_zoo_labeled.json"):
        path = REPO / "results" / name
        entries = read(path)["rewards"]
        zoo[name] = {"file_sha256": file_sha256(path), "entries": len(entries),
                     "historical_exact_source_matches": sum(reward_code_hash(r["code"]) in hashes for r in entries),
                     "historical_canonical_ast_matches": sum(ast_hash(r["code"]) in asts for r in entries),
                     "online_labels": sum(r.get("online_success") is not None for r in entries),
                     "source_types": dict(Counter(r["source"] for r in entries)),
                     "admissible_families": 0}
    return {
        "status": "blocked_no_proven_untouched_families", "matched_pairs": [],
        "eligible_untouched_families": [], "candidate_source_hashes": [], "candidate_canonical_ast_hashes": [],
        "registry_sha256": file_sha256(DEFAULT_REGISTRY), "historical_reward_families": dict(Counter(r["family"] for r in rewards)),
        "reward_zoos": zoo,
        "ppo_candidate_manifest_counts": {
            f: len(list((REPO / "results/runs/crowdnav" / f).glob("llm_candidates_*.json")))
            for f in sorted({r["family"] for r in rewards if r["kind"] == "llm"})
        },
        "reason": "Archived families informed prior work. Records outside the 30-source panel lack independent lineage or were already scored. Novel authorship and blinding cannot be inferred from file or AST novelty.",
        "required_input": "Sealed source inventory from two independent families with documented provenance and no prior use in metric design, tuning, reward generation feedback or online evaluation.",
    }


def prior_identities():
    seed_audit = read(RESEARCH / "seed_split_audit.json")
    old = read(PILOT / "scenario_manifest.json")
    intervals = [r for group in old["effective_seed_intervals"].values() for r in group]
    intervals.extend(old["locked_final"]["effective_intervals"])
    example = read(RESEARCH / "phase_0_5/scenario_isolation_audit.json")["example_effective_seed_intervals"]
    intervals.extend(r for group in example.values() for r in group)
    obs = set(old["historical_development_observations"])
    physics, portable_physics = set(), set()
    for role in ("train", "development", "calibration", "validation"):
        for row in old["pilot_manifest"].get(role, []):
            obs.add(row["initial_observation_sha256"])
            physics.add(row["initial_state_sha256"])
    for key in ("historical_validation_effective_seeds", "task_c_validation_effective_seeds"):
        intervals.extend([seed, seed] for seed in seed_audit[key])
    for name, dataset in seed_audit["datasets"].items():
        intervals.extend([seed, seed] for seed in dataset["effective_seed_by_scenario"].values())
        obs.update(h for hashes in dataset["initial_observation_hashes_by_scenario"].values() for h in hashes)
        manifest = read(REPO / "results/datasets" / name / "manifest.json")
        for scene in manifest["scenarios"]:
            if scene.get("initial_robot") and scene.get("initial_humans"):
                portable_physics.add(state_digest(scene["initial_robot"], scene["initial_humans"]))
    for protocol in read(DEFAULT_REGISTRY)["protocols"].values():
        obs.update(row["initial_observation_sha256"] for row in protocol["evaluation_scenarios"])
    step7 = read(RESEARCH / "coverage_step7/dataset.v1/manifest.json")
    intervals.extend([r["effective_seed"]] * 2 for r in step7["scenarios"])
    obs.update(r["initial_observation_sha256"] for r in step7["scenarios"])
    step5 = read(RESEARCH / "branching_mvp/example/manifest.json")
    intervals.extend([r["effective_seed"]] * 2 for r in step5["branches"])
    obs.update(r["initial_observation_sha256"] for r in step5["branches"] if r["reconstruction_transitions"] == 0)
    return intervals, obs, physics, portable_physics


def materialize(reservation, count):
    env = PilotEnvironment(reservation.phase, reservation.seed)
    try:
        cfg = configuration(env)
        require(not cfg["env"]["robot"]["visible"], "Stock H10 visibility changed")
        rows = []
        for case in range(count):
            obs, _ = env.reset()
            row = identity(env, obs)
            robot, humans = snapshot_agents(env.env.sim)
            row["portable_physical_sha256"] = state_digest(asdict(robot), [asdict(h) for h in humans])
            require(row["case"] == case and obs.shape == (116,) and np.isfinite(obs).all(), "Unexpected reset identity")
            rows.append(row)
        return cfg, rows
    finally:
        env.close()


def scenarios():
    import torch

    from research.gate1_v3.phase_0_6 import pilot_checkpoint

    _ensure_crowdnav_path()
    from crowd_sim.envs.crowd_sim import CrowdSim
    from crowd_sim.envs.crowd_sim_pred import CrowdSimPred
    from crowd_sim.envs.crowd_sim_var_num import CrowdSimVarNum
    from crowd_sim.envs.crowd_sim_var_num_collect import CrowdSimVarNumCollect

    reservations = {f"train/{seed}": Reservation("train", seed, 0, 500001, CASE_SIZES["train"]) for seed in TRAIN}
    reservations.update({role: Reservation("val", seed, 0, 100, CASE_SIZES["val"]) for role, seed in PANELS.items()})
    old, obs, physics, portable = prior_identities()
    spans = {role: (min(a for a, _ in r.intervals()), max(b for _, b in r.intervals())) for role, r in reservations.items()}

    def disjoint(span, other):
        return span[1] < other[0] or other[1] < span[0]

    require(all(disjoint(a, b) for a, b in combinations(spans.values(), 2))
            and all(disjoint(a, b) for a in spans.values() for b in old), "Prospective seed reservation overlap")
    check_isolation({"train": [r for k, r in reservations.items() if k.startswith("train/")],
                     "development": [reservations["control_qualification"]], "calibration": [reservations["screening"]],
                     "validation": [reservations["endpoint"]]})

    attempted = 0

    def reject_step(*args, **kwargs):
        nonlocal attempted
        attempted += 1
        raise RuntimeError("Stage A cannot take simulator steps")

    previous_rng = pilot_checkpoint.rng_state()
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    blocks = {}
    try:
        with ExitStack() as stack:
            for cls in (CrowdSim, CrowdSimVarNum, CrowdSimPred, CrowdSimVarNumCollect, PilotEnvironment):
                stack.enter_context(patch.object(cls, "step", reject_step))
            for role, r in reservations.items():
                count = 3 if role.startswith("train/") else 100
                cfg, rows = materialize(r, count)
                require(materialize(r, count)[1] == rows, "Reset identity is not reproducible")
                for i, row in enumerate(rows):
                    fields = (row["initial_observation_sha256"], row["initial_state_sha256"], row["portable_physical_sha256"])
                    require(row["effective_seed"] == spans[role][0] + i
                            and all(value not in seen for value, seen in zip(fields, (obs, physics, portable), strict=True)),
                            f"Scenario identity aliases a previously observed reset in {role}")
                    for value, seen in zip(fields, (obs, physics, portable), strict=True):
                        seen.add(value)
                blocks[role] = {"reservation": asdict(r), "effective_seed_bounds_inclusive": spans[role],
                                "configuration_sha256": canonical_digest(cfg), "materialized_reset_identities": rows}
    finally:
        pilot_checkpoint.restore_rng(previous_rng)
        torch.use_deterministic_algorithms(deterministic)
        torch.set_num_threads(threads)
    return {"schema_version": 1, "scope": "prospective development only", "prior_ranges_checked": len(old),
            "partitions": blocks, "screening_early_cases_inclusive": [0, 49],
            "reset_identities_observed": sum(len(b["materialized_reset_identities"]) for b in blocks.values()),
            "every_reset_repeated": True, "simulator_step_attempts": attempted, "simulator_transitions": 0,
            "pilot_locked_scenarios_materialized": 0,
            "training_identity_limit": "Only the first three cases per seed are materialized. Validate all actual training resets against frozen ranges and cross-role initial hashes before accepting results.",
            "legacy_alias_limit": "Historical reset histories and some comparable canonical physical hashes are unavailable."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    audit = candidate_audit()
    manifest = scenarios()
    write(args.out / "candidate_eligibility.v1.json", audit)
    write(args.out / "scenario_partitions.v1.json", manifest)
    print(f"{manifest['reset_identities_observed']} reset identities verified twice, zero transitions."
          f" {len(audit['eligible_untouched_families'])} eligible families.")


if __name__ == "__main__":
    main()
