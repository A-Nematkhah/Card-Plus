"""Prepare the frozen Phase 0.6 validation manifest without touching locked cases."""

import argparse
import json
from pathlib import Path

import numpy as np

from card_plus.dataset.provenance import file_sha256
from card_plus.dataset.scenario_isolation import CASE_SIZES, Reservation, check_isolation
from research.gate1_v3.phase_0_6.pilot_checkpoint import PilotEnvironment, fingerprint


def identity(env, observation):
    from hashlib import sha256

    sim = env.env.sim
    state = [
        [float(getattr(agent, key)) for key in ("px", "py", "vx", "vy", "gx", "gy", "theta", "radius", "v_pref")]
        for agent in (sim.robot, *sim.humans)
    ]
    return {
        "effective_seed": int(sim.rand_seed), "case": env.start_case,
        "phase": sim.phase, "nominal_seed": int(sim.thisSeed),
        "initial_observation_sha256": sha256(np.asarray(observation, dtype="<f4").tobytes()).hexdigest(),
        "initial_state_sha256": fingerprint(state),
    }


def partition_rows(phase, seed, count):
    if phase not in {"train", "val", "test"} or seed == 3_000_000:
        raise ValueError("Locked final cases are unavailable in the pilot")
    env = PilotEnvironment(phase, seed)
    with np.errstate(all="raise"):
        try:
            return [identity(env, env.reset()[0]) for _ in range(count)]
        finally:
            env.close()


def build_manifest(protocol, protocol_sha, historic):
    seeds = protocol["learner_seeds"]
    validation = protocol["scenarios"]["validation"]
    final = protocol["scenarios"]["reserved_locked_final"]
    if validation["cases_inclusive"] != [0, 99] or validation["episodes_per_trial_checkpoint"] != 100:
        raise ValueError("Unexpected frozen validation count")
    ranges = {
        "train": [Reservation("train", s, 0, 500001, CASE_SIZES["train"]) for s in seeds],
        "development": [Reservation("test", 1700000, 0, 80, CASE_SIZES["test"])],
        "calibration": [Reservation("test", 1800000, 0, 80, CASE_SIZES["test"])],
        "validation": [Reservation("val", validation["this_seed"], 0, 100, CASE_SIZES["val"])],
        "final": [Reservation("test", final["this_seed"], 0, 200, CASE_SIZES["test"])],
    }
    fresh = {
        "train": [row for s in seeds for row in partition_rows("train", s, 3)],
        "development": partition_rows("test", 1700000, 80),
        "calibration": partition_rows("test", 1800000, 80),
        "validation": partition_rows("val", validation["this_seed"], 100),
    }
    for role, rows in fresh.items():
        for row in rows:
            if not any(low <= row["effective_seed"] <= high
                       for reserve in ranges[role] for low, high in reserve.intervals()):
                raise ValueError(f"Unexpected {role} reset: {row}")
    identities = {role: list(rows) for role, rows in fresh.items()}
    for dataset in historic["datasets"].values():
        for key, seed in dataset["effective_seed_by_scenario"].items():
            ranges["development"].append(Reservation("test", seed - 1000, 0, 1, CASE_SIZES["test"]))
            identities["development"].extend(
                {"initial_observation_sha256": value}
                for value in dataset["initial_observation_hashes_by_scenario"][key]
            )
    intervals = check_isolation(ranges, identities, require_all=True)
    repeated = partition_rows("val", validation["this_seed"], 100)
    assert repeated == fresh["validation"], "Validation reset manifest is not deterministic"
    assert all(partition_rows("train", s, 3) == [r for r in fresh["train"] if r["nominal_seed"] == s]
               for s in seeds), "Training reset smoke is not deterministic"
    assert len({r["effective_seed"] for r in repeated}) == 100
    return {
        "schema_version": 1, "protocol_sha256": protocol_sha, "pilot_manifest": fresh,
        "effective_seed_intervals": intervals,
        "historical_development_observations": [r["initial_observation_sha256"] for r in identities["development"]],
        "locked_final": {"materialized": False, "effective_intervals": intervals["final"]},
        "deterministic_reset_smoke": {"validation": 100, "training_per_seed": 3, "passed": True},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    path = args.root / "pilot_preregistration.json"
    actual = file_sha256(path)
    if (args.root / "pilot_preregistration.sha256").read_text().split()[0] != actual:
        raise ValueError("Frozen pilot protocol hash changed")
    protocol = json.loads(path.read_text(encoding="utf-8"))
    historical = json.loads((args.root.parent / "seed_split_audit.json").read_text(encoding="utf-8"))
    result = build_manifest(protocol, actual, historical)
    with (args.root / "scenario_manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("Verified 100 paired validation identities and six training reset identities. No final access.")


if __name__ == "__main__":
    main()
