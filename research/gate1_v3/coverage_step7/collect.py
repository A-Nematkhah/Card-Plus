"""Collect the frozen, bounded Step 7 panel using an archived SAC policy for inference."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import random
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from stable_baselines3 import SAC
import torch

from card_plus.dataset.provenance import file_sha256
from card_plus.dataset.scenario_isolation import OFFSETS, canonical_digest
from card_plus.dataset.training_transitions import TransitionArchive, iter_shards
from card_plus.dataset.transition_archive import read_json, write_json
from research.gate1_v3.branching_mvp.engine import command, human_state, metrics, write_numeric
from research.gate1_v3.offline_benchmark.benchmark import REPO, RESEARCH, historical_scenes
from research.gate1_v3.phase_0_6.pilot_checkpoint import PilotEnvironment, fingerprint
from research.gate1_v3.state_anchors.anchors import (
    Capture, clearance, compare_row, configuration, load_anchor, reconstruct, snapshot_rng, transition_signature, witness,
)
from research.gate1_v3.transition_recording.package_runner import PackageWriter
from research.gate1_v3.transition_recording.runner import TrainingObserver

HERE = Path(__file__).resolve().parent
COLLECTION = "collection.v1.json"
LABELS = "labels.v1.json"
NATIVE_REWARD = sha256(b"native simulator reward").hexdigest()
STEP5 = RESEARCH / "branching_mvp/example/manifest.json"
STEP6 = RESEARCH / "offline_benchmark/cps_results.v1.json.gz"
PILOT_SCENARIOS = RESEARCH / "phase_0_6/scenario_manifest.json"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def frozen(name):
    path = HERE / name
    digest = file_sha256(path)
    check((HERE / (name + ".sha256")).read_text(encoding="ascii").split()[0] == digest, "Frozen rules changed")
    document = read_json(path)
    check(document["version"] == 1 and document["role"] == "development", "Unexpected version or data role")
    return document, digest


class Meter:
    def __init__(self, limit, seconds):
        self.limit = limit
        self.started = perf_counter()
        self.deadline = self.started + seconds
        self.counts = Counter()

    def spend(self, name, count=1):
        check(self.counts.total() + count <= self.limit and perf_counter() < self.deadline,
              "Step 7 frozen collection budget exhausted")
        self.counts[name] += count


def source_policy(plan):
    spec = plan["policy"]
    path = REPO / spec["checkpoint"]
    check(file_sha256(path) == spec["sha256"], "Archived SAC checkpoint digest mismatch")
    checkpoint_report = path.parent / "report.json"
    parent_report = path.parents[2] / "report.json"
    check(file_sha256(checkpoint_report) == spec["checkpoint_report_sha256"]
          and file_sha256(parent_report) == spec["parent_report_sha256"], "Checkpoint report digest mismatch")
    report = read_json(checkpoint_report)
    parent = read_json(parent_report)
    point = next(r for r in parent["history"] if r["steps"] == spec["training_steps"])
    check(report["algorithm"] == "SAC/MlpPolicy" and report["reward"] == "simulator"
          and report["human_num"] == 10 and report["predictor"] == "none"
          and report["eval_phase"] == "val" and report["train_seed"] == spec["training_seed"]
          and report["training_steps"] == spec["training_steps"] and report["outcomes"] == point["outcomes"]
          and report["outcomes"].get("success", 0) > 0
          and [report["eval_seed"], report["eval_seed"] + report["eval_episodes"] - 1]
          == spec["archive_evaluation_effective_seeds"], "Checkpoint provenance is incompatible")
    with ZipFile(path) as archive:
        saved_version = archive.read("_stable_baselines3_version").decode().strip()
    model = SAC.load(path, device="cpu")
    check(model.device.type == "cpu" and model.observation_space.shape == (116,)
          and model.action_space.shape == (2,) and np.all(model.action_space.low == -1)
          and np.all(model.action_space.high == 1) and model.num_timesteps == spec["training_steps"]
          and model.seed == spec["training_seed"], "SAC model does not match the frozen H10 contract")
    return model, {"archived_sb3_version": saved_version, "archived_validation_outcomes": report["outcomes"],
                   "checkpoint_sha256": spec["sha256"], "flat_observation_dim": 116, "bounded_action_dim": 2,
                   "archived_training_reset_ledger": None}


def admitted_scenarios(plan):
    for path, key in ((PILOT_SCENARIOS, "phase_0_6_scenario_manifest_sha256"),
                      (STEP5, "step5_manifest_sha256"), (STEP6, "step6_results_sha256")):
        check(file_sha256(path) == plan[key], f"Preserved artifact changed: {path.name}")
    reserved = read_json(PILOT_SCENARIOS)
    blocked = reserved["locked_final"]["effective_intervals"] + [
        span for intervals in reserved["effective_seed_intervals"].values() for span in intervals
    ] + [plan["policy"]["archive_evaluation_effective_seeds"]]
    previous = historical_scenes()
    previous.extend({"effective_seed": r["effective_seed"], "initial_observation_sha256": None}
                    for r in read_json(STEP5)["branches"])
    seen = {r["effective_seed"] for r in previous}
    seeds = [OFFSETS[plan["scenario_phase"]] + plan["nominal_seed"] + case for case in plan["cases"]]
    low, high = plan["scenario_target"]
    check(plan["scenario_phase"] == "train" and low <= len(set(seeds)) == len(seeds) <= high
          and not (set(seeds) & seen) and not any(lo <= seed <= hi for seed in seeds for lo, hi in blocked),
          "Development admission failed")
    return seeds, {r["initial_observation_sha256"] for r in previous if r["initial_observation_sha256"]}


def predict(model, obs):
    action, _ = model.predict(obs, deterministic=True)
    return np.asarray(action, dtype=np.float32)


def collect_parents(root, plan, plan_hash, model, meter):
    seeds, previous_observations = admitted_scenarios(plan)
    env = PilotEnvironment("train", plan["nominal_seed"])
    data = {}
    try:
        cfg = configuration(env)
        check(cfg["env"]["robot"]["visible"] is False and env.observation_space.shape == model.observation_space.shape
              and np.array_equal(env.action_space.low, model.action_space.low)
              and np.array_equal(env.action_space.high, model.action_space.high), "Runtime H10 contract mismatch")
        with TransitionArchive(root / "factual", run_id="step7-development-inference-v1", provenance={
            "reward_sha256": NATIVE_REWARD, "collection_sha256": plan_hash,
            "checkpoint_sha256": plan["policy"]["sha256"], "activity": "inference_only",
        }, shard_rows=128) as archive:
            writer = PackageWriter(archive, plan["nominal_seed"])
            observer = TrainingObserver(writer)
            env.reset_observer, env.step_observer = observer.reset, observer.step
            capture = Capture(env, writer, root / "anchors", plan["anchor_capture_offsets"])
            for case, seed in zip(plan["cases"], seeds, strict=True):
                env.env.sim.case_counter["train"] = case
                obs, _ = env.reset()
                initial = witness(env)
                canonical_observation = sha256(obs.astype("<f4").tobytes()).hexdigest()
                check(env.env.sim.rand_seed == seed and canonical_observation not in previous_observations,
                      "Scenario identity changed or duplicates an earlier observation")
                previous_observations.add(canonical_observation)
                done = False
                count = 0
                while not done:
                    meter.spend("factual")
                    action = predict(model, obs)
                    check(env.action_space.contains(action), "Inferred action outside H10 bounds")
                    obs, _, terminated, truncated, info = env.step(action)
                    count += 1
                    done = terminated or truncated
                data[seed] = {
                    "partition": "development", "case": case, "phase": "train", "nominal_seed": plan["nominal_seed"],
                    "effective_seed": seed, "episode_id": int(capture.origin["episode_id"]),
                    "initial_observation_sha256": canonical_observation,
                    "initial_state_sha256": canonical_digest(initial), "steps": count,
                    "success": bool(info["success"]), "sim_collision": bool(info["collided"]),
                    "timeout": bool(info["timeout"]), "configuration_sha256": canonical_digest(cfg),
                }
    finally:
        env.close()
    return cfg, data


def choose_anchors(root, scenarios):
    by_seed = {}
    for path in sorted((root / "anchors").glob("*.json.gz")):
        a = load_anchor(path)
        by_seed.setdefault(a["origin"]["effective_seed"], []).append((path, a))
    groups = {}
    for seed, parent in scenarios.items():
        records = sorted(by_seed[seed], key=lambda pair: pair[1]["offset"])
        first = [r for r in records if r[1]["offset"] <= 29 and r[1]["state"]["minimum_clearance"] >= 0]
        early = min(first, key=lambda r: (r[1]["state"]["minimum_clearance"], r[1]["offset"])) if first else records[0]
        choice = {"early": early}
        remaining = [r for r in records if r[1]["offset"] > early[1]["offset"]]
        if remaining:
            if parent["success"]:
                late = min(remaining, key=lambda r: (abs(parent["steps"] - r[1]["offset"] - 14), r[1]["offset"]))
            else:
                late = min(remaining, key=lambda r: (r[1]["state"]["minimum_clearance"], r[1]["offset"]))
            choice["late"] = late
        groups[seed] = choice, records[0]
    return groups


def collect_branch(root, scenario, anchor_path, model, intervention, horizon, plan, meter, *, repeat=False):
    anchor = load_anchor(anchor_path)
    anchor_id = anchor_path.name.removesuffix(".json.gz")
    offset = anchor["offset"]
    meter.spend("repeat_reconstruction" if repeat else "reconstruction", offset)
    rows = []
    with reconstruct(anchor_path, root / "factual") as (env, rebuilt, factual, _):
        before_state = witness(env)
        rng = canonical_digest(snapshot_rng(env))
        check(before_state == rebuilt["state"] and rng == canonical_digest(rebuilt["rng"]), "Anchor parity failed")
        initial_humans = human_state(env)
        dt = float(env.env.config.env.time_step)
        discomfort = float(env.env.config.reward.discomfort_dist)
        for step in range(horizon or env.env.max_episode_steps):
            pre = env.previous_obs.copy()
            if intervention == "stationary_natural":
                action = command("wait", pre, None)
            elif intervention == "factual" or step >= plan["intervention_steps"]:
                action = predict(model, pre)
            else:
                action = command(intervention, pre, None)
            check(env.action_space.contains(action), "Branch action outside H10 bounds")
            meter.spend("repeat_branch" if repeat else "branch")
            result = env.step(action)
            post, reward, terminated, truncated, info = result
            distance = clearance(env)
            rows.append({
                "pre_obs": pre, "action": action.copy(), "next_obs": post.copy(),
                "simulator_reward": float(info["ground_truth_reward"]), "sac_reward": np.float32(reward),
                "minimum_clearance": distance, "geometric_overlap": distance < 0,
                "sim_collision": bool(info["collided"]), "success": bool(info["success"]), "timeout": bool(info["timeout"]),
                "terminated": bool(terminated), "truncated": bool(truncated), "human_state": human_state(env),
            })
            if step == 0 and intervention == "factual":
                compare_row(factual, pre, result, env)
                expected = anchor["expected"]
                check(transition_signature(result) == expected["transition"] and witness(env) == expected["post"]
                      and canonical_digest(snapshot_rng(env)) == expected["post_rng_sha256"], "Factual first-step parity failed")
            if terminated or truncated:
                break
    arrays = {key: np.asarray([r[key] for r in rows]) for key in rows[0]}
    finished = rows[-1]["terminated"] or rows[-1]["truncated"]
    check(finished or horizon == len(rows), "Natural branch failed to record an explicit terminal or timeout")
    limit = len(rows) if horizon is None else horizon
    result = metrics(arrays, before_state, initial_humans, limit, dt, discomfort)
    identity = {"anchor_id": anchor_id, "intervention": intervention, "horizon": horizon,
                "continuation": "stationary" if intervention == "stationary_natural" else plan["continuation"]}
    return {
        **identity, "branch_id": canonical_digest(identity), "partition": "development",
        "scenario_group": f"crowdnav-h10-effective-seed-{scenario['effective_seed']}", "effective_seed": scenario["effective_seed"],
        "initial_episode_sha256": scenario["initial_state_sha256"], "parent_episode_id": scenario["episode_id"],
        "offset": offset, "rows": len(rows), "initial_state_sha256": canonical_digest(before_state),
        "initial_observation_sha256": before_state["observation_sha256"], "initial_rng_sha256": rng,
        "configuration_sha256": anchor["configuration_sha256"], "initial_clearance": before_state["minimum_clearance"],
        "time_step": dt, "discomfort_dist": discomfort, "trajectory_fingerprint": fingerprint(arrays),
        "metrics": result, "stop": ("timeout" if rows[-1]["truncated"] else "native_terminal"
                                     if rows[-1]["terminated"] else "horizon_exhausted"),
    }, arrays


def collect(out):
    plan, plan_hash = frozen(COLLECTION)
    _, label_hash = frozen(LABELS)
    admitted_scenarios(plan)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(plan["nominal_seed"])
    random.seed(plan["nominal_seed"])
    np.random.seed(plan["nominal_seed"])
    model, evidence = source_policy(plan)
    weights = fingerprint(model.get_parameters())
    meter = Meter(plan["limits"]["collection_transitions"], plan["limits"]["collection_seconds"])
    cfg, scenarios = collect_parents(out, plan, plan_hash, model, meter)
    groups = choose_anchors(out, scenarios)
    parent_batches = list(iter_shards(out / "factual"))
    branches, verification, anchors = [], [], {}
    for seed, (selected, start) in groups.items():
        scenario = scenarios[seed]
        tasks = [(kind, source, action, plan[f"{kind}_max_transitions"]) for kind, (source, _) in selected.items()
                 for action in plan["interventions"]]
        if scenario["case"] in plan["stationary_timeout_probe_cases"]:
            tasks.append(("timeout_probe", start[0], "stationary_natural", None))
        for kind, source, action, horizon in tasks:
            row, arrays = collect_branch(out, scenario, source, model, action, horizon, plan, meter)
            row["anchor_role"] = kind
            if action == "factual":
                for key in ("pre_obs", "action", "next_obs", "simulator_reward", "sac_reward", "success",
                            "timeout", "sim_collision", "terminated", "truncated"):
                    parent = np.concatenate([b[key][b["episode_id"] == scenario["episode_id"]] for b in parent_batches])
                    check(np.array_equal(arrays[key], parent[row["offset"]:row["offset"] + row["rows"]]),
                          f"Factual full suffix differs in {key}")
            if scenario["case"] == plan["cases"][0] and (kind, action) in (("early", "factual"), ("late", "cautious")):
                verification.append((scenario, source, action, horizon, row["trajectory_fingerprint"]))
            row["file"] = f"branch-{row['branch_id']}.npz"
            row["sha256"] = write_numeric(out / row["file"], arrays)
            branches.append(row)
            anchors[row["anchor_id"]] = {"file": source.relative_to(out).as_posix(), "sha256": file_sha256(source),
                                         "effective_seed": seed, "offset": row["offset"]}
    for scenario, source, action, horizon, expected in reversed(verification):
        row, _ = collect_branch(out, scenario, source, model, action, horizon, plan, meter, repeat=True)
        check(row["trajectory_fingerprint"] == expected, "Independent reverse-order retry diverged")
    check(fingerprint(model.get_parameters()) == weights, "Inference changed model parameters")
    all_anchor_hashes = {p.name: file_sha256(p) for p in sorted((out / "anchors").glob("*.json.gz"))}
    result = {"schema_version": 1, "partition": "development", "collection_sha256": plan_hash, "labels_sha256": label_hash,
              "source_policy": {**evidence, "parameters_unchanged": True, "parameter_fingerprint": weights},
              "configuration_sha256": canonical_digest(cfg), "configuration": cfg,
              "scenarios": list(scenarios.values()), "anchors": anchors, "capture_inventory": all_anchor_hashes,
              "factual_manifest_sha256": file_sha256(out / "factual/manifest.json"),
              "branches": branches, "repeat_exact": len(verification),
              "cost": {"transitions": dict(meter.counts), "aggregate": meter.counts.total(),
                       "seconds": perf_counter() - meter.started, "new_training_steps": 0, "paid_llm_calls": 0}}
    write_json(out / "manifest.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = collect(args.out)
    print(f"{len(report['scenarios'])} scenarios, {len(report['branches'])} branches. {report['cost']}")


if __name__ == "__main__":
    main()
