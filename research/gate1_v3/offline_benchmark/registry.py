"""Versioned, read-only import of the historical H10 reward-performance panel."""

import argparse
import ast
import json
from pathlib import Path

from card_plus.dataset.provenance import file_sha256
from card_plus.dataset.scenario_isolation import canonical_digest
from card_plus.io_utils import atomic_write_text
from card_plus.labels_registry import reward_code_hash
from research.scripts.gate1_diagnosis_common import STUDY, episode_means, load_study, provenance_path

VERSION = 1
HERE = Path(__file__).resolve().parent
DEFAULT_REGISTRY = HERE / "historical_registry.v1.json"


def ast_hash(code):
    return canonical_digest(ast.dump(ast.parse(code), include_attributes=False))


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def import_history(study=STUDY):
    plan, summary, trials, _ = load_study(study)
    evaluation = plan["evaluation"]
    protocol = {
        "algorithm": plan["algo"], "stack": "legacy_flat_sac", "human_num": plan["human_num"],
        "gst": plan["gst"], "budget_steps": plan["training_steps"], "train_seeds": plan["train_seeds"],
        "evaluation": evaluation, "reward_normalization": None, "hyperparameters": None,
        "simulator_revision": None, "training_scenario_manifest": None,
        "evaluation_scenarios": [
            {"case": i, "effective_seed": i + evaluation["case_seed_start"],
             "initial_observation_sha256": value, "initial_state_sha256": None}
            for i, value in enumerate(summary["matched_scenario_hashes"])
        ],
    }
    protocol_id = canonical_digest(protocol)
    rewards = []
    for source in plan["rewards"]:
        if reward_code_hash(source["code"]) != source["code_hash"]:
            raise ValueError(f"Archived reward hash mismatch: {source['name']}")
        control = source["source"] == "control"
        rewards.append({
            "reward_id": source["code_hash"], "name": source["name"], "source": source["code"],
            "canonical_ast_sha256": ast_hash(source["code"]),
            "family": f"control/{source['name']}" if control else source["name"].split("_code_")[0],
            "kind": "control" if control else "llm", "partition": "development",
            "historical_offline": {"dataset_digest": source["dataset_digest"], "metrics": source["offline_metrics"],
                                   "weight_profile": source["weight_profile"]},
        })
    paths = {}
    for path in study.glob("*_seed_*.json"):
        source = read(path)
        paths[source["code_hash"], source["seed"]] = path
    rows = []
    for (reward_id, seed), data in sorted(trials.items()):
        path = paths[reward_id, seed]
        rows.append({
            "protocol_id": protocol_id, "reward_id": reward_id, "seed": seed,
            "budget_steps": data["budget_steps"], "wall_seconds": data.get("seconds"),
            "metrics": {**dict.fromkeys(("mean_progress", "success_rate", "collision_rate", "timeout_rate")),
                        **episode_means(data["episodes"])},
            "eval_rows": data["episodes"], "checkpoint_path": data.get("checkpoint"),
            "checkpoint_sha256_at_training": None, "training_reset_ledger": None,
            "runtime_dependencies": None, "source_path": provenance_path(path),
            "source_sha256": file_sha256(path),
        })
    return {
        "schema_version": VERSION, "study_partition": "development",
        "plan_source": provenance_path(study / "plan.json"), "plan_sha256": file_sha256(study / "plan.json"),
        "protocols": {protocol_id: protocol}, "rewards": rewards, "trials": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Output exists: {args.out}")
    document = import_history(args.study)
    write(args.out, document)
    print(f"Imported {len(document['rewards'])} rewards and {len(document['trials'])} trials.")


if __name__ == "__main__":
    main()
