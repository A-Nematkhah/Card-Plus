"""Versioned sidecars for new CrowdNav collections."""

import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import subprocess

from card_plus.dataset.scenario_isolation import CASE_SIZES, Reservation, canonical_digest
from card_plus.io_utils import atomic_write_text


def file_sha256(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def learned_source(checkpoint, declaration):
    """Verify checkpoint bytes and validate the caller's training declaration."""
    if declaration is None:
        raise ValueError("Learned-policy collection requires --sac-provenance")
    data = json.loads(Path(declaration).read_text(encoding="utf-8"))
    sha = file_sha256(checkpoint)
    if data.get("schema_version") != 1 or data.get("checkpoint_sha256") != sha:
        raise ValueError("Checkpoint SHA-256 or learned provenance schema does not match")
    if (data.get("algorithm") != "SAC" or not data.get("policy_architecture") or
            type(data.get("training_seed")) is not int or data["training_seed"] < 0 or
            type(data.get("training_steps")) is not int or data["training_steps"] < 1):
        raise ValueError("Declare SAC architecture, training seed and positive training steps")
    for key in ("training_partition", "environment", "dependencies"):
        if not isinstance(data.get(key), dict) or not data[key]:
            raise ValueError(f"Learned provenance requires {key}")
    try:
        partition = Reservation(**data["training_partition"])
        if (partition.phase, partition.seed, partition.case_size) != (
            "train", data["training_seed"], CASE_SIZES["train"],
        ):
            raise ValueError("Training partition does not match the declared training seed or case size")
        list(partition.intervals())
    except TypeError as exc:
        raise ValueError("Invalid learned-policy training reservation") from exc
    environment = data["environment"]
    if (not 1 <= environment.get("human_num", 0) <= 20 or
            environment.get("randomization") not in {"with_random", "no_random"}):
        raise ValueError("Learned environment must declare human_num and randomization")
    for key in ("observation_schema_version", "action_schema_version",
                "simulator_revision", "repository_revision"):
        if not isinstance(data.get(key), str) or not data[key].strip():
            raise ValueError(f"Learned provenance requires {key}")
    if data.get("reward_source_sha256") is not None and not is_sha256(data["reward_source_sha256"]):
        raise ValueError("Invalid reward source SHA-256")
    return {
        **data, "reward_source_sha256": data.get("reward_source_sha256"),
        "declaration_sha256": file_sha256(declaration),
        "checkpoint_identity": "verified_bytes",
        "training_metadata": "caller_declared",
        "inference_mode": "SB3 deterministic predict; noisy_sac adds separately seeded noise",
    }


def collection_provenance(root, collection, source, paths):
    files = {path: file_sha256(root / path) for path in sorted(paths)}
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    document = {
        "schema_version": 1,
        "repository_revision": revision,
        "simulator_tree_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD:CrowdNav_Prediction_AttnGraph"], text=True,
        ).strip(),
        "tracked_diff_sha256": hashlib.sha256(subprocess.check_output(
            ["git", "diff", "HEAD", "--binary", "--", "card_plus", "code_generation",
             "CrowdNav_Prediction_AttnGraph"],
        )).hexdigest(),
        "collection": collection,
        "learned_source": source,
        "dependencies": {p: version(p) for p in ("numpy", "gym", "scipy")},
        "observation_schema_version": "crowdnav-flat-116-v1",
        "action_schema_version": "crowdnav-command-box2-v1",
        "manifest_sha256": files["manifest.json"],
        "content_sha256": canonical_digest(files),
        "file_sha256": files,
    }
    if source is not None:
        document["dependencies"].update({p: version(p) for p in ("stable-baselines3", "torch")})
    document["fingerprint_sha256"] = canonical_digest(document)
    atomic_write_text(root / "provenance.json", json.dumps(document, indent=2, allow_nan=False) + "\n")
    return document
