"""Append-only numeric transition shards for single-environment CrowdNav SAC H10."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from card_plus.dataset.collision_semantics import COLLISION_SEMANTICS_VERSION
from card_plus.dataset.scenario_isolation import canonical_digest
from card_plus.io_utils import atomic_write_bytes, atomic_write_text

VERSION = 1
EMPTY = {"step": 0, "head": None}
SHARD = re.compile(r"shard-[0-9]{8}\.npz")
SCHEMA = {
    "training_step": ("<i8", ()),
    "episode_id": ("<i8", ()),
    "episode_step": ("<i4", ()),
    "scenario_case": ("<i8", ()),
    "effective_seed": ("<i8", ()),
    "pre_obs": ("<f4", (116,)),
    "action": ("<f4", (2,)),
    "executed_velocity": ("<f8", (2,)),
    "next_obs": ("<f4", (116,)),
    "simulator_reward": ("<f8", ()),
    "sac_reward": ("<f4", ()),
    "terminated": ("|b1", ()),
    "truncated": ("|b1", ()),
    "success": ("|b1", ()),
    "timeout": ("|b1", ()),
    "sim_collision": ("|b1", ()),
    "geometric_overlap": ("|b1", ()),
    "minimum_clearance": ("<f8", ()),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, document):
    atomic_write_text(path, json.dumps(document, indent=2, allow_nan=False) + "\n")


def load_manifest(root):
    document = read_json(root / "manifest.json")
    if (document.get("schema_version") != VERSION
            or document.get("collision_semantics") != COLLISION_SEMANTICS_VERSION):
        raise ValueError("Unsupported transition archive schema")
    head = EMPTY
    names = set()
    for shard in document["shards"]:
        name = shard["file"]
        if (not SHARD.fullmatch(name) or name in names or shard["first"] < 1
                or shard["last"] < shard["first"] or type(shard["active"]) is not bool
                or shard["head"] != shard_head(shard)):
            raise ValueError("Invalid transition shard index")
        names.add(name)
        if shard["active"]:
            if (shard["first"], shard["parent"]) != (head["step"] + 1, head["head"]):
                raise ValueError("Discontinuous active transition history")
            head = {"step": shard["last"], "head": shard["head"]}
    return document, head


def shard_head(shard):
    return canonical_digest({k: shard[k] for k in ("file", "sha256", "parent", "first", "last")})


def verified_bytes(root, shard):
    data = (root / shard["file"]).read_bytes()
    if sha256(data).hexdigest() != shard["sha256"]:
        raise ValueError(f"Transition shard SHA-256 mismatch: {shard['file']}")
    return data


def iter_shards(root, *, include_superseded=False):
    """Yield shard metadata and verified numeric columns, one shard at a time."""
    root = Path(root)
    manifest, _ = load_manifest(root)
    for shard in manifest["shards"]:
        if not shard["active"] and not include_superseded:
            continue
        size = shard["last"] - shard["first"] + 1
        with np.load(BytesIO(verified_bytes(root, shard)), allow_pickle=False) as archive:
            if set(archive.files) != set(SCHEMA):
                raise ValueError(f"Invalid transition columns: {shard['file']}")
            batch = {key: archive[key] for key in SCHEMA}
        for key, (dtype, shape) in SCHEMA.items():
            array = batch[key]
            if array.dtype != np.dtype(dtype) or array.shape != (size, *shape):
                raise ValueError(f"Invalid {key} column: {shard['file']}")
        if not np.array_equal(batch["training_step"], np.arange(shard["first"], shard["last"] + 1)):
            raise ValueError(f"Invalid transition steps: {shard['file']}")
        yield shard, batch


@contextmanager
def writer_lock(root):
    with (root / ".writer.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class TransitionRecorder:
    """Buffer numeric rows, retaining superseded attempts outside the active history."""

    def __init__(self, root, manifest, cursor, shard_size):
        self.root = root
        self.manifest = manifest
        self.cursor = cursor
        self.shard_size = shard_size
        self.count = 0
        self.buffer = {key: np.empty((shard_size, *shape), dtype=dtype)
                       for key, (dtype, shape) in SCHEMA.items()}
        self.sequence = max((int(path.stem.split("-")[-1]) for path in root.glob("shard-*.npz")
                             if SHARD.fullmatch(path.name)), default=0)

    @property
    def step(self):
        return self.cursor["step"] + self.count

    def append(self, **row):
        if row.keys() != SCHEMA.keys() or row["training_step"] != self.step + 1:
            raise ValueError("Unexpected transition schema or training step")
        for key, column in self.buffer.items():
            column[self.count] = row[key]
        self.count += 1
        if self.count == self.shard_size:
            self.flush()

    def flush(self):
        if not self.count:
            return dict(self.cursor)
        stream = BytesIO()
        np.savez_compressed(stream, **{key: value[:self.count] for key, value in self.buffer.items()})
        data = stream.getvalue()
        self.sequence += 1
        shard = {
            "file": f"shard-{self.sequence:08d}.npz", "sha256": sha256(data).hexdigest(),
            "first": self.cursor["step"] + 1, "last": self.step, "parent": self.cursor["head"],
            "active": True,
        }
        shard["head"] = shard_head(shard)
        atomic_write_bytes(self.root / shard["file"], data)
        updated = {**self.manifest, "shards": [*self.manifest["shards"], shard]}
        write_json(self.root / "manifest.json", updated)
        self.manifest = updated
        self.cursor = {"step": shard["last"], "head": shard["head"]}
        self.count = 0
        return dict(self.cursor)


@contextmanager
def open_recorder(root, identity, *, shard_size=1024, resume_cursor=None):
    """Open a single writer. On resume, expose only the checkpoint's active prefix."""
    if shard_size < 1:
        raise ValueError("Shard size must be positive")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with writer_lock(root):
        path = root / "manifest.json"
        if path.exists():
            if resume_cursor is None:
                raise ValueError("Transition archive requires an explicit checkpoint cursor on resume")
            manifest, _ = load_manifest(root)
            if manifest["identity"] != identity:
                raise ValueError("Transition archive identity mismatch")
            active = [s for s in manifest["shards"] if s["active"]]
            cursors = [EMPTY, *({"step": s["last"], "head": s["head"]} for s in active)]
            if resume_cursor not in cursors:
                raise ValueError("Checkpoint cursor is not in the active transition history")
            for shard in manifest["shards"]:
                if shard["active"]:
                    verified_bytes(root, shard)
                    if shard["last"] > resume_cursor["step"]:
                        shard["active"] = False
            write_json(path, manifest)
            cursor = resume_cursor
        else:
            if resume_cursor is not None:
                raise ValueError("Transition archive is missing on resume")
            manifest = {"schema_version": VERSION, "collision_semantics": COLLISION_SEMANTICS_VERSION,
                        "identity": identity, "shards": []}
            write_json(path, manifest)
            cursor = EMPTY
        recorder = TransitionRecorder(root, manifest, cursor, shard_size)
        try:
            yield recorder
        finally:
            recorder.flush()


def relabel_shards(root, reward_source):
    from card_plus.dataset.rescore import _scalar_reward, load_reward_fn_from_code

    reward = load_reward_fn_from_code(reward_source)
    for _, batch in iter_shards(root):
        values = np.empty(len(batch["training_step"]), dtype=np.float64)
        for i, (pre_obs, action, obs) in enumerate(zip(
            batch["pre_obs"], batch["action"], batch["next_obs"], strict=True,
        )):
            reward.set_pre_obs(pre_obs)
            values[i] = _scalar_reward(reward(action, obs))
        yield batch, values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--reward-file", type=Path, help="Relabel active rows and compare with stored SAC rewards")
    args = parser.parse_args()
    start = perf_counter()
    count = mismatches = 0
    if args.reward_file:
        for batch, values in relabel_shards(args.archive, args.reward_file.read_text(encoding="utf-8")):
            count += len(values)
            mismatches += int(np.count_nonzero(values.astype(np.float32) != batch["sac_reward"]))
    else:
        count = sum(len(batch["training_step"]) for _, batch in iter_shards(args.archive))
    print(json.dumps({"active_transitions": count, "seconds": perf_counter() - start,
                      "sac_reward_mismatches": mismatches if args.reward_file else None}))


if __name__ == "__main__":
    main()
