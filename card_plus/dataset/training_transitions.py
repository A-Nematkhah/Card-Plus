"""Opt-in, single-writer numeric transition archive (SAC H10).

No simulator or SB3 imports. The caller must provide the exact reward inputs
and actual pre-auto-reset successor, plus the reward actually seen by SAC.
An archive never substitutes for a learner/environment checkpoint.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np

SCHEMA_VERSION = 1
_FIELDS = {
    "training_step": "<i8", "episode_id": "<i8", "episode_step": "<i8",
    "scenario_id": "<U128", "effective_seed": "<i8", "pre_obs": "<f8",
    "action": "<f8", "next_obs": "<f8", "simulator_reward": "<f8",
    "sac_reward": "<f8", "terminated": "?", "truncated": "?",
    "sim_collision": "?", "success": "?", "timeout": "?",
    "post_clearance": "<f8", "geometric_overlap": "?",
    "applied_action": "<f8", "applied_action_known": "?",
}
_VECTORS = {"pre_obs", "next_obs", "action", "applied_action"}
_BOOL_FIELDS = {k for k, v in _FIELDS.items() if v == "?"}
_INT_FIELDS = {k for k, v in _FIELDS.items() if v == "<i8"}
_REQUIRED = set(_FIELDS) - {"applied_action", "applied_action_known", "geometric_overlap"}


class ArchiveError(ValueError):
    """Integrity, schema, or continuation failure; fail closed."""


def _json_bytes(data: Any) -> bytes:
    return (json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n").encode("utf-8")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _sync_dir(path: Path) -> None:
    # Windows does not expose portable directory fsync via os.open.
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _atomic_write(path: Path, write) -> None:
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        _sync_dir(path.parent)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _shape(key: str, manifest: Mapping) -> tuple[int, ...]:
    if key in {"pre_obs", "next_obs"}:
        return (manifest["obs_dim"],)
    if key in {"action", "applied_action"}:
        return (manifest["action_dim"],)
    return ()


def _read_manifest(root: Path) -> tuple[dict, bytes]:
    raw = (root / "manifest.json").read_bytes()
    m = json.loads(raw)
    if m.get("schema_version") != SCHEMA_VERSION:
        raise ArchiveError("Unsupported schema version")
    if not isinstance(m.get("run_id"), str) or not m["run_id"]:
        raise ArchiveError("Missing run identity")
    if not isinstance(m.get("provenance"), dict):
        raise ArchiveError("Missing provenance")
    if any(type(m.get(k)) is not int or m[k] <= 0 for k in ("obs_dim", "action_dim", "shard_rows")):
        raise ArchiveError("Invalid archive dimensions")
    if type(m.get("rows")) is not int or m["rows"] < 0 or not isinstance(m.get("shards"), list):
        raise ArchiveError("Invalid manifest counts")
    return m, raw


def _check_link(previous: Mapping | None, current: Mapping, index: int) -> None:
    if int(current["training_step"]) != index:
        raise ArchiveError(f"Expected training_step {index}")
    if previous is None:
        if int(current["episode_id"]) != 0 or int(current["episode_step"]) != 0:
            raise ArchiveError("New archive must begin at the first episode reset")
        return
    done = bool(previous["terminated"] or previous["truncated"])
    ep = int(previous["episode_id"]) + int(done)
    step = 0 if done else int(previous["episode_step"]) + 1
    if int(current["episode_id"]) != ep or int(current["episode_step"]) != step:
        raise ArchiveError("Episode sequence inconsistent with terminal flags")
    if not done:
        if (current["scenario_id"] != previous["scenario_id"]
                or current["effective_seed"] != previous["effective_seed"]):
            raise ArchiveError("Scenario identity changed without a terminal transition")
        if not np.array_equal(current["pre_obs"], previous["next_obs"]):
            raise ArchiveError("Observation discontinuity inside episode")


def _validate_arrays(arrays: Mapping, m: Mapping, n: int) -> None:
    if set(arrays) != set(_FIELDS):
        raise ArchiveError("Unexpected shard columns")
    for key, dtype in _FIELDS.items():
        a = arrays[key]
        if a.dtype != np.dtype(dtype) or a.shape != (n, *_shape(key, m)):
            raise ArchiveError(f"Invalid dtype or shape: {key}")
        if a.dtype.kind == "f" and not np.isfinite(a).all():
            raise ArchiveError(f"Non-finite values: {key}")
    if (arrays["geometric_overlap"] != (arrays["post_clearance"] < 0)).any():
        raise ArchiveError("Geometric overlap disagrees with clearance")
    if (arrays["terminated"] & arrays["truncated"]).any():
        raise ArchiveError("Both termination flags set in SAC H10 contract")
    if (arrays["scenario_id"] == "").any() or any((arrays[k] < 0).any() for k in _INT_FIELDS):
        raise ArchiveError("Invalid identity")
    if (arrays["applied_action"][~arrays["applied_action_known"]] != 0).any():
        raise ArchiveError("Unknown applied action must have zero placeholder")


def _iter_verified(root: Path, m: Mapping) -> Iterator[dict[str, np.ndarray]]:
    total = 0
    previous = None
    for i, shard in enumerate(m["shards"]):
        name = f"shard-{i:08d}.npz"
        n = shard.get("rows")
        if (shard.get("file") != name or shard.get("start") != total
                or type(n) is not int or not 0 < n <= m["shard_rows"]):
            raise ArchiveError("Invalid shard sequence")
        path = root / name
        if _file_sha(path) != shard.get("sha256"):
            raise ArchiveError(f"Shard checksum mismatch: {name}")
        with np.load(path, allow_pickle=False) as f:
            arrays = {k: f[k] for k in f.files}
        _validate_arrays(arrays, m, n)
        for j in range(n):
            row = {k: a[j] for k, a in arrays.items()}
            _check_link(previous, row, total + j)
            previous = row
        total += n
        yield arrays
    if total != m["rows"]:
        raise ArchiveError("Manifest row count mismatch")


def iter_shards(root: str | Path) -> Iterator[dict[str, np.ndarray]]:
    """Verify and yield all committed shards. Consume fully to validate all rows."""
    root = Path(root)
    m, _ = _read_manifest(root)
    yield from _iter_verified(root, m)


class TransitionArchive:
    """A single process owns this writer; never open two writers for a run.

    `training_step` is the zero-based index of actual transitions from the
    beginning of this run. Use a fresh directory per run, not a pilot directory.
    `checkpoint_token()` flushes before returning the exact committed prefix.
    Resume refuses both stale and ahead-of-checkpoint archives.
    """

    def __init__(self, root: str | Path, *, run_id: str, provenance: Mapping,
                 obs_dim: int = 116, action_dim: int = 2, shard_rows: int = 2048,
                 resume_token: Mapping | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        if not isinstance(run_id, str) or not run_id or not isinstance(provenance, Mapping):
            raise ArchiveError("Run identity and provenance mapping required")
        if any(type(v) is not int or v <= 0 for v in (obs_dim, action_dim, shard_rows)):
            raise ArchiveError("Dimensions and shard_rows must be positive integers")
        expected = json.loads(_json_bytes({
            "schema_version": SCHEMA_VERSION, "run_id": run_id,
            "provenance": dict(provenance), "obs_dim": obs_dim,
            "action_dim": action_dim, "shard_rows": shard_rows,
        }))
        self._pending: list[dict] = []
        self._last: dict | None = None
        self._closed = False
        self._failed = False
        path = self.root / "manifest.json"
        if resume_token is None:
            if any(self.root.iterdir()):
                raise ArchiveError("Fresh archive directory must be empty")
            self._manifest = dict(expected, rows=0, shards=[])
            raw = _json_bytes(self._manifest)
            _atomic_write(path, lambda f: f.write(raw))
        else:
            self._manifest, raw = _read_manifest(self.root)
            if any(self._manifest.get(k) != v for k, v in expected.items()):
                raise ArchiveError("Archive configuration/provenance mismatch")
            token = self._make_token(raw)
            if dict(resume_token) != token:
                raise ArchiveError("Checkpoint/archive prefix mismatch; no automatic truncation")
            for batch in _iter_verified(self.root, self._manifest):
                self._last = {k: a[-1].copy() for k, a in batch.items()}
        self._digest = _sha(raw)

    @property
    def next_step(self) -> int:
        return self._manifest["rows"] + len(self._pending)

    @property
    def next_episode_id(self) -> int:
        if self._last is None:
            return 0
        return int(self._last["episode_id"]) + int(bool(
            self._last["terminated"] or self._last["truncated"]
        ))

    def _make_token(self, raw: bytes) -> dict:
        return {"schema_version": SCHEMA_VERSION, "run_id": self._manifest["run_id"],
                "rows": self._manifest["rows"], "manifest_sha256": _sha(raw)}

    def _ensure_open(self) -> None:
        if self._closed or self._failed:
            raise ArchiveError("Writer is closed or failed; inspect archive before recovery")

    def append(self, **values: Any) -> None:
        self._ensure_open()
        if not _REQUIRED <= set(values) or set(values) - (_REQUIRED | {"applied_action"}):
            raise ArchiveError("Missing or unexpected transition fields")
        row: dict[str, Any] = {}
        for key in _REQUIRED:
            v = values[key]
            if key in _BOOL_FIELDS:
                if not isinstance(v, (bool, np.bool_)):
                    raise ArchiveError(f"Expected boolean: {key}")
                row[key] = bool(v)
            elif key in _INT_FIELDS:
                if not isinstance(v, (int, np.integer)) or isinstance(v, (bool, np.bool_)) or v < 0:
                    raise ArchiveError(f"Expected nonnegative integer: {key}")
                row[key] = int(v)
            elif key == "scenario_id":
                if not isinstance(v, str) or not v or len(v) > 128 or "\x00" in v:
                    raise ArchiveError("Invalid scenario_id")
                row[key] = v
            elif key in _VECTORS:
                a = np.asarray(v)
                if a.dtype.kind not in "fiu" or a.shape != _shape(key, self._manifest):
                    raise ArchiveError(f"Invalid vector: {key}")
                row[key] = np.array(a, dtype=np.float64, copy=True)
            else:
                a = np.asarray(v)
                if a.shape != () or a.dtype.kind not in "fiu":
                    raise ArchiveError(f"Invalid scalar: {key}")
                row[key] = float(a)
        applied = values.get("applied_action")
        row["applied_action_known"] = applied is not None
        row["applied_action"] = (np.zeros(self._manifest["action_dim"], dtype=np.float64)
                                 if applied is None else np.array(applied, dtype=np.float64, copy=True))
        row["geometric_overlap"] = row["post_clearance"] < 0
        arrays = {k: np.asarray([row[k]], dtype=d) for k, d in _FIELDS.items()}
        _validate_arrays(arrays, self._manifest, 1)
        _check_link(self._last, row, self.next_step)
        self._pending.append(row)
        self._last = row
        if len(self._pending) >= self._manifest["shard_rows"]:
            self.flush()

    def flush(self) -> None:
        self._ensure_open()
        if not self._pending:
            return
        try:
            manifest_path = self.root / "manifest.json"
            if _file_sha(manifest_path) != self._digest:
                raise ArchiveError("Manifest changed outside writer")
            n = len(self._pending)
            arrays = {k: np.asarray([r[k] for r in self._pending], dtype=d) for k, d in _FIELDS.items()}
            _validate_arrays(arrays, self._manifest, n)
            name = f"shard-{len(self._manifest['shards']):08d}.npz"
            path = self.root / name
            # The next deterministic filename may contain an orphan from a crash
            # before manifest publication; it is not part of the committed prefix.
            _atomic_write(path, lambda f: np.savez_compressed(f, **arrays))
            entry = {"file": name, "start": self._manifest["rows"], "rows": n,
                     "sha256": _file_sha(path)}
            new = dict(self._manifest, rows=self._manifest["rows"] + n,
                       shards=[*self._manifest["shards"], entry])
            raw = _json_bytes(new)
            _atomic_write(manifest_path, lambda f: f.write(raw))
            self._manifest, self._digest = new, _sha(raw)
            self._pending.clear()
        except BaseException:
            self._failed = True
            raise

    def checkpoint_token(self) -> dict:
        self.flush()
        raw = (self.root / "manifest.json").read_bytes()
        if _sha(raw) != self._digest:
            raise ArchiveError("Manifest changed outside writer")
        return self._make_token(raw)

    def close(self) -> None:
        if not self._closed:
            self.flush()
            self._closed = True

    def __enter__(self) -> TransitionArchive:
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        # On failure do not commit buffered transitions whose learner state may
        # not have been committed. Previously published shards remain intact.
        if exc_type is None:
            self.close()
        else:
            self._closed = True


def relabel_shards(root: str | Path, reward_source: str) -> Iterator[np.ndarray]:
    """Apply the existing restricted CARD executor to exact recorded inputs.

    Produces scores for observed transitions only, not online performance.
    """
    from card_plus.dataset.numeric_reward import compile_numeric_reward
    from card_plus.dataset.rescore import _scalar_reward

    fn = compile_numeric_reward(reward_source)
    for batch in iter_shards(root):
        yield np.asarray([_scalar_reward(fn(p, a, o)) for p, a, o in
                          zip(batch["pre_obs"], batch["action"], batch["next_obs"])], dtype=np.float64)


def main() -> None:
    """Inspect the archive without invoking a simulator."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--reward-file', type=Path, help='Optional restricted reward source to rescore')
    args = parser.parse_args()
    m, raw = _read_manifest(args.archive)
    count = terminals = 0
    incomplete = False
    for batch in iter_shards(args.archive):
        count += len(batch['training_step'])
        done = batch['terminated'] | batch['truncated']
        terminals += int(done.sum())
        incomplete = not bool(done[-1])
    result = dict(run_id=m['run_id'], rows=count, terminal_rows=terminals,
                  final_episode_incomplete=incomplete, manifest_sha256=_sha(raw))
    if args.reward_file:
        source = args.reward_file.read_text(encoding='utf-8')
        total = 0.0
        for values in relabel_shards(args.archive, source):
            total += float(values.sum())
        result['relabel_reward_sha256'] = _sha(source.encode('utf-8'))
        result['relabel_mean'] = total / count if count else None
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
