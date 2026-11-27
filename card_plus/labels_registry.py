"""Append-only CrowdNav online reward labels and checkpoint summaries."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from card_plus.io_utils import atomic_write_text, json_safe

DEFAULT_REGISTRY = Path(__file__).resolve().parents[1] / "results/reward_labels.jsonl"
_IDENTITY = ("algo", "human_num", "code_hash", "seed", "budget_steps")
_REQUIRED = {*_IDENTITY, "run_dir", "step", "slot", "attempt", "dataset_digest",
             "success_at_1", "success_at_3", "mean_progress", "curve_slope_3",
             "offline_metrics", "source"}


def reward_code_hash(code: str) -> str:
    return hashlib.sha256(code.replace("\r\n", "\n").strip().encode("utf-8")).hexdigest()


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return ""


def _trial_identity(record):
    protocol = json.dumps(record.get("training_protocol"), sort_keys=True)
    return (*[record[field] for field in _IDENTITY], record["dataset_digest"],
            record.get("scoring_version"), record.get("weight_profile"), protocol)


def append_label(label: Mapping[str, Any], *, path: str | Path = DEFAULT_REGISTRY) -> bool:
    """Add a new trial and return False if the same cohort and trial are registered."""
    row = dict(label)
    missing = _REQUIRED - row.keys()
    if missing:
        raise ValueError(f"Reward label missing fields: {', '.join(sorted(missing))}")
    if row["algo"] == "ppo" and row["seed"] == 0:
        raise ValueError("PPO seed 0 is reserved for final evaluation")
    row.setdefault("created_at", datetime.now(timezone.utc).isoformat())
    key = _trial_identity(row)

    path = Path(path)
    lock_path = path.parent / ".logging" / f"{path.name}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        records = _read(path)
        for line in records.splitlines():
            record = json.loads(line)
            if _trial_identity(record) == key:
                return False
        prefix = records.rstrip("\n") + "\n" if records else ""
        atomic_write_text(path, prefix + json.dumps(json_safe(row), allow_nan=False) + "\n")
    return True


def load_labels(algo: str, human_num: int, *, path: str | Path = DEFAULT_REGISTRY) -> list[dict]:
    """Load only the requested algorithm and crowd size."""
    rows = (json.loads(line) for line in _read(Path(path)).splitlines())
    return [row for row in rows if row["algo"] == algo and row["human_num"] == human_num]


def summarize_eval(learning_result: Mapping[str, Any]) -> dict[str, float | None]:
    """Extract per-checkpoint success and final progress from Gate 2 evaluations."""
    def checkpoint_mean(values):
        finite = np.asarray(values, dtype=float).reshape(-1)
        finite = finite[np.isfinite(finite)]
        return float(finite.mean()) if finite.size else None

    successes = learning_result.get("successes", [])
    progress = learning_result.get("goal_progress", [])
    first = checkpoint_mean(successes[0]) if len(successes) else None
    third = checkpoint_mean(successes[2]) if len(successes) >= 3 else None
    return {
        "success_at_1": first,
        "success_at_3": third,
        "mean_progress": checkpoint_mean(progress[-1]) if len(progress) else None,
        "curve_slope_3": (third - first) / 2 if first is not None and third is not None else None,
    }


def training_protocol(*, gst: bool, eval_freq: int, mid_episodes: int, final_episodes: int,
                      max_episode_steps: int) -> dict[str, int | bool]:
    return {
        "gst": gst, "eval_freq": eval_freq, "mid_episodes": mid_episodes,
        "final_episodes": final_episodes, "max_episode_steps": max_episode_steps,
    }
