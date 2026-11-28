"""Preflight for explicit CrowdNav reset reservations and scene identities."""

import argparse
from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path

OFFSETS = {"val": 0, "test": 1000, "train": 2000}
ROLES = ("train", "development", "calibration", "validation", "final")
MAX_SEED = 2**32 - 1
CASE_SIZES = {"train": MAX_SEED - 2000, "val": 100, "test": 500}


def canonical_digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def state_digest(robot, humans):
    """Hash initial physical agent records in simulator order, without nominal case identifiers."""
    return canonical_digest({"robot": robot, "humans": humans})


@dataclass(frozen=True)
class Reservation:
    phase: str
    seed: int
    start_case: int
    resets: int
    case_size: int
    workers: int = 1

    def intervals(self):
        """Inclusive effective-seed intervals with SB3 seed + rank and unit case stride."""
        if (self.phase not in OFFSETS or self.seed < 0 or self.start_case < 0 or
                min(self.resets, self.case_size, self.workers) < 1):
            raise ValueError(f"Invalid reset reservation: {self}")
        # An explicit first case can exceed case_size. The following reset wraps.
        start = self.start_case
        following = self.resets - 1
        first = (start + 1) % self.case_size
        count = min(following, self.case_size)
        stop = min(first + count, self.case_size)
        cases = [(start, start)]
        if count:
            cases.append((first, stop - 1))
        if first + count > self.case_size:
            cases.append((0, first + count - self.case_size - 1))
        for worker in range(self.workers):
            shift = OFFSETS[self.phase] + self.seed + worker
            for a, b in cases:
                if b + shift > MAX_SEED:
                    raise ValueError(f"Effective seed outside uint32 range: {self}")
                yield a + shift, b + shift


def check_isolation(partitions, identities=None, *, require_all=False):
    """Reject any cross-role overlap in effective seeds or supplied physical/observation hashes."""
    if set(partitions) - set(ROLES):
        raise ValueError("Unknown scenario partition role")
    if require_all and (set(partitions) != set(ROLES) or any(not partitions[r] for r in ROLES)):
        raise ValueError("All five scenario partitions require nonempty reservations")
    intervals = {role: sorted({pair for item in rows for pair in item.intervals()})
                 for role, rows in partitions.items()}
    for left, right in combinations(intervals, 2):
        # Two-pointer scan is linear in the number of reservations.
        a, b = intervals[left], intervals[right]
        i = j = 0
        while i < len(a) and j < len(b):
            low, high = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
            if low <= high:
                raise ValueError(f"Effective seed overlap {left}/{right}: {low}..{high}")
            if a[i][1] < b[j][1]:
                i += 1
            else:
                j += 1
    for field in ("initial_observation_sha256", "initial_state_sha256"):
        seen = {}
        for role, rows in (identities or {}).items():
            for row in rows:
                value = row.get(field)
                if value:
                    prior = seen.setdefault(value, role)
                    if prior != role:
                        raise ValueError(f"{field} overlap {prior}/{role}: {value}")
    return intervals


def validate_protocol(doc):
    if doc.get("version") != 1:
        raise ValueError("Expected scenario protocol version 1")
    config = doc.get("environment") or {}
    if not 1 <= config.get("human_num", 0) <= 20 or config.get("randomization") not in {
        "with_random", "no_random",
    }:
        raise ValueError("Scenario protocol requires human count and randomization")
    partitions = {role: [Reservation(**item) for item in rows]
                  for role, rows in doc["partitions"].items()}
    return check_isolation(partitions, doc.get("identities"), require_all=True)


def check_configured_protocol(human_num, randomization, reservations):
    """Ensure actual runner reservations are covered by an explicitly configured protocol."""
    path = os.environ.get("CARD_SCENARIO_PROTOCOL")
    if not path:
        return
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    intervals = validate_protocol(doc)
    config = doc["environment"]
    if (config["human_num"], config["randomization"]) != (human_num, randomization):
        raise ValueError("Scenario protocol environment does not match runner configuration")
    for role, items in reservations.items():
        for item in items:
            for start, stop in item.intervals():
                current = start
                for low, high in intervals[role]:
                    if low > current:
                        break
                    if high >= current:
                        current = high + 1
                    if current > stop:
                        break
                if current <= stop:
                    raise ValueError(f"Runner's {role} reservation {start}..{stop} is outside protocol")


def check_gate_dataset(root, split):
    """Bind strict Gate 1 queries to the development or calibration reservations."""
    if not os.environ.get("CARD_SCENARIO_PROTOCOL"):
        return
    root = Path(root)
    specs = json.loads((root / "manifest.json").read_text(encoding="utf-8"))["scenarios"]
    if split in ("train", "val"):
        groups = json.loads((root / "scenario_split.json").read_text(encoding="utf-8"))
        allowed = set(groups[split])
        specs = [s for s in specs if s["scenario_id"] in allowed]
        if {s["scenario_id"] for s in specs} != allowed:
            raise ValueError("Gate split contains scenarios outside the dataset manifest")
    configs = {(s["human_num"], s["randomization"]) for s in specs}
    if len(configs) != 1:
        raise ValueError("Gate partition must have one nonempty CrowdNav configuration")
    role = "calibration" if split == "val" else "development"
    check_configured_protocol(*configs.pop(), {
        role: [Reservation(s["phase"], s["this_seed"], s["test_case"], 1, CASE_SIZES[s["phase"]])
               for s in specs],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    args = parser.parse_args()
    print(json.dumps(validate_protocol(json.loads(args.protocol.read_text(encoding="utf-8"))), indent=2))


if __name__ == "__main__":
    main()
