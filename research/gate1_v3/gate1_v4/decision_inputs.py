"""Phase V4.0 decision input boundary. The worker accepts only a stdin document."""

import json
import re
import sys


SCHEMA = "cardpp.decision_inputs.v1"
CHECKPOINTS = (1000, 5000, 10000)
DATASETS = ("original_h10", "balanced_h10")
PROFILES = ("legacy_effective", "v2")
OUTCOMES = ("success", "collided", "timeout", "other")


def fields(row, names):
    if type(row) is not dict or row.keys() != set(names):
        raise ValueError("Unexpected decision input fields")


def unique_fields(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("Duplicate decision input field")
    return row


def validate(doc):
    fields(doc, ("schema", "cutoff_step", "candidates"))
    if doc["schema"] != SCHEMA or type(doc["cutoff_step"]) is not int or doc["cutoff_step"] != CHECKPOINTS[-1]:
        raise ValueError("Unsupported decision schema or cutoff")
    if type(doc["candidates"]) is not list or len(doc["candidates"]) != 3:
        raise ValueError("Expected the three development candidates")
    ids = set()
    for row in doc["candidates"]:
        fields(row, ("id", "reward_code", "offline", "screening"))
        key = row["id"]
        if type(key) is not str or not re.fullmatch(r"r_[0-9a-f]{32}", key) or key in ids:
            raise ValueError("Invalid or duplicate neutral candidate ID")
        ids.add(key)
        if not isinstance(row["reward_code"], str) or not row["reward_code"].strip():
            raise ValueError("Expected archived reward code")
        fields(row["offline"], DATASETS)
        for dataset in row["offline"].values():
            fields(dataset, PROFILES)
            for profile in dataset.values():
                fields(profile, ("composite", "keep"))
                if (type(profile["keep"]) is not bool or type(profile["composite"]) not in (int, float)
                        or not 0 <= profile["composite"] <= 1):
                    raise ValueError("Invalid archived offline score")
        if type(row["screening"]) is not list or len(row["screening"]) != 2:
            raise ValueError("Expected two learner blocks")
        for block, points in enumerate(row["screening"], 1):
            fields(points, ("block", "checkpoints"))
            if type(points["block"]) is not int or points["block"] != block:
                raise ValueError("Unpaired learner blocks")
            if type(points["checkpoints"]) is not list or len(points["checkpoints"]) != len(CHECKPOINTS):
                raise ValueError("Incomplete probe schedule")
            for step, point in zip(CHECKPOINTS, points["checkpoints"], strict=True):
                fields(point, ("step", "counts", "optimizer_updates"))
                if type(point["step"]) is not int or point["step"] != step:
                    raise ValueError("Unrecognized or post-cutoff checkpoint")
                updates = point["optimizer_updates"]
                if type(updates) is not int or not 0 <= updates <= step:
                    raise ValueError("Invalid observed optimizer count")
                fields(point["counts"], OUTCOMES)
                values = list(point["counts"].values())
                if any(type(n) is not int or n < 0 for n in values) or sum(values) != 30:
                    raise ValueError("Invalid screening denominator")
    return doc


def deny_external_access(event, _args):
    if (event == "open" or event.startswith(("socket.", "subprocess.", "ctypes."))
            or event in {"os.system", "os.exec", "os.spawn", "os.startfile"}):
        raise PermissionError("Decision worker accepts only its pre-opened input stream")


def main():
    if len(sys.argv) != 1:
        raise SystemExit("Supply the decision input document over stdin")
    # This worker runs trusted projection/validation code, never reward source or plugins.
    re.fullmatch(r"r_[0-9a-f]{32}", "")  # Compile before closing the file boundary.
    sys.addaudithook(deny_external_access)
    raw = sys.stdin.buffer.read(1_000_001)
    if len(raw) > 1_000_000:
        raise ValueError("Oversize decision input")
    doc = validate(json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields))
    print(json.dumps(doc, ensure_ascii=True, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
