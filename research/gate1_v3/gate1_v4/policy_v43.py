"""Stdin-only replay worker. Its visible monitoring evidence is acquired on demand."""

import json
import sys

from .decision_inputs import deny_external_access, fields, unique_fields


PROTOCOL = "cardpp.multifidelity.v4.3.v1"
LADDER = (50000, 150000, 300000, 500000, 650000)


def emit(action, **data):
    print(json.dumps({"action": action, **data}, sort_keys=True, allow_nan=False), flush=True)


def read_message():
    line = sys.stdin.readline(30001)
    if not line or len(line) > 30000:
        raise ValueError("Invalid acquisition message")
    return json.loads(line, object_pairs_hook=unique_fields)


def monitor_order(rows):
    return sorted(rows, key=lambda k: (-rows[k]["success"], rows[k]["collision"], k))


def projected_training(cutoff):
    return 60000 + 3 * (cutoff - 10000) + (650000 - cutoff)


def execute(initial, exchange):
    fields(initial, ("schema", "method", "ids", "reference", "cutoff", "budget", "cap_pp"))
    if initial["schema"] != PROTOCOL or initial["cap_pp"] != 10:
        raise ValueError("Unknown frozen acquisition protocol")
    method, ids = initial["method"], sorted(initial["ids"])
    cutoff, max_training = initial["cutoff"], initial["budget"]
    reference = initial["reference"]
    if len(set(ids)) != len(ids) or not set(reference) <= set(ids):
        raise ValueError("Invalid candidate universe")
    if not ids:
        emit("NO_ELIGIBLE_CANDIDATE", retained=[], nomination=None)
        return
    step = 10000
    training = len(ids) * 2 * step
    if method == "P1":
        emit("NOMINATE", retained=None, nomination=None, uniform_support=ids)
        return
    if method in {"P2", "P4"} or method == "P6" and cutoff == step:
        winner = reference[0]
        emit("NOMINATE", retained=[winner], nomination=winner)
        return
    if method.startswith("P3"):
        if not reference:
            emit("NO_ELIGIBLE_CANDIDATE", retained=[], nomination=None)
        else:
            emit("NOMINATE", retained=reference, nomination=reference[0])
        return
    if method == "P5":
        ids = sorted(reference)
        if not ids:
            emit("NO_ELIGIBLE_CANDIDATE", retained=[], nomination=None)
            return
    emit("RETAIN", retained=ids)
    for next_step in LADDER:
        requested = training + (next_step - step) * len(ids)
        if requested > max_training:
            emit("BUDGET_EXHAUSTED", retained=ids, nomination=None, next_unaffordable=next_step)
            return
        reply = exchange(next_step, ids)
        fields(reply, ("step", "rows", "available"))
        if reply["step"] != next_step:
            raise ValueError("Unexpected checkpoint response")
        if reply["available"] is not True:
            emit("ABSTAIN", retained=ids, nomination=None, reason="checkpoint_unavailable")
            return
        if set(reply["rows"]) != set(ids):
            raise ValueError("Candidate substitution in checkpoint response")
        for value in reply["rows"].values():
            fields(value, ("success", "collision"))
            if not all(type(v) is int and 0 <= v <= 100 for v in value.values()):
                raise ValueError("Invalid monitoring counts")
        step, training = next_step, requested
        if method == "P6" and step == cutoff:
            winner = monitor_order(reply["rows"])[0]
            emit("NOMINATE", retained=[winner], nomination=winner)
            return
        if method == "P5":
            # Conservative monitoring override. Unique feasible candidate must also beat
            # every other candidate's observed success strictly. This is a fixed panel rule.
            rows = reply["rows"]
            feasible = [k for k in ids if rows[k]["collision"] <= initial["cap_pp"] and rows[k]["success"] > 0]
            if len(feasible) == 1 and all(rows[feasible[0]]["success"] > rows[k]["success"] for k in ids if k != feasible[0]):
                winner = feasible[0]
                emit("NOMINATE", retained=[winner], nomination=winner)
                return
    emit("RETAIN" if method == "P0" else "ABSTAIN", retained=ids, nomination=None, complete=True)


def main():
    if len(sys.argv) != 1:
        raise SystemExit("Replay worker accepts only stdin")
    sys.addaudithook(deny_external_access)

    def exchange(step, ids):
        emit("REQUEST_NEXT_STAGE", step=step, ids=ids)
        return read_message()

    execute(read_message(), exchange)


if __name__ == "__main__":
    main()
