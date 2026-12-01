"""Lossless compact evidence wire format and isolated compiler for offline use."""

import ast
from copy import deepcopy
from hashlib import sha256
import json
import re
import sys

from . import compiler_v42 as prior
from .decision_inputs import deny_external_access, fields, unique_fields


VERSION = "cardpp.compact_evidence.v1"
ONLINE_STEPS = (1000, 5000, 10000)
CANDIDATE_ID = r"r_[a-f0-9]{32}"
METRIC_KEYS = ("metric", "unit", "direction", "category", "method")
VALUE_KEYS = ("value", "observations", "numerator", "denominator", "missing_reason")
CONTEXT_KEYS = ("panel", "source_sha256", "scenario_count", "episode_count", "observation_count",
                "learner_seed", "last_step", "checkpoint_sha256", "coverage")
WITNESS_VALUE_KEYS = ("matched_return", "event_free_return", "strict_event_free_return",
                      "full_discounted_return", "native_contribution")
WITNESS_CONTEXT_KEYS = ("source_sha256", "scenario", "anchor", "horizon", "common_duration", "native_event_asymmetry",
                        "event_free_common_duration", "strict_event_free_common_duration", "sides")
BRANCH_CONTEXT_KEYS = ("branch", "duration", "native_event_steps", "geometry_overlap_steps", "geometric_goal_steps")
SEMANTIC_KEYS = ("status", "components", "facts", "input_dependencies", "bound", "bound_reason", "source_sha256")
NATIVE_KEYS = {"sim_collision", "success", "terminated", "timeout", "truncated"}


def decode_input(source, order):
    fields(source, ("schema", "view", "cutoff_step", "contract", "limitations", "metric_catalog",
                    "metric_catalog_columns", "metric_row_columns", "packet_columns", "packet_context_catalog",
                    "candidates"))
    if source["schema"] != prior.SCHEMA or (
        source["view"], source["cutoff_step"]
    ) not in [("E2", None), *(("E1", n) for n in ONLINE_STEPS)]:
        raise ValueError("Invalid source view")
    prior.guard_strings(source)
    if (len(order) not in (2, 3) or len(set(order)) != len(order)
            or any(not re.fullmatch(CANDIDATE_ID, x) for x in order)):
        raise ValueError("Expected distinct neutral candidate IDs")
    pool = {c["id"]: c for c in source["candidates"]}
    if len(pool) != len(source["candidates"]) or not set(order) <= pool.keys():
        raise ValueError("Opaque candidate identity mismatch")
    candidates = []
    for cid in order:
        candidate = pool[cid]
        fields(candidate, ("id", "core", "offline", "learning", "witness"))
        core = candidate["core"]
        fields(core, ("reward_source_untrusted", "semantic_summary", "screening"))
        fields(core["semantic_summary"], SEMANTIC_KEYS)
        code = core["reward_source_untrusted"]
        parsed = ast.parse(code)
        if ast.unparse(parsed) != code or any(
            ast.get_docstring(node) is not None for node in ast.walk(parsed)
            if isinstance(node, (ast.Module, ast.FunctionDef))
        ):
            raise ValueError("Unexpected comments/docstrings or noncanonical executable reward")
        for w in candidate["witness"]:
            fields(w, ("source_sha256", "scenario", "anchor", "horizon", "common_duration", "native_event_asymmetry",
                       "event_free_common_duration", "strict_event_free_common_duration", "sides"))
            if len(w["sides"]) != 2:
                raise ValueError("Unexpected witness dimensions")
            for side in w["sides"]:
                fields(side, ("branch", "duration", "native_event_steps", "geometry_overlap_steps",
                              "geometric_goal_steps", *WITNESS_VALUE_KEYS))
                fields(side["native_event_steps"], NATIVE_KEYS)
        lists = {}
        for tier, values in (("offline", candidate["offline"]), ("screening", core["screening"]),
                             ("learning", candidate["learning"])):
            packets = [prior.expand_packet(source, p) for p in (values or [])]
            cutoff = source["cutoff_step"] if tier != "offline" else None
            for packet in packets:
                prior.validate_packet(packet, cutoff)
                if tier == "offline" and packet["learner_seed"] is not None:
                    raise ValueError("Online row in the offline tier")
            if tier != "offline":
                actual = {(p["learner_seed"], p["last_step"]) for p in packets}
                expected = ({(seed, step) for seed in (22000000, 24000000) for step in ONLINE_STEPS if step <= cutoff}
                            if cutoff else set())
                if len(actual) != len(packets) or actual != expected or (cutoff is None) != (values is None):
                    raise ValueError("Invalid cutoff or Micro-RL dependency")
            lists[tier] = packets if values is not None else None
        candidates.append({"id": cid, "source": code, "semantics": core["semantic_summary"],
                           "witness": candidate["witness"], **lists})
    return {"view": source["view"], "cutoff_step": source["cutoff_step"], "contract": source["contract"],
            "limitations": source["limitations"], "candidates": candidates}


def trim(row):
    """Omit only a suffix of null cells; no float rounding or value omission."""
    while row and row[-1] is None:
        row.pop()
    return row


def pack(doc):
    """Pack shared metadata, ragged metric rows, and outcome-blind witness geometry."""
    dictionary = {k: [] for k in ("unit", "direction", "category", "method", "panel", "coverage", "missing_reason")}
    refs, descriptors, witness_contexts, packets = [], [], [], []
    counterfactual_names = {"axis": [], "measure": []}

    def index(values, value):
        if value not in values:
            values.append(value)
        return values.index(value)

    def ref(kind, value):
        if value is None:
            return None
        return index(refs, [kind, value])

    def describe(m):
        name = m["metric"]
        match = re.fullmatch(r"(safety|progress|goal|original_cps)_h([0-9]+)_(.+)", name)
        if match:
            axis, horizon, measure = match.groups()
            name = [index(counterfactual_names["axis"], axis), int(horizon),
                    index(counterfactual_names["measure"], measure)]
        return index(descriptors, [name, *(index(dictionary[k], m[k]) for k in METRIC_KEYS[1:])])

    def compress_packet(packet):
        ctx = dict(packet)
        for k in ("panel", "coverage"):
            ctx[k] = index(dictionary[k], ctx[k])
        for k in ("source_sha256", "checkpoint_sha256"):
            ctx[k] = ref(k, ctx[k])
        metrics = []
        for m in packet["metrics"]:
            values = [m[k] for k in VALUE_KEYS]
            if values[-1] is not None:
                values[-1] = index(dictionary["missing_reason"], values[-1])
            metrics.append(trim([describe(m), *values]))
        return index(packets, [trim([ctx[k] for k in CONTEXT_KEYS]), metrics])

    def witness(w):
        context = deepcopy(w)
        for k in ("source_sha256", "scenario", "anchor"):
            context[k] = ref(k, context[k])
        values = []
        for side in context["sides"]:
            side["branch"] = ref("branch", side["branch"])
            values.append([side.pop(k) for k in WITNESS_VALUE_KEYS])
        context["sides"] = [[s[k] for k in BRANCH_CONTEXT_KEYS] for s in context["sides"]]
        return [index(witness_contexts, [context[k] for k in WITNESS_CONTEXT_KEYS]), values]

    # Canonical dictionaries are independent of presentation order.
    by_id = {}
    for c in sorted(doc["candidates"], key=lambda row: row["id"]):
        sem = deepcopy(c["semantics"])
        sem["source_sha256"] = ref("source_sha256", sem["source_sha256"])
        by_id[c["id"]] = {
            "id": c["id"], "reward_source_untrusted": c["source"], "semantic_summary": sem,
            "witnesses": [witness(w) for w in c["witness"]],
            **{k: [compress_packet(p) for p in c[k]] if c[k] is not None else None
               for k in ("offline", "screening", "learning")},
        }
    state = {
        "schema": VERSION, "view": f"{doc['view']}-Compact-v1", "cutoff_step": doc["cutoff_step"],
        "contract": doc["contract"], "limitations": doc["limitations"],
        "metric_columns": [*METRIC_KEYS], "metric_values": ["metric_index", *VALUE_KEYS],
        "context_columns": CONTEXT_KEYS, "witness_return_columns": WITNESS_VALUE_KEYS,
        "witness_context_columns": WITNESS_CONTEXT_KEYS, "branch_context_columns": BRANCH_CONTEXT_KEYS,
        "counterfactual_names": counterfactual_names,
        "encoding_note": "Zero-based indices. Metric definitions use dictionaries by column. Pad omitted trailing cells with null. "
                         "Packet is [context, metrics]. Witness is [shared context index, returns by branch]. "
                         "Numeric metric names mean [axis index, horizon, measure index]. "
                         "Artifact, scenario, and branch references are opaque to the judge and resolved in the local audit sidecar.",
        "dictionaries": dictionary, "metric_definitions": descriptors,
        "contexts": packets, "witness_contexts": witness_contexts,
        "candidates": [by_id[c["id"]] for c in doc["candidates"]],
    }
    return state, refs


def unpack(state, refs):
    """Local losslessness check. The audit sidecar is never part of a provider request."""
    d = state["dictionaries"]

    def real(kind, i):
        if i is None:
            return None
        key, value = refs[i]
        if key != kind:
            raise ValueError("Provenance reference type mismatch")
        return value

    def padded(row, n):
        return [*row, *([None] * (n - len(row)))]

    def packet(i):
        ctx, data = state["contexts"][i]
        r = dict(zip(CONTEXT_KEYS, padded(ctx, len(CONTEXT_KEYS)), strict=True))
        for k in ("panel", "coverage"):
            r[k] = d[k][r[k]]
        for k in ("source_sha256", "checkpoint_sha256"):
            r[k] = real(k, r[k])
        metrics = []
        for line in data:
            definition = state["metric_definitions"][line[0]]
            name = definition[0]
            if isinstance(name, list):
                axis, horizon, measure = name
                names = state["counterfactual_names"]
                name = f"{names['axis'][axis]}_h{horizon}_{names['measure'][measure]}"
            entry = {"metric": name, **{k: d[k][i] for k, i in zip(METRIC_KEYS[1:], definition[1:], strict=True)},
                     **dict(zip(VALUE_KEYS, padded(line[1:], len(VALUE_KEYS)), strict=True))}
            if entry["missing_reason"] is not None:
                entry["missing_reason"] = d["missing_reason"][entry["missing_reason"]]
            metrics.append(entry)
        return {**r, "metrics": metrics}

    candidates = []
    for c in state["candidates"]:
        sem = deepcopy(c["semantic_summary"])
        sem["source_sha256"] = real("source_sha256", sem["source_sha256"])
        ws = []
        for index, returns in c["witnesses"]:
            w = deepcopy(dict(zip(WITNESS_CONTEXT_KEYS, state["witness_contexts"][index], strict=True)))
            w["sides"] = [dict(zip(BRANCH_CONTEXT_KEYS, side, strict=True)) for side in w["sides"]]
            for k in ("source_sha256", "scenario", "anchor"):
                w[k] = real(k, w[k])
            for side, values in zip(w["sides"], returns, strict=True):
                side["branch"] = real("branch", side["branch"])
                side.update(zip(WITNESS_VALUE_KEYS, values, strict=True))
            ws.append(w)
        candidates.append({"id": c["id"], "source": c["reward_source_untrusted"], "semantics": sem, "witness": ws,
                           **{k: [packet(i) for i in c[k]] if c[k] is not None else None
                              for k in ("offline", "screening", "learning")}})
    return {"view": state["view"][:2], "cutoff_step": state["cutoff_step"], "contract": state["contract"],
            "limitations": state["limitations"], "candidates": candidates}


def projection(source, order):
    original = decode_input(source, order)
    state, refs = pack(original)
    if prior.wire(unpack(state, refs)) != prior.wire(original):
        raise ValueError("Projection failed lossless retention check")
    return {"state": state, "audit_sidecar": refs, "decoded_sha256": sha256(prior.wire(original)).hexdigest()}


def main():
    if len(sys.argv) != 1:
        raise SystemExit("Supply compact evidence via stdin only")
    re.fullmatch(CANDIDATE_ID, "")
    ast.unparse(ast.parse("x=0"))
    sys.addaudithook(deny_external_access)
    data = sys.stdin.buffer.read(1_000_001)
    if len(data) > 1_000_000:
        raise ValueError("Offline projection input too large")
    payload = json.loads(data, object_pairs_hook=unique_fields)
    fields(payload, ("view", "orders"))
    sys.stdout.buffer.write(prior.wire([projection(payload["view"], order) for order in payload["orders"]]))


if __name__ == "__main__":
    main()
