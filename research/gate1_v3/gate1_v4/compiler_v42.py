"""Stdin-only compiler of typed, cutoff-specific V4.2 evidence documents."""

import ast
from hashlib import sha256
import json
from math import isfinite
import re
import sys

from .decision_inputs import deny_external_access, fields, unique_fields


CUTOFFS = (1000, 5000, 10000)
SCHEMA = "cardpp.evidence.v4.2.v1"
BYTE_LIMIT = 30000
PROBE_PANEL = "development_screening_h10"
UNSAFE = re.compile(
    r"endpoint|comparative_results|gate.?3|fallback|legacy_effective|v2_composite|(?:\b50k|\b650k)|"
    r"^keep$|\.json\b|\.npz\b|\.pkl\b|[A-Za-z]:[\\/]", re.I,
)
OFFLINE_PANELS = {"crowdnav_h10_v1", "crowdnav_ds_h10_balanced", "development_branches_step7"}
OFFLINE_METHODS = {"archive_reduction", "archived_scenario_anchor_macro", "archived_reward_signal",
                   "factual_outcome_count", "frozen_factual_metric"}


def wire(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value):
    return sha256(wire(value)).hexdigest()


def metric(name, value, unit, direction="descriptive", *, n=None, numerator=None, denominator=None, reason=None,
           category="derived_statistic", method="archive_reduction"):
    return {"metric": name, "value": value, "unit": unit, "direction": direction,
            "observations": n, "numerator": numerator, "denominator": denominator,
            "category": "missing_information" if value is None else category,
            "missing_reason": (reason or "UNAVAILABLE_IN_ARCHIVE") if value is None else None, "method": method}


def packet(panel, source, metrics, *, scenarios=None, episodes=None, seed=None, step=None, observations=None,
           checkpoint=None, coverage="fixed_development_observations"):
    return {"panel": panel, "source_sha256": source, "scenario_count": scenarios, "episode_count": episodes,
            "observation_count": observations, "learner_seed": seed, "last_step": step, "checkpoint_sha256": checkpoint,
            "coverage": coverage, "metrics": metrics}


def guard_strings(value):
    if isinstance(value, dict):
        for key, entry in value.items():
            if UNSAFE.search(key):
                raise ValueError(f"Forbidden evidence field: {key}")
            guard_strings(entry)
    elif isinstance(value, list):
        for item in value:
            guard_strings(item)
    elif isinstance(value, str) and UNSAFE.search(value):
        raise ValueError("Forbidden provenance or outcome-bearing description")
    elif isinstance(value, float) and not isfinite(value):
        raise ValueError("Nonfinite evidence value")


def validate_packet(item, cutoff):
    fields(item, ("panel", "source_sha256", "scenario_count", "episode_count", "observation_count",
                  "learner_seed", "last_step", "checkpoint_sha256", "coverage", "metrics"))
    online = item["learner_seed"] is not None
    hashes = [item["source_sha256"], *([item["checkpoint_sha256"]] if online else [])]
    if not all(isinstance(h, str) and re.fullmatch(r"[a-f0-9]{64}", h) for h in hashes):
        raise ValueError("Invalid provenance hash")
    if online:
        if (cutoff is None or item["last_step"] not in CUTOFFS or item["last_step"] > cutoff
                or item["learner_seed"] not in (22000000, 24000000) or item["panel"] != PROBE_PANEL):
            raise ValueError("Future or unbound online evidence")
    elif item["last_step"] is not None or item["checkpoint_sha256"] is not None or item["panel"] not in OFFLINE_PANELS:
        raise ValueError("Online dependency in offline tier")
    for row in item["metrics"]:
        fields(row, ("metric", "value", "unit", "direction", "observations", "numerator", "denominator",
                     "category", "missing_reason", "method"))
        if (row["value"] is None) != bool(row["missing_reason"]) or (row["value"] is None) != (
                row["category"] == "missing_information"):
            raise ValueError("Missingness must be explicit")
        if row["value"] is not None and type(row["value"]) not in (int, float):
            raise ValueError("Expected scalar numeric metric")
        if row["denominator"] == 0 and row["value"] is not None:
            raise ValueError("Zero denominator")
        if not online and (row["method"] not in OFFLINE_METHODS or not re.fullmatch(
            r"(?:episodes_[a-z]+|episode_return_[a-z]+_(?:median|q05|q95)|"
            r"success/(?:collided|timeout)|timeout/collided|progress_auc|offline_rank|tpe_v1_rate|"
            r"effective_support|nonzero|reward_p99_abs|(?:safety|progress|goal|original_cps)_h[0-9]+_"
            r"(?:agreement|directional_comparisons|label_ties|label_abstentions|native_event_asymmetry))", row["metric"],
        )):
            raise ValueError("Metric dependency is not admitted for an offline projection")


def restrict_input(doc, cutoff):
    """Provide each compiler process only the evidence available to its view."""
    def through(packets):
        return [] if cutoff is None else [p for p in packets if p["last_step"] <= cutoff]

    return {**doc, "candidates": [
        {**c, "core": {**c["core"], "screening": through(c["core"]["screening"])},
         "learning": through(c["learning"])} for c in doc["candidates"]
    ]}


def compile_view(doc, view, cutoff):
    fields(doc, ("candidates", "contract", "limitations"))
    if (view, cutoff) not in [("E2", None), *(("E1", stop) for stop in CUTOFFS)]:
        raise ValueError("Unknown evidence view or cutoff")
    guard_strings(doc)
    output = []
    for candidate in doc["candidates"]:
        fields(candidate, ("id", "core", "offline", "learning", "witness"))
        if not re.fullmatch(r"r_[a-f0-9]{32}", candidate["id"]):
            raise ValueError("Expected neutral candidate ID")
        core = candidate["core"]
        fields(core, ("reward_source_untrusted", "semantic_summary", "screening"))
        fields(core["semantic_summary"], ("status", "components", "facts", "input_dependencies", "bound", "bound_reason",
                                          "source_sha256"))
        source = core["reward_source_untrusted"]
        tree = ast.parse(source)
        if any(ast.get_docstring(node) is not None for node in ast.walk(tree) if isinstance(node, (ast.Module, ast.FunctionDef))) or ast.unparse(tree) != source:
            raise ValueError("Projected source must be canonical AST text without comments or docstrings")
        for item in candidate["offline"]:
            validate_packet(item, None)
        for witness in candidate["witness"]:
            fields(witness, ("source_sha256", "scenario", "anchor", "horizon", "common_duration", "native_event_asymmetry",
                             "event_free_common_duration", "strict_event_free_common_duration", "sides"))
            for side in witness["sides"]:
                fields(side, ("branch", "duration", "native_event_steps", "geometry_overlap_steps",
                              "geometric_goal_steps", "matched_return", "event_free_return", "strict_event_free_return",
                              "full_discounted_return", "native_contribution"))
        keep = {}
        for key, packets in (("screening", core["screening"]), ("learning", candidate["learning"])):
            keys = {(p["learner_seed"], p["last_step"]) for p in packets}
            expected = {(seed, step) for seed in (22000000, 24000000) for step in CUTOFFS
                        if cutoff is not None and step <= cutoff}
            if len(keys) != len(packets) or keys != expected:
                raise ValueError("Unpaired source checkpoint coverage")
            for item in packets:
                validate_packet(item, cutoff)
            keep[key] = None if view == "E2" else packets
        output.append({**candidate, "core": {**core, "screening": keep["screening"]}, "learning": keep["learning"]})
    if len({c["id"] for c in output}) != len(output):
        raise ValueError("Duplicate candidate ID")
    packets = [packet for c in output for packet in
               [*c["offline"], *(c["core"]["screening"] or []), *(c["learning"] or [])]]
    catalog = sorted({(m["metric"], m["unit"], m["direction"], m["category"], m["method"])
                      for p in packets for m in p["metrics"]})
    indexes = {value: i for i, value in enumerate(catalog)}
    packet_columns = ["panel", "source_sha256", "scenario_count", "episode_count", "observation_count",
                      "learner_seed", "last_step", "checkpoint_sha256", "coverage", "metrics"]
    context_columns = ("panel", "source_sha256", "checkpoint_sha256", "coverage")
    contexts = {key: sorted({p[key] for p in packets if p[key] is not None}) for key in context_columns}
    context_indexes = {key: {value: i for i, value in enumerate(entries)} for key, entries in contexts.items()}

    def compact_packet(p):
        metrics = [[indexes[m["metric"], m["unit"], m["direction"], m["category"], m["method"]],
                    m["value"], m["observations"], m["numerator"], m["denominator"], m["missing_reason"]]
                   for m in p["metrics"]]
        return [metrics if k == "metrics" else context_indexes[k].get(p[k]) if k in contexts else p[k]
                for k in packet_columns]

    for candidate in output:
        for owner, key in ((candidate, "offline"), (candidate["core"], "screening"), (candidate, "learning")):
            if owner[key] is not None:
                owner[key] = [compact_packet(p) for p in owner[key]]
    return {"schema": SCHEMA, "view": view, "cutoff_step": cutoff, "contract": doc["contract"],
            "limitations": doc["limitations"], "metric_catalog": catalog,
            "packet_columns": packet_columns, "packet_context_catalog": contexts,
            "metric_catalog_columns": ["metric", "unit", "direction", "category", "method"],
            "metric_row_columns": ["catalog_index", "value", "observations", "numerator", "denominator", "missing_reason"],
            "candidates": sorted(output, key=lambda x: x["id"])}


def expand_packet(view, packet):
    row = dict(zip(view["packet_columns"], packet, strict=True))
    for key, entries in view["packet_context_catalog"].items():
        if row[key] is not None:
            row[key] = entries[row[key]]
    row["metrics"] = [{**dict(zip(view["metric_catalog_columns"], view["metric_catalog"][m[0]], strict=True)),
                       **dict(zip(view["metric_row_columns"][1:], m[1:], strict=True))} for m in row["metrics"]]
    return row


def size_report(value, limit=BYTE_LIMIT):
    def walk(entry):
        if isinstance(entry, dict):
            return len(entry) + sum(walk(v) for v in entry.values())
        if isinstance(entry, list):
            return sum(walk(v) for v in entry)
        return 0

    n = len(wire(value))
    return {"utf8_bytes": n, "fields": walk(value), "local_limit_bytes": limit,
            "status": "over_budget" if n > limit else "within_local_budget",
            "token_estimate": None, "token_status": "provider_compatible_tokenizer_unverified"}


def main():
    if len(sys.argv) != 1:
        raise SystemExit("Supply evidence only on stdin")
    # Initialize codecs and imports before closing input capabilities.
    ast.unparse(ast.parse("x = 0"))
    re.fullmatch(r"[a-f0-9]{64}", "")
    re.fullmatch(r"r_[a-f0-9]{32}", "")
    sys.addaudithook(deny_external_access)
    raw = sys.stdin.buffer.read(4_000_001)
    if len(raw) > 4_000_000:
        raise ValueError("Oversize compiler input")
    envelope = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)
    fields(envelope, ("evidence", "view", "cutoff"))
    sys.stdout.buffer.write(wire(compile_view(envelope["evidence"], envelope["view"], envelope["cutoff"])))


if __name__ == "__main__":
    main()
