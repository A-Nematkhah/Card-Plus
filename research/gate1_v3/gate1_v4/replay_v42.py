"""Reproduce the admitted development evidence and build isolated V4.2 projections."""

import argparse
from collections import Counter, defaultdict
import ctypes
from hashlib import sha256
import json
from math import isclose
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from card_plus.dataset.anti_hack_probes import run_anti_hack_probes
from card_plus.dataset.gate import DatasetGateThresholds
from card_plus.dataset.provenance import file_sha256
from card_plus.dataset.rescore import load_reward_fn_from_code
from card_plus.dataset.scenario_isolation import canonical_digest
from card_plus.dataset.training_transitions import iter_shards
from card_plus.io_utils import json_safe
from research.gate1_v3.experimental_gate import Gate
from research.gate1_v3.jev_hybrid.clef import estimate
from research.gate1_v3.jev_hybrid.pipeline import candidate_path
from research.gate1_v3.learnability_step8 import signals
from research.gate1_v3.offline_benchmark.cps_scoring import predictions_summary, score_reward
from research.gate1_v3.offline_benchmark.registry import read, write
from research.gate1_v3.phase0_audit import score_view

from . import compiler_v42 as compiler, counterfactual_v42 as cf, replay, replay_v41, semantics_v42 as semantics
from .archive import RESEARCH, RUN, check, frozen_protocols


HERE = Path(__file__).resolve().parent
CONFIG = HERE / "reports/v4_2/configuration.json"
V41 = RESEARCH / "gate1_v4/reports/v4_1"
V41_HASH = "ccde4105ccdeed2503c9d4bff6d6d5e60baa3fbcab51fe340c5eea566d4f87f9"
BLOCKED = {"evaluation_labels.json", "comparative_results.v1.json", "scoring_replay.json", "v3_vs_v4_comparison.csv",
           "baseline_replay.csv", "endpoint.csv", "endpoint_cases.csv", "paired_endpoint.csv"}
CONTRACT = {
    "task": "stock CrowdNav H10 flat observation, CPU SAC, holonomic",
    "observations": 116, "actions": 2, "step_seconds": 0.25,
    "world_axes": "Robot position, robot velocity and goal position use world axes. Use goal minus robot for bearing.",
    "human_fields": "Human position and velocity offsets use world axes. Absent slots are zero; missing clearances use 15 m.",
    "geometry": "Signed clearance is center distance minus both radii. Post-step overlap differs from pre-step native events.",
    "native_priority": "Timeout, native collision, strict goal-radius arrival, discomfort, progress.",
    "numerics": "Observation and normalized action originate as float32. Restricted evaluation uses float64; SAC stores float32.",
}
LIMITATIONS = [
    "Two paired learner seeds share a development screening panel. Short learning is immature evidence.",
    "Human policies do not react to robot changes in this configuration. Branches share anchors and scenarios.",
    "Loss and Q magnitudes depend on the reward scale and are descriptive.",
    "Fixed behavior evidence does not establish how a different reward changes learned behavior.",
]


def block_label_files(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        name = Path(args[0].decode() if isinstance(args[0], bytes) else args[0]).name.lower()
        if name in BLOCKED:
            raise PermissionError("Evaluation labels are inaccessible to the evidence collector")


def prior_fingerprints(folder, expected):
    manifest = folder / "manifest.sha256"
    check(file_sha256(manifest) == expected, "Acceptance manifest changed")
    checked, excluded = 0, []
    for row in manifest.read_text(encoding="ascii").splitlines():
        sha, name = row.split("  ", 1)
        path = Path(name)
        if path.name.lower() in BLOCKED:
            excluded.append(path.name)
            continue
        check(file_sha256(path) == sha, f"Accepted artifact changed: {name}")
        checked += 1
    return {"manifest_sha256": expected, "files_verified": checked, "excluded_label_products": excluded}


def digest_file_bytes(data):
    return sha256(data).hexdigest()


def metric(name, value, unit="reward_unit", direction="descriptive", **kwargs):
    return compiler.metric(name, value, unit, direction, **kwargs)


def auxiliary_roundoff(recomputed, frozen):
    """Keep archived ancillary values byte-exact and report reduction roundoff."""
    differences = []

    def compare(a, b, path):
        if type(a) is dict and type(b) is dict and a.keys() == b.keys():
            for k in sorted(a):
                compare(a[k], b[k], f"{path}.{k}")
        elif type(a) is list and type(b) is list and len(a) == len(b):
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                compare(x, y, f"{path}.{i}")
        elif a != b:
            check(type(a) is float and type(b) is float
                  and isclose(a, b, rel_tol=semantics.REL_TOL, abs_tol=0), f"Ancillary metric drift at {path}")
            differences.append({"field": path.removeprefix("."), "archived": b, "recomputed": a, "difference": a - b})

    compare(json_safe(recomputed), frozen, "")
    return differences


def per_checkpoint(payload):
    core, learning = [], []
    rosters = set()
    for trial in payload["micro_rl"]:
        seed = trial["learner_seed"]
        for point in trial["checkpoints"]:
            step = point["steps"]
            check(step in compiler.CUTOFFS and point["panel"] == "development_screening", "Non-probe evidence")
            cases = point["cases"]
            roster = [(x["effective_seed"], x["observation_sha256"]) for x in cases]
            rosters.add(canonical_digest(roster))
            n = len(roster)
            check(n == len(set(roster)) == 30, "Unpaired development case count")
            check(all(point["outcomes"][k]["count"] == sum(x["outcome"] == k for x in cases)
                      for k in ("success", "collided", "timeout")), "Case count drift")
            ctx = {"scenarios": n, "episodes": n, "seed": seed, "step": step, "checkpoint": point["checkpoint_sha256"]}
            identity = compiler.digest({"seed": seed, "point": point})
            observed = [metric(name, point["outcomes"][name]["count"], "episodes", direction, n=n,
                               numerator=point["outcomes"][name]["count"], denominator=n,
                               category="direct_observation", method="recorded_case_count")
                        for name, direction in (("success", "higher"), ("collided", "lower"), ("timeout", "lower"))]
            for name, group, unit, direction in (
                ("normalized_progress", "task", "fraction", "higher"), ("stall_fraction", "task", "fraction", "lower"),
                ("minimum_clearance", "safety", "m", "higher"), ("discomfort_seconds", "safety", "s", "lower"),
            ):
                stats = point[group][name]
                observed.append(metric(name, stats["mean"], unit, direction, n=stats["n"], method="mean_over_screening_cases"))
            core.append(compiler.packet(compiler.PROBE_PANEL, identity, observed, **ctx,
                                        observations=point["simulator_transitions"], coverage="shared_fixed_development_panel"))
            r, o = point["replay"], point["optimization"]
            measures = [metric("optimizer_updates", point["gradient_updates"], "updates", category="direct_observation")]
            for name, unit in (("buffer_rows", "transitions"), ("distinct_scenarios", "scenarios"),
                               ("distinct_episodes", "episodes"), ("terminal_events", "events")):
                measures.append(metric(name, r.get(name), unit, category="direct_observation"))
            for name in ("actor_loss", "critic_loss", "ent_coef", "ent_coef_loss", "actor_gradient_l2_last_update",
                         "critic_gradient_l2_last_update"):
                measures.append(metric(name, o.get(name), "optimizer_native_unit", method="archived_last_update"))
            measures.append(metric("finite_observed", {"finite_observed": 1, "nonfinite_observed": 0}.get(o.get("numerical_status")),
                                   "indicator", category="direct_observation"))
            for name in ("q_values_fixed_replay_sample", "td_targets_fixed_replay_sample"):
                d = o.get(name) or {}
                measures.append(metric(name + "_median", (d.get("quantiles_05_50_95") or [None] * 3)[1], n=d.get("n"),
                                       method="fixed_replay_sample"))
            dist = r["reward_signal"]["presented_to_sac"]
            measures.extend(metric("sac_reward_" + label, value, n=dist["n"], method="archive_distribution")
                            for label, value in zip(("q05", "median", "q95"), dist["quantiles_05_50_95"], strict=True))
            density = r["reward_signal"]["nonterminal_nonzero"]
            measures.append(metric("nonterminal_reward_nonzero_fraction", density["mean"], "fraction",
                                   n=density["n"], denominator=density["n"], method="archive_distribution"))
            learning.append(compiler.packet(compiler.PROBE_PANEL, identity, measures, **ctx, observations=r["buffer_rows"],
                                            coverage="archived_prefix_only"))
    check(len(rosters) == 1, "Screening scenarios differ by checkpoint or seed")
    return core, learning, next(iter(rosters))


def factual(gate, source, archived, identity):
    contexts, table, reports = [], [], {}
    probe = run_anti_hack_probes(load_reward_fn_from_code(source))
    check(json_safe({"reasons": probe.reasons, "metrics": probe.metrics}) == archived["probes"], "Archived probe drift")
    for root, (arrays, groups, digest, episodes, paths, reference) in gate.trajectories.items():
        sample = semantics.ObservationAudit(source)
        returns, by_outcome = [], defaultdict(list)
        raw = {"compile_error": None, "branches": {}}
        for path, e in zip(paths, episodes, strict=True):
            key = path.relative_to(root).as_posix()
            vals, _ = sample.observe(arrays[key], key)
            raw["branches"][key] = {"values": vals, "errors": []}
            value = float(np.sum(vals))
            returns.append(value)
            by_outcome[e.labels.outcome].append(value)
        r = score_view(list(range(len(episodes))), episodes, returns, probe, reference, DatasetGateThresholds())
        check(json_safe(r) == archived["trajectory"][root.name], "Original offline metric mismatch")
        n = len(episodes)
        summaries = [metric("episodes_" + k, len(v), "episodes", n=n, numerator=len(v), denominator=n,
                            category="direct_observation", method="factual_outcome_count") for k, v in sorted(by_outcome.items())]
        for k, v in sorted(by_outcome.items()):
            dist = semantics.quantiles(v)
            summaries.extend(metric(f"episode_return_{k}_{label}", dist[label], n=len(v)) for label in ("median", "q05", "q95"))
        summaries.extend(metric(k, v, "fraction", method="frozen_factual_metric") for k, v in sorted(r["pairs"].items()))
        signal = signals.reward_statistics(raw, arrays, groups, gate.spec)["pooled"]
        original_signal = archived["research_signals"][root.name]
        roundoff = auxiliary_roundoff(signal, original_signal)
        for k, unit in (("effective_support", "fraction"), ("nonzero", "fraction"), ("reward_p99_abs", "reward_unit")):
            summaries.append(metric(k, original_signal[k], unit, n=original_signal["rows"], method="archived_reward_signal"))
        contexts.append(compiler.packet(root.name, digest, summaries, scenarios=len(set(groups.values())),
                                        episodes=n, observations=sample.rows))
        observed = sample.summary()
        table.extend({"candidate": identity, "source": root.name, **row} for row in observed.pop("statistics"))
        reports[root.name] = {"archived_metric_parity": True, "ancillary_reduction_roundoff": roundoff, **observed}
    return contexts, table, reports


def probe_prefix(candidate, source, seed):
    root = candidate / f"seed_{seed}" / "transitions"
    audit = semantics.ObservationAudit(source)
    stats = Counter()
    for batch in iter_shards(root):
        count = min(len(batch["action"]), 10000 - audit.rows)
        part = {k: a[:count] for k, a in batch.items()}
        vals, components = audit.observe(part, f"seed_{seed}_step_{audit.rows}", recorded=True)
        del vals
        stats["native_collision"] += int(np.count_nonzero(part["sim_collision"]))
        stats["post_overlap"] += int(np.count_nonzero(part["geometric_overlap"]))
        stats["collision_overlap_disagreement"] += int(np.count_nonzero(part["sim_collision"] != part["geometric_overlap"]))
        for post, fields in zip(part["next_obs"], components, strict=True):
            if fields and fields.get("velocity") not in (0, None):
                position, velocity, goal = post[:2], post[2:4], post[4:6]
                relative = goal - position
                corrected = float(np.dot(velocity, relative) / (np.linalg.norm(relative) + 1e-6) * .1)
                stats["B_velocity_supported_rows"] += 1
                stats["B_velocity_sign_disagreement"] += int(np.sign(corrected) != np.sign(fields["velocity"]))
        if audit.rows == 10000:
            break
    check(audit.rows == 10000, "Incomplete recorded 10k prefix")
    return audit.summary(), dict(stats)


def counterfactual(gate, source, archived, archived_signals, identity, cfg):
    # Original CPS projections use the exact legacy scorer and complete original inputs.
    roundoff = {}
    for name in ("step5", "step7"):
        a, groups, _, labels = gate.branches[name]
        raw = gate.rewards(source, a)
        check(json_safe(gate.counterfactual(name, raw)) == archived[name], f"Original {name} metric mismatch")
        observed = {"signal": signals.reward_statistics(raw, a, groups, gate.spec)["pooled"],
                    "action": signals.discrimination(raw, signals.matched_examples(labels, a, gate.spec), gate.spec)}
        roundoff[name] = auxiliary_roundoff(observed, archived_signals[name])
        if name == "step7":
            raw7 = raw
        else:
            raw5 = raw
    arrays, _, digest, pairs = gate.branches["step7"]
    rules = gate.step7_config
    sample = semantics.ObservationAudit(source)
    result = {k: sample.observe(v, k) for k, v in arrays.items()}
    events = {(p["left"], p["right"], p["window"]):
              cf.event_audit(p, arrays, result, rules["gamma"], rules["reward_tie_tolerance"]) for p in pairs}
    coverage = cf.sensitivity(raw7, pairs, rules, events)
    key = tuple(cfg["required_witness"])
    witness = events[key]
    original_rows = cf.score_pairs(raw7, [p for p in pairs if (p["left"], p["right"], p["window"]) == key], rules, "safety")
    original, primary, variants = original_rows[0]
    witness["original_safety"] = {"label": original["label"]["safety"], "comparison": primary, "sensitivity": variants}
    check(witness["native_event_asymmetry"] and witness["common_duration"] == 15
          and sorted(x["duration_at_horizon"] for x in witness["sides"]) == [15, 16], "Required timing witness changed")
    # Choose the registered timing case and the lowest archive identity at each other horizon.
    keys = [key] + [min(ids) for h in rules["windows"] if h != key[2] and
                   (ids := [k for k in events if k[2] == h])]
    manifests = []
    for k in keys:
        e = events[k]
        manifests.append({"source_sha256": digest, **{k: e[k] for k in ("scenario", "anchor", "horizon", "common_duration",
                                                                      "native_event_asymmetry", "event_free_common_duration",
                                                                      "strict_event_free_common_duration")},
                          "sides": [{"branch": s["branch"], "duration": s["full_observed_duration"],
                                     "native_event_steps": {k: v for k, v in s["events_at_full_duration"].items()
                                                            if k != "geometric_overlap"},
                                     "geometry_overlap_steps": s["events_at_full_duration"]["geometric_overlap"],
                                     "geometric_goal_steps": s["geometric_goal_steps"],
                                     "matched_return": s["matched_return"], "event_free_return": s["event_free_return"],
                                     "strict_event_free_return": s["strict_event_free_return"],
                                     "full_discounted_return": s["discounted_full_return"],
                                     "native_contribution": s["discounted_native_terminal_contribution"]} for s in e["sides"]]})
    packets = []
    for summary in coverage:
        supplied = summary["directional_comparisons"]
        prefix = f"{summary['axis']}_h{summary['horizon']}_"
        m = [metric(prefix + "agreement", summary["agreement"], "fraction", n=supplied,
                    method="archived_scenario_anchor_macro")]
        m += [metric(prefix + k, summary[k], "comparisons", category="direct_observation")
              for k in ("directional_comparisons", "label_ties", "label_abstentions", "native_event_asymmetry")]
        packets.append(compiler.packet("development_branches_step7", digest, m,
                                       scenarios=summary["scenarios"], observations=summary["unique_branch_pairs"],
                                       coverage="dependent_shared_anchors"))
    arrays5, _, _, _ = gate.branches["step5"]
    rules5 = gate.step5_config
    epsilon5 = rules5["reward_tie_abs_tolerance"]
    _, pairs5, _ = score_reward(raw5, gate.step5_rows, gate.step5_labels, rules5)
    inspect5 = semantics.ObservationAudit(source)
    rewards5 = {k: inspect5.observe(v, k) for k, v in arrays5.items()}
    events5 = {}
    for pair in gate.step5_labels:
        window = pair["horizon"]
        actual = [min(window, len(arrays5[pair[k]]["action"])) for k in ("left", "right")]
        row = {**pair, "durations": actual, "common_duration": min(actual), "window": window}
        key5 = (row["left"], row["right"], window)
        events5[key5] = cf.event_audit(row, arrays5, rewards5, rules5["gamma"], epsilon5)
        events5[key5]["original_step5_label"] = pair["preference"]
    tables = {"step5": events5, "step7": events}
    event_table = [{"candidate": identity, "panel": panel, **v} for panel, source_events in tables.items()
                   for v in source_events.values()]
    # Original Step 5 CPS support uses the archived rule. New estimands are descriptive.
    step5_support = []
    for horizon in sorted({p["horizon"] for p in gate.step5_labels}):
        labels = [p for p in pairs5 if p["horizon"] == horizon]
        scenarios = sorted({p["scenario"] for p in labels})
        for axis, field in (("original_cps", "preference"), ("safety", "safety"), ("progress", "progress")):
            counts = Counter(p[field] for p in labels)
            step5_support.append({"axis": axis, "horizon": horizon,
                                  "directional_comparisons": counts["preferred"] + counts["dispreferred"],
                                  "unique_branch_pairs": len({frozenset((p["left"], p["right"])) for p in labels}),
                                  "anchors": len({p["anchor"] for p in labels}), "scenarios": len(scenarios),
                                  "label_ties": counts["tie"], "label_abstentions": counts["uncertain"],
                                  "native_event_asymmetry": sum(row["native_event_asymmetry"] for row in events5.values()
                                                                if row["horizon"] == horizon),
                                  "agreement": predictions_summary(labels, "discounted", field)["agreement"]["value"],
                                  "leave_one_scenario_out": {s: predictions_summary(
                                      [p for p in labels if p["scenario"] != s], "discounted", field)["agreement"]["value"]
                                      for s in scenarios}})
    sensitivity_table = [{"candidate": identity, "panel": "step5", **v} for v in
                         [*step5_support, *cf.diagnostic_axes(events5, epsilon5)]]
    sensitivity_table += [{"candidate": identity, "panel": "step7", **v} for v in
                          [*coverage, *cf.diagnostic_axes(events, rules["reward_tie_tolerance"])]]
    return packets, manifests, witness, event_table, sensitivity_table, {
        "step5": {**inspect5.summary(), "ancillary_reduction_roundoff": roundoff["step5"]},
        "step7": {**sample.summary(), "ancillary_reduction_roundoff": roundoff["step7"]}}


def accounting(view, product, cfg, *, actual_bytes=None, usage=None):
    phrases = Counter()
    def gather(value):
        if isinstance(value, dict):
            for entry in value.values():
                gather(entry)
        elif isinstance(value, (list, tuple)):
            for entry in value:
                gather(entry)
        elif isinstance(value, str) and len(value) >= 8:
            phrases[value] += 1
    gather(product)
    stats = compiler.size_report(product, cfg["local_byte_limit"])
    if actual_bytes is not None:
        check(stats["utf8_bytes"] == actual_bytes, "Raw request byte accounting mismatch")
    root = product.get("state", product)
    tiers = {k: len(compiler.wire(v)) for k, v in root.items()}
    candidate_sizes = {c.get("id", c.get("candidate", str(i))): len(compiler.wire(c))
                       for i, c in enumerate(root.get("candidates", []))}
    result = {"view": view, **stats, "repeated_string_bytes": sum((n - 1) * len(k.encode()) for k, n in phrases.items()),
              "section_bytes": tiers,
              "candidate_bytes": candidate_sizes, "size_accounting": "sections and candidates independently serialized",
              "largest_sections": sorted(tiers, key=tiers.get, reverse=True)[:3],
              "archived_reported_input_tokens": usage,
              "provider_billed_tokens": None, "publishable_to_provider": False}
    if view.startswith("E0"):
        result["existing_clef_reservation_estimate"] = estimate(product["model"], product)
    else:
        result["candidate_tier_bytes"] = {c["id"]: {k: len(compiler.wire(c[k])) for k in ("core", "offline", "learning", "witness")}
                                          for c in root["candidates"]}
    return result


def audit_summary(payload, source):
    ast = semantics.structure(source)
    facts = ["progress uses pre-distance minus post-distance in world positions",
             "reward functions use geometric observation predicates and do not receive native event flags"]
    status = "structural_observation"
    if any(c["id"] == "velocity" for c in ast["components"]):
        facts.append("velocity projection uses absolute world goal position where a goal-minus-robot direction is required")
        status = "verified_semantic_fact"
    return ast, {"status": status, "components": [c["id"] for c in ast["components"]], "facts": facts,
                 "input_dependencies": ast["input_dependencies"], "bound": None,
                 "bound_reason": ast["bound_reason"], "source_sha256": payload["reward_source_sha256"]}


def inventory(products, e0_states):
    rows = []
    def visit(value, name, result):
        if isinstance(value, dict):
            for k, v in value.items():
                visit(v, f"{name}.{k}" if name else k, result)
        elif isinstance(value, list):
            for v in value:
                visit(v, name + "[]", result)
        else:
            result[name] += 1
    for label, item in [*products.items(), ("E0", e0_states)]:
        counts = Counter()
        visit(item, "", counts)
        rows.extend({"view": label, "field": key, "occurrences": n} for key, n in sorted(counts.items()))
    return rows


def completeness(products):
    rows = []
    for name, item in products.items():
        for c in item["candidates"]:
            for tier, packets in (("CORE_screening", c["core"]["screening"]), ("LEARNING", c["learning"]), ("OFFLINE", c["offline"])):
                decoded = [compiler.expand_packet(item, p) for p in (packets or [])]
                vals = [m for p in decoded for m in p["metrics"]]
                missing = Counter(m["missing_reason"] for m in vals if m["value"] is None)
                rows.append({"view": name, "candidate": c["id"], "tier": tier, "packets": len(packets or []),
                             "metrics": len(vals), "explicit_missing": sum(missing.values()), "missing_reasons": dict(missing),
                             "excluded_reason": "OFFLINE_VIEW" if packets is None else None,
                             "source_hashes_present": all(p["source_sha256"] for p in decoded)})
    return rows


def pin_cpu():
    """Keep one logical CPU while retaining the legacy BLAS reduction order."""
    if sys.platform == "win32":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        process = ctypes.c_void_p(kernel.GetCurrentProcess())
        mask, machine = ctypes.c_size_t(), ctypes.c_size_t()
        check(kernel.GetProcessAffinityMask(process, ctypes.byref(mask), ctypes.byref(machine))
              and mask.value, "Cannot determine experimental CPU affinity")
        one = mask.value & -mask.value
        check(kernel.SetProcessAffinityMask(process, ctypes.c_size_t(one)), "Cannot pin one logical CPU")
        check(kernel.GetProcessAffinityMask(process, ctypes.byref(mask), ctypes.byref(machine))
              and mask.value == one, "Unexpected experimental CPU affinity")
        return one.bit_length() - 1
    available = os.sched_getaffinity(0)
    one = min(available)
    os.sched_setaffinity(0, {one})
    check(os.sched_getaffinity(0) == {one}, "Unexpected experimental CPU affinity")
    return one


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    check(not out.exists(), "Use a fresh output directory")
    sys.addaudithook(block_label_files)
    cfg = read(CONFIG)
    check(cfg["network_authorized"] is False and cfg["cutoffs"] == list(compiler.CUTOFFS)
          and cfg["local_byte_limit"] == compiler.BYTE_LIMIT and cfg["component_absolute_tolerance"] == semantics.ABS_TOL
          and cfg["component_relative_tolerance"] == semantics.REL_TOL, "Configuration contract drift")
    affinity = pin_cpu()
    with threadpool_limits(limits=cfg["legacy_blas_reduction_lanes"], user_api="blas"):
        run(out, cfg, affinity)


def run(out, cfg, affinity):
    start, cpu = perf_counter(), process_time()
    v40 = prior_fingerprints(replay_v41.V40, replay_v41.ACCEPTED_MANIFEST)
    v41 = prior_fingerprints(V41, V41_HASH)
    frozen = frozen_protocols()
    stage = frozen["stage_A"]
    expected_stage = read(V41 / "products/policy_freeze.json")["stage_A_freeze_sha256"]
    check(stage["freeze_sha256"] == expected_stage and not stage["execution_authorized"], "Stage A drift")
    packages, legacy, plan, ranking = replay.load_gate1()
    clef = replay.clef_replay(packages, legacy, plan, ranking)
    check(clef == read(replay_v41.V40 / "products/clef_replay.json"), "Clef parity failed")
    ids = read(replay_v41.V40 / "products/cohort_manifest.json")["current_650k"]["identity_crosswalk_audit_only"]
    gate = Gate(legacy, "results/datasets/crowdnav_ds_h10_balanced", out)
    structures = {}
    candidates, component_stats, event_rows, sensitivities, timings, rosters = [], [], [], [], {}, set()
    for cid, wrapper in sorted(packages.items()):
        check(perf_counter() - start < cfg["experimental_seconds"], "Offline compute limit reached")
        payload = wrapper["payload"]
        provenance = payload["provenance"]
        source, identity = payload["reward_code"], ids[cid]
        ast, semantic_core = audit_summary(payload, source)
        core, learning, roster = per_checkpoint(payload)
        rosters.add(roster)
        offline, stats, truth = factual(gate, source, payload["offline"], identity)
        extra, witnesses, timing, event, sensitivity, audit = counterfactual(
            gate, source, payload["offline"]["counterfactual"], payload["offline"]["research_signals"], identity, cfg)
        timings[identity] = timing
        event_rows.extend(event)
        sensitivities.extend(sensitivity)
        component_stats.extend(stats)
        for panel, details in audit.items():
            component_stats += [{"candidate": identity, "source": panel, **row} for row in details.pop("statistics")]
        prefixes = {}
        for seed in legacy["seeds"]:
            candidate = candidate_path(RUN, 0, provenance["slot"], provenance["attempt"])
            prefix, events = probe_prefix(candidate, source, seed)
            component_stats += [{"candidate": identity, "source": f"probe_{seed}_10k", **row}
                                for row in prefix.pop("statistics")]
            prefixes[str(seed)] = {**prefix, "event_counts": events}
        structures[identity] = {"ast": ast, "semantics": semantic_core, "factual": truth, "counterfactual": audit,
                                "same_reward_prefixes_10k": prefixes}
        candidates.append({"id": identity,
                           "core": {"reward_source_untrusted": payload["model_code"], "semantic_summary": semantic_core,
                                    "screening": core},
                           "offline": [*offline, *extra], "learning": learning, "witness": witnesses})
    check(len(rosters) == 1, "Candidate screening rosters are not paired")
    doc = {"candidates": candidates, "contract": CONTRACT, "limitations": LIMITATIONS}
    products = {}
    for label, view, cutoff in [*(("E1_" + str(c), "E1", c) for c in compiler.CUTOFFS), ("E2", "E2", None)]:
        deadline = cfg["experimental_seconds"] - (perf_counter() - start)
        check(deadline > 0, "Offline compute limit reached")
        payload = {"evidence": compiler.restrict_input(doc, cutoff), "view": view, "cutoff": cutoff}
        process = subprocess.run([sys.executable, "-m", compiler.__name__], check=True, stdout=subprocess.PIPE,
                                 input=compiler.wire(payload), timeout=deadline)
        products[label] = json.loads(process.stdout)
    stored = {f"views/{key}.json": compiler.wire(value) for key, value in products.items()}
    accounts = [accounting(k, product, cfg) for k, product in products.items()]
    e0_refs, e0_states = [], []
    for pair in clef["pairs"]:
        for order in pair["orders"]:
            key = order["request"]
            envelope = read(RUN / "jev_hybrid/requests" / f"{key}.json")
            request = envelope["request"]
            wire = compiler.wire(request)
            check(digest_file_bytes(wire) == envelope["request_sha256"], "E0 wire hash mismatch")
            check(canonical_digest(envelope["attempts"]) == envelope["attempts_sha256"], "E0 reply hash mismatch")
            attempt = envelope["attempts"][-1]
            e0_states.append(request)
            stored[f"views/E0/{key}.request.json"] = wire
            e0_refs.append({"request_key": key, "order": order["order"], "request_sha256": envelope["request_sha256"],
                            "response_sha256": digest_file_bytes(attempt["raw_response"].encode()),
                            "question_sha256": canonical_digest(request["questions"]), "archived_cutoff": 10000})
            accounts.append(accounting(f"E0/{key}", request, cfg, actual_bytes=len(wire),
                                       usage=attempt.get("usage", {}).get("input_tokens")))
    for cid, wrapper in packages.items():
        p = wrapper["payload"]["provenance"]
        candidate = candidate_path(RUN, 0, p["slot"], p["attempt"])
        stored[f"audit_full/{ids[cid]}.v3.json"] = (candidate / "evidence.v1.json").read_bytes()
        stored[f"audit_full/{ids[cid]}.reward.py.txt"] = (candidate / "reward.py").read_bytes()
    check(sum(map(len, stored.values())) < cfg["new_output_byte_limit"], "Output would exceed storage budget")
    out.mkdir(parents=True, exist_ok=False)
    for name, raw in stored.items():
        path = out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    json_products = {
        "semantic_audit": {"schema": "cardpp.semantic_audit.v1", "contract": CONTRACT, "candidate_identity_audit_only": ids,
                           "candidates": structures, "dataset_role": "retrospective_development"},
        "timing_witness": timings, "E0_response_references": e0_refs,
        "cutoff_leakage_audit": {"compiler_boundary": "stdin-only, filesystem and socket opens denied after imports",
                                "collector_blocked_names": sorted(BLOCKED), "shared_screening_roster_sha256": next(iter(rosters)),
                                "temporal_scope": {k: {"step": v["cutoff_step"], "learner_seeds": [] if k == "E2" else legacy["seeds"],
                                                      "sha256": digest_file_bytes(stored[f"views/{k}.json"])}
                                                   for k, v in products.items()},
                                "labels_loaded": False, "decision_outcome_fields": [], "E0_archived_cutoff": 10000},
        "replay_verification": {"v40": v40, "v41": v41, "frozen_protocols": frozen, "v3_requests": len(e0_refs),
                                "original_factual_profiles_recomputed": 12, "original_counterfactual_candidates": 3,
                                "archive_rows_read": sum(v["rows"] for c in structures.values()
                                                         for v in c["same_reward_prefixes_10k"].values()),
                                "mismatch_count": sum(len(a["mismatches"]) for c in structures.values()
                                                      for a in [*c["factual"].values(), *c["counterfactual"].values(),
                                                                *c["same_reward_prefixes_10k"].values()]),
                                "ancillary_bitwise_difference_count": sum(len(a["ancillary_reduction_roundoff"])
                                    for c in structures.values() for a in [*c["factual"].values(), *c["counterfactual"].values()]),
                                "pinned_logical_cpu": affinity, "legacy_blas_reduction_lanes": cfg["legacy_blas_reduction_lanes"],
                                "replay_seconds": perf_counter() - start, "replay_cpu_seconds": process_time() - cpu},
    }
    for name, payload in json_products.items():
        write(out / f"{name}.json", payload)
    for name, rows in (("reward_component_statistics", component_stats), ("counterfactual_event_audit", event_rows),
                       ("counterfactual_sensitivity", sensitivities), ("payload_accounting", accounts),
                       ("evidence_field_inventory", inventory(products, e0_states)),
                       ("evidence_completeness", completeness(products))):
        replay_v41.table(out / f"{name}.csv", rows)
    if (json_products["replay_verification"]["mismatch_count"]
            or json_products["replay_verification"]["ancillary_bitwise_difference_count"]):
        raise ValueError("Semantic parity mismatch. Audit was preserved for review.")


if __name__ == "__main__":
    main()
