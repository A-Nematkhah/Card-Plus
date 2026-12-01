"""Event-aware views of existing counterfactual branches."""

from collections import Counter

import numpy as np

from research.gate1_v3.coverage_step7.score import score_pairs, summary
from research.gate1_v3.offline_benchmark.cps_scoring import comparison, macro, total


AXES = ("safety", "progress", "goal", "original_cps")


def event_rows(arr, n, columns):
    return [int(i) + 1 for i in np.flatnonzero(np.logical_or.reduce([arr[k][:n] for k in columns]))]


def prefix_geometry(arr, n):
    if not n:
        return None
    pre, post = arr["pre_obs"][0], arr["next_obs"][n - 1]
    return {"minimum_post_clearance_m": float(arr["next_obs"][:n, 7].min()),
            "goal_distance_reduction_m": float(np.linalg.norm(pre[:2] - pre[4:6]) - np.linalg.norm(post[:2] - post[4:6]))}


def event_audit(pair, arrays, results, gamma, epsilon):
    common = pair["common_duration"]
    sides = [arrays[pair[k]] for k in ("left", "right")]
    native_columns = ("success", "sim_collision", "timeout", "terminated", "truncated")
    matched_events = [event_rows(a, common, (*native_columns, "geometric_overlap")) for a in sides]
    event_free = min((n for events in matched_events for n in events), default=common + 1) - 1
    goals, contacts = [], []
    for arr in sides:
        post = arr["next_obs"]
        goals.append([int(i) + 1 for i in np.flatnonzero(np.linalg.norm(post[:, :2] - post[:, 4:6], axis=1) <= post[:, 6])])
        contacts.append([int(i) + 1 for i in np.flatnonzero(post[:, 7] <= 0)])
    strict_event_free = min([event_free + 1, *(n for events in (*goals, *contacts) for n in events)]) - 1
    summaries, event_signatures = [], []
    for index, (key, arr, duration) in enumerate(zip(("left", "right"), sides, pair["durations"], strict=True)):
        bid = pair[key]
        vals, parts = results[bid]
        native = set(event_rows(arr, len(vals), ("terminated",)))
        truncated = set(event_rows(arr, len(vals), ("truncated",))) - native
        contribution = sum(v * gamma**i for i, v in enumerate(vals) if i + 1 in native)
        nonterminal = sum(v * gamma**i for i, v in enumerate(vals) if i + 1 not in native)
        excluded = {i: parts[i - 1] for i in sorted(native)}
        events = {k: event_rows(arr, len(vals), (k,)) for k in (*native_columns, "geometric_overlap")}
        event_signatures.append({k: [n for n in events[k] if n <= common] for k in native_columns})
        summaries.append({
            "branch": bid, "duration_at_horizon": duration, "full_observed_duration": len(vals),
            "events_at_full_duration": events, "matched_return": total(vals[:common], gamma),
            "event_free_return": total(vals[:event_free], gamma),
            "event_free_geometry": prefix_geometry(arr, event_free),
            "strict_event_free_return": total(vals[:strict_event_free], gamma),
            "strict_event_free_geometry": prefix_geometry(arr, strict_event_free),
            "geometric_goal_steps": goals[index], "geometric_contact_steps": contacts[index],
            "full_return": total(vals, 1), "discounted_full_return": total(vals, gamma),
            "discounted_native_terminal_contribution": contribution,
            "discounted_truncation_contribution": sum(v * gamma**i for i, v in enumerate(vals) if i + 1 in truncated),
            "discounted_nonterminal_contribution": sum(v * gamma**i for i, v in enumerate(vals)
                                                       if i + 1 not in native | truncated),
            "discounted_without_native_terminal": nonterminal,
            "native_terminal_reported_components": excluded,
        })
    return {"scenario": pair["scenario"], "anchor": pair["anchor"], "horizon": pair["window"],
            "left": pair["left"], "right": pair["right"], "common_duration": common,
            "native_event_asymmetry": event_signatures[0] != event_signatures[1],
            "geometry_event_asymmetry": [n for n in summaries[0]["events_at_full_duration"]["geometric_overlap"] if n <= common]
            != [n for n in summaries[1]["events_at_full_duration"]["geometric_overlap"] if n <= common],
            "event_free_common_duration": event_free, "gamma": gamma,
            "strict_event_free_common_duration": strict_event_free,
            "matched_estimand": "discounted reward over the shared observed prefix, including any events",
            "event_free_estimand": "stop before first native end or geometric overlap in either branch",
            "strict_event_free_estimand": "also exclude post-observation goal-radius entry and nonpositive clearance",
            "sides": summaries,
            "comparisons": {k: comparison(*(s[k] for s in summaries), epsilon) for k in
                            ("matched_return", "event_free_return", "strict_event_free_return",
                             "discounted_full_return", "discounted_without_native_terminal")}}


def sensitivity(raw, pairs, rules, events):
    rows = []
    for axis in AXES:
        scored = score_pairs(raw, pairs, rules, axis)
        for horizon in rules["windows"]:
            group = [r for r in scored if r[0]["window"] == horizon]
            if not group:
                continue
            counts = Counter(p["label"][axis] for p, _, _ in group)
            diag = summary(group, axis)
            relevant = [events[(p["left"], p["right"], horizon)] for p, _, _ in group]
            rows.append({"axis": axis, "horizon": horizon,
                         "directional_comparisons": counts["preferred"] + counts["dispreferred"],
                         "unique_branch_pairs": len({frozenset((p["left"], p["right"])) for p, _, _ in group}),
                         "anchors": len({p["anchor"] for p, _, _ in group}),
                         "scenarios": len({p["scenario"] for p, _, _ in group}),
                         "label_ties": counts["tie"], "label_abstentions": counts["uncertain"],
                         "predicted_ties": sum(p["prediction"] == 0 for _, p, _ in group),
                         "native_event_asymmetry": sum(x["native_event_asymmetry"] for x in relevant),
                         "geometry_event_asymmetry": sum(x["geometry_event_asymmetry"] for x in relevant),
                         "event_free_pairs": sum(x["event_free_common_duration"] > 0 for x in relevant),
                         "agreement": diag["agreement"]["value"],
                         "leave_one_scenario_out": diag["leave_one_scenario_out"]})
    return rows


def diagnostic_axes(events, epsilon):
    """Report support of separate physical and return orderings without a new composite."""
    def event_count(s, row, name):
        return -sum(t <= row["common_duration"] for t in s["events_at_full_duration"][name])

    def geometry(s, _, key):
        return (s["strict_event_free_geometry"] or {}).get(key)

    axes = {
        "native_collision": lambda s, r: event_count(s, r, "sim_collision"),
        "geometric_overlap": lambda s, r: event_count(s, r, "geometric_overlap"),
        "event_free_clearance": lambda s, r: geometry(s, r, "minimum_post_clearance_m"),
        "event_free_goal_progress": lambda s, r: geometry(s, r, "goal_distance_reduction_m"),
        "nonterminal_event_free_prefix_return": lambda s, _: s["strict_event_free_return"],
        "complete_observed_branch_return": lambda s, _: s["discounted_full_return"],
    }
    out = []
    for horizon in sorted({r["horizon"] for r in events.values()}):
        group = [r for r in events.values() if r["horizon"] == horizon]
        scenarios = sorted({r["scenario"] for r in group})
        for axis, measure in axes.items():
            directions = [(row, comparison(*(measure(side, row) for side in row["sides"]), epsilon)["prediction"])
                          for row in group]
            counts = Counter(v for _, v in directions)
            # Left direction is a descriptive archive ordering, with no favored side or oracle.
            out.append({"axis": axis, "horizon": horizon, "directional_comparisons": counts[1] + counts[-1],
                        "unique_branch_pairs": len({frozenset((r["left"], r["right"])) for r in group}),
                        "anchors": len({r["anchor"] for r in group}), "scenarios": len(scenarios),
                        "label_ties": counts[0], "label_abstentions": counts[None], "agreement": None,
                        "agreement_missing_reason": "no_independent_comparison_label_for_this_estimand",
                        "native_event_asymmetry": sum(r["native_event_asymmetry"] for r in group),
                        "geometry_event_asymmetry": sum(r["geometry_event_asymmetry"] for r in group),
                        "leave_one_scenario_out_left_share": {
                            scene: macro((r, int(v == 1)) for r, v in directions
                                         if r["scenario"] != scene and v in (-1, 1))["value"] for scene in scenarios}})
    return out
