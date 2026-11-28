"""Fixed-experience reward statistics, independent of archived online outcomes."""

from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from research.gate1_v3.offline_benchmark.cps_scoring import DIRECTION, comparison, macro


def distribution(values, quantiles):
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0, "mean": None, "sd": None, "variance": None, "mad": None, "quantiles": {}}
    median = np.median(x)
    return {"n": len(x), "mean": float(x.mean()), "sd": float(x.std()), "variance": float(x.var()),
            "mad": float(np.median(np.abs(x - median))),
            "quantiles": dict(zip(map(str, quantiles), np.quantile(x, quantiles).tolist(), strict=True))}


def density(values, nonterminal, spec):
    x = np.asarray(values, dtype=np.float64)
    xt = x[np.isfinite(x)]
    xn = x[nonterminal & np.isfinite(x)]
    if len(xn):
        centered = np.abs(xn - np.median(xn))
        peak = float(centered.max())
        relative = centered / peak if peak else centered
        support = float(relative.sum() ** 2 / (len(xn) * np.dot(relative, relative))) if peak else 0.0
    else:
        centered, support = np.empty(0), None
    dist = distribution(xt, spec["quantiles"])
    robust = np.quantile(xn, [0.05, 0.95]) if len(xn) else None
    spread = float(np.ptp(xt)) if len(xt) else None
    return {
        "rows": len(x), "nonterminal_rows": len(xn), "invalid_rows": len(x) - len(xt),
        "nonzero": float(np.mean(np.abs(xt) > spec["nonzero_epsilon"])) if len(xt) else None,
        "nonterminal_deviation": float(np.mean(centered > spec["informativeness_epsilon"])) if len(xn) else None,
        "effective_support": support, "nonterminal_p95_p05": float(robust[1] - robust[0]) if robust is not None else None,
        "constant": spread == 0 if spread is not None else None,
        "nearly_constant": spread <= spec["informativeness_epsilon"] if spread is not None else None,
        "reward_mean": dist["mean"], "reward_sd": dist["sd"],
        "reward_p99_abs": float(np.quantile(np.abs(xt), 0.99)) if len(xt) else None,
        "reward_distribution": dist, "nonterminal_distribution": distribution(xn, spec["quantiles"]),
    }


def terminal_mass(values, gamma):
    x = np.asarray(values, dtype=np.float64)
    if not len(x) or not np.isfinite(x).all():
        return None
    weighted = x * np.power(gamma, np.arange(len(x)))
    denominator = float(np.abs(weighted).sum())
    return {
        "discounted_absolute_share": abs(float(weighted[-1])) / denominator if denominator else None,
        "discounted_signed_return": float(weighted.sum()),
        "discounted_return_without_final": float(weighted[:-1].sum()),
        "discounted_removal_abs": abs(float(weighted[-1])),
    }


def group_terminal(episodes, spec):
    bands = defaultdict(list)
    for a, values in episodes:
        index = len(values)
        if a["terminated"][-1]:
            kind = "success" if a["success"][-1] else "collision" if a["sim_collision"][-1] else "native_terminal"
        elif a["truncated"][-1]:
            kind = "timeout" if a["timeout"][-1] else "other_truncation"
        else:
            continue
        discounted = terminal_mass(values, spec["gamma"])
        plain = terminal_mass(values, 1.0)
        if discounted is None:
            continue
        first, second = spec["duration_bands"]
        band = f"1-{first}" if index <= first else f"{first + 1}-{second}" if index <= second else f"{second + 1}+"
        row = {"discounted_share": discounted["discounted_absolute_share"],
               "undiscounted_share": plain["discounted_absolute_share"],
               "removal_abs": discounted["discounted_removal_abs"],
               "undiscounted_removal_abs": plain["discounted_removal_abs"]}
        group = "timeout" if kind == "timeout" else "other_truncation" if kind == "other_truncation" else "native_terminal"
        for key in {group, f"{group}/{band}", f"{group}/{kind}"}:
            bands[key].append(row)
    return {name: {"episodes": len(rows), **{metric: distribution(
        [r[metric] for r in rows if r[metric] is not None], spec["quantiles"],
    ) for metric in rows[0]}} for name, rows in sorted(bands.items())}


def reward_statistics(raw, arrays, groups, spec):
    values = raw["branches"]
    scoped = defaultdict(list)
    for key, a in arrays.items():
        data = values.get(key, {}).get("values", [None] * len(a["action"]))
        scoped[groups[key]].append((a, np.asarray(data, dtype=np.float64)))

    def summarize(rows, details):
        x = np.concatenate([v for _, v in rows])
        masks = np.concatenate([~(a["terminated"] | a["truncated"]) for a, _ in rows])
        result = density(x, masks, spec)
        terminal = group_terminal(rows, spec)
        result.update({
            "native_terminal_discounted_share": terminal.get("native_terminal", {}).get("discounted_share", {}).get("mean"),
            "native_terminal_removal_abs": terminal.get("native_terminal", {}).get("removal_abs", {}).get("mean"),
            "timeout_discounted_share": terminal.get("timeout", {}).get("discounted_share", {}).get("mean"),
        })
        if details:
            result["terminal_by_end_type_and_duration"] = terminal
        return result

    by_scene = {}
    for scene, rows in scoped.items():
        measured = summarize(rows, False)
        by_scene[scene] = {k: measured[k] for k in spec["raw_metrics"]}
    macro_scene = {}
    for key in spec["raw_metrics"]:
        available = [r[key] for r in by_scene.values() if r[key] is not None]
        macro_scene[key] = mean(available) if available else None
    return {"pooled": summarize([r for rows in scoped.values() for r in rows], True),
            "by_scenario": by_scene, "scenario_macro": macro_scene, "compile_error": raw["compile_error"],
            "first_errors": [{"episode": k, **e} for k, a in values.items() for e in a["errors"]][:10]}


def matched_examples(pairs, arrays, spec):
    result = []
    for row in pairs:
        left, right = arrays[row["left"]], arrays[row["right"]]
        if not np.array_equal(left["pre_obs"][0], right["pre_obs"][0]):
            raise ValueError("Matched action comparison has no common initial observation")
        dist = np.linalg.norm(left["action"][0] - right["action"][0])
        result.append({**row, "distinct_command": bool(dist > spec["action_difference_epsilon"])})
    return result


def discrimination(raw, examples, spec):
    rewards = raw["branches"]
    parts = defaultdict(list)
    for row in examples:
        left, right = (rewards.get(row[key], {}).get("values", [None])[0] for key in ("left", "right"))
        pred = comparison(left, right, spec["nonzero_epsilon"])
        for axis, label in row["label"].items():
            parts[f"{row['window']}/{axis}"].append((row, label, pred))
    result = {}
    for key, rows in sorted(parts.items()):
        distinct = [(r, label, pred) for r, label, pred in rows if r["distinct_command"]]
        valid = [(r, label, pred) for r, label, pred in distinct if pred["prediction"] is not None]
        directional = [(r, pred, DIRECTION[label]) for r, label, pred in valid if label in DIRECTION]
        result[key] = {
            "all_pairs": len(rows), "distinct_commands": len(distinct), "valid_predictions": len(valid),
            "labels_among_distinct": dict(Counter(label for _, label, _ in distinct)),
            "all_labels_abs_gap": distribution(
                [abs(pred["margin_left_minus_right"]) for _, _, pred in valid], spec["quantiles"],
            ),
            "immediate_abs_gap": macro((r, abs(p["margin_left_minus_right"])) for r, p, _ in directional),
            "immediate_non_tie": macro((r, int(p["prediction"] != 0)) for r, p, _ in directional),
            "immediate_direction_agreement": macro((r, int(p["prediction"] == d)) for r, p, d in directional),
        }
    return result


def controls(arrays):
    values = {name: {} for name in ("zero", "constant_one", "dense_progress", "scaled_progress_x10",
                                    "offset_progress_plus1", "reversed_progress", "sparse_native_terminal",
                                    "recorded_simulator")}
    for key, a in arrays.items():
        before = np.linalg.norm(a["pre_obs"][:, :2] - a["pre_obs"][:, 4:6], axis=1)
        after = np.linalg.norm(a["next_obs"][:, :2] - a["next_obs"][:, 4:6], axis=1)
        delta = (before - after).astype(np.float64)
        observed = {
            "zero": np.zeros(len(delta)), "constant_one": np.ones(len(delta)),
            "dense_progress": delta, "scaled_progress_x10": 10 * delta,
            "offset_progress_plus1": delta + 1, "reversed_progress": -delta,
            "sparse_native_terminal": a["success"].astype(float) - a["sim_collision"].astype(float),
            "recorded_simulator": a["simulator_reward"],
        }
        for name, rewards in observed.items():
            values[name][key] = {"values": rewards.tolist(), "errors": []}
    return {name: {"compile_error": None, "branches": v} for name, v in values.items()}
