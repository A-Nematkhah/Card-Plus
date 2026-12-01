"""Offline interval decisions with the original comparison eligibility rule."""

from itertools import combinations
from math import fsum, isclose, isfinite


OPTIONS = ("A", "B", "TIE", "INSUFFICIENT_EVIDENCE")
PROBABILITY_TOLERANCE = 1e-5
DOMINANCE_TOLERANCE = 1e-12


def normalized(raw):
    if (not isinstance(raw, dict) or set(raw) != set(OPTIONS)
            or any(type(v) not in (int, float) or not 0 <= v <= 1 or not isfinite(v) for v in raw.values())):
        return None
    mass = fsum(raw.values())
    if abs(mass - 1) > PROBABILITY_TOLERANCE:
        return None
    return tuple(raw[k] / mass for k in OPTIONS)


def comparison(a, b, records):
    order_map = {tuple(row["order"]): row["probabilities"] for row in records}
    original = [order_map.get((a, b)), order_map.get((b, a))]
    p, q = map(normalized, original)
    result = {"candidates": [a, b], "directions": records, "aligned": None, "mean": None,
              "total_variation": None, "status": "missing_direction"}
    if any(normalized(value) is None for value in order_map.values()):
        result["status"] = "invalid_distribution"
    if p is None or q is None:
        return result, None
    q = (q[1], q[0], *q[2:])
    mean = tuple((x + y) / 2 for x, y in zip(p, q, strict=True))
    result.update(aligned=[dict(zip(OPTIONS, p)), dict(zip(OPTIONS, q))], mean=dict(zip(OPTIONS, mean)),
                  total_variation=fsum(abs(x - y) for x, y in zip(p, q, strict=True)) / 2)
    # Eligibility and graph edges compare the stored V3 values before normalization.
    raw_left, raw_right = original
    reversed_ = (raw_left["A"] - raw_left["B"]) * (raw_right["B"] - raw_right["A"]) < -DOMINANCE_TOLERANCE
    result["status"] = "reversed_preference" if reversed_ else "usable"
    return result, mean if not reversed_ else None


def components(neighbors):
    remaining = set(neighbors)
    groups = []
    while remaining:
        group = reachable(min(remaining), neighbors)
        groups.append(sorted(group))
        remaining -= group
    return groups


def reachable(start, graph):
    seen, pending = {start}, [start]
    while pending:
        neighbors = graph[pending.pop()] - seen
        seen.update(neighbors)
        pending.extend(neighbors)
    return seen


def interval_rank(candidates, directions):
    """A partial order. Missing evidence contributes a full interval per opponent."""
    ids = sorted(candidates)
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate candidate ID")
    records, orders, requests = {}, set(), set()
    for row in directions:
        order = tuple(row["order"])
        request = row["request"]
        if len(order) != 2 or order[0] == order[1] or not set(order) <= set(ids):
            raise ValueError("Comparison outside candidate pool")
        if order in orders or request in requests or not request:
            raise ValueError("Duplicate or absent cache record identity")
        orders.add(order)
        requests.add(request)
        records.setdefault(tuple(sorted(order)), []).append(row)

    lower = {k: [] for k in ids}
    upper = {k: [] for k in ids}
    used = {k: set() for k in ids}
    edges = {k: set() for k in ids}
    pairs = []
    for a, b in combinations(ids, 2):
        pair, mean = comparison(a, b, records.get((a, b), []))
        pairs.append(pair)
        if mean is None:
            for k in (a, b):
                lower[k].append(0)
                upper[k].append(1)
            continue
        used[a].add(b)
        used[b].add(a)
        for k, preference in zip((a, b), mean[:2], strict=True):
            low = preference + 0.5 * mean[2]
            lower[k].append(low)
            upper[k].append(low + mean[3])
        aligned = {tuple(r["order"]): r["probabilities"] for r in pair["directions"]}
        p, q = aligned[a, b], aligned[b, a]
        raw = ((p["A"] + q["B"]) / 2, (p["B"] + q["A"]) / 2,
               *((p[k] + q[k]) / 2 for k in OPTIONS[2:]))
        winner = max(range(4), key=raw.__getitem__)
        if winner < 2 and sum(isclose(v, raw[winner], abs_tol=DOMINANCE_TOLERANCE) for v in raw) == 1:
            edges[(a, b)[winner]].add((b, a)[winner])

    denominator = len(ids) - 1
    rows = {}
    for k in ids:
        if denominator:
            lo, hi = fsum(lower[k]) / denominator, min(1.0, fsum(upper[k]) / denominator)
            rows[k] = {"lower": lo, "upper": hi, "coverage": len(used[k]) / denominator,
                       "unresolved_mass": max(0.0, hi - lo), "usable_comparisons": len(used[k])}
        else:
            rows[k] = {"lower": None, "upper": None, "coverage": None, "unresolved_mass": None, "usable_comparisons": 0}
    dominance = [[a, b] for a in ids for b in ids if a != b
                 and rows[a]["lower"] > rows[b]["upper"] + DOMINANCE_TOLERANCE]
    dominated = {b for _, b in dominance}
    ambiguity = [k for k in ids if k not in dominated]
    certified = [k for k in ids if sum(a == k for a, _ in dominance) == denominator]
    reach = {k: reachable(k, edges) for k in ids}
    cycles = sorted({tuple(sorted(j for j in reach[k] if k in reach[j])) for k in ids})
    triangles = [list(group) for group in combinations(ids, 3) if has_triangle(group, edges)]
    nomination = certified[0] if certified and not triangles else None
    status = ("no_eligible_candidates" if not ids else "singleton_eligible" if len(ids) == 1 else
              "certified_nomination" if nomination else "preference_cycle_veto" if triangles else "abstained_unresolved")
    return {"intervals": rows, "pairs": pairs, "comparison_components": components(used),
            "directional_preference_edges": [[k, j] for k in ids for j in sorted(edges[k])],
            "cyclic_preference_components": [list(group) for group in cycles if len(group) > 1],
            "reference_three_way_cycles": triangles, "certified_dominance": dominance, "ambiguity_set": ambiguity,
            "nomination": nomination, "status": status, "abstained": nomination is None}


def has_triangle(group, edges):
    a, b, c = group
    return ((b in edges[a] and c in edges[b] and a in edges[c])
            or (c in edges[a] and b in edges[c] and a in edges[b]))
