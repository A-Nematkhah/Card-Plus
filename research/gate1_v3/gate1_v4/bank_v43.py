"""Compact archive references, natural streaming counts and bounded diagnostic relabeling."""

from bisect import bisect_right
from collections import Counter, defaultdict
from hashlib import sha256
from math import fsum
import sqlite3
from time import perf_counter

import numpy as np

from card_plus.dataset.numeric_reward import compile_numeric_reward
from card_plus.dataset.provenance import file_sha256
from card_plus.dataset.rescore import _scalar_reward
from card_plus.dataset.training_transitions import iter_shards
from research.gate1_v3.offline_benchmark.registry import read, write

from .archive import check
from .semantics_v42 import quantiles


BOUNDS = (0, 10000, 50000, 150000, 300000, 500000, 650000)
EVENTS = ("ordinary", "overlap_only", "native_goal", "native_collision", "timeout", "other_end")
FLAGS = ("success", "sim_collision", "timeout", "terminated", "truncated", "geometric_overlap")


def stage(step):
    if not BOUNDS[0] <= step < BOUNDS[-1]:
        raise ValueError("Training row outside stage index")
    return bisect_right(BOUNDS, step) - 1


def event(mask):
    return (5 if mask & 24 else 1 if mask & 32 else 0) if not mask & 7 else (4 if mask & 4 else 3 if mask & 2 else 2)


def mask_columns(batch):
    return np.bitwise_or.reduce([a.astype(np.uint8) << i for i, a in
                                 enumerate(batch[k] for k in FLAGS)])


def priority(seed, *parts):
    return sha256(":".join(map(str, (seed, *parts))).encode()).hexdigest()


def earlier_start(step, episode_start, width):
    return max(episode_start, BOUNDS[stage(step)], step - width + 1)


def discounted(values, gamma):
    return fsum(v * gamma**i for i, v in enumerate(values))


class Coverage:
    def __init__(self):
        self.n = 0
        self.s = 0.
        self.s2 = 0.
        self.low = float("inf")
        self.high = float("-inf")
        self.flags = Counter()
        self.events = Counter()
        self.hist = Counter()
        self.scenarios = set()
        self.episodes = 0
        self.complete = 0
        self.source_incomplete = 0

    def update(self, mask, rewards):
        self.n += len(rewards)
        self.s += float(rewards.sum())
        self.s2 += float(np.dot(rewards, rewards))
        self.low = min(self.low, float(rewards.min()))
        self.high = max(self.high, float(rewards.max()))
        bits, counts = np.unique(mask, return_counts=True)
        for value, n in zip(bits, counts, strict=True):
            self.events[EVENTS[event(int(value))]] += int(n)
            for i, key in enumerate(FLAGS):
                self.flags[key] += int(n) if value & (1 << i) else 0
        bins = np.searchsorted([-20, -10, -5, -1, -.1, 0, .1, 1, 5, 10, 20], rewards, side="right")
        self.hist.update({int(k): int(n) for k, n in zip(*np.unique(bins, return_counts=True), strict=True)})

    def row(self):
        return {"transitions": self.n, "reward_mean": self.s / self.n,
                "reward_sd": max(0, self.s2 / self.n - (self.s / self.n)**2)**.5,
                "reward_min": self.low, "reward_max": self.high,
                "reward_histogram_edges": [-20, -10, -5, -1, -.1, 0, .1, 1, 5, 10, 20],
                "sac_reward_histogram": dict(sorted(self.hist.items())),
                "episodes_intersecting_stage": self.episodes, "episodes_wholly_complete": self.complete,
                "episode_fragments_or_incomplete": self.episodes - self.complete, "scenarios": len(self.scenarios),
                "incomplete_at_recorder_head": self.source_incomplete,
                "completed_source_episode_crossing_stage_boundary": self.episodes - self.complete - self.source_incomplete,
                "event_counts": dict(self.events), "native_and_geometry_flags": dict(self.flags),
                "event_row_frequencies": {k: self.events[k] / self.n for k in EVENTS}}


def open_index(path):
    conn = sqlite3.connect(path)
    conn.executescript("""
    CREATE TABLE runs (id TEXT PRIMARY KEY, candidate TEXT, family TEXT, seed INTEGER, rows INTEGER,
                       manifest_path TEXT, manifest_sha256 TEXT, source_sha256 TEXT, configuration_sha256 TEXT,
                       schema INTEGER, gamma REAL);
    CREATE TABLE shards (run TEXT, start INTEGER, stop INTEGER, file TEXT, sha256 TEXT, PRIMARY KEY(run,start)) WITHOUT ROWID;
    CREATE TABLE episodes (run TEXT, episode INTEGER, start INTEGER, stop INTEGER, scenario TEXT, effective_seed INTEGER,
                           initial_observation_sha256 TEXT, final_mask INTEGER, PRIMARY KEY(run,episode)) WITHOUT ROWID;
    CREATE INDEX scenario_lookup ON episodes(run,scenario,start);
    CREATE INDEX episode_step_lookup ON episodes(run,start);
    CREATE TABLE events (run TEXT, step INTEGER, mask INTEGER, PRIMARY KEY(run,step)) WITHOUT ROWID;
    CREATE TABLE checkpoints (run TEXT, step INTEGER, path TEXT, manifest_sha256 TEXT, PRIMARY KEY(run,step)) WITHOUT ROWID;
    """)
    return conn


def finish_episode(db, run, info, stop, end_mask, coverage):
    start, episode, scenario, effective_seed, initial = info
    db.execute("INSERT INTO episodes VALUES (?,?,?,?,?,?,?,?)", (run, episode, start, stop, scenario, effective_seed, initial, end_mask))
    for k in range(stage(start), stage(stop - 1) + 1):
        row = coverage[k]
        row.episodes += 1
        row.scenarios.add(scenario)
        row.source_incomplete += int(not end_mask & 24)
        row.complete += int(start >= BOUNDS[k] and stop <= BOUNDS[k + 1] and bool(end_mask & 24))


def scan_run(db, candidate, seed_dir, source_sha, gamma, audit, cfg, deadline):
    root = seed_dir / "transitions"
    path = root / "manifest.json"
    m = read(path)
    run, seed = m["run_id"], int(seed_dir.name.split("_")[-1])
    check(file_sha256(path) == audit["manifest_sha256"] and run == audit["run_id"]
          and source_sha == m["provenance"]["reward_sha256"], "Canonical recorder binding drift")
    db.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
        run, candidate, "mini_650k_generation_round_0", seed, m["rows"], path.as_posix(), audit["manifest_sha256"],
        source_sha, m["provenance"]["configuration_sha256"], m["schema_version"], gamma))
    coverage = defaultdict(Coverage)
    groups = defaultdict(dict)
    episode, previous_mask = None, 0
    reservoir_seed = cfg["sample_seed"]
    for b, shard in zip(iter_shards(root), m["shards"], strict=True):
        check(perf_counter() < deadline, "Offline archive scan budget reached")
        lo, n = shard["start"], shard["rows"]
        end = lo + n
        check(int(b["training_step"][0]) == lo and int(b["training_step"][-1]) + 1 == end, "Invalid source step range")
        db.execute("INSERT INTO shards VALUES (?,?,?,?,?)", (run, lo, end, (root / shard["file"]).as_posix(), shard["sha256"]))
        mask = mask_columns(b)
        nonzero = np.flatnonzero(mask)
        db.executemany("INSERT INTO events VALUES (?,?,?)", ((run, lo + int(i), int(mask[i])) for i in nonzero))
        starts = np.flatnonzero(b["episode_step"] == 0)
        for i in starts:
            i = int(i)
            if episode is not None:
                finish_episode(db, run, episode, lo + i, previous_mask if i == 0 else int(mask[i-1]), coverage)
            initial = sha256(b["pre_obs"][i].astype("<f4").tobytes()).hexdigest()
            episode = (lo + i, int(b["episode_id"][i]), str(b["scenario_id"][i]), int(b["effective_seed"][i]), initial)
        previous_mask = int(mask[-1])
        for k in range(stage(lo), stage(end - 1) + 1):
            left, right = max(lo, BOUNDS[k]) - lo, min(end, BOUNDS[k + 1]) - lo
            coverage[k].update(mask[left:right], b["sac_reward"][left:right])
            # One lowest row hash per scenario/event. Keep only the best reference, plus its population size.
            chunk = np.stack((b["effective_seed"][left:right], mask[left:right]), axis=1)
            _, inv = np.unique(chunk, axis=0, return_inverse=True)
            locations = np.argsort(inv, kind="stable") + left
            cuts = np.flatnonzero(np.diff(inv[locations - left])) + 1
            for rows in np.split(locations, cuts):
                i = rows[0]
                key = (k, event(int(mask[i])))
                scenario = str(b["scenario_id"][i])
                check(all(s == scenario for s in b["scenario_id"][rows]), "Ambiguous effective seed scenario")
                old_rank, old_step, old_count = groups[key].get(scenario, ("~", None, 0))
                rank, step = min((priority(reservoir_seed, run, key, scenario, lo + int(j)), lo + int(j)) for j in rows)
                if old_rank < rank:
                    rank, step = old_rank, old_step
                groups[key][scenario] = (rank, step, old_count + len(rows))
    check(episode is not None and sum(c.n for c in coverage.values()) == m["rows"], "Recorder population mismatch")
    finish_episode(db, run, episode, m["rows"], previous_mask, coverage)
    sample, strata = [], []
    for k, c in sorted(coverage.items()):
        for i, label in enumerate(EVENTS):
            choices = groups[k, i]
            ordered = sorted(choices, key=lambda s: (priority(reservoir_seed, run, k, label, s), s))
            chosen = ordered[:cfg["scenarios_per_event_stratum"]]
            population = sum(t[2] for t in choices.values())
            check(population == c.events[label], "Sampler denominator mismatch")
            strata.append({"run": run, "candidate": candidate, "seed": seed, "stage": k, "event": label,
                           "available_rows": population, "available_scenarios": len(choices), "selected": len(chosen),
                           "empty": not choices, "scenario_limited": len(chosen) == len(choices)})
            for scenario in chosen:
                _, step, count = choices[scenario]
                sample.append({"run": run, "step": step, "stage": k, "event": label, "scenario": scenario,
                               "scenario_event_rows": count, "inverse_design_weight": count * len(choices) / len(chosen)})
    return [{"run": run, "candidate": candidate, "seed": seed, "stage": k,
             "start_inclusive": BOUNDS[k], "stop_exclusive": BOUNDS[k + 1], **c.row(),
             "behavioral_features": ["pre_and_post_distance", "speed", "signed_clearance", "executed_action_if_known"],
             "missing": ["full_initial_simulator_state_hash", "human_internal_policy_state"]} for k, c in sorted(coverage.items())], sample, strata


def reference(db, run, step):
    shard = db.execute("SELECT start,stop,file,sha256 FROM shards WHERE run=? AND start<=? ORDER BY start DESC LIMIT 1",
                       (run, step)).fetchone()
    episode = db.execute("SELECT episode,start,stop,scenario,effective_seed,initial_observation_sha256 FROM episodes "
                         "WHERE run=? AND start<=? ORDER BY start DESC LIMIT 1", (run, step)).fetchone()
    if shard is None or episode is None or not shard[0] <= step < min(shard[1], episode[2]):
        raise ValueError("No compatible canonical reference")
    return {"run": run, "step": step, "file": shard[2], "sha256": shard[3], "offset": step - shard[0],
            "episode": episode[0], "episode_start": episode[1], "episode_stop": episode[2], "scenario": episode[3],
            "effective_seed": episode[4], "initial_observation_sha256": episode[5], "stage": stage(step)}


def response(fn, pre, action, post):
    raw = fn(pre, action, post)
    value = _scalar_reward(raw)
    parts = {k: _scalar_reward(v) for k, v in raw[1].items()} if isinstance(raw, tuple) and isinstance(raw[1], dict) else None
    if parts is not None:
        check(np.isclose(fsum(parts.values()), value, atol=1e-10, rtol=1e-12), "Relabeled components do not reconcile")
    cast = float(np.float32(value))
    check(np.isfinite(cast), "Relabel is not finite after the SAC cast")
    return value, cast, parts


def window_preferences(windows, seed):
    """Compare equal-exposure recorded windows using deterministic, disjoint pairs per contrast."""
    groups = defaultdict(lambda: defaultdict(list))
    for row in windows:
        groups[row["behavior"],row["seed"],row["stage"],row["reward"],row["stop"]-row["start"]][row["event"]].append(row)
    stats = []
    for (behavior, learner_seed, k, evaluated, length), rows in sorted(groups.items()):
        for positive, negative in (("native_goal", "native_collision"), ("timeout", "native_collision"),
                                   ("native_goal", "ordinary")):
            ordered = [sorted(rows[label], key=lambda v: priority(seed,v["run"],v["anchor_step"])) for label in (positive,negative)]
            contrasts = [a["discounted_return"]-b["discounted_return"] for a,b in zip(*ordered)]
            stats.append({"behavior":behavior,"seed":learner_seed,"stage":k,"evaluated":evaluated,
                          "window_length":length,"contrast":f"{positive}_vs_{negative}",
                          "available_left":len(ordered[0]),"available_right":len(ordered[1]),"pairs":len(contrasts),
                          "left_higher":sum(x>1e-8 for x in contrasts),"right_higher":sum(x< -1e-8 for x in contrasts),
                          "ties":sum(abs(x)<=1e-8 for x in contrasts),"median_left_minus_right":(
                              float(np.median(contrasts)) if contrasts else None),
                          "interpretation":"equal observed exposure, distinct trajectories, no common scenario guarantee"})
    return stats


def relabel(out, db, runs, sample, sources, cfg, deadline):
    compiled = {k: compile_numeric_reward(v) for k, v in sources.items()}
    needed = defaultdict(set)
    for row in sample:
        ref = reference(db, row["run"], row["step"])
        start = earlier_start(row["step"], ref["episode_start"], cfg["window_rows"])
        row.update(ref, window_start=start, window_stop=row["step"] + 1)
        needed[row["run"]].update(range(start, row["step"] + 1))
    # First independently verify own-reward labels across all canonical rows.
    parity, semantic = [], defaultdict(lambda: {"nonzero_velocity": 0, "direction_disagreement": 0,
                                                "absolute_projection_delta_sum": 0., "absolute_projection_delta_max": 0.})
    for candidate, run, seed, root, gamma in runs:
        totals = Counter()
        for b in iter_shards(root):
            check(perf_counter() < deadline, "Own-reward parity compute limit reached")
            for idx, (step, pre, action, post, recorded) in enumerate(zip(
                    b["training_step"], b["pre_obs"], b["action"], b["next_obs"], b["sac_reward"], strict=True)):
                raw = compiled[candidate](pre, action, post)
                value = _scalar_reward(raw)
                cast = float(np.float32(value))
                totals["comparisons"] += 1
                totals["exact_float32_matches"] += cast == recorded
                if cast != recorded:
                    failure = {"candidate": candidate, "run": run, "step": int(step), "recorded": float(recorded), "recomputed": cast}
                    write(out / "relabel_parity.json", {"status": "FAILED", "run": run, **totals, "first_mismatch": failure})
                    raise ValueError("Own-reward parity failed before any cross-reward relabeling")
                if candidate == "s01a00" and isinstance(raw, tuple) and (v := raw[1].get("velocity")) not in (0, None):
                    ref = semantic[candidate, seed, stage(int(step))]
                    relative = post[4:6] - post[:2]
                    alt = float(.1 * np.dot(post[2:4], relative) / (np.linalg.norm(relative) + 1e-6))
                    delta = abs(float(v) - alt)
                    ref["nonzero_velocity"] += 1
                    ref["direction_disagreement"] += int(np.sign(v) != np.sign(alt))
                    ref["absolute_projection_delta_sum"] += delta
                    ref["absolute_projection_delta_max"] = max(ref["absolute_projection_delta_max"], delta)
        parity.append({"candidate": candidate, "run": run, "seed": seed, **{k: int(v) for k, v in totals.items()},
                       "maximum_absolute_discrepancy": 0.0, "tolerance_matches": 0, "excluded": 0, "gamma": gamma})
    write(out / "relabel_parity.json", {"status": "PASS", "precision": "exact_after_float32_cast", "runs": parity})
    data = {}
    for candidate, run, seed, root, gamma in runs:
        required = np.array(sorted(needed[run]), dtype=np.int64)
        for b in iter_shards(root):
            check(perf_counter() < deadline, "Cross-reward compute limit reached")
            indices = required[np.searchsorted(required, b["training_step"][0]):
                               np.searchsorted(required, b["training_step"][-1], side="right")] - b["training_step"][0]
            for i in indices:
                pre, action, post = (b[k][i] for k in ("pre_obs", "action", "next_obs"))
                step = int(b["training_step"][i])
                bits = {k: bool(b[k][i]) for k in FLAGS}
                data[run, step] = {
                    "reference": reference(db, run, step), "behavior": candidate, "seed": seed, "gamma": gamma,
                    "event": EVENTS[event(sum(1 << idx for idx, k in enumerate(FLAGS) if bits[k]))],
                    **bits, "bootstrap_allowed": not bits["terminated"],
                    "recorded_sac_reward": float(b["sac_reward"][i]),
                    "progress_m": float(np.linalg.norm(pre[:2]-pre[4:6]) - np.linalg.norm(post[:2]-post[4:6])),
                    "post_speed_m_s": float(np.linalg.norm(post[2:4])), "post_clearance_m": float(post[7]),
                    "results": {k: response(fn, pre, action, post) for k, fn in compiled.items()},
                }
    stats, windows = defaultdict(list), []
    for item in sample:
        run, step = item["run"], item["step"]
        row = data[run, step]
        for reward, values in row["results"].items():
            stats[row["behavior"], row["seed"], item["stage"], reward].append((row, values))
            tape = [data[run, i] for i in range(item["window_start"], item["window_stop"])]
            check(all(x["reference"]["episode"] == row["reference"]["episode"] for x in tape), "Discontinuous sample window")
            values = [x["results"][reward][0] for x in tape]
            windows.append({"run": run, "anchor_step": step, "stage": item["stage"], "behavior": row["behavior"],
                            "seed": row["seed"], "reward": reward, "start": item["window_start"], "stop": item["window_stop"],
                            "event": item["event"], "undiscounted_return": fsum(values), "discounted_return": discounted(values, row["gamma"]),
                            "gamma": row["gamma"], "terminal_row_return": values[-1] if row["terminated"] else None,
                            "truncated": row["truncated"], "bootstrap_allowed": row["bootstrap_allowed"]})
    matrix, event_stats = [], []
    for (behavior, seed, k, evaluated), rows in sorted(stats.items()):
        scope = {"behavior": behavior, "seed": seed, "stage": k, "evaluated": evaluated, "view": "BALANCED_unweighted"}
        values = [value[0] for _, value in rows]
        a = np.asarray(values)
        center = np.abs(a - np.median(a))
        support = float(center.sum()**2 / (len(center) * np.dot(center, center))) if center.any() else 0.
        terminals = [value[0] for row, value in rows if row["terminated"]]
        sw = [w for w in windows if (w["behavior"], w["seed"], w["stage"], w["reward"]) == (behavior, seed, k, evaluated)]
        matrix.append({**scope, **quantiles(values), "effective_support_centered": support,
                       "terminal_absolute_mass_fraction": sum(map(abs, terminals)) / float(np.abs(a).sum()) if a.any() else None,
                       "discounted_window_median": quantiles([w["discounted_return"] for w in sw])["median"]})
        for e in EVENTS:
            subset = [(row, val) for row, val in rows if row["event"] == e]
            names = sorted({name for _, val in subset for name in (val[2] or {})})
            event_stats.append({**scope, "event": e, "n_selected": len(subset),
                                **(quantiles([v[0] for _, v in subset]) or {}),
                                "component_means": {name: float(np.mean([v[2][name] for _, v in subset if v[2] and name in v[2]]))
                                                    for name in names},
                                "observed_stalling_proxy": float(np.mean([x["post_speed_m_s"] < .05 for x, _ in subset])) if subset else None,
                                "observed_mean_progress_m":float(np.mean([x["progress_m"] for x,_ in subset])) if subset else None,
                                "observed_mean_clearance_m":float(np.mean([x["post_clearance_m"] for x,_ in subset])) if subset else None})
    return data, matrix, event_stats, windows, [
        {"candidate": c, "seed": seed, "stage": k, **row,
         "direction_disagreement_rate": row["direction_disagreement"] / row["nonzero_velocity"],
         "mean_absolute_projection_delta": row["absolute_projection_delta_sum"] / row["nonzero_velocity"]}
        for (c, seed, k), row in sorted(semantic.items())]
