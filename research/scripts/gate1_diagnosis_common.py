"""Shared inputs, paired statistics and validation replay for the Gate 1 diagnosis."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import kendalltau, rankdata, spearmanr

from card_plus.io_utils import atomic_write_text

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "results/gate1_labeling_sac_h10_50k"
REGISTRY = ROOT / "results/reward_labels.jsonl"
OUTPUT = ROOT / "results/gate1_diagnosis"
EPISODE_FIELDS = {
    "mean_progress": "progress", "success_rate": "success", "collision_rate": "collision",
    "timeout_rate": "timeout", "mean_episode_length": "episode_length",
}
LABEL_LAMBDAS = (0.5, 1.0, 2.0)
LABELS = ("mean_progress", "progress_noncollided", "safe_progress", "success_rate", "collision_free_rate",
          *(f"penalized_progress_{weight:g}" for weight in LABEL_LAMBDAS))


def provenance_path(path: Path) -> str:
    resolved = path.resolve()
    if resolved.anchor.casefold() != ROOT.anchor.casefold():
        return resolved.as_posix()
    return Path(os.path.relpath(resolved, ROOT)).as_posix()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(data, indent=2, allow_nan=False) + "\n")


def compatible_registry(plan, registry):
    return [row for row in registry if row.get("algo") == plan["algo"]
            and row.get("human_num") == plan["human_num"]
            and row.get("budget_steps") == plan["training_steps"]
            and row.get("seed") in plan["train_seeds"]
            and (row.get("training_protocol") or {}).get("gst") is plan["gst"]]


def load_study(study: Path = STUDY, registry_path: Path = REGISTRY):
    plan = read_json(study / "plan.json")
    summary = read_json(study / "summary.json")
    if (plan["algo"], plan["human_num"], plan["gst"], plan["training_steps"]) != ("sac", 10, False, 50_000):
        raise ValueError("Input plan is not the completed SAC/H10 50k protocol.")
    if plan["evaluation"] != {"phase": "val", "case_seed_start": 0, "episodes": 50,
                              "deterministic": True, "danger_zone": "circle"}:
        raise ValueError("Unexpected validation protocol.")
    trials = {}
    for path in sorted(study.glob("*_seed_*.json")):
        row = read_json(path)
        key = row["code_hash"], row["seed"]
        if key in trials or row["budget_steps"] != plan["training_steps"]:
            raise ValueError(f"Duplicate trial or training budget mismatch: {path}")
        check_scenarios(row["episodes"], summary["matched_scenario_hashes"])
        for k, v in episode_means(row["episodes"]).items():
            if row.get(k) is not None and not np.isclose(row[k], v, rtol=0, atol=1e-12):
                raise ValueError(f"Saved {k} disagrees with its episode results: {path}")
        trials[key] = row
    expected = {(r["code_hash"], s) for r in plan["rewards"] for s in plan["train_seeds"]}
    if set(trials) != expected or len(expected) != 60 or summary["completed_trials"] != 60:
        raise ValueError("The study does not contain exactly 60 matched trials.")
    registry = ([json.loads(line) for line in registry_path.read_text(encoding="utf-8").splitlines() if line.strip()]
                if registry_path.is_file() else [])
    compatible = compatible_registry(plan, registry)
    sources = {}
    for reward in plan["rewards"]:
        matches = [r for r in compatible if r["code_hash"] == reward["code_hash"]
                   and r.get("dataset_digest") == reward.get("dataset_digest")
                   and r.get("weight_profile") == reward.get("weight_profile")
                   and r.get("offline_metrics")]
        metrics = reward.get("offline_metrics")
        if matches:
            if any(r["offline_metrics"] != matches[0]["offline_metrics"] for r in matches):
                raise ValueError(f"Conflicting registry metrics for {reward['name']}.")
            metrics = matches[0]["offline_metrics"]
        if not metrics:
            raise ValueError(f"No offline metrics for {reward['name']}.")
        reward["offline_metrics"] = metrics
        sources[reward["code_hash"]] = provenance_path(registry_path if matches else study / "plan.json")
    return plan, summary, trials, {
        "registry": provenance_path(registry_path), "registry_rows": len(registry),
        "registry_protocols": sorted({f"{r.get('algo')}/H{r.get('human_num')}" for r in registry}),
        "compatible_registry_rows": len(compatible), "offline_metrics_source_by_reward": sources,
    }


def check_scenarios(rows, hashes):
    if (len(hashes) != 50 or len(set(hashes)) != 50 or len(rows) != 50
            or [r["case"] for r in rows] != list(range(50))
            or [r["initial_state_hash"] for r in rows] != hashes):
        raise ValueError("Validation case IDs or initial observations do not match the original study.")


def episode_means(rows):
    return {name: float(np.mean([r[key] for r in rows])) for name, key in EPISODE_FIELDS.items()
            if rows and all(r.get(key) is not None for r in rows)}


def episode_labels(rows: list[dict]) -> dict:
    """Compute labels from observed episodes, retaining the effective denominators."""
    observed = {name: [] for name in LABELS}
    for row in rows:
        progress, collision, success = (row.get(k) for k in ("progress", "collision", "success"))
        if progress is not None and not np.isfinite(progress):
            progress = None
        if collision not in (0, 1):
            collision = None
        if success in (0, 1):
            observed["success_rate"].append(success)
        if collision is not None:
            observed["collision_free_rate"].append(1 - collision)
        if progress is None:
            continue
        observed["mean_progress"].append(progress)
        if collision is None:
            continue
        if not collision:
            observed["progress_noncollided"].append(progress)
        observed["safe_progress"].append(progress * (1 - collision))
        for penalty in LABEL_LAMBDAS:
            observed[f"penalized_progress_{penalty:g}"].append(progress - penalty * collision)
    return {k: {"value": float(np.mean(v)) if v else None, "n_episodes": len(v)} for k, v in observed.items()}


def summarize_labels(episodes_by_seed: dict) -> dict:
    per_seed = {str(seed): episode_labels(rows) for seed, rows in episodes_by_seed.items()}
    mean = {}
    for key in LABELS:
        stats = [labels[key] for labels in per_seed.values()]
        values = [s["value"] for s in stats]
        mean[key] = {"value": float(np.mean(values)) if values and all(v is not None for v in values) else None,
                     "n_episodes": sum(s["n_episodes"] for s in stats)}
    return {"per_seed": per_seed, "seed_mean": mean}


def study_labels(plan, summary, trials, replay_path: Path):
    """Fill missing label inputs only from scenario-matched archived replays."""
    cache = read_json(replay_path) if replay_path.is_file() else {}
    result = {}
    for reward in plan["rewards"]:
        code = reward["code_hash"]
        episodes = {}
        for seed in plan["train_seeds"]:
            rows = trials[code, seed]["episodes"]
            missing = any(r.get(field) is None for r in rows for field in ("progress", "collision", "success", "timeout"))
            if missing and (replay := cache.get(f"{code}:{seed}")) is not None:
                check_scenarios(replay, summary["matched_scenario_hashes"])
                rows = [{**original, **{k: new[k] for k in ("progress", "collision", "success", "timeout")
                                       if original.get(k) is None and new.get(k) is not None}}
                        for original, new in zip(rows, replay)]
            episodes[seed] = rows
        result[code] = summarize_labels(episodes)
    return result


def sac_args(steps: int):
    return SimpleNamespace(
        task_name="circle-crossing-v0", train_max_steps=steps, sac_h10=True, use_wandb=False,
        train_num=1, eval_num=1, vec_env="dummy", max_episode_steps=200, eval_freq=steps,
        n_eval_episodes=1, sub_reward_eval_mult=2, torch_threads=4, trajectory_num=0,
        benchmark_name="crowdnav",
    )


def evaluate_checkpoint(checkpoint: Path, steps: int, hashes):
    """Replay the pilot's deterministic flat SAC validation, recording length as well."""
    import torch
    from stable_baselines3 import SAC
    from code_generation.self_reflection.crowdnav_env_utils import make_env

    os.environ.update(CARD_GST="0", CARD_HUMAN_NUM="10", CARD_SAC_NORM_REWARD="1")
    args = sac_args(steps)
    torch.set_num_threads(args.torch_threads)
    model = SAC.load(str(checkpoint), device="cpu")
    if model.num_timesteps != steps:
        raise ValueError(f"Wrong training budget in {checkpoint}: {model.num_timesteps}")
    env = make_env(args, seed=0, max_episode_steps=args.max_episode_steps, is_eval=True)()
    try:
        base = env.unwrapped
        if base.config.sim.human_num != 10 or base.config.sim.predict_method != "none":
            raise ValueError("Replay environment is not flat H10 without a predictor.")
        base.sim.phase = "val"
        base.sim.case_counter["val"] = 0
        original_reward = base.sim.calc_reward

        def flat_reward(action, danger_zone="circle"):
            # Flat SAC has no future trajectories; retain the original pilot's clearance rule.
            return original_reward(action, danger_zone="circle")

        base.sim.calc_reward = flat_reward
        rows = []
        for case, expected_hash in enumerate(hashes):
            obs = env.reset()
            scene = hashlib.sha256(obs.tobytes()).hexdigest()
            if base.sim.rand_seed != case or scene != expected_hash:
                raise ValueError(f"Validation case {case} does not match the original study.")
            start = float(np.linalg.norm(obs[:2] - obs[4:6]))
            done, length = False, 0
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, done, info = env.step(action)
                length += 1
            end = float(np.linalg.norm(obs[:2] - obs[4:6]))
            rows.append({
                "case": case, "initial_state_hash": scene, "success": int(info["success"]),
                "collision": int(info["collided"]), "timeout": int(info["timeout"]),
                "progress": (start - end) / max(start, 1e-9), "episode_length": length,
            })
        check_scenarios(rows, hashes)
        return rows
    finally:
        env.close()


def replay_missing(trials, hashes, path: Path, *, allow_evaluation=True):
    cache = read_json(path) if path.is_file() else {}
    for (code_hash, seed), trial in sorted(trials.items()):
        if len(episode_means(trial["episodes"])) == len(EPISODE_FIELDS):
            continue
        key = f"{code_hash}:{seed}"
        rows = cache.get(key)
        if rows is None:
            if not allow_evaluation:
                continue
            rows = evaluate_checkpoint(ROOT / trial["checkpoint"], trial["budget_steps"], hashes)
        check_scenarios(rows, hashes)
        if any(not isinstance(r.get("episode_length"), int) or not 1 <= r["episode_length"] <= 200 for r in rows):
            raise ValueError(f"Missing or invalid replay episode length for {key}.")
        for original, replay in zip(trial["episodes"], rows):
            for field in EPISODE_FIELDS.values():
                if field in original and not np.isclose(original[field], replay[field], rtol=0, atol=1e-7):
                    raise ValueError(f"Replay differs from original {field} for {key}, case {original['case']}.")
        if key not in cache:
            cache[key] = rows
            write_json(path, cache)
        trial["episodes"] = rows
        print(f"Verified replay {key[:16]}, seed {seed} ({len(cache)}/{len(trials)}).", flush=True)


def correlate(left, right, *, n_boot=2000, seed=0):
    """Spearman and Kendall tau-b with paired candidate-bootstrap percentile intervals."""
    x, y = (np.asarray([np.nan if v is None else v for v in a], dtype=float) for a in (left, right))
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    result = {"n": len(x), **{k: {"value": None, "p": None, "ci95": None} for k in ("spearman", "kendall")}}
    if len(x) < 3 or not np.ptp(x) or not np.ptp(y):
        return result
    indices = np.random.default_rng(seed).integers(0, len(x), (n_boot, len(x)))
    ranked = [rankdata(a[indices], axis=1) for a in (x, y)]
    xr, yr = [a - a.mean(axis=1, keepdims=True) for a in ranked]
    rank_den = np.linalg.norm(xr, axis=1) * np.linalg.norm(yr, axis=1)
    a, b = np.triu_indices(len(x), k=1)
    xs, ys = [np.sign(v[indices[:, a]] - v[indices[:, b]]) for v in (x, y)]
    tau_den = np.sqrt(np.count_nonzero(xs, axis=1) * np.count_nonzero(ys, axis=1))
    for name, stat, numer, denom in (
        ("spearman", spearmanr(x, y), (xr * yr).sum(axis=1), rank_den),
        ("kendall", kendalltau(x, y), (xs * ys).sum(axis=1), tau_den),
    ):
        keep = denom > 0
        ci = np.quantile(numer[keep] / denom[keep], [0.025, 0.975]).tolist() if keep.any() else None
        result[name] = {"value": float(stat.statistic),
                        "p": float(stat.pvalue) if np.isfinite(stat.pvalue) else None, "ci95": ci}
    return result


def benjamini_hochberg(p_values):
    """Adjust defined p-values as one family and retain the input order."""
    defined = sorted((float(p), i) for i, p in enumerate(p_values) if p is not None and np.isfinite(p))
    adjusted = [None] * len(p_values)
    upper = 1.0
    for rank in range(len(defined), 0, -1):
        p, i = defined[rank - 1]
        upper = min(upper, p * len(defined) / rank)
        adjusted[i] = upper
    return adjusted


def _grouped_pairs(x, y, groups):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    groups = np.asarray(groups, dtype=object)
    if x.ndim != 1 or x.shape != y.shape or x.shape != groups.shape:
        raise ValueError("x, y, and groups must be aligned one-dimensional vectors.")
    if any(g is None or (isinstance(g, (float, np.floating)) and not np.isfinite(g))
           or not str(g).strip() for g in groups):
        raise ValueError("A candidate has no group ID.")
    valid = np.isfinite(x) & np.isfinite(y)
    return x[valid], y[valid], groups[valid].astype(str)


def _rank_values(x, y):
    if len(x) < 3 or not np.ptp(x) or not np.ptp(y):
        return None, None
    return float(spearmanr(x, y).statistic), float(kendalltau(x, y).statistic)


def cluster_resamples(groups, n_boot: int, seed: int):
    """Yield unique bootstrap index vectors and their draw frequencies."""
    from collections import Counter

    if n_boot < 1:
        raise ValueError("n_boot must be positive.")
    groups = np.asarray(groups)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    if not members:
        return
    draws = np.random.default_rng(seed).integers(len(members), size=(n_boot, len(members)))
    for draw, count in Counter(tuple(sorted(d)) for d in draws).items():
        yield np.concatenate([members[i] for i in draw]), count


def permute_within_groups(values, groups, n_perm: int, seed: int):
    """Return a matrix of independently permuted rows within archive blocks."""
    if n_perm < 1:
        raise ValueError("n_perm must be positive.")
    groups = np.asarray(groups)
    permutations = np.broadcast_to(values, (n_perm, len(values))).copy()
    rng = np.random.default_rng(seed)
    for group in np.unique(groups):
        mask = groups == group
        permutations[:, mask] = rng.permuted(permutations[:, mask], axis=1)
    return permutations


def cluster_bootstrap_correlation(x, y, groups, n_boot: int, seed: int) -> dict:
    """Resample intact groups with replacement; discard draws with undefined ranks."""
    if n_boot < 1:
        raise ValueError("n_boot must be positive.")
    x, y, groups = _grouped_pairs(x, y, groups)
    values = []
    for idx, count in cluster_resamples(groups, n_boot, seed):
        point = _rank_values(x[idx], y[idx])
        if point[0] is not None:
            values.extend([point] * count)
    point = _rank_values(x, y)
    return {
        "n": len(x), "n_groups": len(np.unique(groups)), "n_boot": n_boot, "seed": seed,
        "skipped": n_boot - len(values),
        **{name: {"value": point[i], "ci95": np.quantile(np.asarray(values)[:, i], [0.025, 0.975]).tolist()
                  if values else None} for i, name in enumerate(("spearman", "kendall"))},
    }


def grouped_permutation_pvalue(x, y, groups, n_perm: int, seed: int) -> float | None:
    """Two-sided Spearman test conditional on the within-group label multisets."""
    if n_perm < 1:
        raise ValueError("n_perm must be positive.")
    x, y, groups = _grouped_pairs(x, y, groups)
    if len(x) < 3 or not np.ptp(x) or not np.ptp(y):
        return None
    xr, yr = [v - np.mean(v) for v in (rankdata(x), rankdata(y))]
    permutations = permute_within_groups(yr, groups, n_perm, seed)
    # Rank norms are fixed across permutations, so absolute dot products suffice.
    extreme = np.count_nonzero(np.abs(permutations @ xr) >= abs(yr @ xr) - 1e-12)
    return float((1 + extreme) / (1 + n_perm))


def within_group_correlation(x, y, groups) -> dict:
    """Report per-group Spearman and its arithmetic mean weighted by valid group size."""
    x, y, groups = _grouped_pairs(x, y, groups)
    rows = {}
    for g in np.unique(groups):
        mask = groups == g
        rows[g] = {"n": int(mask.sum()), "rho": _rank_values(x[mask], y[mask])[0]}
    valid = [r for r in rows.values() if r["rho"] is not None]
    size = sum(r["n"] for r in valid)
    return {"groups": rows, "included_n": size,
            "size_weighted_rho": sum(r["rho"] * r["n"] for r in valid) / size if size else None}


def proportional_metrics(metrics: dict) -> dict[str, list[str]]:
    """Map representatives to aliases with the same missingness and a constant nonzero ratio."""
    families = {}
    for key, raw in metrics.items():
        x = np.asarray(raw, dtype=float)
        for rep in families:
            y = np.asarray(metrics[rep], dtype=float)
            valid = np.isfinite(x)
            if not np.array_equal(valid, np.isfinite(y)) or valid.sum() < 3:
                continue
            a, b = x[valid], y[valid]
            if not np.ptp(a) or not np.ptp(b):
                continue
            i = np.argmax(np.abs(b))
            ratio = a[i] / b[i]
            if ratio and np.allclose(a, ratio * b, rtol=1e-12, atol=1e-12) and np.isclose(
                abs(np.corrcoef(a, b)[0, 1]), 1, rtol=0, atol=1e-12
            ):
                families[rep].append(key)
                break
        else:
            families[key] = []
    return families


def format_stat(stat):
    if stat["value"] is None:
        return "Undefined"
    ci = stat["ci95"]
    suffix = f" [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else ""
    return f"{stat['value']:.2f}{suffix}"
