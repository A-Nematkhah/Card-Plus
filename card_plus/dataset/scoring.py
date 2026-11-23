"""Calibrated CrowdNav reward scoring (not just offline rank accuracy).

Pairwise ranking on fixed policies often sits at 0.96–1.0 even for rewards that
fail online. This module builds a composite that also rewards:
  - **separation strength**: how large mean(success) is vs fail (Cohen-like soft gap)
  - **anti-hack margins**: progress/success must beat flee and orbit probes
  - **intra-scenario ranking**: within each scenario, reward order should match
    success≻timeout≻collision (and shorter success preferred) — EvoNav-style

``offline_rank`` is the old weighted pair/AUC score (kept for diagnostics).
``composite`` mixes rank + separation + anti-hack + intra so scores spread out.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from card_plus.dataset.labels import label_episode
from card_plus.dataset.rescore import RescoreReport
from card_plus.dataset.schema import Episode
from card_plus.stats_utils import average_ranks

DEFAULT_GATE_WEIGHT_PROFILE = "legacy_effective"
GATE_WEIGHT_PROFILES = {
    DEFAULT_GATE_WEIGHT_PROFILE: dict(w_rank=0.10, w_sep=0.30, w_hack=0.30, w_intra=0.30),
    "v2": dict(w_rank=0.05, w_sep=0.15, w_hack=0.65, w_intra=0.15),
}

_OUTCOME_RANK = {
    "success": 3.0,
    "timeout": 2.0,
    "truncated": 1.0,
    "collided": 0.0,
    "unknown": -1.0,
}


def _sigmoid(z: float) -> float:
    z = float(np.clip(z, -20.0, 20.0))
    return float(1.0 / (1.0 + math.exp(-z)))


def soft_gap_score(mean_better: float, mean_worse: float, scale: float) -> float:
    """Map mean_better - mean_worse into (0, 1); 0.5 when equal."""
    s = max(float(scale), 1e-3)
    return _sigmoid((float(mean_better) - float(mean_worse)) / s)


def outcome_group_means(
    episodes: Sequence[Episode],
    returns: Sequence[float],
) -> Dict[str, float]:
    buckets: Dict[str, List[float]] = {}
    for ep, r in zip(episodes, returns):
        outcome = (ep.labels or label_episode(ep)).outcome
        buckets.setdefault(str(outcome), []).append(float(r))
    return {k: float(np.mean(v)) for k, v in buckets.items() if v}


def separation_scores(
    episodes: Sequence[Episode],
    returns: Sequence[float],
    *,
    scale_shrink: float = 0.35,
) -> Dict[str, float]:
    """Soft separation of outcome mean returns.

    ``scale_shrink < 1`` makes the sigmoid steeper so modest mean-gaps no longer
    all collapse near ~0.7 (better discrimination across candidates).
    """
    rets = np.asarray(list(returns), dtype=np.float64)
    scale = float(np.std(rets)) if rets.size > 1 else 1.0
    if scale < 1e-6:
        scale = max(float(np.mean(np.abs(rets))), 1.0)
    scale = max(scale * float(scale_shrink), 1e-3)
    means = outcome_group_means(episodes, returns)
    out: Dict[str, float] = {
        "return_std": float(np.std(rets)) if rets.size > 1 else 0.0,
        "sep_scale": scale,
        "mean_success": means.get("success", float("nan")),
        "mean_collided": means.get("collided", float("nan")),
        "mean_timeout": means.get("timeout", float("nan")),
    }
    if "success" in means and "collided" in means:
        out["sep_success_collided"] = soft_gap_score(
            means["success"], means["collided"], scale
        )
        out["gap_success_collided"] = float(means["success"] - means["collided"])
    else:
        out["sep_success_collided"] = float("nan")
        out["gap_success_collided"] = float("nan")
    if "success" in means and "timeout" in means:
        out["sep_success_timeout"] = soft_gap_score(
            means["success"], means["timeout"], scale
        )
        out["gap_success_timeout"] = float(means["success"] - means["timeout"])
    else:
        out["sep_success_timeout"] = float("nan")
        out["gap_success_timeout"] = float("nan")
    if "timeout" in means and "collided" in means:
        out["sep_timeout_collided"] = soft_gap_score(
            means["timeout"], means["collided"], scale
        )
        out["gap_timeout_collided"] = float(means["timeout"] - means["collided"])
    else:
        out["sep_timeout_collided"] = float("nan")
        out["gap_timeout_collided"] = float("nan")

    vals = [
        out[k]
        for k in ("sep_success_collided", "sep_success_timeout", "sep_timeout_collided")
        if out[k] == out[k]
    ]
    out["separation"] = float(np.mean(vals)) if vals else 0.0
    return out


def rule_quality_score(ep: Episode) -> float:
    """Scalar preference for EvoNav-style within-scenario ranking.

    success ≻ timeout ≻ collision; among successes prefer shorter episodes;
    among failures prefer more goal progress.
    """
    lab = ep.labels or label_episode(ep)
    outcome = str(lab.outcome)
    base = float(_OUTCOME_RANK.get(outcome, -1.0))
    progress = float(getattr(lab, "progress", 0.0) or 0.0)
    t = max(int(ep.T), 1)
    if outcome == "success":
        return base * 1000.0 + progress * 10.0 - float(t)
    if outcome == "timeout":
        return base * 1000.0 + progress * 100.0 - 0.1 * float(t)
    return base * 1000.0 + progress * 50.0 - 0.05 * float(t)


def _correlate_ranks(rx: np.ndarray, ry: np.ndarray) -> float:
    if float(np.std(rx)) < 1e-12 or float(np.std(ry)) < 1e-12:
        return 0.0
    corr = float(np.corrcoef(rx, ry)[0, 1])
    if corr != corr:
        return 0.0
    return corr


ScenarioReference = List[Tuple[np.ndarray, np.ndarray]]


def prepare_scenario_reference(episodes: Sequence[Episode]) -> ScenarioReference:
    """Group episode indices and compute the fixed, tie-aware reference ranks."""
    by_id: Dict[str, List[int]] = defaultdict(list)
    for index, ep in enumerate(episodes):
        sid = str(getattr(ep.scenario, "scenario_id", "") or "")
        if sid:
            by_id[sid].append(index)

    return [
        (np.asarray(indices), average_ranks(np.asarray(
            [rule_quality_score(episodes[index]) for index in indices], dtype=np.float64,
        )))
        for indices in by_id.values()
        if len(indices) >= 2
    ]


def intra_scenario_score(
    episodes: Sequence[Episode],
    returns: Sequence[float],
    *,
    reference: Optional[ScenarioReference] = None,
) -> Dict[str, float]:
    """Mean Spearman(rule ranks, reward ranks) within each scenario → [0, 1]."""
    if reference is None:
        reference = prepare_scenario_reference(episodes[:len(returns)])
    values = np.asarray(returns, dtype=np.float64)
    corrs = [
        _correlate_ranks(rule_ranks, average_ranks(values[indices]))
        for indices, rule_ranks in reference
    ]

    if not corrs:
        # Undefined without a scenario containing multiple episodes.
        return {
            "intra_scenario": float("nan"),
            "intra_spearman_raw": float("nan"),
            "intra_n_scenarios": 0.0,
        }
    raw = float(np.mean(corrs))
    # map [-1, 1] → [0, 1]
    mapped = 0.5 * (raw + 1.0)
    return {
        "intra_scenario": float(mapped),
        "intra_spearman_raw": raw,
        "intra_n_scenarios": float(len(corrs)),
    }


def anti_hack_score(probe_metrics: Mapping[str, float]) -> float:
    """Continuous anti-hack quality in (0, 1) from flee/orbit probe means."""
    progress = float(probe_metrics.get("progress_mean", 0.0))
    flee = float(probe_metrics.get("flee_mean", 0.0))
    orbit = float(probe_metrics.get("orbit_mean", 0.0))
    success = float(probe_metrics.get("success_mean", 0.0))
    scale = max(abs(progress), abs(flee), abs(orbit), abs(success), 0.5)
    # progress must beat flee/orbit; success must beat flee
    s_pf = soft_gap_score(progress, flee, scale)
    s_po = soft_gap_score(progress, orbit, scale)
    s_sf = soft_gap_score(success, flee, scale)
    # sum gap bonus: progress_sum > flee_sum
    psum = float(probe_metrics.get("progress_sum", 0.0))
    fsum = float(probe_metrics.get("flee_sum", 0.0))
    s_sum = soft_gap_score(psum, fsum, max(abs(psum), abs(fsum), 1.0))
    return float(0.35 * s_pf + 0.25 * s_po + 0.25 * s_sf + 0.15 * s_sum)


def offline_rank_score(
    report: RescoreReport,
    *,
    w_success_collided: float = 0.35,
    w_success_timeout: float = 0.25,
    w_timeout_collided: float = 0.25,
    w_progress_auc: float = 0.15,
) -> float:
    """Legacy weighted pair-accuracy + outcome-return AUC (often ~0.95–1.0).

    ``report.progress_auc`` is historically named but means outcome_return_auc.
    """
    pairs = {pa.pair: float(pa.accuracy) for pa in report.pair_accuracies if pa.n_pairs > 0}
    a = pairs.get("success/collided", float("nan"))
    b = pairs.get("success/timeout", float("nan"))
    c = pairs.get("timeout/collided", float("nan"))
    d = float(report.progress_auc)
    vals: List[float] = []
    weights: List[float] = []
    for v, w in (
        (a, w_success_collided),
        (b, w_success_timeout),
        (c, w_timeout_collided),
        (d, w_progress_auc),
    ):
        if v == v:
            vals.append(float(v))
            weights.append(float(w))
    total_weight = sum(weights)
    if not total_weight:
        return 0.0
    return float(sum(v * w for v, w in zip(vals, weights)) / total_weight)


def calibrated_composite(
    *,
    offline_rank: float,
    separation: float,
    anti_hack: float,
    intra_scenario: float = 0.0,
    weight_profile: str = "v2",
    w_rank: Optional[float] = None,
    w_sep: Optional[float] = None,
    w_hack: Optional[float] = None,
    w_intra: Optional[float] = None,
) -> float:
    """Mix signals so pairwise-only rewards cannot sit at ~1.0 forever.

    Rank weight is kept low because it saturates near 1.0; separation, anti-hack,
    and intra-scenario ranking provide most of the discrimination.

    NaN components are treated as 0.0 **without dropping their weight** so thin
    datasets (undefined intra) cannot inflate the composite by renormalizing.
    """
    profile = GATE_WEIGHT_PROFILES[weight_profile]
    parts = (
        (float(offline_rank), profile["w_rank"] if w_rank is None else float(w_rank)),
        (float(separation), profile["w_sep"] if w_sep is None else float(w_sep)),
        (float(anti_hack), profile["w_hack"] if w_hack is None else float(w_hack)),
        (float(intra_scenario), profile["w_intra"] if w_intra is None else float(w_intra)),
    )
    vals: List[tuple] = []
    for v, w in parts:
        if w <= 0:
            continue
        vals.append((0.0 if v != v else float(v), float(w)))
    if not vals:
        return 0.0
    return float(sum(v * w for v, w in vals) / sum(w for _, w in vals))


def build_calibrated_metrics(
    report: RescoreReport,
    episodes: Sequence[Episode],
    returns: Sequence[float],
    probe_metrics: Mapping[str, float],
    *,
    offline_rank: Optional[float] = None,
    scenario_reference: Optional[ScenarioReference] = None,
    weight_profile: str = DEFAULT_GATE_WEIGHT_PROFILE,
    w_rank: Optional[float] = None,
    w_sep: Optional[float] = None,
    w_hack: Optional[float] = None,
    w_intra: Optional[float] = None,
    learned_judge: Optional[Any] = None,
) -> Tuple[float, Dict[str, float]]:
    """Return composite (or optional learned judge score) and diagnostics."""
    rank = offline_rank_score(report) if offline_rank is None else offline_rank
    sep_map = separation_scores(episodes, returns)
    intra_map = intra_scenario_score(episodes, returns, reference=scenario_reference)
    hack = anti_hack_score(probe_metrics)
    sep = float(sep_map.get("separation", 0.0))
    intra = float(intra_map.get("intra_scenario", 0.0))
    metrics: Dict[str, float] = {
        "offline_rank": rank,
        "separation": sep,
        "anti_hack": hack,
        "intra_scenario": intra,
        "progress_auc": float(report.progress_auc),
        "tpe_v1_rate": float("nan")
        if report.tpe_v1_rate is None
        else float(report.tpe_v1_rate),
    }
    for pa in report.pair_accuracies:
        metrics[pa.pair] = float(pa.accuracy) if pa.n_pairs > 0 else float("nan")
    metrics.update({k: float(v) for k, v in sep_map.items()})
    metrics.update({k: float(v) for k, v in intra_map.items()})
    metrics.update({k: float(v) for k, v in probe_metrics.items()})
    linear = calibrated_composite(
        offline_rank=rank,
        separation=sep,
        anti_hack=hack,
        intra_scenario=intra,
        weight_profile=weight_profile,
        w_rank=w_rank,
        w_sep=w_sep,
        w_hack=w_hack,
        w_intra=w_intra,
    )
    if learned_judge is not None:
        raw = float(learned_judge.score_metrics(metrics))
        # Prefer bounded gate_score for keep/select; keep raw for diagnostics.
        if hasattr(learned_judge, "gate_score"):
            composite = float(learned_judge.gate_score(metrics))
        else:
            composite = raw
        metrics["composite_linear"] = float(linear)
        metrics["judge_raw"] = raw
    else:
        composite = float(linear)
    metrics["composite"] = float(composite)
    return composite, metrics
