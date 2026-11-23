#!/usr/bin/env python
"""Summarize saturation in archived Gate 1 candidate and reward zoo scores."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from card_plus.dataset.scoring import DEFAULT_GATE_WEIGHT_PROFILE, GATE_WEIGHT_PROFILES


_COMPONENT_WEIGHTS = dict(zip(
    ("offline_rank", "separation", "anti_hack", "intra_scenario"),
    (GATE_WEIGHT_PROFILES[DEFAULT_GATE_WEIGHT_PROFILE][key]
     for key in ("w_rank", "w_sep", "w_hack", "w_intra")),
))
_THRESHOLD = 0.99


def _finite(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def _composite_variance(rows):
    keys = ("composite", *_COMPONENT_WEIGHTS)
    complete = [[row[k] for k in keys] for row in rows if all(_finite(row.get(k)) for k in keys)]
    if not complete:
        return {"n": 0, "variance": None, "shares": None}
    scores, *components = np.asarray(complete, dtype=float).T
    if np.ptp(scores) == 0.0:
        return {"n": len(complete), "variance": 0.0, "shares": None}
    weights = np.array(list(_COMPONENT_WEIGHTS.values()))
    weighted = np.asarray(components) * (weights / weights.sum())[:, None]
    residual = scores - weighted.sum(axis=0)
    centered = scores - scores.mean()
    variance = float(np.mean(centered ** 2))
    terms = dict(zip(_COMPONENT_WEIGHTS, weighted))
    terms["residual"] = residual
    shares = {
        key: float(np.mean((term - term.mean()) * centered) / variance)
        for key, term in terms.items()
    }
    return {"n": len(complete), "variance": variance, "shares": shares}


def _summarize(rows):
    by_metric = {}
    for row in rows:
        for key, value in row.items():
            values = by_metric.setdefault(key, [])
            if _finite(value):
                values.append(value)
    metrics = {}
    for key, values in sorted(by_metric.items()):
        metrics[key] = {
            "n": len(values),
            "min": min(values, default=None),
            "max": max(values, default=None),
            "std": (float(np.std(values)) if min(values) != max(values) else 0.0) if values else None,
            "fraction_at_least_0_99": sum(v >= _THRESHOLD for v in values) / len(values) if values else None,
        }
    return {"n_rows": len(rows), "metrics": metrics, "composite_variance": _composite_variance(rows)}


def build_report(results: Path) -> dict:
    candidate_files = sorted(results.rglob("llm_candidates_*.json"))
    zoo_files = sorted(results.glob("reward_zoo*.json"))
    attempts, accepted, missing = [], [], []
    for path in candidate_files:
        batch = json.loads(path.read_text(encoding="utf-8-sig"))
        accepted_attempts = {(row["slot"], row["attempt"]): row for row in batch["accepted"]}
        for row in batch["all_attempts"]:
            slot, attempt = row["slot"], row["attempt"]
            accepted_row = accepted_attempts.get((slot, attempt))
            metrics = row.get("metrics") or (accepted_row or {}).get("metrics")
            if not metrics:
                name = f"dataset_gate_{batch['step']}_cand{slot}_try{attempt}.json"
                report_path = path.with_name(name)
                if report_path.is_file():
                    metrics = json.loads(report_path.read_text(encoding="utf-8-sig")).get("metrics")
                if not metrics:
                    missing.append(report_path.relative_to(results).as_posix())
            merged = {**(metrics or {}), "composite": row["composite"]}
            attempts.append(merged)
            if accepted_row is not None:
                accepted.append(merged)

    panels = {"all_attempts": _summarize(attempts), "accepted_attempts": _summarize(accepted)}
    for path in zoo_files:
        zoo = json.loads(path.read_text(encoding="utf-8-sig"))
        panels[path.name] = _summarize([
            reward.get("meta", {}).get("metrics") or {} for reward in zoo["rewards"]
        ])
    return {
        "threshold": _THRESHOLD,
        "candidate_files": [path.relative_to(results).as_posix() for path in candidate_files],
        "zoo_files": [path.name for path in zoo_files],
        "attempts_missing_gate_metrics": missing,
        "variance_method": (
            "On rows with all four finite components, share = covariance of each normalized "
            "legacy-weighted component with the recorded composite divided by variance of "
            "the recorded composite. Shares can be negative. The residual captures any "
            "difference between the recorded and reconstructed legacy composite. "
            "Shares are undefined when the composite is constant."
        ),
        "metric_method": (
            "Population standard deviations and threshold fractions use finite observations. "
            "Panels overlap and repeated reward code is counted as recorded."
        ),
        "panels": panels,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=_ROOT / "results")
    parser.add_argument("--out", type=Path, default=_ROOT / "results/gate_saturation.json")
    args = parser.parse_args()
    report = build_report(args.results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
