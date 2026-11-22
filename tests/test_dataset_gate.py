"""Dataset keep-gate thresholds (no simulator / no full dataset load)."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict

from card_plus.dataset.gate import (
    DatasetGateThresholds, add_dataset_gate_arguments, dataset_gate_from_args,
    evaluate_pair_floors, run_dataset_gate,
)
from card_plus.dataset.rescore import PairAccuracy, RescoreReport


def _report(a: float, b: float, c: float, auc: float) -> RescoreReport:
    return RescoreReport(
        n_episodes=10,
        mean_return=0.0,
        outcome_counts={"success": 4, "collided": 3, "timeout": 3},
        progress_auc=auc,
        tpe_v1_rate=0.5,
        pair_accuracies=[
            PairAccuracy("success/collided", 12, a),
            PairAccuracy("success/timeout", 12, b),
            PairAccuracy("timeout/collided", 9, c),
        ],
    )


def test_gt_like_metrics_keep():
    keep, reasons, score, _ = evaluate_pair_floors(_report(1.0, 1.0, 1.0, 1.0))
    assert keep is True
    assert reasons == []
    assert score >= 0.75


def test_sparse_hacking_rejected_by_timeout_collided():
    keep, reasons, _, _ = evaluate_pair_floors(_report(1.0, 1.0, 0.0, 1.0))
    assert keep is False
    assert any("timeout/collided" in r for r in reasons)


def test_progress_like_rejected_by_timeout_collided():
    keep, reasons, _, _ = evaluate_pair_floors(_report(0.99, 0.99, 0.39, 0.99))
    assert keep is False
    assert any("timeout/collided" in r for r in reasons)


def test_specific0_borderline_passes_optimal_thresholds():
    # Observed smoke LLM reward on crowdnav_ds_v1
    keep, reasons, score, metrics = evaluate_pair_floors(
        _report(0.9248, 0.8662, 0.6710, 0.8789)
    )
    assert keep is True, reasons
    assert metrics["offline_rank"] == score
    assert score >= 0.75


def test_custom_harder_timeout_collided_floor():
    th = DatasetGateThresholds(min_timeout_collided=0.70)
    keep, reasons, _, _ = evaluate_pair_floors(_report(0.92, 0.87, 0.67, 0.88), th)
    assert keep is False
    assert any("timeout/collided" in r for r in reasons)


def test_cli_defaults_preserve_gate_settings_fingerprint(tmp_path):
    parser = argparse.ArgumentParser()
    add_dataset_gate_arguments(parser)
    cfg = dataset_gate_from_args(parser.parse_args([
        "--use_dataset_rescore", "--dataset_path", str(tmp_path),
    ]))
    old_settings = {
        "thresholds": {
            "min_success_collided": 0.85, "min_success_timeout": 0.80,
            "min_timeout_collided": 0.60, "min_progress_auc": 0.75,
            "min_composite": 0.75, "min_offline_rank": 0.75, "min_anti_hack": 0.65,
            "min_separation": 0.70, "w_success_collided": 0.35,
            "w_success_timeout": 0.25, "w_timeout_collided": 0.25, "w_progress_auc": 0.15,
        },
        "tpe_v1_threshold": 0.8,
    }
    assert asdict(cfg.thresholds) == {
        k: v for k, v in old_settings["thresholds"].items() if k != "min_offline_rank"
    }
    result = run_dataset_gate(cfg, reward_code="def compute_dense_reward(action, obs):\n    return 0.0\n")
    assert result.fingerprint["settings"] == hashlib.sha256(
        json.dumps(old_settings, sort_keys=True).encode("utf-8")
    ).hexdigest()
