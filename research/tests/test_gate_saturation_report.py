import json

import pytest

from research.scripts.gate_saturation_report import build_report


def test_saturation_uses_rejected_reports_and_tracks_missing_metrics(tmp_path):
    metrics = {
        "offline_rank": 1.0,
        "separation": 1.0,
        "anti_hack": 1.0,
        "intra_scenario": 0.0,
        "progress_auc": 1.0,
    }
    accepted = {"slot": 0, "attempt": 0, "composite": 0.7, "metrics": metrics}
    rejected = {"slot": 1, "attempt": 0, "composite": 0.4}
    missing = {"slot": 2, "attempt": 0, "composite": None}
    run = tmp_path / "runs" / "example"
    run.mkdir(parents=True)
    (run / "llm_candidates_0.json").write_text(json.dumps({
        "step": 0,
        "accepted": [accepted],
        "all_attempts": [accepted, rejected, missing],
    }), encoding="utf-8")
    (run / "dataset_gate_0_cand1_try0.json").write_text(json.dumps({
        "metrics": {**metrics, "anti_hack": 0.0, "progress_auc": float("nan")},
    }), encoding="utf-8")
    (tmp_path / "reward_zoo.json").write_text(json.dumps({
        "rewards": [{"meta": {"metrics": {**metrics, "composite": 0.7}}}, {"meta": {}}],
    }), encoding="utf-8")

    panels = build_report(tmp_path)["panels"]
    attempts = panels["all_attempts"]
    assert attempts["n_rows"] == 3
    assert attempts["metrics"]["composite"]["std"] == pytest.approx(0.15)
    assert attempts["metrics"]["progress_auc"]["n"] == 1
    assert attempts["metrics"]["progress_auc"]["fraction_at_least_0_99"] == 1.0
    shares = attempts["composite_variance"]
    assert shares["n"] == 2
    assert shares["shares"]["anti_hack"] == pytest.approx(1.0)
    assert shares["shares"]["offline_rank"] == 0.0
    assert panels["accepted_attempts"]["n_rows"] == 1
    assert panels["reward_zoo.json"]["metrics"]["progress_auc"]["n"] == 1
