"""Gate helpers: JSON-safe dumps and static short-circuit."""

import json
from pathlib import Path
import shutil

import pytest

from card_plus.io_utils import json_safe
from card_plus.dataset.gate import (
    DatasetGateConfig, load_dataset_gate_result_json, run_dataset_gate,
)
from card_plus.dataset import gate
from card_plus.dataset.anti_hack_probes import AntiHackProbeResult
from card_plus.dataset.rescore import PairAccuracy, RescoreReport


def test_json_safe_replaces_nan_inf():
    payload = {"a": float("nan"), "b": float("inf"), "c": {"d": -float("inf")}, "e": 1.5}
    out = json_safe(payload)
    assert out["a"] is None
    assert out["b"] is None
    assert out["c"]["d"] is None
    assert out["e"] == 1.5


def test_static_fail_short_circuits_without_dataset(tmp_path):
    # Empty dataset path would fail; create a fake dir so enabled=True then static fails first.
    ds = tmp_path / "ds"
    ds.mkdir()
    cfg = DatasetGateConfig(
        use_dataset_rescore=True,
        dataset_path=str(ds),
        dataset_mode="gate",
    )
    farm = """
def compute_dense_reward(self, action, obs):
    r_clearance = 0.1 * obs[7]
    return r_clearance, {"clearance": r_clearance}
"""
    result = run_dataset_gate(cfg, reward_code=farm, run_dir=str(tmp_path), step=0)
    assert result is not None
    assert result.keep is False
    assert any("static:" in r for r in result.reasons)
    assert result.composite == 0.0


@pytest.mark.parametrize("expression", ["1 / 0", "1e309", "1e308", "0.0, {'progress': 1e309}"])
def test_gate_rejects_reward_that_cannot_score_episode(tmp_path, expression):
    dataset = Path(__file__).resolve().parents[1] / "results/datasets/crowdnav_ds_v1"
    row = json.loads((dataset / "index.json").read_text(encoding="utf-8"))[0]
    episode_path = tmp_path / row["path"]
    episode_path.parent.mkdir()
    shutil.copyfile(dataset / row["path"], episode_path)
    (tmp_path / "index.json").write_text(json.dumps([row]), encoding="utf-8")
    cfg = DatasetGateConfig(True, str(tmp_path))
    code = f"def compute_dense_reward(action, obs):\n    return {expression}\n"

    result = run_dataset_gate(cfg, reward_code=code)

    assert not result.keep
    assert result.skip_rl
    assert any(reason.startswith("runtime:") for reason in result.reasons)


@pytest.mark.parametrize("payload", [[], {"keep": "false"}, {"keep": True, "metrics": [1]}])
def test_malformed_gate_report_is_a_cache_miss(tmp_path, payload):
    path = tmp_path / "gate.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert load_dataset_gate_result_json(path) is None


@pytest.mark.parametrize(("saved", "requested", "skip_rl"), [
    ("warn", "gate", True),
    ("gate", "warn", False),
])
def test_reloaded_rejection_respects_requested_mode(tmp_path, saved, requested, skip_rl):
    path = tmp_path / "gate.json"
    path.write_text(json.dumps({"mode": saved, "keep": False, "skip_rl": saved == "gate"}))

    result = load_dataset_gate_result_json(path, mode=requested)

    assert result.mode == requested
    assert result.skip_rl == skip_rl


def test_calibrated_gate_uses_configured_rank_weights(tmp_path, monkeypatch):
    report = RescoreReport(
        3, 0.0, {}, 0.8, pair_accuracies=[
            PairAccuracy("success/collided", 1, 1.0),
            PairAccuracy("success/timeout", 1, 0.8),
            PairAccuracy("timeout/collided", 1, 0.6),
        ],
    )
    monkeypatch.setattr(gate, "_load_episodes_cached", lambda path, digest: ([], []))
    monkeypatch.setattr(gate, "rescore_episodes_detailed", lambda *args, **kwargs: (report, [], []))
    monkeypatch.setattr(gate, "run_anti_hack_probes", lambda fn: AntiHackProbeResult(True, [], {}))
    cfg = DatasetGateConfig(True, str(tmp_path))
    cfg.thresholds.w_success_collided = 1.0
    cfg.thresholds.w_success_timeout = 0.0
    cfg.thresholds.w_timeout_collided = 0.0
    cfg.thresholds.w_progress_auc = 0.0

    result = run_dataset_gate(cfg, reward_code="def compute_dense_reward(action, obs):\n    return 0.0\n")

    assert result.metrics["offline_rank"] == 1.0
