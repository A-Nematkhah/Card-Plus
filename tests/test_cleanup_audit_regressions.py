"""Exercise audit findings without an LLM or simulator rollout."""

import json
import subprocess
import sys

import numpy as np
import pytest

from card_plus import io_utils
from card_plus.config import CardPlusConfig
from card_plus.dataset import gate
from card_plus.dataset.rescore import PairAccuracy, RescoreReport
from card_plus.dataset.scoring import offline_rank_score
from card_plus.reward_utils import recompute_reward_on_traj, sparse_keys_from_pool
from card_plus.subreward_stats import compute_subreward_rows, format_subreward_stats_feedback


def test_progress_and_spearman_end_on_nonfinite_values():
    subprocess.run([
        sys.executable, "-c",
        "import sys, numpy as np\n"
        "from card_plus.progress import _roc_auc\n"
        "from card_plus.tpe_v2 import spearman_rho\n"
        "sys.modules['scipy.stats'] = None\n"
        "assert np.isnan(_roc_auc([0, np.nan], [0, 1]))\n"
        "assert spearman_rho([0, np.nan, 1], [0, 1, 2]) == 0.0\n"
        "assert np.isclose(spearman_rho([0, 0, 1], [0, 0, 2]), 1.0)\n",
    ], check=True, timeout=5)


def test_absent_episode_components_count_as_zero_steps():
    steps = {"obs": np.zeros((10, 7)), "rewards": np.zeros(10)}
    trajectories = [
        {**steps, "success": True, "sub_reward/bonus": np.eye(1, 10)[0]},
        {**steps, "success": False},
        {**steps, "success": False},
    ]
    rows, *_ = compute_subreward_rows(trajectories, CardPlusConfig())
    assert rows[0].mean_fail == 0.0
    assert rows[0].nz_frac == pytest.approx(1 / 30)
    assert sparse_keys_from_pool(
        [{"bonus": trajectories[0]["sub_reward/bonus"]}, {}, {}],
        0.05, step_counts=[10, 10, 10],
    ) == ["bonus"]


def test_subreward_feedback_counts_each_header_line():
    feedback = format_subreward_stats_feedback(
        [], CardPlusConfig(max_feedback_lines=1), header_note="Skipped RL.",
    )
    assert len(feedback.splitlines()) == 1


def test_reward_body_type_error_is_not_retried():
    calls = []

    def reward(*, action, obs, pre_obs):
        calls.append(action)
        raise TypeError("original reward failure")

    with pytest.raises(TypeError, match="original reward failure"):
        recompute_reward_on_traj(
            reward, {"actions": [0], "obs": [0]}, benchmark_name="crowdnav",
        )
    assert calls == [0]


def test_gate_feedback_displays_actual_threshold_gap():
    result = gate.DatasetGateResult(
        True, False, "gate", 0.8, [], RescoreReport(1, 0, {}, 0),
        {"gap_success_collided": 50, "floor_gap_success_collided": 0.15},
    )
    assert "success/collided gap_to_floor=0.1500" in result.feedback_text()


def test_gate_invalidates_same_path_judge(tmp_path):
    judge = tmp_path / "judge.json"
    judge.write_text('{"bias": 1}', encoding="utf-8")
    assert gate._load_judge_cached(str(judge)).bias == 1
    judge.write_text('{"bias": 2}', encoding="utf-8")
    assert gate._load_judge_cached(str(judge)).bias == 2


def test_split_changes_invalidate_gate_cache_without_affecting_all_split(tmp_path):
    split = tmp_path / "scenario_split.json"
    split.write_text('{"train": ["a"], "val": ["b"]}', encoding="utf-8")
    all_config = gate.DatasetGateConfig(True, str(tmp_path))
    train_config = gate.DatasetGateConfig(True, str(tmp_path), dataset_split="train")
    all_fingerprint = gate._gate_fingerprint(all_config, "reward")
    train_fingerprint = gate._gate_fingerprint(train_config, "reward")
    split.write_text('{"train": ["b"], "val": ["a"]}', encoding="utf-8")
    assert gate._gate_fingerprint(all_config, "reward") == all_fingerprint
    assert gate._gate_fingerprint(train_config, "reward") != train_fingerprint


def test_first_gate_report_uses_the_split_created_during_evaluation(tmp_path):
    cfg = gate.DatasetGateConfig(True, str(tmp_path), dataset_split="train")
    reward = "def compute_dense_reward(action, obs):\n    return 0.0\n"
    gate.run_dataset_gate(cfg, reward_code=reward, run_dir=tmp_path)
    assert (tmp_path / "scenario_split.json").is_file()
    report = gate.load_dataset_gate_result_json(
        tmp_path / "dataset_gate.json", cfg=cfg, reward_code=reward,
    )
    assert report is not None


def test_no_weight_for_available_rank_metrics():
    report = RescoreReport(
        2, 0, {}, float("nan"),
        pair_accuracies=[PairAccuracy("success/collided", 1, 1.0)],
    )
    assert offline_rank_score(report, w_success_collided=0.0) == 0.0


def test_failed_gate_report_publication_preserves_previous_report(tmp_path, monkeypatch):
    previous = tmp_path / "dataset_gate.json"
    previous.write_text(json.dumps({"old": True}), encoding="utf-8")

    def interrupted(*args):
        raise OSError("interrupted")

    monkeypatch.setattr(io_utils.os, "replace", interrupted)
    result = gate.DatasetGateResult(True, False, "gate", 0.8, [], RescoreReport(1, 0, {}, 0), {})
    with pytest.raises(OSError, match="interrupted"):
        gate.write_dataset_gate_report(result, tmp_path)
    assert json.loads(previous.read_text(encoding="utf-8")) == {"old": True}
    assert list(tmp_path.iterdir()) == [previous]


@pytest.mark.parametrize("policies, error, message", [
    (["sac"], SystemExit, "sac-path"),
    (["flee", "flee_human"], ValueError, "Duplicate policy run"),
])
def test_collect_rejects_invalid_jobs_before_replacing_episodes(
    tmp_path, monkeypatch, policies, error, message,
):
    from card_plus.dataset import collect

    previous = tmp_path / "episodes" / "previous.pkl"
    previous.parent.mkdir()
    previous.write_bytes(b"old episode")
    monkeypatch.setattr(collect, "build_stratified_manifest", lambda *a, **k: [])
    with pytest.raises(error, match=message):
        collect.collect(tmp_path, policies=policies)
    assert previous.read_bytes() == b"old episode"
