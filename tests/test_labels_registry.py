from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from card_plus.labels_registry import append_label, load_labels, summarize_eval


def test_registry_concurrent_deduplication_preserves_other_groups(tmp_path):
    path = tmp_path / "reward_labels.jsonl"
    row = {
        "code_hash": "abc", "run_dir": "sample", "step": 0, "slot": 1, "attempt": 2,
        "algo": "ppo", "human_num": 20, "dataset_digest": "digest", "budget_steps": 300,
        "seed": 1, "success_at_1": 0.5, "success_at_3": 1.0, "mean_progress": 0.7,
        "curve_slope_3": 0.25, "offline_metrics": {}, "source": "test",
    }
    with ThreadPoolExecutor(max_workers=4) as workers:
        inserted = list(workers.map(lambda _: append_label(row, path=path), range(6)))
    assert inserted.count(True) == 1
    assert append_label({**row, "human_num": 15}, path=path)
    assert append_label({**row, "seed": 2}, path=path)
    assert append_label({**row, "dataset_digest": "other"}, path=path)
    assert append_label({**row, "training_protocol": {"gst": True}}, path=path)
    assert [r["seed"] for r in load_labels("ppo", 20, path=path)] == [1, 2, 1, 1]
    assert len(load_labels("ppo", 15, path=path)) == 1
    with pytest.raises(ValueError, match="seed 0"):
        append_label({**row, "seed": 0}, path=path)


def test_eval_summary_uses_per_checkpoint_means_and_handles_padding():
    summary = summarize_eval({
        "successes": np.array([[0, 1, np.nan], [1, 1, np.nan], [1, 0, 1]]),
        "goal_progress": np.array([[0.1, 0.4, np.nan], [0.3, 0.5, np.nan], [0.8, 1.0, 0.9]]),
    })
    assert summary == pytest.approx({
        "success_at_1": 0.5,
        "success_at_3": 2 / 3,
        "curve_slope_3": 1 / 12,
        "mean_progress": 0.9,
    })
