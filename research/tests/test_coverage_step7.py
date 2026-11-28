from pathlib import Path

import pytest

from research.gate1_v3.coverage_step7 import panel
from research.gate1_v3.coverage_step7.collect import COLLECTION, HERE, admitted_scenarios, frozen
from research.gate1_v3.coverage_step7.score import grouping, score_pairs


def test_archive_keeps_development_anchors_grouped():
    manifest, rules, anchors, arrays = panel.audit_panel(HERE / "dataset.v1")
    pairs = panel.pair_labels(manifest, rules, anchors, arrays)
    groups = grouping(pairs, rules)
    assert len(manifest["scenarios"]) == 8
    assert all(g["matched_duration"] + g["unequal_duration"] == g["pairs"] for g in groups.values())
    assert len({p["scenario"] for p in pairs}) == 8
    assert all(p["common_duration"] == min(p["durations"]) for p in pairs)
    assert all(p["label"]["goal"] == "uncertain" for p in pairs if "censored" in p["completion"])
    assert Path(HERE / "collection.v1.json.sha256").is_file()


def test_locked_effective_seeds_rejected_before_simulation():
    config, _ = frozen(COLLECTION)
    with pytest.raises(ValueError, match="Development admission failed"):
        admitted_scenarios({**config, "nominal_seed": 2999000})


def test_completion_retains_censoring_and_terminal_failure_types():
    assert panel.goal_preference("arrival", "censored") == "uncertain"
    assert panel.goal_preference("arrival", "incomplete") == "uncertain"
    assert panel.goal_preference("arrival", "timeout") == "preferred"
    assert panel.goal_preference("collision", "arrival") == "dispreferred"
    assert panel.goal_preference("collision", "timeout") == "uncertain"
    assert panel.goal_preference("arrival", "arrival") == "tie"


def test_short_but_nonzero_paths_keep_their_observed_efficiency():
    rules = {"stall_progress_m": 0.05, "stall_path_m": 0.15}
    assert panel.progress_indicators({"goal_progress_m": 0.08, "path_length_m": 0.10}, rules) == (
        0.08, pytest.approx(0.8), False,
    )


def test_additive_offset_cancels_only_on_common_exposure():
    r = {"gamma": 0.99, "reward_tie_tolerance": 1e-8, "sensitivity": {"offsets": [1], "scales": [10]}}
    raw = {"branches": {"a": {"values": [0.25]}, "b": {"values": [0.0, 0.0]}}}
    pair = {"left": "a", "right": "b", "durations": [1, 2], "common_duration": 1, "native_terminal_steps": [1, 2]}
    _, primary, alternatives = score_pairs(raw, [pair], r, "safety")[0]
    assert primary["prediction"] == alternatives["offset_1"]["prediction"] == 1
    assert alternatives["equal_length_only"]["prediction"] is None
    _, primary, alternatives = score_pairs(raw, [pair], r, "goal")[0]
    assert primary["prediction"] == 1 and alternatives["offset_1"]["prediction"] == -1
    assert alternatives["remove_native_terminal_reward"]["prediction"] == 0
