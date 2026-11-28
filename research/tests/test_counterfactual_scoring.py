import numpy as np
import pytest

from research.gate1_v3.offline_benchmark.cps_data import audit_counts, audit_dataset
from research.gate1_v3.offline_benchmark.cps_scoring import (
    comparison, macro, online_comparison, ranking_overlap, top_mass, total, transition_rewards,
)


def test_frozen_label_audit_is_reward_independent():
    protocol, _, rows, payloads, labels = audit_dataset()
    counts = audit_counts(rows, labels, protocol)
    assert sum(len(a["action"]) for a in payloads.values()) == 570
    assert len({(p["left"], p["right"]) for p in labels}) == 90
    assert counts["1"]["branch_outcomes"]["sim_collision"] == 6
    assert counts["1"]["branch_outcomes"]["geometric_overlap"] == 8
    assert counts["20"]["branch_outcomes"]["success"] == 0
    assert counts["20"]["labels"] == {"preferred": 19, "dispreferred": 35, "tie": 18, "uncertain": 18}
    assert counts["20"]["unequal_pairs"] == 8


def test_macro_weights_anchors_and_scenarios_equally():
    a, b, c = ({"scenario": s, "anchor": i} for s, i in (("x", "a"), ("x", "b"), ("y", "c")))
    result = macro([(a, 1)] * 10 + [(b, 0), (c, 0)])
    assert result == {"value": 0.25, "scenarios": {"x": 0.5, "y": 0}, "anchors": 3, "pairs": 12}
    assert macro([])["value"] is None


def test_return_ties_and_duration_shift_are_explicit():
    assert total([1, 2], 0.99) == 2.98
    assert total([1, 2], 0.99, omit_terminal=True) == 1
    assert total([1, None], 0.99) is None
    assert comparison(0.0, 1e-8, 1e-8)["prediction"] == 0
    assert comparison(0.0, 1e-7, 1e-8)["prediction"] == -1
    assert comparison(total([1], 0.99, offset=1), total([1, 0], 0.99, offset=1), 1e-8)["prediction"] == -1


def test_executor_sets_pre_obs_and_reports_nonfinite_output():
    payloads = {"a": {"pre_obs": np.array([[1.0], [1e308]]), "action": np.zeros((2, 2)),
                      "next_obs": np.array([[3.0], [0.0]])}}
    source = "def compute_dense_reward(self, action, obs):\n    return (obs[0] - self.pre_obs[0]) * 2.0\n"
    with np.errstate(over="ignore"):
        result = transition_rewards(source, payloads)
    assert result["branches"]["a"]["values"] == [4.0, None]
    assert "non-finite" in result["branches"]["a"]["errors"][0]["error"]


def test_top_k_ties_and_safety_empty_or_guaranteed():
    scores = {"a": 2.0, "b": 2.0, "c": 0.0}
    mass = top_mass(scores, 1)
    assert mass == {"a": 0.5, "b": 0.5}
    assert ranking_overlap(mass, {"a": 1.0}) == {"expected_overlap": 0.5, "recall": 0.5}
    assert ranking_overlap({}, mass)["recall"] is None
    trials = {r: [{"metrics": {"success_rate": 0.2 if r == "c" else 0.5,
                               "collision_rate": 0.20, "mean_progress": 0.3}}] for r in scores}
    result = online_comparison(scores, trials, 1, 0.10)["safety_constrained"]
    assert result["status"] == "empty_feasible_oracle" and result["regret"] is None
    result = online_comparison(scores, trials, 1, 0.20)["safety_constrained"]
    assert result["expected_feasible_shortlist_count"] == pytest.approx(1)
    assert result["regret"] == 0
