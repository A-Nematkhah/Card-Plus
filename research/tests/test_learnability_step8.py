import numpy as np
import pytest

from research.gate1_v3.learnability_step8.evidence import frozen_spec
from research.gate1_v3.learnability_step8.history import compare_all
from research.gate1_v3.learnability_step8.signals import density, discrimination, matched_examples, terminal_mass
from research.gate1_v3.learnability_step8.targets import bellman


def test_constant_nonzero_rewards_have_zero_informative_support():
    spec, _ = frozen_spec()
    mask = np.array([True, True, False])
    constant = density([3, 3, 3], mask, spec)
    assert constant["constant"] and constant["nearly_constant"] and constant["nonzero"] == 1
    assert constant["effective_support"] == constant["nonterminal_deviation"] == 0
    shifted = density([4, 7, 8], mask, spec)
    unshifted = density([0, 3, 4], mask, spec)
    assert shifted["effective_support"] == unshifted["effective_support"] == 1
    assert shifted["nonzero"] > unshifted["nonzero"]
    assert density([np.nan, 0, 0], mask, spec)["invalid_rows"] == 1


def test_terminal_reward_measure_discounts_before_ablation():
    measured = terminal_mass([1, 2, -4], 0.5)
    assert measured["discounted_absolute_share"] == pytest.approx(1 / 3)
    assert measured["discounted_signed_return"] == 1
    assert measured["discounted_return_without_final"] == 2
    assert measured["discounted_removal_abs"] == 1
    assert terminal_mass([0, 0], 1)["discounted_absolute_share"] is None
    assert terminal_mass([np.inf, 0], 1) is None


def test_matched_discrimination_filters_duplicate_commands_and_reports_direction():
    spec, _ = frozen_spec()
    arrays = {key: {"pre_obs": np.zeros((1, 116)), "action": np.array([[action, 0.0]])}
              for key, action in (("a", 0.0), ("b", 1.0), ("c", 0.0))}
    pairs = [{"left": "a", "right": right, "window": 5, "label": {"safety": "preferred"},
              "anchor": "shared", "scenario": "one"} for right in ("b", "c")]
    rows = matched_examples(pairs, arrays, spec)
    out = discrimination({"branches": {"a": {"values": [0]}, "b": {"values": [3]}, "c": {"values": [0]}}},
                         rows, spec)["5/safety"]
    assert out["all_pairs"] == 2 and out["distinct_commands"] == 1
    assert out["immediate_abs_gap"]["value"] == 3 and out["immediate_direction_agreement"]["value"] == 0


def test_sac_target_masks_native_terminal_only():
    reward = np.array([2.0, 3.0, 4.0])
    bootstrap = np.array([10.0, 10.0, 10.0])
    terminals = np.array([1, 0, 0])  # collision, timeout, ongoing
    observed = bellman(reward, terminals, bootstrap, 0.99)
    np.testing.assert_allclose(observed, [2, 12.9, 13.9])
    np.testing.assert_allclose(bellman(reward + 5, terminals, bootstrap, 0.99) - observed, 5)


def test_random_expectation_and_empty_feasible_status():
    rewards = [{"reward_id": r, "family": r, "kind": kind} for r, kind in (("a", "llm"), ("b", "control"))]
    labels = {"a": {"collision_rate": 0.4}, "b": {"collision_rate": 0.8}}
    observed = compare_all({"constant": ({"a": 1, "b": 1}, None)}, labels, rewards, {"top_k": 1}, 0)
    assert observed["safety_constrained"] == {"status": "empty_feasible_set", "feasible_rewards": 0}
    assert observed["random_uniform_shortlist"]["all"]["collision_rate"]["expected_shortlist_mean"] == pytest.approx(0.6)
    result = observed["metrics"]["constant"]["correlation"]["collision_rate"]
    assert result["spearman"] is None and result["reason"] == "constant score or outcome"
