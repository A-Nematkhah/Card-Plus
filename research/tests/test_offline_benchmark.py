import json
from pathlib import Path

import pytest

from research.gate1_v3.offline_benchmark.benchmark import (
    Cache, load_registry, parse_adapters, reject_overlap, verified_paths,
)
from research.gate1_v3.offline_benchmark.metrics import cohort_trials, correlation, evaluate
from research.gate1_v3.offline_benchmark.registry import DEFAULT_REGISTRY, import_history, read


def trial(success, collision=0.05):
    return {"metrics": {"success_rate": success, "collision_rate": collision}, "wall_seconds": None}


def score(value, keep=True):
    return {"score": value, "keep": keep}


def test_archive_import_is_deterministic_and_complete():
    registry = import_history()
    assert registry == read(DEFAULT_REGISTRY)
    assert len(registry["rewards"]) == 30
    assert len(registry["trials"]) == 60
    assert len(registry["protocols"]) == 1
    assert set(r["partition"] for r in registry["rewards"]) == {"development"}
    assert all(t["checkpoint_sha256_at_training"] is None for t in registry["trials"])
    assert sum(r["kind"] == "control" for r in registry["rewards"]) == 4


def test_cohort_selection_does_not_combine_protocols():
    registry = read(DEFAULT_REGISTRY)
    protocol = next(iter(registry["protocols"]))
    reward = registry["trials"][0]["reward_id"]
    original = cohort_trials(registry, protocol, {reward})
    registry["trials"].append({**original[reward][0], "protocol_id": "incompatible", "budget_steps": 200000})
    assert cohort_trials(registry, protocol, {reward}) == original
    registry["trials"][0]["metrics"]["success_rate"] = -1
    with pytest.raises(ValueError, match="aggregate disagrees"):
        cohort_trials(registry, protocol, {reward})


def test_archived_reward_cannot_be_relabelled_as_locked(tmp_path):
    registry = read(DEFAULT_REGISTRY)
    reward = registry["rewards"][0]
    reward.update(partition="locked_evaluation", family="renamed")
    path = tmp_path / "relabel.json"
    path.write_text(json.dumps(registry))
    with pytest.raises(ValueError, match="Partition overlap for reward_id"):
        load_registry(path, {"reward_families": {"renamed": "locked_evaluation"}}, "locked_evaluation")


def test_ast_alias_cannot_bypass_history_quarantine(tmp_path):
    registry = read(DEFAULT_REGISTRY)
    reward = registry["rewards"][0]
    from card_plus.labels_registry import reward_code_hash

    reward["source"] = "# different source identity, same AST\n" + reward["source"].lstrip()
    reward.update(partition="locked_evaluation", family="renamed", reward_id=reward_code_hash(reward["source"]))
    path = tmp_path / "alias.json"
    path.write_text(json.dumps(registry))
    with pytest.raises(ValueError, match="canonical_ast_sha256"):
        load_registry(path, {"reward_families": {"renamed": "locked_evaluation"}}, "locked_evaluation")


@pytest.mark.parametrize("alias", ["effective_seed", "initial_observation_sha256", "initial_state_sha256"])
def test_identity_overlap_detected_across_scenario_roles(alias):
    with pytest.raises(ValueError, match=alias):
        reject_overlap(
            {"development": [{"scenario_id": "a", alias: 1}],
             "locked_evaluation": [{"scenario_id": "b", alias: 1}]}, (alias,),
        )


def test_ties_use_hash_and_fractional_oracle_membership():
    result = evaluate(
        {"a": score(0.9), "b": score(0.9), "c": score(0.2, False)},
        {name: [trial(0.7)] for name in ("a", "b", "c")}, 1, 0.1,
    )
    assert result["shortlist"] == ["a"]
    assert result["raw_top_k_recall"] == pytest.approx(1/3)
    assert result["false_rejection_rate"] == pytest.approx(1/3)
    assert result["selection_regret"] == 0
    assert result["rank_correlations"]["success_rate"]["spearman"] is None


def test_safety_is_required_in_every_seed_and_regret_is_null_for_unsafe_shortlist():
    scores = {"risky": score(1), "best": score(0.8, False), "second": score(0.5)}
    labels = {"risky": [trial(0.9, 0.0), trial(0.9, 0.2)],
              "best": [trial(0.8)], "second": [trial(0.5)]}
    first = evaluate(scores, labels, 1, 0.1)
    assert first["selection_status"] == "no_feasible_shortlisted_reward"
    assert first["selection_regret"] is None
    assert first["false_rejection_rate"] == 1
    second = evaluate(scores, labels, 2, 0.1)
    assert second["selection_regret"] == pytest.approx(0.3)
    assert second["feasible_top_k_recall"] == 0.5


def test_unknown_or_empty_labels_are_explicit():
    result = evaluate({"a": score(1)}, {}, 3, 0.1)
    assert result["selection_status"] == "incomplete_online_labels"
    assert result["raw_top_k_recall"] is None
    empty = evaluate({"a": score(1)}, {"a": [trial(1.0, 0.2)]}, 3, 0.1)
    assert empty["selection_status"] == "empty_feasible_oracle"
    assert empty["feasible_top_k_recall"] is None
    assert correlation([])["reason"]


def test_cache_fingerprints_and_rejects_corruption(tmp_path):
    cache = Cache(tmp_path)
    key = dict(dataset="one", reward="two", configuration="three", executor="four")
    assert cache.get(key, lambda: {"value": 1}) == {"value": 1}
    assert cache.get(key, lambda: pytest.fail("cache miss")) == {"value": 1}
    for field in key:
        assert cache.get({**key, field: "new"}, lambda: 10) == 10
    for path in tmp_path.glob("*.json"):
        doc = read(path)
        if doc["key"] == key:
            path.write_text(json.dumps({**doc, "value": 9}))
    with pytest.raises(ValueError, match="Invalid cache"):
        cache.get(key, lambda: None)


def test_foreign_pickle_is_rejected_without_reading_episode(tmp_path):
    root = Path(tmp_path)
    (root / "episodes").mkdir()
    (root / "episodes" / "fake.npz").write_bytes(b"not a safe archive")
    with pytest.raises(ValueError, match="tracked Git LFS|tracked LFS content"):
        verified_paths(root)


def fixture_adapter(*, reward, episodes, returns, probe, settings):
    return {"score": sum(returns), "keep": True}


fixture_adapter.benchmark_fingerprint = "fixture-frozen-v1"


def test_trusted_gate_adapter_has_a_versioned_entry_point():
    fn, digest = parse_adapters(
        ["fixture=research.tests.test_offline_benchmark:fixture_adapter"]
    )["fixture"]
    assert len(digest) == 64
    assert fn(reward="", episodes=(), returns=(1.0, 2.0), probe={}, settings={}) == {
        "score": 3.0, "keep": True,
    }
