from pathlib import Path
from time import perf_counter

import numpy as np
import pytest

from card_plus.dataset.transition_archive import read_json
from research.gate1_v3.branching_mvp.engine import (
    AUDIT_SOURCE, Budget, load_numeric, preference, relabel, run_branch, validate_partitions, write_numeric,
)
from research.gate1_v3.branching_mvp.run import HERE, inputs
from research.gate1_v3.state_anchors.anchors import load_anchor


def test_preference_does_not_resolve_tradeoffs():
    base = dict(incomplete=False, steps=5, truncated=False, success=False, sim_collision=False,
                geometric_overlap=False, minimum_clearance_m=1.0, goal_progress_m=0.0,
                discomfort_seconds=0.0)
    assert preference(base, {**base, "goal_progress_m": 0.02}) == "tie"
    assert preference({**base, "goal_progress_m": 0.2}, base) == "preferred"
    assert preference(base, {**base, "goal_progress_m": 0.2}) == "dispreferred"
    assert preference({**base, "goal_progress_m": 0.2, "sim_collision": True}, base) == "uncertain"
    assert preference({**base, "incomplete": True}, base) == "uncertain"


@pytest.mark.parametrize("field", ["anchor_id", "scenario_group", "initial_episode_sha256", "effective_seed"])
def test_partition_overlap_rejects_aliases(field):
    original = dict(anchor_id="a", scenario_group="group", initial_episode_sha256="s",
                    effective_seed=1, partition="development")
    alias = dict(anchor_id="b", scenario_group="other", initial_episode_sha256="t",
                 effective_seed=2, partition="locked_evaluation")
    alias[field] = original[field]
    with pytest.raises(ValueError, match=field):
        validate_partitions([original, alias])


def test_corrupt_shard_and_anchor_are_rejected(tmp_path, monkeypatch):
    monkeypatch.chdir(HERE.parents[2])
    shard = tmp_path/"sample.npz"
    sha = write_numeric(shard, {"steps": np.asarray([1])})
    assert load_numeric(shard, sha)["steps"].tolist() == [1]
    shard.write_bytes(shard.read_bytes()+b"x")
    with pytest.raises(ValueError, match="SHA-256"):
        load_numeric(shard, sha)
    doc = read_json(HERE/"inputs/selection.json")
    original = Path(doc["anchors"][0]["anchor"])
    corrupt = tmp_path/original.name
    corrupt.write_bytes(original.read_bytes()[:-1] + bytes([original.read_bytes()[-1] ^ 1]))
    with pytest.raises((ValueError, EOFError, OSError)):
        load_anchor(corrupt)
    doc["anchors"][0]["partition"] = "locked_evaluation"
    with pytest.raises(ValueError, match="approved development"):
        inputs(doc)


def test_real_censoring_factual_parity_and_natural_termination(monkeypatch):
    import torch

    monkeypatch.chdir(HERE.parents[2])
    old = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    try:
        cases = inputs(read_json(HERE/"inputs/selection.json"))
        near = next((p, root) for p, root, _, doc in cases
                    if doc["origin"]["effective_seed"] == 6442000 and doc["offset"] == 9)
        collision = next((p, root) for p, root, _, doc in cases if doc["offset"] == 46)
        budget = Budget(200, perf_counter() + 60)
        row, arrays = run_branch(*near, None, "factual", "wait", 1, budget)
        assert row["stop"] == "horizon_exhausted" and not row["metrics"]["1"]["sim_collision"]
        assert row["metrics"]["1"]["geometric_overlap"]
        np.testing.assert_array_equal(relabel(arrays, AUDIT_SOURCE), arrays["reward_audit"])
        row, arrays = run_branch(*collision, None, "factual", "wait", None, budget)
        assert row["stop"] == "simulator_termination" and row["metrics"]["1"]["sim_collision"]
        assert row["actual_branch_transitions"] == 1 and arrays["terminated"][-1]
        assert not arrays["truncated"][-1]
        assert run_branch(*collision, None, "wait", "wait", 1, Budget(1, perf_counter()+2)) is None
        assert budget.replay == 55 and budget.branch == 2
    finally:
        torch.set_num_threads(old)
        torch.use_deterministic_algorithms(deterministic)
