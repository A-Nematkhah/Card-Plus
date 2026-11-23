"""Intra-scenario ranking should discriminate rewards that only pass pair floors."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pytest

from card_plus.io_utils import json_safe
from card_plus.dataset import gate, scoring

from card_plus.dataset.schema import AgentState, Episode, EpisodeLabels, ScenarioSpec, StepRecord
from card_plus.dataset.scoring import (
    calibrated_composite,
    intra_scenario_score,
    rule_quality_score,
)


def _steps(T: int) -> list:
    robot = AgentState(0, 0.0, 0.0, 0.0, 0.0, 0.3, 1.0, 0.0, True)
    out = []
    for i in range(max(T, 1)):
        out.append(
            StepRecord(
                t=i,
                action=np.zeros(2),
                obs=np.zeros(16),
                reward_raw=0.0,
                done=(i == T - 1),
                success=False,
                collided=False,
                timeout=False,
                robot=robot,
                humans=[],
                min_separation=1.0,
                potential=0.0,
            )
        )
    return out


def _ep(sid: str, outcome: str, T: int, progress: float, policy: str) -> Episode:
    return Episode(
        schema_version=1,
        scenario=ScenarioSpec(
            scenario_id=sid,
            task_name="circle-crossing-v0",
            this_seed=42,
            phase="test",
            test_case=0,
            human_num=10,
            time_step=0.25,
            time_limit=50.0,
            randomization="with_random",
            difficulty={},
        ),
        policy_name=policy,
        steps=_steps(T),
        labels=EpisodeLabels(outcome=outcome, progress=progress),
    )


def test_rule_prefers_success_over_collision():
    s = _ep("a", "success", 20, 1.0, "g")
    c = _ep("a", "collided", 10, 0.2, "r")
    assert rule_quality_score(s) > rule_quality_score(c)


def test_intra_perfect_when_returns_match_rule_order():
    eps = [
        _ep("s1", "success", 15, 1.0, "g"),
        _ep("s1", "timeout", 40, 0.4, "st"),
        _ep("s1", "collided", 8, 0.1, "r"),
    ]
    returns = [3.0, 1.0, -2.0]
    m = intra_scenario_score(eps, returns)
    assert m["intra_n_scenarios"] == 1.0
    assert m["intra_scenario"] > 0.9


def test_intra_low_when_returns_invert_rule_order():
    eps = [
        _ep("s1", "success", 15, 1.0, "g"),
        _ep("s1", "timeout", 40, 0.4, "st"),
        _ep("s1", "collided", 8, 0.1, "r"),
    ]
    returns = [-2.0, 1.0, 3.0]
    m = intra_scenario_score(eps, returns)
    assert m["intra_scenario"] < 0.3


def test_intra_ties_get_average_rank_independent_of_episode_order():
    episodes = [
        _ep("s1", "success", 15, 1.0, "goal"),
        _ep("s1", "timeout", 40, 0.4, "wait"),
        _ep("s1", "collided", 8, 0.1, "random"),
    ]
    expected = np.sqrt(3) / 2
    assert intra_scenario_score(episodes, [2, 2, 0])["intra_spearman_raw"] == pytest.approx(expected)
    assert intra_scenario_score(episodes[::-1], [0, 2, 2])["intra_spearman_raw"] == pytest.approx(expected)
    assert intra_scenario_score(episodes, [0, 0, 0])["intra_scenario"] == 0.5


def test_gate_weight_profile_preserves_default_score_and_invalidates_cache(tmp_path, monkeypatch):
    episodes = [
        _ep("s1", "success", 12, 1.0, "goal"),
        _ep("s1", "timeout", 8, 0.4, "wait"),
        _ep("s1", "collided", 4, 0.1, "random"),
    ]
    monkeypatch.setattr(gate, "load_dataset_episodes", lambda path: episodes)
    (tmp_path / "index.json").write_text("[]", encoding="utf-8")
    parser = ArgumentParser()
    gate.add_dataset_gate_arguments(parser)
    args = ["--use_dataset_rescore", "--dataset_path", str(tmp_path)]
    legacy = gate.dataset_gate_from_args(parser.parse_args(args))
    code = "def compute_dense_reward(action, obs):\n    return 1.0\n"
    result = gate.run_dataset_gate(legacy, reward_code=code, run_dir=tmp_path)
    assert result.composite == 0.8396012217028981
    assert result.fingerprint["scoring_version"] == "4"
    assert result.fingerprint["weight_profile"] == "legacy_effective"

    v2 = gate.dataset_gate_from_args(parser.parse_args(args + ["--dataset_weight_profile", "v2"]))
    assert gate.load_dataset_gate_result_json(
        tmp_path / "dataset_gate.json", cfg=v2, reward_code=code
    ) is None
    result = gate.run_dataset_gate(v2, reward_code=code)
    assert result.composite == pytest.approx(0.6623990363430152)
    assert result.fingerprint["weight_profile"] == "v2"


def test_gate_prepares_reference_once_per_dataset_version(tmp_path, monkeypatch):
    episodes = [
        _ep("s1", "success", 12, 1.0, "goal"),
        _ep("s1", "timeout", 8, 0.4, "wait"),
        _ep("s1", "collided", 4, 0.1, "random"),
    ]
    monkeypatch.setattr(gate, "load_dataset_episodes", lambda path: episodes)
    index = tmp_path / "index.json"
    index.write_text("[]", encoding="utf-8")
    calls = []
    original = scoring.rule_quality_score

    def track_reference(episode):
        calls.append(episode.policy_name)
        return original(episode)

    monkeypatch.setattr(scoring, "rule_quality_score", track_reference)
    cfg = gate.DatasetGateConfig(True, str(tmp_path))
    code = "def compute_dense_reward(action, obs):\n    return 0.0\n"
    first = gate.run_dataset_gate(cfg, reward_code=code)
    second = gate.run_dataset_gate(cfg, reward_code=code)

    assert calls == ["goal", "wait", "random"]
    assert json_safe(first.to_dict()) == json_safe(second.to_dict())
    index.write_text("[]\n", encoding="utf-8")
    gate.run_dataset_gate(cfg, reward_code=code)
    assert calls == ["goal", "wait", "random"] * 2


def test_cached_reference_preserves_full_dataset_gate_scores_and_decisions():
    results = Path(__file__).resolve().parents[1] / "results"
    dataset = results / "datasets/crowdnav_ds_v1"
    candidate = results / (
        "runs/crowdnav/PPO_GST_H20_2026-11-19-07-42-55/code_0/candidates/cand_3/specific.py"
    )
    cfg = gate.DatasetGateConfig(True, str(dataset))

    accepted = gate.run_dataset_gate(cfg, reward_code=candidate.read_text(encoding="utf-8"))
    rejected = gate.run_dataset_gate(
        cfg, reward_code="def compute_dense_reward(action, obs):\n    return 0.0\n",
    )

    assert accepted.keep and not accepted.skip_rl
    assert accepted.composite == pytest.approx(0.8569663655372782, abs=1e-12, rel=0)
    assert accepted.metrics["intra_scenario"] == pytest.approx(0.8662911589819019, abs=1e-12, rel=0)
    assert not rejected.keep and rejected.skip_rl
    assert rejected.composite == 0.5
    assert rejected.metrics["intra_scenario"] == 0.5


def test_composite_weights_spread_more_than_rank_alone():
    low = calibrated_composite(
        offline_rank=0.99, separation=0.55, anti_hack=0.55, intra_scenario=0.45
    )
    high = calibrated_composite(
        offline_rank=0.99, separation=0.85, anti_hack=0.85, intra_scenario=0.90
    )
    assert high - low > 0.15
