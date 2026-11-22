"""Unit tests for multi-candidate reward selection (no LLM)."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from card_plus.dataset import candidate_loop
from card_plus.dataset.candidate_loop import CandidateRecord, learnability_bonus, pick_best_accepted
from card_plus.dataset.gate import DatasetGateConfig, DatasetGateResult, load_dataset_gate_result_json
from card_plus.dataset.rescore import RescoreReport


def _rec(
    slot: int,
    attempt: int,
    composite: float,
    accepted: bool = True,
    *,
    mean_success: float = 20.0,
    mean_collided: float = -25.0,
    mean_timeout: float = -5.0,
    return_std: float = 30.0,
) -> CandidateRecord:
    class _Gate:
        def __init__(self, c: float) -> None:
            self.composite = c
            self.metrics = {
                "composite": c,
                "mean_success": mean_success,
                "mean_collided": mean_collided,
                "mean_timeout": mean_timeout,
                "return_std": return_std,
            }
            self.reasons = []

    return CandidateRecord(
        slot=slot,
        attempt=attempt,
        general_code="g",
        specific_code="s",
        response=object(),
        gate=_Gate(composite),
        accepted=accepted,
    )


def test_pick_best_accepted_by_composite():
    accepted = [
        _rec(0, 0, 0.80),
        _rec(1, 2, 0.91),
        _rec(2, 0, 0.88),
    ]
    winner = pick_best_accepted(accepted)
    assert winner.slot == 1
    assert winner.attempt == 2
    assert winner.composite == 0.91


def test_pick_best_accepted_tie_prefers_earlier_slot():
    accepted = [_rec(0, 1, 0.90), _rec(2, 0, 0.90)]
    winner = pick_best_accepted(accepted)
    assert winner.slot == 0


def test_winner_report_reuses_candidate_score(tmp_path, monkeypatch):
    scored = []

    def run_gate(cfg, *, reward_code, **kwargs):
        scored.append(reward_code)
        return DatasetGateResult(
            True, False, "gate", 0.82, [], RescoreReport(3, 1, {}, 1), {}
        )

    generator = SimpleNamespace(
        message_history=[],
        propose_reward=lambda *args, **kwargs: ("response", "general", "specific"),
        save_code=lambda *args: None,
    )
    monkeypatch.setattr(candidate_loop, "run_dataset_gate", run_gate)
    candidate_loop.select_best_reward_candidates(
        generator, map_dict={}, step=0, gate_cfg=DatasetGateConfig(True, str(tmp_path)),
        n_candidates=1, run_dir=str(tmp_path),
    )

    assert scored == ["specific"]
    report = load_dataset_gate_result_json(tmp_path / "dataset_gate_0.json")
    assert report is not None
    assert report.composite == 0.82


def test_candidate_budget_limits_generation_calls():
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    pytest.importorskip("openai")
    from code_generation.self_reflection.generation import AIMessage, ZeroShotGenerator

    generator = object.__new__(ZeroShotGenerator)
    generator.message_history = []
    generator.max_try_num = 10
    generator.args = None
    generator.validation_function = lambda code, args: (False, "invalid observation")
    generator.llm = Mock()
    generator.llm.invoke.return_value = AIMessage(
        content="\x60\x60\x60python\ndef compute_dense_reward(action, obs):\n    return 0.0\n\x60\x60\x60"
    )
    cfg = DatasetGateConfig(True, "unused")

    with pytest.raises(RuntimeError, match="after 2 LLM calls"):
        candidate_loop.select_best_reward_candidates(
            generator, map_dict={}, step=0, gate_cfg=cfg,
            n_candidates=1, max_retries_per_slot=2,
        )

    assert generator.llm.invoke.call_count == 2
    retry_prompt = generator.llm.invoke.call_args.args[0][-1]
    assert "invalid observation" in retry_prompt.content


def test_warn_mode_does_not_select_reward_that_failed_to_score(monkeypatch, tmp_path):
    generator = Mock(message_history=[])
    generator.propose_reward.return_value = ("response", "general", "specific")
    failed = DatasetGateResult(
        False, False, "warn", 0.0, ["runtime: non-finite scalar reward"],
        RescoreReport(0, 0, {}, 0), {},
    )
    monkeypatch.setattr(candidate_loop, "run_dataset_gate", lambda *args, **kwargs: failed)
    with pytest.raises(RuntimeError, match="No reward candidate"):
        candidate_loop.select_best_reward_candidates(
            generator, map_dict={}, step=0,
            gate_cfg=DatasetGateConfig(True, str(tmp_path), "warn"),
            n_candidates=1, max_retries_per_slot=1,
        )
    generator.save_code.assert_not_called()


def test_warn_mode_can_select_a_valid_score_below_threshold(monkeypatch, tmp_path):
    generator = Mock(message_history=[])
    generator.propose_reward.return_value = ("response", "general", "specific")
    below_floor = DatasetGateResult(
        False, False, "warn", 0.65, ["composite below floor"],
        RescoreReport(3, 0, {}, 0), {},
    )
    monkeypatch.setattr(candidate_loop, "run_dataset_gate", lambda *args, **kwargs: below_floor)
    result = candidate_loop.select_best_reward_candidates(
        generator, map_dict={}, step=0,
        gate_cfg=DatasetGateConfig(True, str(tmp_path), "warn"),
        n_candidates=1, max_retries_per_slot=1,
    )
    assert result.winner.gate is below_floor
def test_pick_best_prefers_learnable_scale_on_near_tie():
    # Near-equal composite: huge collision scale should lose to mild terminals.
    harsh = _rec(
        0,
        0,
        0.887,
        mean_success=50.0,
        mean_collided=-980.0,
        mean_timeout=-570.0,
        return_std=340.0,
    )
    mild = _rec(
        1,
        0,
        0.880,
        mean_success=25.0,
        mean_collided=-30.0,
        mean_timeout=-8.0,
        return_std=35.0,
    )
    assert learnability_bonus(mild.gate) > learnability_bonus(harsh.gate)
    winner = pick_best_accepted([harsh, mild])
    assert winner.slot == 1
