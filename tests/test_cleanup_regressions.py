"""Regression tests for CARD+ candidate selection, rollback, and accounting."""

import json
from unittest.mock import Mock

import pytest

from card_plus import hooks
from card_plus.archive import RewardArchive, VersionRecord
from card_plus.config import CardPlusConfig
from card_plus.dataset import candidate_loop
from card_plus.dataset.gate import DatasetGateConfig, DatasetGateResult
from card_plus.dataset.rescore import RescoreReport


def _select(tmp_path, monkeypatch, proposals, *, slots=1, **config):
    generator = Mock(message_history=[])
    generator.propose_reward.side_effect = proposals
    monkeypatch.setattr(candidate_loop, "run_dataset_gate", lambda *a, **k: _gate())
    result = candidate_loop.select_best_reward_candidates(
        generator, step=0, map_dict={}, run_dir=str(tmp_path),
        n_candidates=slots, max_retries_per_slot=4,
        gate_cfg=DatasetGateConfig(True, str(tmp_path), **config),
    )
    return result, generator


def _gate(keep=True):
    return DatasetGateResult(keep, False, "gate", 0.8, [], RescoreReport(0, 0, {}, 0), {})


def test_failed_tuned_candidate_is_rewritten(tmp_path, monkeypatch):
    optimize = Mock(side_effect=[("tuned", _gate(False)), ("replacement", _gate())])
    monkeypatch.setattr(candidate_loop, "_maybe_optimize_coeffs", optimize)
    result, _ = _select(
        tmp_path, monkeypatch, [("a", "g", "original"), ("b", "g", "replacement")],
        dataset_optimize_coeffs=True,
    )
    assert [attempt.accepted for attempt in result.all_attempts] == [False, True]
    assert result.winner.specific_code == "replacement"


def test_diff_rejection_explains_required_smaller_edit(tmp_path, monkeypatch):
    best = tmp_path / "card_plus_best"
    best.mkdir()
    (best / "specific.py").write_text("best", encoding="utf-8")
    _, generator = _select(
        tmp_path, monkeypatch, [("a", "g", "different"), ("b", "g", "best")],
        dataset_max_diff_gate=True, max_diff_lines=1,
    )
    assert "Diff vs best is 5 lines > 1" in generator.append_human.call_args.args[0]


def test_generation_error_rewrite_keeps_configured_rules(tmp_path, monkeypatch):
    _, generator = _select(
        tmp_path, monkeypatch, [RuntimeError("invalid reward"), ("a", "g", "best")],
        dataset_suicide_probe=True, dataset_structure_prompt=True,
    )
    prompt = generator.append_human.call_args.args[0]
    assert "invalid reward" in prompt
    assert candidate_loop._SUICIDE_RULE in prompt
    assert candidate_loop.STRUCTURE_ONLY_PROMPT in prompt


def test_retry_median_counts_generation_errors_and_weights_slots_equally(tmp_path, monkeypatch):
    _select(
        tmp_path, monkeypatch, [
            RuntimeError("one"), RuntimeError("two"), ("a", "g", "first"),
            ("b", "g", "second"),
        ], slots=2,
    )
    summary = json.loads((tmp_path / "llm_candidates_0.json").read_text(encoding="utf-8"))
    assert summary["median_retries"] == 1.0


@pytest.mark.parametrize("restored", [True, False])
def test_rollback_notice_uses_proxy_and_confirms_only_successful_restore(tmp_path, monkeypatch, restored):
    cfg = CardPlusConfig(use_archive_rollback=True)
    archive = RewardArchive(cfg=cfg)
    archive.add(VersionRecord(1, "best", rl_ran=True, version_score=0.8))
    restore = Mock(return_value=restored)
    monkeypatch.setattr(hooks, "restore_reward_file_to_best", restore)
    notice = hooks.apply_card_plus_after_baseline(
        "Feedback", cfg, archive=archive, iteration=2, reward_code="failed", trajs=[],
        task_name="test", benchmark_name="crowdnav", tpe_v2=None, rl_ran=True,
        learning_result={"successes": [0.0], "proxy_scores": [0.3]},
        pass_v1=True, acc_v1=0.0, run_dir=str(tmp_path),
    )
    restore.assert_called_once()
    assert "score from 80% to 30%" in notice
    assert ("on-disk reward for this step was restored" in notice) is restored


@pytest.mark.parametrize("counts, expected", [
    ({"prompt_tokens": 0, "input_tokens": 9, "completion_tokens": 0,
      "output_tokens": 8, "llm_calls": 0}, (0, 0, 0)),
    ({"input_tokens": 2, "output_tokens": None, "completion": 3, "llm_calls": 5}, (2, 3, 5)),
    ({"prompt": 4}, (4, None, 1)),
])
def test_cost_ledger_keeps_zero_and_explicit_call_counts(tmp_path, counts, expected):
    hooks.write_iteration_log(
        str(tmp_path), CardPlusConfig(use_archive_rollback=True), iteration=1,
        tpe_v2=None, pass_v1=True, acc_v1=0.0, rl_ran=True, version_score=None,
        best_idx=None, rolled_back=False, token_counts=counts,
    )
    event = json.loads((tmp_path / "card_plus_cost.jsonl").read_text(encoding="utf-8"))
    assert tuple(event[k] for k in ("prompt_tokens", "completion_tokens", "llm_calls")) == expected


def test_post_train_tpe_without_v1_uses_nonblocking_diagnostic_defaults(monkeypatch):
    run = Mock()
    monkeypatch.setattr(hooks, "run_tpe_v2", run)
    hooks.on_policy_tpe_v2(
        CardPlusConfig(use_tpe_v2=True, tpe_v2_min_trajs=1), [{}],
        pass_v1=None, acc_v1=None, task_name="test", benchmark_name="crowdnav", gate_tpe=None,
    )
    assert run.call_args.kwargs["pass_v1"] is True
    assert run.call_args.kwargs["acc_v1"] == 0.0
