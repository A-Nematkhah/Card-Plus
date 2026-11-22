import json

from card_plus.dataset.gate import DatasetGateConfig, load_or_run_dataset_gate
from card_plus.logging_utils import COST_EVENTS_FILE, record_cost_event
from code_generation.self_reflection.crowdnav_cost_report import build_cost_report


def test_historical_report_keeps_unknown_cost_and_counts_reuse(tmp_path):
    (tmp_path / "llm_candidates_0.json").write_text('{"llm_calls": 8}', encoding="utf-8")
    (tmp_path / "dataset_gate_0.json").write_text("{}", encoding="utf-8")
    (tmp_path / "rl_query_code_1.log").write_text(
        "dataset gate: reusing query-time report dataset_gate_0.json\n", encoding="utf-8"
    )
    (tmp_path / "finalists_continue.log").write_text("[resume] loaded model.pt\n", encoding="utf-8")
    for phase, steps, complete in (("code_0", 60, True), ("finalists/iter_1", 30, False)):
        path = tmp_path / phase / "seed_1/tensorboard_log/latest_model.pt.meta.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"steps": steps, "complete": complete}), encoding="utf-8")

    report = build_cost_report(tmp_path)

    assert report["llm"]["recorded_calls"] == 8
    assert report["offline_gate"]["report_files"] == 1
    assert report["offline_gate"]["recorded_seconds"] is None
    assert report["training"]["checkpoint_steps"] == 90
    assert report["training"]["checkpoint_steps_by_phase"] == {"screen": 60, "finalist": 30}
    assert report["training"]["recorded_completed_session_steps"] is None
    assert report["reuse"]["counts"] == {"gate_reused": 1, "ppo_warm_start": 1}


def test_timed_gate_and_reuse_are_counted_separately(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    cfg = DatasetGateConfig(True, str(dataset))
    reward = "def compute_dense_reward(action, obs):\n    return 0.0\n"
    for _ in range(2):
        load_or_run_dataset_gate(cfg, reward_code=reward, run_dir=tmp_path, reward_step=0)
    (tmp_path / "llm_candidates_0.json").write_text('{"llm_calls": 9}', encoding="utf-8")
    for _ in range(2):
        record_cost_event(tmp_path, "llm_call", step=0)
    record_cost_event(tmp_path, "llm_response_reused", step=0)
    record_cost_event(tmp_path, "ppo_session_completed", step=1, steps=30)
    with (tmp_path / COST_EVENTS_FILE).open("a", encoding="utf-8") as stream:
        stream.write("{\n")

    report = build_cost_report(tmp_path)

    assert report["llm"]["recorded_calls"] == 2
    assert report["offline_gate"]["timed_evaluations"] == 1
    assert report["offline_gate"]["recorded_seconds"] > 0
    assert report["reuse"]["counts"] == {"gate_reused": 1, "llm_response_reused": 1}
    assert report["training"]["recorded_completed_session_steps"] == 30
    assert report["training"]["checkpoint_steps"] is None
    assert report["warnings"] == [f"Ignored invalid JSON object in {COST_EVENTS_FILE}:7"]
