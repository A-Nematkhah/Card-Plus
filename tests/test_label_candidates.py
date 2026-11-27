import json
from types import SimpleNamespace

import pytest

from scripts import label_candidates
from scripts.label_candidates import stability_report, stratified_order


def test_stratified_order_covers_all_score_ranges_before_second_pick():
    rows = [{"code_hash": str(i), "offline_metrics": {"composite": i}} for i in range(9)]
    assert [r["code_hash"] for r in stratified_order(rows[:2] + rows[2:][::-1])] == [
        "0", "3", "6", "1", "4", "7", "2", "5", "8",
    ]


def test_stability_uses_only_matched_reward_hashes_and_reports_constant_targets():
    rows = [
        {"seed": seed, "code_hash": str(i), "success_at_1": i if seed == 1 else i * 2,
         "success_at_3": 0.0, "curve_slope_3": None}
        for seed, count in [(1, 4), (2, 3)]
        for i in range(count)
    ]
    report = stability_report(rows, [1, 2])
    assert report["success_at_1"]["n"] == 3
    assert report["success_at_1"]["spearman_between_seeds"]["1/2"] == pytest.approx(1.0)
    assert report["success_at_3"]["spearman_between_seeds"]["1/2"] is None
    assert report["curve_slope_3"]["n"] == 0


def test_pilot_completes_24_trials_with_a_separate_preliminary_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(label_candidates, "load_dataset_episodes", lambda _: [
        SimpleNamespace(scenario=SimpleNamespace(human_num=20)),
    ])
    monkeypatch.setattr(label_candidates, "import_executor_candidates", lambda _: [
        label_candidates.ZooReward(f"reward_{i}", f"candidate {i}", "archive") for i in range(12)
    ])
    control_scores = {reward.code: score for reward, score in zip(
        label_candidates.controls(), [0.8, 0.7, 0.3, 0.4],
    )}
    monkeypatch.setattr(label_candidates, "run_dataset_gate", lambda _, reward_code: SimpleNamespace(
        scored=True, metrics={"composite": control_scores.get(reward_code, 0.5)},
        fingerprint={"dataset": "sample", "scoring_version": "4", "weight_profile": "legacy_effective"},
    ))
    monkeypatch.setattr(label_candidates, "import_archive_trials", lambda *_: None)

    ranks = {}

    def run_trial(args, candidate, seed):
        rank = ranks.setdefault(candidate["code_hash"], len(ranks)) / 12
        outcome = {"successes": [[rank], [rank], [rank]], "goal_progress": [[rank]]}
        row = label_candidates.trial_row(
            candidate, seed=seed, run_dir=args.trial_dir, budget_steps=args.actual_budget_steps,
            human_num=args.human_num, learning_result=outcome, source="synthetic",
            protocol=args.training_protocol,
        )
        label_candidates.append_label(row, path=args.registry)

    monkeypatch.setattr(label_candidates, "run_trial", run_trial)
    assert label_candidates.main(["--pilot", "--train", "--runs", "unused"]) == 0
    work_dir = tmp_path / "results/gate1_labeling_pilot"
    status = json.loads((work_dir / "label_stability.json").read_text())
    setup = json.loads((work_dir / "label_plan.json").read_text())
    assert status["completed_trials"] == status["required_trials"] == 24
    assert status["go"] is None
    assert status["status"] == "preliminary"
    assert status["stability"]["success_at_1"]["n"] == 12
    assert status["stability"]["mean_progress"]["spearman_between_seeds"]["1/2"] == pytest.approx(1.0)
    assert setup["protocol"]["budget_steps"] == 12_000
    assert setup["protocol"]["eval_freq"] == 3_000
    assert setup["protocol"]["final_episodes"] == 20
    assert (work_dir / "reward_labels.jsonl").is_file()
    assert not (tmp_path / "results/gate1_labeling").exists()
