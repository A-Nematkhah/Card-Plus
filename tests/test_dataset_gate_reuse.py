import json
from pathlib import Path
import pickle
import shutil
import subprocess
import sys

import pytest

from card_plus.dataset.gate import (
    DatasetGateConfig,
    load_dataset_gate_result_json,
    run_dataset_gate,
)


REWARD = "def compute_dense_reward(action, obs):\n    return 0.0\n"


@pytest.mark.parametrize("change", ["reward", "index", "episode", "path", "threshold", "legacy", "scoring_version"])
def test_gate_report_reuse_requires_matching_inputs(tmp_path, change):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    source = Path(__file__).resolve().parents[1] / "results/datasets/crowdnav_ds_v1"
    rows = json.loads((source / "index.json").read_text(encoding="utf-8"))
    first, second = rows[:2]
    (dataset / "episodes").mkdir()
    for row in (first, second):
        shutil.copyfile(source / row["path"], dataset / row["path"])
    index = dataset / "index.json"
    index.write_text(json.dumps([first]), encoding="utf-8")
    cfg = DatasetGateConfig(True, str(dataset))
    result = run_dataset_gate(cfg, reward_code=REWARD, run_dir=tmp_path)
    path = tmp_path / "dataset_gate.json"

    loaded = load_dataset_gate_result_json(
        path, cfg=cfg, reward_code=REWARD.replace("\n", "\r\n"), mode="warn",
    )
    assert loaded is not None and loaded.keep == result.keep
    assert not loaded.skip_rl

    reward = REWARD
    if change == "reward":
        reward = REWARD.replace("0.0", "1.0")
    elif change == "index":
        index.write_text(json.dumps([first, second]), encoding="utf-8")
    elif change == "episode":
        shutil.copyfile(source / second["path"], dataset / first["path"])
    elif change == "path":
        other = tmp_path / "other"
        shutil.copytree(dataset, other)
        cfg.dataset_path = str(other)
    elif change == "threshold":
        cfg.thresholds.min_composite += 0.01
    elif change == "legacy":
        path.write_text(json.dumps({"keep": True, "mode": "gate"}), encoding="utf-8")
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
        del payload["fingerprint"]["scoring_version"]
        path.write_text(json.dumps(payload), encoding="utf-8")

    assert load_dataset_gate_result_json(path, cfg=cfg, reward_code=reward) is None
    if change == "index":
        fresh = run_dataset_gate(cfg, reward_code=reward)
        assert fresh.report.n_episodes == 2


@pytest.mark.parametrize("final_round", [False, True])
def test_training_step_rescores_legacy_gate_report(tmp_path, final_round):
    pytest.importorskip("gym")
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    root = Path(__file__).resolve().parents[1]
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    code = tmp_path / "code_0"
    code.mkdir()
    (code / "specific_0.py").write_text(REWARD, encoding="utf-8")
    (tmp_path / "llm_response_code_0.pkl").write_bytes(pickle.dumps({
        "message_history": [], "trajectories_for_check_list": [],
    }))
    report = tmp_path / "dataset_gate_0.json"
    report.write_text(json.dumps({"keep": False, "mode": "gate"}), encoding="utf-8")

    command = [sys.executable, "-m", "code_generation.self_reflection.crowdnav_exp_one_step",
         "--step", "1", "--log_path", str(tmp_path), "--use_dataset_rescore",
         "--dataset_path", str(dataset)]
    if final_round:
        command.extend([
            "--use_archive_rollback", "--card_plus_max_step", "1",
            "--train_max_steps", "1", "--max_episode_steps", "2",
            "--trajectory_num", "1", "--n_eval_episodes", "1", "--final_eval_episodes", "1",
        ])
    run = subprocess.run(
        command,
        cwd=root, capture_output=True, text=True, timeout=45,
    )

    assert run.returncode == 0, run.stdout + run.stderr
    assert "reusing query-time report" not in run.stdout
    assert "fingerprint" in json.loads(report.read_text(encoding="utf-8"))
    assert "extra short-protocol training" not in run.stdout
    assert not list(code.rglob("latest_model.pt"))
    checkpoint = pickle.loads((tmp_path / "checkpoint_1.pkl").read_bytes())
    assert checkpoint["dataset_gate_rejected"]
    assert not checkpoint["rl_ran"]
