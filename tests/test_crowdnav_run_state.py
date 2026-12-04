import pickle
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest


def test_query_recovers_interrupted_reward_write_without_another_llm_call(tmp_path, monkeypatch):
    pytest.importorskip("gym")
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    pytest.importorskip("openai")
    from code_generation.self_reflection import query_llm_crowdnav as query

    reward = "def compute_dense_reward(action, obs):\n    return 0.0\n"
    attempts = []

    class Generator:
        def __init__(self, **kwargs):
            pass

        def seed_first_generation(self, **kwargs):
            pass

        def propose_reward(self, *args, **kwargs):
            attempts.append("LLM")
            return "reply", reward, reward

        def save_code(self, *args):
            directory = tmp_path / "code_0"
            directory.mkdir(exist_ok=True)
            (directory / "specific_0.py").write_text(reward[:32], encoding="utf-8")
            raise OSError("interrupted reward write")

    question = tmp_path / "rl_query_code_0.pkl"
    question.write_bytes(pickle.dumps({
        "rl_args": SimpleNamespace(
            task_name="circle-crossing-v0", llm_model_name="fake",
            temperature=0.7, benchmark_name="crowdnav", max_try_num=1,
        ),
        "step": 0, "message_history": [],
        "trajectories_for_check_list": [], "feedback_str": "",
    }))
    monkeypatch.setattr(query, "ZeroShotGenerator", Generator)
    monkeypatch.setattr(query, "Logger", lambda **kwargs: sys.stdout)
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    monkeypatch.setattr(sys, "stderr", sys.stderr)
    monkeypatch.setattr(sys, "argv", ["query", "--rl_question_file_path", str(question)])

    with pytest.raises(OSError, match="interrupted"):
        query.main()
    question.unlink()
    monkeypatch.setattr(sys, "argv", [
        "query", "--resume-step", "0", "--rl_question_file_path", str(question),
    ])
    query.main()

    assert attempts == ["LLM"]
    assert (tmp_path / "code_0" / "specific_0.py").read_text(encoding="utf-8") == reward
    saved = pickle.loads((tmp_path / "llm_response_code_0.pkl").read_bytes())
    assert saved["message_history"] == ["reply"]


def test_response_rejects_incomplete_pickle_payload(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from code_generation.self_reflection.crowdnav_run_state import load_llm_response

    path = tmp_path / "llm_response_code_0.pkl"
    path.write_bytes(pickle.dumps({"message_history": []}))
    with pytest.raises(SystemExit, match="Cannot read LLM response"):
        load_llm_response(SimpleNamespace(log_path=str(tmp_path)), path.name)


def test_corrupt_step_checkpoint_reuses_completed_ppo_weights(tmp_path, monkeypatch):
    pytest.importorskip("gym")
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    import numpy as np
    import torch
    from card_plus.archive import RewardArchive
    from code_generation.self_reflection import crowdnav_pp_env, crowdnav_ppo_train, crowdnav_step
    from code_generation.self_reflection import crowdnav_training

    code = tmp_path / "code_0"
    tb = code / "seed_1" / "tensorboard_log"
    (tb / "eval").mkdir(parents=True)
    reward = "def compute_dense_reward(action, obs):\n    return 0.0\n"
    (code / "specific_0.py").write_text(reward, encoding="utf-8")
    (tmp_path / "llm_response_code_0.pkl").write_bytes(pickle.dumps({
        "message_history": [], "trajectories_for_check_list": [],
        "general_code": reward, "specific_code": reward,
    }))
    checkpoint = tmp_path / "checkpoint_1.pkl"
    checkpoint.write_bytes(b"")
    weights = tb / "latest_model.pt"
    crowdnav_ppo_train.atomic_torch_save({"w": torch.tensor(1)}, str(weights), steps=30, complete=True)
    np.savez(tb / "eval" / "evaluations.npz", successes=[[1.0]])
    loaded = []
    env = SimpleNamespace(close=lambda: None)

    def load_policy(path, **kwargs):
        loaded.append(Path(path))
        return SimpleNamespace(reset_hidden=lambda: None), env

    def unexpected_training(**kwargs):
        pytest.fail("recovery restarted PPO with completed weights available")

    monkeypatch.setattr(crowdnav_ppo_train, "load_policy_adapter", load_policy)
    monkeypatch.setattr(crowdnav_ppo_train, "train_ppo", unexpected_training)
    monkeypatch.setattr(crowdnav_pp_env, "make_pp_vec_env", lambda *a, **kw: (env, None, None))
    monkeypatch.setattr(crowdnav_training, "collect_trajectories", lambda **kw: [])
    monkeypatch.setattr(crowdnav_training, "load_reward_function", lambda **kw: None)
    args = SimpleNamespace(
        step=1, seed=1, log_path=str(tmp_path), exp_name="card",
        task_name="circle-crossing-v0", benchmark_name="crowdnav", checkpoint=True,
        use_archive_rollback=True, use_return_check=False, use_wandb=False, load_model=False,
        train_max_steps=30, train_seed_num=1, trajectory_num=1, n_eval_episodes=1,
        log_point_num=4, log_interval=10, exclude=None,
    )

    crowdnav_step.run_step(args)

    assert loaded == [weights]
    assert pickle.loads(checkpoint.read_bytes())["rl_ran"]
    archive = RewardArchive(run_dir=str(tmp_path))
    assert archive.versions[0].version_score == 1.0
    assert archive.versions[0].reward_code == reward


def test_corrupt_response_fails_training_step(tmp_path):
    pytest.importorskip("gym")
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    path = tmp_path / "llm_response_code_0.pkl"
    path.write_bytes(b"")
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable, "-m", "code_generation.self_reflection.crowdnav_exp_one_step",
            "--step", "1", "--log_path", str(tmp_path),
        ],
        cwd=root, capture_output=True, text=True, timeout=45,
    )
    assert result.returncode != 0, result.stdout + result.stderr
    assert path.name in (tmp_path / "rl_query_code_1.log").read_text(encoding="utf-8")


def test_failed_pickle_serialization_preserves_previous_state(tmp_path):
    from card_plus.loop_control import write_run_pickle

    path = tmp_path / "checkpoint_1.pkl"
    write_run_pickle(path, {"finished": True})
    with pytest.raises((AttributeError, pickle.PicklingError)):
        write_run_pickle(path, lambda: None)

    assert pickle.loads(path.read_bytes()) == {"finished": True}
    assert list(tmp_path.iterdir()) == [path]


def test_checkpoint_recovery_registers_missing_archive_version(tmp_path):
    pytest.importorskip("gym")
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from card_plus.archive import RewardArchive

    code_dir = tmp_path / "code_0"
    code_dir.mkdir()
    reward = "def compute_dense_reward(action, obs):\n    return 0.0\n"
    for filename in ("general_0.py", "specific_0.py"):
        (code_dir / filename).write_text(reward, encoding="utf-8")
    (tmp_path / "llm_response_code_0.pkl").write_bytes(pickle.dumps({
        "message_history": [], "trajectories_for_check_list": [],
    }))
    (tmp_path / "checkpoint_1.pkl").write_bytes(pickle.dumps({
        "return_check_info": [0, 0, 1.0, True, ""],
        "train_info": [{"successes": [[1.0]]}, [], []],
        "rl_ran": True,
    }))
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable, "-m", "code_generation.self_reflection.crowdnav_exp_one_step",
            "--step", "1", "--log_path", str(tmp_path), "--checkpoint", "--use_archive_rollback",
        ],
        cwd=root, capture_output=True, text=True, timeout=45,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    archive = RewardArchive(run_dir=str(tmp_path))
    assert len(archive.versions) == 1
    assert archive.versions[0].iteration == 1
    assert archive.versions[0].reward_code == reward
    assert archive.versions[0].version_score == 1.0


@pytest.fixture
def crowdnav_step_inputs(tmp_path):
    pytest.importorskip("gym")
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")

    code_dir = tmp_path / "code_0"
    code_dir.mkdir()
    reward = "def compute_dense_reward(action, obs):\n    return 0.0\n"
    (code_dir / "specific_0.py").write_text(reward, encoding="utf-8")
    (tmp_path / "llm_response_code_0.pkl").write_bytes(pickle.dumps({
        "message_history": [], "trajectories_for_check_list": [],
    }))
    return SimpleNamespace(
        step=1, seed=1, log_path=str(tmp_path), exp_name="card",
        task_name="circle-crossing-v0", benchmark_name="crowdnav", checkpoint=False,
        use_return_check=False, load_model=False, train_seed_num=1,
    )


def test_step_recovers_secondary_seed_after_primary_checkpoint(tmp_path, monkeypatch, crowdnav_step_inputs):
    import numpy as np
    from code_generation.self_reflection import crowdnav_step

    args = crowdnav_step_inputs
    args.train_seed_num = 2
    attempts = []

    def train(*, seed, **kwargs):
        attempts.append(seed)
        if attempts == [1, 2]:
            raise OSError("secondary seed interrupted")
        return {"timesteps": np.array([30]), "successes": np.array([[seed / 2, np.nan]])}, [], []

    monkeypatch.setattr(crowdnav_step, "train_and_eval", train)
    monkeypatch.setattr(crowdnav_step, "build_step_feedback", lambda *args, **kwargs: "")
    with pytest.raises(OSError, match="secondary seed interrupted"):
        crowdnav_step.run_step(args)
    mean_path = tmp_path / "code_0" / "evaluations_mean.npz"
    assert (tmp_path / "checkpoint_1.pkl").is_file()
    assert not mean_path.exists()
    assert not (tmp_path / "rl_query_code_1.pkl").exists()

    args.checkpoint = True
    crowdnav_step.run_step(args)
    crowdnav_step.run_step(args)
    assert attempts == [1, 2, 2]
    with np.load(mean_path) as data:
        assert data["successes"].tolist() == [[0.5, 1.0]]


@pytest.mark.parametrize("mode", ["gate", "warn"])
def test_step_handles_missing_dataset_according_to_gate_mode(
    tmp_path, monkeypatch, crowdnav_step_inputs, mode,
):
    from code_generation.self_reflection import crowdnav_step

    args = crowdnav_step_inputs
    args.use_dataset_rescore = True
    args.dataset_mode = mode
    args.dataset_path = str(tmp_path / "missing")
    training = []

    def train(**kwargs):
        training.append(kwargs["seed"])
        return {}, [], []

    monkeypatch.setattr(crowdnav_step, "train_and_eval", train)
    monkeypatch.setattr(crowdnav_step, "build_step_feedback", lambda *args, **kwargs: "")
    if mode == "gate":
        with pytest.raises(FileNotFoundError, match="dataset_path not found"):
            crowdnav_step.run_step(args)
        assert training == []
        assert not (tmp_path / "checkpoint_1.pkl").exists()
    else:
        crowdnav_step.run_step(args)
        assert training == [1]
