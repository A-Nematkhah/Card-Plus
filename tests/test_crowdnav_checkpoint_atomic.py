"""Atomic PPO checkpoint save / corrupt detection."""

import pytest

from pathlib import Path

pytest.importorskip("gym")
pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")
import torch

from code_generation.self_reflection.crowdnav_ppo_train import (
    atomic_torch_save,
    is_usable_torch_checkpoint,
    read_checkpoint_meta,
    remove_corrupt_checkpoint,
)


def test_atomic_save_and_meta(tmp_path: Path):
    path = str(tmp_path / "latest_model.pt")
    atomic_torch_save({"w": torch.zeros(3)}, path, steps=12000, complete=False)
    assert is_usable_torch_checkpoint(path)
    meta = read_checkpoint_meta(path)
    assert meta["steps"] == 12000
    assert meta["complete"] is False
    atomic_torch_save({"w": torch.ones(3)}, path, steps=250000, complete=True)
    assert read_checkpoint_meta(path)["complete"] is True


def test_corrupt_checkpoint_detected(tmp_path: Path):
    path = str(tmp_path / "latest_model.pt")
    Path(path).write_bytes(b"not-a-real-pytorch-zip-file" + b"\0" * 128)
    assert not is_usable_torch_checkpoint(path)
    remove_corrupt_checkpoint(path)
    assert not Path(path).exists()


def test_mid_training_eval_uses_separate_environment(tmp_path, monkeypatch):
    from code_generation.self_reflection import crowdnav_ppo_train as ppo

    monkeypatch.setenv("CARD_GST", "0")
    make_env = ppo.make_pp_vec_env
    environments = []

    def track_env(*args, **kwargs):
        result = make_env(*args, **kwargs)
        environments.append(result[0])
        return result

    run_eval = ppo._eval_episodes

    def evaluate(actor, env, device, args, n_episodes):
        assert env is not environments[0], "evaluation reset the live training environment"
        return run_eval(actor, env, device, args, n_episodes)

    monkeypatch.setattr(ppo, "make_pp_vec_env", track_env)
    monkeypatch.setattr(ppo, "_eval_episodes", evaluate)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        _, metrics, _ = ppo.train_ppo(
            task_name="circle-crossing-v0",
            seed=1,
            total_steps=60,
            use_ground_truth_reward=True,
            reward_code=None,
            save_dir=str(tmp_path),
            eval_freq_steps=30,
            n_eval_episodes=1,
            final_eval_episodes=1,
            max_episode_steps=2,
        )
    finally:
        torch.set_num_threads(previous_threads)

    assert metrics["timesteps"].tolist() == [30, 60]
