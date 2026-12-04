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
    monkeypatch.chdir(tmp_path)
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
    save_checkpoint = ppo.atomic_torch_save

    def save_state(obj, path, *, steps, complete):
        if complete:
            eval_dir = Path(path).parent / "eval"
            assert (eval_dir / "evaluations.npz").is_file()
            assert (eval_dir / "final_eval.json").is_file()
        return save_checkpoint(obj, path, steps=steps, complete=complete)

    monkeypatch.setattr(ppo, "atomic_torch_save", save_state)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        _, metrics, _ = ppo.train_ppo(
            task_name="circle-crossing-v0",
            seed=1,
            total_steps=60,
            use_ground_truth_reward=True,
            reward_code=None,
            save_dir="relative-output",
            eval_freq_steps=30,
            n_eval_episodes=1,
            final_eval_episodes=1,
            max_episode_steps=2,
        )
    finally:
        torch.set_num_threads(previous_threads)

    assert metrics["timesteps"].tolist() == [30, 60]
    assert (tmp_path / "relative-output" / "latest_model.pt").is_file()


def test_ppo_feedback_ignores_padding_from_ragged_evaluation_rows():
    import numpy as np
    from code_generation.self_reflection.utils import get_learning_result_feedback_simple

    result = {
        "timesteps": np.array([30, 60]),
        "successes": np.array([[1.0, np.nan], [1.0, 0.0]]),
    }
    feedback = get_learning_result_feedback_simple(result, log_point_num=2)
    assert "success rate is 100.0%" in feedback
    assert "success rate is 50.0%" in feedback


@pytest.mark.parametrize(
    ("steps", "eval_frequency", "final_episodes"),
    [(60, 30, 0), (30, 0, 100), (30, 30, 100)],
    ids=["mid-training-only", "final-only", "one-update"],
)
def test_ppo_validation_scenarios_are_disjoint_without_training(
    tmp_path, monkeypatch, steps, eval_frequency, final_episodes,
):
    import numpy as np
    from card_plus.dataset.scenario_isolation import OFFSETS, state_digest
    from code_generation.self_reflection import crowdnav_pp_env, crowdnav_ppo_train as ppo

    monkeypatch.setenv("CARD_GST", "0")
    monkeypatch.setenv("CARD_DEVICE", "cpu")
    ppo._ensure_crowdnav_path()
    from rl.networks import model

    environments = {}
    simulators = {}
    make_env = ppo.make_pp_vec_env
    make_simulator = crowdnav_pp_env.make_gst_base_env
    seed = 41

    def track_simulator(*args, phase, **kwargs):
        env = make_simulator(*args, phase=phase, **kwargs)
        simulators[phase] = env.unwrapped
        return env

    def track_env(*args, **kwargs):
        vec_env, config, device = make_env(*args, **kwargs)
        environments[kwargs.get("phase", "train")] = vec_env
        return vec_env, config, device

    def identity(sim):
        robot = [float(value) for value in sim.robot.get_full_state_list()]
        humans = [[float(value) for value in human.get_full_state_list()] for human in sim.humans]
        return sim.rand_seed, state_digest(robot, humans)

    validation_cases = []

    class FixedPolicy:
        def __init__(self, *args):
            pass

        def reset_hidden(self):
            pass

        def predict(self, obs, deterministic):
            validation_cases.append(identity(simulators["val"]))
            return np.zeros(2, dtype=np.float32), None

    class StopBeforePolicy(Exception):
        pass

    def check_environments(*args, **kwargs):
        assert set(environments) == {"train", "val"}
        assert environments["train"] is not environments["val"]
        train_sim, val_sim = simulators["train"], simulators["val"]
        assert train_sim.phase == "train"
        assert val_sim.phase == "val"

        train_cases = []
        for _ in range(100):
            environments["train"].reset()
            train_cases.append(identity(train_sim))

        # One transition per evaluation episode, with no learner or optimizer.
        metrics = ppo._eval_episodes(None, environments["val"], None, None, 100)
        assert metrics["ep_lengths"].tolist() == [[1.0] * 100]
        train_seeds, train_states = map(set, zip(*train_cases))
        val_seeds, val_states = map(set, zip(*validation_cases))
        assert train_seeds == set(range(seed + OFFSETS["train"], seed + OFFSETS["train"] + 100))
        assert len(train_states) == 100
        assert val_seeds == set(range(seed, seed + val_sim.case_size["val"]))
        assert len(val_states) == 100
        assert train_seeds.isdisjoint(val_seeds)
        assert train_states.isdisjoint(val_states)
        raise StopBeforePolicy

    monkeypatch.setattr(crowdnav_pp_env, "make_gst_base_env", track_simulator)
    monkeypatch.setattr(ppo, "make_pp_vec_env", track_env)
    monkeypatch.setattr(ppo, "PolicyPredictAdapter", FixedPolicy)
    monkeypatch.setattr(model, "Policy", check_environments)
    with pytest.raises(StopBeforePolicy):
        ppo.train_ppo(
            task_name="circle-crossing-v0",
            seed=seed,
            total_steps=steps,
            use_ground_truth_reward=True,
            reward_code=None,
            save_dir=str(tmp_path / "run"),
            eval_freq_steps=eval_frequency,
            n_eval_episodes=100,
            final_eval_episodes=final_episodes,
            max_episode_steps=1,
        )
    assert not (tmp_path / "run").exists()
