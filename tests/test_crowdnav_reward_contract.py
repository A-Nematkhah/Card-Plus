from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

from card_plus.dataset.recorder import record_episode
from card_plus.dataset.rescore import load_reward_fn_from_code, score_episode
from card_plus.dataset.scenarios import capture_scenario, make_dataset_env
pytest.importorskip("gym")
pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")
from code_generation.self_reflection.crowdnav_env_utils import (
    ContinuousTaskWrapper,
    load_reward_function,
)


def test_archived_reward_keeps_numeric_components_and_action_cost():
    root = Path(__file__).resolve().parents[1]
    reward = root / "results/runs/crowdnav/PPO_GST_H20_2026-11-19-07-42-55/card_plus_best/specific.py"
    evaluate = load_reward_fn_from_code(reward.read_text(encoding="utf-8"))
    obs = np.zeros(16, dtype=np.float32)
    obs[4] = 2.0
    obs[2] = 0.5
    obs[6] = 0.3
    obs[7] = 0.5
    previous = obs.copy()
    previous[0] = -1.0
    evaluate.set_pre_obs(previous)

    total, components = evaluate(np.array([0.5, -0.5]), obs)

    assert components == pytest.approx({
        "progress": 2.5, "collision": 0.0, "comfort": 0.0,
        "action": -0.04, "freeze": 0.0, "success": 0.0,
    })
    assert total == pytest.approx(2.46)


def test_scalar_reward_passes_online_validation(monkeypatch):
    from code_generation.self_reflection.crowdnav_exp_one_step import env_is_valid
    from code_generation.self_reflection.crowdnav_pp_env import DualViewRewardWrapper

    for wrapper in (ContinuousTaskWrapper, DualViewRewardWrapper):
        monkeypatch.setattr(wrapper, "compute_dense_reward", wrapper.compute_dense_reward)
    args = SimpleNamespace(
        benchmark_name="crowdnav", task_name="circle-crossing-v0", seed=42, max_episode_steps=3
    )
    code = "def compute_dense_reward(self, action, obs):\n    return float(action[0])\n"

    valid, reason = env_is_valid(code, args)

    assert valid, reason


@pytest.mark.parametrize(
    ("parameters", "reward_body"),
    [
        ("self, action, obs", "delta = obs[0] - self.pre_obs[0]"),
        ("action, obs", "delta = obs[0]"),
    ],
)
@pytest.mark.parametrize("with_components", [False, True])
def test_recorded_episode_reward_matches_training(
    monkeypatch, parameters, reward_body, with_components
):
    expression = 'total, {"motion": delta}' if with_components else "total"
    code = (
        f"def compute_dense_reward({parameters}):\n"
        f"    {reward_body}\n"
        "    total = delta + action[0] - action[1]\n"
        f"    return {expression}\n"
    )
    scenario = capture_scenario(0, this_seed=42)
    episode = record_episode(scenario, lambda obs: np.array([0.25, -0.5]), max_steps=3)

    from code_generation.self_reflection.crowdnav_pp_env import DualViewRewardWrapper

    for wrapper in (ContinuousTaskWrapper, DualViewRewardWrapper):
        monkeypatch.setattr(wrapper, "compute_dense_reward", wrapper.compute_dense_reward)
    load_reward_function(code)
    base = make_dataset_env(
        scenario.task_name, this_seed=scenario.this_seed,
        phase=scenario.phase, test_case=scenario.test_case,
    )
    original_step = base.step

    def train_step(action):
        base.sim.phase = "train"
        try:
            return original_step(action)
        finally:
            base.sim.phase = scenario.phase

    monkeypatch.setattr(base, "step", train_step)
    env = ContinuousTaskWrapper(SimpleNamespace(), base, 3, False, False)
    try:
        initial_obs = env.reset()
        np.testing.assert_array_equal(initial_obs, episode.initial_obs)
        online = []
        for step in episode.steps:
            obs, reward, _, info = env.step(step.action.astype(np.float32))
            np.testing.assert_array_equal(obs, step.obs)
            if with_components:
                assert info["sub_reward/motion"] == pytest.approx(reward - 0.75)
            online.append(reward)
    finally:
        env.close()

    offline = score_episode(episode, load_reward_fn_from_code(code))
    np.testing.assert_allclose(offline, online, rtol=0, atol=1e-12)
