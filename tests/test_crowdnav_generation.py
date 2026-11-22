from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("setting, expected", [(None, "constant-velocity"), (" YES ", "neural GST")])
def test_prompt_matches_policy_predictor(monkeypatch, setting, expected):
    pytest.importorskip("gym")
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from code_generation.self_reflection.benchmark_prompt import crowdnav_prompt

    if setting is None:
        monkeypatch.delenv("CARD_GST", raising=False)
    else:
        monkeypatch.setenv("CARD_GST", setting)
    prompt = crowdnav_prompt.build_crowdnav_system_prompt("circle-crossing-v0")
    assert expected in prompt
    assert ("neural GST" in prompt) == (setting is not None)
    assert "Prediction trajectories are unavailable to the reward function" in prompt
    assert "[rel_px, rel_py, rel_vx, rel_vy, radius]" in prompt
    assert "raw command" in prompt


def test_crowdnav_generation_retries_malformed_reply():
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    pytest.importorskip("openai")
    from code_generation.self_reflection.generation import AIMessage, ZeroShotGenerator

    source = "def compute_dense_reward(self, action, obs):\n    return 0.0, {}"
    generator = object.__new__(ZeroShotGenerator)
    generator.benchmark_name = "crowdnav"
    generator.max_try_num = 2
    generator.args = None
    generator.validation_function = Mock(return_value=(True, ""))
    generator.llm = Mock()
    generator.llm.invoke.side_effect = [
        AIMessage('I would call this "progress".'),
        AIMessage(f"```Python\n{source}\n```"),
    ]
    _, general, specific = generator.generate_code([], {}, 0, "first_generation")
    assert general == specific == source
    generator.validation_function.assert_called_once_with(source, None)


@pytest.mark.parametrize("reward, component", [(float("nan"), 0.0), (0.0, float("inf"))])
def test_crowdnav_validator_rejects_nonfinite_values(monkeypatch, reward, component):
    pytest.importorskip("gym")
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from code_generation.self_reflection import crowdnav_training
    from code_generation.self_reflection.crowdnav_env_utils import SUB_REWARD_PREFIX_LOCAL

    info = {f"{SUB_REWARD_PREFIX_LOCAL}progress": component}
    env = Mock()
    env.step.return_value = (None, reward, False, info)
    monkeypatch.setattr(crowdnav_training, "make_env", lambda *args, **kwargs: lambda: env)
    ok, reason = crowdnav_training.env_is_valid(
        "def compute_dense_reward(self, action, obs):\n    return 0.0, {}",
        SimpleNamespace(seed=1, max_episode_steps=200),
    )
    assert not ok
    assert "non-finite" in reason
    env.close.assert_called_once()
