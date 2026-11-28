import numpy as np
import pytest

from card_plus.dataset.transition_archive import (
    EMPTY, SCHEMA, iter_shards, open_recorder, relabel_shards,
)

SEED = 6_200_000
REWARD = """def compute_dense_reward(self, action, obs):
    return obs[0] - self.pre_obs[0] + 0.1 * action[1]
"""


def sample(step, reward=0.0):
    row = {k: np.zeros(shape, dtype=dtype) for k, (dtype, shape) in SCHEMA.items()}
    return {**row, "training_step": step, "episode_id": 1, "episode_step": step - 1,
            "effective_seed": SEED + 2000, "sac_reward": reward}


def test_interrupt_and_resume_keep_a_single_active_lineage(tmp_path):
    root = tmp_path / "archive"
    identity = {"run": "fixture"}
    with pytest.raises(KeyboardInterrupt):
        with open_recorder(root, identity, shard_size=4) as recorder:
            recorder.append(**sample(1))
            cursor = recorder.flush()
            recorder.append(**sample(2, reward=1.0))
            raise KeyboardInterrupt
    with open_recorder(root, identity, resume_cursor=cursor) as recorder:
        recorder.append(**sample(2, reward=2.0))
    active = [int(v) for _, batch in iter_shards(root) for v in batch["training_step"]]
    assert active == [1, 2]
    all_rows = [(shard["active"], batch["sac_reward"].tolist())
                for shard, batch in iter_shards(root, include_superseded=True)]
    assert all_rows == [(True, [0.0]), (False, [1.0]), (True, [2.0])]
    with pytest.raises(ValueError, match="active transition history"):
        with open_recorder(root, identity, resume_cursor={"step": 1, "head": "wrong"}):
            pytest.fail("accepted an invalid cursor")
    with open_recorder(root, identity, resume_cursor=EMPTY) as recorder:
        assert recorder.step == 0
    assert list(iter_shards(root)) == []


def test_corrupt_shard_is_rejected_on_read_and_resume(tmp_path):
    root = tmp_path / "archive"
    identity = {"run": "fixture"}
    with open_recorder(root, identity) as recorder:
        recorder.append(**sample(1))
        cursor = recorder.flush()
    path = next(root.glob("shard-*.npz"))
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        list(iter_shards(root))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        with open_recorder(root, identity, resume_cursor=cursor):
            pytest.fail("accepted a corrupt active shard")


def test_episode_boundaries_and_numeric_relabeling(tmp_path):
    root = tmp_path / "archive"
    with open_recorder(root, {"run": "fixture"}, shard_size=1) as recorder:
        obs = np.zeros(116, dtype=np.float32)
        pre = obs.copy()
        pre[0] = 2
        recorder.append(**{**sample(1), "pre_obs": pre, "next_obs": obs,
                           "geometric_overlap": True, "sim_collision": False})
        recorder.append(**{**sample(2), "pre_obs": obs, "next_obs": pre,
                           "sim_collision": True, "terminated": True})
    first, second = list(relabel_shards(root, REWARD))
    assert first[1].tolist() == [-2.0] and second[1].tolist() == [2.0]
    assert first[0]["geometric_overlap"][0] and not first[0]["sim_collision"][0]
    assert second[0]["sim_collision"][0] and second[0]["terminated"][0]


def test_recording_preserves_training_and_checkpoint_continuation(tmp_path):
    pytest.importorskip("stable_baselines3")
    from stable_baselines3 import SAC
    import torch

    from card_plus.dataset.numeric_reward import compile_numeric_reward
    from research.gate1_v3.phase_0_6.pilot_checkpoint import (
        PilotEnvironment, advance, fingerprint, replay_fingerprint, restore_checkpoint,
        rng_state, simulator_fingerprint,
    )
    from research.gate1_v3.transition_recording.runner import (
        TrainingObserver, checkpoint_link, publish_checkpoint,
    )

    def make_env():
        env = PilotEnvironment("train", SEED, compile_numeric_reward(REWARD))
        env.env.max_episode_steps = 9
        return env

    def make_model(env):
        return SAC("MlpPolicy", env, device="cpu", seed=SEED,
                   buffer_size=128, batch_size=8, learning_starts=4)

    def bind(env, recorder, resumed=False):
        observer = TrainingObserver(recorder)
        if resumed:
            observer.reset(env, env.previous_obs)
        env.reset_observer = observer.reset
        env.step_observer = observer.step

    def snapshot(model, env):
        return {
            "model": fingerprint(model.get_parameters()),
            "entropy": fingerprint(model.log_ent_coef),
            "replay": replay_fingerprint(model.replay_buffer),
            "rng": fingerprint(rng_state()),
            "observation": fingerprint(model._last_obs),
            "simulator": simulator_fingerprint(env),
            "space_rng": fingerprint(model.action_space.np_random.bit_generator.state),
            "updates": model._n_updates,
        }

    old_threads = torch.get_num_threads()
    old_mode = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    envs = []
    try:
        env = make_env()
        envs.append(env)
        control = make_model(env)
        states = []
        advance(control, 45, horizon=45, after_update=lambda model: states.append(snapshot(model, env)))
        path = tmp_path / "capture"
        path.mkdir()
        root = path / "transitions"
        identity = {"reward": "test"}
        env = make_env()
        envs.append(env)
        model = make_model(env)
        observed = []
        with open_recorder(root, identity, shard_size=7) as recorder:
            bind(env, recorder)
            advance(model, 14, horizon=45, after_update=lambda model: observed.append(snapshot(model, env)))
            checkpoint = publish_checkpoint(model, path, identity, recorder)
            assert checkpoint == checkpoint_link(path)[0]
            # The archive can be ahead of the latest checkpoint after interruption.
            advance(model, 20, horizon=45)
        checkpoint, cursor = checkpoint_link(path)
        env = make_env()
        envs.append(env)
        model = restore_checkpoint(checkpoint, env, identity)
        with open_recorder(root, identity, shard_size=7, resume_cursor=cursor) as recorder:
            bind(env, recorder, resumed=True)
            advance(model, 45, horizon=45, after_update=lambda model: observed.append(snapshot(model, env)))
        assert observed == states
        assert model.num_timesteps == 45 and model._n_updates > 0
        batches = [batch for _, batch in iter_shards(root)]
        np.testing.assert_array_equal(
            np.concatenate([batch["next_obs"] for batch in batches]),
            control.replay_buffer.next_observations[:45, 0],
        )
        flags = np.concatenate([batch["truncated"] for batch in batches])
        assert flags.any()
        pre = np.concatenate([batch["pre_obs"] for batch in batches])
        successor = np.concatenate([batch["next_obs"] for batch in batches])
        executed = np.concatenate([batch["executed_velocity"] for batch in batches])
        np.testing.assert_array_equal(executed.astype(np.float32), successor[:, 2:4])
        assert any(not np.array_equal(successor[i], pre[i + 1]) for i in np.flatnonzero(flags[:-1]))
        assert sum(shard["last"] - shard["first"] + 1
                   for shard, _ in iter_shards(root, include_superseded=True) if not shard["active"]) == 6
        for batch, values in relabel_shards(root, REWARD):
            np.testing.assert_array_equal(values.astype(np.float32), batch["sac_reward"])
    finally:
        for env in envs:
            env.close()
        torch.set_num_threads(old_threads)
        torch.use_deterministic_algorithms(old_mode)
