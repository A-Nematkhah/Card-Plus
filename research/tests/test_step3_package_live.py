"""Live H10 acceptance for the supplied Step 3 archive contract."""

import numpy as np
import pytest

from card_plus.dataset.training_transitions import ArchiveError, TransitionArchive, iter_shards, relabel_shards

SOURCE = """def compute_dense_reward(self, action, obs):
    return obs[0] - self.pre_obs[0] + 0.17 * action[1]
"""
SEED = 6_260_000


def test_package_with_actual_sac_and_checkpoint(tmp_path):
    from stable_baselines3 import SAC
    import torch

    from card_plus.dataset.numeric_reward import compile_numeric_reward
    from research.gate1_v3.phase_0_6.pilot_checkpoint import (
        PilotEnvironment, advance, fingerprint, replay_fingerprint, restore_checkpoint,
        rng_state, simulator_fingerprint,
    )
    from research.gate1_v3.transition_recording.package_runner import PackageWriter
    from research.gate1_v3.transition_recording.runner import TrainingObserver, checkpoint_link, publish_checkpoint

    def make_env():
        env = PilotEnvironment("train", SEED, compile_numeric_reward(SOURCE))
        env.env.max_episode_steps = 9  # Force time-limit transitions in the smoke only.
        envs.append(env)
        return env

    def make_model(env):
        return SAC("MlpPolicy", env, device="cpu", seed=SEED,
                   buffer_size=128, batch_size=8, learning_starts=4)

    def attach(env, writer, resumed=False):
        observer = TrainingObserver(writer)
        if resumed:
            observer.reset(env, env.previous_obs)
        env.reset_observer = observer.reset
        env.step_observer = observer.step

    def snapshot(model, env):
        return fingerprint((
            model.get_parameters(), model.log_ent_coef, replay_fingerprint(model.replay_buffer),
            rng_state(), simulator_fingerprint(env), model.action_space.np_random.bit_generator.state,
            model.num_timesteps, model._n_updates,
        ))

    old_threads = torch.get_num_threads()
    old_mode = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    envs = []
    try:
        control_env = make_env()
        control = make_model(control_env)
        states = []
        advance(control, 45, horizon=45, after_update=lambda model: states.append(snapshot(model, control_env)))
        env = make_env()
        model, traced = make_model(env), []
        root = tmp_path / "package"
        identity = {"smoke": "package-learned-reward"}
        archive_args = {"run_id": "live-h10", "provenance": identity, "shard_rows": 4}
        with TransitionArchive(root, **archive_args) as archive:
            writer = PackageWriter(archive, SEED)
            attach(env, writer)
            advance(model, 14, horizon=45, after_update=lambda model: traced.append(snapshot(model, env)))
            publish_checkpoint(model, tmp_path, identity, writer)
        path, cursor = checkpoint_link(tmp_path)
        restored_env = make_env()
        model = restore_checkpoint(path, restored_env, identity)
        token = cursor["package_token"]
        with TransitionArchive(root, resume_token=token, **archive_args) as archive:
            writer = PackageWriter(archive, SEED)
            attach(restored_env, writer, resumed=True)
            advance(model, 45, horizon=45, after_update=lambda model: traced.append(snapshot(model, restored_env)))
            final_token = archive.checkpoint_token()
        assert traced == states and model._n_updates > 0
        batches = list(iter_shards(root))
        columns = {key: np.concatenate([batch[key] for batch in batches]) for key in batches[0]}
        np.testing.assert_array_equal(columns["training_step"], np.arange(45))
        np.testing.assert_array_equal(columns["next_obs"], control.replay_buffer.next_observations[:45, 0])
        np.testing.assert_array_equal(columns["sac_reward"], control.replay_buffer.rewards[:45, 0])
        np.testing.assert_array_equal(columns["applied_action"].astype(np.float32), columns["next_obs"][:, 2:4])
        assert columns["applied_action_known"].all()
        assert np.any(columns["simulator_reward"] != columns["sac_reward"])
        assert columns["truncated"].any()
        assert any(not np.array_equal(columns["next_obs"][i], columns["pre_obs"][i + 1])
                   for i in np.flatnonzero(columns["truncated"][:-1]))
        values = np.concatenate(list(relabel_shards(root, SOURCE)))
        np.testing.assert_array_equal(values.astype(np.float32), columns["sac_reward"])
        # Interrupt a live continuation after one full shard has been published.
        with pytest.raises(KeyboardInterrupt):
            with TransitionArchive(root, resume_token=final_token, **archive_args) as archive:
                attach(restored_env, PackageWriter(archive, SEED), resumed=True)

                def interrupt(model):
                    if model.num_timesteps == 50:
                        raise KeyboardInterrupt

                advance(model, 51, horizon=51, after_update=interrupt)
        assert sum(len(batch["training_step"]) for batch in iter_shards(root)) == 49
        with pytest.raises(ArchiveError, match="prefix mismatch"):
            TransitionArchive(root, resume_token=final_token, **archive_args)
        assert sum(len(batch["training_step"]) for batch in iter_shards(root)) == 49
    finally:
        for env in envs:
            env.close()
        torch.set_num_threads(old_threads)
        torch.use_deterministic_algorithms(old_mode)
