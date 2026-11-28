import gzip
import hashlib

import numpy as np
import pytest

from card_plus.dataset.training_transitions import TransitionArchive
from research.gate1_v3.state_anchors import anchors


def test_anchor_rejects_mutation(tmp_path):
    path = anchors.publish(tmp_path, {"version": anchors.VERSION})
    path.write_bytes(gzip.compress(b'{"version": 1}'))
    with pytest.raises(ValueError, match="SHA-256"):
        anchors.load_anchor(path)


def test_undurable_prefix_and_incompatible_config_fail_closed(tmp_path):
    from research.gate1_v3.phase_0_6.pilot_checkpoint import PilotEnvironment, rng_state, restore_rng
    from research.gate1_v3.state_anchors.smoke import SEED, attach

    old_rng = rng_state()
    env = PilotEnvironment("train", SEED)
    root = tmp_path / "transitions"
    try:
        with TransitionArchive(
            root, run_id="partial",
            provenance={"reward_sha256": hashlib.sha256(b"native simulator reward").hexdigest()},
        ) as archive:
            writer = attach(env, archive)
            anchors.Capture(env, writer, tmp_path / "anchors", [0])
            env.reset()
            result = env.step(np.zeros(2, dtype=np.float32))
            assert not any(result[2:4])  # Deliberately incomplete episode.
            path = next((tmp_path / "anchors").glob("*.json.gz"))
            with pytest.raises(ValueError, match="committed transition history"):
                anchors.verify(path, root)
        assert anchors.verify(path, root)["exact"]
        payload = anchors.load_anchor(path)
        payload["configuration"]["max_episode_steps"] -= 1
        payload["configuration_sha256"] = anchors.canonical_digest(payload["configuration"])
        incompatible = anchors.publish(tmp_path, payload)
        with pytest.raises(ValueError, match="Incompatible simulator configuration"):
            anchors.verify(incompatible, root)
        with pytest.raises(ValueError, match="Reward source"):
            anchors.verify(path, root, "wrong")
    finally:
        env.close()
        restore_rng(old_rng)
