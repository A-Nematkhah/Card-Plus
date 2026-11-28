import json

import pytest

pytest.importorskip("stable_baselines3")

from research.gate1_v3.phase_0_6.pilot_checkpoint import restore_checkpoint


def test_pilot_checkpoint_rejects_wrong_identity_before_load(tmp_path):
    (tmp_path / "checkpoint.json").write_text(json.dumps({"version": 1, "identity": {"reward": "R1"}}))
    with pytest.raises(ValueError, match="Incompatible pilot checkpoint"):
        restore_checkpoint(tmp_path, None, {"reward": "R0"})


def test_pilot_checkpoint_rejects_corrupt_payload_before_load(tmp_path):
    (tmp_path / "checkpoint.json").write_text(json.dumps({
        "version": 1, "identity": {}, "files": {"state.pkl": "bad", "model.zip": "bad", "replay.pkl.gz": "bad"},
    }))
    (tmp_path / "state.pkl").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Missing or corrupt pilot checkpoint file: state.pkl"):
        restore_checkpoint(tmp_path, None, {})
