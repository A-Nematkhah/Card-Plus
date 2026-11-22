from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from card_plus.archive import RewardArchive, extract_mean_return
from card_plus.dataset.rescore import load_reward_fn_from_code


def test_install_downloads_assets_with_bundled_module():
    root = Path(__file__).resolve().parents[1]
    script = (root / "install/install.sh").read_text()
    assert "python -m mani_skill2.utils.download_asset all -y" in script
    assert (root / "ManiSkill2/mani_skill2/utils/download_asset.py").is_file()
    assert "cd run_maniskill" not in script


@pytest.mark.parametrize("body", ["import os", "return np.load('missing')", "while True: pass"])
def test_reward_rejects_non_numeric_operations(body):
    with pytest.raises(ValueError):
        load_reward_fn_from_code("def compute_dense_reward(self, action, obs):\n    " + body)


def test_return_ignores_padding_and_empty_evaluations():
    assert extract_mean_return({"results": [[2, np.nan], [4, 8]]}) == 4
    assert extract_mean_return({"results": [[np.nan]]}) is None


def test_wait_for_first_available_key(monkeypatch):
    pytest.importorskip("openai")
    import key_manager

    manager = object.__new__(key_manager.XAIKeyManager)
    manager.keys = ["a", "b"]
    manager.index = 0
    manager.cooldown_until = {"a": 120, "b": 110}
    clock = Mock()
    clock.time.side_effect = [100, 110, 110]
    monkeypatch.setattr(key_manager, "time", clock)
    assert manager._select_available_key() == "b"
    clock.sleep.assert_called_once_with(10)


def test_failed_archive_replace_preserves_previous_file(tmp_path, monkeypatch):
    import os
    archive = RewardArchive()
    path = tmp_path / "archive.json"
    path.write_text("previous")
    monkeypatch.setattr(os, "replace", Mock(side_effect=OSError("busy")))
    with pytest.raises(OSError):
        archive.save(path)
    assert path.read_text() == "previous"
    assert list(tmp_path.iterdir()) == [path]
