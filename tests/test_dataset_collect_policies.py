"""Collect policy expansion + noisy wrapper (no simulator)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from card_plus.dataset.collect import _expand_policy_jobs
from card_plus.dataset.policies import get_policy, wrap_noisy_policy


def test_expand_random_and_noisy_jobs():
    jobs = _expand_policy_jobs(
        ["go_to_goal", "random", "noisy_go_to_goal"],
        random_seeds=[0, 1],
        noise_seeds=[7],
        noise_std=0.3,
        sac_path=None,
    )
    names = [j[0] for j in jobs]
    assert "go_to_goal" in names
    assert "random_s0" in names and "random_s1" in names
    assert any(n.startswith("noisy_goto_") for n in names)


def test_noisy_policy_changes_action():
    base = get_policy("go_to_goal")
    noisy = wrap_noisy_policy(base, noise_std=0.5, seed=0)
    obs = np.zeros(16 + 5 * 20, dtype=np.float64)
    obs[0:2] = (0.0, 0.0)
    obs[4:6] = (1.0, 0.0)
    a0 = base(obs)
    a1 = noisy(obs)
    assert a0.shape == (2,)
    assert a1.shape == (2,)
    assert not np.allclose(a0, a1)


def test_collect_help_works_on_windows_code_page():
    result = subprocess.run(
        [sys.executable, "-m", "card_plus.dataset", "--help"],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "PYTHONIOENCODING": "cp1252"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "--selection" in result.stdout


def test_collection_publishes_only_after_provenance_succeeds(tmp_path, monkeypatch):
    from card_plus.dataset import collect
    from card_plus.dataset.schema import DATASET_FORMAT_VERSION, Episode, ScenarioSpec

    destination = tmp_path / "dataset"
    destination.mkdir()
    scenario = ScenarioSpec(
        scenario_id="case0", task_name="circle-crossing-v0", this_seed=20,
        phase="test", test_case=0, human_num=1, time_step=0.25, time_limit=10,
        randomization="no_random", difficulty={"humans_near_path": 0.0},
    )
    monkeypatch.setattr(collect, "build_stratified_manifest", lambda *a, **kw: [scenario])
    monkeypatch.setattr(collect, "record_episode", lambda spec, policy, *, policy_name, **kw:
                        Episode(DATASET_FORMAT_VERSION, spec, policy_name, [], initial_obs=np.zeros(116)))
    monkeypatch.setattr(collect, "summarize_manifest", lambda specs: {})
    publish_provenance = collect.collection_provenance

    def fail_provenance(staging, *args):
        assert (staging / "scenario_split.json").is_file()
        assert list(destination.iterdir()) == []
        raise OSError("provenance interrupted")

    monkeypatch.setattr(collect, "collection_provenance", fail_provenance)
    options = dict(n_cases=1, human_num=1, policies=["stationary", "go_to_goal"])
    with pytest.raises(OSError, match="provenance interrupted"):
        collect.collect(destination, **options)
    assert list(tmp_path.iterdir()) == [destination]
    assert list(destination.iterdir()) == []

    monkeypatch.setattr(collect, "collection_provenance", publish_provenance)
    assert collect.collect(destination, **options)["n_episodes"] == 2
    index = json.loads((destination / "index.json").read_text(encoding="utf-8"))
    provenance = json.loads((destination / "provenance.json").read_text(encoding="utf-8"))
    assert set(provenance["file_sha256"]) >= {"scenario_split.json", *(row["path"] for row in index)}
    assert all((destination / row["path"]).is_file() for row in index)
    with pytest.raises(FileExistsError):
        collect.collect(destination, **options)
