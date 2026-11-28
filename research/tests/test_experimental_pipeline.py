import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from card_plus.dataset.training_transitions import iter_shards
from code_generation.self_reflection import crowdnav_card_sac_h10 as pipeline
from code_generation.self_reflection import query_llm_crowdnav as query
from research.gate1_v3.experimental_gate import matched_violations, select
from research.gate1_v3.experimental_runner import episode_rng_path, read_episode_rng, write_episode_rng
from research.gate1_v3.offline_benchmark.registry import read, write

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "research/gate1_v3/experimental_run.v1.json"


class MockGenerator:
    def __init__(self, history):
        self.message_history = list(history)
        self.calls = 0

    def seed_first_generation(self, **kwargs):
        pass

    def seed_self_reflection(self, **kwargs):
        self.append_human(kwargs["inference_results"])

    def append_human(self, content):
        self.message_history.append(content)

    def propose_reward(self, *args, **kwargs):
        self.calls += 1
        code = ("def compute_dense_reward(action, obs):\n    return missing"
                if self.calls == 1 else f"def compute_dense_reward(action, obs):\n    return {self.calls} * obs[0]")
        return code, code, code

    def save_code(self, general, specific, step):
        # The production recovery path materializes the bound reward files.
        query.repair_reward_files(self.root, step, query.read_llm_response(self.root / f"llm_response_code_{step}.pkl"))


def test_seeded_selection_and_narrow_factual_violation():
    a, b = [SimpleNamespace(specific_code=str(n), slot=n, attempt=0, composite=n) for n in (1, 2)]
    assert select([a, b], "seeded", 7, 2) is select([b, a], "seeded", 7, 2)
    assert select([a, b], "legacy", 7, 2) is b
    pair = {"anchor": "a", "window": 5, "left": "l", "right": "r", "completion": ["arrival", "collision"], "durations": [1, 1]}
    raw = {"branches": {"l": {"values": [0]}, "r": {"values": [2]}}}
    assert len(matched_violations([pair], raw)) == 1
    assert not matched_violations([{**pair, "durations": [1, 2]}], raw)


def test_checkpoint_rng_sidecar_refuses_corruption_and_wrong_episode_boundary(tmp_path):
    cursor = {"step": 4, "head": "0" * 64}
    capture = SimpleNamespace(
        origin={"first_training_step": 3},
        rng_history=[[[0] * 624, 1, 0, 0.0]],
        env=SimpleNamespace(prefix=[None]),
    )
    write_episode_rng(tmp_path, cursor, capture)
    assert read_episode_rng(tmp_path, cursor)["states"] == capture.rng_history
    path = episode_rng_path(tmp_path, cursor)
    blob = path.read_bytes()
    path.write_bytes(blob[:-1] + bytes([blob[-1] ^ 1]))
    with pytest.raises(ValueError, match="Corrupt"):
        read_episode_rng(tmp_path, cursor)
    capture.origin["first_training_step"] = 2
    write_episode_rng(tmp_path, cursor, capture)
    with pytest.raises(ValueError, match="incompatible"):
        read_episode_rng(tmp_path, cursor)


@pytest.mark.skipif(os.environ.get("CARDPP_V3_LIVE_SMOKE") != "1", reason="explicit bounded live simulator smoke")
def test_mock_llm_real_recorded_sac_gate1_to_gate3(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    cfg = read(BASE)
    cfg.update(anchor_every=50, shard_size=64, max_training_steps=1500, max_evaluation_steps=2400, max_wall_seconds=360)
    config, output = tmp_path / "settings.json", tmp_path / "run"
    write(config, cfg)
    original = subprocess.run

    def make_mock(generator, directory, args, validate, history):
        mock = MockGenerator(history)
        mock.root = Path(directory)
        return mock

    def intercept(command, *args, **kwargs):
        if pipeline.QUERY_MODULE in command:
            with monkeypatch.context() as patch:
                patch.setattr(sys, "argv", [pipeline.QUERY_MODULE, *command[command.index(pipeline.QUERY_MODULE) + 1:]])
                query.main()
            return subprocess.CompletedProcess(command, 0)
        return original(command, *args, **kwargs)

    monkeypatch.setattr(query, "make_generator", make_mock)
    monkeypatch.setattr(query, "start_query_log", lambda *args: None)
    monkeypatch.setattr(pipeline.subprocess, "run", intercept)
    args = ["card", "--out", str(output), "--dataset", "results/datasets/crowdnav_ds_h10_balanced",
            "--gate1-v3-config", str(config), "--authorize-experimental-run", "--rounds", "2", "--candidates", "2",
            "--candidate-retries", "2", "--short-steps", "110", "--final-steps", "130", "--eval-every", "110",
            "--eval-episodes", "1", "--val-seed", "28000000", "--test-seed", "29000000"]
    monkeypatch.setattr(sys, "argv", args)
    pipeline.main()
    report = read(output / "comparison.json")
    for i in range(2):
        gate = output / "gate1_v3" / str(i)
        assert read(gate / "slot_0_attempt_0.json")["status"] == "invalid"
        assert read(gate / "decision.json")["eligible"] == 2
        assert "Confirmed:" in str(read(gate / "attempt_0_1.json")["messages"])
        for seed in cfg["seeds"]:
            root = output / f"code_{i}" / f"seed_{seed}"
            assert sum(len(p["action"]) for p in iter_shards(root / "transitions")) == 130
            assert list((root / "anchors").glob("*.json.gz"))
            ladder = read(root / "report.json")["history"]
            assert [p["gradient_updates"] for p in ladder] == [10, 30]
            assert all(p["cases"] for p in ladder)
    assert len(report["finalists"]) == 2 and all(p["test"]["cases"] for f in report["finalists"] for p in f["seeds"])
    monkeypatch.setattr(sys, "argv", [*args, "--resume"])
    pipeline.main()
    assert read(output / "comparison.json") == report
