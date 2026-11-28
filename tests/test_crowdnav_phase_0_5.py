from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from card_plus.dataset.collision_semantics import collision_metadata
from card_plus.dataset.provenance import collection_provenance, file_sha256, learned_source
from card_plus.dataset.scenario_isolation import (
    CASE_SIZES, Reservation, check_configured_protocol, check_isolation, state_digest,
)


@pytest.mark.parametrize(
    "phase,seed,case,workers",
    [("test", 1001, 0, 1), ("val", 2000, 0, 2), ("test", 1000, 500, 1)],
)
def test_effective_overlap_despite_different_nominal_seeds(phase, seed, case, workers):
    with pytest.raises(ValueError, match="Effective seed overlap"):
        check_isolation({
            "train": [Reservation("train", 1, 0, 1, CASE_SIZES["train"])],
            "final": [Reservation(phase, seed, case, 3, CASE_SIZES[phase], workers)],
        })


def test_hash_overlap_detected_independently_of_seed():
    h = state_digest({"px": 1}, [{"px": 0}])
    with pytest.raises(ValueError, match="initial_state_sha256 overlap"):
        check_isolation(
            {"train": [Reservation("train", 1, 0, 1, 10)],
             "final": [Reservation("test", 9000, 0, 1, 10)]},
            {"train": [{"initial_state_sha256": h}], "final": [{"initial_state_sha256": h}]},
        )


def test_protocol_covers_all_roles_and_actual_runner(tmp_path, monkeypatch):
    roles = ("train", "development", "calibration", "validation", "final")
    parts = {role: Reservation("train", (i + 1) * 100, 0, 10, CASE_SIZES["train"])
             for i, role in enumerate(roles)}
    path = tmp_path / "protocol.json"
    doc = {"version": 1, "environment": {"human_num": 10, "randomization": "with_random"},
           "partitions": {key: [asdict(value)] for key, value in parts.items()}}
    path.write_text(json.dumps(doc))
    monkeypatch.setenv("CARD_SCENARIO_PROTOCOL", str(path))
    check_configured_protocol(10, "with_random", {"train": [parts["train"]]})
    with pytest.raises(ValueError, match="outside protocol"):
        check_configured_protocol(10, "with_random", {
            "train": [Reservation("train", 100, 0, 11, CASE_SIZES["train"])],
        })
    with pytest.raises(ValueError, match="environment"):
        check_configured_protocol(15, "with_random", {})
    del doc["partitions"]["calibration"]
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="All five"):
        check_configured_protocol(10, "with_random", {})


def declaration(checkpoint):
    return {
        "schema_version": 1, "checkpoint_sha256": file_sha256(checkpoint),
        "algorithm": "SAC", "policy_architecture": "MlpPolicy", "training_seed": 1,
        "training_steps": 10,
        "training_partition": asdict(Reservation("train", 1, 0, 10, CASE_SIZES["train"])),
        "environment": {"human_num": 10, "randomization": "with_random"},
        "dependencies": {"stable-baselines3": "2.9.0"},
        "observation_schema_version": "flat-116", "action_schema_version": "box2",
        "simulator_revision": "declared-revision", "repository_revision": "declared-revision",
    }


def test_learned_policy_requires_declaration_before_loading(tmp_path):
    from card_plus.dataset.collect import collect

    checkpoint = tmp_path / "checkpoint.zip"
    checkpoint.write_bytes(b"fixture")
    with pytest.raises(ValueError, match="requires --sac-provenance"):
        collect(tmp_path / "output", policies=["sac"], sac_path=str(checkpoint))
    assert not (tmp_path / "output").exists()


def test_provenance_changes_with_checkpoint_and_settings(tmp_path):
    checkpoint = tmp_path / "checkpoint.zip"
    doc = tmp_path / "declared.json"
    manifest = tmp_path / "manifest.json"
    checkpoint.write_bytes(b"first")
    manifest.write_text("{}")
    doc.write_text(json.dumps(declaration(checkpoint)))
    initial = learned_source(checkpoint, doc)
    one = collection_provenance(tmp_path, {"noise_std": 0.2}, initial, ["manifest.json"])
    two = collection_provenance(tmp_path, {"noise_std": 0.3}, initial, ["manifest.json"])
    assert one["fingerprint_sha256"] != two["fingerprint_sha256"]
    assert one["content_sha256"] == two["content_sha256"]
    checkpoint.write_bytes(b"second")
    with pytest.raises(ValueError, match="SHA-256"):
        learned_source(checkpoint, doc)
    doc.write_text(json.dumps(declaration(checkpoint)))
    changed = learned_source(checkpoint, doc)
    three = collection_provenance(tmp_path, {"noise_std": 0.2}, changed, ["manifest.json"])
    assert three["fingerprint_sha256"] != one["fingerprint_sha256"]


@pytest.fixture
def transition(monkeypatch):
    pytest.importorskip("gym")
    from code_generation.self_reflection.crowdnav_env_utils import make_crowdnav_env

    env = make_crowdnav_env("circle-crossing-v0", {"human_num": 1, "randomization": "no_random"})
    env.seed(4)
    env.reset()
    from crowd_sim.envs.utils.action import ActionXY

    sim = env.sim
    monkeypatch.setattr(sim, "get_human_actions", lambda: [ActionXY(0.0, 0.0)])

    def setup(distance, *, radius=0.125, at_goal=False, at_deadline=False):
        robot, human = sim.robot, sim.humans[0]
        robot.radius = human.radius = radius
        robot.px = robot.py = human.py = 0.0
        human.px = distance
        robot.gx, robot.gy = (0.0 if at_goal else 5.0), 0.0
        sim.global_time = sim.time_limit - 1 if at_deadline else 0.0
        return env

    yield setup
    env.close()


@pytest.mark.parametrize(
    "distance,radius,command,goal,deadline,overlap,collision,terminal",
    [
        (1.0, 0.125, 0, False, False, False, False, None),
        (0.25, 0.125, 0, False, False, False, False, None),
        (0.375, 0.125, 1, False, False, True, False, None),
        (0.125, 0.03125, 1, False, False, False, False, None),
        (0.125, 0.125, 0, True, False, True, True, "collided"),
        (0.125, 0.125, 0, True, True, True, False, "timeout"),
        (0.125, 0.125, 0, False, False, True, True, "collided"),
    ],
)
def test_real_simulator_transition_order(
    transition, distance, radius, command, goal, deadline, overlap, collision, terminal,
):
    env = transition(distance, radius=radius, at_goal=goal, at_deadline=deadline)
    _, _, done, info = env.step(np.array([command, 0], dtype=np.float32))
    assert bool(info["collided"]) is collision
    assert not info["success"]
    assert done == (terminal is not None)
    if terminal:
        assert info[terminal]
    clearance = abs(env.sim.robot.px - env.sim.humans[0].px) - 2 * radius
    step = SimpleNamespace(t=0, collided=collision, done=done, min_separation=clearance)
    fields = collision_metadata(step, distance - 2 * radius)
    assert fields["geometric_overlap"] is overlap
    assert fields["swept_collision"] is None
    if distance == 0.125 and radius == 0.03125:
        assert env.sim.robot.px > env.sim.humans[0].px  # Analytic crossing with clear endpoints.
    if overlap and terminal is None:
        assert fields["event_transition_index"] is None
        _, _, next_done, next_info = env.step(np.zeros(2, dtype=np.float32))
        assert next_done and next_info["collided"]


def test_phase0_sac_reward_parity(tmp_path):
    import subprocess
    import sys

    pytest.importorskip("stable_baselines3")
    root = Path(__file__).resolve().parents[1]
    report = tmp_path / "sac.json"
    subprocess.run(
        [sys.executable, "-m", "research.gate1_v3.sac_reward_smoke", "--out", str(report)],
        cwd=root, check=True,
    )
    outcomes = json.loads(report.read_text())["results"]
    assert set(outcomes) == {"success", "collided", "timeout"}
    assert all(row["reward_parity"] for row in outcomes.values())
