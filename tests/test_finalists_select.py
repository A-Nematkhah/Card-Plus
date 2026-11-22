"""Unit tests for across-step SH finalist selection."""

import pytest

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from card_plus.archive import RewardArchive, VersionRecord
pytest.importorskip("gym")
pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")
from code_generation.self_reflection import crowdnav_finalists
from code_generation.self_reflection.crowdnav_finalists import (
    resolve_finalist_model_path,
    select_top_versions,
    short_checkpoint_path,
)


def _v(iteration: int, score: float, peak: float, rl: bool = True, auc: float = None) -> VersionRecord:
    return VersionRecord(
        iteration=iteration,
        reward_code=f"code_{iteration}",
        rl_ran=rl,
        success_curve=[0.0, peak],
        version_score=score,
        curve_auc=peak if auc is None else auc,
    )


def test_select_top_two_by_score_when_spread_large():
    versions = [
        _v(1, 0.1, 0.2),
        _v(2, 0.4, 0.5),
        _v(3, 0.3, 0.6),
        _v(4, 0.0, 0.0, rl=False),
    ]
    top = select_top_versions(versions, top_k=2)
    # max(score,peak): iter3=0.6, iter2=0.5
    assert [v.iteration for v in top] == [3, 2]


def test_select_skips_empty_code():
    versions = [
        VersionRecord(iteration=1, reward_code="", rl_ran=True, version_score=0.9),
        _v(2, 0.2, 0.3),
    ]
    top = select_top_versions(versions, top_k=2)
    assert [v.iteration for v in top] == [2]


def test_low_score_spread_prefers_peak():
    # All version_scores nearly equal (H=10 style); peak should decide.
    versions = [
        _v(1, 0.08, 0.15),
        _v(2, 0.07, 0.30),
        _v(3, 0.08, 0.15),
        _v(4, 0.02, 0.25),
    ]
    top = select_top_versions(versions, top_k=2)
    assert top[0].iteration == 2
    assert top[1].iteration == 4


def test_short_checkpoint_prefers_pt_and_ignores_zip(tmp_path: Path):
    tb = tmp_path / "code_2" / "seed_1" / "tensorboard_log"
    tb.mkdir(parents=True)
    (tb / "latest_model.zip").write_bytes(b"sac")
    assert short_checkpoint_path(tmp_path, iteration=3, seed=1) is None
    pt = tb / "latest_model.pt"
    pt.write_bytes(b"ppo")
    assert short_checkpoint_path(tmp_path, iteration=3, seed=1) == pt


def test_resolve_finalist_model_prefers_latest_pt(tmp_path: Path):
    tb = tmp_path / "seed_1" / "tensorboard_log" / "eval"
    tb.mkdir(parents=True)
    (tmp_path / "seed_1" / "tensorboard_log" / "latest_model.zip").write_bytes(b"z")
    latest_pt = tmp_path / "seed_1" / "tensorboard_log" / "latest_model.pt"
    latest_pt.write_bytes(b"p")
    assert resolve_finalist_model_path(tmp_path, seed=1) == latest_pt
    best_pt = tb / "best_model.pt"
    best_pt.write_bytes(b"b")
    assert resolve_finalist_model_path(tmp_path, seed=1) == latest_pt


def test_finalist_evaluates_checkpoint_with_best_final_success(tmp_path, monkeypatch):
    from code_generation.self_reflection import crowdnav_exp_one_step, crowdnav_results

    archive = RewardArchive(run_dir=str(tmp_path))
    archive.add(_v(1, 0.9, 0.9))
    archive.add(_v(2, 0.7, 0.7))
    curves = {1: [[1.0, 1.0], [0.0, 0.0]], 2: [[0.0, 1.0], [1.0, 0.0]]}

    def train_and_eval(*, step, specific_code_path, **kwargs):
        tb = Path(specific_code_path).parent / "seed_1" / "tensorboard_log"
        (tb / "eval").mkdir(parents=True)
        (tb / "latest_model.pt").write_bytes(f"final {step}".encode())
        (tb / "eval" / "best_model.pt").write_bytes(f"stale {step}".encode())
        return {"successes": np.asarray(curves[step])}, None, None

    def held_out_eval(args, *, model_path, reward_code, eval_seed, n_episodes):
        return {
            "success_rate": 0.5, "success_std": 0.5, "n_episodes": n_episodes,
            "eval_seed": eval_seed, "checkpoint": Path(model_path).read_text(),
            "reward_code": reward_code,
        }

    monkeypatch.setattr(crowdnav_exp_one_step, "train_and_eval", train_and_eval)
    monkeypatch.setattr(crowdnav_results, "publish_crowdnav_results", lambda path: path)
    monkeypatch.setattr(crowdnav_finalists, "held_out_eval", held_out_eval)
    monkeypatch.setattr(crowdnav_finalists, "Logger", lambda **kwargs: sys.stdout)
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    monkeypatch.setattr(sys, "stderr", sys.stderr)
    monkeypatch.setattr(sys, "argv", ["crowdnav_finalists", "--log_path", str(tmp_path)])

    crowdnav_finalists.main()

    report = json.loads((tmp_path / "finalists" / "report.json").read_text())
    assert report["best_iteration"] == 2
    assert report["held_out_eval"]["checkpoint"] == "final 2"
    assert report["held_out_eval"]["reward_code"] == "code_2"
    assert report["held_out_eval"]["eval_seed"] == 0
    assert (tmp_path / "card_plus_best" / "best_model.pt").read_bytes() == b"final 2"


@pytest.mark.parametrize(("eval_seed", "first_overlap"), [(1001, 2001), (502, 2001)])
def test_finalists_reject_overlapping_effective_ppo_seeds(tmp_path, monkeypatch, eval_seed, first_overlap):
    monkeypatch.setattr(sys, "argv", [
        "crowdnav_finalists", "--log_path", str(tmp_path), "--algo", "ppo",
        "--seed", "1", "--final_eval_seed", str(eval_seed),
    ])

    with pytest.raises(SystemExit, match=rf"scenario seed ranges overlap.*{first_overlap}"):
        crowdnav_finalists.main()

    assert not list(tmp_path.iterdir())


def test_held_out_eval_runs_on_loaded_policy_vector_env(monkeypatch):
    from code_generation.self_reflection import crowdnav_pp_env, crowdnav_ppo_train

    class PolicyEnv:
        closed = False

        def close(self):
            self.closed = True

    env = PolicyEnv()
    loader_options = {}

    def load_policy(path, **options):
        loader_options.update(options)
        return SimpleNamespace(actor_critic=object(), device="cpu", algo_args=object()), env

    def evaluate(policy, vec_env, device, algo_args, n_episodes):
        assert vec_env is env
        assert not env.closed
        assert n_episodes == 2
        return {
            "successes": np.array([[1.0, 0.0]]),
            "results": np.array([[6.0, -2.0]]),
            "ep_lengths": np.array([[2, 4]]),
        }

    def bypassed_vector_env(*args, **kwargs):
        raise AssertionError("held-out evaluation bypassed the policy vector environment")

    monkeypatch.setattr(crowdnav_pp_env, "make_dual_view_env", bypassed_vector_env)
    monkeypatch.setattr(crowdnav_ppo_train, "load_policy_adapter", load_policy)
    monkeypatch.setattr(crowdnav_ppo_train, "_eval_episodes", evaluate)
    report = crowdnav_finalists.held_out_eval(
        SimpleNamespace(max_episode_steps=4), model_path="model.pt",
        reward_code="reward", eval_seed=1001, n_episodes=2,
    )

    assert loader_options["phase"] == "test"
    assert loader_options["seed"] == 1001
    assert loader_options["reward_code"] == "reward"
    assert loader_options["max_episode_steps"] == 4
    assert report["success_rate"] == 0.5
    assert report["mean_return"] == 2.0
    assert report["mean_length"] == 3.0
    assert env.closed


def test_restart_reuses_completed_finalist(tmp_path, monkeypatch):
    import torch
    from code_generation.self_reflection import crowdnav_exp_one_step, crowdnav_results
    from code_generation.self_reflection.crowdnav_ppo_train import atomic_torch_save

    RewardArchive(run_dir=str(tmp_path)).add(_v(1, 0.9, 0.9))
    short = tmp_path / "code_0" / "seed_1" / "tensorboard_log"
    completed = tmp_path / "finalists" / "iter_1" / "seed_1" / "tensorboard_log"
    (completed / "eval").mkdir(parents=True)
    short.mkdir(parents=True)
    atomic_torch_save({"w": torch.tensor(0)}, str(short / "latest_model.pt"), steps=60, complete=True)
    model = completed / "latest_model.pt"
    atomic_torch_save({"w": torch.tensor(1)}, str(model), steps=60, complete=True)
    np.savez(completed / "eval" / "evaluations.npz", successes=[[1.0, 0.0]])
    original_checkpoint = model.read_bytes()

    def retrain(**kwargs):
        raise AssertionError("completed finalist was trained again")

    monkeypatch.setattr(crowdnav_exp_one_step, "train_and_eval", retrain)
    monkeypatch.setattr(crowdnav_results, "publish_crowdnav_results", lambda path: path)
    monkeypatch.setattr(crowdnav_finalists, "held_out_eval", lambda *a, **kw: {
        "success_rate": 0.5, "success_std": 0.5, "n_episodes": 2,
    })
    monkeypatch.setattr(crowdnav_finalists, "Logger", lambda **kwargs: sys.stdout)
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    monkeypatch.setattr(sys, "stderr", sys.stderr)
    monkeypatch.setattr(sys, "argv", [
        "crowdnav_finalists", "--log_path", str(tmp_path),
        "--short_train_steps", "60", "--train_max_steps", "120",
    ])

    crowdnav_finalists.main()

    report = json.loads((tmp_path / "finalists" / "report.json").read_text())
    assert report["results"][0]["final_success"] == 0.5
    assert model.read_bytes() == original_checkpoint
