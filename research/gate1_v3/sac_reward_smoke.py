"""Check saved SAC transitions through Gymnasium and SB3's vector adapter."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
from time import perf_counter, process_time

import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv

from card_plus.dataset.numeric_reward import compile_numeric_reward
from card_plus.dataset.rescore import load_reward_fn_from_code, score_episode
from card_plus.dataset.schema import load_episode
from code_generation.self_reflection.crowdnav_sac_h10 import SACEnvironment

OUT = Path("research/gate1_v3")
DATA = Path("results/datasets/crowdnav_h10_v1")
REWARD = """def compute_dense_reward(self, action, obs):
    return obs[0] - self.pre_obs[0] + action[0] - action[1]
"""


def sha_obs(obs):
    return hashlib.sha256(np.asarray(obs, dtype="<f4").tobytes()).hexdigest()


def replay(ep, case):
    spec = ep.scenario

    def make_env():
        env = SACEnvironment(spec.phase, spec.this_seed, compile_numeric_reward(REWARD))
        env.env.sim.case_counter[spec.phase] = case
        return env

    vec = DummyVecEnv([make_env])
    try:
        obs = vec.reset()[0]
        np.testing.assert_array_equal(obs, ep.initial_obs)
        ground_truth_outcome = ("success", "collided", "timeout")
        actual_rewards = []
        for step in ep.steps:
            action = step.action.astype(np.float32)
            new_obs, reward, done, info = vec.step(action[None, :])
            flags = info[0]
            transition_obs = flags["terminal_observation"] if done[0] else new_obs[0]
            np.testing.assert_array_equal(transition_obs, step.obs)
            assert bool(done[0]) == step.done
            for flag in ground_truth_outcome:
                assert bool(flags[flag]) == getattr(step, flag)
            actual_rewards.append(float(reward[0]))
        expected_rewards = score_episode(ep, load_reward_fn_from_code(REWARD))
        np.testing.assert_array_equal(actual_rewards, expected_rewards.astype(np.float32))
        assert not np.array_equal(new_obs[0], transition_obs)
        assert flags["TimeLimit.truncated"] == ep.steps[-1].timeout
        return {
            "case": case, "steps": len(ep.steps), "initial_obs_sha256": sha_obs(obs),
            "final_obs_sha256": sha_obs(transition_obs), "auto_reset_obs_sha256": sha_obs(new_obs[0]),
            "TimeLimit.truncated": bool(flags["TimeLimit.truncated"]),
            "negative_clearance_step": next((s.t for s in ep.steps if s.obs[7] < 0), None),
            "collision_flag_step": next((s.t for s in ep.steps if s.collided), None),
            "reward_parity": True,
        }
    finally:
        vec.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT / "sac_reward_smoke.json")
    args = parser.parse_args()
    started, cpu = perf_counter(), process_time()
    rows = json.loads((DATA / "index.json").read_text(encoding="utf-8"))
    lfs = subprocess.check_output(
        ["git", "lfs", "ls-files", "-l", "-I", f"{DATA.as_posix()}/**"], text=True,
    )
    trusted = {line[67:]: line[:64] for line in lfs.splitlines()}
    results = {}
    attempts = Counter()
    for row in rows:
        outcome = row.get("outcome")
        if outcome in results or outcome not in {"success", "collided", "timeout"}:
            continue
        path = DATA / row["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == trusted[path.as_posix()]
        episode = load_episode(path)
        # Avoid wrapped test case counters on the SB3 auto-reset.
        if episode.scenario.test_case >= 499:
            continue
        attempts[outcome] += 1
        results[outcome] = {
            **replay(episode, episode.scenario.test_case),
            "episode_path": path.as_posix(),
        }
        if len(results) == 3:
            break
    assert set(results) == {"success", "collided", "timeout"}, attempts
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump({
            "results": results, "new_simulator_transitions": sum(r["steps"] for r in results.values()),
            "reset_count_including_auto_resets": 6, "optimizer_updates": 0, "llm_calls": 0,
            "wall_seconds": perf_counter() - started, "process_cpu_seconds": process_time() - cpu,
        }, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("SAC replay passed for success, collision and timeout.")


if __name__ == "__main__":
    main()
