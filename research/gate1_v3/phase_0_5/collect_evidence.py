"""Collect Phase 0.5 evidence without training or opening model archives."""
import contextlib
import json
from pathlib import Path

import numpy as np

from card_plus.dataset.collision_semantics import collision_metadata
from card_plus.dataset.policies import get_policy
from card_plus.dataset.provenance import file_sha256
from card_plus.dataset.recorder import min_separation
from card_plus.dataset.rescore import load_reward_fn_from_code, score_episode
from card_plus.dataset.schema import load_episode
from code_generation.self_reflection.crowdnav_sac_h10 import SACEnvironment
from research.gate1_v3 import sac_reward_smoke

OUT = Path("research/gate1_v3/phase_0_5")
PHASE0 = OUT.parent


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(name, body):
    with (OUT / name).open("x", encoding="utf-8") as stream:
        json.dump(body, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    import subprocess

    command = ["git", "lfs", "ls-files", "-l", "-I", f"{sac_reward_smoke.DATA.as_posix()}/**"]
    trusted = {line[67:]: line[:64] for line in subprocess.check_output(command, text=True).splitlines()}
    study = read("results/gate1_labeling_sac_h10_50k/plan.json")
    anchor = next(x for x in study["rewards"] if x["name"] == "progress_baseline")
    original_reward = sac_reward_smoke.REWARD
    trace = {}
    for outcome, row in read(PHASE0 / "sac_reward_smoke.json")["results"].items():
        path = Path(row["episode_path"])
        assert file_sha256(path) == trusted[path.as_posix()]
        episode = load_episode(path)
        before = min_separation(episode.scenario.initial_robot, episode.scenario.initial_humans)
        reward = load_reward_fn_from_code(anchor["code"])
        scores = score_episode(episode, reward)
        rows = []
        for step, value in zip(episode.steps, scores):
            rows.append({
                "t": step.t, "pre_clearance_m": before, "post_clearance_m": step.min_separation,
                "post_obs_clearance_m": float(step.obs[7]), "command": step.action.tolist(),
                "sim_success": step.success, "sim_timeout": step.timeout,
                "dense_reference_reward": float(value), **collision_metadata(step, before),
            })
            before = step.min_separation
        # The archived dense reference is verified through the exact SAC reward wrapper.
        sac_reward_smoke.REWARD = anchor["code"]
        try:
            with contextlib.redirect_stdout(None):
                replay = sac_reward_smoke.replay(episode, episode.scenario.test_case)
        finally:
            sac_reward_smoke.REWARD = original_reward
        trace[outcome] = {"source": row["episode_path"], "checkpoint_loaded": False,
                          "sac_replay": replay, "steps": rows[-4:]}
    direct = get_policy("go_to_goal")
    env = SACEnvironment("val", 20001)
    sample = []
    try:
        for case in range(8):
            obs, _ = env.reset()
            steps = 0
            while True:
                obs, _, terminated, truncated, info = env.step(np.asarray(direct(obs), dtype=np.float32))
                steps += 1
                if terminated or truncated:
                    break
            sample.append({"case": case, "seed": 20001 + case, "steps": steps,
                           "success": bool(info["success"]), "collision": bool(info["collided"]),
                           "timeout": bool(info["timeout"])})
    finally:
        env.close()
    write("collision_transition_trace.json", {
        "historical_first_negative_clearance_minus_collision_flag": {"original": {"-1": 216},
                                                                     "balanced": {"-1": 80}},
        "dense_reward_reference_registry_hash": anchor["code_hash"],
        "dense_reward_sac_replays": trace,
        "synthetic_case_tests": "tests/test_crowdnav_phase_0_5.py",
        "pilot_environment_smoke": {"policy": "go_to_goal", "episodes": sample},
        "simulator_steps": sum(r["sac_replay"]["steps"] for r in trace.values()) + sum(r["steps"] for r in sample),
        "optimizer_updates": 0,
        "llm_calls": 0,
    })


if __name__ == "__main__":
    main()
