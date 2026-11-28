"""Run bounded checkpoint parity trials in separate Windows/Python processes."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.buffers import ReplayBuffer
import torch

from card_plus.dataset.numeric_reward import compile_numeric_reward
from research.gate1_v3.phase_0_6.pilot_checkpoint import (
    PilotEnvironment, advance, components, evaluate_pilot, fingerprint, replay_fingerprint,
    resolve_identity, restore_checkpoint, rng_state, save_checkpoint, simulator_fingerprint,
)

SEED = 6000000
EVAL_SEED = 8000000
HORIZON = 280
MID = 11
SPEC = {
    "seed": SEED, "eval_seed": EVAL_SEED, "horizon": HORIZON, "mid": MID,
    "buffer_size": 512, "batch_size": 8, "learning_starts": 3, "torch_threads": 1,
}


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def worker(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dense = None
    if args.reward == "R1":
        study = json.loads(Path("results/gate1_labeling_sac_h10_50k/plan.json").read_text(encoding="utf-8"))
        dense = next(row["code"] for row in study["rewards"] if row["name"] == "progress_baseline")
    reward_fn = compile_numeric_reward(dense) if dense is not None else None
    identity = resolve_identity(fingerprint(dense), fingerprint(SPEC), fingerprint([SEED, EVAL_SEED]))
    resets, steps, samples, trace = [], [], [], []
    reconstruction = {"steps": 0, "resets": 0}
    evaluations = []

    def on_reset(env, obs):
        if env.reconstructing:
            reconstruction["resets"] += 1
            return
        resets.append({
            "steps_before": len(steps), "effective_seed": int(env.env.sim.rand_seed),
            "state": simulator_fingerprint(env), "observation": fingerprint(obs),
        })

    def on_step(env, action, result):
        if env.reconstructing:
            reconstruction["steps"] += 1
            return
        obs, reward, terminated, truncated, info = result
        steps.append({
            "observation": fingerprint(obs), "command": np.asarray(action).tolist(), "reward": reward,
            "terminated": terminated, "truncated": truncated,
            "seed": int(env.env.sim.rand_seed), "simulator": simulator_fingerprint(env),
            "flags": [int(info[k]) for k in ("success", "collided", "timeout")],
        })

    original = ReplayBuffer._get_samples

    def sampled(buffer, batch_inds, env=None):
        samples.append(batch_inds.tolist())
        return original(buffer, batch_inds, env)

    ReplayBuffer._get_samples = sampled
    env = PilotEnvironment("train", SEED, reward_fn, reset_observer=on_reset, step_observer=on_step)
    if args.path == "resume":
        model = restore_checkpoint(args.checkpoint, env, identity)
    else:
        model = SAC("MlpPolicy", env, seed=SEED, device="cpu",
                    buffer_size=SPEC["buffer_size"], learning_starts=SPEC["learning_starts"],
                    batch_size=SPEC["batch_size"])

    def state(model):
        vec, monitor, live = components(model)
        return {
            "count": model.num_timesteps, "updates": model._n_updates, "episodes": model._episode_num,
            "horizon": model._total_timesteps, "schedule": model._current_progress_remaining,
            "parameters_and_optimizers": fingerprint(model.get_parameters()),
            "entropy_state": fingerprint(model.log_ent_coef),
            "replay": replay_fingerprint(model.replay_buffer),
            "live_simulator": simulator_fingerprint(live),
            "last_observation": fingerprint(model._last_obs),
            "reset_seeds": list(vec._seeds),
            "episode_rewards": fingerprint(monitor.rewards),
            "global_rng": fingerprint(rng_state()),
            "gym_rng": fingerprint([
                None if s is None else s.bit_generator.state
                for s in (live._np_random, model.action_space._np_random, model.observation_space._np_random)
            ]),
        }

    start = state(model) if args.path == "resume" else None

    def state_after(model):
        loss = {k: v for k, v in model.logger.name_to_value.items() if k in {
            "train/actor_loss", "train/critic_loss", "train/ent_coef", "train/ent_coef_loss",
        }}
        trace.append({
            **state(model), "transition": steps[-1], "samples": samples.copy(), "loss": loss,
        })
        samples.clear()

    try:
        advance(model, args.target, horizon=HORIZON, after_update=state_after)
        before = state(model)
        if args.path == "save":
            save_checkpoint(model, args.checkpoint, identity)
            after_save = state(model)
            rows, measured = evaluate_pilot(model, EVAL_SEED, 1)
            after_evaluation = state(model)
            evaluations.append({
                "before": before, "after_save": after_save, "after_evaluation": after_evaluation,
                "seconds": measured, "rows": rows,
            })
            assert before == after_save == after_evaluation
        result = {
            "path": args.path, "reward": args.reward, "start": start, "end": before,
            "resets": resets, "trace": trace, "reconstruction": reconstruction,
            "evaluation": evaluations, "training_steps": len(steps),
        }
        write(args.out, result)
    finally:
        env.close()


def run_child(root, output, *, reward, path, target, checkpoint, deadline):
    command = [sys.executable, "-m", "research.gate1_v3.phase_0_6.checkpoint_smoke",
               "--path", path, "--reward", reward, "--target", str(target),
               "--checkpoint", str(checkpoint), "--out", str(output)]
    log = output.with_suffix(".log")
    with log.open("w", encoding="utf-8") as stream:
        subprocess.run(command, cwd=root, stdout=stream, stderr=subprocess.STDOUT,
                       check=True, timeout=max(1, deadline - perf_counter()))
    return json.loads(output.read_text(encoding="utf-8"))


def controller(out):
    start = perf_counter()
    deadline = start + 1750
    out.mkdir(parents=True, exist_ok=False)
    parts = []
    failures = []
    total = 0
    try:
        for reward, boundary_kind in (("R0", "mid_episode"), ("R1", "episode_boundary")):
            root = Path.cwd()
            ck = out / f"checkpoint_{reward}"
            common = {"root": root, "reward": reward, "checkpoint": ck.resolve(), "deadline": deadline}
            control = run_child(output=(out / f"{reward}_control.json").resolve(), path="control", target=HORIZON,
                                **common)
            boundary = MID if boundary_kind == "mid_episode" else next(
                row["count"] for row in control["trace"]
                if row["updates"] and (row["transition"]["terminated"] or row["transition"]["truncated"])
            )
            prefix = run_child(output=(out / f"{reward}_save.json").resolve(), path="save", target=boundary,
                               **common)
            resume = run_child(output=(out / f"{reward}_resume.json").resolve(), path="resume", target=HORIZON,
                               **common)
            assert bool(control["trace"][boundary - 1]["transition"]["terminated"] or
                        control["trace"][boundary - 1]["transition"]["truncated"]) == (boundary_kind == "episode_boundary")
            comparable = prefix["trace"] + resume["trace"]
            differences = [
                {"step": i + 1, "fields": [k for k in a if a[k] != b[k]]}
                for i, (a, b) in enumerate(zip(control["trace"], comparable, strict=True)) if a != b
            ]
            resumed_resets = [{**row, "steps_before": row["steps_before"] + boundary} for row in resume["resets"]]
            ledger_parity = control["resets"] == prefix["resets"] + resumed_resets
            order = prefix["end"] == resume["start"]
            assert prefix["end"]["updates"] > 0 and resume["end"]["updates"] > prefix["end"]["updates"]
            assert resumed_resets
            assert set(row["effective_seed"] for row in control["resets"]).isdisjoint(
                row["effective_seed"] for row in prefix["evaluation"][0]["rows"]
            )
            total += sum(t["training_steps"] + t["reconstruction"]["steps"] for t in (control, prefix, resume))
            total += sum(row["steps"] for row in prefix["evaluation"][0]["rows"])
            parts.append({
                "reward": reward, "boundary_kind": boundary_kind, "boundary": boundary,
                "trace_rows": len(comparable), "resume_start_state_matches": order,
                "ledger_parity": ledger_parity, "resets_after_resume": len(resumed_resets),
                "differences": differences,
                "checkpoint_file_manifest": json.loads((ck / "checkpoint.json").read_text(encoding="utf-8")),
                "eval_isolation": prefix["evaluation"],
            })
        assert total <= 20000
        assert all(not p["differences"] and p["ledger_parity"] and p["resume_start_state_matches"] for p in parts)
    except Exception as exc:
        failures.append(repr(exc))
        raise
    finally:
        write(out / "summary.json", {
            "pairs": parts, "measured_steps_completed_pairs": total, "seconds": perf_counter() - start,
            "failures": failures, "smoke_config": SPEC,
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--path", choices=("control", "save", "resume"))
    parser.add_argument("--reward", choices=("R0", "R1"))
    parser.add_argument("--target", type=int)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.path is None:
        controller(args.out)
    else:
        worker(args)


if __name__ == "__main__":
    main()
