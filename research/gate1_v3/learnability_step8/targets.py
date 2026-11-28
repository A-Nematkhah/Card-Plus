"""Read-only SAC target arithmetic on hash-linked smoke checkpoints."""

import gzip
from io import BufferedReader

import numpy as np
from stable_baselines3 import SAC
import torch

from card_plus.dataset.provenance import file_sha256
from card_plus.dataset.training_transitions import iter_shards
from research.gate1_v3.learnability_step8.evidence import REPO, check
from research.gate1_v3.learnability_step8.signals import controls, density, distribution
from research.gate1_v3.offline_benchmark.cps_scoring import transition_rewards
from research.gate1_v3.offline_benchmark.registry import read
from research.gate1_v3.phase_0_6.pilot_checkpoint import fingerprint


def bellman(reward, terminal, soft_next, gamma):
    return reward + gamma * (1 - terminal) * soft_next


def read_linked(path, digest):
    checkpoint = path / "checkpoint.json"
    check(file_sha256(checkpoint) == digest, "SAC smoke manifest fingerprint mismatch")
    m = read(checkpoint)
    check(m["version"] == 1 and set(m["files"]) == {"model.zip", "replay.pkl.gz", "state.pkl"}
          and all(file_sha256(path / name) == sha for name, sha in m["files"].items()),
          "SAC smoke files do not match their archived manifest")
    root = path.parents[1] / "transitions"
    archive = read(root / "manifest.json")
    check(all(archive["provenance"].get(k) == v for k, v in m["identity"].items())
          and archive["provenance"]["configuration"]["learner"] == "SB3 SAC/MlpPolicy defaults"
          and archive["rows"] >= m["training_steps"], "Permanent archive does not match the checkpoint lineage")
    link = read(root.parent / "checkpoint_link.json")
    latest = path.parents[1] / link["path"]
    check(file_sha256(latest / "checkpoint.json") == link["checkpoint_sha256"]
          and file_sha256(root / "manifest.json") == link["cursor"]["package_token"]["manifest_sha256"]
          and link["cursor"]["step"] == archive["rows"]
          and link["cursor"]["package_token"]["run_id"] == archive["run_id"], "Broken transition archive link")
    batches = list(iter_shards(root))
    n = m["training_steps"]
    columns = {key: np.concatenate([a[key] for a in batches])[:n] for key in batches[0]}
    check(np.array_equal(columns["training_step"], np.arange(n)), "Smoke archive has no complete replay prefix")
    return m, archive, columns


def snapshot_targets(path, digest, spec, rewards):
    manifest, archive, rows = read_linked(path, digest)
    n = manifest["training_steps"]
    model = SAC.load(path / "model.zip", device="cpu", custom_objects={"buffer_size": 1})
    # A scratch buffer of size one avoids allocating a second million-row buffer on model load.
    with gzip.open(path / "replay.pkl.gz", "rb") as stream, BufferedReader(stream) as buffered:
        model.load_replay_buffer(buffered)
    replay = model.replay_buffer
    check(model.n_steps == 1 and model.gamma == spec["gamma"] and model.num_timesteps == n
          and model._n_updates == manifest["updates"] and not model.use_sde and replay.n_envs == 1
          and not replay.full and replay.pos == n and not replay.optimize_memory_usage
          and replay.handle_timeout_termination, "Unsupported smoke SAC or replay structure")
    action_error = float(np.max(np.abs(model.policy.scale_action(rows["action"]) - replay.actions[:n, 0])))
    check(action_error <= 2e-7 and np.array_equal(rows["pre_obs"], replay.observations[:n, 0])
          and np.array_equal(rows["next_obs"], replay.next_observations[:n, 0])
          and np.array_equal(rows["sac_reward"].astype(np.float32), replay.rewards[:n, 0])
          and np.array_equal(rows["terminated"] | rows["truncated"], replay.dones[:n, 0].astype(bool))
          and np.array_equal(rows["truncated"], replay.timeouts[:n, 0].astype(bool)),
          "Replay rows do not reproduce archived policy inputs, rewards or reset semantics")
    torch_obs = torch.as_tensor(replay.observations[:n, 0])
    torch_next = torch.as_tensor(replay.next_observations[:n, 0])
    torch_act = torch.as_tensor(replay.actions[:n, 0])
    initial = fingerprint(model.get_parameters())
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(spec["target_seed"])
        action, log_prob = model.actor.action_log_prob(torch_next)
        q1, q2 = model.critic_target(torch_next, action)
        alpha = float(model.log_ent_coef.exp()) if model.log_ent_coef is not None else float(model.ent_coef_tensor)
        soft = (torch.minimum(q1, q2).flatten() - alpha * log_prob.flatten()).numpy()
        current_q = [q.flatten().numpy() for q in model.critic(torch_obs, torch_act)]
        current = torch.minimum(torch.as_tensor(current_q[0]), torch.as_tensor(current_q[1])).numpy()
    check(fingerprint(model.get_parameters()) == initial, "Read-only SAC inspection changed model parameters")
    base = replay.rewards[:n, 0]
    terminal = rows["terminated"].astype(np.float32)
    archived_target = bellman(base, terminal, soft, model.gamma)
    zero = bellman(np.zeros_like(base), terminal, soft, model.gamma)
    check(np.array_equal(archived_target[rows["terminated"]], base[rows["terminated"]])
          and np.allclose(archived_target - zero, base, rtol=1e-6, atol=2e-6), "SAC target algebra failed")
    spec_q = spec["quantiles"]
    transformed = controls({"replay": rows})
    candidates = {r["reward_id"]: transition_rewards(r["source"], {"replay": rows}) for r in rewards}
    evaluations = {}
    for name, data in {**candidates, **transformed}.items():
        values = np.asarray(data["branches"].get("replay", {}).get("values", [None] * n), dtype=np.float32)
        target = bellman(values, terminal, soft, model.gamma)
        delta = target - archived_target
        valid = np.isfinite(delta)
        check(np.allclose(delta[valid], (values - base)[valid], rtol=1e-6, atol=2e-6),
              "Relabeling changed the frozen bootstrap")
        stages = {}
        for stage, span in (("pre_update", slice(None, model.learning_starts)),
                            ("post_warmup", slice(model.learning_starts, None))):
            mask = ~(rows["terminated"][span] | rows["truncated"][span])
            stages[stage] = density(values[span], mask, spec)
        evaluations[name] = {
            "invalid_rows": int((~valid).sum()), "relabeled_reward": distribution(values, spec_q),
            "target": distribution(target, spec_q), "target_shift": distribution(delta, spec_q),
            "target_abs_shift": distribution(np.abs(delta), spec_q),
            "absolute_residual_against_frozen_min_critic": distribution(np.abs(target - current), spec_q),
            "stage_signal_statistics": stages,
        }
    return {
        "status": "verified_smoke_snapshot_only", "archive_run_id": archive["run_id"],
        "identity": manifest["identity"], "checkpoint_sha256": digest,
        "training_steps": n, "optimizer_updates_archived": manifest["updates"], "learning_starts": model.learning_starts,
        "gamma": model.gamma, "entropy_alpha": alpha, "draw_seed": spec["target_seed"], "replay_capacity": replay.buffer_size,
        "samples": n, "native_terminal_rows": int(terminal.sum()), "timeouts_bootstrapped": int(rows["truncated"].sum()),
        "stored_action_roundtrip_max_abs_error": action_error, "parameters_unchanged": True,
        "reward_scale": "Stored float32 SAC reward, unnormalized recorder runner",
        "actual_replay_reward": distribution(base, spec_q), "frozen_soft_bootstrap": distribution(zero, spec_q),
        "archived_reward_target": distribution(archived_target, spec_q), "per_reward_and_controls": evaluations,
    }


def supported_targets(spec, rewards):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        return {path: (snapshot_targets(REPO / path, digest, spec, rewards) if (REPO / path).is_dir() else
                       {"status": "unavailable_local_smoke_checkpoint_missing"})
                for path, digest in spec["trusted_smoke_checkpoints"].items()}
    finally:
        torch.set_num_threads(previous)
