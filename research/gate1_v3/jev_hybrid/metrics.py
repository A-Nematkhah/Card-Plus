"""Measurements from native screening episodes, durable replay, and the SAC learner."""

from collections import Counter
from itertools import combinations
from math import sqrt

import numpy as np
import torch

from card_plus.dataset.training_transitions import iter_shards


def distribution(values):
    arr = np.asarray(values, dtype=np.float64)
    good = arr[np.isfinite(arr)]
    return {"n": int(arr.size), "nonfinite": int(arr.size - good.size),
            "mean": float(good.mean()) if good.size else None,
            "std": float(good.std()) if good.size else None,
            "quantiles_05_50_95": np.quantile(good, [0.05, 0.5, 0.95]).tolist() if good.size else None}


def wilson(count, n):
    if not n:
        return None
    z = 1.959963984540054
    p = count / n
    center = (p + z*z/(2*n)) / (1 + z*z/n)
    d = z * sqrt((p*(1-p) + z*z/(4*n))/n) / (1 + z*z/n)
    return [max(0.0, center-d), min(1.0, center+d)]


class CaseMetrics:
    """Measure geometry after each native transition, including the terminal state."""

    def __init__(self, env, obs):
        self.env = env
        self.initial = self.goal_distance(obs)
        self.position = obs[:2].copy()
        self.prior_action = None
        self.path, self.stalls, self.saturation, self.near, self.overlap, self.directed = 0.0, 0, 0, 0, 0, 0
        self.clearance, self.actions, self.oscillation = [], [], []
        self.previous_distance = self.initial
        self.dt = float(env.env.config.env.time_step)
        self.discomfort = float(env.env.sim.discomfort_dist)

    @staticmethod
    def goal_distance(obs):
        return float(np.linalg.norm(obs[:2] - obs[4:6]))

    def observe(self, action, obs):
        sim = self.env.env.sim
        robot = sim.robot
        clearance = min(float(np.hypot(robot.px - h.px, robot.py - h.py)) - robot.radius - h.radius for h in sim.humans)
        self.clearance.append(clearance)
        self.overlap += clearance < 0
        self.near += clearance < self.discomfort
        stride = float(np.linalg.norm(obs[:2] - self.position))
        distance = self.goal_distance(obs)
        self.directed += distance < self.previous_distance - 1e-6
        self.previous_distance = distance
        self.position = obs[:2].copy()
        self.path += stride
        self.stalls += stride / self.dt < 0.05
        self.actions.append(float(np.linalg.norm(action)))
        self.saturation += bool(np.any(np.abs(action) >= 0.99))
        if self.prior_action is not None:
            self.oscillation.append(float(np.linalg.norm(action - self.prior_action)))
        self.prior_action = action.copy()

    def result(self):
        n = len(self.clearance)
        advance = self.initial - self.previous_distance
        return {"normalized_progress": advance/self.initial if self.initial else None,
                "final_distance_m": self.previous_distance, "navigation_seconds": n*self.dt, "path_m": self.path,
                "path_efficiency": advance/self.path if self.path else None, "stall_fraction": self.stalls/n,
                "goal_directed_fraction": self.directed/n, "mean_action_magnitude": float(np.mean(self.actions)),
                "action_saturation_fraction": self.saturation/n,
                "mean_action_change": float(np.mean(self.oscillation)) if self.oscillation else None,
                "minimum_clearance": min(self.clearance), "clearance": distribution(self.clearance),
                "overlap_steps": self.overlap, "near_collision_steps": self.near, "discomfort_seconds": self.near*self.dt}


def add_screening_summary(evaluation):
    cases = evaluation["cases"]
    counts = Counter(row["outcome"] for row in cases)
    task = ("normalized_progress", "final_distance_m", "navigation_seconds", "path_efficiency",
            "stall_fraction", "goal_directed_fraction", "mean_action_magnitude", "action_saturation_fraction",
            "mean_action_change")
    safety = ("minimum_clearance", "overlap_steps", "near_collision_steps", "discomfort_seconds")
    for label, keys in (("task", task), ("safety", safety)):
        evaluation[label] = {k: distribution([float(c[k]) for c in cases if c[k] is not None]) for k in keys}
    outcomes = ("success", "collided", "timeout", "other")
    evaluation["outcomes"] = {key: {"count": counts[key], "n": len(cases), "rate": counts[key]/len(cases)} for key in outcomes}
    evaluation["confidence_intervals"] = {key: wilson(counts[key], len(cases)) for key in outcomes}
    return evaluation


def checkpoint_metrics(model, root):
    # Pull the actual emitted loss and update statistics before the logger is flushed.
    values = model.logger.name_to_value
    stats = {k: (float(values[f"train/{k}"]) if f"train/{k}" in values else None)
             for k in ("actor_loss", "critic_loss", "ent_coef", "ent_coef_loss")}
    stats["learning_starts"] = int(model.learning_starts)
    stats["numerical_status"] = "finite_observed" if all(v is None or np.isfinite(v) for v in stats.values()) else "nonfinite"
    for name in ("actor", "critic"):
        gradients = [p.grad.detach().double().square().sum().item()
                     for p in getattr(model, name).parameters() if p.grad is not None]
        stats[f"{name}_gradient_l2_last_update"] = sqrt(sum(gradients)) if gradients else None
    buffer = model.replay_buffer
    n = int(buffer.size())
    indices = np.linspace(0, n - 1, min(n, 128), dtype=int)
    # SB3 uses the first environment of the fixed one-environment replay shape.
    def tensor(values):
        return torch.as_tensor(values[indices, 0], device=model.device)

    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        obs = tensor(buffer.observations)
        action = tensor(buffer.actions)
        post = tensor(buffer.next_observations)
        done = tensor(buffer.dones) * (1 - tensor(buffer.timeouts))
        if model.log_ent_coef is None:
            alpha = model.ent_coef_tensor
        else:
            alpha = model.log_ent_coef.detach().exp()
        next_action, log_prob = model.actor.action_log_prob(post)
        next_q = torch.cat(model.critic_target(post, next_action), dim=1).min(dim=1).values
        targets = tensor(buffer.rewards).reshape(-1) + (1 - done.reshape(-1))*model.gamma*(next_q - alpha*log_prob.reshape(-1))
        stats["q_values_fixed_replay_sample"] = distribution(torch.cat(model.critic(obs, action), dim=1).cpu().numpy().ravel())
        stats["td_targets_fixed_replay_sample"] = distribution(targets.cpu().numpy())
    archive = list(iter_shards(root / "transitions"))
    values = {key: np.concatenate([row[key] for row in archive]) for key in
              ("terminated", "truncated", "timeout", "sim_collision", "episode_id", "scenario_id",
               "simulator_reward", "sac_reward")}
    end = values["terminated"] | values["truncated"]
    raw_reward = values["sac_reward"]
    absolute = float(np.abs(raw_reward.astype(np.float64)).sum())
    metrics = {"optimization": stats, "replay": {"buffer_rows": n, "archive_rows": len(raw_reward),
               "distinct_scenarios": len(np.unique(values["scenario_id"])), "distinct_episodes": len(np.unique(values["episode_id"])),
               "terminal_events": int(values["terminated"].sum()), "timeout_events": int(values["timeout"].sum()),
               "native_collisions": int(values["sim_collision"].sum()),
               "reward_signal": {"simulator": distribution(values["simulator_reward"]), "presented_to_sac": distribution(raw_reward),
                                 "candidate_before_float32": None, "nonterminal_nonzero": distribution(raw_reward[~end] != 0),
                                 "terminal_absolute_share": float(np.abs(raw_reward[end].astype(np.float64)).sum()) / absolute if absolute else None}}}
    if not np.isfinite([stats["actor_gradient_l2_last_update"] or 0, stats["critic_gradient_l2_last_update"] or 0]).all() or any(
        stats[key]["nonfinite"] for key in ("q_values_fixed_replay_sample", "td_targets_fixed_replay_sample")
    ):
        stats["numerical_status"] = "nonfinite"
    return metrics


def pair_cases(first, second):
    def roster(report):
        return {(r["effective_seed"], r["observation_sha256"]): r for r in report["cases"]}
    a, b = roster(first), roster(second)
    if not a or set(a) != set(b) or len(a) != len(first["cases"]) or len(b) != len(second["cases"]):
        raise ValueError("Screening roster differs across paired evaluations")
    changes = {}
    for metric in ("success", "collided", "timeout"):
        diffs = [int(a[k]["outcome"] == metric) - int(b[k]["outcome"] == metric) for k in sorted(a)]
        counts = [diffs.count(v) for v in (-1, 0, 1)]
        # Conservative conditional interval: Bonferroni across paired discordance probabilities.
        # Hoeffding on differences in [-1,1] avoids narrow intervals at zero events.
        margin = sqrt(2 * np.log(40) / len(diffs))
        mean = float(np.mean(diffs))
        changes[metric] = {"n": len(diffs), "delta": mean, "minus_equal_plus": counts,
                           "conditional_interval_95": [max(-1, mean-margin), min(1, mean+margin)]}
    return changes


def trends(checkpoints):
    return {f"{a['steps']}:{b['steps']}": pair_cases(b, a) for a, b in combinations(checkpoints, 2)}
