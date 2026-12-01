"""Compile local evidence and project an allowlisted, blinded judge view."""

import ast
from hashlib import sha256
from math import isfinite

import numpy as np

from card_plus.dataset.numeric_reward import compile_numeric_reward
from card_plus.dataset.scenario_isolation import canonical_digest
from card_plus.dataset.training_transitions import iter_shards, relabel_shards

from .metrics import distribution


SCHEMA_VERSION = 1
DATASETS = ("crowdnav_h10_v1", "crowdnav_ds_h10_balanced")
LIMITATIONS = (
    "Historical rewards were inspected as development data. Historical online outcomes are excluded.",
    "CPS has not qualified as a selector. Goal-CPS has independent comparisons from only one anchor.",
    "Progress has historically co-occurred with more collisions. A short collision-free branch does not establish safety.",
    "Stock H10 humans do not react to robot interventions.",
    "Effective support, critic loss and short SAC trends have no established predictive validity for final policies.",
    "Scenario intervals condition on the evaluated policy and do not quantify variation across learner seeds.",
)
PROTOCOL = {
    "environment": "stock flat CrowdNav H10", "algorithm": "SAC MlpPolicy on CPU",
    "objectives": "Favor observed safe goal arrival, low native collisions and discomfort, and efficient navigation.",
    "reward_contract": "116-value pre and post observations, normalized two-component action, scalar numeric reward",
    "units": {"distance": "m", "duration": "s", "rates": "fraction", "updates": "optimizer iterations"},
    "direction": {"success_rate": "higher", "collision_rate": "lower", "normalized_progress": "higher diagnostic",
                  "minimum_clearance": "higher diagnostic", "discomfort_seconds": "lower diagnostic"},
}
SIGNAL = ("rows", "nonterminal_rows", "invalid_rows", "nonzero", "nonterminal_deviation", "effective_support",
          "nonterminal_p95_p05", "constant", "nearly_constant", "reward_sd", "reward_p99_abs",
          "native_terminal_discounted_share")


def fields(value, keys):
    return {k: value.get(k) for k in keys}


def finite(value, path, missing):
    if isinstance(value, float) and not isfinite(value):
        missing[path] = "nonfinite"
        return None
    if value is None:
        missing.setdefault(path, "undefined_or_unavailable")
    if isinstance(value, dict):
        return {k: finite(v, f"{path}.{k}", missing) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(v, f"{path}.{i}", missing) for i, v in enumerate(value)]
    return value


def model_code(source):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and ast.get_docstring(node) is not None:
            node.body.pop(0)
            if not node.body:
                node.body.append(ast.Pass())
    cleaned = ast.unparse(tree)
    compile_numeric_reward(cleaned)
    return cleaned, canonical_digest(ast.dump(tree, include_attributes=False))


def compile_evidence(candidate, source, offline, trials, provenance):
    digest = sha256(source.encode()).hexdigest()
    if digest != offline["reward_sha256"] or not offline["status"].startswith("eligible"):
        raise ValueError("Evidence requires the corresponding deterministically eligible reward")
    cleaned, ast_sha = model_code(source)
    missing = {}
    offline_blocks = fields(offline, ("trajectory", "probes", "witnesses", "counterfactual", "research_signals", "sac_targets"))
    if offline_blocks["sac_targets"] is None:
        missing["candidate.offline.sac_targets"] = "archived_sac_targets_disabled_or_unavailable"
    doc = finite({
        "schema_version": SCHEMA_VERSION, "candidate_id": candidate, "reward_source_sha256": digest,
        "reward_canonical_ast_sha256": ast_sha, "reward_code": source, "model_code": cleaned,
        "environment_protocol": PROTOCOL, "validity": fields(offline, ("status", "defects", "warnings")),
        "offline": offline_blocks, "micro_rl": trials, "coverage": {"role": "development", "learner_seeds": len(trials)},
        "resource_costs": {"offline_scoring_s": offline.get("seconds")},
        "known_limitations": LIMITATIONS, "provenance": provenance,
    }, "candidate", missing)
    doc["missing_evidence"] = missing
    return {"payload": doc, "sha256": canonical_digest(doc)}


def compact_offline(block):
    trajectory = {}
    signals = {}
    for name in DATASETS:
        view = (block["trajectory"] or {}).get(name, {})
        trajectory[name] = {
            "scores": {k: v["composite"] for k, v in view.get("profiles", {}).items()},
            "paired": view.get("pairs"),
        }
        signals[name] = fields((block["research_signals"] or {}).get(name, {}), SIGNAL)
    return {"trajectory": trajectory, "signals": signals,
            "counterfactual": {k: v["horizons"] for k, v in (block["counterfactual"] or {}).items()},
            "probe_metrics": (block["probes"] or {}).get("metrics"),
            "confirmed_witness_count": len(block["witnesses"] or []),
            "archived_sac_target_metrics_available": bool(block["sac_targets"])}


def compact_probe(trials):
    def checkpoint(p):
        replay = p["replay"]
        opt = p["optimization"]
        return {
            "steps": p["steps"], "updates": p["gradient_updates"],
            "outcomes": {k: v["count"] for k, v in p["outcomes"].items()},
            "episodes": p["outcomes"]["success"]["n"],
            "success_collision_interval_95": fields(p["confidence_intervals"], ("success", "collided")),
            "task_means": {k: v["mean"] for k, v in p["task"].items()},
            "safety_means": {k: v["mean"] for k, v in p["safety"].items()},
            "replay": fields(replay, ("buffer_rows", "distinct_scenarios", "terminal_events", "native_collisions")),
            "reward_quantiles": replay["reward_signal"]["presented_to_sac"]["quantiles_05_50_95"],
            "optimization": fields(opt, ("actor_loss", "critic_loss", "ent_coef", "numerical_status")),
        }
    return [{"seed_block": trial["seed_block"], "checkpoints": [checkpoint(p) for p in trial["checkpoints"]],
             "trends": {k: {outcome: fields(v, ("n", "delta")) for outcome, v in items.items()}
                        for k, items in trial["trends"].items()}}
            for trial in trials]


def judge_state(first, second, mode, differences):
    views = []
    for label, package in zip(("A", "B"), (first, second), strict=True):
        doc = package["payload"]
        if canonical_digest(doc) != package["sha256"]:
            raise ValueError("Evidence hash mismatch")
        projection = {"candidate": label}
        if mode in ("B4", "B7"):
            projection["candidate_code_untrusted"] = doc["model_code"]
        if mode in ("B5", "B7"):
            projection["offline"] = compact_offline(doc["offline"])
        if mode in ("B6", "B7"):
            projection["micro_rl"] = compact_probe(doc["micro_rl"])
        views.append(projection)
    def compact_numbers(value):
        if isinstance(value, float):
            return float(f"{value:.5g}")
        if isinstance(value, dict):
            return {k: compact_numbers(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [compact_numbers(v) for v in value]
        return value

    return compact_numbers({"schema_version": SCHEMA_VERSION, "mode": mode, "protocol": PROTOCOL,
                            "limitations": LIMITATIONS, "candidates": views,
                            **({"paired_A_minus_B": differences} if mode in ("B6", "B7") else {})})


def attach_candidate_reward(checkpoints, root, source):
    """Relabel the exact archived inputs and verify the learner's float32 cast."""
    end = checkpoints[-1]["steps"]
    recovered = []
    count = 0
    for values, batch in zip(relabel_shards(root, source), iter_shards(root), strict=True):
        take = min(len(values), end-count)
        selected = values[:take]
        if not np.array_equal(selected.astype(np.float32), batch["sac_reward"][:take]):
            raise ValueError("Reconstructed candidate reward differs from its recorded SAC cast")
        recovered.append(selected)
        count += take
        if count == end:
            break
    if count != end:
        raise ValueError("Incomplete candidate reward archive")
    values = np.concatenate(recovered)
    for point in checkpoints:
        point["replay"]["reward_signal"]["candidate_before_float32"] = distribution(values[:point["steps"]])
