"""Compare Gate 1 implementations on frozen CrowdNav data without simulation."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
from importlib import import_module
from importlib.metadata import version
import inspect
from pathlib import Path
import subprocess
import sys
from time import perf_counter, process_time

from card_plus.dataset.anti_hack_probes import AntiHackProbeResult, run_anti_hack_probes
from card_plus.dataset.gate import DatasetGateThresholds
from card_plus.dataset.provenance import file_sha256
from card_plus.dataset.rescore import (
    dataset_episode_paths, ensure_episode_gate_arrays,
    episode_returns_for_reward, load_reward_fn_from_code,
)
from card_plus.dataset.reward_static import check_reward_code_static
from card_plus.dataset.scenario_isolation import OFFSETS, canonical_digest, state_digest
from card_plus.dataset.schema import load_episode
from card_plus.dataset.scoring import prepare_scenario_reference
from card_plus.io_utils import json_safe
from card_plus.labels_registry import reward_code_hash
from research.gate1_v3.offline_benchmark.metrics import cohort_trials, evaluate, finite
from research.gate1_v3.offline_benchmark.registry import (
    DEFAULT_REGISTRY, VERSION, ast_hash, read, write,
)
from research.gate1_v3.phase0_audit import score_view, text_digest

REPO = Path(__file__).resolve().parents[3]
RESEARCH = REPO / "research/gate1_v3"
HISTORICAL_DATA = ("crowdnav_h10_v1", "crowdnav_ds_h10_balanced")
PROFILES = ("legacy_effective", "v2")
ROLES = {"development", "calibration", "locked_evaluation"}
SCENE_KEYS = ("scenario_id", "effective_seed", "initial_observation_sha256", "initial_state_sha256")


def reject_overlap(groups, fields):
    for key in fields:
        seen = {}
        for role, rows in groups.items():
            for row in rows:
                value = row.get(key)
                if value is not None and seen.setdefault(value, role) != role:
                    raise ValueError(f"Partition overlap for {key}: {seen[value]} and {role}")


def historical_scenes():
    audit = read(RESEARCH / "seed_split_audit.json")
    return [
        {"scenario_id": case, "effective_seed": seed, "initial_observation_sha256": value}
        for dataset in audit["datasets"].values()
        for case, seed in dataset["effective_seed_by_scenario"].items()
        for value in dataset["initial_observation_hashes_by_scenario"][case]
    ]


def load_registry(path, partitions, role):
    registry = read(path)
    if registry.get("schema_version") != VERSION:
        raise ValueError("Unsupported registry version")
    for key, protocol in registry["protocols"].items():
        if canonical_digest(protocol) != key:
            raise ValueError(f"Protocol fingerprint mismatch: {key}")
    historical = read(DEFAULT_REGISTRY)["rewards"]
    groups = defaultdict(list, {"development": list(historical)})
    ids = set()
    for reward in registry["rewards"]:
        source = reward["source"]
        if (reward["reward_id"] != reward_code_hash(source)
                or reward["canonical_ast_sha256"] != ast_hash(source) or reward["reward_id"] in ids):
            raise ValueError("Reward identity mismatch or duplicate")
        ids.add(reward["reward_id"])
        reward_role = reward["partition"]
        if (reward_role not in ROLES or not reward.get("family")
                or partitions.get("reward_families", {}).get(reward["family"], "development") != reward_role):
            raise ValueError(f"Unverified family partition for reward {reward['reward_id']}")
        groups[reward_role].append(reward)
    reject_overlap(groups, ("family", "reward_id", "canonical_ast_sha256"))
    selected = [r for r in registry["rewards"] if r["partition"] == role]
    if not selected:
        raise ValueError(f"No rewards assigned to {role}")
    return registry, selected


def verified_paths(root):
    paths = dataset_episode_paths(root)
    resolved = [p.resolve() for p in paths]
    if not paths or len(set(resolved)) != len(paths) or any(not p.is_relative_to(root) for p in resolved):
        raise ValueError("Missing/duplicate episodes or an episode outside the dataset")
    hashed = {p.relative_to(root).as_posix(): file_sha256(p) for p in resolved}
    pickles = [p for p in resolved if p.suffix.lower() != ".json"]
    if pickles:
        if not root.is_relative_to(REPO):
            raise ValueError("Only tracked Git LFS pickle episodes inside the repository are supported")
        raw = subprocess.check_output(["git", "lfs", "ls-files", "-l", "-I",
                                       f"{root.relative_to(REPO).as_posix()}/**"], cwd=REPO, text=True)
        tracked = {line[67:]: line[:64] for line in raw.splitlines()}
        if any(tracked.get(p.relative_to(REPO).as_posix()) != hashed[p.relative_to(root).as_posix()]
               for p in pickles):
            raise ValueError("Episode pickle bytes differ from tracked LFS content")
    index = root / "index.json"
    if index.is_file():
        hashed["index.json"] = file_sha256(index)
    return resolved, hashed


def scene_identity(episode):
    spec = episode.scenario
    if episode.initial_obs is None or spec.initial_robot is None or not spec.initial_humans:
        raise ValueError(f"Missing initial identity: {spec.scenario_id}")
    initial = spec.to_dict()
    return {
        "scenario_id": spec.scenario_id,
        "effective_seed": OFFSETS[spec.phase] + spec.this_seed + spec.test_case,
        "initial_observation_sha256": hashlib.sha256(episode.initial_obs.astype("<f4").tobytes()).hexdigest(),
        "initial_state_sha256": state_digest(initial["initial_robot"], initial["initial_humans"]),
    }


def load_views(root, partitions, historical):
    paths, hashed = verified_paths(root)
    episodes = []
    grouped = defaultdict(list)
    scenes = {}
    for i, path in enumerate(paths):
        episode = load_episode(path)
        if episode.scenario.human_num != 10 or not episode.steps:
            raise ValueError("Expected nonempty CrowdNav H10 episodes")
        ensure_episode_gate_arrays(episode)
        row = scene_identity(episode)
        if scenes.setdefault(row["scenario_id"], row) != row:
            raise ValueError(f"Scenario changes initial identity: {row['scenario_id']}")
        grouped[row["scenario_id"]].append(i)
        episodes.append(episode)
    scene_partitions = partitions.get("scenarios", {})
    roles = {case: scene_partitions.get(case, {}).get("role", "development") for case in scenes}
    for case, row in scenes.items():
        if roles[case] not in ROLES:
            raise ValueError(f"Invalid role for {case}")
        if roles[case] != "development" and any(scene_partitions[case].get(k) != row[k] for k in SCENE_KEYS[1:]):
            raise ValueError(f"Unverified scenario identity: {case}")
    views = {f"{root.name}_full": list(range(len(episodes)))}
    if historical:
        equal_n = [
            i for case, indices in sorted(grouped.items())
            for i in sorted(indices, key=lambda i: text_digest(f"phase0-v1|{case}|{episodes[i].policy_name}"))[:3]
        ]
        first_40 = set(sorted(grouped, key=lambda case: text_digest(f"phase0-v1|{case}"))[:40])
        views[f"{root.name}_120"] = [i for i in equal_n if episodes[i].scenario.scenario_id in first_40]
        if len(equal_n) != len(episodes):
            views[f"{root.name}_240"] = equal_n
    return episodes, paths, canonical_digest(hashed), scenes, roles, views


class Cache:
    def __init__(self, root):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.hits = self.misses = 0

    def get(self, key, compute):
        path = self.root / f"{canonical_digest(key)}.json"
        if path.is_file():
            saved = read(path)
            if saved["key"] != key or saved["digest"] != canonical_digest(saved["value"]):
                raise ValueError(f"Invalid cache entry: {path}")
            self.hits += 1
            return saved["value"]
        self.misses += 1
        value = json_safe(compute())
        write(path, {"key": key, "digest": canonical_digest(value), "value": value})
        return value


def implementation_fingerprint():
    sources = [
        *sorted((REPO / "card_plus/dataset").glob("*.py")),
        RESEARCH / "phase0_audit.py", Path(__file__).resolve(),
        REPO / "card_plus/stats_utils.py", REPO / "card_plus/progress.py",
    ]
    return canonical_digest({
        "sources": {path.relative_to(REPO).as_posix(): file_sha256(path) for path in sources},
        "python": sys.version, "numpy": version("numpy"), "scipy": version("scipy"),
    })


def parse_adapters(values):
    adapters = {}
    for value in values:
        name, sep, target = value.partition("=")
        module, colon, function = target.partition(":")
        if not sep or not colon or not name or name in PROFILES or name in adapters:
            raise ValueError("Use distinct --adapter NAME=module:callable values")
        fn = getattr(import_module(module), function)
        dependencies = getattr(fn, "benchmark_fingerprint", None)
        if not isinstance(dependencies, str) or not dependencies:
            raise ValueError(f"{target} must declare a benchmark_fingerprint for its dependencies")
        adapters[name] = (fn, canonical_digest({
            "entry_point": target, "source": file_sha256(inspect.getsourcefile(fn)),
            "dependency_fingerprint": dependencies,
        }))
    return adapters


def reward_inputs(source, episodes):
    ok, reasons = check_reward_code_static(source)
    if not ok:
        return {"error": "static: " + "; ".join(reasons)}
    try:
        fn = load_reward_fn_from_code(source)
        returns = episode_returns_for_reward(episodes, fn)
        probe = run_anti_hack_probes(fn)
    except ValueError as exc:
        return {"error": str(exc)}
    return {"returns": returns, "probe": asdict(probe)}


def compare(args):
    started, cpu = perf_counter(), process_time()
    partitions = read(args.partitions) if args.partitions else {}
    if args.partitions and partitions.get("version") != 1:
        raise ValueError("Use partition manifest version 1")
    registry, rewards = load_registry(args.registry, partitions, args.role)
    protocol_id = args.protocol
    if not args.offline_only and protocol_id is None and len(registry["protocols"]) == 1:
        protocol_id = next(iter(registry["protocols"]))
    if not args.offline_only and protocol_id is None:
        raise ValueError("Choose exactly one --protocol from this multi-protocol registry")
    protocol = registry["protocols"][protocol_id] if protocol_id is not None else None
    if protocol and (protocol.get("algorithm"), protocol.get("human_num"), protocol.get("gst")) != ("sac", 10, False):
        raise ValueError("Online comparison requires a flat SAC H10 cohort without GST")
    historical_protocols = read(DEFAULT_REGISTRY)["protocols"]
    if args.role != "development" and protocol_id in historical_protocols:
        raise ValueError("Previously inspected online cohorts are development-only")
    reference_trials = cohort_trials(registry, protocol_id, {r["reward_id"] for r in rewards}) if protocol else {}
    roots = args.dataset or [REPO / "results/datasets" / name for name in HISTORICAL_DATA]
    bundles = [(p.resolve(), load_views(p.resolve(), partitions, not args.dataset)) for p in roots]
    scenegroups = defaultdict(list, {"development": historical_scenes()})
    for old in historical_protocols.values():
        scenegroups["development"].extend(old["evaluation_scenarios"])
    for _, (_, _, _, scenes, roles, _) in bundles:
        for case, scene in scenes.items():
            scenegroups[roles[case]].append(scene)
    if args.role != "development":
        missing = {"development", "calibration", "locked_evaluation"} - {
            v["role"] for v in partitions.get("scenarios", {}).values()
        }
        if missing or not ROLES <= set(partitions.get("reward_families", {}).values()):
            raise ValueError("Supply all scenario and reward-family roles for a non-development benchmark")
        for case, scenario in partitions["scenarios"].items():
            if not all(scenario.get(k) is not None for k in SCENE_KEYS[1:]):
                raise ValueError(f"Missing reserved scenario identity: {case}")
            scenegroups[scenario["role"]].append({"scenario_id": case, **scenario})
        if protocol and not protocol.get("training_scenario_manifest"):
            raise ValueError("Non-development online comparison requires recorded training scenario identities")
    reject_overlap(scenegroups, SCENE_KEYS)
    if protocol:
        reject_overlap({
            "score": [scene for _, (_, _, _, scenes, roles, _) in bundles
                      for case, scene in scenes.items() if roles[case] == args.role],
            "online_evaluation": protocol["evaluation_scenarios"],
        }, SCENE_KEYS)
        if args.role != "development":
            reject_overlap({**scenegroups, "online_evaluation": protocol["evaluation_scenarios"],
                            "online_training": protocol["training_scenario_manifest"]}, SCENE_KEYS)

    thresholds = DatasetGateThresholds()
    config = {"thresholds": asdict(thresholds), "tpe_v1_threshold": 0.8, "suicide_probe": False}
    adapters = parse_adapters(args.adapter)
    strategies = [*args.gate, *adapters]
    executor = implementation_fingerprint()
    cache = Cache(args.cache)
    report = {}
    redundancy = {}
    for root, (all_episodes, all_paths, dataset_digest, _, roles, views) in bundles:
        permitted = [i for i, ep in enumerate(all_episodes) if roles[ep.scenario.scenario_id] == args.role]
        if not permitted:
            raise ValueError(f"Dataset has no {args.role} episodes: {root}")
        episodes = [all_episodes[i] for i in permitted]
        paths = [all_paths[i] for i in permitted]
        index_map = {original: local for local, original in enumerate(permitted)}
        views = {name: [index_map[i] for i in indices if i in index_map] for name, indices in views.items()}
        refs = {name: prepare_scenario_reference([episodes[i] for i in indices])
                for name, indices in views.items()}
        for name, indices in views.items():
            if not indices or name in report:
                raise ValueError(f"Empty or duplicate benchmark view: {name}")
            data = [paths[i].relative_to(root).as_posix() for i in indices]
            report[name] = {
                "dataset_sha256": dataset_digest, "view_sha256": canonical_digest(data),
                "episode_paths": data, "episodes": len(indices),
                "transitions": sum(len(episodes[i].steps) for i in indices),
                "outcomes": dict(Counter(episodes[i].labels.outcome for i in indices)),
                "gate_scores": {gate: {} for gate in strategies},
            }
            redundancy[name] = {}
        for reward in rewards:
            source, reward_id = reward["source"], reward["reward_id"]
            key = {
                "dataset": dataset_digest, "episodes": canonical_digest([p.relative_to(root).as_posix() for p in paths]),
                "executor": executor, "configuration": canonical_digest(config), "reward": text_digest(source),
            }
            for name, indices in views.items():
                base_key = {**key, "view": report[name]["view_sha256"]}
                def inputs():
                    return cache.get({**key, "computation": "reward_returns"}, lambda: reward_inputs(source, episodes))

                def baseline():
                    raw = inputs()
                    if "error" in raw:
                        return raw
                    return score_view(indices, episodes, raw["returns"], AntiHackProbeResult(**raw["probe"]),
                                      refs[name], thresholds)

                if args.gate:
                    result = cache.get({**base_key, "computation": "builtin_gate"}, baseline)
                    if "profiles" in result:
                        redundancy[name][reward_id] = result
                    for gate in args.gate:
                        sub = result["profiles"][gate] if "profiles" in result else None
                        report[name]["gate_scores"][gate][reward_id] = (
                            {"score": sub["composite"], "keep": sub["keep"], "details": sub}
                            if sub is not None else {"score": None, "keep": False, "details": result}
                        )
                for adapter, (fn, code_sha) in adapters.items():
                    def calculate():
                        raw = inputs()
                        if "error" in raw:
                            return {"score": None, "keep": False, "details": raw}
                        return fn(
                            reward=source, episodes=tuple(episodes[i] for i in indices),
                            returns=tuple(raw["returns"][i] for i in indices), probe=raw["probe"],
                            settings=config,
                        )
                    result = cache.get({**base_key, "computation": adapter, "adapter": code_sha}, calculate)
                    if (not isinstance(result, dict) or not {"score", "keep"} <= result.keys()
                            or (result["score"] is not None and not finite(result["score"]))
                            or (result["keep"] is not None and type(result["keep"]) is not bool)
                            or (result["keep"] is True and result["score"] is None)):
                        raise ValueError(f"Invalid adapter output: {adapter}")
                    report[name]["gate_scores"][adapter][reward_id] = result

    for view in report.values():
        view["statistics"] = {
            gate: {
                kind: evaluate(
                    {r["reward_id"]: scores[r["reward_id"]] for r in rewards if r["kind"] == kind},
                    {r["reward_id"]: reference_trials[r["reward_id"]] for r in rewards
                     if r["kind"] == kind and r["reward_id"] in reference_trials},
                    args.top_k, args.collision_cap,
                ) for kind in ("llm", "control")
            } for gate, scores in view["gate_scores"].items()
        }
    parity = None
    if args.verify_history:
        history = read(RESEARCH / "baseline_metrics.json")
        expected = {r["code_hash"]: r for r in history["rewards"]}
        if set(report) != set(history["views"]) or set(expected) != {r["reward_id"] for r in rewards}:
            raise ValueError("Historical verification requires all 30 rewards and five frozen views")
        for name, results in redundancy.items():
            historic_view = history["views"][name]
            if any(report[name][k] != historic_view[k] for k in ("episodes", "episode_paths", "transitions", "outcomes")):
                raise ValueError(f"Historical view metadata drift: {name}")
            if set(results) != set(expected) or any(
                row != expected[reward]["views"][name] for reward, row in results.items()
            ):
                raise ValueError(f"Historical Gate results drift: {name}")
        parity = {"exact": True, "rewards": len(expected), "views": len(report), "view_reward_rows": 150}
    return {
        "schema_version": 1, "role": args.role, "protocol_id": protocol_id, "protocol": protocol,
        "interpretation": "Historical development metrics are exploratory. Fixed trajectories cannot predict learning for unseen rewards.",
        "collision_cap_applied_to_each_seed": args.collision_cap, "executor_sha256": executor,
        "scoring_configuration_sha256": canonical_digest(config), "historical_reproduction": parity,
        "registry_sha256": file_sha256(args.registry), "views": report,
        "cost": {"wall_seconds": perf_counter()-started, "cpu_seconds": process_time()-cpu,
                 "cache_hits": cache.hits, "cache_misses": cache.misses,
                 "cache_directory_bytes": sum(p.stat().st_size for p in args.cache.glob("*.json")),
                 "new_training_steps": 0, "new_simulator_rollouts": 0, "paid_llm_calls": 0},
    }


def probability(value):
    result = float(value)
    if not 0 <= result <= 1:
        raise argparse.ArgumentTypeError("Expected probability in [0,1]")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--protocol", help="Select one compatible protocol SHA-256")
    selection.add_argument("--offline-only", action="store_true", help="Score without joining online labels")
    parser.add_argument("--dataset", type=Path, action="append", help="Optional dataset root; default is the five frozen views")
    parser.add_argument("--partitions", type=Path)
    parser.add_argument("--role", choices=sorted(ROLES), default="development")
    parser.add_argument("--gate", choices=PROFILES, nargs="*", default=list(PROFILES))
    parser.add_argument("--adapter", action="append", default=[], help="Trusted local NAME=module:callable scorer")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--collision-cap", type=probability, default=0.10)
    parser.add_argument("--verify-history", action="store_true")
    parser.add_argument("--cache", type=Path, default=Path(".pytest_cache/offline-benchmark"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.top_k < 1 or args.out.exists() or len(set(args.gate)) != len(args.gate):
        parser.error("Use a positive top-K, distinct gates and a fresh report path")
    if not args.gate and not args.adapter:
        parser.error("Select at least one Gate implementation")
    if args.verify_history and set(args.gate) != set(PROFILES):
        parser.error("Historical verification requires both built-in profiles")
    if args.role != "development" and not args.partitions:
        parser.error("Non-development scoring requires a partition manifest")
    report = compare(args)
    write(args.out, report)
    print(f"Compared {len(report['views'])} views in {report['cost']['wall_seconds']:.2f}s "
          f"({report['cost']['cache_hits']} cache hits, {report['cost']['cache_misses']} misses).")


if __name__ == "__main__":
    main()
