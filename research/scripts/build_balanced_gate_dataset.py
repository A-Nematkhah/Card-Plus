"""Select a balanced Gate 1 dataset from existing, indexed CrowdNav rollouts."""

import argparse
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from card_plus.dataset.gate import _dataset_digest
from card_plus.dataset.scenarios import load_manifest, save_manifest, summarize_manifest
from card_plus.dataset.schema import load_episode
from card_plus.dataset.split import ensure_dataset_split

OUTCOMES = ("success", "collided", "timeout")


def choose_counts(groups, scenarios):
    # Every retained scenario contributes at least two outcomes. Cap repetitions
    # per outcome within a scenario and equalize the three outcomes globally.
    choices = [
        (scene, counts)
        for scene, labels in sorted(groups.items())
        for counts in product(*(range(1 + min(2, len(labels.get(outcome, [])))) for outcome in OUTCOMES))
        if sum(bool(count) for count in counts) >= 2
    ]
    if not choices:
        raise ValueError("No scenarios have multiple outcomes.")
    scene_rows = {scene: i for i, scene in enumerate(sorted(groups))}
    matrix = lil_matrix((3 + len(groups), len(choices)), dtype=float)
    objective = []
    for j, (scene, (success, collision, timeout)) in enumerate(choices):
        matrix[0, j], matrix[1, j], matrix[2, j] = 1, success - collision, success - timeout
        matrix[3 + scene_rows[scene], j] = 1
        objective.append(-20 * bool(success) - 5 * bool(success and collision and timeout)
                         + (success + collision + timeout) / 10 + j / (10 * len(choices)))
    lower = [scenarios, 0, 0, *([0] * len(groups))]
    upper = [scenarios, 0, 0, *([1] * len(groups))]
    result = milp(objective, integrality=np.ones(len(choices)), bounds=Bounds(0, 1),
                  constraints=LinearConstraint(matrix.tocsc(), lower, upper),
                  options={"time_limit": 30, "mip_rel_gap": 0.00001})
    if result.x is None:
        raise ValueError(f"Cannot balance {scenarios} matched scenarios: {result.message}")
    picked = [choice for choice, weight in zip(choices, result.x) if weight > 0.5]
    if len({scene for scene, _ in picked}) != len(picked) or len(picked) != scenarios:
        raise ValueError("Solver returned an invalid scenario selection.")
    if len(set(np.sum([counts for _, counts in picked], axis=0))) != 1:
        raise ValueError("Solver returned an imbalanced selection.")
    return picked


def build(pool: Path, out: Path, scenarios: int):
    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    def write(name, payload):
        (out / name).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    index = read(pool / "index.json")
    meta = read(pool / "collect_meta.json")
    manifest = load_manifest(pool / "manifest.json")
    groups = defaultdict(lambda: defaultdict(list))
    for row in index:
        if row["outcome"] in OUTCOMES:
            groups[row["scenario_id"]][row["outcome"]].append(row)
    counts_by_scene = choose_counts(groups, scenarios)
    # Process scarce choices first. When several policies supply a chosen label,
    # prefer the policy least represented so far for that outcome.
    slots = sorted(
        (len(groups[scene][label]), scene, label, count)
        for scene, counts in counts_by_scene for label, count in zip(OUTCOMES, counts) if count
    )
    policy_uses = defaultdict(Counter)
    selected = []
    for _, scene, label, count in slots:
        rows = sorted(groups[scene][label], key=lambda r: (policy_uses[label][r["policy"]], r["policy"], r["path"]))
        for row in rows[:count]:
            selected.append(row)
            policy_uses[label][row["policy"]] += 1

    out.mkdir(parents=True)
    (out / "episodes").mkdir()
    selected.sort(key=lambda r: (r["scenario_id"], r["policy"]))
    for row in selected:
        path = Path(row["path"])
        if path.parts != ("episodes", path.name) or (out / path).exists():
            raise ValueError(f"Invalid or duplicate episode path: {path}")
        shutil.copyfile(pool / path, out / path)
    scene_ids = {row["scenario_id"] for row in selected}
    specs = [spec for spec in manifest if spec.scenario_id in scene_ids]
    save_manifest(specs, out / "manifest.json")
    write("manifest_summary.json", summarize_manifest(specs))
    write("index.json", selected)
    outcomes = Counter(row["outcome"] for row in selected)
    write("collect_meta.json", dict(meta, n_cases=len(specs), n_episodes=len(selected),
                                    policy_runs=sorted({row["policy"] for row in selected}),
                                    source_pool=pool.as_posix(), source_pool_digest=_dataset_digest(pool),
                                    balance_method="equal outcomes with matched scenarios", outcome_counts=outcomes))
    ensure_dataset_split(out, [load_episode(out / row["path"]) for row in selected],
                         seed=int(meta["this_seed"]), force=True)
    print(f"{len(specs)} matched scenarios, {len(selected)} episodes, {dict(outcomes)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scenarios", type=int, default=80)
    args = parser.parse_args()
    if args.scenarios < 1 or args.out.exists():
        parser.error("Provide a positive scenario count and a fresh output path.")
    build(args.pool, args.out, args.scenarios)


if __name__ == "__main__":
    main()
