import json, shutil
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from card_plus.dataset.scenarios import load_manifest
from card_plus.dataset.recorder import record_episode
from card_plus.dataset.labels import attach_labels
from card_plus.dataset.schema import save_episode
from card_plus.dataset.gate import DatasetGateConfig, run_dataset_gate

def avoidance_policy(horizon, buffer, side_bias):
    angles = np.linspace(-np.pi, np.pi, 32, endpoint=False)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    commands = np.vstack((directions, directions * 0.55, [[0, 0]]))
    times = np.arange(0.25, horizon + 0.01, 0.25)
    def policy(obs):
        goal = obs[4:6] - obs[:2]
        direction = goal / max(np.linalg.norm(goal), 1e-6)
        humans = obs[16:].reshape(-1, 5)
        humans = humans[(humans[:, 4] > 0) & (np.linalg.norm(humans[:, :2], axis=1) < 6)]
        score = commands @ direction + side_bias * (commands @ [-direction[1], direction[0]])
        if len(humans):
            velocities = humans[:, 2:4] + obs[2:4]
            delta = humans[None, :, None, :2] + (
                velocities[None, :, None, :] - commands[:, None, None, :]
            ) * times[None, None, :, None]
            clearance = np.linalg.norm(delta, axis=-1) - obs[6] - humans[None, :, None, 4]
            loss = np.maximum(0, buffer - clearance) / (0.6 + times)
            score -= 8 * loss.max(axis=(1, 2))
        return commands[np.argmax(score)]
    return policy

def main():
    source = Path('results/datasets/crowdnav_ds_v1')
    dest = source.with_name('crowdnav_ds_v2_coverage')
    dest.mkdir(exist_ok=False)
    for filename in ('manifest.json', 'manifest_summary.json'):
        shutil.copyfile(source / filename, dest / filename)
    shutil.copytree(source / 'episodes', dest / 'episodes')
    rows = json.loads((source / 'index.json').read_text())
    groups = defaultdict(set)
    for row in rows:
        groups[row['scenario_id']].add(row['outcome'])
    targets = {key for key, outcomes in groups.items() if outcomes == {'collided'}}
    assert len(targets) == 32
    policies = {'reactive': (1.0, 0.18, 0), 'anticipatory_left': (2.0, 0.23, 0.12),
                'anticipatory_right': (2.0, 0.30, -0.16)}
    added = []
    for spec in load_manifest(source / 'manifest.json'):
        if spec.scenario_id not in targets:
            continue
        for name, args in policies.items():
            episode = record_episode(spec, avoidance_policy(*args), policy_name=name)
            assert episode.scenario.initial_robot == spec.initial_robot
            assert episode.scenario.initial_humans == spec.initial_humans
            attach_labels(episode)
            path = save_episode(episode, dest / 'episodes' / f'{spec.scenario_id}__{name}.pkl')
            row = dict(path=path.relative_to(dest).as_posix(), scenario_id=spec.scenario_id,
                       test_case=spec.test_case, policy=name, T=episode.T, outcome=episode.labels.outcome,
                       progress=episode.labels.progress)
            added.append(row)
            groups[spec.scenario_id].add(row['outcome'])
            print(spec.test_case, name, episode.T, row['outcome'], flush=True)
    (dest / 'index.json').write_text(json.dumps(rows + added, indent=2))
    coverage = dict(targets=len(targets), mixed_targets=sum('success' in groups[k] for k in targets),
                    mixed_all=sum('success' in v and len(v)>1 for v in groups.values()),
                    original_episodes=len(rows), added_episodes=len(added),
                    outcomes=dict(Counter(r['outcome'] for r in rows + added)),
                    by_policy={p: dict(Counter(r['outcome'] for r in added if r['policy']==p)) for p in policies})
    root = Path('results/runs/crowdnav/PPO_GST_H20_2026-11-19-07-42-55/code_4/candidates')
    comparison = {}
    for dataset in (source, dest):
        comparison[dataset.name] = {}
        for path in sorted(root.glob('*/specific.py')):
            result = run_dataset_gate(DatasetGateConfig(True, str(dataset)), reward_path=path)
            comparison[dataset.name][path.parent.name] = result.to_dict()
    def finite(obj):
        if isinstance(obj, float) and not np.isfinite(obj): return None
        if isinstance(obj, dict): return {k:finite(v) for k,v in obj.items()}
        if isinstance(obj, list): return [finite(v) for v in obj]
        return obj
    (dest / 'coverage_and_gate.json').write_text(json.dumps(finite(dict(coverage=coverage, comparison=comparison)), indent=2))
    print(coverage)

if __name__ == '__main__':
    main()
