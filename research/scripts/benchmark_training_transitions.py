"""Synthetic recorder microbenchmark; not a CrowdNav/SAC overhead estimate."""
import argparse
import json
import random
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

from card_plus.dataset.training_transitions import TransitionArchive, iter_shards


def run(root, n):
    start = perf_counter()
    random.seed(123)
    rng = np.random.default_rng(123)
    obs = rng.normal(size=116).astype(np.float32)
    recorder = None if root is None else TransitionArchive(
        root, run_id='synthetic', provenance={'kind': 'synthetic'}, shard_rows=512)
    for i in range(n):
        episode, t = divmod(i, 50)
        if t == 0 and i:
            obs = rng.normal(size=116).astype(np.float32)
        action = rng.uniform(-1, 1, 2).astype(np.float32)
        nxt = obs + np.float32(random.random() + action[0])
        if recorder:
            recorder.append(training_step=i, episode_id=episode, episode_step=t,
                            scenario_id=f'case-{episode}', effective_seed=episode + 1000,
                            pre_obs=obs, action=action, next_obs=nxt, simulator_reward=0.0,
                            sac_reward=1.0, terminated=t == 49, truncated=False,
                            sim_collision=False, success=t == 49, timeout=False,
                            post_clearance=0.5)
        obs = nxt
    if recorder:
        recorder.close()
    return perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rows', type=int, default=2000, choices=range(1, 2001), metavar='1..2000')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / 'archive'
        off = run(None, args.rows)
        on = run(root, args.rows)
        start = perf_counter()
        count = sum(len(b['training_step']) for b in iter_shards(root))
        read = perf_counter() - start
        size = sum(p.stat().st_size for p in root.iterdir())
        print(json.dumps(dict(kind='synthetic_only', rows=count, off_seconds=off, on_seconds=on,
                              incremental_seconds=on-off, incremental_us_per_row=(on-off)*1e6/count,
                              verified_read_seconds=read, total_bytes=size, bytes_per_row=size/count,
                              actual_simulator_transitions=0, actual_rl_training_steps=0), indent=2))


if __name__ == '__main__':
    main()
