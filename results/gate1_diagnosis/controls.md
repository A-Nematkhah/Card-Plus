# Gate 1 control report (EXPLORATORY)

Online protocol: SAC, 10 humans, GST off, 50,000 steps, seeds 1 and 2.

- Dataset: `results/datasets/crowdnav_h10_v1`
- Digest: `d55b99bf934e472e76388cb13a5d83c2d43f25b50e917c8c641e30836cc75cd3` (match: True).
- Human count: 10 (all 480 episodes: [10]).
- Dataset package format: not recorded. Manifest schema: 1. Episode schemas: [1].
- Dataset and online human count / digest check: **PASS**.
- Random and hack below progress baseline: **PASS**.

| Control | Rank / 30 | Composite | Offline rank | Separation | Anti-hack | Intra-scenario | Criterion |
|---|---:|---:|---:|---:|---:|---:|---|
| progress_baseline | 27 | 0.8336 | 1.0000 | 0.9130 | 0.6059 | 0.9265 | N/A |
| sparse | 28 | 0.8175 | 1.0000 | 0.9178 | 0.5578 | 0.9163 | N/A |
| hack_away | 30 | 0.2713 | 0.1944 | 0.4065 | 0.2502 | 0.1829 | PASS |
| random_projection | 29 | 0.4983 | 0.4440 | 0.4182 | 0.5778 | 0.5168 | PASS |

| Control | Seed | Progress | Success | Collision | Timeout |
|---|---|---:|---:|---:|---:|
| progress_baseline | 1 | -0.309 | 0.0% | 42.0% | 58.0% |
| progress_baseline | 2 | -0.117 | 0.0% | 46.0% | 54.0% |
| progress_baseline | Mean | -0.213 | 0.0% | 44.0% | 56.0% |
| sparse | 1 | -1.706 | 0.0% | 34.0% | 66.0% |
| sparse | 2 | -2.113 | 0.0% | 38.0% | 62.0% |
| sparse | Mean | -1.909 | 0.0% | 36.0% | 64.0% |
| hack_away | 1 | -2.872 | 0.0% | 38.0% | 62.0% |
| hack_away | 2 | -2.692 | 0.0% | 44.0% | 56.0% |
| hack_away | Mean | -2.782 | 0.0% | 41.0% | 59.0% |
| random_projection | 1 | -0.171 | 0.0% | 48.0% | 52.0% |
| random_projection | 2 | -0.182 | 0.0% | 44.0% | 56.0% |
| random_projection | Mean | -0.177 | 0.0% | 46.0% | 54.0% |
