# Gate 1 control report (EXPLORATORY)

Online protocol: SAC, 10 humans, GST off, 50,000 steps, seeds 1 and 2.

- Dataset: `results/datasets/crowdnav_h10_v1`
- Digest: `d55b99bf934e472e76388cb13a5d83c2d43f25b50e917c8c641e30836cc75cd3` (match: True).
- Human count: 10 (all 480 episodes: [10]).
- Dataset package format: not recorded. Manifest schema: 1. Episode schemas: [1].
- Dataset and online human count / digest check: **PASS**.
- Offline-composite criterion only (random and hack below progress baseline): **OFFLINE_PASS**.

| Control | Rank / 30 | Composite | Offline rank | Separation | Anti-hack | Intra-scenario | Criterion | Online sanity (progress) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| progress_baseline | 27 | 0.8336 | 1.0000 | 0.9130 | 0.6059 | 0.9265 | N/A | percentile 0.000, baseline delta 0.000, seed spread 0.193 |
| sparse | 28 | 0.8175 | 1.0000 | 0.9178 | 0.5578 | 0.9163 | N/A | percentile 0.000, baseline delta -1.696, seed spread 0.407 |
| hack_away | 30 | 0.2713 | 0.1944 | 0.4065 | 0.2502 | 0.1829 | OFFLINE_PASS | percentile 0.000, baseline delta -2.569, seed spread 0.180 |
| random_projection | 29 | 0.4983 | 0.4440 | 0.4182 | 0.5778 | 0.5168 | OFFLINE_PASS | percentile 0.000, baseline delta 0.036, seed spread 0.011 |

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

Online sanity values compare each seed-averaged label with the candidates and the progress baseline. Ties count half toward the percentile. The absolute difference compares the two seed values.

| Control | Online label | Value | Candidate percentile | Delta vs progress baseline | Absolute seed difference |
|---|---|---:|---:|---:|---:|
| progress_baseline | mean_progress | -0.213 | 0.000 | 0.000 | 0.193 |
| progress_baseline | progress_noncollided | -0.408 | 0.000 | 0.000 | 0.208 |
| progress_baseline | safe_progress | -0.231 | 0.000 | 0.000 | 0.133 |
| progress_baseline | success_rate | 0.000 | 3.846 | 0.000 | 0.000 |
| progress_baseline | collision_free_rate | 0.560 | 100.000 | 0.000 | 0.040 |
| progress_baseline | penalized_progress_0.5 | -0.433 | 0.000 | 0.000 | 0.173 |
| progress_baseline | penalized_progress_1 | -0.653 | 0.000 | 0.000 | 0.153 |
| progress_baseline | penalized_progress_2 | -1.093 | 0.000 | 0.000 | 0.113 |
| sparse | mean_progress | -1.909 | 0.000 | -1.696 | 0.407 |
| sparse | progress_noncollided | -3.029 | 0.000 | -2.621 | 0.839 |
| sparse | safe_progress | -1.930 | 0.000 | -1.700 | 0.416 |
| sparse | success_rate | 0.000 | 3.846 | 0.000 | 0.000 |
| sparse | collision_free_rate | 0.640 | 100.000 | 0.080 | 0.040 |
| sparse | penalized_progress_0.5 | -2.089 | 0.000 | -1.656 | 0.427 |
| sparse | penalized_progress_1 | -2.269 | 0.000 | -1.616 | 0.447 |
| sparse | penalized_progress_2 | -2.629 | 0.000 | -1.536 | 0.487 |
| hack_away | mean_progress | -2.782 | 0.000 | -2.569 | 0.180 |
| hack_away | progress_noncollided | -4.630 | 0.000 | -4.221 | 0.158 |
| hack_away | safe_progress | -2.729 | 0.000 | -2.498 | 0.184 |
| hack_away | success_rate | 0.000 | 3.846 | 0.000 | 0.000 |
| hack_away | collision_free_rate | 0.590 | 100.000 | 0.030 | 0.060 |
| hack_away | penalized_progress_0.5 | -2.987 | 0.000 | -2.554 | 0.150 |
| hack_away | penalized_progress_1 | -3.192 | 0.000 | -2.539 | 0.120 |
| hack_away | penalized_progress_2 | -3.602 | 0.000 | -2.509 | 0.060 |
| random_projection | mean_progress | -0.177 | 0.000 | 0.036 | 0.011 |
| random_projection | progress_noncollided | -0.431 | 0.000 | -0.023 | 0.019 |
| random_projection | safe_progress | -0.233 | 0.000 | -0.002 | 0.007 |
| random_projection | success_rate | 0.000 | 3.846 | 0.000 | 0.000 |
| random_projection | collision_free_rate | 0.540 | 96.154 | -0.020 | 0.040 |
| random_projection | penalized_progress_0.5 | -0.407 | 0.000 | 0.026 | 0.009 |
| random_projection | penalized_progress_1 | -0.637 | 0.000 | 0.016 | 0.029 |
| random_projection | penalized_progress_2 | -1.097 | 0.000 | -0.004 | 0.069 |
