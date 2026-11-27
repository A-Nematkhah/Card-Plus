# Gate 1 cluster-aware statistics (EXPLORATORY)

Archive sizes {'PPO_GST_H20_2026-11-18-08-44-21': 8, 'PPO_GST_H20_2026-11-18-19-30-06': 1, 'PPO_GST_H20_2026-11-18-21-54-40': 1, 'PPO_GST_H20_2026-11-19-07-42-55': 16}. Cluster intervals resample intact archive runs.
With only four groups, including two singletons, these intervals can be unstable. Grouped permutations preserve the within-group label multisets. The within-group summary is an arithmetic mean weighted by group size.

BH family size 72 defined grouped Spearman permutation tests. Kendall tau-b has a cluster interval and no permutation p-value in this report.
The iid column uses a paired candidate bootstrap for the same metric and label. Mechanical rows include explicitly collision-linked offline measures.

| Offline metric | Online label | Mechanical | Spearman | iid CI | cluster CI | Grouped p | BH q |
|---|---|---|---:|---|---|---:|---:|
| composite | mean_progress | False | -0.65 | [-0.90, -0.26] | [-0.85, 1.00] | 0.0054 | 0.0324 |
| composite | progress_noncollided | False | -0.61 | [-0.90, -0.17] | [-0.84, 1.00] | 0.0081 | 0.0356 |
| composite | safe_progress | False | -0.54 | [-0.85, -0.10] | [-0.80, 1.00] | 0.0397 | 0.0841 |
| composite | success_rate | False | -0.40 | [-0.74, 0.00] | [-0.63, 1.00] | 0.157 | 0.245 |
| composite | collision_free_rate | False | 0.59 | [0.20, 0.86] | [-0.29, 1.00] | 0.0119 | 0.0389 |
| composite | penalized_progress_0.5 | False | -0.59 | [-0.85, -0.20] | [-0.82, 1.00] | 0.0139 | 0.0426 |
| composite | penalized_progress_1 | False | -0.50 | [-0.79, -0.09] | [-0.79, 1.00] | 0.0678 | 0.128 |
| composite | penalized_progress_2 | False | -0.18 | [-0.51, 0.21] | [-0.78, 1.00] | 0.406 | 0.521 |
| offline_rank | mean_progress | False | -0.54 | [-0.80, -0.18] | [-0.66, 1.00] | 0.0206 | 0.053 |
| separation | mean_progress | False | -0.05 | [-0.42, 0.35] | [-0.60, 1.00] | 0.777 | 0.83 |
| anti_hack | mean_progress | False | -0.32 | [-0.62, 0.07] | [-1.00, 0.60] | 0.511 | 0.621 |
| intra_scenario | mean_progress | False | -0.62 | [-0.88, -0.22] | [-0.83, 1.00] | 0.0075 | 0.0356 |
| gap_timeout_collided | mean_progress | True | -0.81 | [-0.94, -0.55] | [-1.00, -0.54] | 0.0042 | 0.0275 |
| mean_collided | mean_progress | True | 0.79 | [0.50, 0.93] | [-1.00, 0.88] | 0.0001 | 0.0048 |
| flee_mean | mean_progress | False | 0.79 | [0.60, 0.88] | [-1.00, 0.83] | 0.0026 | 0.0275 |
| timeout/collided | mean_progress | True | -0.65 | [-0.85, -0.29] | [-1.00, -0.44] | 0.0105 | 0.0381 |

Proportional metric aliases (representative first).
- flee_mean: flee_sum
- orbit_mean: orbit_sum
- progress_mean: progress_sum
- return_std: sep_scale
- success_mean: success_sum
