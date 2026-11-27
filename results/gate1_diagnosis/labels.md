# Gate 1 safety-aware labels (EXPLORATORY)

Seed means give equal weight to seeds and require a defined value for both. Episode counts are summed across seeds. Collision penalties are a fixed sensitivity analysis.

Original progress baseline -0.213, random -0.177. Candidates above baseline 26/26.

| Label | Hack | Sparse | Progress baseline | Random | Expected order | Baseline above random | Candidates above baseline | Improved baseline position |
|---|---:|---:|---:|---:|---|---|---:|---|
| mean_progress | -2.782 (n=100) | -1.909 (n=100) | -0.213 (n=100) | -0.177 (n=100) | True | False | 26/26 | False |
| progress_noncollided | -4.630 (n=59) | -3.029 (n=64) | -0.408 (n=56) | -0.431 (n=54) | True | True | 26/26 | False |
| safe_progress | -2.729 (n=100) | -1.930 (n=100) | -0.231 (n=100) | -0.233 (n=100) | True | True | 26/26 | False |
| success_rate | 0.000 (n=100) | 0.000 (n=100) | 0.000 (n=100) | 0.000 (n=100) | False | False | 24/26 | True |
| collision_free_rate | 0.590 (n=100) | 0.640 (n=100) | 0.560 (n=100) | 0.540 (n=100) | False | True | 0/26 | True |
| penalized_progress_0.5 | -2.987 (n=100) | -2.089 (n=100) | -0.433 (n=100) | -0.407 (n=100) | True | False | 26/26 | False |
| penalized_progress_1 | -3.192 (n=100) | -2.269 (n=100) | -0.653 (n=100) | -0.637 (n=100) | True | False | 26/26 | False |
| penalized_progress_2 | -3.602 (n=100) | -2.629 (n=100) | -1.093 (n=100) | -1.097 (n=100) | True | True | 26/26 | False |

| Label | Composite Spearman [95% iid CI] | Kendall [95% iid CI] |
|---|---|---|
| mean_progress | -0.65 [-0.90, -0.26] | -0.51 [-0.75, -0.23] |
| progress_noncollided | -0.61 [-0.90, -0.17] | -0.50 [-0.77, -0.18] |
| safe_progress | -0.54 [-0.85, -0.10] | -0.40 [-0.66, -0.09] |
| success_rate | -0.40 [-0.74, 0.00] | -0.30 [-0.61, 0.03] |
| collision_free_rate | 0.59 [0.20, 0.86] | 0.45 [0.16, 0.70] |
| penalized_progress_0.5 | -0.59 [-0.85, -0.20] | -0.42 [-0.66, -0.15] |
| penalized_progress_1 | -0.50 [-0.79, -0.09] | -0.34 [-0.59, -0.04] |
| penalized_progress_2 | -0.18 [-0.51, 0.21] | -0.10 [-0.35, 0.18] |

The JSON includes the full component matrix, per-seed control values, and episode counts. Use the cluster report for group-aware inference.
