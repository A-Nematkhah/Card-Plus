# Gate 1 component diagnosis (EXPLORATORY)

Candidates: **26**. Four controls are reported separately.
Bootstrap: 2000 paired candidate resamples. Benjamini–Hochberg: 1080 defined tests across all scopes and both statistics.
Offline provenance: 0 compatible registry rows. The study plan supplies the saved metrics when the registry lacks a matching reward.
Absent offline fields: learnability_bonus, reward_density, stationary_mean.
Online fields absent from original trial JSON: mean_episode_length.
Online fields unavailable after the requested replay: none.

| Offline metric | Online metric | n | Spearman [95% CI] | Kendall [95% CI] | BH q (rho / tau) |
|---|---|---:|---|---|---|
| gap_timeout_collided | mean_progress | 26 | -0.81 [-0.94, -0.55] | -0.66 [-0.84, -0.44] | 3.04e-05 / 2.48e-05 |
| mean_collided | timeout_rate | 26 | -0.80 [-0.92, -0.56] | -0.65 [-0.80, -0.45] | 4.15e-05 / 0.000143 |
| mean_collided | mean_progress | 26 | 0.79 [0.50, 0.93] | 0.63 [0.38, 0.81] | 5.45e-05 / 5.45e-05 |
| flee_mean | mean_progress | 26 | 0.79 [0.60, 0.88] | 0.58 [0.42, 0.73] | 6.67e-05 / 0.000733 |
| flee_sum | mean_progress | 26 | 0.79 [0.60, 0.88] | 0.58 [0.42, 0.73] | 6.67e-05 / 0.000733 |
| flee_mean | timeout_rate | 26 | -0.76 [-0.87, -0.56] | -0.58 [-0.72, -0.42] | 0.000155 / 0.000869 |
| flee_sum | timeout_rate | 26 | -0.76 [-0.87, -0.56] | -0.58 [-0.72, -0.42] | 0.000155 / 0.000869 |
| orbit_mean | timeout_rate | 26 | -0.76 [-0.90, -0.50] | -0.58 [-0.75, -0.38] | 0.000212 / 0.000811 |
| anti_hack | mean_progress | 26 | -0.32 [-0.62, 0.07] | -0.22 [-0.45, 0.04] | 0.156 / 0.157 |
| composite | mean_progress | 26 | -0.65 [-0.90, -0.26] | -0.51 [-0.75, -0.23] | 0.00309 / 0.0019 |
| composite | success_rate | 26 | -0.40 [-0.74, 0.00] | -0.30 [-0.61, 0.03] | 0.0814 / 0.08 |
| composite | collision_rate | 26 | -0.59 [-0.85, -0.22] | -0.45 [-0.70, -0.17] | 0.00684 / 0.00638 |
| composite | timeout_rate | 26 | 0.62 [0.23, 0.87] | 0.50 [0.20, 0.74] | 0.00454 / 0.0034 |
| composite | mean_episode_length | 26 | 0.54 [0.20, 0.79] | 0.41 [0.16, 0.66] | 0.0151 / 0.0132 |
| intra_scenario | mean_progress | 26 | -0.62 [-0.88, -0.22] | -0.49 [-0.73, -0.20] | 0.00459 / 0.00365 |
| offline_rank | mean_progress | 26 | -0.54 [-0.80, -0.18] | -0.39 [-0.63, -0.12] | 0.014 / 0.0157 |
| separation | mean_progress | 26 | -0.05 [-0.42, 0.35] | -0.03 [-0.29, 0.25] | 0.842 / 0.846 |

| Online pair (seed mean) | Spearman [95% CI] | Kendall [95% CI] |
|---|---|---|
| mean_progress vs success_rate | 0.77 [0.50, 0.93] | 0.64 [0.38, 0.84] |
| mean_progress vs collision_rate | 0.71 [0.43, 0.86] | 0.54 [0.32, 0.72] |
| mean_progress vs timeout_rate | -0.83 [-0.92, -0.61] | -0.66 [-0.81, -0.47] |
| mean_progress vs mean_episode_length | -0.51 [-0.77, -0.10] | -0.37 [-0.61, -0.07] |

The three scatter plots show distinct offline metrics with the largest absolute seed-averaged Spearman association across online outcomes. The JSON has all pairs and per-seed rows.
- [gap_timeout_collided vs mean_progress](scatter_01.png)
- [mean_collided vs timeout_rate](scatter_02.png)
- [flee_mean vs mean_progress](scatter_03.png)
