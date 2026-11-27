# Gate 1 partial rank analysis (EXPLORATORY)

**Is the composite still informative after removing penalty strength as proxied by mean_collided?** The intervals do not establish a remaining association in either direction.

Penalty ratio is gap_success_collided divided by return_std. Missing inputs and nonpositive denominators yield undefined values.

BH family contains 160 defined grouped partial-correlation tests. Permutations shuffle residuals of ranked labels within archives and then adjust for the controls again. Whole-archive bootstrap intervals can be unstable with four archive groups.

| Offline | Online | Controls | n | Partial rho | iid 95% CI | Cluster 95% CI | Grouped p | BH q |
|---|---|---|---:|---:|---|---|---:|---:|
| composite | mean_progress | mean_collided | 26 | 0.0903 | [-0.63, 0.69] | [-0.64, 0.73] | 0.749 | 0.882 |
| composite | mean_progress | return_std | 26 | -0.422 | [-0.84, 0.11] | [-0.73, -0.15] | 0.0104 | 0.256 |
| composite | mean_progress | mean_collided, return_std | 26 | 0.0408 | [-0.70, 0.70] | [-0.69, 0.69] | 0.893 | 0.94 |
| composite | mean_progress | penalty_ratio | 26 | -0.314 | [-0.78, 0.17] | [-0.62, -0.14] | 0.0924 | 0.445 |
| composite | progress_noncollided | mean_collided | 26 | 0.142 | [-0.67, 0.75] | [-0.57, 0.76] | 0.657 | 0.862 |
| composite | progress_noncollided | return_std | 26 | -0.365 | [-0.87, 0.21] | [-0.70, 0.01] | 0.0374 | 0.288 |
| composite | progress_noncollided | mean_collided, return_std | 26 | 0.1 | [-0.74, 0.75] | [-0.55, 0.73] | 0.773 | 0.883 |
| composite | progress_noncollided | penalty_ratio | 26 | -0.317 | [-0.79, 0.19] | [-0.62, -0.13] | 0.0744 | 0.441 |
| composite | safe_progress | mean_collided | 26 | 0.149 | [-0.56, 0.69] | [-0.51, 0.69] | 0.552 | 0.842 |
| composite | safe_progress | return_std | 26 | -0.249 | [-0.72, 0.30] | [-0.56, 0.11] | 0.191 | 0.62 |
| composite | safe_progress | mean_collided, return_std | 26 | 0.0886 | [-0.62, 0.70] | [-0.55, 0.65] | 0.724 | 0.876 |
| composite | safe_progress | penalty_ratio | 26 | -0.264 | [-0.72, 0.22] | [-0.55, -0.05] | 0.15 | 0.522 |
| composite | success_rate | mean_collided | 26 | 0.119 | [-0.41, 0.56] | [-0.38, 0.54] | 0.524 | 0.842 |
| composite | success_rate | return_std | 26 | -0.0885 | [-0.55, 0.31] | [-0.35, 0.10] | 0.653 | 0.862 |
| composite | success_rate | mean_collided, return_std | 26 | 0.0501 | [-0.52, 0.56] | [-0.37, 0.46] | 0.802 | 0.91 |
| composite | success_rate | penalty_ratio | 26 | -0.229 | [-0.61, 0.18] | [-0.48, 0.01] | 0.242 | 0.662 |
| composite | collision_free_rate | mean_collided | 26 | -0.124 | [-0.57, 0.46] | [-0.50, 0.15] | 0.681 | 0.871 |
| composite | collision_free_rate | return_std | 26 | 0.401 | [-0.09, 0.80] | [-0.41, 0.71] | 0.018 | 0.256 |
| composite | collision_free_rate | mean_collided, return_std | 26 | -0.133 | [-0.58, 0.46] | [-0.51, 0.13] | 0.621 | 0.85 |
| composite | collision_free_rate | penalty_ratio | 26 | 0.135 | [-0.30, 0.63] | [-0.04, 0.48] | 0.392 | 0.811 |
| composite | penalized_progress_0.5 | mean_collided | 26 | 0.0806 | [-0.59, 0.67] | [-0.64, 0.75] | 0.728 | 0.876 |
| composite | penalized_progress_0.5 | return_std | 26 | -0.352 | [-0.75, 0.14] | [-0.64, -0.05] | 0.0378 | 0.288 |
| composite | penalized_progress_0.5 | mean_collided, return_std | 26 | 0.0349 | [-0.63, 0.68] | [-0.69, 0.72] | 0.877 | 0.935 |
| composite | penalized_progress_0.5 | penalty_ratio | 26 | -0.286 | [-0.70, 0.21] | [-0.62, -0.02] | 0.141 | 0.512 |
| composite | penalized_progress_1 | mean_collided | 26 | 0.0559 | [-0.52, 0.57] | [-0.64, 0.72] | 0.764 | 0.883 |
| composite | penalized_progress_1 | return_std | 26 | -0.23 | [-0.65, 0.24] | [-0.64, 0.21] | 0.166 | 0.566 |
| composite | penalized_progress_1 | mean_collided, return_std | 26 | -0.00453 | [-0.56, 0.58] | [-0.69, 0.68] | 0.978 | 0.984 |
| composite | penalized_progress_1 | penalty_ratio | 26 | -0.237 | [-0.65, 0.24] | [-0.61, 0.10] | 0.237 | 0.662 |
| composite | penalized_progress_2 | mean_collided | 26 | -0.0805 | [-0.43, 0.35] | [-0.70, 0.39] | 0.691 | 0.871 |
| composite | penalized_progress_2 | return_std | 26 | -0.0139 | [-0.42, 0.37] | [-0.71, 0.43] | 0.942 | 0.972 |
| composite | penalized_progress_2 | mean_collided, return_std | 26 | -0.144 | [-0.49, 0.32] | [-0.79, 0.37] | 0.437 | 0.842 |
| composite | penalized_progress_2 | penalty_ratio | 26 | -0.265 | [-0.57, 0.20] | [-0.67, 0.10] | 0.177 | 0.591 |
| offline_rank | mean_progress | mean_collided | 26 | 0.215 | [-0.37, 0.63] | [-0.28, 0.67] | 0.194 | 0.62 |
| offline_rank | mean_progress | return_std | 26 | -0.447 | [-0.84, 0.03] | [-0.66, 0.23] | 0.0128 | 0.256 |
| offline_rank | mean_progress | mean_collided, return_std | 26 | 0.0852 | [-0.60, 0.59] | [-0.28, 0.58] | 0.575 | 0.842 |
| offline_rank | mean_progress | penalty_ratio | 26 | -0.0487 | [-0.54, 0.35] | [-0.53, 0.09] | 0.836 | 0.923 |
| offline_rank | progress_noncollided | mean_collided | 26 | 0.314 | [-0.25, 0.67] | [0.01, 0.74] | 0.0726 | 0.441 |
| offline_rank | progress_noncollided | return_std | 26 | -0.354 | [-0.81, 0.13] | [-0.60, 0.36] | 0.0518 | 0.36 |
| offline_rank | progress_noncollided | mean_collided, return_std | 26 | 0.232 | [-0.47, 0.65] | [-0.03, 0.67] | 0.124 | 0.478 |
| offline_rank | progress_noncollided | penalty_ratio | 26 | -0.00795 | [-0.52, 0.38] | [-0.49, 0.12] | 0.971 | 0.984 |
| offline_rank | safe_progress | mean_collided | 26 | 0.286 | [-0.28, 0.66] | [-0.04, 0.66] | 0.111 | 0.468 |
| offline_rank | safe_progress | return_std | 26 | -0.269 | [-0.71, 0.20] | [-0.45, 0.26] | 0.144 | 0.512 |
| offline_rank | safe_progress | mean_collided, return_std | 26 | 0.121 | [-0.52, 0.59] | [-0.05, 0.53] | 0.466 | 0.842 |
| offline_rank | safe_progress | penalty_ratio | 26 | 0.00803 | [-0.54, 0.41] | [-0.40, 0.10] | 0.973 | 0.984 |
| offline_rank | success_rate | mean_collided | 26 | 0.341 | [-0.04, 0.62] | [0.12, 0.54] | 0.0834 | 0.445 |
| offline_rank | success_rate | return_std | 26 | -0.0415 | [-0.46, 0.37] | [-0.17, 0.38] | 0.835 | 0.923 |
| offline_rank | success_rate | mean_collided, return_std | 26 | 0.172 | [-0.37, 0.59] | [0.11, 0.48] | 0.383 | 0.811 |
| offline_rank | success_rate | penalty_ratio | 26 | 0.12 | [-0.41, 0.49] | [-0.17, 0.17] | 0.578 | 0.842 |
| offline_rank | collision_free_rate | mean_collided | 26 | -0.191 | [-0.55, 0.23] | [-0.72, -0.03] | 0.513 | 0.842 |
| offline_rank | collision_free_rate | return_std | 26 | 0.401 | [-0.10, 0.71] | [-0.69, 0.62] | 0.036 | 0.288 |
| offline_rank | collision_free_rate | mean_collided, return_std | 26 | -0.262 | [-0.62, 0.21] | [-0.72, -0.14] | 0.285 | 0.732 |
| offline_rank | collision_free_rate | penalty_ratio | 26 | -0.0853 | [-0.44, 0.40] | [-0.13, 0.26] | 0.736 | 0.879 |
| offline_rank | penalized_progress_0.5 | mean_collided | 26 | 0.188 | [-0.40, 0.63] | [-0.28, 0.68] | 0.257 | 0.682 |
| offline_rank | penalized_progress_0.5 | return_std | 26 | -0.375 | [-0.75, 0.07] | [-0.53, 0.23] | 0.0396 | 0.288 |
| offline_rank | penalized_progress_0.5 | mean_collided, return_std | 26 | 0.0655 | [-0.56, 0.59] | [-0.28, 0.60] | 0.702 | 0.871 |
| offline_rank | penalized_progress_0.5 | penalty_ratio | 26 | -0.0462 | [-0.57, 0.36] | [-0.37, 0.09] | 0.826 | 0.923 |
| offline_rank | penalized_progress_1 | mean_collided | 26 | 0.148 | [-0.39, 0.62] | [-0.31, 0.65] | 0.395 | 0.811 |
| offline_rank | penalized_progress_1 | return_std | 26 | -0.266 | [-0.63, 0.16] | [-0.39, 0.25] | 0.142 | 0.512 |
| offline_rank | penalized_progress_1 | mean_collided, return_std | 26 | -0.0347 | [-0.59, 0.54] | [-0.30, 0.54] | 0.871 | 0.935 |
| offline_rank | penalized_progress_1 | penalty_ratio | 26 | -0.032 | [-0.55, 0.41] | [-0.30, 0.08] | 0.87 | 0.935 |
| offline_rank | penalized_progress_2 | mean_collided | 26 | 0.0424 | [-0.45, 0.52] | [-0.48, 0.39] | 0.844 | 0.925 |
| offline_rank | penalized_progress_2 | return_std | 26 | 0.00284 | [-0.43, 0.40] | [-0.50, 0.28] | 0.99 | 0.99 |
| offline_rank | penalized_progress_2 | mean_collided, return_std | 26 | -0.153 | [-0.61, 0.43] | [-0.47, 0.24] | 0.523 | 0.842 |
| offline_rank | penalized_progress_2 | penalty_ratio | 26 | -0.107 | [-0.61, 0.41] | [-0.27, -0.03] | 0.619 | 0.85 |
| separation | mean_progress | mean_collided | 26 | 0.173 | [-0.44, 0.61] | [-0.28, 0.46] | 0.543 | 0.842 |
| separation | mean_progress | return_std | 26 | -0.0676 | [-0.58, 0.37] | [-0.29, 0.23] | 0.759 | 0.883 |
| separation | mean_progress | mean_collided, return_std | 26 | 0.124 | [-0.54, 0.59] | [-0.28, 0.42] | 0.59 | 0.843 |
| separation | mean_progress | penalty_ratio | 26 | 0.186 | [-0.31, 0.55] | [-0.11, 0.28] | 0.546 | 0.842 |
| separation | progress_noncollided | mean_collided | 26 | 0.28 | [-0.34, 0.64] | [0.01, 0.54] | 0.356 | 0.811 |
| separation | progress_noncollided | return_std | 26 | 0.0393 | [-0.52, 0.45] | [-0.20, 0.36] | 0.867 | 0.935 |
| separation | progress_noncollided | mean_collided, return_std | 26 | 0.242 | [-0.44, 0.63] | [-0.03, 0.51] | 0.368 | 0.811 |
| separation | progress_noncollided | penalty_ratio | 26 | 0.253 | [-0.22, 0.59] | [-0.04, 0.32] | 0.443 | 0.842 |
| separation | safe_progress | mean_collided | 26 | 0.204 | [-0.39, 0.62] | [-0.04, 0.43] | 0.47 | 0.842 |
| separation | safe_progress | return_std | 26 | 0.0135 | [-0.54, 0.46] | [-0.19, 0.29] | 0.954 | 0.978 |
| separation | safe_progress | mean_collided, return_std | 26 | 0.142 | [-0.49, 0.58] | [-0.09, 0.40] | 0.543 | 0.842 |
| separation | safe_progress | penalty_ratio | 26 | 0.198 | [-0.29, 0.58] | [-0.05, 0.30] | 0.54 | 0.842 |
| separation | success_rate | mean_collided | 26 | 0.241 | [-0.24, 0.65] | [0.09, 0.50] | 0.293 | 0.732 |
| separation | success_rate | return_std | 26 | 0.123 | [-0.37, 0.51] | [0.00, 0.38] | 0.579 | 0.842 |
| separation | success_rate | mean_collided, return_std | 26 | 0.177 | [-0.37, 0.63] | [0.04, 0.49] | 0.424 | 0.842 |
| separation | success_rate | penalty_ratio | 26 | 0.23 | [-0.18, 0.57] | [0.12, 0.33] | 0.36 | 0.811 |
| separation | collision_free_rate | mean_collided | 26 | -0.268 | [-0.61, 0.19] | [-0.72, -0.10] | 0.444 | 0.842 |
| separation | collision_free_rate | return_std | 26 | -0.0414 | [-0.48, 0.33] | [-0.69, 0.15] | 0.882 | 0.935 |
| separation | collision_free_rate | mean_collided, return_std | 26 | -0.282 | [-0.64, 0.16] | [-0.72, -0.13] | 0.382 | 0.811 |
| separation | collision_free_rate | penalty_ratio | 26 | -0.305 | [-0.62, 0.13] | [-0.40, -0.09] | 0.358 | 0.811 |
| separation | penalized_progress_0.5 | mean_collided | 26 | 0.139 | [-0.44, 0.59] | [-0.28, 0.42] | 0.549 | 0.842 |
| separation | penalized_progress_0.5 | return_std | 26 | -0.061 | [-0.56, 0.39] | [-0.29, 0.27] | 0.768 | 0.883 |
| separation | penalized_progress_0.5 | mean_collided, return_std | 26 | 0.092 | [-0.50, 0.57] | [-0.28, 0.38] | 0.652 | 0.862 |
| separation | penalized_progress_0.5 | penalty_ratio | 26 | 0.158 | [-0.32, 0.54] | [-0.04, 0.29] | 0.572 | 0.842 |
| separation | penalized_progress_1 | mean_collided | 26 | 0.0797 | [-0.46, 0.56] | [-0.31, 0.39] | 0.683 | 0.871 |
| separation | penalized_progress_1 | return_std | 26 | -0.0704 | [-0.55, 0.39] | [-0.32, 0.32] | 0.696 | 0.871 |
| separation | penalized_progress_1 | mean_collided, return_std | 26 | 0.0156 | [-0.51, 0.52] | [-0.30, 0.41] | 0.93 | 0.966 |
| separation | penalized_progress_1 | penalty_ratio | 26 | 0.104 | [-0.38, 0.52] | [-0.09, 0.26] | 0.656 | 0.862 |
| separation | penalized_progress_2 | mean_collided | 26 | -0.0652 | [-0.52, 0.42] | [-0.48, 0.13] | 0.749 | 0.882 |
| separation | penalized_progress_2 | return_std | 26 | -0.0986 | [-0.53, 0.35] | [-0.50, 0.11] | 0.622 | 0.85 |
| separation | penalized_progress_2 | mean_collided, return_std | 26 | -0.133 | [-0.57, 0.36] | [-0.47, 0.15] | 0.531 | 0.842 |
| separation | penalized_progress_2 | penalty_ratio | 26 | -0.08 | [-0.54, 0.39] | [-0.16, -0.00] | 0.691 | 0.871 |
| anti_hack | mean_progress | mean_collided | 26 | -0.51 | [-0.74, -0.08] | [-0.78, 0.28] | 0.0126 | 0.256 |
| anti_hack | mean_progress | return_std | 26 | -0.152 | [-0.56, 0.43] | [-0.27, 0.29] | 0.5 | 0.842 |
| anti_hack | mean_progress | mean_collided, return_std | 26 | -0.46 | [-0.70, 0.07] | [-0.73, 0.28] | 0.0304 | 0.288 |
| anti_hack | mean_progress | penalty_ratio | 26 | -0.587 | [-0.76, -0.25] | [-0.64, -0.46] | 0.0134 | 0.256 |
| anti_hack | progress_noncollided | mean_collided | 26 | -0.592 | [-0.77, -0.25] | [-0.81, -0.01] | 0.0048 | 0.256 |
| anti_hack | progress_noncollided | return_std | 26 | -0.256 | [-0.62, 0.36] | [-0.36, 0.12] | 0.327 | 0.781 |
| anti_hack | progress_noncollided | mean_collided, return_std | 26 | -0.566 | [-0.75, -0.10] | [-0.77, 0.03] | 0.0192 | 0.256 |
| anti_hack | progress_noncollided | penalty_ratio | 26 | -0.629 | [-0.78, -0.38] | [-0.67, -0.51] | 0.0084 | 0.256 |
| anti_hack | safe_progress | mean_collided | 26 | -0.545 | [-0.77, -0.09] | [-0.79, 0.04] | 0.0068 | 0.256 |
| anti_hack | safe_progress | return_std | 26 | -0.269 | [-0.63, 0.32] | [-0.40, 0.11] | 0.26 | 0.682 |
| anti_hack | safe_progress | mean_collided, return_std | 26 | -0.471 | [-0.72, 0.09] | [-0.74, 0.03] | 0.0324 | 0.288 |
| anti_hack | safe_progress | penalty_ratio | 26 | -0.6 | [-0.79, -0.22] | [-0.67, -0.47] | 0.0102 | 0.256 |
| anti_hack | success_rate | mean_collided | 26 | -0.276 | [-0.66, 0.16] | [-0.51, -0.10] | 0.233 | 0.662 |
| anti_hack | success_rate | return_std | 26 | -0.0717 | [-0.52, 0.49] | [-0.38, 0.07] | 0.719 | 0.876 |
| anti_hack | success_rate | mean_collided, return_std | 26 | -0.137 | [-0.61, 0.48] | [-0.48, -0.01] | 0.494 | 0.842 |
| anti_hack | success_rate | penalty_ratio | 26 | -0.347 | [-0.68, 0.07] | [-0.44, -0.20] | 0.211 | 0.638 |
| anti_hack | collision_free_rate | mean_collided | 26 | 0.326 | [-0.14, 0.66] | [0.01, 0.72] | 0.392 | 0.811 |
| anti_hack | collision_free_rate | return_std | 26 | 0.0721 | [-0.32, 0.52] | [-0.31, 0.69] | 0.833 | 0.923 |
| anti_hack | collision_free_rate | mean_collided, return_std | 26 | 0.382 | [-0.06, 0.72] | [0.09, 0.72] | 0.239 | 0.662 |
| anti_hack | collision_free_rate | penalty_ratio | 26 | 0.48 | [0.10, 0.74] | [0.29, 0.58] | 0.107 | 0.468 |
| anti_hack | penalized_progress_0.5 | mean_collided | 26 | -0.45 | [-0.74, 0.04] | [-0.74, 0.28] | 0.0226 | 0.278 |
| anti_hack | penalized_progress_0.5 | return_std | 26 | -0.158 | [-0.55, 0.41] | [-0.30, 0.29] | 0.435 | 0.842 |
| anti_hack | penalized_progress_0.5 | mean_collided, return_std | 26 | -0.399 | [-0.68, 0.13] | [-0.69, 0.28] | 0.0346 | 0.288 |
| anti_hack | penalized_progress_0.5 | penalty_ratio | 26 | -0.54 | [-0.76, -0.15] | [-0.64, -0.34] | 0.0172 | 0.256 |
| anti_hack | penalized_progress_1 | mean_collided | 26 | -0.38 | [-0.74, 0.10] | [-0.73, 0.31] | 0.0266 | 0.288 |
| anti_hack | penalized_progress_1 | return_std | 26 | -0.156 | [-0.56, 0.38] | [-0.34, 0.32] | 0.367 | 0.811 |
| anti_hack | penalized_progress_1 | mean_collided, return_std | 26 | -0.291 | [-0.68, 0.28] | [-0.67, 0.30] | 0.0688 | 0.44 |
| anti_hack | penalized_progress_1 | penalty_ratio | 26 | -0.475 | [-0.77, -0.02] | [-0.66, -0.11] | 0.0192 | 0.256 |
| anti_hack | penalized_progress_2 | mean_collided | 26 | -0.184 | [-0.59, 0.27] | [-0.50, 0.48] | 0.292 | 0.732 |
| anti_hack | penalized_progress_2 | return_std | 26 | -0.102 | [-0.51, 0.34] | [-0.40, 0.50] | 0.6 | 0.843 |
| anti_hack | penalized_progress_2 | mean_collided, return_std | 26 | -0.0723 | [-0.51, 0.44] | [-0.41, 0.47] | 0.723 | 0.876 |
| anti_hack | penalized_progress_2 | penalty_ratio | 26 | -0.202 | [-0.60, 0.26] | [-0.37, 0.18] | 0.215 | 0.638 |
| intra_scenario | mean_progress | mean_collided | 26 | 0.426 | [-0.41, 0.75] | [-0.49, 0.86] | 0.093 | 0.445 |
| intra_scenario | mean_progress | return_std | 26 | -0.308 | [-0.79, 0.21] | [-0.62, 0.02] | 0.101 | 0.462 |
| intra_scenario | mean_progress | mean_collided, return_std | 26 | 0.403 | [-0.47, 0.77] | [-0.49, 0.85] | 0.123 | 0.478 |
| intra_scenario | mean_progress | penalty_ratio | 26 | -0.215 | [-0.69, 0.26] | [-0.59, -0.06] | 0.385 | 0.811 |
| intra_scenario | progress_noncollided | mean_collided | 26 | 0.465 | [-0.40, 0.79] | [-0.31, 0.84] | 0.0828 | 0.445 |
| intra_scenario | progress_noncollided | return_std | 26 | -0.258 | [-0.80, 0.29] | [-0.61, 0.12] | 0.211 | 0.638 |
| intra_scenario | progress_noncollided | mean_collided, return_std | 26 | 0.446 | [-0.47, 0.81] | [-0.36, 0.84] | 0.11 | 0.468 |
| intra_scenario | progress_noncollided | penalty_ratio | 26 | -0.239 | [-0.71, 0.26] | [-0.62, -0.06] | 0.314 | 0.762 |
| intra_scenario | safe_progress | mean_collided | 26 | 0.453 | [-0.32, 0.75] | [-0.36, 0.80] | 0.0612 | 0.408 |
| intra_scenario | safe_progress | return_std | 26 | -0.118 | [-0.65, 0.38] | [-0.41, 0.18] | 0.584 | 0.842 |
| intra_scenario | safe_progress | mean_collided, return_std | 26 | 0.429 | [-0.41, 0.78] | [-0.36, 0.79] | 0.093 | 0.445 |
| intra_scenario | safe_progress | penalty_ratio | 26 | -0.167 | [-0.62, 0.32] | [-0.47, -0.00] | 0.501 | 0.842 |
| intra_scenario | success_rate | mean_collided | 26 | 0.247 | [-0.32, 0.62] | [-0.17, 0.53] | 0.311 | 0.762 |
| intra_scenario | success_rate | return_std | 26 | -0.0232 | [-0.50, 0.37] | [-0.23, 0.18] | 0.91 | 0.951 |
| intra_scenario | success_rate | mean_collided, return_std | 26 | 0.206 | [-0.42, 0.61] | [-0.19, 0.49] | 0.408 | 0.826 |
| intra_scenario | success_rate | penalty_ratio | 26 | -0.249 | [-0.59, 0.22] | [-0.39, -0.03] | 0.244 | 0.662 |
| intra_scenario | collision_free_rate | mean_collided | 26 | -0.25 | [-0.61, 0.48] | [-0.59, 0.30] | 0.596 | 0.843 |
| intra_scenario | collision_free_rate | return_std | 26 | 0.402 | [-0.16, 0.82] | [-0.58, 0.76] | 0.0284 | 0.288 |
| intra_scenario | collision_free_rate | mean_collided, return_std | 26 | -0.258 | [-0.62, 0.47] | [-0.59, 0.29] | 0.56 | 0.842 |
| intra_scenario | collision_free_rate | penalty_ratio | 26 | 0.143 | [-0.28, 0.68] | [-0.25, 0.61] | 0.47 | 0.842 |
| intra_scenario | penalized_progress_0.5 | mean_collided | 26 | 0.384 | [-0.39, 0.73] | [-0.49, 0.84] | 0.0946 | 0.445 |
| intra_scenario | penalized_progress_0.5 | return_std | 26 | -0.237 | [-0.69, 0.24] | [-0.51, 0.07] | 0.211 | 0.638 |
| intra_scenario | penalized_progress_0.5 | mean_collided, return_std | 26 | 0.361 | [-0.43, 0.74] | [-0.49, 0.83] | 0.122 | 0.478 |
| intra_scenario | penalized_progress_0.5 | penalty_ratio | 26 | -0.179 | [-0.61, 0.28] | [-0.49, 0.05] | 0.484 | 0.842 |
| intra_scenario | penalized_progress_1 | mean_collided | 26 | 0.319 | [-0.37, 0.69] | [-0.49, 0.81] | 0.0858 | 0.445 |
| intra_scenario | penalized_progress_1 | return_std | 26 | -0.102 | [-0.54, 0.33] | [-0.51, 0.28] | 0.566 | 0.842 |
| intra_scenario | penalized_progress_1 | mean_collided, return_std | 26 | 0.288 | [-0.41, 0.71] | [-0.49, 0.80] | 0.126 | 0.478 |
| intra_scenario | penalized_progress_1 | penalty_ratio | 26 | -0.115 | [-0.52, 0.31] | [-0.52, 0.18] | 0.657 | 0.862 |
| intra_scenario | penalized_progress_2 | mean_collided | 26 | 0.114 | [-0.42, 0.54] | [-0.72, 0.56] | 0.499 | 0.842 |
| intra_scenario | penalized_progress_2 | return_std | 26 | 0.122 | [-0.33, 0.49] | [-0.73, 0.51] | 0.514 | 0.842 |
| intra_scenario | penalized_progress_2 | mean_collided, return_std | 26 | 0.0744 | [-0.48, 0.53] | [-0.71, 0.54] | 0.664 | 0.863 |
| intra_scenario | penalized_progress_2 | penalty_ratio | 26 | -0.127 | [-0.48, 0.31] | [-0.83, 0.18] | 0.544 | 0.842 |

| Raw comparison | Spearman | Kendall tau-b |
|---|---:|---:|
| composite vs mean_collided | -0.849 | -0.68 |
| composite vs return_std | 0.569 | 0.378 |
| mean_collided vs mean_progress | 0.795 | 0.631 |
| mean_collided vs progress_noncollided | 0.77 | 0.625 |
| mean_collided vs safe_progress | 0.699 | 0.52 |
| mean_collided vs success_rate | 0.533 | 0.406 |
| mean_collided vs collision_free_rate | -0.744 | -0.572 |
| mean_collided vs penalized_progress_0.5 | 0.731 | 0.545 |
| mean_collided vs penalized_progress_1 | 0.615 | 0.44 |
| mean_collided vs penalized_progress_2 | 0.16 | 0.0954 |
| return_std vs mean_progress | -0.699 | -0.502 |
| return_std vs progress_noncollided | -0.674 | -0.508 |
| return_std vs safe_progress | -0.68 | -0.514 |
| return_std vs success_rate | -0.599 | -0.466 |
| return_std vs collision_free_rate | 0.549 | 0.367 |
| return_std vs penalized_progress_0.5 | -0.654 | -0.477 |
| return_std vs penalized_progress_1 | -0.614 | -0.446 |
| return_std vs penalized_progress_2 | -0.294 | -0.175 |

Missing or undefined input counts {'composite': 0, 'offline_rank': 0, 'separation': 0, 'anti_hack': 0, 'intra_scenario': 0, 'mean_collided': 0, 'return_std': 0, 'penalty_ratio': 0, 'mean_progress': 0, 'progress_noncollided': 0, 'safe_progress': 0, 'success_rate': 0, 'collision_free_rate': 0, 'penalized_progress_0.5': 0, 'penalized_progress_1': 0, 'penalized_progress_2': 0}.

[Residual scatter](partial_residual_scatter.png)
