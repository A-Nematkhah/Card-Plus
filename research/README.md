# CARD+ research experiments

These modules provide standalone calibration, reward zoo, and coefficient experiments. Production candidate selection evaluates generated rewards directly. Dataset labels and learned-judge evaluation live in the production package.

Phase-2 calibration was a No-Go. The offline composite had Spearman correlation of about −0.92 against the online proxy on seven labeled rewards. Phase 3 remains locked pending credible independent validation. [Experiment notes](../CARD_PLUS_NOTES.md)

Run these commands from the repository root. Each command accepts `--help` for its inputs and outputs.

| Command | Purpose |
|---|---|
| `python research/scripts/run_phase2_calibration.py` | Score the reward zoo against a dataset and compute calibration metrics. |
| `python research/scripts/label_reward_zoo_online.py` | Build or label a reward zoo from archived runs or optional training. |
| `python research/scripts/fit_composite_weights.py` | Explore composite weights using labeled online outcomes. |
| `python research/scripts/fit_learned_judge.py` | Fit and validate a judge JSON that the production gate can load. |
| `python research/scripts/optimize_reward_coeffs.py` | Tune numeric coefficients in one reward against an offline dataset. |
| `python research/scripts/collect_gate_table.py` | Export gate and archive metrics from experiment runs. |
| `python research/scripts/write_scenario_split.py` | Create a stratified train and validation split for a dataset. |
| `python -m research.gate1_v3.offline_benchmark.benchmark --help` | Compare Gate 1 implementations using existing trajectories and compatible online labels. [Offline benchmark guide](gate1_v3/offline_benchmark/README.md) |

Run the archived tests with `python -m pytest research/tests -q`.
