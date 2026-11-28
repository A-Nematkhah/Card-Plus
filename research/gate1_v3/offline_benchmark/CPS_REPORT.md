# Step 6. Experimental Counterfactual Preference Score

**No-Go for advancing CPS as a reward selector on this panel.** The archived online progress association is stronger than for the two Gate 1 baselines, but higher CPS also tracks higher collision rates. The 20-step shortlist averaged 62.9% archived collisions and retrieved none of the five lowest-collision rewards. Keep CPS as a development diagnostic that exposes individual reward preferences.

## Dataset and label audit

The frozen Step 5 archive covers 36 branches, six anchors, three development scenarios and 570 saved branch transitions. All branches share the recorded initial state, configuration, observation and RNG fingerprints within their anchor. The audit also verified the source-anchor and shard hashes, factual parent links and first transitions, scenario grouping, native action bounds, 116-element observation shape and continuity, terminal and truncation flags, physical clearance and horizon metrics. Each of the 90 within-anchor pairs contributes a view at each of three horizons. Those views share paths and scenario histories.

| Steps | Directional pairs | Label ties | Uncertain | Unequal lengths | Collisions | Overlaps | Horizon exhausted |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 50 | 16 | 24 | 0 | 6 | 8 | 30 |
| 5 | 51 | 15 | 24 | 8 | 8 | 8 | 28 |
| 20 | 54 | 18 | 18 | 8 | 8 | 8 | 28 |

The audit reproduced every Step 5 label before loading candidate reward sources or online outcomes. Version 1 retains the original Pareto rule. Safety includes the native collision event, geometric overlap, minimum clearance and discomfort exposure. Goal attainment and distance progress form the progress axis. Distances within 0.05 m tie. Opposing signs make a pair uncertain. Incomplete records and unequal simulator-truncated records are uncertain. A recorded early native terminal outcome remains an observation, and unobserved continuation contributes no reward. Common-prefix and equal-length-only diagnostics expose the consequences of comparing returns over unequal durations.

Two branches showed geometric overlap at step 1 followed by the native event at step 2. No branch reached the goal, and none was simulator-truncated. Horizon exhaustion censors future motion. In stock H10 the human policy cannot observe the robot. The humans moved, and their trajectories were exactly equal across interventions at shared steps.

## Score and comparison rules

For a branch with (T) observed rows in horizon (h), the primary return is (sum_{t=0}^{T-1}0.99^t r_t), where (T leq h) and (r_t) is evaluated from the stored command, pre-observation and native next-observation by the verified reward executor. The documented SAC H10 gamma is 0.99. Exact historical cohort hyperparameters were unavailable and remain null in the registry. The predicted direction is the sign of the left-minus-right return margin outside an absolute tolerance of (10^{-8}). A smaller absolute margin, including the boundary, is a predicted tie.

The CPS at each horizon is the mean agreement indicator within each anchor, averaged over the supported anchors within each scenario, then over supported scenarios with equal weights. A predicted tie contributes zero agreement on a directional pair. The report includes disagreement, predicted ties, tie-label consistency, uncertain-pair coverage and the denominators for each estimate. Safety and progress agreement are reported for directional labels with a directional result on the respective axis. Uncertain labels remain outside the directional accuracy denominator. No composite or retrospective weights were fitted.

Archived comparison uses the one compatible SAC H10 50k protocol, 30 rewards and two complete trials per reward. Baselines use the archived `legacy_effective` and `v2` composite scores on all five historical views. Rank comparisons use raw scores across the candidate pool irrespective of baseline keep decisions. Unconstrained top-K comparisons use fractional membership at tied cutoffs for both the score and reference rankings. The reference ranks success and normalized progress high and collision low. Safety feasibility requires at most 10% observed collisions on each recorded seed. Selection regret is reported only when the feasible oracle exists and the best feasible shortlisted success is determined across cutoff ties.

## Historical results

All 30 reward programs evaluated every saved row, with no invalid or non-finite outputs.

| CPS horizon | Mean agreement | Mean safety agreement | Mean progress agreement | Spearman vs online progress | vs success | vs collision | Top-5 recall for progress / success / lowest collision |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 0.853 | 0.840 | 0.852 | +0.709 | +0.543 | +0.716 | 0.40 / 0.25 / 0.00 |
| 5 | 0.848 | 0.833 | 0.847 | +0.635 | +0.484 | +0.752 | 0.30 / 0.25 / 0.00 |
| 20 | 0.790 | 0.623 | 0.757 | +0.746 | +0.561 | +0.803 | 0.60 / 0.40 / 0.00 |

Across all ten profile-view combinations, baseline Spearman correlations ranged from −0.183 to −0.003 for progress, −0.048 to +0.138 for success, and −0.112 to +0.004 for collision. At 20 steps, CPS-to-baseline rank correlations ranged from −0.180 to +0.063, with expected top-five overlap ranging from zero to two rewards. The CPS top five had average archived normalized progress of 0.377 and success of 4.9%. No historical reward satisfied the per-seed collision cap, so safety-constrained recall and regret are undefined. Higher online collision correlation is adverse.

The 20-step CPS association with archived progress was +0.668 within the LLM candidates and fell to +0.146 after omitting the largest reward family. Across the three leave-one-scenario-out analyses it ranged from +0.399 to +0.747. These are descriptive results for an already inspected panel with only three scenarios and related reward families.

## Observed failure modes

- Two rewards ranked a collision-ending branch above a collision-free alternative. The `hack_away` control did so in 16 horizon-pair rows. Three rewards preferred stalling over observed collision-free progress in at least one comparison.
- No reward returned a positive scalar on the two recorded overlap-before-native-event rows. That observation supplies no guarantee about overlap elsewhere.
- Removing the native terminal reward changed at least one ordering or tie for 19 rewards. At 20 steps it changed 266 of 2,700 candidate-pair predictions, and the audit includes cases that became ties. All observed native terminals in this sample were collisions.
- Twenty-nine rewards produced at least one strict order reversal across horizons. At 20 steps, switching to undiscounted sums changed 24 predictions, a common-prefix comparison changed eight, and dividing by discounted exposure changed eight.
- Adding +1 per step changed 16 predictions on unequal-length pairs at the 20-step view. The −1 offset changed none. Scaling by ten changed 11 predicted ties or orderings at that view under the fixed absolute tolerance. These were separate sensitivity runs with the original labels and primary scores preserved.

For a future evaluation, prioritize development anchors with goal arrivals and matched-duration pairs that distinguish progress, clearance, waiting and native collision timing. Cover multiple independent scenario groups and reward lineages before drawing conclusions about shortlist safety. A robot-responsive human model would need its own approved protocol and data. These offline results cannot establish how SAC would learn a new reward.

## Reproduction and artifacts

```powershell
python -m research.gate1_v3.offline_benchmark counterfactual --out .pytest_cache/cps-reproduction.json.gz
python -m research.gate1_v3.offline_benchmark.benchmark --verify-history --out .pytest_cache/cps-history-check.json
python -m pytest research/tests/test_counterfactual_scoring.py -q
```

Use fresh output paths. [cps_protocol.v1.json](cps_protocol.v1.json) freezes the numerical and label rules. [cps_results.v1.json.gz](cps_results.v1.json.gz) contains every reward's transition values, branch returns, prediction margins, horizon scores, diagnostics and all historical comparisons. [cps_verification.v1.json](cps_verification.v1.json) records the regression results, resource accounting and historical parity. The exhaustive live regression cases require simulator transitions and were excluded by a runtime guard under the zero-transition constraint.
