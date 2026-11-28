# Step 7. Safety and coverage-aware counterfactual dataset

**No-Go for advancing any CPS variant to reward selection.** The expanded sample now includes goal arrivals. Progress-CPS still favors rewards associated with more archived collisions, and Safety-CPS changes direction across horizons and reward subsets. Goal-CPS has directional evidence from just one anchor. Keep the three scores as separate development diagnostics.

## What the earlier study could establish

Step 5 had 36 branches from six anchors and three development scenarios, and no goal arrivals. At 20 steps the original Step 6 CPS was positively correlated with archived progress (Spearman +0.746) and collisions (+0.803). The progress correlation fell to +0.146 without the largest reward family. Eight pair rows had unequal observed lengths, and suppressing a native terminal reward changed 266 predictions at that horizon. Post-step geometric overlap preceded two native collision flags. The fixed window censored 28 branches. Human motion conditioned on the robot was absent because the stock H10 human policy cannot observe the robot. Repeated comparisons share anchor and scenario histories. The Step 5 and 6 data and labels were preserved.

## Collection and provenance

The [frozen collection specification](collection.v1.json) fixes eight effective development seeds, 6842000 through 6842007, then selects an early clearance-focused anchor and a later factual-goal-focused anchor per scenario. The SHA-256 files for this specification and the [label rules](labels.v1.json) were written before collection. The study rejected overlap with reserved seed ranges and existing scenario identities. The [dataset manifest](dataset.v1/manifest.json) binds the compressed shards, parent trajectories and selected anchors to the checkpoint, environment configuration, state and RNG fingerprints.

The archived native-reward SAC H10 checkpoint at 500,000 steps matched SHA-256 `d561c219e7ca01f470fb77507353a7bdf02ec219e55b40605acc9eecf1d3a43d`. Its two archived reports agree on 95 arrivals and five collisions in 100 validation episodes. The saved 116-element observation and two-dimensional bounded action spaces match the runtime. The archive lacks a per-reset training ledger, so training-scenario provenance is limited to the reported seed, configuration and available reservations. The stopped Phase 0.6 pilot had no completed trial checkpoint. The selected archive was used for deterministic CPU inference, and its parameter fingerprint matched before and after collection.

All eight learned-policy parents reached the goal. For each of the 16 comparison anchors, the four branches were the factual policy, cautious, full-speed progress without a clearance adjustment, and wait. For alternatives, the intervention lasted up to eight steps and the same archived SAC policy provided continuation. Three stationary probes were separate from matched comparisons. The full factual suffix matched the original recording within every recorded factual-branch window. Two branches repeated exactly in reverse execution order. Shared-prefix human states were identical across all compared interventions.

## Coverage achieved

The dataset has 67 branches, 16 comparison anchors and three additional offset-zero probe anchors. Counts below are branches with at least one documented qualifying window. A branch can contribute to multiple coverage rows. The exact thresholds are in the frozen collection specification.

| Target | Branches | Scenarios |
| --- | ---: | ---: |
| Actual goal arrival | 38 | 8 |
| Progress with at least 0.2 m observed clearance and no observed collision or overlap | 53 | 7 |
| Progress with clearance below 0.2 m | 5 | 2 |
| Native collision | 5 | 4 |
| Geometric overlap | 6 | 4 |
| Observed avoidance from an initial clearance of at most 0.2 m | 4 | 1 |
| Stalling | 19 | 8 |
| Inefficient progress | 3 | 2 |
| Native timeout | 0 | 0 |
| Horizon-censored window | 62 | 8 |

All three stationary probes collided before the time limit. Timeout remains a coverage gap. Near-collision avoidance was observed in one scenario, and these path counts supply no guarantee beyond recorded exposure.

## Labels and matched duration

Safety uses the native collision flag, geometric overlap, minimum clearance and discomfort. Progress uses signed goal-distance reduction, progress per meter traveled and stalling. Both use the common observed prefix of each pair, with directional labels only when the criteria agree. Goal completion uses the realized terminal outcome. Arrival against a recorded terminal failure can be directional. Censoring and incomplete observations are incomparable. The two axes based on the common prefix can still be measured when Goal-CPS is undefined.

| Window | Same observed length | Unequal observed length | Safety directional | Progress directional | Goal directional |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 90 | 6 | 58 | 87 | 0 |
| 20 | 38 | 58 | 62 | 73 | 3 |
| 32 | 3 | 45 | 28 | 36 | 0 |

The 32-step view covers late anchors only. The three 20-step Goal-CPS comparisons share one early anchor and one collision branch. Their observed durations were 16 versus 5, 18 versus 5, and 15 versus 5 steps. Goal-CPS has zero matched-duration directional comparisons. No continuation was imputed after termination. The [realized labels](analysis.v1/labels.realized.v1.json) were written before candidate reward evaluation and identify every tie, incomparable outcome, duration and scenario group.

## Offline diagnostics

The verified executor produced 42,240 finite reward values for the 30 archived reward sources. Diagnostic agreement uses SAC gamma 0.99 and an absolute return tie tolerance of \(10^{-8}\). A tie earns zero agreement on a directional label. Pair indicators average within anchor, then across anchors within scenario, then across supported scenarios. The archive joins the same 60 trials from one compatible historical protocol. The original rule was applied unchanged on the new panel as a separate reference. The original Step 6 scores remain available unchanged.

| Diagnostic | 5-step agreement | 20-step agreement | 32-step agreement | 20-step Spearman vs archived progress | vs success | vs collision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Safety-CPS | 0.515 | 0.536 | 0.581 | +0.158 | +0.213 | −0.003 |
| Progress-CPS | 0.861 | 0.866 | 0.843 | +0.304 | +0.151 | +0.415 |
| Goal-CPS | Undefined | 0.933 | Undefined | +0.401 | +0.377 | +0.371 |
| Original CPS on the new panel | 0.907 | 0.852 | 0.810 | +0.636 | +0.558 | +0.459 |

The original rule continued to track more archived collisions after adding goal arrivals. At 20 steps, Safety-CPS was near zero against archived collision on the full panel and +0.108 without the largest reward family. The leave-one-scenario-out range was −0.122 to +0.052, and the 32-step association was +0.445. The Progress-CPS association with archived progress was +0.304 across all rewards, −0.015 for LLM rewards alone, and +0.538 without the largest reward family. Goal-CPS distinguished two controls from the remaining rewards. Removing the one supporting scenario made Goal-CPS undefined for every reward. None of the 30 historical rewards satisfied the 10% collision cap on each seed, so safety-constrained recall and regret remain undefined.

### Exposure and reward sensitivity

At 20 steps, adding either +1 or −1 to every transition reward changed **zero** directional Safety-CPS or Progress-CPS predictions on common exposure. Adding +1 changed 273 original CPS predictions and six Goal-CPS predictions. Replacing shared-prefix returns with whole observed returns changed 188 Safety-CPS and 199 Progress-CPS directional predictions. Removing the native terminal reward changed 50 Safety-CPS, 56 Progress-CPS and 142 original CPS predictions. Using undiscounted sums changed 22, 15 and 278 predictions respectively. Positive scaling by ten changed three Safety-CPS and five Progress-CPS predictions at the fixed absolute tie tolerance. Counts are reward–pair predictions, with horizon, family and scenario breakdowns in the [diagnostics archive](analysis.v1/diagnostics.v1.json.gz).

The experiment shows that duration affects the original score, that the positive collision association persists after expanding coverage, and that isolating safety and progress changes the result. This comparison does not isolate how much of the change comes from each axis, altered exposure or the changed scenario mix. It supplies development evidence from related reward families and eight scenario groups, with substantially less independent support for goal and near-collision conclusions. The data do not establish how SAC would learn under an unseen reward or a robot-responsive human policy.

## Reproduce

Run from the repository root with fresh output directories. Collection requires the same locally archived checkpoint and consumes simulator transitions. The scoring command reads the existing data and runs offline.

```powershell
python -m research.gate1_v3.coverage_step7.collect --out .pytest_cache/step7-reproduction
python -m research.gate1_v3.coverage_step7.score --out .pytest_cache/step7-score-reproduction
```

The recorded collection took 19.85 seconds and 3,810 simulator transitions, including parent inference, reconstruction and duplicate verification. The dataset uses 2,617,337 bytes. Offline scoring took 6.03 seconds with an empty cache and 4.10 seconds with a populated cache. A short-path efficiency implementation was corrected to apply the frozen ratio to every nonzero path. Rescoring and the second regression run used the same dataset and rule hashes.

The final regression suite had 337 passes, zero failures and three skips for tests that perform actual RL training. Ruff passed. Across collection and both regression runs, the study used 5,200 simulator transitions and 159.21 seconds of measured wall time, including the full regression runs. [Verification and aggregate cost](verification.v1.json) records test exclusions, exact historical parity and pilot fingerprints.
