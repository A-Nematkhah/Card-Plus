# Step 8. Offline reward learnability

**No-Go for advancing any diagnostic to reward selection.** The fixed-experience diagnostics distinguish reward density, action discrimination and target scale. Some correlate with archived optimizer measurements, but the historical shortlists do not demonstrate a consistent improvement in both success and collision. The compatible historical data contain zero safety-feasible rewards at the per-seed 10% collision cap and zero untouched validation families. The Step 6 and 7 CPS decisions still apply.

## Evidence and stage coverage

| Fixed development input | Episodes or branches | Scenario groups | Transition rows |
| --- | ---: | ---: | ---: |
| Original trajectories | 480 | 80 | 46,149 |
| Balanced trajectories | 240 | 80 | 24,985 |
| Step 5 counterfactuals | 36 | 3 | 570 |
| Step 7 counterfactuals | 67 | 8 | 1,408 |

All 30 reward sources had finite results. The original and balanced files were verified against Git LFS hashes before loading. The two counterfactual panels were audited against their anchor, data and label manifests, and their previously verified reward values and CPS baselines were reused. The specification was hashed before the historical outcome join. All scenario and reward-family evidence here is development-only. [Frozen specification](spec.v1.json) · [Input and historical coverage](results.v1/evidence.v1.json)

The one compatible historical outcome cohort contains 30 distinct reward sources and canonical ASTs, four LLM source families and four individual control families, two seeds, 60 trials and a 50,000-step budget. Success, collision, timeout and normalized progress came from the same verified 50-case fixed validation panel. All 60 historical runs have model files, final VecNormalize files and training CSVs. The snapshots lack hashes recorded at training time, verified replay links and reset ledgers. Archived notes indicate legacy reward normalization, while exact historical settings and the per-update normalization state remain unavailable. Raw diagnostic magnitude therefore cannot be equated with the scale of the historical critic targets.

The historical CSVs contain early, intermediate and late critic loss, entropy coefficient and training episode-length measurements. The available evaluation callback archive contains a single point at 50,000 steps with one case per trial. It cannot establish a success learning curve for the historical panel. The separate native-reward SAC archive has 20 validation points from 50,000 to one million steps on one training seed. Archived success rose from 11% to 95%, with collision falling from 41% to 5%. Its advanced replay is present without a verified same-run permanent history and contemporaneous replay digest. The result inventory leaves intermediate and advanced per-transition comparisons unavailable. The stopped Phase 0.6 pilot supplied no completed comparative trial checkpoint.

## Independent diagnostics and controls

- **Density and informativeness.** Nonzero uses \(|r|>10^{-8}\). Nonterminal informativeness counts deviations above \(10^{-6}\) from the observed nonterminal median. Effective support is the squared sum of absolute median-centered values divided by the number of rows times the sum of their squares. Constancy and robust spread are reported separately. These measure empirical variation under the recorded state and action distribution.
- **Action discrimination.** Distinct first commands from a shared initial state are compared by their immediate reward difference. The contrast includes the induced next observation. The report separates magnitude, non-tie frequency and signed agreement on the preserved safety, progress and goal axes. Pair summaries average within anchors, then scenarios. Censored completion never supplies directional goal evidence.
- **Terminal dominance and magnitude.** The final reward's share of discounted absolute mass and the change in signed return on removing it are reported with undiscounted sensitivity, duration bands, outcome and timeout splits, quantiles, variance and validity. Native terminals and time-limit truncations are separate.

The constant-one control was nonzero in 100% of rows and had zero effective support. A +1 offset raised dense progress from 64.7% to 100% nonzero while leaving its centered support at 0.800. Positive 10× scaling multiplied its SD by ten, and reversal preserved its absolute action gaps. The sparse native-terminal control had zero nonterminal information and put all nonzero return mass on the native terminal. On Step 7 branches with a native terminal, the recorded simulator reward averaged 72.0% discounted terminal mass versus 5.1% for the dense progress control. The eight controls have no assigned historical outcomes.

## SAC target inspection

Three local smoke checkpoints at 110, 125 and 150 steps had hash-linked numeric transition records and stored replay. The 110- and 125-step snapshots share a lineage and use generated reward. The 150-step snapshot is a separate native-reward run. Their 385 replay rows include the shared prefix twice. Observations, next observations, reward values, actions and flags matched the permanent archives. The measured reward scale here is the archived unnormalized float32 SAC reward.

For each snapshot, the runner used the actual discount of 0.99, learned entropy coefficient, snapshot actor distribution and both target critics in a seeded forward pass. It verified native termination masking and replay timeout handling. The sampled checkpoints had no timeout rows, so timeout bootstrap was checked with a separate arithmetic regression. With the bootstrap held fixed, critic-target changes reproduced the relabeled reward difference. Adding +1 to the dense progress control shifted the mean target by approximately +1 at each snapshot. Parameters were unchanged. The output includes target, reward-shift and residual distributions against the frozen critics for all rewards and controls.

| Archived smoke step | Updates already in archive | Entropy coefficient | Stored reward SD | Stored-reward target mean |
| ---: | ---: | ---: | ---: | ---: |
| 110 | 10 | 0.9970 | 0.165 | 1.151 |
| 125 | 25 | 0.9925 | 0.166 | 1.269 |
| 150 | 50 | 0.9850 | 0.287 | 1.589 |

The paired observations before and after 100 warmup steps describe actual smoke phases. On the generated 125-step lineage, dense-progress SD was 0.137 over 100 pre-update rows and 0.131 over 25 post-warmup rows. These small windows cannot characterize the intermediate or advanced stages. A critic trained under the source reward cannot estimate the replacement reward's optimal value. Fixed-backup arithmetic supplies no performance forecast.

## Historical comparison

Each diagnostic was analyzed separately with Spearman correlations, observed fractional top-five shortlists, LLM-only and control-only subsets, family-wise and leave-one-family-out results. The fixed-experience metrics and archived CPS baselines include leave-one-scenario-out results where supported. The five preserved legacy views are reported individually. The upper-tail shortlist is descriptive for every metric, including metrics with no scientifically preferred direction.

| Diagnostic | Spearman vs success | vs collision | vs timeout | vs normalized progress |
| --- | ---: | ---: | ---: | ---: |
| Balanced nonterminal informativeness | −0.218 | −0.340 | +0.349 | −0.357 |
| Balanced effective support | +0.327 | +0.476 | −0.487 | +0.463 |
| Step 7 safety action-gap magnitude, 20-step labels | +0.313 | +0.638 | −0.593 | +0.508 |
| Step 7 safety action-gap direction agreement, 20-step labels | +0.284 | +0.175 | −0.252 | +0.273 |
| Original CPS, Step 6 at 20 steps | +0.561 | +0.803 | −0.797 | +0.746 |
| Safety-CPS, Step 7 at 20 steps | +0.213 | −0.003 | −0.076 | +0.158 |
| Progress-CPS, Step 7 at 20 steps | +0.151 | +0.415 | −0.347 | +0.304 |
| Goal-CPS, Step 7 at 20 steps | +0.377 | +0.371 | −0.386 | +0.401 |
| Legacy effective, original full view | +0.046 | −0.047 | +0.056 | −0.072 |
| v2, original full view | −0.030 | −0.112 | +0.128 | −0.183 |

Balanced effective support correlated with lower archived critic loss in the early (−0.851) and late (−0.913) windows. Its upper-tail shortlist averaged 2.6% success and 54.6% collision, versus 2.73% and 53.27% for uniform random selection of five. Omitting the largest family moved its archived collision correlation from +0.476 to −0.059 and progress from +0.463 to +0.125. Raw informativeness also moved from −0.357 with archived progress on balanced trajectories to +0.346 on Step 7. The larger Step 7 safety margins, meanwhile, produced a shortlist averaging 59.6% collision. The Goal-CPS association still rests on one scenario's directional labels.

Some individual Step 5 upper tails had slightly higher success and lower collision than the random expectation. They came from the three-scenario panel, and the full analysis spans 119 metric and view combinations on previously inspected data. None of the 30 historical rewards met the safety cap on both seeds. Safety-constrained recall and regret are omitted. Optimizer loss is a scale- and protocol-dependent measurement. These associations do not establish independent validation or a causal effect of reward design.

## Prospective readiness

The archive has no untouched family with compatible online results. The long native run is a one-seed positive reference under a separate protocol, and the historical controls and Phase 0.6 artifacts do not supply a matched independent positive and negative panel. The smallest follow-up worth preregistering is an eight-trial development experiment. Use two previously untouched reward families, each contributing a matched pair with similar prespecified alignment and reward scale but different centered effective support. Cross the four rewards with two shared learner seeds, a fixed 50,000-step stock H10 SAC budget and a new disjoint evaluation panel. Keep reward normalization fixed, record replay provenance, and judge observed success and the predeclared collision cap together. Track critic loss as a secondary measurement. This would test a short-budget hypothesis without fitting a selector to the historical panel. No prospective trial was executed.

## Run and verification

```powershell
python -m research.gate1_v3.learnability_step8.run --out .pytest_cache/step8-reproduction
python -m research.gate1_v3.offline_benchmark.benchmark --verify-history --out .pytest_cache/step8-history-reproduction.json
python -m pytest research/tests/test_learnability_step8.py -q
```

Use fresh output paths. The analyzer took 84.42 seconds cold and 27.03 seconds warm, with identical diagnostic values and 120 warm cache hits. The compressed result is 1,514,376 bytes and the cache used 6,556,103 bytes. The guarded regression run had 322 passes, zero failures and 23 live-test skips. Ruff passed. All 30 historical Gate 1 scores and five views matched exactly, and the frozen pilot fingerprints matched. New simulator transitions, optimizer updates, paid calls and locked-scenario access were zero. [Per-reward results and SAC targets](results.v1/diagnostics.v1.json.gz) · [Verification](results.v1/verification.v1.json)
