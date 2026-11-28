# Evaluation feasibility audit

**UNRESOLVED for independent candidate selection.** The environment and learner can yield substantial success. The existing candidate studies leave reward quality and cross-seed stability unresolved.

## Evidence

| Condition | Steps | Success | Collision | Evidence scope |
|---|---:|---:|---:|---|
| Standard simulator reward | 50k | 11% | 41% | One plain SAC seed, 100 validation cases |
| Standard simulator reward | 200k | 44% | 29% | Same seed and cases |
| Standard simulator reward | 500k | 95% | 5% | Same seed and cases |
| Standard simulator reward | 800k | 98% | 2% | Best archived checkpoint, same seed and cases |
| Standard simulator reward | 1M | 95% | 5% | Same seed and cases |
| Historical Task C dense-progress anchor | 200k | 0% | 24% | One legacy seed, 50 different cases |
| Historical Task C dense-progress anchor | 500k | 2% | 8% | Same legacy seed and cases |

The environment smoke reached one goal and collided in seven of eight existing validation scenes using a deterministic direct controller. It confirms the success path is reachable and illustrates crowd difficulty. It is not a rate estimate for arbitrary scenes. The simulator-reward checkpoint is a useful reference, with its exact local byte hash recorded. The checkpoint was inspected through its report and file identity. This phase did not deserialize archived models or reuse their replay buffers. The proposed dense reference uses the original archived progress-control source, whose numerical reward and deployed SAC replay were validated here. It has no established policy-quality claim. [Simulator-reward archive](../../../logs/crowdnav_sac/h10_baseline_1m_single_seed1/report.json) · [Task C archive](../../../results/gate1_diagnosis/label_validity_pilot.md) · [Replay smoke](collision_transition_trace.json)

## Plausible causes and discriminating evidence

- **Observation and action.** Both stacks use the shared 116-float state and 2-D holonomic command. Reward evaluates the original command while integration uses preferred-speed scaling and norm clipping. More than 13k archived commands exceed unit norm across both datasets. The controlled three-outcome replay demonstrates observation, reward and terminal-observation parity for identical actions. It does not prove optimal exploration or adequate sensing.
- **Horizon and replay.** At 0.25 s native timeout occurs after the step whose pre-clock is 49 s, or about 197 transitions. The wrapper cap is 200; short budgets can observe few successes even when the horizon permits arrival. SB3 retains terminal observation and handles timeout-only bootstrapping. Generic and dedicated paths differ in explicit native timeout metadata, and archived training reports do not always specify replay statistics. Inspect timeout and terminal replay counts in an approved pilot.
- **Scale and density.** The archived progress anchor mixes bounded dense terms with a large goal bonus and collision cost. With sparse successes and frequent early contacts, its realized training signal can be heavily dominated by terminal/near-terminal rewards. Legacy SAC applies reward normalization and clipping by default. Dedicated SAC uses raw reward. Equal-weight comparison on a frozen stack is needed. Positive progress correlation with collision prevents progress from substituting for success.
- **Exploration and optimization.** Legacy uses a 1,000-step warmup and starts automatic entropy near 0.1. Dedicated plain SB3 uses 100 learning starts and default auto temperature. SAC replay and entropy states influence sample allocation and updates. No isolated causal comparison supports attributing the failure to one hyperparameter. Preserve the existing plain-SAC settings in the pilot.
- **Configuration and difficulty.** The default H10 humans respond to each other while ignoring the robot. Clearance geometry and crowd corridors can make direct motion fail. Historical seeds, budgets and reward processing differ, so the strong simulator run and weak Task C anchor do not form a controlled contrast. Plain validation uses circle clearance diagnostics while native final test uses future danger diagnostics. A confirmatory evaluator must freeze comparable measurements and emit per-episode metrics, beyond the present summary.
- **Metric correctness.** Count success and collision from simulator flags; retain timeout-only truncation, geometric overlap and minimum clearance separately. Navigation time is conditional on success. Report the original reset-to-terminal normalized progress as a secondary measure. Never infer quality from legacy outcome-return AUC or a balanced dataset's class frequencies.

The proposed two-reward, two-seed pilot checks whether independent success remains measurable under one fixed protocol. It cannot establish generality across reward families. No pilot training was executed. [Staged pilot proposal](feasibility_pilot_proposal.json)
