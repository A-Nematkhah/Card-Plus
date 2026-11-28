# Step 9.1. Prospective preregistration and Stage A preflight

**No-Go for Stage B or C.** The rules and scenario assignments are frozen. Candidate intake is blocked. The audited workspace contains no two families with documented untouched lineage. Actual candidate hashes and measured matches remain pending a sealed source inventory.

## Candidate eligibility and scenarios

The preflight independently recomputed all 30 historical source and canonical AST hashes. The two reward zoos contain 30 and 32 entries, of which 15 and 16 match the historical panel by source and by AST, respectively. The zoos already served as selector inputs and include coefficient variants and an archive import. Absence of an online label or exact AST match does not establish untouched lineage. The four archived PPO candidate families had already informed development. No active training state was inspected. [Eligibility and missing matches](evidence.v1/candidate_eligibility.v1.json)

Intake requires a sealed source inventory with documented authorship, lineage, derivations and prior use. Freeze the code before matching. The original Step 9 tolerances apply on both full trajectory panels and on Step 7 common prefixes. Step 7 has 62 safety-directional comparisons across seven scenarios and 73 progress-directional comparisons across eight. Goal-CPS remains outside matching because its three directional comparisons share one scenario. The required effective-support gap is at least 0.15 on each full panel and at least 0.10 in every leave-one-scenario-out calculation. No candidate has been measured against these rules. [Frozen preregistration](preregistration.v1.json)

| Role | Phase | Effective seeds, inclusive |
| --- | --- | --- |
| Training block 1 | Train | 15,002,000–15,502,000 |
| Training block 2 | Train | 16,002,000–16,502,000 |
| Screening | Validation | 17,000,000–17,000,099 |
| Candidate endpoint | Validation | 18,000,000–18,000,099 |
| Control qualification | Validation | 19,000,000–19,000,099 |

The 50-case screens use the first 50 cases of the 100-case screening roster. The 300 evaluation identities and the first three training resets per learner seed were materialized twice with simulator steps blocked. Observed effective seeds and initial observation and physical hashes were reproducible and disjoint across roles and from comparable available evidence. All remaining training resets will be checked against these reservations and the runtime ledger. Some historical training ledgers and comparable physical hashes are unavailable. The new endpoint is prospective development evidence and is separate from Phase 0.6 locked final scenarios. [Scenario manifest](evidence.v1/scenario_partitions.v1.json)

## Control reuse and stop rule

Phase 0.6 stopped before its first checkpoint or evaluation. The last archived reset-ledger entry records 80,235 training steps. The verified native 500k checkpoint reached 95% success and 5% collision on one archived seed and supports the reference budget. Its initialization and scenario stream do not qualify either prospective seed slot. The archived weak progress control's source and AST are reusable. Its reported 2% success and 8% collision at 500k came from the differently normalized legacy stack. Recorder and exact-continuation smoke checkpoints support technical verification only. **Zero trial slots and zero training steps can be credited as equivalent.** [Control and resource audit](evidence.v1/controls_and_resources.v1.json)

After separate approval, qualify the controls in seed order. Run native then weak on the first seed. Start the second seed only if the first pair qualifies. A native control must reach at least 50% success and at most 10% collision on each seed and outperform the weak control in success by at least 20 percentage points on each seed. Evaluate only at 500k on the separate qualification panel. Stop at the first definitive failure. Early checkpoint outcomes cannot substitute for this rule. Stage C requires its own execution approval after qualification.

## Gate 2 equivalence audit

| Layer | Reproduced | Differences |
| --- | --- | --- |
| Ranking rule | At 150k, sort by mean success across two seeds, then lower mean collision. Report the winner and two finalists. | Blinded fixed order resolves ties instead of adaptive round order. Also report the safety-filtered rule as a separate comparator. |
| Training configuration | Dedicated Gate 2 uses fresh SB3 SAC MlpPolicy, flat H10, CPU, no GST and raw reward. The prospective configuration pins SB3 2.9.0, 100 warmup steps, batch 256, gamma 0.99, learning rate 0.0003, one gradient iteration per eligible transition and automatic entropy. | New independent paired seed blocks and exact checkpoint capture. The default Gate 2 cadence is 50k intervals with 100 validation cases. The minimum comparison runs the ranking evaluation at 150k and preserves 50k and 100k checkpoints for optional cadence replay. |
| Adaptive CARD+ pipeline | The experiment applies the unchanged Gate 1 decisions and Gate 2 ranking on a fixed candidate pool. | The complete runner generates new candidates, trains the chosen passing reward, feeds validation and offline diagnostics back to the LLM, and continues finalists in Gate 3. Those adaptation and continuation choices are outside the comparison. |

The older general SAC path defaults to reward VecNormalize with clip 10, 1,000 warmup steps and a different initial entropy coefficient. Its 50k results cannot substitute for the dedicated H10 comparison. [Dedicated runner](../../../code_generation/self_reflection/crowdnav_card_sac_h10.py) · [Legacy trainer](../../../code_generation/self_reflection/crowdnav_sac_train.py)

## Early screening limits

The pinned raw-reward learner permits 900, 4,900 and 9,900 gradient iterations at 1k, 5k and 10k respectively. Legacy SAC with 1,000 warmup steps permits zero by 1k. Actual counters, replay rows, scenario diversity, unique trajectories, action coverage, and goal, collision and timeout events must be reported. A batch of 256 can repeatedly sample a very small pool of experience. The archive lacks a comparable early candidate panel that establishes how often the screens will distinguish rewards.

One outcome moves a per-seed rate by two percentage points on a 50-case screen. Under a binomial model, 0/50 successes has a one-sided 95% upper bound of 5.8%. A true 10% collision rate passes the observed five-collision cap only about 61.6% of the time per seed. These are sampling diagnostics, with actual inferences conditioned on the fixed cases and observed learners. Abstain if no candidate passes the collision cap with at least one observed success. Report tie-only nominations, no feasible endpoint oracle, and undefined regret or false-rejection denominators separately. Freeze all nominations before revealing endpoint outcomes.

## Minimum-cost budget

| Approval stage | Reserved trials | Additional training steps | Gradient iterations | Evaluation step ceiling | Serial time | Disk reserve |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A, preflight | 0 | 0 | 0 | 0 | Reset and file checks | Small JSON artifacts |
| B, controls | 4 | 2,000,000 | 1,999,600 | 80,000 | 7.7–12.3 h | 4 GB |
| C, candidates | 8 | 4,000,000 | 3,999,200 | 480,000 | 15.6–25.0 h | 8 GB |
| Combined ceiling | 12 | 6,000,000 | 5,998,800 | 560,000 | 23.3–37.4 h | 12 GB |

Retain continuous 1k, 5k, 10k, 50k, 100k, 150k and 500k checkpoints. Stage B runs 100 evaluation cases at 500k only. Stage C runs 50 cases at 5k and 10k, 100 at 150k, and 100 at 500k. This removes up to 840,000 evaluation transitions from the Step 9 reference while retaining all controls and the 500k endpoint. The optional 1k candidate evaluation adds 80,000 transitions at most, 50k and 100k candidate evaluations add 320,000, and evaluating controls on the candidate endpoint adds 80,000. The 6M training steps remain the main cost.

The partial pilot measured 66.4 training steps/s and the native 50k interval ending at 500k measured 79.2 steps/s. A short benchmark yielded 82.0 steps/s on two-thread CPU and 59.4 on CUDA. The small recorder test measured 4.6% median total overhead and approximately 579 compressed bytes per transition before replay checkpoints. Estimates use 50–80 training and 250–500 evaluation steps/s, a 200-step evaluation cap, and 10% overhead. Host inspection found 16 logical CPUs, 16.85 GB installed RAM, 7.54 GB available RAM, and 76 GB free workspace disk. Plan 4–6 GB RAM per worker and start with one two-thread CPU worker. Two workers are plausible for Stage C after memory headroom and single-process working sets are measured. Concurrent speedup remains unverified. [Measured evidence and calculations](evidence.v1/controls_and_resources.v1.json)

Use the existing permanent recorder and exact checkpoint primitives with a fixed 500k schedule horizon. Retain numeric shards, replay, optimizer/RNG state, reset ledgers, per-case evaluations, raw metrics, checkpoint and reward provenance, and actual compute costs. Bind the nonuniform checkpoint schedule and separate evaluator in a scope-specific scheduler before release. Prefer one continuous process per trial because repeated resume can replay an in-progress episode at each boundary. No execution driver or production Gate was changed.

Run the materializer from the repository root with a fresh output directory.

    python -m research.gate1_v3.prospective_step9_1.preflight --out .pytest_cache/step9-1-preflight

The next required input is a sealed inventory covering two independently sourced reward families. Apply the frozen matching rules, bind the selected sources and scheduler, and seek explicit Stage B approval. No simulator transition, optimizer update, paid LLM call, or Phase 0.6 locked scenario access occurred. [Integrity manifest](evidence.v1/freeze.v1.json)
