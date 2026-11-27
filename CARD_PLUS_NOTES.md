# CARD+ Phase-0 Notes

## Iteration loop (Meta-World)

Outer orchestration is process-per-step (shell / `run_drawer_open_card.ps1`):

1. `metaworld_exp_one_step.py --step 0` writes `rl_query_code_0.pkl`
2. `query_llm_metaworld.py` → LLM Coder → `code_{k}/general_*.py`, `specific_*.py`, `llm_response_code_k.pkl`
3. `metaworld_exp_one_step.py --step k` (k≥1):
   - load `code_{k-1}` + message history + `trajectories_for_check_list`
   - optional TPE via `trajectories_return_check` (`utils.py`)
   - **always** calls `train_and_eval` in the stock code (even if TPE fails)
   - builds `feedback_str` (process + trajectory, or preference)
   - writes `rl_query_code_k.pkl` for the next LLM call

Chat history is appended inside `generation.py` (`ZeroShotGenerator.self_reflection`).

## Trajectory schema (`collect_trajectories`)

Per trajectory dict (numpy arrays unless noted):

| Key | Meaning |
|-----|---------|
| `obs` | per-step observation |
| `actions` | per-step action |
| `rewards` | scalar reward used in training (LLM dense reward) |
| `dones` | done flags |
| `infos` | object array of info dicts; success via `infos[-1]['success']` / `is_success` |
| mapping keys | e.g. `self.robot.ee_position`, `self.obj1.position`, `self.goal_position` |
| `sub_reward/<name>` | per-step component values (prefix `sub_reward/`) |

Offline re-score of a **new** reward on stored trajs is already done by `trajectories_return_check` (calls `reward_function` per step). CARD+ reuses the same pattern for TPE v2 / stats when components must be recomputed.

## TPE (v1)

- Location: `utils.trajectories_return_check`
- Threshold: CLI `--threshold` (default `0.8`)
- Metric: **undiscounted** average per-step return `sum(r)/T` (no `gamma^t` in this codebase)
- Pass: fraction of successful trajs whose mean-per-step exceeds the **worst** (max) failed mean-per-step ≥ δ

**Compromise:** paper text says skip RL on TPE fail; this repo still trains (`# 2.2 eval no matter pass_flag`). CARD+ keeps that baseline when all flags are False. Only `use_tpe_v2` + `tpe_v2_mode=gate` + `hacked` skips RL.

## Feedback strings

- Process: `get_learning_result_feedback_simple` (eval curve + sub-reward means)
- Trajectory: `get_eval_feedback` → `convert_traj_to_str`
- Preference: string built inside `trajectories_return_check` on failure
- Assembled in `metaworld_exp_one_step.py` into `feedback_str` → next LLM `inference_results`

## Meta-World observation layout (verified in vendored `metaworld/.../sawyer_xyz_env.py`)

`_get_curr_obs_combined_no_goal()` (18-D):

- `obs[0:3]` hand / end-effector position
- `obs[3]` gripper openness (normalized finger distance)
- `obs[4:7]` object position
- `obs[7:11]` object quaternion
- (padding / second object slots as needed)

Full V2 obs frame-stacks previous curr-obs and appends goal (`_get_pos_goal()`). With partial observability the goal slice in `obs` may be zeros; CARD stores goal separately as `self.goal_position` from `info` / env. Progress uses **object pos + stored goal**, never ground-truth reward.

## Assumptions

1. CARD+ hooks are wired into the Meta-World, CrowdNav PPO and ManiSkill one-step loops. CrowdNav progress uses robot-to-goal distance (`obs[0:2]` and `obs[4:6]`).
2. TPE v2 “discounted” return matches **this repo’s** mean-per-step (undiscounted `sum(r)/T`), not a new γ-sum. The original TPE in this clone is also not pairwise: it is the fraction of successful trajs whose mean-per-step beats the **max** failed mean.
3. Archive/rollback spans process boundaries via JSON on disk + text injected into `feedback_str` (no extra LLM call beyond the scheduled reflection).
4. **Last step** is `--card_plus_max_step` (the real last train round of the runner: drawer default 3, CrowdNav `$TrainRounds`). It is **not** `reflection_num` (default 10). `score_final_version` trains the last version once with the same `train_and_eval` protocol **only if it has no score yet** (typically TPE-v2 gate skip), then re-picks best. Extra cost is printed and written to `card_plus_log.jsonl` (`extra_score_final_version`, `extra_train_cost`).
5. scipy is used for Spearman when available; numpy rank-correlation / Mann–Whitney AUC fallbacks are provided.
6. Sub-reward names for offline re-eval come from the reward dict returned by `compute_dense_reward`.
7. Pre-training TPE v2 uses the return-check trajectory pool. Post-training TPE v2 can also produce diagnostics from the on-policy pool when v1 was skipped.
8. Tiny non-CARD+ fix while wiring: `correct_all` is initialized to `0` so checkpoints work if `--use_return_check` is off (previously an unbound name).
9. **No-success pool:** `pass_v1 := (rho_full >= tpe_v2_tau_dense)`, then `hacked` is computed normally. Skip-RL is still **only** `tpe_v2_mode=gate` AND `hacked`. The override is logged (`no_success_pool`, `pass_v1_overridden`).
10. Feedback order when CARD+ is on: process/trajectory (or preference) → dense-shaping check (if hacked) → sub-reward stats → rollback notice. If a rollback notice is appended, the stats header is labeled `for reward version {current_idx}` (the failed version the stats describe).
11. Final evaluation of the winner is **not** the CARD loop. `python -m card_plus.eval_best --log_path RUN --benchmark metaworld|crowdnav` reads `card_plus_best/specific.py`. Selection seed is 1 (runners); eval seed defaults to **1001**. Runners: `-EvalBest` (off by default).
12. Line-diff sizes vs best and vs previous version are logged per iteration (`diff_lines_vs_best`, `diff_lines_vs_prev`).
13. Dense return subtracts sparse components from the stored/recomputed **total**; it does not re-sum remaining keys (so `total != sum(components)` is handled).
14. Oracle TPE script (`python -m card_plus.tpe_v2_oracle`) uses an obs-only clone of drawer-open shaping (tolerance margins 0.16 / 0.5), not a live MuJoCo `compute_reward` call, so it runs without launching the env.

## Compromises forced by existing code

- **Stock CARD always trains after a TPE v1 failure.** In `metaworld_exp_one_step.py` this is explicit (`# 2.2 eval no matter pass_flag is True or False`). The paper text says skip RL; this clone does not. CARD+ preserves that baseline whenever all `use_*` flags are False. The only skip is `use_tpe_v2` + `tpe_v2_mode=gate` + `hacked`.
- The “loop” is process-per-step; archive persistence + `card_plus_best/` replace an in-process `return best_code`.
- Rollback saves the failed reward as `specific_*.failed.py` and restores the archived best code to `specific_*.py` when the run supplies a writable reward path. The next Coder feedback includes the best code and confirms the on-disk restore if it succeeds. Use `eval_best` to evaluate the archived reward.
- Golden regression vs git `6e1df1c` is implemented by `assemble_baseline_feedback` + `simulate_one_step` (same helpers both one-step scripts call). Importing the one-step modules in pytest would pull SAC/MuJoCo/CrowdNav.

## Phase 0 — measurement (Go)

- **Cost ledger:** `card_plus_cost.jsonl` via `card_plus.logging_utils.append_cost_event` (fields: `ts`, `stage`, `iteration`, `prompt_tokens`, `completion_tokens`, `llm_calls`, `rl_steps`, `wall_s`, `extra`). Written from `hooks.write_iteration_log`, `dataset/candidate_loop`, and dry-run.
- **Stats:** `card_plus.stats_utils` — Wilson CI, bootstrap mean/median, per-seed report.
- **Archive:** `VersionRecord` optional fields `gate_composite`, `gate_metrics`, `online_success` (backward-compatible).
- **Table:** `python research/scripts/collect_gate_table.py --roots results/runs/crowdnav --out results/gate_summary.json`
- **Security:** `xai_keys.json` remains in `.gitignore`.
- **Ablation naming:** thesis configs are `C0…C6` (not `A0…A6`) to avoid clash with brainstorm IDs (`A1` attribution).

## Phase 1 — gate feedback (Go / flags default off)

- `--dataset_gate_attribution`: failed-pair sub-reward attribution in `DatasetGateResult.feedback_text`.
- `--dataset_suicide_probe`: early-collision **sum** must be worse than long-wander sum; rewrite prompt adds collision > horizon × per-step rule.
- `--dataset_counterfactual`: writes `dataset_gate*_counterfactual.json` (drop / ×2 components).
- Gate metrics include `floor_gap_*` and `gap_progress_auc` for threshold diagnosis. The other pairwise `gap_*` fields measure differences in mean return.
- Candidate summary also logs `llm_calls_per_accepted`, `median_retries`, `gate_pass_rate`.
- **Exit criteria (revised):** features behind flags; golden unchanged with flags off; track cost metrics on real runs — do not require a hard 40% call cut without an LLM run.

## Phase 2 — calibration & dataset v2 (critical Go/No-Go)

- **Split (B3):** `scenario_split.json` via `card_plus.dataset.split` (stratified by `humans_near_path`). Gate flags: `--dataset_split {all,train,val}`, `--dataset_split_seed`, `--dataset_val_fraction`. Helper: `python research/scripts/write_scenario_split.py --dataset DIR`.
- **Dataset v2 (B1):** `DATASET_FORMAT_VERSION=2` in collect meta; policies include `slow_go_to_goal`, `cautious` (ORCA-like), optional `sac` checkpoint. Recipe in `card_plus/dataset/collect.py` docstring.
- **Reward zoo / calibration (B2):** `research.card_plus.dataset.reward_zoo` + `research.card_plus.dataset.calibration`. Entry point:
  `python research/scripts/run_phase2_calibration.py --dataset DIR --split val --harvest-runs RUN ... --out results/phase2_calibration.json`
  Reports Spearman/Kendall(composite, online_success), composite component ablation, difficulty-bucket pair metrics.
- **Go/No-Go:** The calibration CLI requires at least 30 labels and Spearman ≥ 0.5. Use a single online target with matching crowd size.
- **Note:** Filling `online_success` in the zoo JSON still requires short SAC H10 runs (2 seeds) per reward; the tooling scores offline composite immediately and decides Go once labels exist.

## Phase 3 — structure vs coefficients

- **C1:** `research.card_plus.dataset.coeff_ast` extract/inject numeric literals; `research.card_plus.dataset.coeff_optimize` maximizes train composite with hard anti-hack probe constraint; validates val composite. Methods: `auto` (CMA if installed → scipy DE → random), `cma`, `de`, `random`.
- Run coefficient optimization through its standalone CLI. The production candidate loop scores the generated reward directly.
- **C2/C3:** `research.card_plus.dataset.reward_shaping` — `RunningScaleNormalizer`, `potential_based_progress_value`, `STRUCTURE_ONLY_PROMPT`, helper snippet for potential-based progress.
- **CLI:** `python research/scripts/optimize_reward_coeffs.py --reward specific.py --dataset DIR --method random --out results/coeff_optimize.json`
- **Exit:** meaningful train/val composite gain without val drop (`CoeffOptimizeResult.ok`); online success non-regression still needs independent validation.

## Phase 2 close-out (tooling + current evidence)

- Zoo build/label: `research/scripts/label_reward_zoo_online.py` (`--from-archives` / `--import-archives` / continuous proxies; optional `--train`).
- The archived linear calibration recorded Spearman **−0.0541** and Kendall **−0.0976** at **N=7**. The `val` split of `crowdnav_ds_h15` was scored against PPO/GST H20 runs, and the online target mixed five `mean_progress` and two `version_score` labels. This calibration is invalid for estimating predictive performance at a matched crowd size. [Archived calibration](results/phase2_calibration.json)
- The archived G2 judge is unreliable as a performance estimate with seven samples and six fitted features. It requires explicit opt-in with `--dataset_learned_judge PATH`. Phase 3 of the original calibration remains locked. [Archived judge](results/learned_judge_g2.json)

## Gate 1 improvement, Phase 0 (2026-11-23)

- **Measurement exit criteria met. Predictive result preliminary.** The default Gate 1 scoring profile is `legacy_effective` (rank/separation/anti-hack/intra-scenario weights 0.10/0.30/0.30/0.30). The `v2` profile (0.05/0.15/0.65/0.15) is opt-in with `--dataset_weight_profile v2` or `-DatasetWeightProfile v2` in the CrowdNav runner. Fingerprints record the profile and invalidate scoring version 3 reports.
- **Matched calibration.** The `all` split of `crowdnav_ds_v1` contains 560 H20 episodes. The PPO/GST H20 `mean_progress` proxy gives Spearman **0.50** and Kendall **0.40** at **N=5**. All five labels are from one run. Confidence intervals were not estimated from this single run. The current numeric executor scored 19 of 32 zoo entries and rejected 13. [Matched calibration](results/gate1_phase0_calibration.json)
- **Saturation.** Across ten logs, 147 attempts had gate metrics and 36 were accepted. Composite standard deviation fell from **0.0654** across all attempts to **0.0127** among accepted attempts. Among accepted attempts, **100%** reached 0.99 for success/collision accuracy, **86.1%** for success/timeout accuracy, **97.2%** for progress AUC and **83.3%** for TPE v1 rate. Intra-scenario, separation, anti-hack and rank accounted for about **56.2%, 29.8%, 10.3% and 3.7%** of accepted composite variance, respectively. [Saturation report](results/gate_saturation.json)
- **Phase 1 input audit.** The ten candidate summaries point to 36 saved rewards with 35 distinct source texts, of which 19 compile under the current executor. Across the CrowdNav run reward files, both archives, and both zoo files, 20 of 39 distinct source texts compile. The seven archived versions include two that fail compilation today. The available pool falls short of 30 distinct rewards even with the requested controls.

## Gate 1 improvement, Phase 1 (2026-11-23)

- **Preliminary.** Porting 16 archived sources gives 35 eligible LLM rewards. With four controls, the job selects 30 of 39 eligible rewards and interleaves the low, middle and high composite thirds. PPO/GST H20 uses seeds 1 and 2, the 250,000-step Gate 2 budget (249,990 executed rollout steps per trial), five episodes per mid-training evaluation and 100 at the last checkpoint. PPO seed 0 remains reserved for Gate 3. [Study plan](results/gate1_labeling/label_plan.json)
- The offline controls passed. Composite scores were **0.814** for the progress baseline, **0.766** for the sparse control, **0.456** for the fixed random observation projection and **0.275** for the reward that favors moving away.
- Seven historical trials were imported. Five have a verified matching offline rescore. Three belong to the stratified selection and count toward its 60 required trials. No selected reward has both seeds at import, so there is no seed-stability estimate or confidence interval yet. The progress report updates after each completed trial and the job can reuse completed trials on restart. [Label registry](results/reward_labels.jsonl) · [Label stability](results/gate1_labeling/label_stability.json)

To start or restart the labeling batch from the repository root:

```powershell
$runs = Get-ChildItem results/runs/crowdnav -Directory | Where-Object {
    Test-Path -LiteralPath (Join-Path $_.FullName 'llm_candidates_0.json')
} | ForEach-Object { "results/runs/crowdnav/$($_.Name)" }
python -u scripts/label_candidates.py --train --runs $runs
```

The job writes training artifacts under `logs/gate1_labeling` and trial costs to `results/gate1_labeling/card_plus_cost.jsonl`. The optional `--label_registry_autoappend` flag registers fresh Gate 2 evaluations during normal CrowdNav runs. In the PowerShell runner, use `-LabelRegistryAutoappend`.

### Short-budget pilot (2026-11-23)

The full-budget study paused with three matched archived trials and a saved 99,930-step checkpoint for the first new trial. The pilot keeps PPO/GST H20 and seeds 1 and 2 and runs 12 rewards (four controls and eight stratified candidates) for 12,000 training steps each. It evaluates five episodes every 3,000 steps and 20 at the last checkpoint. It also measures seed stability for mean progress, which can still vary when success is rare. The pilot uses a separate registry and cannot issue the Phase 1 Go/No-Go decision. [Pilot plan](results/gate1_labeling_pilot/label_plan.json) · [Pilot results](results/gate1_labeling_pilot/label_stability.json)

Run or restart the pilot with `python -u scripts/label_candidates.py --pilot --train --runs $runs`, using the run list above.

**Pilot result (2026-11-23).** All 24 trials completed, giving 12 seed pairs. Success was zero for both seeds at the first and third evaluations, so first success, third success, and the three-checkpoint slope had undefined rank correlations. Final evaluations recorded one success in 240 episodes for seed 1 and zero in 240 for seed 2. Final mean progress had Spearman **−0.50** across seeds (paired bootstrap 95% CI **−0.80 to 0.13**). At this budget, the measured metrics provided insufficient signal for a reproducible reward ranking. The official Phase 1 decision remains pending. [Pilot results](results/gate1_labeling_pilot/label_stability.json)

### SAC H10 pilot (2026-11-23)

SAC without GST completed 14 trials at 15,000 training steps each on H10. The seven rewards comprised four controls and three candidates selected from the H10 offline composite strata. Seeds 1 and 2 used the same 50 deterministic validation scenarios per policy, verified by initial observation hashes. Evaluation used circular clearance without trajectory predictions.

Mean normalized reduction in goal distance gave the same ranking for all seven rewards across both seeds (Spearman **1.00**), including the three archived candidates alone. Success-based ranking had Spearman **−0.25** across seven rewards, with one success in 350 episodes for seed 1 and three in 350 for seed 2. The paired bootstrap interval for progress was **1.00 to 1.00** when resampling the observed rewards. That interval is conditional on the two observed seeds. The pilot supports progress as an exploratory ranking measure for SAC H10. The official Phase 1 decision remains pending. [Protocol](results/gate1_labeling_sac_h10_pilot/plan.json) · [Pilot results](results/gate1_labeling_sac_h10_pilot/summary.json)

### SAC H10 ranking study at 50,000 steps (2026-11-24)

All 60 trials completed on H10 without GST, using seeds 1 and 2, 26 archived candidates and four controls. The run used three million training steps and about 15.5 hours of measured trial time. Each trained model was evaluated on the same 50 validation scenarios as the short SAC pilot. The current legacy Gate 1 composite was scored on the fixed H10 dataset before training.

| Reward panel | Spearman for online progress between seeds (95% CI) | Spearman for offline composite versus mean online progress (95% CI) |
|---|---:|---:|
| 26 candidates | 0.94 [0.82, 0.98] | −0.65 [−0.89, −0.22] |
| All 30 rewards | 0.96 [0.87, 0.98] | −0.07 [−0.61, 0.38] |

For candidates alone, the offline relationship was negative for both seed 1 (−0.68) and seed 2 (−0.63). Bootstrap intervals resample paired rewards and are conditional on the two seeds and shared validation scenarios. The online progress ranking passed the measured stability criterion for SAC H10. The current Gate 1 composite failed as a positive predictor of candidate progress on this panel. [Protocol](results/gate1_labeling_sac_h10_50k/plan.json) · [Study results](results/gate1_labeling_sac_h10_50k/summary.json)

#### Gate 1 component analysis on the 26 candidates

| Component | Weight | Spearman versus online progress | Composite Spearman after dropping the component |
|---|---:|---:|---:|
| Within-scenario rank | 0.30 | −0.62 | −0.75 |
| Offline outcome rank | 0.10 | −0.54 | −0.71 |
| Anti-hack | 0.30 | −0.32 | −0.51 |
| Separation | 0.30 | −0.05 | −0.76 |

The full composite was −0.65. Within-scenario and offline outcome ranks correlated at 0.85 with each other. Their weighted scores accounted for 52% and 26%, respectively, of the negative covariance of the composite with online ranks. Dropping anti-hack weakened the reversal by 0.13 in Spearman (paired bootstrap change interval 0.02 to 0.31). Within offline outcome rank, timeout-versus-collision accuracy had the strongest negative diagnostic association (−0.65). The v2 profile gave −0.82 on the same candidates.

The two largest archive groups had negative within-group correlations (−0.74 and −0.63). The five highest offline scores had mean online progress of 0.052, versus 0.338 for the five lowest, with zero overlap between offline and online top fives. Gate 1 scores the returns of fixed trajectories. SAC progress evaluates the behavior of newly trained policies. The observed associations describe this panel and cannot establish which reward terms caused the reversal. [Component analysis](results/gate1_labeling_sac_h10_50k/gate1_component_analysis.json)

#### Archive-held-out Gate 1 redesign (2026-11-24)

Each fold excluded one entire archive run from weight fitting and feature standardization. The target was mean online progress across the two training seeds. Three exploratory models fit pairwise progress order within the training runs with fixed ridge regularization. They learned either one coefficient for the existing composite, four signed component coefficients, or four nonnegative coefficients. No penalty or feature selection used the test folds.

| Held-out rewards | Legacy | Learned composite direction (95% CI) | Signed four-component ridge | Nonnegative four-component ridge |
|---:|---:|---:|---:|---:|
| 8 | −0.74 | 0.74 [0.20, 0.95] | 0.05 | Constant |
| 16 | −0.63 | 0.63 [0.24, 0.82] | 0.16 | −0.82 |

The one-coefficient model learned a negative sign from the training groups in both informative folds, equivalent to ranking by ascending legacy score. Its held-out pair ordering accuracy was 75% and 69%, compared with 25% and 31% for legacy. Two archive groups contained one candidate each and could not contribute a within-group ranking. Bootstrap intervals resample rewards within each held-out run. The original reversal on this dataset motivated the model comparison, so independent confirmation still needs fresh candidate groups. The experimental ordering is separate from Gate 1 acceptance thresholds, which were untouched. [Grouped redesign report](results/gate1_labeling_sac_h10_50k/gate1_grouped_redesign.json)

### Gate 1 diagnosis (2026-11-24, exploratory)

The component analysis used 26 SAC/H10 candidates with 50k progress measured on two seeds. Four controls were reported separately. The label registry contains PPO/H20 rows and supplied no matching SAC/H10 metrics. The original study plan supplied the frozen offline metrics. The 52 candidate checkpoints were replayed on the same 50 validation scenarios to recover episode length. Replay matched the original outcomes and progress. Learnability bonus, reward density and stationary-probe mean were absent from these saved metrics.

| Seed-averaged association | Spearman | Paired candidate-bootstrap 95% CI | BH q |
|---|---:|---:|---:|
| Composite vs online progress | −0.65 | [−0.90, −0.26] | 0.0031 |
| Within-scenario rank vs progress | −0.62 | [−0.88, −0.22] | 0.0046 |
| Outcome rank vs progress | −0.54 | [−0.80, −0.18] | 0.0140 |
| Composite vs collision rate | −0.59 | [−0.85, −0.22] | 0.0068 |
| Composite vs timeout rate | 0.62 | [0.23, 0.87] | 0.0045 |
| Composite vs mean episode length | 0.54 | [0.20, 0.79] | 0.0151 |
| Online progress vs collision rate | 0.71 | [0.43, 0.86] | 0.0008 |
| Online progress vs timeout rate | −0.83 | [−0.92, −0.61] | 0.00002 |

The outcome pattern is consistent with a progress–collision trade-off at this budget. It leaves open why high-scoring policies time out more often. The full report covers 36 stored offline metrics and five online metrics per seed and averaged across seeds, with Spearman and Kendall tau-b. BH adjustment covers 1,080 defined tests across both estimators and all scopes, including online-only comparisons. [Component report](results/gate1_diagnosis/components.md) · [Full component data](results/gate1_diagnosis/components.json)

The hack and random controls passed the Phase 1 score criterion (0.2713 and 0.4983, against 0.8336 for the progress baseline). All 480 offline episodes have 10 humans and the digest matches all 30 reward records. The dataset package format version was not recorded. The manifest and episode schemas report version 1. [Control report](results/gate1_diagnosis/controls.md) · [Control data](results/gate1_diagnosis/controls.json)

The label-validity command defaulted to a dry run. It selected five high-progress and five low-progress candidates plus the progress anchor. The default 200k budget with two seeds is 22 trials, estimated at 22.8 serial hours. The eventual correlations use the ten selected candidates and have low power. No training was launched.

### Gate 1 diagnosis: partial analysis and Task C redesign (2026-11-26, exploratory)

The partial-rank analysis used the same 26 SAC/H10 candidates and four archive groups. The raw Spearman correlation between the composite and `mean_collided` was −0.85. After controlling for `mean_collided`, the composite–50k progress partial correlation was 0.09, with a paired candidate-bootstrap 95% CI of [−0.63, 0.69] and a whole-archive CI of [−0.64, 0.73] (grouped p=0.75, BH q=0.88 across 160 comparisons). Both intervals include zero. Four archive groups limit the precision of the cluster estimates. [Partial report](results/gate1_diagnosis/partial.md) · [Partial data](results/gate1_diagnosis/partial.json) · [Residual scatter](results/gate1_diagnosis/partial_residual_scatter.png)

The new Task C dry run selected 10 candidates and the progress anchor. Three corner slots used the nearest available ranks because their strict thirds had too few candidates. The selection SHA-256 is `0b2a359a56ffc85512fd280c3cc8f6e6ded0af4163d663ea6abfddf3db467fa1`. At 200k steps, seeds 3 and 4 give 22 trials and an estimated 22.8 serial hours. The anchor-only pilot at 200k and 500k uses seed 3 and takes an estimated 3.6 serial hours. Both estimates include validation time under linear scaling. The primary outcome is success on the same 50 validation scenarios. With 11 rewards, the eventual estimates will have low power. No training was launched. [Selection](results/gate1_diagnosis/label_validity_selection.json) · [Preregistration](results/gate1_diagnosis/label_validity_prereg.json) · [Pilot preregistration](results/gate1_diagnosis/label_validity_pilot_prereg.json)

## PPO finalist evaluation seeds

Older PPO finalist results produced with the defaults reused training scenarios. Training seed 1 and test seed 1001 both start at effective scenario seed 2001 because CrowdSim adds phase offsets of 2000 for train and 1000 for test. The finalized PPO protocol uses test seed 0 by default, giving effective seeds 1000 through 1499. The finalists command checks the full configured test range against all valid training counter values before it loads or continues a finalist.

Compare the older default-seed finalist results separately from the isolated-seed results. Existing reports retain their original evaluations.

## Candidate diff gate

- Use `--dataset_max_diff_gate` and `--max_diff_lines` to limit changes relative to the best archived reward.
- The Coder model ablation harness is `scripts/ablate_coder_models.py`.

## Phase 6 — thesis matrix

- `scripts/run_thesis_ablation.py` → `results/thesis_ablation_matrix.json` (C0–C3, C5 and C6 flag sets; historical C4 tested inline coefficient optimization)
- `scripts/summarize_thesis_tables.py` → Wilson/bootstrap cost×success tables
- Protocol locked: ≥3 train seeds, eval seed 1001, 100–200 eps

## H2-lite (parallel)

- `card_plus/llm_cache.py` is an opt-in research utility for reading/writing cached responses and `llm_prompt_response.jsonl` audit entries. The Coder runners do not call it.
- H1 Python orchestrator deferred until after Phase-6 tables

## Stretch (Phase 7)

- G2 **activated** after Phase-2 No-Go (continuous-proxy evidence); expand labels when possible. G5 transfer later; skip G1/G4 unless requested.

