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

