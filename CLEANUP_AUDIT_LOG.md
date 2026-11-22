# CARD+ cleanup audit

Source locations refer to baseline commit `5ea0f2e`. The regression tests exercise the behavior changes without making LLM requests or training new policies.

## Phase A fixes

| Finding | Disposition | Regression |
|---|---|---|
| Candidate selection used the pre-optimization pass flag after re-scoring a tuned candidate. | Fixed. The tuned gate verdict controls whether selection continues to the rewrite. | `test_failed_tuned_candidate_is_rewritten` |
| A candidate rejected by the diff limit received generic feedback from the passing gate. | Fixed. Feedback includes the actual diff and the configured limit. | `test_diff_rejection_explains_required_smaller_edit` |
| Code generation exceptions dropped the configured prompt constraints. | Fixed. The runtime failure uses the same per-config rewrite as a scored rejection. | `test_generation_error_rewrite_keeps_configured_rules` |
| Retry medians weighted individual attempts and omitted failed generation calls. | Fixed. Each attempted slot contributes the number of attempts after the initial call. | `test_retry_median_counts_generation_errors_and_weights_slots_equally` |
| Rollback described proxy scores as success rates and reported a disk restore even when the restore failed. | Fixed. The notice describes the score and confirms an on-disk restore after success. | `test_rollback_notice_uses_proxy_and_confirms_only_successful_restore`, `test_stats_then_rollback_order_and_version_label` |
| The notes said rollback never replaces the reward on disk. | Fixed. The notes describe the backup and replacement exercised by the on-disk regression. | `test_stats_then_rollback_order_and_version_label` |
| Iteration logs treated zero as missing and ignored the reported call count. | Fixed. Token aliases use the first present value and the ledger uses the supplied call count. | `test_cost_ledger_keeps_zero_and_explicit_call_counts` |
| On-policy TPE v2 uses fallback v1 values when the pre-training check was skipped. | Documented. Pre-training callers supply a verdict and accuracy. The post-training diagnostic accepts missing legacy metadata and retains the neutral pass and zero accuracy. | `test_post_train_tpe_without_v1_uses_nonblocking_diagnostic_defaults` |

Phase A also extracted the atomic artifact writer, isolated candidate logging from RL imports, and consolidated archive scoring and CLI registration. The search found no repository consumers passing `--score_final_version`, so the redundant positive flag was removed. The negative flag still defaults to final scoring being enabled. The existing SAC-H10 edit and its unused `options` argument were left intact under the SAC-H10 restriction.

## Phase B removal evidence

The tracked grep covered Python, PowerShell, JSON and Markdown across the repository. The rows below reproduce the matches for removed modules and their test file. Historical ablation JSON remains in `results/`. To regenerate its commands with the surviving flags, use `scripts/run_thesis_ablation.py` with a new output path. The response cache remains a documented standalone utility.

```text
CARD_PLUS_NOTES.md:134:- `card_plus/dataset/screen_rank.py` + `scripts/eval_screen_predictors.py` (current archive scan: best=success_at_1 Spearman≈0.87, `go=true` vs baseline).
CARD_PLUS_NOTES.md:135:- ASHA multi-seed: `successive_halving.asha_rung` / `asha_bracket` (median across seeds).
CARD_PLUS_NOTES.md:140:- `card_plus/hypothesis_loop.py` + `--use_hypothesis_loop`
CARD_PLUS_NOTES.md:141:- `card_plus/failure_feedback.py` + `--use_failure_cluster_feedback`
card_plus/config.py:25:    use_hypothesis_loop: bool = False
card_plus/config.py:58:            or self.use_hypothesis_loop
card_plus/config.py:98:        'use_hypothesis_loop': {'help': 'Phase-5: hypothesis / confirm-reject feedback loop'},
card_plus/failure_feedback.py:47:def format_failure_feedback(
card_plus/hooks.py:28:from card_plus.failure_feedback import format_failure_feedback
card_plus/hooks.py:29:from card_plus.hypothesis_loop import (
card_plus/hooks.py:135:    if cfg.use_hypothesis_loop:
card_plus/hooks.py:144:        fail_txt = format_failure_feedback(
results/thesis_ablation_matrix.json:161:        "use_hypothesis_loop": true,
results/thesis_ablation_matrix.json:176:        "--use_hypothesis_loop",
scripts/eval_screen_predictors.py:16:from card_plus.dataset.screen_rank import all_screen_metrics, rank_predictors
scripts/run_thesis_ablation.py:78:            "use_hypothesis_loop": True,
tests/test_phase4_5_screen_asha.py:10:from card_plus.dataset.screen_rank import all_screen_metrics, combined_screen, rank_predictors
tests/test_phase4_5_screen_asha.py:11:from card_plus.dataset.successive_halving import (
tests/test_phase4_5_screen_asha.py:16:from card_plus.failure_feedback import cluster_failure_tags, format_failure_feedback
tests/test_phase4_5_screen_asha.py:17:from card_plus.hypothesis_loop import (
tests/test_phase4_5_screen_asha.py:23:from card_plus.llm_cache import get_cached_response, put_cached_response
tests/test_phase4_5_screen_asha.py:77:def test_hypothesis_loop(tmp_path):
tests/test_phase4_5_screen_asha.py:139:    text = format_failure_feedback(eps)
tests/test_phase4_5_screen_asha.py:143:def test_llm_cache(tmp_path):
```

`test_loads_legacy_archive_seed_fields` loads a historical record with `score_std` and `n_seeds`. Historical run artifacts remain available at their existing paths.

## Phase C and E decisions

- The static graph found `candidate_loop → coeff_optimize → {calibration, coeff_ast}` and `candidate_loop → reward_shaping`. The gate imports `learned_judge`, and `scoring`, `rescore`, `attribution` and `collect` import `labels`. Their runtime paths and optional flags remain available. The Phase-2 result recorded in the notes is a No-Go with Spearman about −0.92 for seven samples.
- A read-only scan of 50 locally available `.pkl` and `.pt` files under `results/` found no candidate module names in raw pickle bytes or Torch archive pickle members. The PowerShell runner mentions `scripts/fit_learned_judge.py` in a recovery message. Automatic approval review rejected both proposed move batches because relocating the scripts and modules could break documented commands or imports. Their original locations remain available, including the benchmark and GIF commands.
- `ManiSkill2/README.md:106–110` links all five tracked tutorials. `CrowdNav_Prediction_AttnGraph/README.md:86` embeds `figures/visual.gif`. The conditional deletions therefore did not apply.
- The three vendored benchmarks are ordinary Git trees. A file-level comparison against a separately obtained matching upstream revision is feasible. Identifying the matching revisions is a prerequisite to a meaningful comparison. No upstream equivalence was established.
- The repository tracks 2,149 files under `results/`. Git LFS lists 1,755 tracked artifact files under its extension rules, including all 1,705 `.npz` files. The other LFS entries are 31 `.pkl`, 12 `.pt`, 6 `.gif` and 1 `.zip`. `.gitignore` excludes local logs and allows portable results, consistent with `.gitattributes`.

## Phase D boundaries

- The benchmark prompt snapshots compare UTF-8 bytes for all six prompt modules. CrowdNav coverage includes constant velocity, GST and SAC-H10 system prompts.
- The three Coder entry points share query loading, log setup and generator creation. The Meta-World and ManiSkill generation flow and response reader are shared. Their different simulator constructors, reward namespaces, trajectory handling and training blocks retain their own implementations. CrowdNav retains its response recovery, candidate selection and publication sequence.
- `crowdnav_exp.py` holds benchmark instructions and reward mapping. The one-step CLI configures the run, `crowdnav_step.py` sequences work, and `crowdnav_training.py` runs training. Their existing ownership boundaries already separate those responsibilities. The gate, candidate and finalist report paths share the public JSON normalization helper.

## Phase F findings and decisions

| Baseline location | Finding | Disposition |
|---|---|---|
| `card_plus/dataset/gate.py:3–5, 331–340, 592–594` | The gate docstring listed the standalone composite defaults. Feedback printed raw return gaps as threshold gaps. | Fixed the documentation and displayed the existing floor fields. Gate weights and report keys are unchanged. |
| `card_plus/dataset/gate.py:62–68, 451–452, 584` | Replacing a judge at the same path combined cached weights with a fresh report fingerprint. | Fixed. Cache entries use resolved path and content digest, and scoring uses the bytes fingerprinted for the report. |
| `card_plus/dataset/gate.py:430–470`, `card_plus/dataset/rescore.py:482–496` | Train and validation fingerprints omitted split membership. | Fixed. Split-specific runs include the split file and stamp the split created on the first call. Default all-episode fingerprints keep their previous form. |
| `card_plus/dataset/gate.py:487` | Resume could read a partially written report. | Fixed with atomic publication and a failed-replace regression. |
| `card_plus/dataset/gate.py:174` | The probe help describes mean values. The probe compares cumulative returns. | Left the CLI help text for parity. The experiment notes describe the cumulative comparison. |
| `card_plus/dataset/scoring.py:232–243` | Available pair scores could have zero total weight, causing a division by zero. | Fixed and tested with only the zero-weight success/collision pair available. |
| `card_plus/dataset/rescore.py:228, 248, 287, 290–368, 576` | The parallel path silently retries any exception. Array-level and report-level pair calculations overlap. Legacy helper aliases are unused internally. The standalone JSON may contain bare NaN. | Left for compatibility review of the workers path, callers and report consumers. |
| `card_plus/dataset/collect.py:164–169, 187–230` | Collection deleted existing episodes before validating policy arguments or scanning scenarios. | Fixed for invalid policy jobs and setup failures. Recovery after recording starts still needs a staged multi-file publication protocol. |
| `card_plus/dataset/collect.py:136, 229–256, 284–289` | Job names could collide. Recollection could retain an old split. | Collection rejects duplicate output names and regenerates the split from the new episode index. |
| `card_plus/progress.py:40–46, 62–65, 230–240`, `card_plus/tpe_v2.py:88–123` | NaN could stall both ranking loops. The progress comments contradicted the existing formulas. | Fixed with shared tie-aware ranks and finite-input checks. Updated the comments without changing the formulas. |
| `card_plus/tpe_v2.py:176–198` | Both branches of `use_stored_components` loaded identical arrays. Progress was computed before correlation and again for validation. | Collapsed the branches and retained the keyword. The repeated progress calculation remains a performance opportunity. |
| `card_plus/reward_utils.py:76–87, 102–126`, `card_plus/subreward_stats.py:81–101` | A reward body TypeError became an argument error. Absent components omitted valid zero steps, hiding sparse bonuses and distorting failure means. | Select the callable signature before evaluation. Include absent components as zero over the known episode lengths. |
| `card_plus/reward_utils.py:130–155` | Malformed legacy inputs can broadcast one-element component arrays or be silently truncated by zip. | Needs an owner decision on how to handle old malformed pools. |
| `card_plus/subreward_stats.py:160–209` | A multiline skip note could exceed the feedback cap. The truncation loop was unreachable. | Count physical lines and apply one limit. |
| `code_generation/self_reflection/crowdnav_finalists.py:188–195, 235–237, 267–270` | Default PPO evaluation and training can share effective scenario seeds. The first two randomized observations matched in a runtime probe. | Needs an owner decision on seed isolation and whether to repeat affected experiments. The vendor uses phase offsets of 2,000 for train and 1,000 for test. Training seed 1 and test seed 1001 both start at 2001. |
| `code_generation/self_reflection/crowdnav_finalists.py:311–313, 361–362, 390–466, 553` | Partial continuation can reuse stale weights, treat copied short evaluations as completion, and omit the short curve. NPZ readers stayed open. A partial result report could block a restart. | Close NPZ readers and atomically publish the final report. Checkpoint provenance, continuation budgets and curve merging need a protocol decision. |
| `code_generation/self_reflection/crowdnav_finalists.py:272`, `crowdnav_ppo_train.py:316–317, 351, 393–395, 611–636` | The trainer changes directory while some inputs support relative paths. | Left pending a path contract across runners and the protected backend. |
| `code_generation/self_reflection/crowdnav_env_utils.py:27, 459, 522–538` | The wrapper's Torch-free comment is misleading with the shared utility import. A broad fallback can hide a failed PPO reward patch. | Left pending a backend error-handling decision. |
| `code_generation/self_reflection/crowdnav_env_utils.py:348, 367–370, 553–568` | Flat SAC evaluation setup can retain the training phase. | Left under the SAC boundary. This concerns the legacy flat stack and does not establish the same behavior for SAC-H10. |
| `code_generation/self_reflection/crowdnav_ppo_train.py:152–165, 398–405, 544–597, 613–644` | The hidden-state initializer is unused internally. Checkpoint completion can precede evaluation writes. Environment cleanup can be bypassed on load or close failure. | Left under the PPO backend boundary. |
| `code_generation/self_reflection/crowdnav_training.py:33–58, 141–156, 183–223, 240–243, 266–274` | Validation can conflate setup and reward errors. NPZ, vector environments and W&B can remain open after failures. Reuse trusts an artifact's existence or completion marker. | Left pending decisions on validation and checkpoint recovery. |
| `code_generation/self_reflection/crowdnav_step.py:74–94, 117–135, 157–206` | Checkpoint reuse can omit gate feedback or secondary seeds. A broad gate catch can permit training after a missing dataset. The TPE skip predicate is calculated twice. | Left pending changes to resume and fail-open behavior and a regression covering interrupted multi-seed runs. |
| `code_generation/self_reflection/utils.py:87–116, 127–162, 257–319, 345–420, 521` | Best-effort logging uses broad catches. Padded PPO evaluations become NaN in flags-off feedback. Trajectory formatting has duplicate branches and an unused accumulator. CrowdNav PPO and legacy flat replay store different observation alignments. | Left to keep stock feedback stable. Replay alignment needs a legacy trajectory compatibility decision. |
| `code_generation/self_reflection/generation.py:259–268, 311–320` | The source files are written separately. The first-generation return annotation understates the tuple length. | CrowdNav repairs the derived files from its atomic response artifact. Legacy publication and annotation cleanup remain possible without changing that contract. |

The SAC-H10 runner has its own overlap check for collection, validation and test scenario seeds. The working tree already contained local arrival-time reporting edits in `crowdnav_sac_h10.py`; those changes and the existing untracked results were excluded from the cleanup commits.

## Verification evidence

Local command output lives in `logs/cleanup_baseline/`, including baseline lint and tests, before and after argparse dumps, the import graph, the pickle scan and the final pytest skip reasons. The full historical help diff includes the deliberate removal of inactive options. The surviving defaults, types, choices and help text were compared separately.

| Check | Result |
|---|---|
| Baseline pytest | 217 passed and 9 failed. All nine failures were file operations under the long Windows sandbox temp path. They passed in the final run with a short repository-relative temp path. |
| Final pytest | 249 passed with 20 warnings. This includes both golden and regression files, the six benchmark prompt snapshots, and the audit regressions. |
| Minimal dependency simulation | 188 passed and 32 skipped with imports of Torch, Gym, Gymnasium, Stable-Baselines3 and OpenAI blocked. Candidate selection imported without those modules. The `no-heavy-verified.txt` log lists each skip and its dependency. |
| Ruff and Vulture | Ruff went from 24 findings to zero. Vulture at 80% confidence produced no findings with generated logs excluded. The baseline raw scan included two unreadable files in the ignored logs and the protected SAC-H10 argument. |
| CLI | Compared baseline and final parser definitions for seven modules. All surviving argument settings and empty-parse results matched. Native CrowdNav help ran. Native Meta-World and ManiSkill help needed their benchmark environments, so the comparison used their source parser registrations. |
| Python 3.8 | The Python 3.8 grammar accepted all 65 changed Python files. Runtime tests used Python 3.10. |
