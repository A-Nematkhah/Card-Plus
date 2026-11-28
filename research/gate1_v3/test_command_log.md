# Phase 0 test and command log

Run from the repository root in PowerShell on Windows with Python 3.10.11. Versions for NumPy, SciPy, PyTorch, SB3, Gymnasium and pytest are in baseline_metrics.json. Ruff 0.17.0.

| Command | Result |
|---|---|
| `git status --short --branch`, `git rev-parse HEAD`, `git log -5 --oneline`, `git ls-files` | main identified, tracked tree inventoried, existing worktree changes recorded |
| `python -m card_plus.dataset --help` | Exit 0 |
| `python -m code_generation.self_reflection.crowdnav_card_sac_h10 --help` | Exit 0 |
| `python -m code_generation.self_reflection.crowdnav_sac_h10 --help` | Exit 0 |
| `python -m pytest tests research/tests -q --basetemp .pytest_cache/gate1-phase0` | Exit 0, 276 passed, 0 failed, 0 skipped, 20 warnings, 69.98 s |
| `ruff check card_plus code_generation scripts tests research` | Exit 0, all checks passed |
| `python -m research.gate1_v3.phase0_audit` | Two preliminary assertions stopped the harness. The first used the Gate hash convention for study IDs. The second assumed the episode extension implied a NumPy archive. Both harness assumptions were corrected. The completed initial run scored both datasets in 43.70 s |
| `python -m research.gate1_v3.phase0_audit --out .pytest_cache/gate1-phase0-reproduction` | Exit 0, both datasets and all five views scored. Outputs moved into this folder. Fresh reruns require a new output path |
| `python -m research.gate1_v3.sac_reward_smoke` | Exit 0, success/collision/timeout replay and terminal-observation assertions passed, 439 steps, 6 resets |
| `python -c "from card_plus.dataset.gate import _dataset_digest; print(_dataset_digest('logs/crowdnav_h10_optimized_pool_seed1000000'))"` | Exit 0, parent pool digest matches archived metadata |

Warnings were the existing NumPy `np.bool` future warning and Gym Box bound casting. No dependency-related pytest skip occurred. The `pip show` distribution name `rvo2` was absent, while the effective CrowdNav import path ran the recorded simulator tests and smoke. Meta-World and ManiSkill native startup were outside the H10 protocol. The report files are strict JSON. This log records commands with scientific or verification output. CLI introspection, git history, and read-only inventory searches were also performed.

Final verification passed for five strict JSON files, all 30 reward rows and five views, four Gate parity checks, matching historical composites, split and collision invariants, and preregistration budget arithmetic. git diff --check found no whitespace errors in tracked changes.
