# Offline CrowdNav Gate 1 benchmark

The benchmark imports and scores existing artifacts. Its built-in path runs no training, simulator resets, rollouts or LLM calls. The historical registry contains 26 LLM candidates and four controls with 60 completed SAC H10 50k trials on two seeds and one fixed 50-case validation cohort. Archived model files are referenced by path. Missing historical checkpoint hashes, train reset ledgers, run dependencies and exact runtime hyperparameters remain null. Neither the old PPO registry nor Phase 0.6 evidence is merged into the historical cohort.

## Commands

From the repository root, use a fresh path for every output.

```powershell
python -m research.gate1_v3.offline_benchmark.registry --out .pytest_cache/registry-reimport.json
python -m research.gate1_v3.offline_benchmark.benchmark --verify-history --out .pytest_cache/gate1-comparison.json
python -m research.gate1_v3.offline_benchmark.benchmark --verify-history --out .pytest_cache/gate1-comparison-warm.json
python -m research.gate1_v3.offline_benchmark.benchmark --dataset results/datasets/crowdnav_h10_v1 --offline-only --gate legacy_effective v2 --out .pytest_cache/gate1-offline-only.json
python -m pytest research/tests/test_offline_benchmark.py -q --basetemp .pytest_cache/offline-unit
```

The default benchmark reproduces the original and balanced full views plus the three grouped subsets defined at Phase 0. The exact parity assertion covers episode ordering and outcome counts plus scores, thresholds, reasons, all submetrics and the selection-bonus sensitivity for all 150 reward-view rows. Running as described uses verified local Git LFS data. Custom dataset roots can contain JSON episodes. Pickle-backed episodes, including the historical files with an NPZ extension, require matching tracked local LFS SHA-256 content before deserialization.

## Registry and splits

- The bundled registry is [historical_registry.v1.json](historical_registry.v1.json). Schema 1 groups trials by a canonical protocol digest, distinguishing learner stack, environment, GST, training budget and seeds, evaluation scenarios and recorded settings. For an extended registry with multiple protocols, pass `--protocol SHA256` to select a single comparable cohort. Use `--offline-only` to score rewards whose online labels are unavailable.
- All previously inspected reward hashes, canonical ASTs, archive families and historical offline/online scene identities are development data. Controls have separate IDs and summary statistics. Exact aliases, recorded family overlap, effective seed overlap, initial observation overlap and matching canonical state hashes across roles fail closed. Structural near-duplicates need reliable family/lineage declarations.
- A calibration or locked comparison requires an explicit version 1 `--partitions` JSON with `reward_families` mapping family ID to `development`, `calibration` or `locked_evaluation`, and `scenarios` mapping scenario ID to an object with `role`, `effective_seed`, `initial_observation_sha256` and `initial_state_sha256`. Declare all three roles across the frozen scoring inventory. The registry's reward entries declare the matching partition. Evaluation and recorded online training scenarios belong in the selected protocol document and must be disjoint from the scoring inventory and each other for a non-development online join. Historical missing training ledgers prevent an independent test claim. A manifest is an input contract and needs to be frozen externally before viewing outcomes. This research CLI does not release or manage locked artifacts.

## Reports and extensions

- Correlations use Spearman midranks and Kendall tau-b on paired finite scores and online outcomes. Online metrics average across the protocol's complete learner-seed group. Controls and LLM candidates are reported independently.
- The shortlist uses at most K kept rewards, sorted by descending score with reward hash as a stable tie-break. Top-K recall uses fractional oracle membership for ties at the success cutoff. The safety oracle only admits rewards whose observed collision rate is at or below `--collision-cap` **on every recorded seed**. The default development diagnostic is 10%. False rejection is the share of the feasible oracle top-K membership that the Gate actually rejects. Regret is the oracle's best feasible success rate minus the best feasible rate among shortlisted rewards. Null plus an explicit status covers missing labels, unavailable decisions, an empty feasible oracle, and a shortlist with no feasible rewards.
- Reports include benchmark wall/CPU time, cache hits/misses and bytes, and summed known trial wall times with denominators. Archived times are observations and do not estimate counterfactual training savings. Scorer caches bind dataset bytes and episode order, selected view, exact source, config, numeric/scoring source files and dependency versions. Per-key atomic JSON stores a value digest. Cache corruption fails explicitly. Warm runs still verify and read source data.
- Register a trusted, deterministic local scorer with `--adapter NAME=package.module:callable`. It receives keyword arguments `reward`, `episodes`, `returns`, `probe`, and `settings`. It returns a JSON-compatible object with `score` (finite number or null), `keep` (boolean or null), and optional diagnostics. Attach a nonempty string `benchmark_fingerprint` to the callable covering its additional source dependencies, configuration and runtime dependencies. The entry module and this fingerprint enter its cache key. Built-in and adapter scores can share a run. Adapter code is trusted local code. Built-in reward execution uses the existing restricted executor.

Replay scores describe behavior recorded under earlier policies. Even exact historical score reproduction cannot predict how SAC will learn a new reward or establish independent Gate superiority.

The optional `python -m research.gate1_v3.offline_benchmark counterfactual` subcommand runs the development-only CPS adapter on the frozen Step 5 branch archive. See the [Step 6 CPS report](CPS_REPORT.md) for its command, scope and results.
