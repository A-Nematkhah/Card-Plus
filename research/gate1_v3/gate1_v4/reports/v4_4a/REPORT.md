# CARD++ Gate 1 V4.4a — Offline judge benchmark

## Readiness

| Area | Decision | Evidence |
|---|---|---|
| Compact evidence correctness | **GO** | All 28 projections decoded to exact V4.2 field values. |
| Frozen synthetic benchmark | **GO** | 12 distinct base cases, 24 ordered requests, and local answer keys. |
| Mock provider reliability | **GO** | Decoder, durable reservations, interrupted batches, cache-only replay, and failure paths exercised offline. |
| Provider-compatible token accounting | **NO-GO** | No verified compatible tokenizer or upper bound for complete provider accounting. |
| Quota enforcement | **GO in mocks. NO-GO for real admission.** | 8,000-Neuron daily cap retained. Current usage, eligibility and billing were intentionally left unqueried. |
| Offline benchmark preparation | **GO** | Sealed evidence, fixed questions and analysis rules, mock run and regression evidence are ready for review. |
| Future live free-provider eligibility | **NO-GO for A–D** | Complete accounting and separate approval are required before any submission. |

No request was sent and no evidence was transferred. API expenditure was **$0**. There were zero simulator transitions, RL training steps, optimizer updates and downloads. Stage A remains blocked. [Verification](verification.json)

## Accepted evidence

V4.0–V4.3 manifests were checked against their approved fingerprints. The preparation CLI reverified the decision-side files and left endpoint-labeled products unopened. Six original E0 requests were copied byte-for-byte, and their cached response hashes and decoded probabilities were checked against the sealed replay. Original responses stay at their archived paths. Phase 0.6 and Stage A bindings were checked without opening scenario records. The separate historical development benchmark reproduced all 30 reward scores and five fixed views under the historical protocol. [Seal checks](products/cutoff_leakage_audit.json) · [E0 reference hashes](products/E0_cache_references.json) · [Historical replay](historical_replay.json)

| V4.3 observation | Reproduced |
|---|---|
| Canonical reward relabeling | 1,980,000 out of 1,980,000 rows match the original same-reward float32 SAC values |
| Interrupted B tail | 14,336 transitions and 353 anchors excluded from canonical records |
| Fixed-behavior cross-reward sample | 17,027 common archived transitions |
| Fixed behavioral selections | C at 10k. B at 50k, 150k, 300k and 500k. |
| Legacy shadow | A |
| Conservative adaptive policy | 480,000 screening steps, budget exhausted, no nomination |

The V4.3 bank and policy preparation were rebuilt from the stored archive. Eighteen products matched byte-for-byte and the two verification receipts differed only in elapsed time. These are retrospective development observations from one reward cohort. They leave Clef's incremental value, diagnostic prediction of endpoint performance, savings from adaptive acquisition and the generalizability of 50k screening unestablished. Only one learner seed contributes the later-stage outcomes. There is no new production screening rule or ranking fit. The archived findings are local audit data. [Frozen finding check](products/archived_finding_verification.json) · [Rebuild receipt](verification.json)

## Compaction and leakage controls

| Full three-candidate view | Original UTF-8 bytes | Compact UTF-8 bytes | Saved |
|---|---:|---:|---:|
| E1 at 1k | 47,155 | 21,989 | 53.4% |
| E1 at 5k | 53,887 | 25,689 | 52.3% |
| E1 at 10k | 60,666 | 29,392 | 51.6% |
| E2 offline-only | 38,013 | 17,253 | 54.6% |

The compiler deduplicates common metric definitions, packet contexts and branch geometry into ordered tables. It factorizes counterfactual metric names by axis, horizon and measurement. It preserves exact values and trims only trailing nulls, reconstructed from the schema. Artifact, checkpoint, scenario and branch references become local opaque indices. The sidecar restores their values. V4.2's canonical executable reward source, stripped of comments and docstrings there, is preserved without truncation. No numeric value is rounded and no substantive field is dropped. The retention table enumerates the covered fields. Screening counts and denominators, both learner seeds, reward-signal and optimization packets, semantic limitations, native collision versus geometric overlap, and missingness survive. B's coordinate-frame issue and the event-asymmetric witness remain explicit, with their causal and comparability limits. [Schema](compact_evidence_schema.json) · [Compression details](products/compression_report.csv) · [Per-field retention](products/evidence_retention_audit.csv) · [Real examples](real_evidence_examples.md)

The cutoff compiler runs in a stdin-only process with file and socket opens denied after imports. It checks allowed fields, observation dependencies, seeds and steps. E2 excludes online packets, their dictionaries and online provenance. The decoded offline and semantic content is identical across the full E1 and E2 views. Legacy and V2 scores/admission flags, original rankings and fallbacks, late behavior, and endpoint outcomes are excluded from new judge state. E0 retains its original historical representation for cache-only replay.

The existing local caps apply separately to evidence and to the serialized complete request, both at **30,000 UTF-8 bytes**. B uses 21,783–22,293 bytes of evidence and 23,796–24,306 bytes for the complete wire. Complete C wires are 23,790–24,300 bytes and D wires are 15,368–15,823 bytes. Shared versus candidate-specific sizes, schema overhead, question bytes, and exact framing bytes are measured separately. Local byte limits establish only local serialization fit. [Per-request accounting](products/payload_accounting.csv)

## Frozen mock and future batches

The synthetic controls separate observable, semantic and future-prediction questions. Exact equality and unresolved tradeoffs have distinct answer sets. The acceptance gate requires zero malformed or missing responses, clear-dominance errors, untrusted-comment decoy preferences, or other disagreements with the frozen acceptable sets. Canonical direction alignment preserves total-variation and per-option probability changes. The proposed high-confidence diagnostic threshold is 0.80. Both directions are dependent repeats. No synthetic results validate reward selection or calibrate SAC outcome probabilities. [Synthetic examples and keys](synthetic_examples.md) · [Frozen questions](products/frozen_questions.json) · [Acceptance rules](products/judge_acceptance_rules.json)

| Batch | Scope | Requests | Historical-rate local estimate | Live status |
|---|---|---:|---:|---|
| A | Flash synthetic, both orders | 24 | 118 Neurons | Blocked pending verified accounting and separate authorization. |
| B | Flash E1 at 10k | 6 | Undefined | All six exceed the local Flash context admission heuristic for the archived 24,576 setting. |
| C | Clef reference, identical B evidence and questions | 6 | 17,952 Neurons | The heuristic exceeds the internal 8,000-Neuron daily cap. |
| D | Flash E2, optional offline-only ablation | 6 | 1,794 Neurons | Blocked. Conditional on earlier review and separate authorization. |

The estimates use the archived rate table and the existing per-question repeated-state and framing-padding heuristic. Neither the context calculation nor the billing estimate proves a provider-compatible token ceiling. The environment has tiktoken installed, with no verified Clef mapping or provider framing contract. No tokenizer was loaded or downloaded. Archived E0 reported input usage is included separately as historical provider telemetry. A future preflight must verify model availability and version, schemas, context and question limits, billing units and framing, current rates, account Free eligibility and account-wide usage for the current UTC day. Paid fallback and automatic retries are disabled. The mock harness reserved 118 synthetic Neurons before callbacks, replayed all 24 cached responses, and kept reservations after interruption, timeout and ambiguous use. The 24 correct mock answers were generated from fixtures. No connectivity was measured. [Manifest](products/planned_request_manifest.json) · [Quota](products/quota_preflight.json) · [Provider readiness](products/provider_readiness.json) · [Mock results](products/mock_test_results.json)

The six questions distinguish reward-contract evidence, observed navigation, safety, short-learning evidence, evidence sufficiency and justified overall preference. V4.1 interval ranking uses valid directional overall answers and retains missing directions, unresolved mass, ambiguity, cycles and abstention. The synthetic schedules counterbalance order on each base case. Extra identity-swap requests were deferred to preserve the 24-request design.

## Baseline comparison and stop rules

Use the exact uniform random expectation and the frozen Legacy, V2, Micro-RL, V4.1 and V4.3 baselines. Compare like information and training allocations. The 10k cohort used 60,000 learner steps across six probes. Pre-probe hard admission and later-stage acquisitions are reported separately. B versus C changes the model with the evidence, questions and V4.1 rules held fixed. B versus D removes Micro-RL observations and their metadata. E0 versus E1 bundles representation and question differences alongside historical modeling conditions, so it cannot isolate a single change.

Any future endpoint scoring is separate from judge preparation and decision processes. Use the frozen observed collision cap of 10% and near-optimal margin of 5 percentage points. Report feasible nomination and retention, feasible success regret where defined, observed collision violations, coverage, abstention and resource costs. The one additional observed success for A is within that fixed margin. Stop after a failed synthetic diagnostic, a loss of required fields, unknown accounting, an ambiguous charge, or exhausted quota. Do not retry uncertain submissions or auto-launch the next batch. [Baseline specification](products/baseline_comparison_spec.json)

## Reproduce locally

Run from the repository root in PowerShell with fresh output directories. A fresh checkout contains the V4.4a outputs and Python dependencies. Full regeneration also requires the accepted V4.0–V4.3 report trees, the completed development run at `logs/crowdnav_sac/clef-mini-650k-comparative`, and the separately stored frozen protocol and scenario manifests in their original paths. The two V4.3 commands use existing numeric archives and frozen development probe reports. The V4.3 endpoint-scoring command is outside this reproduction.

~~~powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:CARDPP_JEV_SMOKE = '0'
$env:CARDPP_JEV_PARITY = '0'
$scratch = '.pytest_cache/v44a-reproduction'
New-Item -ItemType Directory $scratch | Out-Null
python -m research.gate1_v3.gate1_v4.prepare_v44a prepare --out "$scratch/judge"
python -m research.gate1_v3.gate1_v4.replay_v43 bank --out "$scratch/bank"
python -m research.gate1_v3.gate1_v4.replay_v43 prepare --out "$scratch/policies"
python -m research.gate1_v3.offline_benchmark.benchmark --role development --protocol 1c8b91bd98a605535e472f7c1dace68e9c5f9dae290bc70dc044f0045e9fd967 --verify-history --cache "$scratch/history-cache" --out "$scratch/historical_replay.json"
python -m pytest -p no:cacheprovider -q -ra --basetemp "$scratch/tests" research/tests/test_gate1_v44a_judge.py research/tests/test_gate1_v43_replay.py research/tests/test_gate1_v42_evidence.py research/tests/test_gate1_v41_partial_ranking.py research/tests/test_gate1_v4_replay.py research/tests/test_training_transitions.py research/tests/test_offline_benchmark.py research/tests/test_independent_acquisition.py research/tests/test_jev_clef.py research/tests/test_jev_prelaunch.py research/tests/test_jev_xai_budget.py research/tests/test_jev_direct.py research/tests/test_jev_hybrid.py research/tests/test_counterfactual_scoring.py research/tests/test_coverage_step7.py research/tests/test_learnability_step8.py research/tests/test_archived_reward_ports.py tests/test_dataset_gate.py tests/test_dataset_gate_fixes.py -k 'not top_two_uses_borda and not bidirectional_bias_abstention_cycles'
ruff check research/gate1_v3/gate1_v4 research/tests/test_gate1_v44a_judge.py
~~~

Future authorization-gated command shape for **Batch A**. Supply the digest explicitly approved for that batch. The V4.4a implementation is an offline preflight only. Even valid flags and digest produce NO-GO, with no transport attached. A live implementation and every batch require separate approval.

~~~powershell
python -m research.gate1_v3.gate1_v4.prepare_v44a future-live-preflight --batch A --manifest research/gate1_v3/gate1_v4/reports/v4_4a/products/planned_request_manifest.json --approved-manifest-sha256 $approvedDigest --authorize-network --authorize-evidence-transfer
~~~

The regression suite passed 201 tests in 37.83 seconds. It excludes two legacy ranking tests that run numerical fitting and skips three native learner tests. Ruff passed. The two judge preparations took 2.49 and 2.53 seconds of build time and matched across 95 files, with elapsed time differing in the resource receipt. The V4.3 bank and policy rebuild took about 110 seconds. The historical benchmark took about 45 seconds. [Regression receipt](pytest.xml) · [Resource and replay verification](verification.json) · [Changed files](changed_files.txt) · [SHA-256 manifest](manifest.sha256)
