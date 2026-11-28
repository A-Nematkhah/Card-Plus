# Experimental CARD++ SAC H10

The opt-in entry point is the existing dedicated runner. Its five rounds, five accepted slots per round, four attempts per slot, 150k Gate 2 budget, two finalists at 1M steps, 50k checkpoint cadence and 100-case evaluation defaults remain the same. Gate 2 still ranks validation success, then lower collision, then round. Gate 3 continues the two finalists and uses the existing validation ordering to choose the winner. Its separate test panel in this profile is development-only.

## Gate 1 data flow

- The query stage still uses the production reward converter, Coder prompts, response persistence and bounded candidate loop. Experimental validation runs on the restricted numeric executor and audited recorded inputs. It checks errors, nonfinite values, float32 storage range and the observation/action contract.
- The narrow hard behavior rule needs an actual native goal arrival and collision from the same verified anchor, identical observed duration and shared continuation. A strictly higher discounted return for the collision on that direct contrast is a verified failure of the specified reward ordering. The current archive has zero such contrasts. Unequal or censored trajectories supply diagnostic evidence.
- The original and balanced trajectory data supply separate legacy_effective and v2 shadow metrics and ranks. Synthetic probe findings, Step 5 original CPS, Step 7 Safety-CPS, Progress-CPS and Goal-CPS, horizon and uncertainty support, and Step 8 reward signal statistics remain diagnostic. The optional SAC-target module uses the existing archived smoke checkpoints and reports missing evidence.
- V3 records invalid, witnessed violation, eligible with warnings, and eligible without warnings. Seeded selection samples uniformly from the eligible records in stable source-hash order. The optional legacy selection policy ranks the same eligible shortlist by the primary legacy composite. Scores and warnings never substitute for validation. An underfilled shortlist is recorded explicitly. With zero eligible rewards the run stops. Eligibility supplies no guarantee of safety or learnability.
- Per-attempt records hold mapped source, model response, prompts or failure, decision, diagnostic evidence and feedback. The bound winner hash and its evidence are checked before training. The next round receives the existing Gate 2 feedback and the V3 report text.

## Configuration and preflight

Run from the repository root. This command checks the scenario reservations and budgets without launching the run.

```powershell
python -m code_generation.self_reflection.crowdnav_card_sac_h10 --dataset results/datasets/crowdnav_ds_h10_balanced --gate1-v3-config research/gate1_v3/experimental_run.v1.json --out logs/crowdnav_sac/cardpp-v3-dev --val-seed 28000000 --test-seed 29000000 --check-only
```

The actual entry point after explicit approval is:

```powershell
python -m code_generation.self_reflection.crowdnav_card_sac_h10 --dataset results/datasets/crowdnav_ds_h10_balanced --gate1-v3-config research/gate1_v3/experimental_run.v1.json --out logs/crowdnav_sac/cardpp-v3-dev --val-seed 28000000 --test-seed 29000000 --authorize-experimental-run
```

The two learner seeds are 22,000,000 and 24,000,000. The validation and final development effective seeds begin at 28,000,000 and 29,001,000. The checks reject overlaps with train, offline evidence, the frozen pilot and prospective reservations. Omitting the V3 configuration invokes legacy mode. The CLI accepts the existing candidate/retry budgets, training and evaluation schedules, dataset, optional LLM model name and output directory. The default provider model matches the existing runner and uses `XAI_API_KEY` at execution. The JSON controls selection, seeds, research modules, recording, anchor cadence, shard size and run ceilings. V3 copies its settings into the run directory and rejects changes on resume.

The bounded integration test substitutes a mock for the LLM, runs native SAC and uses development scenarios. Its measured results are in [the preflight report](experimental_preflight.v1.json).

```powershell
$env:CARDPP_V3_LIVE_SMOKE = "1"
python -m pytest research/tests/test_experimental_pipeline.py -q --basetemp=.pytest_cache/cardpp-v3-live
Remove-Item Env:CARDPP_V3_LIVE_SMOKE
python -m pytest tests research/tests -q
python -m ruff check card_plus code_generation scripts tests research
```

## Recording and recovery

The verified profile uses one process per learner trial in sequence, with SB3 SAC MlpPolicy, raw reward, CPU two threads and the same stock H10 environment. It connects the existing Step 3 writer and Step 4 anchor recorder to the actual train environment and uses the exact continuation helper with a fixed 1M schedule horizon. Every checkpoint links durable transition shards, model, replay and learner state. The experimental runner also records the active episode's pre-step NumPy states in a compressed, checksummed sidecar bound to the archive cursor. SAC replay sampling consumes the global NumPy RNG between simulator steps. The sidecar restores these pre-step states during action replay, and the existing checkpoint verifies the reconstructed simulator and restores the learner RNG. Validation receives a fresh environment and restores live training RNG. The development final evaluator stores model-bound per-case results and reuses them on resume.

The run directory stores generation and feedback files, per-attempt Gate decisions, training transition archives, anchors, CSV optimization segments, checkpoint manifests, per-case outcomes and reward/configuration/model hashes. The development reward-performance registry is written as `experimental_registry.json`. It is separate from the historical registry and cannot be treated as a confirmatory cohort.

Add `--resume` with identical settings after an interruption. Completed response artifacts are repaired and reused. Completed evaluation reports must match their model hash. A committed checkpoint whose evaluation was interrupted can be re-evaluated from the verified learner state. An incomplete generation round with no committed response stops for inspection, preventing automatic repeat charges. The permanent archive rejects a stream that got ahead of its committed learning checkpoint. Retain both artifacts for inspection if a worker failed between commits. Failed worker attempts retain resource reservations, including an allowance for reconstruction replay. The supplied profile enables recording. Plain V3 mode offers the existing unrecorded learner, with conservative attempt reservations and narrower recording evidence.

## Resource estimate

The default schedule requires 4.90 million learning transitions. Its cap of 5.00 million additionally allows checkpoint reconstruction and limited failed attempts. The separate evaluation ceiling is 2.04 million transitions, based on 200 steps per episode. The run has a persisted wall deadline of 40 hours and up to 100 generation attempts under the existing Coder limits. These are planning caps, not measured full-run costs.

Allow roughly 20–34 hours serial using archived comparable CPU rates. Reserve roughly 30–40 GB of disk for compressed replay and models at every scheduled checkpoint, permanent numeric shards and anchor captures. Actual storage varies with episode length, reset frequency and compression. Anchor recording can materially exceed transition-only overhead in short collision-heavy episodes. Neither full-scale write throughput nor an external provider call was exercised during preflight.

## Scope

The experiment tests engineering operation and yields new development observations. The existing panels, censored branch coverage and non-reactive human behavior cannot show which reward is safe or will learn better. The guarded launch command is for a later authorized run. Step 9 prospective stages and Phase 0.6 are separate.
