# Phase 0.5 decision

**NO-GO pending approved feasibility pilot.** The Phase 1 stop remains binding.

| Blocker | Status | Evidence and condition |
|---|---|---|
| Collision correctness and event semantics | **RESOLVED** | Pre-integration event sampling and post-integration observations explain the archived offset. Both the positive and negative geometry cases are reproducible. The diagnostic contract keeps event and overlap separate. Future branches must carry both and preserve censored tail geometry. |
| Scenario isolation and dataset provenance | **PARTIALLY RESOLVED** | Prospective entry-point checks reject effective overlaps, accept optional scene identities, and bind new collection fingerprints to learned checkpoint bytes. Historical actual reset ledgers and source-policy training/checkpoint identities are incomplete. Fresh five-role manifests, matching evaluator configuration and actual reset ledgers must still be frozen and reconciled. |
| Online evaluation feasibility | **UNRESOLVED** | The standard simulator reward reached 95% validation success at 500k on one archived seed. Task C's dense reference reached 2% under a different protocol. A fixed, paired reference pilot is needed. Candidate discrimination or a reliably feasible oracle remains unproven. |

## Before and after

- Event interpretation moved from a suspected one-transition mismatch to a tested documented simulator convention. All 30 historical legacy scores and all five offline views reproduced exactly. No archived transition was changed.
- H10 preflight now includes training and catches overlaps before outputs are created. The generic final evaluator's documented effective start was corrected from 2001 to 3001. Its legacy in-training validation still shares train seed 2001 when strict/offset mode is disabled. Research use requires a separate reservation plan.
- New collection records checkpoint and configuration fingerprints, and actual initial observation and physical state hashes. Historical unknown hashes remain explicit null values.
- The revised success target, safety margin and statistical analysis plan are provisional. Progress remains secondary. [Revised preregistration](evaluation_preregistration_v2.json)

## Verification and cost

291 tests passed, zero final failures or skips. Ruff passed. The initial targeted run had eight fixture/serialization assertion failures that were corrected and included in the final passing run. Explicit new evidence used 654 simulator steps, plus four heuristic collection steps. The test suite also includes a separate deterministic archive replay. No training, paid LLM calls, commits, pushes, or Phase 1 implementation took place. [Regression evidence](regression_report.json)

## Approval requested

Approve the proposed feasibility pilot separately before starting training. It compares the standard simulator reward and the archived dense-progress reference over two seeds and 100 shared validation cases. Evaluate at 200k steps per trial, continuing to 500k only if the first stage misses the prespecified signal. The maximum is 2.0M training transitions, 800 evaluation episodes and 160k evaluation transitions. Using the archived two-thread CPU throughput, the estimate is 2.87 hours serial at the first stage or 7.15 hours if both stages run, excluding checkpoint I/O, startup and contention. The protocol also needs approval of the provisional 20% success floor, 10% collision ceiling, and resource limits. This approval would authorize only the pilot and its required preflight; Phase 1 requires its own decision and approval. [Pilot proposal](feasibility_pilot_proposal.json)
