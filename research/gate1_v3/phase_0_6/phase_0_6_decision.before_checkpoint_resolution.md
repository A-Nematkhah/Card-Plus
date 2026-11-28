# Phase 0.6 decision after protocol amendment

**NO-GO at mandatory preflight. No pilot training started.**

The amendment resolves the protocol conflict. The design now fixes R0 at 50% success or higher and 10% collision or lower, and R1 at 20% success or higher and 10% collision or lower, each independently per learner seed. Both rewards must pass at 200k for early completion. Otherwise all four continue to 500k within the nine-hour ceiling. The design is hashed and the previous draft is preserved byte for byte. [Frozen design](pilot_preregistration.json) · [SHA-256](pilot_preregistration.sha256) · [Previous draft](pilot_preregistration.draft.json)

## Blocking finding

The current SAC checkpoint stores the SB3 model, replay buffer and JSON report. The report contains the next training case, but the checkpoint does not save the live simulator or vector-environment state, current episode position, or action-sampling and global RNG states. On resume, the runner constructs a fresh environment, sets its next training case, and calls SB3 load. The installed SB3 default force_reset is true, which clears the saved last observation and causes the next learn call to reset the environment. At a mid-episode checkpoint this discards the remainder of the live episode and changes the next transition. SB3 does persist the policy, actor/critic optimizer state and automatic entropy state. Those components and the replay buffer do not establish exact continuation. The runner also deletes previous replay buffers after later checkpoints. [SAC checkpoint and resume source](../../../code_generation/self_reflection/crowdnav_sac_h10.py)

The amendment explicitly requires a stop for review when exact continuation is unsupported. No training, checkpoint resume smoke requiring learner updates, final evaluation access, or rollout was performed. No change to simulator dynamics, Gate scoring, or production code was made. Other outstanding preflight checks, including fresh manifests, live ledgers, full regressions and current resource certification, remain pending. There are no new stage results or plots. [Preflight evidence](preflight_report.json)

| Blocker | Status |
|---|---|
| Collision semantics | RESOLVED in Phase 0.5 |
| Scenario isolation | PARTIALLY RESOLVED. The protocol reserves final cases; fresh prospective manifests and observed ledger are pending. |
| Dataset and checkpoint provenance | PARTIALLY RESOLVED. Historical identities remain auditable; exact live-state checkpoint lineage is unsupported. |
| Environment and learner feasibility | PARTIALLY RESOLVED. The one-seed historical standard-reward reference remains the available evidence. |
| Dense-progress reference suitability | UNRESOLVED under the paired protocol. |

The smallest path to review is a separately verified continuation implementation. A pilot-specific checkpoint would need to capture live model, replay, optimizer, simulator and wrapper state and restore RNGs at the correct boundary. A short deterministic split-run test should compare post-resume transitions, scenario resets, replay writes and model/optimizer states against uninterrupted execution. The mandatory preflight still needs to pass before launching any four-trial pilot.
