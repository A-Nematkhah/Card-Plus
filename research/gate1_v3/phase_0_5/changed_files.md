# Changed files

## Implementation

| File | Change |
|---|---|
| [collision_semantics.py](../../../card_plus/dataset/collision_semantics.py) | Adds versioned collision, geometric overlap and terminal annotations without modifying archived labels. |
| [scenario_isolation.py](../../../card_plus/dataset/scenario_isolation.py) | Validates effective reset intervals, wraparound, worker offsets, and cross-role hashes. Adds a JSON-protocol CLI and reusable runner checks. |
| [provenance.py](../../../card_plus/dataset/provenance.py) | Validates learned source declarations and checkpoint SHA-256, and computes portable dataset and configuration fingerprints. |
| [collect.py](../../../card_plus/dataset/collect.py) | Requires `--sac-provenance` for new SAC/noisy SAC collections, rejects occupied episode/index destinations, verifies identities across policies, and writes provenance sidecars. |
| [crowdnav_card_sac_h10.py](../../../code_generation/self_reflection/crowdnav_card_sac_h10.py) | Adds training to the dataset/validation/test seed preflight. |
| [crowdnav_sac_h10.py](../../../code_generation/self_reflection/crowdnav_sac_h10.py) | Validates standalone train/evaluation reservations, including the resume counter. |
| [crowdnav_sac_train.py](../../../code_generation/self_reflection/crowdnav_sac_train.py) | Validates generic SAC prospective ranges in strict research or disjoint-evaluation mode. |
| [crowdnav_finalists.py](../../../code_generation/self_reflection/crowdnav_finalists.py) | Validates generic SAC finalist reservations before running. |
| [query_llm_crowdnav.py](../../../code_generation/self_reflection/query_llm_crowdnav.py) | Verifies actual Gate 1 dataset reservations in strict protocol mode before client setup. |
| [test_crowdnav_phase_0_5.py](../../../tests/test_crowdnav_phase_0_5.py) | Adds simulator timing, reward parity, seed, training provenance and digest regression tests. |

The new collection provenance declaration is version 1. For SAC it requires `schema_version`, `checkpoint_sha256`, `algorithm` (`SAC`), `policy_architecture`, `training_seed`, `training_steps`, `training_partition` (a Reservation with train phase, seed, start_case, resets, case_size, optional workers), `environment` (including human_num and randomization), `observation_schema_version`, `action_schema_version`, `simulator_revision`, `repository_revision`, and `dependencies`. `reward_source_sha256` is nullable. Declare the real history. An archive with unknown training provenance is ineligible as a source for new research collection. Use only trusted checkpoint files. The collector verifies identities and records caller-supplied metadata with its evidence level.

## Phase 0.5 outputs

Eleven requested reports and one supporting evidence script in this directory. The heuristic smoke wrote only inside the ignored pytest cache. The production score, simulator dynamics, reward ABI, historical datasets, saved runs, and Phase 0 reports were preserved. The pre-existing LAST_LOGPATH modification and untracked data/runs remain outside this work.
