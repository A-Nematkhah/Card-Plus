# Compact real evidence examples

These excerpts were decoded locally from the sealed projections. Candidate IDs are abbreviated. The packet dictionaries, full UTF-8 reward source, and provenance references are in the products. The identity crosswalk is audit-only. These excerpts use no endpoint observations.

## E1 at 10k

| Candidate ID suffix | Learner seed | Training steps | Episodes | Successes | Native collisions | Timeouts |
|---|---:|---:|---:|---:|---:|---:|
| 9f9ebf | 22000000 | 1000 | 30 | 0 | 28 | 2 |
| 9f9ebf | 22000000 | 5000 | 30 | 0 | 20 | 10 |
| 9f9ebf | 22000000 | 10000 | 30 | 0 | 18 | 12 |
| 9f9ebf | 24000000 | 1000 | 30 | 0 | 29 | 1 |
| 9f9ebf | 24000000 | 5000 | 30 | 0 | 13 | 17 |
| 9f9ebf | 24000000 | 10000 | 30 | 1 | 19 | 10 |
| 6dd672 | 22000000 | 1000 | 30 | 0 | 30 | 0 |
| 6dd672 | 22000000 | 5000 | 30 | 0 | 25 | 5 |
| 6dd672 | 22000000 | 10000 | 30 | 0 | 19 | 11 |
| 6dd672 | 24000000 | 1000 | 30 | 0 | 24 | 6 |
| 6dd672 | 24000000 | 5000 | 30 | 0 | 17 | 13 |
| 6dd672 | 24000000 | 10000 | 30 | 0 | 14 | 16 |
| f14864 | 22000000 | 1000 | 30 | 0 | 24 | 6 |
| f14864 | 22000000 | 5000 | 30 | 0 | 15 | 15 |
| f14864 | 22000000 | 10000 | 30 | 0 | 10 | 20 |
| f14864 | 24000000 | 1000 | 30 | 0 | 23 | 7 |
| f14864 | 24000000 | 5000 | 30 | 0 | 19 | 11 |
| f14864 | 24000000 | 10000 | 30 | 2 | 18 | 10 |

## Semantic and counterfactual fields

The candidate ending in `9f9ebf` has an observed coordinate-frame defect. Its velocity term uses absolute world goal position where a goal-minus-robot direction is required. Its causal effect on training remains unmeasured.

An archived same-state witness has a 20-step horizon. Native success is recorded at 16 and 15 on the two branches. Each branch has zero native collisions and zero geometric overlap rows. Common exposure is 15 steps, event-free exposure is 14, and strict event-free exposure is 13. The native-event asymmetry flag is true. This limits what the return difference says about reward preferences under equal exposure.

## E2 ablation

The source, semantic summary, offline packets, and witness values match E1 exactly after decoding. The screening and learning references are null. The shared dictionary is built from E2 packets only. The online ablation also removes online coverage and checkpoint provenance.
