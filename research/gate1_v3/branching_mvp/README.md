# CrowdNav H10 branching MVP

**No-Go for larger-scale collection that requires robot-conditioned human motion.** The pinned H10 configuration gives the human policy no observation of the robot. The simulator advanced the human states normally, with up to 8.596 m of displacement, and robot trajectories varied between interventions. Human trajectories were exactly equal over their common recorded steps. Turning on visibility would require a separately approved protocol and new anchors.

## Reproduce the development run

From the repository root in the existing single-environment CPU SAC H10 Python environment:

```powershell
python -m research.gate1_v3.branching_mvp.run --selection research/gate1_v3/branching_mvp/inputs/selection.json --out .pytest_cache/branching-mvp-reproduction --budget 5500 --seconds 400 --verify-order
python -m pytest research/tests/test_branching_mvp.py -q
```

Use a fresh output directory. The default horizon of 20 provides nested 1-, 5-, and 20-step views from each rollout. Use `--horizon 1`, `--horizon 5`, or `--horizon natural` for an explicit run. Natural mode stops at simulator termination or truncation and remains subject to the same budget. It was tested on an imminent natural collision. The example collection uses the bounded views.

The default interventions are `factual`, `progress`, `cautious`, `lateral`, `wait`, and `fast_progress`. The last intervention is a clearance-blind, full-speed goal-directed stress control. `low_progress` is available as an optional slow goal-directed control. These settings change the action at the anchor. Every branch in the example then uses the same cautious continuation. The historical parent trajectory is stored separately and the factual intervention is parity-checked on its first step.

## Archive schema v1

- `inputs/selection.json` identifies six existing Step 4 anchors from three development episodes. The companion source shards and anchors preserve the factual recording and reconstruction contract. Admission excludes Phase 0.6 validation and locked seed ranges.
- `example/manifest.json` binds each anchor to its source hashes, configuration, and factual parent. Branch rows record parent, seed, scenario and partition identifiers, state, observation and RNG fingerprints, intervention, continuation, stop reason, horizon metrics, actual replay and rollout costs, and shard SHA-256. Keep all descendants of each scenario and anchor together in any future partition.
- `branch-*.npz` stores compressed numeric columns for pre- and next-observations, commanded actions, applied robot velocity, raw simulator and SAC rewards, an audit reward, simulator collision flags, geometric overlap and clearance, human physical state, success, timeout, termination, and truncation. The final next-observation is the native simulator observation before any reset.
- `factual-*.npz` contains the original recorded episode in Step 3 columns, with scenario identity in the manifest. Each shard can be read with `engine.load_numeric(path, sha256)`. `engine.relabel(arrays, source)` uses the established restricted dense-reward contract. The checked-in example verifies exact offline parity against a separately evaluated audit reward on each recorded branch step.

A branch may stop on simulator termination, simulator truncation, horizon exhaustion, or an incomplete record. A horizon without a collision event supplies no evidence beyond its observed window. Native collision and post-step overlap are independently recorded. Post-step overlap can precede the native event by a transition.

## Observed outcomes

The example contains 36 branches from six anchors across three development scenarios, plus three complete factual parents. Every branch reproduced exactly in reverse execution order. The selected anchors span open navigation, close interaction, overlap, and a low-progress parent.

| Horizon | Native collision | Geometric overlap | Success | Horizon exhausted | Incomplete |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 6 | 8 | 0 | 30 | 0 |
| 5 | 8 | 8 | 0 | 28 | 0 |
| 20 | 8 | 8 | 0 | 28 | 0 |

Every native collision terminated its branch. There were no simulator truncations. At seed 6442000, offset 9, the factual and wait actions led to overlap at step 1 and a native collision at step 2. Cautious and lateral exhausted the 20-step horizon with 3.22 m and 2.92 m of goal progress, respectively. At seed 6442001, offset 46, the robot started in geometric overlap and all six interventions terminated at the first transition.

Labels compare alternatives for the same anchor, continuation, and horizon. Pareto comparisons use success, native collision, geometric overlap, minimum clearance, goal progress, and discomfort exposure, with a 0.05 m tie tolerance on distance axes. Incomplete records, unequal simulator-truncated exposures, and conflicting outcomes are uncertain. At 20 steps, the 90 pairs gave 54 directional preferences, 18 ties, and 18 uncertain outcomes. Direction refers to the left branch relative to the right branch. These outcomes are development evidence from a small selected sample. The labels are provisional and give no estimate of reward learning performance or generalization.

The generation and reverse-order verification took 17.03 seconds and used 3,396 simulator transitions. Of these, 2,256 were reconstruction replay and 1,140 were rollout, including 570 saved branch steps. The example occupies 750,079 bytes including the manifest. The reused inputs occupy 282,464 bytes. See `verification.json` for aggregate validation costs and regression results.
