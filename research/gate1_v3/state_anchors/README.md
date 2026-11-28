# Step 4 — Exact state anchors for flat SAC H10

## Capture and verify

Anchors are off by default. The opt-in package runner writes them under `anchors/` next to its permanent Step 3 `transitions/` archive. Use a separate, approved H10 training output directory and training seed. For example, a short run can capture selected episode offsets and terminal states:

```powershell
python -m research.gate1_v3.transition_recording.package_runner --out logs/h10-anchors --seed 6449000 --steps 150 --torch-threads 1 --anchor-steps 0 12 36 --anchor-terminal
python -m research.gate1_v3.state_anchors.anchors --archive logs/h10-anchors/transitions --anchor <ANCHOR.json.gz> --torch-threads 1
python -m research.gate1_v3.state_anchors.smoke --out .pytest_cache/anchor-verification
```

`--anchor-every N` selects periodic zero-based episode offsets. `--anchor-clearance X` selects states where the signed pre-step distance to a pedestrian is at or below X meters. Inspect or verify only committed archive content. Supply the identical `--reward-file` when the archive uses a generated reward. Multiple anchor paths can be verified in one CLI process. Resume with the same anchor settings as at creation.

The Python `reconstruct(path, archive, reward_source=None)` context manager yields a verified H10 environment at the original pre-transition or terminal state, the anchor document, the factual archive row, and the final transition result for terminal records. A terminal record is for inspection. `verify` separately applies the original command for a pre-transition record and checks the output. The context restores the caller's process RNG when it exits. Do not nest or run reconstruction concurrently with training in the same process, since CrowdNav uses NumPy's process-global stream.

## Reconstruction contract

Each compressed record is named by the SHA-256 of its uncompressed payload. The record references the permanent archive's run, episode and contiguous command history, and stores the starting case/counters, effective seed and initial simulator fingerprint. Static environment configuration, Python and dependency versions, simulator source and native RVO2 binary are checked. Robot and human poses, velocities, goals, radii, simulator time and counters, flat observation, elapsed wrapper steps, policy history, and exposed RVO2 state are witnessed. The sampled ORCA neighbor distance is verified as dynamic state because construction and reset modify it.

As in the verified checkpoint path, reconstruction uses a fresh environment, restores the initial case and replays commands to rebuild native ORCA. At each replay step it restores that step's captured NumPy MT19937 state. This accounts for learner-side draws from the same stream between simulator steps. The anchor also preserves Python, Torch CPU, and supported independent Gym RNGs. Every factual transition in the prefix is checked against the archive, including native reward, SAC reward, termination/truncation, geometry, and applied velocity. The original next command must match the recorded observation, rewards, flags, post-step physical and policy state and post-step RNG exactly. A terminal record is reconstructed through the terminal transition before SB3 auto-reset.

## Limits

Exactness applies to the pinned single-environment CPU H10 setup on which the tests ran. This mechanism rebuilds native internal state through factual replay and checks its public witnesses and subsequent behavior. It does not serialize the private C++ object or establish exactness across native builds, different simulators, augmented observations or stochastic CUDA. It is not a learner checkpoint. A pre-transition anchor requires its factual successor to be committed. After checkpoint resume, a partial episode is left uncaptured until the next reset because the beginning of its per-step RNG history was not observed by the new capture instance. Previously committed anchors remain verifiable. Older transition-only datasets lack the required observed RNG witnesses. Uncommitted and incompatible records fail closed.

Long prefixes repeat some data across anchor records. Use sparse selection and budget new collection separately. The current reader streams the archive up to each requested factual prefix. It neither creates branches nor adds new Gate 1 behavior.
