# SAC H10 training transition recording

This opt-in research entry point records flat, deterministic CPU SAC H10 training. It reuses the existing reward wrapper and the tested single-environment exact checkpoint helper. The existing plain SAC CLI, pilot runner, frozen pilot protocol, and Gate 1 are unchanged. Without `--record-transitions`, the entry point delegates to the original SAC CLI.

## Usage

The following examples use a small fixed horizon. Select a distinct output directory and an approved seed for a new experiment. The recorded entry point schedules checkpoints and training only.

```powershell
python -m research.gate1_v3.transition_recording.runner --record-transitions --out logs/h10-recorded --seed 6200000 --steps 200 --until 120
python -m research.gate1_v3.transition_recording.runner --record-transitions --out logs/h10-recorded --seed 6200000 --steps 200 --resume
python -m card_plus.dataset.transition_archive logs/h10-recorded/transitions
```

For a learned reward, pass the same `--reward-file PATH` on both invocations. To relabel the active trajectory with that source and compare to the stored SAC reward at float32 precision:

```powershell
python -m card_plus.dataset.transition_archive logs/h10-recorded/transitions --reward-file PATH
```

For other rewards, mismatch counts describe different reward values on the same behavior. The Python `iter_shards(Path(...))` streams verified numeric columns, and `relabel_shards(Path(...), source)` yields each active batch and its new float64 rewards. The restricted executor uses the recorded previous observation for every transition, including the first row of an episode or shard.

## Contract and recovery

- Schema 1 uses compressed, pickle-free NumPy shards. Rows contain the two exact float32 reward observations, command action, applied holonomic velocity, raw simulator reward, float32 SAC reward, terminated/truncated, success, timeout, simulator collision, geometric overlap and physical minimum clearance. The episode ID is the training step at the start of the episode. Scenario identity consists of case and effective seed plus the configured run namespace in the manifest.
- The hook runs inside the actual training environment step before the vector auto-reset. The returned terminal observation is stored directly. Collision flags use the simulator's pre-integration event semantics, while overlap uses strict negative post-step clearance over all pedestrians.
- A single writer buffers up to `--shard-size` rows (default 1024). The writer publishes each shard atomically, then atomically updates the SHA-256-linked manifest. Readers verify digests, schema and contiguous steps with `allow_pickle=False`. Checkpoints flush pending rows and publish a separate link binding the model checkpoint digest to the archive cursor. Set `--checkpoint-every` for the desired recovery interval. All published checkpoint and replay artifacts are retained.
- A normal exit or Python exception flushes pending changes. A hard process or machine interruption can lose the in-memory batch, or leave an unindexed shard if interrupted between shard and manifest publication. Such bytes remain on disk. A checkpoint interrupted before its link does not become a resume target. Resume starts from the linked checkpoint, or step zero if none was published. Already durable rows beyond that checkpoint are retained as superseded. The default reader exposes a single contiguous active history. Use `iter_shards(..., include_superseded=True)` for attempted rows and shard lineage. Recorded checkpoint objects are trusted local artifacts even though the transition reader itself uses numeric shards.
- The same training horizon, seed, reward source, recorded implementation and runtime are required for resume. This path supports single-environment CPU SAC H10 with the verified checkpoint stack. It does not provide a generalized full simulator state snapshot. Bitwise parity claims are limited to the tested CPU/software configuration.

## Bounded verification

```powershell
python -m pytest research/tests/test_transition_archive.py -q --basetemp .pytest_cache/transition-tests
python -m research.gate1_v3.transition_recording.measure --out .pytest_cache/transition-timing
python -m research.gate1_v3.offline_benchmark.benchmark --verify-history --out .pytest_cache/transition-legacy.json
```

The timing command runs three paired 512-transition tests on each recorder setting. It uses one CPU thread, a small replay buffer and batch, production H10 dynamics and real SAC updates. Timings include recording and compression but exclude model construction and checkpoint I/O. Storage and reading rates depend on shard size, host and workload.

## Supplied Step 3 package integration

Use this separate opt-in entry point for the supplied package format. Its manifest and checkpoint token differ from the local lineage format above. Use a fresh output directory and the same reward, seed, horizon, shard size and runtime on resume.

```powershell
python -m research.gate1_v3.transition_recording.package_runner --out logs/h10-package --seed 6460000 --steps 125 --until 110 --shard-size 16 --torch-threads 1
python -m research.gate1_v3.transition_recording.package_runner --out logs/h10-package --seed 6460000 --steps 125 --shard-size 16 --torch-threads 1 --resume
python -m card_plus.dataset.training_transitions logs/h10-package/transitions
python -m research.gate1_v3.transition_recording.measure --package --out .pytest_cache/package-timing
```

The package uses zero-based training and episode indices, scenario IDs, float64 storage for the originally observed float32 observations and actions, separate applied holonomic velocity, and signed post-step clearance. The stored SAC reward corresponds to the learner's float32 reward buffer, widened exactly to float64 for storage. The reader and relabel function use the supplied format and the existing restricted CARD executor.

At each checkpoint, the writer flushes the archive, then a separate atomic link binds the verified model/replay/environment checkpoint to the archive's exact manifest token. The package rejects any mismatch, including a committed archive that advanced past the linked checkpoint after an interruption. Keep that archive as incomplete evidence and review recovery before any new lineage. A Python exception discards the uncommitted buffer for this format. Clean close retains an incomplete episode without creating a terminal event. File contents are fsynced before publication. Windows does not provide directory fsync through this implementation. The package reader must be consumed completely for whole-archive verification.

The bounded performance test uses stock H10 dynamics and actual SAC updates, and separately times checkpoint publication including an archive flush. Its replay buffer is smaller than a production buffer. Use measured storage rates from the [package verification](package_verification.json) with that workload in mind.
