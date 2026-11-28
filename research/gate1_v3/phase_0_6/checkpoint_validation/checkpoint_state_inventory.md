# Pilot checkpoint state inventory

The pilot runs SB3 2.9.0 plain CPU SAC with one DummyVecEnv and Monitor around flat H10. The checkpoint boundary follows the transition, replay insertion, and gradient update. DummyVecEnv auto-resets on a terminal transition before this boundary. A checkpoint at that boundary therefore contains the next scenario and an empty action prefix, while it also preserves the just-finished terminal buffer and flags.

| State | Source and treatment |
|---|---|
| Actor, critics and targets | SB3 policy state, compared as exact parameter fingerprints. |
| Actor/critic optimizers and entropy | SB3 SAC explicitly saves actor/critic and entropy optimizer state and log alpha. State fingerprints and loss logs match exactly. |
| Replay buffer and sampling | SB3 saves contents, position and full flag separately. The smoke traces fingerprints for all populated arrays, including timeouts and successors, and captures the exact replay row indices. |
| Counters and schedules | SB3 timesteps, updates, episodes, last observation and progress fraction are saved. The pilot loop uses the same frozen cumulative horizon across stages. Constant LR and no action noise, SDE, external callback or VecNormalize are supported. |
| Process RNG | Save Python random, NumPy global and Torch CPU states. Restore after the last construction or replay operation. The CPU-only pilot rejects CUDA continuation. |
| Independent generators | Explicitly preserve Gymnasium environment, action and observation RNGs, model spaces, and optional legacy inner Gym RNGs. SB3 action sampling during warmup uses its action space. The current simulator seeds NumPy global at reset. |
| Native environment and ORCA | Reconstruct the exact current reset case and replay its commands through unmodified CrowdNav. Every human ORCA policy owns a native RVO2 simulator and `last_state`. Replaying rebuilds native internal state and uses the same goal-change RNG stream. Physical agent/state and last observation must match before proceeding. A post-restore continuation trace verifies hidden state effects beyond visible position equality. |
| Episode and wrapper | Save Monitor rewards, episode counters and reset state, vector observations, reward/done/info buffers, reset info, pending seeds/options and latest action. Preserve previous flattened observation via replay and compare it to SB3's saved current observation. Monitor timing is instrumentation and naturally differs across paths. No time-based training callback is enabled. |
| Evaluation | Separate validation environments only. Preserve global RNG and policy mode, check the live simulator, and compare post-evaluation training to an uninterrupted control. |

Replay is bounded to one episode prefix. Construction in the fresh process may consume randomness and reseed SB3; restoring generator states last removes that effect. The checkpoint requires exact file digests, identity, version, schedule and counters. It loads only trusted checkpoints written by this pilot. Legacy runner files were not modified for this resolution.
