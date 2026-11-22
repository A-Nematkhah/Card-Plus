# Repository maintenance audit

The checked-out research workflow combines an upstream CARD implementation, CrowdNav-specific experiment code, three simulator source trees, and versioned experimental artifacts. The initial regression baseline was 149 passing tests and 20 warnings in the existing Windows Python environment.

| Priority | Finding and rationale | Change and verification |
|---|---|---|
| High | A corrupt LLM response caused the training CLI to exit successfully. A direct pickle write could replace a complete artifact with an incomplete one. | Publish query, response and step checkpoint files by same-directory replacement. Fail visibly on unreadable responses. Exercise the real training entry point with a corrupt artifact and verify that a failed write preserves the previous file. |
| High | A run interrupted after writing its training checkpoint could restart without registering the trained reward. This can exclude the run from finalist selection. | Reconstruct a missing archive entry from the saved training checkpoint. Leave existing archive entries alone on checkpoint resume. Verify recovery through the training CLI. |
| Medium | PPO serialized the same evaluation matrix in two places. Legacy imports and installer packages had no consumer in CARD. | Keep the trainer as the writer. Remove unused code and direct installer dependencies after checking imports, configuration and scripts. Preserve environment-registration imports and vendor dependency files. Verify with Ruff and the regression suite. |
| Medium | The README described the legacy benchmarks first and gave little context for the active CrowdNav path. | Document responsibilities, configuration and the path from reward generation through held-out evaluation in the README. Retain the benchmark-specific recipes. |
| Low | The dataset CLI help failed on Windows code page 1252. | Use plain text in the option description and verify the actual CLI in a subprocess with that encoding. |

The on-disk pickle schema and benchmark protocols are compatible with the prior workspace. Run artifacts, simulator trees, presets, Git history and model checkpoints are retained. Local credentials are ignored. The runner suppresses the proxy value in its startup output because it can contain credentials.

## Remaining technical debt

- The CrowdNav entry point delegates to separate step orchestration, training, feedback, and checkpoint modules. The checkpoint reader still accepts earlier reports with missing optional fields.
- New CrowdNav responses atomically store the chosen reward and Coder history together. The runner repairs reward files from that response, and a completed step checkpoint can recreate its archive entry. An older run with a missing response and existing training artifacts still requires recovery of the original response before it can safely continue.
- The vendored benchmarks have separate dependency constraints. The legacy installer and a clean-environment dependency resolution need separate verification before changing native or scientific package versions.
- The archived PPO/GST H20 finalist reward is compatible with the numeric compiler after adding support for local component dictionaries and bounded literal powers. Other archived rewards may still use unsupported syntax. The H20 checkpoint was verified with a short held-out rollout using its original reward.
