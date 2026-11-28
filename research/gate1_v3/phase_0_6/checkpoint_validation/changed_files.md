# Changed files for checkpoint validation

- Added [pilot_checkpoint.py](../pilot_checkpoint.py) with pilot-only save, replay reconstruction, restore, and isolated evaluation.
- Added [checkpoint_smoke.py](../checkpoint_smoke.py) with fresh subprocess pairs and exact traces.
- Added [pilot_manifest.py](../pilot_manifest.py) and [pilot_run.py](../pilot_run.py) for actual pilot preflight, ledger and staging after successful checkpoint verification.
- Added [pilot_analysis.py](../pilot_analysis.py) for per-seed Wilson intervals, scenario-paired bootstrap and plots.
- Added [test_crowdnav_pilot_checkpoint.py](../../../../tests/test_crowdnav_pilot_checkpoint.py) for explicit checkpoint failures.
- Added the requested checkpoint validation documents here, and updated Phase 0.6 status and machine-readable evidence. Prior preflight and decision versions were copied to sibling files before update.
- No legacy runner, simulator, generated reward, historical data or frozen preregistration file was edited in this resolution.
