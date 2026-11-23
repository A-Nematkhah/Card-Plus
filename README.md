# CARD: A Large Language Model-Driven Reward Design Framework via Dynamic Feedback for Reinforcement Learning (KBS 2025)

Code for paper "A Large Language Model-Driven Reward Design Framework via Dynamic Feedback for Reinforcement Learning" [[KBS 2025]](https://www.sciencedirect.com/science/article/pii/S0950705125011104) [[arXiv]](https://arxiv.org/abs/2410.14660)

CARD can automatically design the reward functions throughout the entire process without human intervention. Through reward introspection, CARD can timely detect whether it has deviated from the optimization objective and skip unnecessary RL training. This reduces token consumption and RL training costs, resulting in more efficient iterative improvement of reward functions while ensuring similar or better performance. The illustration of our method can be found below.

![CARD pipeline](figs/card.png)


## Repository layout

| Path | Responsibility |
|---|---|
| `code_generation/self_reflection/` | Experiment runners, LLM prompts and generation, simulator adapters, PPO training, and finalist evaluation |
| `code_generation/post_process/` | Convert generated reward code into the benchmark's observation interface |
| `card_plus/` | Feedback, trajectory checks, reward history, rollback, and experiment configuration |
| `card_plus/dataset/` | Record, load, and score fixed CrowdNav trajectories and select reward candidates |
| `CrowdNav_Prediction_AttnGraph/`, `Metaworld/`, `ManiSkill2/` | Simulator and benchmark source trees |
| `results/`, `logs/` | Versioned experiment artifacts and local working logs, respectively |
| `tests/`, `install/` | Repository regression tests and environment setup or diagnostics |
| `scripts/` | Thesis ablation and reporting commands |
| `research/` | Standalone calibration, reward zoo, and coefficient experiments with their tests |

The CrowdNav PowerShell runner first writes a query file. In each round, **Gate 1** generates reward code with the LLM and optionally screens it against a fixed dataset. **Gate 2** trains the policy on the selected reward for a short budget and saves the checkpoint and feedback for the next query. After the rounds finish, **Gate 3** continues training the top candidates from their short checkpoints and evaluates the winner on held-out scenarios. PPO finalist evaluation defaults to test seed 0 and checks that the effective scenario seeds are separate from training. [Evaluation protocol](CARD_PLUS_NOTES.md#ppo-finalist-evaluation-seeds)

### Self-reflection module map

Names below are relative to `code_generation/self_reflection/`.

| Role | Modules and commands |
|---|---|
| Meta-World | `metaworld_exp.py`, `metaworld_exp_one_step.py`, `query_llm_metaworld.py`, `run_drawer_open_card.ps1`, `record_drawer_gif.py`, `benchmark_prompt/metaworld_prompt.py` |
| ManiSkill | `maniskill_exp_one_step.py`, `query_llm_maniskill.py`, `benchmark_prompt/{panda,mobile_panda,mobile_dual_arm}_prompt.py`, `benchmark_prompt/maniskill_common.py` |
| CrowdNav PPO | `crowdnav_exp_one_step.py`, `crowdnav_step.py`, `crowdnav_training.py`, `crowdnav_feedback.py`, `crowdnav_run_state.py`, `crowdnav_ppo_train.py`, `crowdnav_pp_env.py`, `crowdnav_gst.py`, `crowdnav_baseline.py`, `crowdnav_finalists.py`, `run_crowdnav_card.ps1` |
| CrowdNav SAC-H10 | `crowdnav_sac_h10.py`, `crowdnav_card_sac_h10.py`, `crowdnav_sac_train.py`, `run_crowdnav_sac_h10.ps1` |
| Shared CrowdNav | `crowdnav_exp.py` (task instructions and reward mapping), `crowdnav_env_utils.py`, `crowdnav_observation.py`, `query_llm_crowdnav.py`, `benchmark_prompt/crowdnav_prompt.py` |
| Shared Coder and RL utilities | `__init__.py`, `query_llm_common.py`, `generation.py`, `utils.py`, `torch_compat.py`, `benchmark_prompt/common_prompt.py` |
| CrowdNav reporting and developer commands | `crowdnav_cost_report.py`, `crowdnav_results.py`, `sync_crowdnav_progress.ps1`, `plot_crowdnav_run.py`, `record_crowdnav_gif.py`, `_bench_ppo_speed.py`, `_bench_device_split.py`, `bench_crowdnav_fps.py` |

## Dependencies

CrowdNav uses the bundled CrowdNav++ tree, Python-RVO2, PyTorch, Gym and the CARD Python libraries. Run `python -m card_plus.dataset --help` to inspect the offline tools and the test command below to check the installed environment. `CARD_PYTHON` can point the PowerShell runner to a prepared interpreter. The default runner uses constant-velocity predictions. Set `CARD_GST=1` to enable the neural predictor and make the GST checkpoint available.

The default CrowdNav runner uses the xAI client. Set `XAI_API_KEY`, or configure a local ignored `xai_keys.json` using `XAI_KEYS_PATH`. Azure model names use the optional LangChain Azure client and its Azure credentials.

### Legacy Meta-World and ManiSkill2 setup

Run the Linux installer from the repository root in a dedicated environment. It installs the CUDA 11.3 PyTorch stack and both simulator packages, and downloads ManiSkill assets.
```shell
# conda
conda create -n card python=3.8
conda activate card
# set up environment
bash install/install.sh
```

## How to run

CARD optimizes the reward function through an iterative process. In the implementation, two parts of the code need to be executed repeatedly.

### Meta-World
1. Setup (step=0)
```shell
cd CARD/code_generation/self_reflection/
python metaworld_exp_one_step.py --exp_name card --task_name "door-unlock-v2" --llm_model_name "gpt-4-1106-preview" --temperature 0.7 --eval_freq 16_000 --train_max_steps 1_000_000 --train_seed_num 1 --n_eval_episodes 10 --use_return_check --threshold 0.8 --step {step}
```
This process generates a file named `rl_query_code_{step}.pkl`.

2. Reward Design (step=0)
```shell
python query_llm_metaworld.py --rl_question_file_path {rl_question_file_path}
```

`rl_question_file_path` is the path of file `rl_query_code_{step}.pkl`. This process generates a directory `log_path` of the form `./logs/.../code_{step}`.

3. Reward Introspection and Reward Improvement (step=1)
```shell
python metaworld_exp_one_step.py --exp_name card --task_name "door-unlock-v2" --llm_model_name "gpt-4-1106-preview" --temperature 0.7 --eval_freq 16_000 --train_max_steps 1_000_000 --train_seed_num 1 --n_eval_episodes 10 --use_return_check --threshold 0.8 --step {step} --log_path {log_path}
```
This process generates a file named `rl_query_code_{step}.pkl`.

4. Reward Design (step=1)

The instructions are the same as "2. Reward Design (step=0)", just replace `step`.

5. Reward Introspection and Reward Improvement (step=2)

The instructions are the same as "3. Reward Introspection and Reward Improvement (step=1)", just replace `step`.

6. Repeat the above iterative process...


### ManiSkill2
1. Setup (step=0)
```shell
cd CARD/code_generation/self_reflection/
python maniskill_exp_one_step.py --exp_name card --task_name "LiftCube-v0" --llm_model_name "gpt-4-1106-preview" --temperature 0.7 --eval_freq 12800 --train_max_steps 1_000_000 --train_seed_num 5 --max_episode_steps 100 --log_interval 25 --algorithm ppo --n_eval_episodes 10 --use_return_check --threshold 0.8 --step {step}
```
This process generates a file named `rl_query_code_{step}.pkl`.

2. Reward Design (step=0)
```shell
python query_llm_maniskill.py --rl_question_file_path {rl_question_file_path}
```

`rl_question_file_path` is the path of file `rl_query_code_{step}.pkl`. This process generates a directory `log_path` of the form `./logs/.../code_{step}`.

3. Reward Introspection and Reward Improvement (step=1)
```shell
python maniskill_exp_one_step.py --exp_name card --task_name "LiftCube-v0" --llm_model_name "gpt-4-1106-preview" --temperature 0.7 --eval_freq 12800 --train_max_steps 1_000_000 --train_seed_num 5 --max_episode_steps 100 --log_interval 25 --algorithm ppo --n_eval_episodes 10 --use_return_check --threshold 0.8 --step {step} --log_path {log_path}
```
This process generates a file named `rl_query_code_{step}.pkl`.

4. Reward Design (step=1)

The instructions are the same as "2. Reward Design (step=0)", just replace `step`.

5. Reward Introspection and Reward Improvement (step=2)

The instructions are the same as "3. Reward Introspection and Reward Improvement (step=1)", just replace `step`.

6. Repeat the above iterative process...


## CARD+

The one-step Python commands leave CARD+ features off by default. The PowerShell runners can supply their own defaults.

| Flag | Effect |
|------|--------|
| `--use_tpe_v2` | Dense-shaping / reward-hacking check (Spearman of mean-per-step return vs task progress, with sparse components removed). Mode `warn` (default): RL still runs; appends feedback. Mode `gate`: skip RL and send preference + dense-shaping feedback. |
| `--use_subreward_stats` | Offline per-component stats + rule-based flags (`DOMINANT`, `NEG_CORR`, …) appended to feedback. |
| `--use_archive_rollback` | Keep scored versions and roll back to the best code if the evaluation score drops by more than `--rollback_margin`. The score uses the proxy curve when available and falls back to success. Find the best reward in `card_plus_best/`. |
| `--no_score_final_version` | Disable the optional short training run for a final archived reward that has never trained. |
| `--use_dataset_rescore`, `--dataset_path` | Score CrowdNav candidates against a fixed dataset. Use `--dataset_mode warn` for feedback only or `gate` to reject low-scoring candidates. |
| `--dataset_max_diff_gate`, `--max_diff_lines` | Reject CrowdNav candidate edits that exceed the line limit against the archived best reward. |

Ready ablation configs (do not launch RL by themselves): `card_plus/configs/{baseline,plus_archive,plus_stats,plus_tpe2,all}.json`.

Example (Meta-World one-step, same as baseline plus flags):

```shell
cd code_generation/self_reflection/
python metaworld_exp_one_step.py --exp_name card --task_name drawer-open-v2 \
  --use_return_check --threshold 0.8 --step 1 --log_path {log_path} \
  --use_tpe_v2 --use_subreward_stats --use_archive_rollback
```

The CrowdNav runner enables CARD+, the offline dataset gate, and finalist training by default. The Meta-World drawer runner enables CARD+ with `-CardPlus`. Both runners pass the last training round as `--card_plus_max_step`.

```powershell
cd code_generation/self_reflection
.\run_crowdnav_card.ps1
.\run_drawer_open_card.ps1 -CardPlus
# optional: -TpeV2Mode gate
# optional: -EvalBest   # after the loop, evaluate card_plus_best/specific.py with seed 1001
```

For a small CrowdNav smoke run, start from the repository root in PowerShell:

```powershell
.\code_generation\self_reflection\run_crowdnav_card.ps1 -Smoke -TrainRounds 1 -NoCardPlus -NoDatasetRescore -NoFinalists
```

This exercises one reward generation and training round. It still calls the configured LLM and runs the simulator, so it needs a working CrowdNav environment and LLM credentials. For the local test suite on Windows, use a short repository-relative temporary path:

```powershell
python -m pytest tests research/tests -q --basetemp .pytest_cache/card-tests
ruff check card_plus code_generation scripts tests research
```

The test suite skips simulator and LLM tests when their optional dependencies are missing. The archive, TPE v2, sub-reward statistics and offline scoring tests run without those dependencies.

Run the archived calibration and coefficient experiments from the repository root using the commands in the research notes. Phase-2 calibration was a No-Go. The Phase-3 research decision requires independent positive validation. [Research commands](research/README.md) · [Experiment notes](CARD_PLUS_NOTES.md)

### Fixed-budget CrowdNav reference run

From the repository root, run this command with a new output directory:

```powershell
python -m code_generation.self_reflection.crowdnav_baseline --out logs/crowdnav_baseline/reference
```

This runs PPO on `circle-crossing-v0` with the simulator reward, constant-velocity prediction, and one CPU thread. It trains for 3,000 environment steps with seed 1, then evaluates the saved policy deterministically for 20 test episodes with seed 1001 and a 200-step episode limit. It makes no LLM calls. The output directory contains the checkpoint and `baseline_report.json`, which records the actual training steps, training and evaluation wall time, success and collision rates, and per-episode outcomes.

### CrowdNav CARD run costs

The PowerShell runner writes `cost_report.json` at the end of a run. To inspect a historical or interrupted run from the repository root:

```powershell
python -m code_generation.self_reflection.crowdnav_cost_report --run-dir <run-directory>
```

Pass `--out <report.json>` to save the summary elsewhere. New runs record model invocations, measured offline gate time, completed PPO sessions, and reuse in `crowdnav_cost_events.jsonl`. Historical runs may only record candidate proposal attempts and the steps in the latest checkpoint for each training phase. Unavailable measurements are written as JSON `null`. Checkpoint snapshots and completed-session counts are reported separately.

Final eval of the archived winner (selection seed 1, eval seed 1001):

```shell
python -m card_plus.eval_best --log_path {log_path} --benchmark metaworld --eval_seed 1001
python -m card_plus.eval_best --log_path {log_path} --benchmark crowdnav --dry_run
```

TPE v2 on stored / synthetic trajs (oracle vs success-bonus-only, no RL):

```shell
python -m card_plus.tpe_v2_oracle
python -m card_plus.tpe_v2_oracle --traj_pkl {rl_query_code_k.pkl}
```

Tests and dry-run (no RL / no LLM):

```shell
python -m pytest tests -k card_plus -q
python -m card_plus.dry_run --all --run_dir logs/card_plus_dry_run
```

Design notes and Phase-0 map: see `CARD_PLUS_NOTES.md`.


## Acknowledgements

Our code is based on [Text2Reward](https://github.com/xlang-ai/text2reward) and [Eureka](https://github.com/eureka-research/Eureka).


