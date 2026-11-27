"""Set up a CrowdNav CARD run or run Gate 2 independently of the CLI."""

import json
import os
from pathlib import Path

from code_generation.self_reflection.crowdnav_exp import mapping_dicts
from card_plus.dataset.numeric_reward import compile_numeric_reward
from card_plus.dataset.rescore import load_dataset_episodes
from card_plus.archive import RewardArchive
from card_plus.config import card_plus_from_args
from card_plus.dataset.gate import (
    dataset_gate_from_args,
    load_or_run_dataset_gate,
    should_skip_rl_for_dataset_gate,
)
from card_plus.hooks import run_optional_tpe_v2
from card_plus.labels_registry import append_label, reward_code_hash, summarize_eval, training_protocol
from card_plus.loop_control import write_run_pickle
from card_plus.logging_utils import record_cost_event
from card_plus.tpe_v2 import should_skip_rl_for_tpe_v2
from code_generation.self_reflection.utils import (
    get_learning_result_mean,
    print_with_color,
    sanitize_trajectories,
    trajectories_return_check,
)

from code_generation.self_reflection.crowdnav_feedback import build_step_feedback
from code_generation.self_reflection.crowdnav_env_utils import build_config
from code_generation.self_reflection.crowdnav_run_state import (
    ARTIFACT_READ_ERRORS, CHECKPOINT, LLM_RESPONSE, RL_QUERY, StepCheckpoint,
    load_llm_response, read_reward_source,
)
from code_generation.self_reflection.crowdnav_training import resolve_crowdnav_algo, train_and_eval


def _register_gate2_trials(args, gate_config, gate_result, code, evaluations):
    if not evaluations or not gate_config.enabled:
        return
    step = args.step - 1
    if gate_result is None:
        gate_result = load_or_run_dataset_gate(
            gate_config, reward_code=code, run_dir=args.log_path, reward_step=step,
        )
    if not gate_result.scored:
        return
    algo = resolve_crowdnav_algo(args)
    stack = "crowdnav_pp" if algo == "ppo" else "flat"
    human_num = build_config(args.task_name, stack=stack).sim.human_num
    episodes = load_dataset_episodes(gate_config.dataset_path)
    if {episode.scenario.human_num for episode in episodes} != {human_num}:
        print("Gate 2 label skipped because offline and online human counts differ.")
        return
    summary_path = Path(args.log_path) / f"llm_candidates_{step}.json"
    winner = {}
    if summary_path.is_file():
        winner = json.loads(summary_path.read_text(encoding="utf-8")).get("winner") or {}
    gst = algo == "ppo" and os.environ.get("CARD_GST", "").strip().lower() in ("1", "true", "yes", "on")
    protocol = training_protocol(
        gst=gst, eval_freq=args.eval_freq, mid_episodes=args.n_eval_episodes,
        final_episodes=args.final_eval_episodes, max_episode_steps=args.max_episode_steps,
    )
    for seed, evaluation in evaluations:
        if evaluation is None or (algo == "ppo" and seed == 0):
            continue
        timesteps = evaluation.get("timesteps", [])
        summary = summarize_eval(evaluation)
        if not len(timesteps) or summary["success_at_1"] is None:
            continue
        budget = int(timesteps[-1])
        if algo == "ppo" and budget != max(1, args.train_max_steps // 30) * 30:
            print("Gate 2 label skipped because the evaluation records only a partial PPO session.")
            continue
        append_label({
            "code_hash": reward_code_hash(code), "run_dir": Path(args.log_path).as_posix(),
            "step": step, "slot": winner.get("slot"), "attempt": winner.get("attempt"),
            "algo": algo, "human_num": human_num, "training_protocol": protocol, "seed": seed,
            "dataset_digest": gate_result.fingerprint["dataset"], "budget_steps": budget,
            "scoring_version": gate_result.fingerprint["scoring_version"],
            "weight_profile": gate_result.fingerprint["weight_profile"],
            **summary, "offline_metrics": gate_result.metrics, "source": "gate2",
        })


def run_step(args):
    """Initialize a run or train/recover one reward and publish its feedback."""
    card_plus_cfg = card_plus_from_args(args)
    dataset_gate_cfg = dataset_gate_from_args(args)
    if args.step == 0:
        query_file_path = os.path.join(args.log_path, f"{RL_QUERY}_{args.step}.pkl")
        write_run_pickle(query_file_path, {
            "rl_args": args,
            "step": 0,
            "message_history": [],
            "trajectories_for_check_list": [],
            "feedback_str": "",
        })
        return

    code_file = f"{LLM_RESPONSE}_{args.step - 1}.pkl"
    loaded_objects_dict = load_llm_response(args, code_file)
    specific_code_path = os.path.join(args.log_path, f"code_{args.step - 1}", f"specific_{args.step - 1}.py")
    checkpoint_file = Path(args.log_path) / f"{CHECKPOINT}_{args.step}.pkl"
    state = None
    if args.checkpoint:
        try:
            state = StepCheckpoint.load(checkpoint_file, dataset_gate_enabled=dataset_gate_cfg.enabled)
        except ARTIFACT_READ_ERRORS as exc:
            print_with_color(f"Cannot recover step checkpoint {checkpoint_file}: {exc}; checking PPO artifacts.", "YELLOW")
            args.checkpoint = False
    specific_code = read_reward_source(
        Path(specific_code_path), loaded_objects_dict, allow_rollback=state is not None
    )
    message_history = loaded_objects_dict["message_history"]
    trajectories_for_check_list = sanitize_trajectories(
        loaded_objects_dict["trajectories_for_check_list"]
    )

    correct_count = 0
    correct_all = 0
    correct_rate = 1
    pass_flag = True
    check_feedback = ""
    tpe_v2_result = None
    dataset_gate_result = None
    extra_evaluations = []
    dataset_gate_rejected = False
    rl_ran = True
    reward_function = None
    archive = RewardArchive(run_dir=args.log_path, cfg=card_plus_cfg) if card_plus_cfg.any_enabled else None
    restored_step = state is not None
    if restored_step:
        record_cost_event(args.log_path, "step_checkpoint_reused", step=args.step)
        print("=" * 20 + f"{args.exp_name} load checkpoint successfully!" + "=" * 20)
        print(f"checkpoint path is: {checkpoint_file}" + "=" * 20)
    else:
        if dataset_gate_cfg.enabled:
            try:
                dataset_gate_result = load_or_run_dataset_gate(
                    dataset_gate_cfg,
                    reward_code=specific_code,
                    run_dir=args.log_path,
                    reward_step=args.step - 1,
                )
            except Exception as exc:
                print_with_color(f"dataset gate failed (continuing without it): {exc}", "YELLOW")
                dataset_gate_result = None
        if args.use_return_check and trajectories_for_check_list:
            reward_function = compile_numeric_reward(specific_code)
            correct_count, correct_all, correct_rate, pass_flag, check_feedback = trajectories_return_check(
                reward_function=reward_function,
                trajectories=trajectories_for_check_list,
                mapping_dicts=mapping_dicts,
                threshold=args.threshold,
                log_interval=args.log_interval,
                benchmark_name=args.benchmark_name,
                env=None,
            )
            if card_plus_cfg.use_tpe_v2:
                tpe_v2_result = run_optional_tpe_v2(
                    card_plus_cfg,
                    trajectories_for_check_list,
                    pass_v1=pass_flag,
                    acc_v1=float(correct_rate),
                    task_name=args.task_name,
                    reward_fn=reward_function,
                    benchmark_name=args.benchmark_name,
                )

        skip_rl = bool(
            card_plus_cfg.use_tpe_v2
            and tpe_v2_result is not None
            and should_skip_rl_for_tpe_v2(card_plus_cfg, tpe_v2_result)
        )
        dataset_gate_rejected = should_skip_rl_for_dataset_gate(dataset_gate_result)
        if dataset_gate_rejected:
            skip_rl = True
            print(
                "dataset_gate: skipping RL "
                f"(composite={dataset_gate_result.composite:.4f}; "
                f"{', '.join(dataset_gate_result.reasons) or 'keep=False'})"
            )
        if skip_rl:
            if (
                card_plus_cfg.use_tpe_v2
                and tpe_v2_result is not None
                and should_skip_rl_for_tpe_v2(card_plus_cfg, tpe_v2_result)
            ):
                print(
                    "CARD+ TPE v2 gate: dense-shaping check failed (hacked); "
                    "skipping RL training for this version."
                )
            learning_result, trajectories_for_check_need_update, diff_len_trajectories = None, [], []
            rl_ran = False
        else:
            learning_result, trajectories_for_check_need_update, diff_len_trajectories = train_and_eval(
                args=args,
                seed=args.seed,
                step=args.step,
                use_ground_truth_reward=False,
                specific_code=specific_code,
                specific_code_path=specific_code_path,
                load_model=args.load_model,
            )
            rl_ran = True
        trajectories_for_check_need_update = sanitize_trajectories(
            trajectories_for_check_need_update
        )
        diff_len_trajectories = sanitize_trajectories(diff_len_trajectories)
        state = StepCheckpoint(
            [correct_count, correct_all, correct_rate, pass_flag, check_feedback],
            [learning_result, trajectories_for_check_need_update, diff_len_trajectories],
            tpe_v2_result,
            rl_ran,
            dataset_gate_rejected,
        )
        state.save(checkpoint_file)
        print("=" * 20 + f"{args.exp_name} checkpoint saved!" + "=" * 20)
        print(f"load path is: {checkpoint_file}" + "=" * 20)

        if rl_ran and args.train_seed_num > 1:
            learning_result_list = [learning_result]
            for seed in range(args.seed + 1, args.seed + args.train_seed_num):
                learning_result_more, _, _ = train_and_eval(
                    args=args,
                    seed=seed,
                    step=args.step,
                    use_ground_truth_reward=False,
                    specific_code=specific_code,
                    specific_code_path=specific_code_path,
                    load_model=args.load_model,
                )
                learning_result_list.append(learning_result_more)
                if getattr(args, "label_registry_autoappend", False):
                    extra_evaluations.append((seed, learning_result_more))
            get_learning_result_mean(
                learning_result_list=learning_result_list,
                save_path=os.path.join(os.path.dirname(specific_code_path), "evaluations_mean.npz"),
            )

    if (getattr(args, "label_registry_autoappend", False) and state.rl_ran
            and not restored_step and not args.load_model):
        try:
            _register_gate2_trials(
                args, dataset_gate_cfg, dataset_gate_result, specific_code,
                [(args.seed, state.train_info[0]), *extra_evaluations],
            )
        except (OSError, ValueError, KeyError) as exc:
            print(f"Gate 2 label could not be registered: {exc}")

    def _train_final(code: str):
        print(
            "CARD+ score_final_version: extra short-protocol training "
            f"for unscored last version (step={args.step})."
        )
        lr, _, _ = train_and_eval(
            args=args,
            seed=args.seed,
            step=args.step,
            use_ground_truth_reward=False,
            specific_code=code,
            specific_code_path=specific_code_path,
            load_model=False,
        )
        return lr

    feedback_str = build_step_feedback(
        args,
        card_plus_cfg,
        state,
        dataset_gate_result=dataset_gate_result,
        trajectories_for_check_list=trajectories_for_check_list,
        specific_code=specific_code,
        specific_code_path=specific_code_path,
        reward_function=reward_function,
        archive=archive,
        train_final_fn=_train_final,
    )

    query_file_path = os.path.join(args.log_path, f"{RL_QUERY}_{args.step}.pkl")
    trajectories_for_check_list = sanitize_trajectories(trajectories_for_check_list)
    write_run_pickle(query_file_path, {
        "rl_args": args,
        "step": args.step,
        "message_history": message_history,
        "trajectories_for_check_list": trajectories_for_check_list,
        "feedback_str": feedback_str,
    })
    print(f"wrote query file: {query_file_path}")
