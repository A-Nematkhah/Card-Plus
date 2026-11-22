"""Assemble the next CrowdNav Coder prompt from a completed or recovered step."""

from pathlib import Path

from card_plus.baseline_feedback import assemble_baseline_feedback
from card_plus.dataset.numeric_reward import compile_numeric_reward
from card_plus.hooks import apply_card_plus_after_baseline
from code_generation.self_reflection.crowdnav_exp import mapping_dicts
from code_generation.self_reflection.crowdnav_run_state import StepCheckpoint
from code_generation.self_reflection.utils import (
    get_eval_feedback,
    get_learning_result_feedback_simple,
    print_with_color,
)


def build_step_feedback(
    args,
    card_plus_cfg,
    state: StepCheckpoint,
    *,
    dataset_gate_result,
    trajectories_for_check_list,
    specific_code: str,
    specific_code_path: str,
    reward_function,
    archive,
    train_final_fn,
) -> str:
    """Build feedback and preserve the existing marker and archive updates."""
    _, _, correct_rate, pass_flag, check_feedback = state.return_check_info
    learning_result, trajectories_for_check_need_update, diff_len_trajectories = state.train_info
    tpe_v2_result = state.tpe_v2_result
    rl_ran = state.rl_ran
    dataset_gate_rejected = state.dataset_gate_rejected
    code_dir = Path(specific_code_path).parent
    feedback_str = ""
    effective_pass = pass_flag
    if (not rl_ran) and card_plus_cfg.use_tpe_v2 and card_plus_cfg.tpe_v2_mode == "gate":
        effective_pass = False
    if dataset_gate_rejected:
        effective_pass = False

    # Feedback must never discard a finished train/checkpoint; always emit rl_query pkl.
    learning_result_feedback = ""
    eval_feedback = ""
    if rl_ran and learning_result is not None:
        try:
            learning_result_feedback = get_learning_result_feedback_simple(
                learning_result=learning_result, log_point_num=args.log_point_num
            )
        except Exception as exc:
            learning_result_feedback = f"learning-result feedback unavailable: {exc}\n"
            print_with_color(learning_result_feedback, "YELLOW")
        try:
            eval_feedback = get_eval_feedback(
                trajectory_list=diff_len_trajectories,
                mapping_dicts=mapping_dicts,
                log_interval=args.log_interval,
                benchmark_name=args.benchmark_name,
            )
        except Exception as exc:
            eval_feedback = f"trajectory feedback unavailable: {exc}\n"
            print_with_color(eval_feedback, "YELLOW")
    try:
        feedback_str, _extend_pool = assemble_baseline_feedback(
            use_return_check=args.use_return_check,
            pass_flag=effective_pass,
            exclude=args.exclude,
            learning_result_feedback=learning_result_feedback,
            eval_feedback=eval_feedback,
            check_feedback=check_feedback,
        )
        if not args.use_return_check:
            with (code_dir / "no check.txt").open("w") as file:
                file.write("no check")
        elif effective_pass and rl_ran:
            with (code_dir / "check pass.txt").open("w") as file:
                file.write("check pass")
        elif not effective_pass:
            fail_msg = "check fail"
            if dataset_gate_rejected:
                fail_msg = "dataset gate fail"
            elif not (pass_flag or rl_ran):
                fail_msg = "tpe_v2 gate fail"
            with (code_dir / "check fail.txt").open("w") as file:
                file.write(fail_msg)
        # Always grow the offline pool after RL. Next TPE recomputes returns
        # from obs/actions; env success/fail labels stay valid even when TPE failed.
        if rl_ran and trajectories_for_check_need_update:
            trajectories_for_check_list.extend(trajectories_for_check_need_update)
    except Exception as exc:
        feedback_str += learning_result_feedback + "\n" + eval_feedback
        print_with_color(f"feedback assembly fallback used: {exc}", "YELLOW")

    if dataset_gate_result is not None:
        feedback_str = feedback_str + "\n" + dataset_gate_result.feedback_text()

    if card_plus_cfg.any_enabled:
        stats_trajs = (
            trajectories_for_check_need_update
            if rl_ran and trajectories_for_check_need_update
            else trajectories_for_check_list
        )
        if reward_function is None and args.use_return_check:
            reward_function = compile_numeric_reward(specific_code)

        feedback_str = apply_card_plus_after_baseline(
            feedback_str,
            card_plus_cfg,
            archive=archive,
            iteration=args.step,
            reward_code=specific_code,
            trajs=stats_trajs,
            task_name=args.task_name,
            benchmark_name=args.benchmark_name,
            tpe_v2=tpe_v2_result,
            rl_ran=rl_ran,
            learning_result=learning_result,
            pass_v1=tpe_v2_result.pass_v1 if tpe_v2_result is not None else pass_flag,
            acc_v1=float(correct_rate),
            run_dir=args.log_path,
            reward_fn=reward_function,
            train_final_fn=None if dataset_gate_rejected else train_final_fn,
            specific_code_path=specific_code_path,
            mutate_archive=(
                not args.checkpoint
                or not any(version.iteration == args.step for version in archive.versions)
            ),
        )
    return feedback_str
