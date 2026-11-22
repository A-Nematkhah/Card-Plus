"""Shared one-step operations for the Meta-World and ManiSkill runners."""

import glob
import os
import pickle
from datetime import datetime

import numpy as np

from card_plus.logging_utils import print_with_color
from code_generation.self_reflection.query_llm_common import start_query_log as start_query_log


def prepare_log_directory(args):
    if args.log_path is None:
        timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        args.log_path = (
            f"logs/{args.benchmark_name}/{args.llm_model_name}/t={args.temperature}/zero-shot/"
            f"SAC_{args.seed}/{args.task_name}/{args.exp_name}/exclude={args.exclude}/{timestamp}"
        )
    os.makedirs(args.log_path, exist_ok=True)


def write_coder_query(args, name, message_history, trajectories, feedback):
    path = os.path.join(args.log_path, f"{name}_{args.step}.pkl")
    with open(path, "wb") as stream:
        pickle.dump({
            "rl_args": args,
            "step": args.step,
            "message_history": message_history,
            "trajectories_for_check_list": trajectories,
            "feedback_str": feedback,
        }, stream)


def read_step_checkpoint(args, name):
    path = os.path.join(args.log_path, f"{name}_{args.step}.pkl")
    with open(path, "rb") as stream:
        data = pickle.load(stream)
    return_info = data["return_check_info"]
    train_info = data["train_info"]
    tpe_v2 = data.get("tpe_v2_result")
    rl_ran = data.get("rl_ran", train_info[0] is not None)
    print("=" * 20 + f"{args.exp_name} load checkpoint successfully!" + "=" * 20)
    print(f"checkpoint path is: {path}" + "=" * 20)
    return return_info, train_info, tpe_v2, rl_ran


def write_step_checkpoint(args, name, return_info, train_info, tpe_v2, rl_ran):
    path = os.path.join(args.log_path, f"{name}_{args.step}.pkl")
    with open(path, "wb") as stream:
        pickle.dump({
            "return_check_info": return_info,
            "train_info": train_info,
            "tpe_v2_result": tpe_v2,
            "rl_ran": rl_ran,
        }, stream)
        print("=" * 20 + f"{args.exp_name} checkpoint saved!" + "=" * 20)
        print(f"load path is: {path}" + "=" * 20)


def start_wandb_run(args, seed, step, log_dir, specific_code_path):
    import wandb

    run = wandb.init(
        project=args.benchmark_name,
        entity=args.entity,
        dir=log_dir,
        group=args.task_name,
        config=vars(args),
        name="-".join([
            args.llm_model_name, "zeroshot", args.task_name, args.exp_name,
            f"step_{step}", f"seed_{seed}",
        ]),
        mode="offline" if args.offline else "online",
        sync_tensorboard=True,
        save_code=True,
    )
    if specific_code_path is not None and glob.glob(os.path.join(os.path.dirname(specific_code_path), "*.py")):
        os.makedirs(f"{wandb.run.dir}/reward_codes/{run.id}", exist_ok=True)
        os.system(f"cp -r {os.path.dirname(specific_code_path)}/*.py {wandb.run.dir}/reward_codes/{run.id}")
    return run


def setup_eval_callbacks(args, log_dir, eval_env, extra_eval_env):
    from stable_baselines3.common.callbacks import EvalCallback
    from code_generation.self_reflection.utils import SubRewardLog

    eval_log_path = os.path.join(log_dir, "tensorboard_log/eval")
    os.makedirs(eval_log_path, exist_ok=True)
    eval_freq = args.eval_freq // args.train_num
    return eval_log_path, [
        EvalCallback(
            eval_env, best_model_save_path=eval_log_path, log_path=eval_log_path,
            eval_freq=eval_freq, deterministic=True, render=False, n_eval_episodes=args.n_eval_episodes,
        ),
        SubRewardLog(
            eval_env=extra_eval_env, eval_freq=eval_freq, log_path=eval_log_path,
            log_file_name="extra_info.npz", n_eval_episodes=args.n_eval_episodes, verbose=1,
        ),
    ]


def learn_and_save(args, model, log_dir, callbacks):
    from stable_baselines3.common.logger import configure

    train_log_path = os.path.join(log_dir, "tensorboard_log")
    os.makedirs(train_log_path, exist_ok=True)
    model.set_logger(configure(train_log_path, ["stdout", "csv", "tensorboard"]))
    if args.use_wandb:
        from wandb.integration.sb3 import WandbCallback

        callbacks.append(WandbCallback(verbose=2))
    model.learn(args.train_max_steps, callback=callbacks)
    model.save(os.path.join(train_log_path, "latest_model"))


def load_eval_results(eval_log_path):
    data = np.load(os.path.join(eval_log_path, "evaluations.npz"))
    learning_result = {key: data[key] for key in data.files}
    extra_path = os.path.join(eval_log_path, "extra_info.npz")
    if os.path.isfile(extra_path):
        extra_info = np.load(extra_path)
        learning_result.update({key: extra_info[key] for key in extra_info.files})
    else:
        print_with_color(f"extra_info missing at {extra_path}; continuing without sub-reward series", "YELLOW")
    return learning_result


def collect_eval_trajectories(args, model, check_env, feedback_env, mapping_dicts):
    from code_generation.self_reflection.utils import collect_trajectories

    check = collect_trajectories(
        model=model, env=check_env, mapping_dicts=mapping_dicts,
        trajectory_num=args.trajectory_num, benchmark_name=args.benchmark_name,
    )
    feedback = collect_trajectories(
        model=model, env=feedback_env, mapping_dicts=mapping_dicts,
        trajectory_num=args.n_eval_episodes, benchmark_name=args.benchmark_name,
    )
    return check, feedback


def evaluate_extra_seeds(args, train_and_eval, learning_result, specific_code, specific_code_path):
    from code_generation.self_reflection.utils import get_learning_result_mean

    learning_results = [learning_result]
    for seed in range(args.seed + 1, args.seed + args.train_seed_num):
        result, _, _ = train_and_eval(
            args=args, seed=seed, step=args.step, use_ground_truth_reward=False,
            specific_code=specific_code, specific_code_path=specific_code_path, load_model=args.load_model,
        )
        learning_results.append(result)
    return get_learning_result_mean(
        learning_result_list=learning_results,
        save_path=os.path.join(os.path.dirname(specific_code_path), "evaluations_mean.npz"),
    )


def format_training_feedback(args, learning_result, trajectories, mapping_dicts):
    from code_generation.self_reflection.utils import get_eval_feedback, get_learning_result_feedback_simple

    try:
        learning_feedback = get_learning_result_feedback_simple(
            learning_result=learning_result, log_point_num=args.log_point_num,
        )
    except Exception as exc:
        learning_feedback = f"learning-result feedback unavailable: {exc}\n"
        print_with_color(learning_feedback, "YELLOW")
    try:
        trajectory_feedback = get_eval_feedback(
            trajectory_list=trajectories, mapping_dicts=mapping_dicts,
            log_interval=args.log_interval, benchmark_name=args.benchmark_name,
        )
    except Exception as exc:
        trajectory_feedback = f"trajectory feedback unavailable: {exc}\n"
        print_with_color(trajectory_feedback, "YELLOW")
    return learning_feedback, trajectory_feedback


def write_return_check_marker(code_dir, use_return_check, effective_pass, pass_flag, rl_ran):
    if not use_return_check:
        name, text = "no check.txt", "no check"
    elif effective_pass and rl_ran:
        name, text = "check pass.txt", "check pass"
    elif not effective_pass:
        name, text = "check fail.txt", "check fail" if pass_flag or rl_ran else "tpe_v2 gate fail"
    else:
        return
    with open(os.path.join(code_dir, name), "w", encoding="utf-8") as stream:
        stream.write(text)
