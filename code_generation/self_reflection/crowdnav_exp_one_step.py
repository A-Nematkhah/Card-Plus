"""Set up a CrowdNav CARD run or execute Gate 2 for one round."""

import argparse
import json
import os
import sys
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from card_plus.config import add_card_plus_arguments
from card_plus.dataset.gate import add_dataset_gate_arguments
from code_generation.self_reflection.crowdnav_run_state import (
    CHECKPOINT as CHECKPOINT,
    LLM_RESPONSE as LLM_RESPONSE,
    RL_QUERY as RL_QUERY,
    load_llm_response as load_llm_response,
)
from code_generation.self_reflection.crowdnav_step import run_step
from code_generation.self_reflection.crowdnav_training import (
    env_is_valid as env_is_valid,
    resolve_crowdnav_algo as resolve_crowdnav_algo,
    train_and_eval as train_and_eval,
)
from code_generation.self_reflection.utils import Logger


def main():
    parser = argparse.ArgumentParser(
        description="Set up a CrowdNav CARD run (step 0) or run Gate 2 (short training and feedback)."
    )
    parser.add_argument("--exp_name", type=str, default="card")
    parser.add_argument("--task_name", type=str, default="circle-crossing-v0")
    parser.add_argument(
        "--algo",
        type=str,
        default=None,
        choices=["sac", "ppo", "flat", "gst", "crowdnav_pp"],
        help="Train backend: sac=flat SB3 SAC (H=10 legacy); ppo=CrowdNav++/GST. "
        "Default from CARD_ALGO env (else ppo).",
    )
    parser.add_argument("--log_path", type=str, default=None)
    parser.add_argument("--llm_model_name", type=str, default="grok-4.3")
    parser.add_argument("--reasoning_effort", type=str, default=None)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--reflection_num", type=int, default=10)
    parser.add_argument("--checkpoint", action="store_true", default=False)
    parser.add_argument("--load_model", action="store_true", default=False)
    parser.add_argument("--train_num", type=int, default=4, help=argparse.SUPPRESS)
    parser.add_argument("--eval_num", type=int, default=4, help=argparse.SUPPRESS)
    parser.add_argument("--vec_env", type=str, default="auto", choices=["auto", "dummy", "subproc"], help=argparse.SUPPRESS)
    parser.add_argument("--torch_threads", type=int, default=1)
    parser.add_argument("--sub_reward_eval_mult", type=int, default=2, help=argparse.SUPPRESS)
    parser.add_argument(
        "--eval_freq",
        type=int,
        default=20_000,
        help="Mid-train eval period in env steps (SH curves); 0 disables mid-train evals",
    )
    parser.add_argument("--max_episode_steps", type=int, default=200)
    parser.add_argument("--train_max_steps", type=int, default=150_000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--benchmark_name", type=str, default="crowdnav")
    parser.add_argument("--max_try_num", type=int, default=10)
    parser.add_argument("--baseline_reward_path", type=str, default="")
    parser.add_argument("--trajectory_num", type=int, default=40)
    parser.add_argument("--train_seed_num", type=int, default=1)
    parser.add_argument("--label_registry_autoappend", action="store_true",
                        help="Register Gate 2 evaluations with matched offline scores")
    parser.add_argument("--n_eval_episodes", type=int, default=10)
    parser.add_argument(
        "--final_eval_episodes",
        type=int,
        default=100,
        help="Episodes for end-of-short / end-of-train evaluation only",
    )
    parser.add_argument("--use_return_check", action="store_true")
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--log_point_num", type=int, default=4)
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--entity", type=str, default="Automated-Reward-Generation-with-Introspection")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--step", type=int)
    parser.add_argument("--exclude", type=str, default=None)
    parser.add_argument(
        "--query_restart",
        type=lambda x: str(x).strip().lower() in ("1", "true", "yes", "y"),
        default=True,
        help="Unused legacy flag (kept for CLI compatibility). Prefer True/False strings.",
    )
    add_card_plus_arguments(parser)
    add_dataset_gate_arguments(parser)
    args = parser.parse_args()

    if args.log_path is None:
        formatted_time = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        args.log_path = (
            f"logs/{args.benchmark_name}/{args.llm_model_name}/t={args.temperature}/zero-shot/"
            f"SAC_{args.seed}/{args.task_name}/{args.exp_name}/exclude={args.exclude}/{formatted_time}"
        )
    os.makedirs(args.log_path, exist_ok=True)

    if args.exp_name == "card":
        std_file = os.path.join(args.log_path, f"{RL_QUERY}_{args.step}.log")
        logger = Logger(filename=std_file)
        sys.stdout = logger
        sys.stderr = logger
        print("args is:")
        print(json.dumps(vars(args), indent=4))
        run_step(args)
    print(args.exp_name, "finished!")


if __name__ == "__main__":
    main()
