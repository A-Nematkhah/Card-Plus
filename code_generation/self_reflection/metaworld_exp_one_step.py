import os, argparse, glob as glob
import sys
import json as json
import pickle as pickle
import traceback
from datetime import datetime as datetime
from typing import Dict, Tuple
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor
from stable_baselines3.common.callbacks import EvalCallback as EvalCallback
from stable_baselines3.common.logger import configure as configure
import metaworld.envs.mujoco.env_dict as _env_dict
from rlkit.envs.wrappers import NormalizedBoxEnv
import gym
from code_generation.self_reflection.utils import (set_seed_everywhere,
                                                   get_learning_result_feedback_simple as get_learning_result_feedback_simple,
                                                   collect_trajectories as collect_trajectories,
                                                   get_learning_result_mean as get_learning_result_mean,
                                                   trajectories_return_check,
                                                   get_eval_feedback as get_eval_feedback,
                                                   SubRewardLog as SubRewardLog,
                                                   print_with_color,
                                                   convert_function_external,
                                                   Logger,
                                                   SUB_REWARD_PREFIX)
import torch
import numpy as np
from wandb.integration.sb3 import WandbCallback as WandbCallback
import wandb
from metaworld_exp import mapping_dicts
from code_generation.self_reflection import one_step_common as _common
from card_plus.baseline_feedback import assemble_baseline_feedback
from card_plus.loop_control import load_llm_response
from card_plus.config import add_card_plus_arguments, card_plus_from_args
from card_plus.archive import RewardArchive
from card_plus.hooks import (
    apply_card_plus_after_baseline,
    run_optional_tpe_v2,
)
from card_plus.tpe_v2 import should_skip_rl_for_tpe_v2
LLM_RESPONSE="llm_response_code"
RL_QUERY="rl_query_code"
CHECKPOINT="checkpoint"

class ContinuousTaskWrapper(gym.Wrapper):
    def __init__(self, args, env, max_episode_steps: int, is_eval: bool, use_ground_truth_reward: bool) -> None:
        super().__init__(env)
        self._elapsed_steps = 0
        self.pre_obs = None
        self.args = args
        self._max_episode_steps = max_episode_steps
        self.is_eval = is_eval
        self.use_ground_truth_reward = use_ground_truth_reward

    def reset(self):
        self._elapsed_steps = 0
        self.pre_obs = super().reset()
        return self.pre_obs
    
    def compute_dense_reward(self, action, obs):
        assert (0)

    def step(self, action):
        ob, rew, done, info = super().step(action)
        info["self.env._get_pos_goal()"] = self.env._get_pos_goal()
        # Preserve simulator GT. Never overwrite with the LLM dense reward below.
        if "ground_truth_reward" not in info:
            info["ground_truth_reward"] = float(rew)
        if not self.use_ground_truth_reward:
            result = self.compute_dense_reward(action, ob)
            if isinstance(result, tuple):
                rew, rew_dict = result
                for key, value in rew_dict.items():
                    info[SUB_REWARD_PREFIX+key] = value
            else:
                rew = result
        self._elapsed_steps += 1
        if self._elapsed_steps >= self._max_episode_steps:
            done = True
            info["TimeLimit.truncated"] = True
        else:
            done = False
            info["TimeLimit.truncated"] = False
        return ob, rew, done, info


class SuccessInfoWrapper(gym.Wrapper):
    def step(self, action):
        ob, rew, done, info = super().step(action)
        info["is_success"] = info["success"]
        if info["success"]:
            done = True
        return ob, rew, done, info


def make_env(args, seed, max_episode_steps: int = None, record_dir: str = None, is_eval: bool = False,
             use_ground_truth_reward: bool = True):
    def _init() -> gym.Env:
        env_cls = _env_dict.ALL_V2_ENVIRONMENTS[args.task_name]
        env = env_cls()
        env._freeze_rand_vec = False
        env._set_task_called = True

        env = NormalizedBoxEnv(env=env, seed=seed)

        horizon = int(max_episode_steps) if max_episode_steps is not None else int(env.max_path_length)
        _ = record_dir  # reserved for video adapters
        env = ContinuousTaskWrapper(
            args, env, horizon, is_eval=is_eval, use_ground_truth_reward=use_ground_truth_reward
        )
        if is_eval:
            env = SuccessInfoWrapper(env)
        return env

    return _init

def load_reward_function(code: str):
    namespace = {**globals(), "np": np, "Dict": Dict, "Tuple": Tuple}
    exec(code, namespace)
    new_function = namespace['compute_dense_reward']
    ContinuousTaskWrapper.compute_dense_reward = new_function

def env_is_valid(reward_code_str, args):
    try:
        train_env = make_env(args, seed=args.seed, max_episode_steps=args.max_episode_steps, is_eval=False, use_ground_truth_reward=False)()
        eval_env = make_env(args, seed=args.seed, record_dir="logs/videos", is_eval=True, use_ground_truth_reward=False)()
        external_reward_code = convert_function_external(reward_code_str, benchmark_name=args.benchmark_name)
        for env in (train_env, eval_env):
            obs = env.reset()
            action = env.action_space.sample()
            # check internal call
            load_reward_function(code=reward_code_str)
            obs, reward, done, info = env.step(action)
            assert isinstance(reward, float), "reward is not float type"
            
            load_reward_function(code=external_reward_code)
            external_reward_func = ContinuousTaskWrapper.compute_dense_reward
            result = external_reward_func(action=action, obs=obs, goal_position=np.zeros(3))
            assert isinstance(result, tuple), "external_reward_func return type is not tuple"
    except Exception:
        return False, traceback.format_exc()
    else:
        return True, ""

def train_and_eval(args, seed, step, use_ground_truth_reward: bool, specific_code, specific_code_path: str, load_model):
    log_path_root = os.path.join(os.path.dirname(specific_code_path), f"seed_{seed}")
    os.makedirs(log_path_root, exist_ok=True)
    if not use_ground_truth_reward:
        load_reward_function(code=specific_code)
    else:
        pass

    if args.task_name not in _env_dict.ALL_V2_ENVIRONMENTS.keys():
        print("Please specify a valid environment!")
        assert (0)

    if args.use_wandb:
        run = _common.start_wandb_run(args, seed, step, log_path_root, specific_code_path)

    # set up eval environment
    VecEnvCls = DummyVecEnv if os.name == "nt" else SubprocVecEnv
    eval_env = VecEnvCls([make_env(args, seed=seed, record_dir="logs/videos", is_eval=True,
                                       use_ground_truth_reward=use_ground_truth_reward) for i in range(args.eval_num)])
    eval_env = VecMonitor(eval_env)
    eval_env.seed(seed)
    eval_env.reset()

    # set up extra info environment
    extra_eval_env = make_env(args, seed=seed, record_dir="logs/videos", is_eval=True,
                                       use_ground_truth_reward=use_ground_truth_reward)()
    extra_eval_env.seed(seed)
    extra_eval_env.reset()
    # set up train environment
    env = VecEnvCls([make_env(args, seed=seed, max_episode_steps=args.max_episode_steps, is_eval=False,
                                  use_ground_truth_reward=use_ground_truth_reward) for i in range(args.train_num)])
    env = VecMonitor(env)
    env.seed(seed)
    env.reset()

    eval_log_path, callbacks = _common.setup_eval_callbacks(args, log_path_root, eval_env, extra_eval_env)
    using_cuda = True if torch.cuda.is_available() else False
    set_seed_everywhere(seed, using_cuda)

    if load_model:
        resume_path = os.path.join(log_path_root, "tensorboard_log", "latest_model.zip")
        model = SAC.load(resume_path, env=env)
    else:
        # set up sac algorithm
        policy_kwargs = dict(net_arch=[256, 256, 256])
        model = SAC("MlpPolicy", env, policy_kwargs=policy_kwargs, verbose=1, batch_size=512, gamma=0.99, target_update_interval=2,
                    learning_rate=0.0003, tau=0.005, learning_starts=4000, ent_coef='auto_0.1',
                    seed=seed)
        _common.learn_and_save(args, model, log_path_root, callbacks)
    learning_result = _common.load_eval_results(eval_log_path)
    # get trajectories, train env for same episode length
    check_traj_env = make_env(args, seed=seed, record_dir="logs/videos", is_eval=True,
                                       use_ground_truth_reward=use_ground_truth_reward)()
    check_traj_env.seed(seed)
    check_traj_env.reset()
    diff_len_env = make_env(args, seed=seed, record_dir="logs/videos", is_eval=True,
                                       use_ground_truth_reward=use_ground_truth_reward)()
    diff_len_env.seed(seed)
    diff_len_env.reset()
    trajectories_for_check, diff_len_trajectories = _common.collect_eval_trajectories(
        args, model, check_traj_env, diff_len_env, mapping_dicts,
    )
    if args.use_wandb:
        run.finish()
        wandb.finish()
    return learning_result, trajectories_for_check, diff_len_trajectories



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp_name', type=str, default="card")

    # to generate reward function code
    parser.add_argument('--task_name', type=str, default="drawer-open-v2", 
                        help="choose one task from: drawer-open-v2, drawer-close-v2, window-open-v2, window-close-v2, button-press-v2, sweep-into-v2, door-unlock-v2, door-close-v2, handle-press-v2, handle-press-side-v2")
    parser.add_argument('--log_path', type=str, default=None)
    parser.add_argument('--llm_model_name', type=str, default="gpt-4-1106-preview",
                        help="Azure deployment name, or an xAI model such as grok-4.3")
    parser.add_argument('--reasoning_effort', type=str, default=None,
                        help="xAI reasoning effort: none/low/medium/high/xhigh")
    parser.add_argument('--temperature', type=float, default=0.7)
    parser.add_argument('--reflection_num', type=int, default=10)

    # checkpoint
    parser.add_argument('--checkpoint', action="store_true", default=False)
    parser.add_argument('--load_model', action="store_true", default=False)

    # to eval reward function code
    parser.add_argument('--train_num', type=int, default=8)
    parser.add_argument('--eval_num', type=int, default=5)
    parser.add_argument('--eval_freq', type=int, default=16_000)
    parser.add_argument('--max_episode_steps', type=int, default=500)
    parser.add_argument('--train_max_steps', type=int, default=1_000_000)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--benchmark_name', type=str, default="metaworld")
    parser.add_argument('--max_try_num', type=int, default=10)
    parser.add_argument('--baseline_reward_path', type=str, default="../../run_metaworld/reward_code/drawer-open-v2/specific.py")
    parser.add_argument('--trajectory_num', type=int, default=100)
    parser.add_argument('--train_seed_num', type=int, default=2)
    parser.add_argument('--n_eval_episodes', type=int, default=3)

    # trajectories return check
    parser.add_argument('--use_return_check', action="store_true")
    parser.add_argument('--threshold', type=float, default=0.8)
    parser.add_argument('--log_interval', type=int, default=100)
    parser.add_argument('--log_point_num', type=int, default=5)

    # wandb
    parser.add_argument('--use_wandb', action="store_true")
    parser.add_argument('--entity', type=str, default="Automated-Reward-Generation-with-Introspection")
    parser.add_argument('--offline', action="store_true")

    # change step
    parser.add_argument('--step', type=int)

    # ablation
    parser.add_argument('--exclude', type=str, default=None)
    parser.add_argument(
        '--query_restart',
        type=lambda x: str(x).strip().lower() in ("1", "true", "yes", "y"),
        default=True,
        help="Unused legacy flag (kept for CLI compatibility). Prefer True/False strings.",
    )

    # CARD+ (all default False / baseline-preserving)
    add_card_plus_arguments(parser)

    args = parser.parse_args()
    card_plus_cfg = card_plus_from_args(args)

    _common.prepare_log_directory(args)

    if args.exp_name == "card":
        _common.start_query_log(args, args.log_path, RL_QUERY, args.step, Logger)
        if args.step == 0:
            # 1.fist generation
            message_history = []
            trajectories_for_check_list = []
            _common.write_coder_query(args, RL_QUERY, message_history, trajectories_for_check_list, "")
        else:
            # 2.step>0 introspection
            code_file = f"{LLM_RESPONSE}_{args.step-1}.pkl"
            load_success, loaded_objects_dict = load_llm_response(args=args, llm_response_file_name=code_file)
            if load_success:
                general_code_path = os.path.join(args.log_path, f"code_{args.step-1}", f"general_{args.step-1}.py")
                specific_code_path = os.path.join(args.log_path, f"code_{args.step-1}", f"specific_{args.step-1}.py")
                with open(general_code_path, "r", encoding="utf-8") as f:
                    general_code = f.read()
                with open(specific_code_path, "r", encoding="utf-8") as f:
                    specific_code = f.read()
                message_history = loaded_objects_dict["message_history"]
                trajectories_for_check_list = loaded_objects_dict["trajectories_for_check_list"]
            else:
                exit(0)

            feedback_str = ""
            # eval introspection
            correct_count = 0
            correct_all = 0
            correct_rate = 1
            pass_flag = True
            check_feedback = ""
            tpe_v2_result = None
            rl_ran = True
            rolled_back = False
            rollback_notice = ""
            reward_function = None
            archive = RewardArchive(run_dir=args.log_path, cfg=card_plus_cfg) if card_plus_cfg.any_enabled else None
            if args.checkpoint:
                return_info, train_info, tpe_v2_result, rl_ran = _common.read_step_checkpoint(args, CHECKPOINT)
                correct_count, correct_all, correct_rate, pass_flag, check_feedback = return_info
                learning_result, trajectories_for_check_need_update, diff_len_trajectories = train_info
            else:
                # save checkpoint
                if args.use_return_check and trajectories_for_check_list:
                    # 2.1 trajectories return check (skip when pool empty — first step)
                    external_call_reward_code = convert_function_external(reward_function_code=specific_code, benchmark_name=args.benchmark_name)
                    load_reward_function(code=external_call_reward_code)
                    reward_function = ContinuousTaskWrapper.compute_dense_reward
                    correct_count, correct_all, correct_rate, pass_flag, check_feedback = trajectories_return_check(
                                            reward_function=reward_function,
                                            trajectories=trajectories_for_check_list,
                                            mapping_dicts=mapping_dicts,
                                            threshold=args.threshold,
                                            log_interval=args.log_interval,
                                            benchmark_name=args.benchmark_name,
                                            env=None)
                    if card_plus_cfg.use_tpe_v2:
                        tpe_v2_result = run_optional_tpe_v2(
                            card_plus_cfg,
                            trajectories_for_check_list,
                            pass_v1=pass_flag,
                            acc_v1=float(correct_rate),
                            task_name=args.task_name,
                            reward_fn=reward_function,
                        )
                elif args.use_return_check:
                    pass_flag = True
                    check_feedback = "return check deferred: trajectory pool empty on this step.\n"

                skip_rl = bool(
                    card_plus_cfg.use_tpe_v2
                    and tpe_v2_result is not None
                    and should_skip_rl_for_tpe_v2(card_plus_cfg, tpe_v2_result)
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
                    # 2.2 eval no matter pass_flag is True or False (baseline behavior)
                    # train one seed in default
                    learning_result, trajectories_for_check_need_update, diff_len_trajectories = train_and_eval(
                                                                    args=args,
                                                                    seed=args.seed, step=args.step,
                                                                    use_ground_truth_reward=False,
                                                                    specific_code=specific_code,
                                                                    specific_code_path=specific_code_path,
                                                                    load_model=args.load_model)
                    rl_ran = True

                _common.write_step_checkpoint(
                    args, CHECKPOINT,
                    [correct_count, correct_all, correct_rate, pass_flag, check_feedback],
                    [learning_result, trajectories_for_check_need_update, diff_len_trajectories],
                    tpe_v2_result, rl_ran,
                )

                # Additional seeds contribute to evaluation, while feedback uses the primary seed.
                if rl_ran and args.train_seed_num > 1:
                    learning_result_mean = _common.evaluate_extra_seeds(
                        args, train_and_eval, learning_result, specific_code, specific_code_path,
                    )
            # after load checkpoint or train
            # Preference / gate-skip path: treat like TPE fail for feedback assembly when RL skipped by v2 gate
            effective_pass = pass_flag
            if (not rl_ran) and card_plus_cfg.use_tpe_v2 and card_plus_cfg.tpe_v2_mode == "gate":
                effective_pass = False

            learning_result_feedback = ""
            eval_feedback = ""
            if rl_ran and learning_result is not None:
                learning_result_feedback, eval_feedback = _common.format_training_feedback(
                    args, learning_result, diff_len_trajectories, mapping_dicts,
                )

            # Baseline assembly. Gate-skip uses effective_pass so preference
            # feedback is sent when RL was skipped; flags-False never skips.
            baseline_pass = effective_pass
            try:
                feedback_str, _extend_pool = assemble_baseline_feedback(
                    use_return_check=args.use_return_check,
                    pass_flag=baseline_pass,
                    exclude=args.exclude,
                    learning_result_feedback=learning_result_feedback,
                    eval_feedback=eval_feedback,
                    check_feedback=check_feedback,
                )
            except Exception as exc:
                feedback_str += learning_result_feedback + "\n" + eval_feedback
                print_with_color(f"feedback assembly fallback used: {exc}", "YELLOW")
            _common.write_return_check_marker(
                os.path.dirname(specific_code_path), args.use_return_check, baseline_pass, pass_flag, rl_ran,
            )
            # Always grow the offline pool after RL. Next TPE recomputes returns
            # from obs/actions; env success/fail labels stay valid even when TPE failed.
            if rl_ran and trajectories_for_check_need_update:
                trajectories_for_check_list.extend(trajectories_for_check_need_update)

            if card_plus_cfg.any_enabled:
                stats_trajs = (
                    trajectories_for_check_need_update
                    if rl_ran and trajectories_for_check_need_update
                    else trajectories_for_check_list
                )
                if reward_function is None and args.use_return_check:
                    external_call_reward_code = convert_function_external(
                        reward_function_code=specific_code, benchmark_name=args.benchmark_name
                    )
                    load_reward_function(code=external_call_reward_code)
                    reward_function = ContinuousTaskWrapper.compute_dense_reward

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
                    train_final_fn=_train_final,
                    specific_code_path=specific_code_path,
                    mutate_archive=not bool(args.checkpoint),
                )

            _common.write_coder_query(
                args, RL_QUERY, message_history, trajectories_for_check_list, feedback_str,
            )

    print(args.exp_name, "finished!")
