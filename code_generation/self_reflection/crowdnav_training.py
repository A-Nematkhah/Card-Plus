"""CrowdNav policy training, reward validation, and rollout collection."""

import os
import shutil
import traceback
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

try:
    import wandb
except ImportError:  # optional; only needed with --use_wandb
    wandb = None

from card_plus.dataset.reward_static import check_reward_code_static
from card_plus.logging_utils import record_cost_event
from code_generation.self_reflection.crowdnav_env_utils import (
    CROWDNAV_TASKS,
    SUB_REWARD_PREFIX_LOCAL,
    load_reward_function,
    make_env,
)
from code_generation.self_reflection.crowdnav_exp import mapping_dicts
from code_generation.self_reflection.utils import (
    collect_trajectories,
    print_with_color,
    set_seed_everywhere,
)


def env_is_valid(reward_code_str, args):
    static_ok, static_reasons = check_reward_code_static(reward_code_str)
    if not static_ok:
        return False, "static reward check failed: " + "; ".join(static_reasons)
    try:
        for is_eval in (False, True):
            env = make_env(
                args,
                seed=args.seed,
                max_episode_steps=None if is_eval else args.max_episode_steps,
                is_eval=is_eval,
                use_ground_truth_reward=False,
                reward_code=reward_code_str,
            )()
            try:
                env.reset()
                _, reward, _, info = env.step(env.action_space.sample())
                if not np.isfinite(float(reward)):
                    return False, "non-finite total reward; return a finite scalar"
                for name, value in info.items():
                    if name.startswith(SUB_REWARD_PREFIX_LOCAL) and not np.isfinite(float(value)):
                        return False, f"non-finite reward component {name}; return a finite scalar"
            finally:
                env.close()
    except Exception:
        return False, traceback.format_exc()
    return True, ""


class _FeedbackEnv:
    """Expose one PPO vector environment through the trajectory collector's API."""

    def __init__(self, vec_env):
        self.vec_env = vec_env

    def reset(self):
        return self.vec_env.reset()

    def step(self, action):
        obs, rewards, dones, infos = self.vec_env.step(action.reshape(1, -1))
        return obs, float(rewards.reshape(-1)[0]), bool(dones[0]), infos[0]


def _collect_feedback_trajectories(args, model, seed, reward_code, trajectory_num):
    from code_generation.self_reflection.crowdnav_pp_env import make_pp_vec_env

    previous_cwd = os.getcwd()
    try:
        env, _, _ = make_pp_vec_env(
            args.task_name,
            seed=seed,
            phase="test",
            use_ground_truth_reward=reward_code is None,
            reward_code=reward_code,
            max_episode_steps=int(getattr(args, "max_episode_steps", 200)),
        )
    finally:
        os.chdir(previous_cwd)

    try:
        model.reset_hidden()
        return collect_trajectories(
            model=model, env=_FeedbackEnv(env), mapping_dicts=mapping_dicts,
            trajectory_num=trajectory_num, benchmark_name=args.benchmark_name,
        )
    finally:
        env.close()


def train_and_eval_ppo(
    args,
    seed,
    step,
    use_ground_truth_reward: bool,
    specific_code,
    specific_code_path: str,
    load_model,
    *,
    resume_model_path: str = None,
    train_steps: int = None,
):
    """Train CrowdNav++ PPO/SRNN+GST (EvoNav stack) and collect eval trajectories.

    ``load_model=True``: reload ``latest_model.pt`` under this seed dir and skip training.

    ``resume_model_path``: continue from that ``.pt`` for ``train_steps`` (or
    ``args.train_max_steps``) additional environment steps.
    """
    from code_generation.self_reflection.crowdnav_ppo_train import (
        is_usable_torch_checkpoint,
        load_policy_adapter,
        read_checkpoint_meta,
        remove_corrupt_checkpoint,
        train_ppo,
    )

    log_path_root = os.path.join(os.path.dirname(specific_code_path), f"seed_{seed}")
    os.makedirs(log_path_root, exist_ok=True)
    if not use_ground_truth_reward:
        load_reward_function(code=specific_code)
    steps_budget = int(args.train_max_steps if train_steps is None else train_steps)

    if args.task_name not in CROWDNAV_TASKS:
        raise ValueError(f"Unknown CrowdNav task: {args.task_name}")

    with ExitStack() as cleanup:
        if args.use_wandb:
            if wandb is None:
                raise ImportError("wandb is not installed; pip install wandb or drop --use_wandb")
            run = wandb.init(
                project=args.benchmark_name,
                entity=args.entity,
                dir=log_path_root,
                group=args.task_name,
                config=vars(args),
                name="-".join([args.llm_model_name, "zeroshot", args.task_name, args.exp_name, f"step_{step}", f"seed_{seed}"]),
                mode="offline" if args.offline else "online",
                sync_tensorboard=True,
                save_code=True,
            )
            cleanup.callback(run.finish)
            reward_files = list(Path(specific_code_path).parent.glob("*.py"))
            if reward_files:
                dest = Path(run.dir) / "reward_codes" / run.id
                dest.mkdir(parents=True, exist_ok=True)
                for src in reward_files:
                    shutil.copy2(src, dest / src.name)

        using_cuda = torch.cuda.is_available()
        set_seed_everywhere(seed, using_cuda)
        torch.set_num_threads(max(1, int(getattr(args, "torch_threads", 1))))

        train_log_path = os.path.join(log_path_root, "tensorboard_log")
        os.makedirs(train_log_path, exist_ok=True)
        eval_log_path = os.path.join(train_log_path, "eval")
        os.makedirs(eval_log_path, exist_ok=True)
        reward_code = None if use_ground_truth_reward else specific_code
        ckpt_path = os.path.join(train_log_path, "latest_model.pt")

        print_with_color(
            "CrowdNav train backend: PPO + selfAttn_merge_srnn "
            f"(GST={'on' if os.environ.get('CARD_GST', '0').strip().lower() in ('1', 'true', 'yes', 'on') else 'off/const_vel'})",
            "BLUE",
        )

        # Heal interrupted / corrupt checkpoints so resume never dies on a half-written .pt.
        npz_path = os.path.join(eval_log_path, "evaluations.npz")
        if os.path.isfile(ckpt_path) and not is_usable_torch_checkpoint(ckpt_path):
            print_with_color(
                f"Corrupt PPO checkpoint removed (will retrain): {ckpt_path}",
                "YELLOW",
            )
            remove_corrupt_checkpoint(ckpt_path)
        meta = read_checkpoint_meta(ckpt_path) if os.path.isfile(ckpt_path) else {}
        train_finished = bool(
            meta.get("complete")
            or os.path.isfile(npz_path)
            or os.path.isfile(os.path.join(eval_log_path, "final_eval.json"))
        )

        if load_model and not resume_model_path:
            if not os.path.isfile(ckpt_path) or not is_usable_torch_checkpoint(ckpt_path):
                print_with_color(
                    "--load_model requested but checkpoint missing/corrupt; training instead",
                    "YELLOW",
                )
                load_model = False
            elif not train_finished:
                # Mid-train kill: do not skip the remaining budget.
                print_with_color(
                    f"Incomplete short-train checkpoint (steps={meta.get('steps', '?')}); "
                    "resuming PPO instead of --load_model skip",
                    "YELLOW",
                )
                resume_model_path = ckpt_path
                load_model = False
        elif (
            (not load_model)
            and (not resume_model_path)
            and train_finished
            and os.path.isfile(ckpt_path)
            and is_usable_torch_checkpoint(ckpt_path)
        ):
            # Eval artifacts already present: skip another full short budget.
            load_model = True

        if load_model and not resume_model_path:
            model, traj_vec = load_policy_adapter(ckpt_path, task_name=args.task_name, seed=seed)
            try:
                record_cost_event(getattr(args, "log_path", None), "ppo_checkpoint_reused", step=step, seed=seed)
                learning_result = {}
                if os.path.isfile(npz_path):
                    with np.load(npz_path) as loaded:
                        learning_result = {key: loaded[key] for key in loaded.files}
            finally:
                traj_vec.close()
        else:
            resume = resume_model_path
            if resume and resume.endswith(".zip"):
                print_with_color(
                    f"Ignoring legacy SAC zip resume ({resume}); training PPO from scratch/checkpoint .pt only",
                    "YELLOW",
                )
                resume = None
            if (
                resume is None
                and (not train_finished)
                and os.path.isfile(ckpt_path)
                and is_usable_torch_checkpoint(ckpt_path)
            ):
                # Auto-resume mid-train weights when present.
                resume = ckpt_path
            done_steps = int(meta.get("steps", 0) or 0) if resume else 0
            remain = steps_budget
            if resume and done_steps > 0 and not train_finished:
                remain = max(int(steps_budget) - done_steps, int(getattr(args, "eval_freq", 20_000)))
                print_with_color(
                    f"Resuming short-train: done={done_steps} remain≈{remain} (target={steps_budget})",
                    "BLUE",
                )
            model, learning_result, ckpt_path = train_ppo(
                task_name=args.task_name,
                seed=seed,
                total_steps=remain,
                use_ground_truth_reward=use_ground_truth_reward,
                reward_code=reward_code,
                save_dir=train_log_path,
                resume_path=resume,
                # Mid-train eval for SH curves; end-of-short final eval (default 100 eps).
                eval_freq_steps=int(getattr(args, "eval_freq", 20_000)),
                n_eval_episodes=int(getattr(args, "n_eval_episodes", 10)),
                final_eval_episodes=int(getattr(args, "final_eval_episodes", 100)),
                max_episode_steps=int(getattr(args, "max_episode_steps", 200)),
            )
            record_cost_event(
                getattr(args, "log_path", None), "ppo_session_completed",
                step=step, seed=seed, steps=read_checkpoint_meta(ckpt_path).get("steps"),
            )
        trajectories_for_check = _collect_feedback_trajectories(
            args, model, seed, reward_code, args.trajectory_num,
        )
        diff_len_trajectories = _collect_feedback_trajectories(
            args, model, seed + 17, reward_code, args.n_eval_episodes,
        )
        return learning_result, trajectories_for_check, diff_len_trajectories


def resolve_crowdnav_algo(args=None) -> str:
    """Return ``sac`` (flat) or ``ppo`` (CrowdNav++ / GST)."""
    raw = ""
    if args is not None:
        raw = str(getattr(args, "algo", "") or "").strip().lower()
    if not raw:
        raw = os.environ.get("CARD_ALGO", "ppo").strip().lower()
    if raw in ("sac", "sb3_sac", "flat"):
        return "sac"
    if raw in ("ppo", "gst", "crowdnav_pp", "pp", "srnn"):
        return "ppo"
    raise ValueError(f"Unknown CrowdNav algo {raw!r}; use sac or ppo")


def train_and_eval(
    args,
    seed,
    step,
    use_ground_truth_reward: bool,
    specific_code,
    specific_code_path: str,
    load_model,
    *,
    resume_model_path: str = None,
    train_steps: int = None,
):
    """Dispatch to SAC flat or PPO/GST train path."""
    if resolve_crowdnav_algo(args) == "sac":
        from code_generation.self_reflection.crowdnav_sac_train import train_and_eval_sac

        return train_and_eval_sac(
            args,
            seed,
            step,
            use_ground_truth_reward,
            specific_code,
            specific_code_path,
            load_model,
            resume_model_path=resume_model_path,
            train_steps=train_steps,
        )
    return train_and_eval_ppo(
        args,
        seed,
        step,
        use_ground_truth_reward,
        specific_code,
        specific_code_path,
        load_model,
        resume_model_path=resume_model_path,
        train_steps=train_steps,
    )
