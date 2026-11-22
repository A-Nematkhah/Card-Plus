import argparse
import json
import os
import pickle
import sys
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
sys.path.append(_REPO)
# Local imports (generation.py) + CrowdNav vendor for legacy pickles that embed
# crowd_sim.envs.utils.info.* event objects inside trajectory infos.
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from code_generation.self_reflection.crowdnav_env_utils import _ensure_crowdnav_path

_ensure_crowdnav_path()

from generation import SystemMessage, ZeroShotGenerator
from code_generation.self_reflection.benchmark_prompt.crowdnav_prompt import (
    build_crowdnav_system_prompt,
    crowdnav_first_generation_prompt,
)
from code_generation.self_reflection.benchmark_prompt.common_prompt import self_reflection_prompt
from code_generation.self_reflection.crowdnav_exp import instruction_mapping, mapping_dicts
from code_generation.self_reflection.crowdnav_exp_one_step import LLM_RESPONSE, env_is_valid
from code_generation.self_reflection.crowdnav_run_state import (
    ARTIFACT_READ_ERRORS, CHECKPOINT, read_llm_response, repair_reward_files,
    validate_reward_source,
)
from code_generation.self_reflection.utils import (
    Logger,
    print_with_color,
    sanitize_trajectories,
)
from card_plus.dataset.candidate_loop import select_best_reward_candidates
from card_plus.dataset.gate import dataset_gate_from_args
from card_plus.loop_control import write_run_pickle
from card_plus.logging_utils import record_cost_event


def reuse_saved_response(run_dir: Path, step: int) -> bool:
    response_path = run_dir / f"{LLM_RESPONSE}_{step}.pkl"
    try:
        saved_response = read_llm_response(response_path)
        if "specific_code" not in saved_response:
            repair_reward_files(run_dir, step, saved_response)
    except ARTIFACT_READ_ERRORS as exc:
        # Never pair weights from an earlier reward with a newly generated one.
        code_dir = run_dir / f"code_{step}"
        if (run_dir / f"{CHECKPOINT}_{step + 1}.pkl").is_file() or any(code_dir.rglob("latest_model.pt")):
            raise SystemExit(f"Cannot recover LLM response {response_path} for an existing training run: {exc}") from exc
        return False
    else:
        if "specific_code" in saved_response:
            repair_reward_files(run_dir, step, saved_response)
        print(f"Reusing saved LLM response {response_path}")
        record_cost_event(run_dir, "llm_response_reused", step=step)
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rl_question_file_path", type=str, required=True)
    parser.add_argument("--resume-step", type=int)
    args = parser.parse_args()

    question_path = Path(args.rl_question_file_path)
    run_dir = question_path.parent
    if args.resume_step is not None and reuse_saved_response(run_dir, args.resume_step):
        return
    with question_path.open("rb") as file:
        loaded_objects_dict = pickle.load(file)
    step = loaded_objects_dict["step"]
    if args.resume_step is not None and step != args.resume_step:
        raise SystemExit(f"Step {step} in {question_path} does not match --resume-step {args.resume_step}")
    if args.resume_step is None and reuse_saved_response(run_dir, step):
        return
    rl_args = loaded_objects_dict["rl_args"]
    message_history = loaded_objects_dict["message_history"]
    trajectories_for_check_list = sanitize_trajectories(loaded_objects_dict["trajectories_for_check_list"])
    feedback_str = loaded_objects_dict["feedback_str"]
    response_path = run_dir / f"{LLM_RESPONSE}_{step}.pkl"
    real_log_path = str(run_dir)

    std_file = os.path.join(real_log_path, f"{LLM_RESPONSE}_{step}.log")
    logger = Logger(filename=std_file)
    sys.stdout = logger
    sys.stderr = logger
    print("args is:")
    print(json.dumps(vars(args), indent=4))

    code_generator = ZeroShotGenerator(
        log_path=real_log_path,
        model_name=rl_args.llm_model_name,
        temperature=rl_args.temperature,
        benchmark_name=rl_args.benchmark_name,
        validation_function=env_is_valid,
        max_try_num=rl_args.max_try_num,
        args=rl_args,
    )
    code_generator.message_history = message_history
    code_generator.on_llm_call = lambda round_step: record_cost_event(
        run_dir, "llm_call", step=round_step
    )

    sac_h10 = getattr(rl_args, "sac_h10", False)
    system_prompt = build_crowdnav_system_prompt(rl_args.task_name, sac_h10=True) if sac_h10 else build_crowdnav_system_prompt(rl_args.task_name)
    if step == 0:
        instruction = instruction_mapping[rl_args.task_name]
        if sac_h10:
            instruction = instruction.replace("20 pedestrians", "10 pedestrians")
        code_generator.seed_first_generation(
            system_prompt=system_prompt,
            first_generation_prompt=crowdnav_first_generation_prompt,
            instruction=instruction,
        )
    else:
        # Refresh the original system prompt for legacy runs and predictor changes.
        if message_history and getattr(message_history[0], "type", None) == "system":
            message_history[0] = SystemMessage(content=system_prompt)
        else:
            message_history.insert(0, SystemMessage(content=system_prompt))
        code_generator.seed_self_reflection(
            self_reflection_prompt=self_reflection_prompt,
            inference_results=feedback_str,
        )

    gate_cfg = dataset_gate_from_args(rl_args)
    n_candidates = int(getattr(rl_args, "llm_candidates", 5))
    max_retries = int(getattr(rl_args, "llm_candidate_retries", 5))

    def persist_reward(general_code, specific_code):
        validate_reward_source(specific_code)
        # The response is the recovery record for both files and the Coder history.
        write_run_pickle(response_path, {
            "trajectories_for_check_list": trajectories_for_check_list,
            "message_history": code_generator.message_history,
            "general_code": general_code.replace("\r\n", "\n"),
            "specific_code": specific_code.replace("\r\n", "\n"),
        })
        code_generator.save_code(general_code, specific_code, step)

    if gate_cfg.enabled and n_candidates >= 1:
        print_with_color(
            f"Multi-candidate LLM selection ON (n={n_candidates}, retries={max_retries})",
            "GREEN",
        )
        select_best_reward_candidates(
            code_generator,
            map_dict=mapping_dicts,
            step=step,
            gate_cfg=gate_cfg,
            n_candidates=n_candidates,
            max_retries_per_slot=max_retries,
            run_dir=real_log_path,
            persist_winner=persist_reward,
            use_learnability=not sac_h10,
        )
    else:
        response, general_code, specific_code = code_generator.propose_reward(
            mapping_dicts, step, generate_type="first_generation" if step == 0 else "self_reflection"
        )
        code_generator.message_history.append(response)
        persist_reward(general_code, specific_code)


if __name__ == "__main__":
    main()
