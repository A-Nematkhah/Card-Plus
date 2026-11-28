import argparse
import os
import sys
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
sys.path.append(_REPO)
# Local imports (generation.py) + CrowdNav vendor for legacy pickles that embed
# crowd_sim.envs.utils.info.* event objects inside trajectory infos.
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from code_generation.self_reflection.crowdnav_env_utils import _ensure_crowdnav_path, build_config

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
from code_generation.self_reflection.query_llm_common import (
    make_generator,
    read_query,
    start_query_log,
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
    parser = argparse.ArgumentParser(
        description="Gate 1 - Generate reward code with an LLM and optionally screen it offline."
    )
    parser.add_argument("--rl_question_file_path", type=str, required=True)
    parser.add_argument("--resume-step", type=int)
    parser.add_argument("--candidate-count", type=int)
    parser.add_argument("--reward-example", help="Gate 1 example for the first round only")
    args = parser.parse_args()
    if args.candidate_count is not None and args.candidate_count < 1:
        parser.error("--candidate-count must be positive")

    question_path = Path(args.rl_question_file_path)
    run_dir = question_path.parent
    if args.resume_step is not None and reuse_saved_response(run_dir, args.resume_step):
        return
    loaded_objects_dict = read_query(question_path)
    step = loaded_objects_dict["step"]
    if args.resume_step is not None and step != args.resume_step:
        raise SystemExit(f"Step {step} in {question_path} does not match --resume-step {args.resume_step}")
    if args.resume_step is None and reuse_saved_response(run_dir, step):
        return
    rl_args = loaded_objects_dict["rl_args"]
    if getattr(rl_args, "use_dataset_rescore", False) and getattr(rl_args, "dataset_path", ""):
        from card_plus.dataset.scenario_isolation import check_gate_dataset

        check_gate_dataset(rl_args.dataset_path, getattr(rl_args, "dataset_split", "all"))
    message_history = loaded_objects_dict["message_history"]
    trajectories_for_check_list = sanitize_trajectories(loaded_objects_dict["trajectories_for_check_list"])
    feedback_str = loaded_objects_dict["feedback_str"]
    response_path = run_dir / f"{LLM_RESPONSE}_{step}.pkl"
    real_log_path = str(run_dir)

    start_query_log(args, real_log_path, LLM_RESPONSE, step, Logger)
    experiment = None
    if settings := getattr(rl_args, "gate1_v3", None):
        from research.gate1_v3.experimental_gate import Gate

        folder = run_dir / "gate1_v3" / str(step)
        folder.mkdir(parents=True, exist_ok=True)
        try:
            with (folder / "generation.started").open("x", encoding="utf-8") as handle:
                handle.write("Paid generation budget reserved for this round.\n")
        except FileExistsError as exc:
            raise SystemExit("Incomplete Gate 1 V3 generation. Review attempt records before retrying paid generation.") from exc
        experiment = Gate(settings, rl_args.dataset_path, folder)
    code_generator = make_generator(
        ZeroShotGenerator, real_log_path, rl_args,
        env_is_valid if experiment is None else lambda source, args: (True, "Deferred to Gate 1 V3"),
        message_history,
    )
    code_generator.on_llm_call = lambda round_step: record_cost_event(
        run_dir, "llm_call", step=round_step
    )

    sac_h10 = getattr(rl_args, "sac_h10", False)
    sac_humans = 10 if sac_h10 else None
    if not sac_h10 and getattr(rl_args, "algo", None) == "sac":
        sac_humans = build_config(rl_args.task_name).sim.human_num
    system_prompt = build_crowdnav_system_prompt(rl_args.task_name, sac_h10=sac_h10, sac_humans=sac_humans)
    if step == 0:
        instruction = instruction_mapping[rl_args.task_name]
        if sac_humans is not None:
            instruction = instruction.replace("20 pedestrians", f"{sac_humans} pedestrians").replace(
                "CrowdNav++ / EvoNav setting", "flat SAC setting"
            )
        if args.reward_example is not None:
            example = Path(args.reward_example).read_text(encoding="utf-8")
            validate_reward_source(example)
            instruction += (
                "\n\nThis reference reward passed the offline gate on the current dataset. "
                "For your initial candidate, make a conservative adaptation and preserve its terminal ordering. "
                "The previous batch failed because cumulative timeout returns were often below collision returns. "
                "A collision must yield a clearly worse total return than a timeout. Keep the per-step clearance "
                "and action penalties bounded so they do not reverse that ordering over long timeouts. "
                "Use the same supported numeric operations as the example and return the total and component dict.\n"
                f"```python\n{example.strip()}\n```"
            )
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
    n_candidates = args.candidate_count or int(getattr(rl_args, "llm_candidates", 5))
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
            **({"experimental": experiment} if experiment is not None else {}),
        )
    else:
        response, general_code, specific_code = code_generator.propose_reward(
            mapping_dicts, step, generate_type="first_generation" if step == 0 else "self_reflection"
        )
        code_generator.message_history.append(response)
        persist_reward(general_code, specific_code)


if __name__ == "__main__":
    main()
