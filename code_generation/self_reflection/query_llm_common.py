"""Shared Coder query setup for the benchmark entry points."""

import json
import os
import pickle
import sys


def read_query(path):
    with open(path, "rb") as stream:
        return pickle.load(stream)


def start_query_log(args, run_dir, response_name, step, logger_type):
    path = os.path.join(run_dir, f"{response_name}_{step}.log")
    logger = logger_type(filename=path)
    sys.stdout = logger
    sys.stderr = logger
    print("args is:")
    print(json.dumps(vars(args), indent=4))


def make_generator(generator_type, run_dir, rl_args, validate, history):
    generator = generator_type(
        log_path=run_dir,
        model_name=rl_args.llm_model_name,
        temperature=rl_args.temperature,
        benchmark_name=rl_args.benchmark_name,
        validation_function=validate,
        max_try_num=rl_args.max_try_num,
        args=rl_args,
    )
    generator.message_history = history
    return generator


def run_legacy_query(
    args, *, response_name, logger_type, generator_type, validate,
    prompts_for_task, instruction_mapping, mapping_for_task, reflection_prompt,
):
    query = read_query(args.rl_question_file_path)
    rl_args = query["rl_args"]
    step = query["step"]
    history = query["message_history"]
    trajectories = query["trajectories_for_check_list"]
    feedback = query["feedback_str"]
    run_dir = os.path.dirname(args.rl_question_file_path)
    start_query_log(args, run_dir, response_name, step, logger_type)
    generator = make_generator(generator_type, run_dir, rl_args, validate, history)

    task = rl_args.task_name
    if step == 0:
        system_prompt, first_generation_prompt = prompts_for_task(task)
        generator.first_generation(
            system_prompt=system_prompt,
            first_generation_prompt=first_generation_prompt,
            instruction=instruction_mapping[task],
            map_dict=mapping_for_task(task),
        )
    else:
        generator.self_reflection(
            self_reflection_prompt=reflection_prompt,
            instruction=instruction_mapping[task],
            map_dict=mapping_for_task(task),
            inference_results=feedback,
            step=step,
        )
    with open(os.path.join(run_dir, f"{response_name}_{step}.pkl"), "wb") as stream:
        pickle.dump({
            "trajectories_for_check_list": trajectories,
            "message_history": generator.message_history,
        }, stream)
