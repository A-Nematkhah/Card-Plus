import argparse
from generation import ZeroShotGenerator
from code_generation.self_reflection.benchmark_prompt.metaworld_prompt import system_prompt, first_generation_prompt
from code_generation.self_reflection.benchmark_prompt.common_prompt import self_reflection_prompt
from code_generation.self_reflection.metaworld_exp_one_step import LLM_RESPONSE, env_is_valid
from code_generation.self_reflection.metaworld_exp import instruction_mapping, mapping_dicts
from utils import Logger
from code_generation.self_reflection.query_llm_common import run_legacy_query


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rl_question_file_path', type=str,)
    args = parser.parse_args()

    run_legacy_query(
        args, response_name=LLM_RESPONSE, logger_type=Logger,
        generator_type=ZeroShotGenerator, validate=env_is_valid,
        prompts_for_task=lambda task: (system_prompt, first_generation_prompt),
        instruction_mapping=instruction_mapping, mapping_for_task=lambda task: mapping_dicts,
        reflection_prompt=self_reflection_prompt,
    )


if __name__ == "__main__":
    main()