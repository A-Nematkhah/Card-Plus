import argparse
from generation import ZeroShotGenerator
from code_generation.self_reflection.benchmark_prompt.panda_prompt import panda_system_prompt, panda_first_generation_prompt
from code_generation.self_reflection.benchmark_prompt.mobile_dual_arm_prompt import mobile_dual_arm_system_prompt, mobile_dual_arm_first_generation_prompt
from code_generation.self_reflection.benchmark_prompt.mobile_panda_prompt import mobile_panda_system_prompt, mobile_panda_first_generation_prompt
from code_generation.self_reflection.benchmark_prompt.common_prompt import self_reflection_prompt
from code_generation.self_reflection.maniskill_exp_one_step import LLM_RESPONSE, franka_list, mobile_list, instruction_mapping, mapping_dicts_mapping, env_is_valid
from utils import Logger
from code_generation.self_reflection.query_llm_common import run_legacy_query

task_list = franka_list + mobile_list

LiftCube_Env = """
    self.cubeA : RigidObject # cube A in the environment
    self.cubeB : RigidObject # cube B in the environment
    self.cube_half_size = 0.02  # in meters
    self.robot : PandaRobot # a Franka Panda robot
    self.goal_height = 0.2 # in meters, indicate the z-axis height of our target
""".strip()

PickCube_Env = """
    self.cubeA : RigidObject # cube A in the environment
    self.cubeB : RigidObject # cube B in the environment
    self.cube_half_size = 0.02  # in meters
    self.robot : PandaRobot # a Franka Panda robot
    self.goal_position : np.ndarray[(3,)] # indicate the 3D position of our target position
""".strip()

StackCube_Env = """
    self.cubeA : RigidObject # cube A in the environment
    self.cubeB : RigidObject # cube B in the environment
    self.cube_half_size = 0.02  # in meters
    self.robot : PandaRobot # a Franka Panda robot
""".strip()

TurnFaucet_Env = """
    self.faucet : ArticulateObject # faucet in the environment
    self.faucet.handle : LinkObject # the handle of the faucet in the environment
    self.robot : PandaRobot # a Franka Panda robot
""".strip()


system_prompt_mapping = {
    "LiftCube-v0": panda_system_prompt.replace("<environment_description>", LiftCube_Env),
    "PickCube-v0": panda_system_prompt.replace("<environment_description>", PickCube_Env),
    "StackCube-v0": panda_system_prompt.replace("<environment_description>", StackCube_Env),
    "TurnFaucet-v0": panda_system_prompt.replace("<environment_description>", TurnFaucet_Env),
    "OpenCabinetDoor-v1": mobile_panda_system_prompt,
    "OpenCabinetDrawer-v1": mobile_panda_system_prompt,
    "PushChair-v1": mobile_dual_arm_system_prompt,
}

first_generattion_prompt_mapping = {
    "LiftCube-v0": panda_first_generation_prompt,
    "PickCube-v0": panda_first_generation_prompt,
    "StackCube-v0": panda_first_generation_prompt,
    "TurnFaucet-v0": panda_first_generation_prompt,
    "OpenCabinetDoor-v1": mobile_panda_first_generation_prompt,
    "OpenCabinetDrawer-v1": mobile_panda_first_generation_prompt,
    "PushChair-v1": mobile_dual_arm_first_generation_prompt,
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rl_question_file_path', type=str,)
    args = parser.parse_args()

    run_legacy_query(
        args, response_name=LLM_RESPONSE, logger_type=Logger,
        generator_type=ZeroShotGenerator, validate=env_is_valid,
        prompts_for_task=lambda task: (system_prompt_mapping[task], first_generattion_prompt_mapping[task]),
        instruction_mapping=instruction_mapping, mapping_for_task=mapping_dicts_mapping.__getitem__,
        reflection_prompt=self_reflection_prompt,
    )


if __name__ == "__main__":
    main()