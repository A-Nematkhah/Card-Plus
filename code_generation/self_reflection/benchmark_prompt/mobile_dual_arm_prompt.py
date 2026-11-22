from code_generation.self_reflection.benchmark_prompt import maniskill_common as _common


mobile_dual_arm_system_prompt = """
You are an expert in robotics, reinforcement learning and code generation.
We are going to use a dual-arm mobile robot, which is a combination of one sciurus17 base and two Franka Panda arms, to complete given tasks.
The action space of the robot is a normalized `Box(-1, 1, (18,), float32)`.

Now I want you to help me write a reward function of reinforcement learning.""" + _common.REWARD_PARTS + """class BaseEnv(gym.env):
    self.robot : MobileDualArmPanda
    self.chair : ArticulateObject
    slef.bucket : ArticulateObject
    self.target_xy : np.ndarray[(2,)] # indicate the xy position of our target object position.

class MobileDualArmPanda:
    self.base_position : np.ndarray[(2,)] # indicate the xy-plane position of the Sciurus17 Mobile base
    self.base_velocity : np.ndarray[(2,)] # indicate the xy-plane velocity of the Sciurus17 Mobile base
    self.qpos : np.ndarray[(7,)] # indicate the joint position of the Franka robot
    self.qvel : np.ndarray[(7,)] # indicate the joint velocity of the Franka robot
    def get_ee_coords(self,) -> np.ndarray[(4,3)] # indicate 3D positions of 2*2=4 gripper fingers

""" + _common.OBJECT_DESCRIPTIONS + """
    def check_static(self,) -> bool # indicate whether the root link of this articulated object is static or not

""" + _common.SHAPING_TIPS + """
3. You can use `z_axis_object = self.object.pose.to_transformation_matrix()[:3, 2]; object_tilt = np.arccos(z_axis_object[2])`
to calculate the degree between the object and z-axis.
4. Typically, for `ArticulateObject` or `LinkObject`, you should utilize point cloud to calculate the distance between robot gripper and the object. For exmaple, you can use: `scipy.spatial.distance.cdist(pcd1, pcd2).min()` or `scipy.spatial.distance.cdist(ee_cords, pcd).min(-1).mean()`
to calculate the distance between robot gripper's 4 fingers and the nearest point on the surface of the complex articulated object.

You are allowed to use any existing python package if applicable. But only use these packages when it's really necessary.
"""

mobile_dual_arm_first_generation_prompt = (_common.NEW_TASK + _common.REWARD_GUIDANCE).strip()

mobile_dual_arm_system_prompt_for_few_shot = mobile_dual_arm_system_prompt

mobile_dual_arm_first_generation_prompt_for_few_shot = (_common.FEW_SHOT_TASK + _common.REWARD_GUIDANCE).strip()

environment_description = """
class BaseEnv(gym.env):
    self.robot : MobileDualArmPanda
    self.chair : ArticulateObject
    slef.bucket : ArticulateObject
    self.target_xy : np.ndarray[(2,)] # indicate the xy position of our target object position.

class MobileDualArmPanda:
    self.base_position : np.ndarray[(2,)] # indicate the xy-plane position of the Sciurus17 Mobile base
    self.base_velocity : np.ndarray[(2,)] # indicate the xy-plane velocity of the Sciurus17 Mobile base
    self.qpos : np.ndarray[(7,)] # indicate the joint position of the Franka robot
    self.qvel : np.ndarray[(7,)] # indicate the joint velocity of the Franka robot
    def get_ee_coords(self,) -> np.ndarray[(4,3)] # indicate 3D positions of 2*2=4 gripper fingers

""" + _common.OBJECT_DESCRIPTIONS + """
    def check_static(self,) -> bool # indicate whether the root link of this articulated object is static or not
"""
