from code_generation.self_reflection.benchmark_prompt import maniskill_common as _common


_GRIPPER_OPENNESS = '    self.gripper_openness : float # indicate the openness of robot gripper, normailzied range in [0, 1]\n'


mobile_panda_system_prompt = """
You are an expert in robotics, reinforcement learning and code generation.
We are going to use a Franka Panda robot with a Sciurus17 Mobile base to complete given tasks. The action space of the robot is a normalized `Box(-1, 1, (11,), float32)`.

Now I want you to help me write a reward function of reinforcement learning.""" + _common.REWARD_PARTS + """class BaseEnv(gym.env):
    self.robot : MobilePandaRobot
    self.cabinet : ArticulateObject
    self.cabinet.handle : LinkObject

class MobilePandaRobot:
    self.ee_pose : ObjectPose # indicating the 3D position and quaternion of robot's end-effector
    self.base_position : np.ndarray[(2,)] # indicate the xy-plane position of the Sciurus17 Mobile base
    self.base_velocity : np.ndarray[(2,)] # indicate the xy-plane velocity of the Sciurus17 Mobile base
    self.qpos : np.ndarray[(7,)] # indicate the joint position of the Franka robot
    self.qvel : np.ndarray[(7,)] # indicate the joint velocity of the Franka robot
""" + _GRIPPER_OPENNESS + """    def get_ee_coords(self,) -> np.ndarray[(2,3)] # indicate 3D positions of 2 gripper fingers respectively

""" + _common.OBJECT_DESCRIPTIONS + """

""" + _common.SHAPING_TIPS + """
3. You can use `transforms3d.quaternions` package to do quaternion calculation, for example: `qinverse(quaternion: np.ndarray[(4,)])` for inverse of quaternion, `qmult(quaternion1: np.ndarray[(4,)], quaternion2: np.ndarray[(4,)])` for multiply of quaternion, `quat2axangle(quaternion: np.ndarray[(4,)])` for quaternion to angle
4. Typically, for `ArticulateObject` or `LinkObject`, you should utilize point cloud to calculate the distance between robot gripper and the object. For exmaple, you can use: `scipy.spatial.distance.cdist(pcd1, pcd2).min()` or `scipy.spatial.distance.cdist(ee_cords, pcd).min(-1).mean()`
to calculate the distance between robot gripper's 2 fingers and the nearest point on the surface of the complex articulated object.

You are allowed to use any existing python package if applicable. But only use these packages when it's really necessary.
"""

mobile_panda_first_generation_prompt = (_common.NEW_TASK + _common.REWARD_GUIDANCE).strip()

mobile_panda_system_prompt_for_few_shot = mobile_panda_system_prompt.replace(_GRIPPER_OPENNESS, "", 1)

mobile_panda_first_generation_prompt_for_few_shot = (_common.FEW_SHOT_TASK + _common.REWARD_GUIDANCE).strip()

environment_description = """
class BaseEnv(gym.env):
    self.robot : MobilePandaRobot
    self.cabinet : ArticulateObject
    self.cabinet.handle : LinkObject

class MobilePandaRobot:
    self.ee_pose : ObjectPose # indicating the 3D position and quaternion of robot's end-effector
    self.base_position : np.ndarray[(2,)] # indicate the xy-plane position of the Sciurus17 Mobile base
    self.base_velocity : np.ndarray[(2,)] # indicate the xy-plane velocity of the Sciurus17 Mobile base
    self.qpos : np.ndarray[(7,)] # indicate the joint position of the Franka robot
    self.qvel : np.ndarray[(7,)] # indicate the joint velocity of the Franka robot
    self.gripper_openness : float # indicate the openness of robot gripper, normailzied range in [0, 1]
    def get_ee_coords(self,) -> np.ndarray[(2,3)] # indicate 3D positions of 2 gripper fingers respectively

""" + _common.OBJECT_DESCRIPTIONS + """
"""
