from code_generation.self_reflection.benchmark_prompt import maniskill_common as _common


intro = """
You are an expert in robotics, reinforcement learning and code generation.
We are going to use a Franka Panda robot to complete given tasks. The action space of the robot is a normalized `Box(-1, 1, (7,), float32)`.

Now I want you to help me write a reward function of reinforcement learning.
""".lstrip()

zero_shot_example = _common.REWARD_PARTS

environment_description = """
class BaseEnv(gym.env):
    <environment_description>

class PandaRobot:
    self.ee_pose : ObjectPose # indicate the 3D position and quaternion of robot's end-effector
    self.lfinger : LinkObject # indicate the left finger of the robot's gripper
    self.rfinger : LinkObject # indicate the right finger of the robot's gripper
    self.qpos : np.ndarray[(7,)] # indicate the joint position of the Franka robot
    self.qvel : np.ndarray[(7,)] # indicate the joint velocity of the Franka robot
    self.gripper_openness : float # indicate the openness of robot gripper, normalized range in [0, 1], where 0 means fully closed and 1 means fully open
    def check_grasp(self, obj : Union[RigidObject, LinkObject], max_angle=85) -> bool # indicate whether robot gripper successfully grasp an object, and smaller `max_angle` allows more casual grasp pose, e.g. `max_angle=30` is enough for a simple cube

""" + _common.OBJECT_DESCRIPTIONS + """

"""

additional_knowledge = """
""" + _common.SHAPING_TIPS + """
3. You can use `transforms3d.quaternions` package to do quaternion calculation, for example: `qinverse(quaternion: np.ndarray[(4,)])` for inverse of quaternion, `qmult(quaternion1: np.ndarray[(4,)], quaternion2: np.ndarray[(4,)])` for multiply of quaternion, `quat2axangle(quaternion: np.ndarray[(4,)])` for quaternion to angle
4. Typically, for `ArticulateObject` or `LinkObject`, you should utilize point cloud to calculate the distance between robot gripper and the object. For exmaple, you can use: `scipy.spatial.distance.cdist(pcd1, pcd2).min()` or `scipy.spatial.distance.cdist(ee_cords, pcd).min(-1)`
to calculate the distance between robot gripper's 2 fingers and the nearest point on the surface of the complex articulated object.
"""

zero_shot_hint = (_common.PACKAGE_GUIDANCE + _common.NEW_TASK + _common.REWARD_GUIDANCE).rstrip()

few_shot_hint = (_common.PACKAGE_GUIDANCE + _common.FEW_SHOT_TASK + _common.REWARD_GUIDANCE).rstrip()

panda_system_prompt = intro + zero_shot_example + environment_description + additional_knowledge
panda_system_prompt_for_few_shot = panda_system_prompt

panda_first_generation_prompt = zero_shot_hint
panda_first_generation_prompt_for_few_shot = few_shot_hint