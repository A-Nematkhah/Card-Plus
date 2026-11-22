"""Shared text for the ManiSkill benchmark prompts."""

REWARD_PARTS = """
Typically, the reward function of a manipulation task is consisted of these following parts (some part is optional, so only include it if really necessary):
1. the distance between robot's gripper and our target object
2. difference between current state of object and its goal state
3. regularization of the robot's action
4. [optional] extra constraint of the target object, which is often implied by the task instruction
5. [optional] extra constraint of the robot, which is often implied by the task instruction
...

"""

OBJECT_DESCRIPTIONS = """class ObjectPose:
    self.p : np.ndarray[(3,)] # indicate the 3D position of the simple rigid object
    self.q : np.ndarray[(4,)] # indicate the quaternion of the simple rigid object
    def inv(self,) -> ObjectPose # return a `ObjectPose` class instance, which is the inverse of the original pose
    def to_transformation_matrix(self,) -> np.ndarray[(4,4)] # return a [4, 4] numpy array, indicating the transform matrix; self.to_transformation_matrix()[:3,:3] is the rotation matrix

class RigidObject:
    self.pose : ObjectPose # indicate the 3D position and quaternion of the simple rigid object
    self.velocity : np.ndarray[(3,)] # indicate the linear velocity of the simple rigid object
    self.angular_velocity : np.ndarray[(3,)] # indicate the angular velocity of the simple rigid object
    def check_static(self,) -> bool # indicate whether this rigid object is static or not

class LinkObject:
    self.pose : ObjectPose # indicate the 3D position and quaternion of the link rigid object
    self.velocity : np.ndarray[(3,)] # indicate the linear velocity of the link rigid object
    self.angular_velocity : np.ndarray[(3,)] # indicate the angular velocity of the link rigid object
    self.qpos : float # indicate the position of the link object joint
    self.qvel : float # indicate the velocity of the link object joint
    self.target_qpos : float # indicate the target position of the link object joint
    self.target_grasp_poses : list[ObjectPose] # indicate the appropriate poses for robot to grasp in the local frame
    def local_sdf(self, positions: np.ndarray[(N,3)]) -> np.ndarray[(N,)] # take in points 3D positions, and return the signed distance of these points with respect to the link object, and the input points should be transformed to the local frame of the link object first
    def get_local_pcd(self,) -> np.ndarray[(M,3)] # get the point cloud of the link object surface in the local frame
    def get_world_pcd(self,) -> np.ndarray[(M,3)] # get the point cloud of the link object surface in the world frame

class ArticulateObject:
    self.pose : ObjectPose # indicate the 3D position and quaternion of the articulated rigid object
    self.velocity : np.ndarray[(3,)] # indicate the linear velocity of the articulated rigid object
    self.angular_velocity : np.ndarray[(3,)] # indicate the angular velocity of the articulated rigid object
    self.qpos : np.ndarray[(K,)] # indicate the position of the articulated object joint
    self.qvel : np.ndarray[(K,)] # indicate the velocity of the articulated object joint
    def get_pcd(self,) -> np.ndarray[(M,3)] # indicate the point cloud of the articulated rigid object surface in the world frame"""

SHAPING_TIPS = """Additional knowledge:
1. A staged reward could make the training more stable, you can write them in a nested if-else statement.
2. `ObjectPose` class support multiply operator `*`, for example: `ee_pose_wrt_cubeA = self.cubeA.pose.inv() * self.robot.end_effector.pose`"""

PACKAGE_GUIDANCE = """
You are allowed to use any existing python package if applicable. But only use these packages when it's really necessary.

"""

NEW_TASK = """I want it to fulfill the following task: {instruction}
"""

FEW_SHOT_TASK = """I want it to fulfill certain task, here are some tips, tricks and examples:
"""

REWARD_GUIDANCE = """1. please think step by step and tell me what does this task mean;
2. then write a function that strictly follows the following format, and the return value of the function strictly follows the Type Annotation.
`
def compute_dense_reward(self, action: np.ndarray) -> Tuple[float, Dict[str, float]]:
    ...
    return reward, {{...}}
`
The output of the reward function should consist of two items:
    (1) the total reward,
    (2) a dictionary of each individual reward component.
The code output should be formatted as a python code string: "```python ... ```". Just the function body is fine.
3. Take care of variable's type, never use the function of another python class.
4. When you writing code, you can also add some comments as your thought, like this:
```
# TODO: Here needs to be further improved
# Here the weight of the reward is 0.5, works together with xxx's reward 0.2, and yyy's reward 0.3
# Here I define a variable called stage_reward, which is used to encourage the robot to do the task in a staged way
# Here I use the function `get_distance` to calculate the distance between the object and the target
...
```
"""
