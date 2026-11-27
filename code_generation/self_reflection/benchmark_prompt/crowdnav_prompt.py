from code_generation.self_reflection.crowdnav_env_utils import SENSOR_RANGE, build_config

intro = """
You are an expert in robotics, reinforcement learning and code generation.
We are going to use a holonomic mobile robot to complete given navigation tasks in the CrowdNav++ / EvoNav circle-crossing simulator (~12×12 m, 20 ORCA pedestrians that react to other humans but not to the robot). The action is a two-element velocity command. The reward receives the raw command, whose elements may be outside [-1, 1]. Use obs[2:4] for the robot's observed velocity.

Now I want you to help me write a reward function for reinforcement learning.
Typically, the reward function of a crowd-navigation task consists of these parts (include a part only if it is necessary):
1. progress toward the goal (distance reduction)
2. collision / near-collision penalties with pedestrians
3. comfort / clearance terms (minimum separation)
4. regularization of the robot's action or speed
...
""".strip()

environment_description = f"""
class BaseEnv(gym.Env):
    self.robot : Robot
    self.pre_obs : np.ndarray  # flat observation from the PREVIOUS step (same layout as obs); useful for delta progress
    # Humans are dynamic agents controlled by ORCA. Prefer the nearest-human features below;
    # do not invent attributes that are not listed.

class Robot:
    self.position : np.ndarray[(2,)]  # robot (px, py) in meters
    self.velocity : np.ndarray[(2,)]  # robot (vx, vy) in m/s
    self.goal_position : np.ndarray[(2,)]  # goal (gx, gy)
    self.radius : float
    self.goal_distance : float  # Euclidean distance from robot to goal
    self.speed : float  # ||velocity||

# Scalar / vector features available in the reward function (already computed from the observation):
self.min_separation : float  # clearance to the closest human (center distance minus radii)
self.nearest_human.distance : float
self.nearest_human.relative_position : np.ndarray[(2,)]  # human - robot
self.nearest_human.relative_velocity : np.ndarray[(2,)]
self.second_nearest_human.distance : float
self.third_nearest_human.distance : float
self.detected_human_num : float

# Flat obs layout (optional indices when reading obs / self.pre_obs):
# obs[0:2] robot pos, obs[2:4] vel, obs[4:6] goal, obs[6] radius, obs[7] min_separation,
# obs[8] nearest dist, obs[9:11] nearest rel pos, obs[11:13] nearest rel vel,
# obs[13] second nearest dist, obs[14] third nearest dist, obs[15] detected_human_num,
# then per-human [rel_px, rel_py, rel_vx, rel_vy, radius] sorted by clearance, with zero padding.

Sensor range is about {SENSOR_RANGE} meters. Prefer distances and relative quantities that are listed above.
Use local assignments, arithmetic, conditionals, and supported numeric operations such as abs, min, max, np.clip, np.sqrt, and np.linalg.norm. NumPy is available as np. Do not import packages, use loops, or define helper functions.
""".strip()

additional_knowledge = """
Additional knowledge:
1. Success means reaching the goal without colliding with any pedestrian.
2. A large positive terminal reward for success and a large negative terminal penalty for collision are common.
3. Dense shaping should encourage moving closer to the goal while keeping a safe clearance.
4. Do not invent sensors, maps, or human IDs that are not listed.
5. Use clearance only to penalize unsafe proximity. Increasing already-safe clearance should earn no bonus.
""".strip()

zero_shot_example = ""

zero_shot_hint = """
I want it to fulfill the following task: {instruction}
Write a complete function with the following signature and return type.
`
def compute_dense_reward(self, action: np.ndarray, obs: np.ndarray) -> Tuple[float, Dict[str, float]]:
    ...
    return reward, {{...}}
`
The output of the reward function should consist of two items:
    (1) the total reward,
    (2) a dictionary of each individual reward component.
Return exactly one complete function inside a ```python fence. Use comments inside the function for any explanation.
Use only the listed input attributes and their exact names (e.g. self.robot.goal_distance).
""".strip()

def build_crowdnav_system_prompt(task_name: str, *, sac_h10: bool = False, sac_humans: int | None = None) -> str:
    if sac_h10 or sac_humans is not None:
        human_num = 10 if sac_humans is None else sac_humans
        setup = (
            f"Train a plain SAC policy in CrowdNav circle-crossing with {human_num} ORCA pedestrians "
            "in a roughly 12 by 12 meter workspace. Pedestrians react to one another and "
            "ignore the robot. Both SAC and the reward use flat observations without GST "
            "or predicted trajectories. Action is a two-element command in [-1, 1], scaled "
            "by preferred speed by the simulator. Use obs[2:4] for observed velocity."
        )
        return "\n\n".join((setup, environment_description, additional_knowledge))
    config = build_config(task_name, stack="crowdnav_pp")
    predictor = "neural GST" if config.sim.predict_method == "inferred" else "constant-velocity extrapolation"
    policy_description = (
        f"The CrowdNav++ policy (PPO + self-attention SRNN) predicts pedestrian trajectories using {predictor}. "
        "Prediction trajectories are unavailable to the reward function, which reads the flat observations below."
    )
    return "\n\n".join((intro, policy_description, environment_description, additional_knowledge))


crowdnav_first_generation_prompt = zero_shot_hint
