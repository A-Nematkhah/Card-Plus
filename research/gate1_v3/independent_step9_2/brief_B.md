# CrowdNav H10 reward-design brief

Design one reward family for a holonomic mobile robot navigating to its assigned goal among ten pedestrians in a randomized circle crossing. Propose related variants with a common design lineage. The objectives are to reach within the robot's radius of its goal without collision, avoid uncomfortable proximity, and avoid unnecessary delay. The stock simulator advances pedestrian motion. Its human policy does not observe the robot. The time step is 0.25 s, the configured time limit is 50 s, and the wrapper caps episodes at 200 steps.

## Inputs

The observation is a flat float32 vector of length 116. The restricted executor presents numeric inputs as float64. Positions and clearances are in meters, velocities in meters per second.

| Indices (Python slices) | Meaning |
| --- | --- |
| `0:2` | Robot world position x and y |
| `2:4` | Robot world velocity x and y |
| `4:6` | Goal world position x and y |
| `6` | Robot radius |
| `7`, `8` | Minimum and nearest signed surface clearance, equal in H10 |
| `9:11`, `11:13` | Nearest human position and velocity relative to the robot, in world-aligned axes |
| `13`, `14` | Signed surface clearances to second and third nearest humans |
| `15` | Count of humans detected by the robot, with a 360-degree field of view and 5 m signed-clearance range in stock H10 |
| `16:116` | Twenty consecutive five-value blocks `[dx, dy, dvx, dvy, human_radius]`, sorted by signed clearance over all simulator humans. In H10 the first ten blocks are populated and the last ten are zero padding. Rank can change between observations. |

Signed clearance is center distance minus both radii. A negative observation clearance records geometric overlap at the observed instant. The simulator computes task events separately, so an observation-derived condition is not a native event flag.

The action is a two-element continuous holonomic command `[x, y]`, with each coordinate in `[-1, 1]` and float32 at the environment boundary. The reward receives the command before preferred-speed scaling and norm clipping in the simulator. The action is not the applied velocity.

## Function and numeric subset

Supply one Python function with signature `compute_dense_reward(self, action, obs)` or `compute_dense_reward(action, obs)`. `obs` is the actual post-transition flat observation. In the three-argument form, `self.pre_obs` is the pre-transition flat observation, including the reset observation on the first transition. The function receives no simulator object, native collision, arrival or timeout flags, clock, or history beyond those arrays. Return a finite scalar or a tuple of that scalar and a dictionary with string keys and finite numeric components.

The only optional import is `import numpy as np`. Supported calls, all positional, are `abs`, `float`, `min`, `max`, `np.abs`, `np.sqrt`, `np.exp`, `np.tanh`, `np.log`, `np.sum`, `np.mean`, `np.clip`, `np.dot`, `np.minimum`, `np.maximum`, and `np.linalg.norm`. Use local assignments, literal integer indices and slices, numeric arithmetic, comparisons, Boolean expressions and conditionals. Exponentiation accepts a literal integer exponent from 0 to 8. The executor limits source to 32,768 characters and the function AST to 2,048 nodes. Loops, comprehensions, extra functions, arbitrary imports, I/O, randomness, nonlocal state, mutation of observation/action arrays, and arbitrary attribute access are unsupported.

Interface syntax only

```python
def compute_dense_reward(self, action, obs):
    value = 0.0
    return value, {"example": value}
```
