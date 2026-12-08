"""
Stage 1 environment: REACH.

Base model : MyoSuite "myoChallengeRelocateP1-v0"
             (right arm + hand, 63 muscles pulling on tendons, a cube on a table)
What we change for stage 1:
  1. the cube starts at a RANDOM spot on the table every episode
     (otherwise the palm starts only ~7 cm away and there is nothing to learn)
  2. the observation includes where the palm is and the palm->cube vector
  3. a NEW reward that teaches reaching (the built-in reward only scores
     moving the cube to the goal, which a beginner agent never achieves)
"""
import gymnasium as gym
import numpy as np
from myosuite import make_env

BASE_ENV = "myoChallengeRelocateP1-v0"

# what the agent "sees" each step (all available in the MyoSuite obs dict)
OBS_KEYS = [
    "hand_qpos",   # 38 joint angles of shoulder, elbow, wrist, fingers
    "hand_qvel",   # 38 joint velocities
    "obj_pos",     # cube position (x, y, z)
    "palm_pos",    # palm position (x, y, z)
    "reach_err",   # palm - cube  (the vector the agent must shrink to zero)
    "act",         # 63 current muscle activations
]

# area of the table where the cube can appear (taken from MyoChallenge P2)
OBJ_XYZ_RANGE = {"high": [0.1, -0.15, 1.0], "low": [-0.1, -0.35, 1.0]}

# The cube is 5.7 cm wide (half-size 2.84 cm), so the palm point can never be
# much closer than ~3 cm to its centre without pushing it. 5 cm = palm at the
# cube's surface, which is what "reached" should mean.
SUCCESS_DIST = 0.05   # m, palm within 5 cm of the cube centre = "reached"


class ReachReward(gym.Wrapper):
    """Replaces the task reward with a reach reward and reports success."""

    def __init__(self, env):
        super().__init__(env)
        u = env.unwrapped
        self.palm_sid, self.obj_sid = u.palm_sid, u.object_sid
        self.obj_start = None

    def _dists(self):
        d = self.env.unwrapped.data
        palm, obj = d.site_xpos[self.palm_sid], d.site_xpos[self.obj_sid]
        return float(np.linalg.norm(palm - obj)), obj.copy()

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        _, self.obj_start = self._dists()
        return obs, info

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)
        reach, obj = self._dists()
        pushed = float(np.linalg.norm(obj - self.obj_start))   # did we knock the cube away?
        effort = float(np.mean(np.square(action + 1) / 4))       # muscle effort, 0..1

        reward = (
            1.0 - np.tanh(10.0 * reach)          # 0..1, rises steeply when close
            + (1.0 if reach < SUCCESS_DIST else 0.0)  # bonus for being there
            - 2.0 * pushed                       # don't shove the cube around
            - 0.05 * effort                      # don't waste muscle effort
        )
        info["reach_dist"] = reach
        info["is_success"] = reach < SUCCESS_DIST
        return obs, float(reward), terminated, truncated, info


def make_reach_env(seed=0, render_mode=None):
    env = make_env(BASE_ENV, obs_keys=OBS_KEYS, obj_xyz_range=OBJ_XYZ_RANGE)
    env = ReachReward(env)
    env.reset(seed=seed)
    return env
