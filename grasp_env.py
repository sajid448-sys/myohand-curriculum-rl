"""
Stage 2 environment: GRASP (phase "grasp") and LIFT + HOLD (phase "lift").

Same base model and the SAME 148-number observation as stage 1, so the trained
reach policy can be loaded directly and keeps its reaching skill.

What changes compared with reach_env.py:
  * episodes last 250 steps (2.5 s) instead of 150: reach + grasp + lift + hold
  * the cube is placed resting on the table (no 5 cm drop at the start)
  * a new reward:
      phase "grasp": reach + fingertips around the cube + grip bonus
      phase "lift" : the same + height (only while gripped) + hold bonus
  * success:
      phase "grasp": a grip at the end of the episode
      phase "lift" : cube >= 5 cm above the table, held for the last 0.5 s (50 steps)
"""
import gymnasium as gym
import numpy as np
from myosuite import make_env

from reach_env import BASE_ENV, OBS_KEYS

EPISODE_STEPS = 250
# x/y range as in stage 1; z = 0.95 puts the cube (5.7 cm wide) resting on the table
OBJ_XYZ_RANGE = {"high": [0.1, -0.15, 0.95], "low": [-0.1, -0.35, 0.95]}
Z_REST = 0.9283          # m, height of the cube centre when lying on the table (measured)
CUBE_HALF = 0.0284       # m, half the cube width
TIP_NEAR = 0.05          # m, fingertip within 5 cm of the cube centre = touching or nearly
LIFT_OK = 0.05           # m, "lifted" = cube centre 5 cm above its resting height
HOLD_STEPS = 50          # 0.5 s held at the end of the episode = success
TIPS = ["THtip_r", "IFtip_r", "MFtip_r", "RFtip_r", "LFtip_r"]


class GraspReward(gym.Wrapper):
    def __init__(self, env, phase="grasp"):
        super().__init__(env)
        assert phase in ("grasp", "lift")
        self.phase = phase
        u = env.unwrapped
        self.palm_sid, self.obj_sid = u.palm_sid, u.object_sid
        self.tip_sids = [u.model.site(t).id for t in TIPS]

    # ---------------------------------------------------------------- helpers
    def _state(self):
        d = self.env.unwrapped.data
        obj = d.site_xpos[self.obj_sid].copy()
        palm = d.site_xpos[self.palm_sid]
        tips = np.array([d.site_xpos[s] for s in self.tip_sids])
        vecs = tips - obj                                   # fingertip -> cube centre vectors
        tip_d = np.linalg.norm(vecs, axis=1)
        reach = float(np.linalg.norm(palm - obj))

        # grip = thumb near the cube AND >= 2 fingers near it, at least one of them
        # on the OPPOSITE side of the cube from the thumb (they squeeze, not just touch)
        thumb_near = tip_d[0] < TIP_NEAR
        fingers_near = [i for i in range(1, 5) if tip_d[i] < TIP_NEAR]
        opposed = False
        if thumb_near and fingers_near:
            t = vecs[0] / (tip_d[0] + 1e-9)
            opposed = min(float(np.dot(t, vecs[i] / (tip_d[i] + 1e-9))) for i in fingers_near) < -0.2
        grip = bool(thumb_near and len(fingers_near) >= 2 and opposed)
        height = float(obj[2] - Z_REST)
        return obj, reach, tip_d, grip, height

    # ---------------------------------------------------------------- gym API
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        obj, *_ = self._state()
        self.obj_start_xy = obj[:2].copy()
        self.hold = 0
        self.max_height = 0.0
        self.ever_lifted = False
        return obs, info

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)
        obj, reach, tip_d, grip, height = self._state()
        effort = float(np.mean(np.square(action + 1) / 4))

        # distance of each fingertip from the cube SURFACE (roughly), 0 when touching
        tip_gap = np.maximum(tip_d - (CUBE_HALF + 0.008), 0.0)
        closure = float(np.mean(1.0 - np.tanh(15.0 * tip_gap)))     # 0..1

        slide = float(np.linalg.norm(obj[:2] - self.obj_start_xy))  # sideways movement

        reward = (0.5 * (1.0 - np.tanh(10.0 * reach))   # keep the palm on the cube
                  + 1.0 * closure                         # wrap the fingers around it
                  + 1.0 * grip                            # a real thumb-finger grip
                  - 0.05 * effort)
        if not grip:
            reward -= 1.0 * slide                         # don't shove it around before gripping

        lifted = height >= LIFT_OK
        if self.phase == "lift":
            h = float(np.clip(height, 0.0, 0.10))
            reward += grip * 20.0 * h                    # height counts only while gripped
            reward += 2.0 * (grip and lifted)             # bonus for every step held up
        self.hold = self.hold + 1 if (grip and lifted) else 0
        self.max_height = max(self.max_height, height)
        self.ever_lifted = self.ever_lifted or lifted

        info.update(reach_dist=reach, grip=grip, height=height, max_height=self.max_height,
                    hold_steps=self.hold,
                    dropped=bool(self.ever_lifted and not lifted))
        if self.phase == "grasp":
            info["is_success"] = grip
        else:
            info["is_success"] = self.hold >= HOLD_STEPS
        return obs, float(reward), terminated, truncated, info


def _set_time_limit(env, steps):
    w = env
    while hasattr(w, "env"):
        if isinstance(w, gym.wrappers.TimeLimit):
            w._max_episode_steps = steps
            return
        w = w.env
    raise RuntimeError("TimeLimit wrapper not found")


def make_grasp_env(seed=0, phase="grasp"):
    env = make_env(BASE_ENV, obs_keys=OBS_KEYS, obj_xyz_range=OBJ_XYZ_RANGE)
    _set_time_limit(env, EPISODE_STEPS)
    env = GraspReward(env, phase=phase)
    env.reset(seed=seed)
    return env
