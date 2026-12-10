"""
Stage 2 environment: GRASP (phase "grasp") and LIFT + HOLD (phase "lift").  Version 4.

Version 4: a grip must hold the cube from the sides (thumb not pressing on the top face,
  opposition measured horizontally). Seen in lift_20261210_2211: the thumb sometimes pinched from
  above, which counted as a grip but pressed the cube into the table.
  make_grasp_env(cube_mass=...) sets a lighter cube for a weight curriculum (default 184 g).

Version 3 (lift phase only, after run lift_20261209_1139: grip 100 %, lift 0 %, max height ~1 cm):
  holding the cube on the table paid ~5 per step, lifting 1 cm added only +0.2 and risked
  the -2 release penalty plus losing the hold streak. Now the hold bonus and release penalty
  are smaller in the lift phase, and height pays 60·h from the first millimetre.
  The grasp phase is unchanged.

Same base model and the SAME 148-number observation as stage 1, so trained
policies load directly.

Compared with reach_env.py:
  * episodes last 250 steps (2.5 s) instead of 150
  * the cube is placed resting on the table (no 5 cm drop at the start)

Version 2 changes (after run grasp_20261208_1224: grips formed in 42 % of episodes
but only 20 % were still held at the end):
  * grip is detected from real CONTACTS between finger bones and the cube
    (thumb touching + at least one finger touching on the opposite side),
    instead of fingertip distances
  * new reward terms that make HOLDING pay:
      - touch:  +0.2 for each digit (thumb, index, middle, ring, little) touching the cube
      - hold :  a bonus that grows with every consecutive step the grip lasts (up to +2/step)
      - lose :  -2 when an established grip (>= 10 steps) is let go
  * grasp success = the grip has been held for the last 0.5 s (50 steps), not just touched
"""
import gymnasium as gym
import numpy as np
from myosuite import make_env

from reach_env import BASE_ENV, OBS_KEYS

EPISODE_STEPS = 250
OBJ_XYZ_RANGE = {"high": [0.1, -0.15, 0.95], "low": [-0.1, -0.35, 0.95]}
Z_REST = 0.9283          # m, cube centre height when lying on the table (measured)
CUBE_HALF = 0.0284       # m, half the cube width
LIFT_OK = 0.05           # m, "lifted" = cube centre 5 cm above its resting height
HOLD_STEPS = 50          # 0.5 s
TIPS = ["THtip_r", "IFtip_r", "MFtip_r", "RFtip_r", "LFtip_r"]

# which bones belong to which digit (MyoSuite body names)
DIGITS = {
    "thumb":  ["firstmc_r", "proximal_thumb_r", "distal_thumb_r"],
    "index":  ["2proxph_r", "midph2_r", "distph2_r"],
    "middle": ["3proxph_r", "midph3_r", "distph3_r"],
    "ring":   ["4proxph_r", "midph4_r", "distph4_r"],
    "little": ["5proxph_r", "midph5_r", "distph5_r"],
}


class GraspReward(gym.Wrapper):
    def __init__(self, env, phase="grasp"):
        super().__init__(env)
        assert phase in ("grasp", "lift")
        self.phase = phase
        u = env.unwrapped
        m = u.model
        self.palm_sid, self.obj_sid = u.palm_sid, u.object_sid
        self.tip_sids = [m.site(t).id for t in TIPS]
        self.obj_body = m.site_bodyid[self.obj_sid]
        # body id -> digit name
        self.body_digit = {m.body(b).id: dig for dig, bodies in DIGITS.items() for b in bodies}

    # ---------------------------------------------------------------- helpers
    def _contacts(self, obj_centre):
        """Return {digit: [contact points]} for digit bones touching the cube."""
        u = self.env.unwrapped
        m, d = u.model, u.data
        touching = {}
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if b1 == self.obj_body:
                other = b2
            elif b2 == self.obj_body:
                other = b1
            else:
                continue
            dig = self.body_digit.get(other)
            if dig is not None:
                touching.setdefault(dig, []).append(c.pos - obj_centre)
        return touching

    def _state(self):
        d = self.env.unwrapped.data
        obj = d.site_xpos[self.obj_sid].copy()
        palm = d.site_xpos[self.palm_sid]
        tips = np.array([d.site_xpos[s] for s in self.tip_sids])
        tip_d = np.linalg.norm(tips - obj, axis=1)
        reach = float(np.linalg.norm(palm - obj))

        touching = self._contacts(obj)
        # Version 4: a grip must hold the cube from the SIDES. Thumb and a finger must touch
        # below the top face (contact height < 60 % of the half-width above the centre) and
        # press from opposite sides in the HORIZONTAL plane. A thumb pressing down on the top
        # (seen in run lift_20261210_2211) no longer counts: it pins the cube to the table.
        grip = False
        z_max = 0.6 * CUBE_HALF
        if "thumb" in touching:
            t = np.mean(touching["thumb"], axis=0)
            th = t[:2] / (np.linalg.norm(t[:2]) + 1e-9)
            if t[2] < z_max:
                for dig, pts in touching.items():
                    if dig == "thumb":
                        continue
                    f = np.mean(pts, axis=0)
                    if f[2] >= z_max:
                        continue
                    fh = f[:2] / (np.linalg.norm(f[:2]) + 1e-9)
                    if np.dot(th, fh) < -0.3:          # opposite sides, seen from above
                        grip = True
                        break
        height = float(obj[2] - Z_REST)
        return obj, reach, tip_d, touching, grip, height

    # ---------------------------------------------------------------- gym API
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        obj, *_ = self._state()
        self.obj_start_xy = obj[:2].copy()
        self.streak = 0          # consecutive steps with a grip
        self.hold = 0            # consecutive steps gripped AND lifted
        self.max_height = 0.0
        self.ever_lifted = False
        self.ever_gripped = False
        return obs, info

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)
        obj, reach, tip_d, touching, grip, height = self._state()
        effort = float(np.mean(np.square(action + 1) / 4))

        tip_gap = np.maximum(tip_d - (CUBE_HALF + 0.008), 0.0)
        closure = float(np.mean(1.0 - np.tanh(15.0 * tip_gap)))       # 0..1
        touch = len(touching) / 5.0                                    # 0..1
        slide = float(np.linalg.norm(obj[:2] - self.obj_start_xy))

        lost_grip = (not grip) and self.streak >= 10
        self.streak = self.streak + 1 if grip else 0

        # in the lift phase, holding on the table must NOT be the best option any more:
        # smaller hold bonus and release penalty, so the hand dares to lift (version 3)
        hold_w, lose_w = (0.02, 2.0) if self.phase == "grasp" else (0.005, 0.5)
        reward = (0.5 * (1.0 - np.tanh(10.0 * reach))
                  + 1.0 * closure
                  + 1.0 * touch
                  + 1.0 * grip
                  + hold_w * min(self.streak, 100)     # grasp: up to +2 per step; lift: up to +0.5
                  - lose_w * lost_grip
                  - 0.05 * effort)
        if not grip and not self.ever_gripped:
            reward -= 1.0 * slide

        lifted = height >= LIFT_OK
        if self.phase == "lift":
            h = float(np.clip(height, 0.0, 0.10))
            # height pays from the first millimetre, as long as >= 2 digits touch the cube
            # (version 3: 60·h, so 1 cm = +0.6, 5 cm = +3 per step; was 20·h and only with a full grip)
            reward += (len(touching) >= 2) * 60.0 * h
            reward += 3.0 * (grip and lifted)              # held up with a real grip
        self.hold = self.hold + 1 if (grip and lifted) else 0
        self.max_height = max(self.max_height, height)
        self.ever_lifted = self.ever_lifted or lifted
        self.ever_gripped = self.ever_gripped or grip

        info.update(reach_dist=reach, grip=grip, grip_streak=self.streak,
                    digits_touching=len(touching), height=height, max_height=self.max_height,
                    hold_steps=self.hold, dropped=bool(self.ever_lifted and not lifted))
        if self.phase == "grasp":
            info["is_success"] = self.streak >= HOLD_STEPS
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


def set_cube_mass(env, mass_kg):
    """Change the cube's mass (kg) and scale its rotational inertia to match."""
    u = env.unwrapped
    b = u.model.site_bodyid[u.object_sid]
    old = float(u.model.body_mass[b])
    u.model.body_mass[b] = mass_kg
    u.model.body_inertia[b] *= mass_kg / old
    return old


def make_grasp_env(seed=0, phase="grasp", cube_mass=None):
    env = make_env(BASE_ENV, obs_keys=OBS_KEYS, obj_xyz_range=OBJ_XYZ_RANGE)
    _set_time_limit(env, EPISODE_STEPS)
    if cube_mass is not None:            # weight curriculum: e.g. 0.05 -> 0.10 -> 0.184 kg
        set_cube_mass(env, cube_mass)
    env = GraspReward(env, phase=phase)
    env.reset(seed=seed)
    return env
