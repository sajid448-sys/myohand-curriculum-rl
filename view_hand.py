"""
Look at the MyoSuite arm+hand (tendon/muscle driven) in the Relocate task.

Opens a viewer with the camera on the hand, plays episodes with small random
muscle activations, and keeps the window open until you close it.

    python view_hand.py                 # random muscle twitches
    python view_hand.py --still         # muscles relaxed, just look
"""
import argparse
import time

import numpy as np
from mujoco import viewer as mj_viewer
from myosuite import make_env

ENV_ID = "myoChallengeRelocateP1-v0"

ap = argparse.ArgumentParser()
ap.add_argument("--still", action="store_true")
ap.add_argument("--slow", type=float, default=2.0, help="slow-motion factor")
args = ap.parse_args()

env = make_env(ENV_ID)
obs, _ = env.reset(seed=0)
u = env.unwrapped
m, d = u.model, u.data

print(f"{ENV_ID}: obs {obs.shape[0]}, actions (muscles) {env.action_space.shape[0]}, "
      f"tendons {m.ntendon}, episode = {env.spec.max_episode_steps} steps")
print("Close the window to exit.")

v = mj_viewer.launch_passive(m, d)
with v.lock():
    v.cam.lookat[:] = d.body("capitate_r").xpos     # centre of the hand
    v.cam.distance = 0.8
    v.cam.azimuth = 135
    v.cam.elevation = -25

rng = np.random.default_rng(0)
dt = m.opt.timestep * getattr(u, "frame_skip", 1)
while v.is_running():
    a = np.zeros(env.action_space.shape) if args.still else rng.uniform(0, 0.3, env.action_space.shape)
    obs, r, term, trunc, _ = env.step(a)
    v.sync()
    time.sleep(dt * args.slow)
    if term or trunc:
        time.sleep(0.5)
        env.reset()
env.close()
