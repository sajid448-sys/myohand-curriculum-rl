"""
Watch a trained reach policy and measure its success rate.

    python play_reach.py runs/reach_20261204_1530            # viewer
    python play_reach.py runs/reach_20261204_1530 --no-view  # just the numbers
"""
import argparse
import os
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from reach_env import make_reach_env

ap = argparse.ArgumentParser()
ap.add_argument("run_dir")
ap.add_argument("--episodes", type=int, default=20)
ap.add_argument("--no-view", action="store_true")
ap.add_argument("--slow", type=float, default=2.0)
ap.add_argument("--model", default="best_model.zip")
args = ap.parse_args()

venv = DummyVecEnv([lambda: make_reach_env(seed=1234)])
venv = VecNormalize.load(os.path.join(args.run_dir, "vecnormalize.pkl"), venv)
venv.training, venv.norm_reward = False, False
model = PPO.load(os.path.join(args.run_dir, args.model), device="cpu")

raw = venv.envs[0]
u = raw.unwrapped
viewer = None
if not args.no_view:
    from mujoco import viewer as mj_viewer
    viewer = mj_viewer.launch_passive(u.model, u.data)
    with viewer.lock():
        viewer.cam.lookat[:] = u.data.body("capitate_r").xpos
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.9, 135, -25

dt = u.model.opt.timestep * getattr(u, "frame_skip", 1)
successes, final_dists = [], []
obs = venv.reset()
ep = 0
while ep < args.episodes:
    action, _ = model.predict(obs, deterministic=True)
    obs, _, done, info = venv.step(action)
    if viewer is not None:
        if not viewer.is_running():
            break
        viewer.sync()
        time.sleep(dt * args.slow)
    if done[0]:
        final_dists.append(info[0]["reach_dist"])
        successes.append(info[0]["is_success"])
        ep += 1
        print(f"episode {ep:2d}: final palm-cube distance {100 * final_dists[-1]:5.1f} cm"
              f"  {'REACHED' if successes[-1] else ''}")

print(f"\nSuccess rate: {100 * np.mean(successes):.0f} %   "
      f"mean final distance: {100 * np.mean(final_dists):.1f} cm")

if viewer is not None:
    viewer.close()      # close the window cleanly (avoids the GLXBadDrawable messages)
venv.close()
