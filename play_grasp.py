"""
Watch a stage 2 policy and measure grasp / lift performance.

    python play_grasp.py runs/grasp_<time> --phase grasp                  # viewer, 10 episodes
    python play_grasp.py runs/lift_<time>  --phase lift --episodes 50 --no-view
"""
import argparse
import os
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from grasp_env import HOLD_STEPS, LIFT_OK, make_grasp_env

ap = argparse.ArgumentParser()
ap.add_argument("run_dir")
ap.add_argument("--phase", choices=["grasp", "lift"], required=True)
ap.add_argument("--episodes", type=int, default=10)
ap.add_argument("--no-view", action="store_true")
ap.add_argument("--slow", type=float, default=2.0)
ap.add_argument("--model", default="final_model.zip")
ap.add_argument("--cube-mass", type=float, default=None, help="cube mass in kg (default 0.184)")
ap.add_argument("--stochastic", action="store_true",
                help="sample actions with exploration noise, as during training")
args = ap.parse_args()

venv = DummyVecEnv([lambda: make_grasp_env(seed=1234, phase=args.phase, cube_mass=args.cube_mass)])
venv = VecNormalize.load(os.path.join(args.run_dir, "vecnormalize.pkl"), venv)
venv.training, venv.norm_reward = False, False
model = PPO.load(os.path.join(args.run_dir, args.model), device="cpu")

u = venv.envs[0].unwrapped
viewer = None
if not args.no_view:
    from mujoco import viewer as mj_viewer
    viewer = mj_viewer.launch_passive(u.model, u.data)
    with viewer.lock():
        viewer.cam.lookat[:] = u.data.body("capitate_r").xpos
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.9, 135, -25

dt = u.model.opt.timestep * getattr(u, "frame_skip", 1)
rows = []
grip_steps = 0
obs = venv.reset()
ep = 0
while ep < args.episodes:
    action, _ = model.predict(obs, deterministic=not args.stochastic)
    obs, _, done, info = venv.step(action)
    grip_steps += info[0]["grip"]
    if viewer is not None:
        if not viewer.is_running():
            break
        viewer.sync()
        time.sleep(dt * args.slow)
    if done[0]:
        i = info[0]
        rows.append(dict(grip_end=i["grip"], gripped_ever=grip_steps > 0, max_h=i["max_height"],
                         held=i["hold_steps"] >= HOLD_STEPS, dropped=i["dropped"], success=i["is_success"]))
        ep += 1
        r = rows[-1]
        print(f"episode {ep:2d}: gripped {'yes' if r['gripped_ever'] else 'no ':3}  "
              f"grip at end {'yes' if r['grip_end'] else 'no ':3}  max height {100 * r['max_h']:5.1f} cm  "
              f"{'HELD' if r['held'] else ''}{' DROPPED' if r['dropped'] else ''}"
              f"{'  SUCCESS' if r['success'] else ''}")
        grip_steps = 0

def pct(key):
    return 100 * np.mean([r[key] for r in rows]) if rows else 0.0

print(f"\nEpisodes: {len(rows)}   phase: {args.phase}   actions: {'stochastic' if args.stochastic else 'deterministic'}   cube: {args.cube_mass or 0.184} kg")
print(f"  grip formed at some point : {pct('gripped_ever'):5.0f} %")
print(f"  grip at end of episode    : {pct('grip_end'):5.0f} %")
print(f"  lifted >= {100 * LIFT_OK:.0f} cm and held   : {pct('held'):5.0f} %")
print(f"  dropped after lifting     : {pct('dropped'):5.0f} %")
print(f"  mean max height           : {100 * np.mean([r['max_h'] for r in rows]):5.1f} cm")
print(f"  SUCCESS RATE ({args.phase})      : {pct('success'):5.0f} %")

# exit immediately: avoids the harmless segmentation fault MuJoCo's viewer can
# cause while Python tears everything down
os._exit(0)
