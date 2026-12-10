"""
Diagnose HOW the policy holds the cube (no viewer needed).

For every step with a grip it records, per digit, where the contact points are
relative to the cube centre (above / below its middle), and where the palm is.
A grip that can lift has thumb and fingers on the SIDES (contacts near or below the
middle); a pinch from ABOVE (contacts on the top half, palm above the cube) presses
the cube into the table.

    python diagnose_grip.py runs/lift_<time> --model best_model.zip --episodes 10
"""
import argparse
import os

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from grasp_env import CUBE_HALF, make_grasp_env

ap = argparse.ArgumentParser()
ap.add_argument("run_dir")
ap.add_argument("--model", default="final_model.zip")
ap.add_argument("--episodes", type=int, default=10)
args = ap.parse_args()

venv = DummyVecEnv([lambda: make_grasp_env(seed=1234, phase="lift")])
venv = VecNormalize.load(os.path.join(args.run_dir, "vecnormalize.pkl"), venv)
venv.training, venv.norm_reward = False, False
model = PPO.load(os.path.join(args.run_dir, args.model), device="cpu")
wrapper = venv.envs[0]
while not hasattr(wrapper, "_contacts"):
    wrapper = wrapper.env
u = wrapper.env.unwrapped

contact_z = {d: [] for d in ["thumb", "index", "middle", "ring", "little"]}
palm_above, grip_steps, steps = [], 0, 0
obs = venv.reset()
ep = 0
while ep < args.episodes:
    action, _ = model.predict(obs, deterministic=True)
    obs, _, done, info = venv.step(action)
    steps += 1
    if info[0]["grip"]:
        grip_steps += 1
        obj = u.data.site_xpos[u.object_sid].copy()
        for dig, pts in wrapper._contacts(obj).items():
            contact_z[dig] += [p[2] for p in pts]
        palm_above.append(u.data.site_xpos[u.palm_sid][2] - obj[2])
    if done[0]:
        ep += 1

print(f"\nSteps with a grip: {grip_steps} of {steps} ({100 * grip_steps / max(steps, 1):.0f} %)")
print(f"Cube half-height = {100 * CUBE_HALF:.1f} cm  (contacts above +{100 * CUBE_HALF / 2:.1f} cm = top part)\n")
print(f"{'digit':<8}{'contacts':>9}{'mean height vs centre':>24}   where")
for dig, zs in contact_z.items():
    if not zs:
        print(f"{dig:<8}{0:>9}{'':>24}   never touches")
        continue
    m = 100 * float(np.mean(zs))
    where = "TOP" if m > 100 * CUBE_HALF / 2 else ("bottom half" if m < 0 else "side, upper half")
    print(f"{dig:<8}{len(zs):>9}{m:>21.1f} cm   {where}")
if palm_above:
    pa = 100 * float(np.mean(palm_above))
    print(f"\nPalm point vs cube centre while gripping: {pa:+.1f} cm  "
          f"({'palm ABOVE the cube: pinch from the top' if pa > 100 * CUBE_HALF else 'palm beside the cube'})")
os._exit(0)
