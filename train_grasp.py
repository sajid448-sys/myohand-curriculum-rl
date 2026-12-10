"""
Stage 2 training: GRASP (2a) and LIFT + HOLD (2b), starting from a trained policy.

    # 2a: start from the finished stage 1 (reach) policy
    python train_grasp.py --phase grasp --init runs/reach_20261207_1337 --steps 5000000

    # 2b: start from the finished 2a policy
    python train_grasp.py --phase lift --init runs/grasp_<time> --steps 10000000

    # continue a run of the SAME phase
    python train_grasp.py --phase lift --resume runs/lift_<time> --steps 3000000

--init   = new stage: keeps the policy and the observation scaling, resets the reward
           scaling (the reward is different now)
--resume = same stage, just more steps
"""
import argparse
import os
import time

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.running_mean_std import RunningMeanStd
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from grasp_env import make_grasp_env


def env_fn(rank, seed, phase, cube_mass=None):
    def _init():
        return Monitor(make_grasp_env(seed=seed + rank, phase=phase, cube_mass=cube_mass),
                       info_keywords=("is_success",))
    return _init


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["grasp", "lift"], required=True)
    ap.add_argument("--steps", type=int, default=5_000_000)
    ap.add_argument("--envs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--seed", type=int, default=0)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--init", help="run folder of the PREVIOUS stage to start from")
    g.add_argument("--resume", help="run folder of the SAME phase to continue")
    ap.add_argument("--model", default="final_model.zip", help="model file inside that folder")
    ap.add_argument("--cube-mass", type=float, default=None,
                    help="cube mass in kg for a weight curriculum, e.g. 0.05 (default: 0.184)")
    args = ap.parse_args()

    src = args.init or args.resume
    run_dir = os.path.join("runs", time.strftime(f"{args.phase}_%Y%m%d_%H%M"))
    os.makedirs(run_dir, exist_ok=True)
    print(f"Run folder: {run_dir}   phase: {args.phase}   from: {src}/{args.model}   envs: {args.envs}"
          f"   cube mass: {args.cube_mass or 0.184} kg")

    venv = SubprocVecEnv([env_fn(i, args.seed, args.phase, args.cube_mass) for i in range(args.envs)])
    venv = VecNormalize.load(os.path.join(src, "vecnormalize.pkl"), venv)
    venv.training, venv.norm_reward = True, True
    if args.init:
        venv.ret_rms = RunningMeanStd(shape=())      # new reward -> learn its scale afresh

    eval_env = VecNormalize(DummyVecEnv([env_fn(100, args.seed, args.phase, args.cube_mass)]),
                            training=False, norm_reward=False)
    eval_env.obs_rms = venv.obs_rms

    model = PPO.load(
        os.path.join(src, args.model), env=venv, device="cpu", tensorboard_log=run_dir,
        custom_objects={"learning_rate": 1e-4, "lr_schedule": lambda _: 1e-4, "target_kl": 0.02},
    )
    model.target_kl = 0.02

    class SyncNorm(EvalCallback):
        def _on_step(self):
            if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
                self.eval_env.obs_rms = venv.obs_rms
                venv.save(os.path.join(run_dir, "vecnormalize.pkl"))
            return super()._on_step()

    callbacks = [
        SyncNorm(eval_env, best_model_save_path=run_dir, log_path=run_dir,
                 eval_freq=max(50_000 // args.envs, 1), n_eval_episodes=20, deterministic=True),
        CheckpointCallback(save_freq=max(500_000 // args.envs, 1),
                           save_path=os.path.join(run_dir, "checkpoints"), save_vecnormalize=True),
    ]

    model.learn(total_timesteps=args.steps, callback=callbacks, progress_bar=False,
                reset_num_timesteps=False)
    model.save(os.path.join(run_dir, "final_model"))
    venv.save(os.path.join(run_dir, "vecnormalize.pkl"))
    print(f"\nDone. Check it with:\n  python play_grasp.py {run_dir} --phase {args.phase}")
