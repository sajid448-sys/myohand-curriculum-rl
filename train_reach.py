"""
Stage 1 training: teach the MyoSuite hand to REACH a cube with PPO.

    python train_reach.py                      # default 3M steps
    python train_reach.py --steps 500000       # short test run
    python train_reach.py --resume runs/reach_20261207_1229 --steps 2000000   # continue a run
    tensorboard --logdir runs                  # watch learning curves (2nd terminal)

Outputs (in ./runs/reach_<time>/):
    best_model.zip, vecnormalize.pkl, checkpoints/, TensorBoard logs
"""
import argparse
import os
import time

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from reach_env import make_reach_env


def env_fn(rank, seed):
    def _init():
        return Monitor(make_reach_env(seed=seed + rank), info_keywords=("is_success",))
    return _init


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3_000_000)
    ap.add_argument("--envs", type=int, default=max(1, (os.cpu_count() or 2) - 2),
                    help="parallel simulations (default: CPU threads - 2)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None,
                    help="continue from a finished run folder, e.g. runs/reach_20261207_1229")
    ap.add_argument("--resume-model", default="final_model.zip",
                    help="which model in that folder to continue from")
    args = ap.parse_args()

    run_dir = os.path.join("runs", time.strftime("reach_%Y%m%d_%H%M"))
    os.makedirs(run_dir, exist_ok=True)
    print(f"Run folder: {run_dir}   parallel envs: {args.envs}")

    # 1. many copies of the environment run in parallel -> more experience per second
    venv = SubprocVecEnv([env_fn(i, args.seed) for i in range(args.envs)])
    # 2. normalise observations and rewards (very important with 148 mixed-unit inputs)
    if args.resume:   # keep the old normalisation statistics, the policy was trained with them
        venv = VecNormalize.load(os.path.join(args.resume, "vecnormalize.pkl"), venv)
        venv.training, venv.norm_reward = True, True
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0)

    # separate env for evaluation (no reward normalisation, same obs statistics)
    eval_env = VecNormalize(DummyVecEnv([env_fn(100, args.seed)]), training=False, norm_reward=False)
    eval_env.obs_rms = venv.obs_rms

    # 3. the PPO agent: two neural nets (policy = what to do, value = how good is this state)
    if args.resume:
        model = PPO.load(
            os.path.join(args.resume, args.resume_model), env=venv, device="cpu",
            tensorboard_log=run_dir,
            # new, gentler update settings (the first run had approx_kl up to 0.6)
            custom_objects={"learning_rate": 1e-4, "lr_schedule": lambda _: 1e-4, "target_kl": 0.02},
        )
        model.target_kl = 0.02
        print(f"Continuing from {args.resume}/{args.resume_model}")
    else:
        model = PPO(
            "MlpPolicy",
            venv,
            n_steps=1024,          # steps per env before each update
            batch_size=2048,
            n_epochs=10,
            learning_rate=1e-4,
            target_kl=0.02,        # stop an update early if the policy changes too much
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.0,
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), log_std_init=-1.0,
                               activation_fn=torch.nn.ReLU),
            tensorboard_log=run_dir,
            seed=args.seed,
            device="cpu",          # small networks: CPU is as fast as the GPU here
            verbose=1,
        )

    class SyncNorm(EvalCallback):
        """Copy the latest observation statistics to the eval env before each evaluation."""
        def _on_step(self):
            if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
                self.eval_env.obs_rms = venv.obs_rms
                venv.save(os.path.join(run_dir, "vecnormalize.pkl"))
            return super()._on_step()

    callbacks = [
        SyncNorm(eval_env, best_model_save_path=run_dir, log_path=run_dir,
                 eval_freq=max(25_000 // args.envs, 1), n_eval_episodes=10, deterministic=True),
        CheckpointCallback(save_freq=max(250_000 // args.envs, 1),
                           save_path=os.path.join(run_dir, "checkpoints"),
                           save_vecnormalize=True),
    ]

    model.learn(total_timesteps=args.steps, callback=callbacks, progress_bar=False,
                reset_num_timesteps=not args.resume)
    model.save(os.path.join(run_dir, "final_model"))
    venv.save(os.path.join(run_dir, "vecnormalize.pkl"))
    print(f"\nDone. Watch it with:\n  python play_reach.py {run_dir}")
