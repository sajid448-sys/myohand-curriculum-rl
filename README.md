# MyoHand Curriculum RL: teaching a tendon-driven hand to reach, grasp and lift

![MuJoCo training environment: the MyoSuite arm and hand with its muscle-tendon units in red, and the cube on the table](images/myohand_render_wide.jpg)

A simulated human arm and hand, moved by **63 muscles pulling on tendons**, learns to reach for a cube, grasp it and lift it by **reinforcement learning (PPO)** in **MuJoCo**. The skill is taught as a curriculum: each stage starts from the policy trained in the stage before.

The project connects to my project thesis on a cable-driven tensegrity ankle. There, joint torque = S × cable tensions was solved analytically for 3 cables; here MuJoCo computes the tendon moment arms for 63 cables, and the agent learns the tension distribution by trial and error.

## Results so far

All results are measured with the deterministic (noise-free) policy.

| Stage | Task | Result | Test |
|---|---|---|---|
| 1 Reach | Palm to a cube placed anywhere on the table | **80 %** success (palm within 5 cm of the cube centre), mean final distance 3.2 cm | 20 episodes, after 5M steps |
| 2a Grasp v1 | Close the fingers around the cube | Grip formed in 42 %, held at the end in **20 %** | 50 episodes |
| 2a Grasp v2 | Same, contact-based grip + reward for holding | Grip held for the final 0.5 s in **62 %**, grip formed in 76 % | 50 episodes, after 8M steps |
| 2b Lift v2 | Lift the cube 5 cm and hold it | Grip formed in 100 %, lifted **0 %**, max height ≈ 1 cm | 10 episodes |
| 2b Lift v3 | Rebalanced lift reward | Lifted **0 %**, max height ≈ 1.2 cm (some episodes 2–3 cm) | 10 episodes |
| 2b Lift v4, 50 g cube | Side grips only + weight curriculum, first step | Lifted ≥ 5 cm and held for 0.5 s in **32 %**; mean max height 3.6 cm, up to 8.7 cm; dropped 2 %; grip formed 72 % | 50 episodes, 50 g cube |
| 2b Lift v4, 100 g cube | Next weight step, started from the 50 g policy | Lifted ≥ 5 cm and held for 0.5 s in **34 %**; mean max height 3.4 cm; dropped 0 %; grip formed 68 % (the `best_model` checkpoint lifted higher but dropped the cube in 20 %, 18 % success) | 50 episodes, 100 g cube |
| 2b Lift v4, 184 g cube | Full weight | training | |

Stage 1 improved from 64 % to 80 % after continuing training with stabilised PPO updates (lower learning rate, `target_kl` early stopping).

## Reward design log

Most of the work in this project is reward design: the agent does exactly what the reward pays for, by the cheapest route it can find. Each version below fixed a failure seen in the metrics.

| Version | Observed failure | Diagnosis | Change |
|---|---|---|---|
| Reach | The palm stopped 6–10 cm short of the cube | The success radius (3 cm) was smaller than the cube itself (5.7 cm wide) | Success and bonus at 5 cm, the cube's surface |
| Grasp v2 | Grips formed but were let go (20 % held) | Fingers hovering near the cube paid almost as much as gripping; letting go cost nothing; the distance-based grip test flickered | Grip detected from MuJoCo contacts, +0.2 per touching digit, a hold bonus that grows each step, −2 for letting go |
| Lift v3 | Reliable grip but no lift | Holding on the table paid ~5 per step, lifting 1 cm added only +0.2 and risked the release penalty: a local optimum | Height pays 60·h from the first millimetre, smaller hold bonus and release penalty in the lift phase |
| Lift v4 | Still no lift; in some episodes the thumb pressed on the top of the cube | `diagnose_grip.py` showed mostly side grips on average, so the likely limit is the 184 g cube's weight | Only side grips count; weight curriculum starting at 50 g. **Result: first lifts, 32 % success with 50 g, so weight was the main barrier; 34 % with 100 g, no drops** |

Details: [issue #1](../../issues/1) (lift problem), [issue #2](../../issues/2) (weight curriculum).

## The learning problem

| | |
|---|---|
| **Model** | MyoSuite `myoarm_relocate.xml`: arm and hand with 42 bodies, 38 arm/hand joints, 63 muscles, 67 tendons, plus a table and a 5.7 cm cube (184 g) |
| **State** (148 numbers) | 38 joint angles, 38 joint velocities, cube position, palm position, palm − cube vector, 63 muscle activations |
| **Action** (63 numbers) | One command per muscle in −1…+1, mapped to muscle excitation by a sigmoid |
| **Step** | 10 ms (five 2 ms physics steps) |
| **Episode** | Reach: 150 steps (1.5 s); grasp and lift: 250 steps (2.5 s) |
| **Algorithm** | PPO (Stable-Baselines3), actor and critic MLPs with 2 × 256 ReLU units, 6 parallel environments, observation and reward normalisation, learning rate 1e-4, `target_kl` 0.02 |

### Rewards (current version)
- **Reach:** `1 − tanh(10·d)` for palm-to-cube distance `d`, +1 inside 5 cm, − cube displacement, − muscle effort.
- **Grasp:** reach term + fingertip closure + 0.2 per digit touching the cube + grip bonus + a hold bonus that grows with every step the grip lasts − a penalty for letting go. A grip = thumb and at least one finger touching the cube's sides from opposite directions (MuJoCo contacts), not pressing on the top face.
- **Lift:** grasp terms (with a smaller hold bonus) + `60·h` for cube height `h` while at least two digits touch it + 3 per step while held 5 cm or more above the table with a grip.

## Repository layout

```
reach_env.py       stage 1 task: random cube position, extra observations, reach reward
train_reach.py     stage 1 training (PPO); --resume continues a run
play_reach.py      replay a reach policy in the viewer, report success rate
grasp_env.py       stage 2 task: contact-based side-grip detection, grasp / lift rewards,
                   250-step episodes, optional lighter cube
train_grasp.py     stage 2 training; --init starts from the previous stage, --resume continues,
                   --cube-mass sets the cube weight
play_grasp.py      replay a grasp/lift policy, report grip rate, lift success, height, drops
diagnose_grip.py   measure where each finger touches the cube while gripping (top vs sides)
explore_model.py   print the model's contents and open the interactive MuJoCo viewer
view_hand.py       look at the hand with random muscle activations
models/            trained policies (final_model.zip + vecnormalize.pkl per stage)
images/            renders and figures
```

## Setup

Tested on Ubuntu 24.04, Python 3.12, CPU only.

```bash
python3 -m venv ~/venvs/myo && source ~/venvs/myo/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
git clone https://github.com/MyoHub/myosuite.git ~/myosuite
pip install -e "$HOME/myosuite[rl]"
```

Run all scripts from this folder, not from the home folder (a `myosuite` clone there would shadow the installed package).

## Usage

```bash
# look at the model
python explore_model.py

# stage 1: reach
python train_reach.py --steps 3000000
python play_reach.py runs/reach_<time> --episodes 50 --no-view

# stage 2a: grasp, starting from the stage 1 policy
python train_grasp.py --phase grasp --init runs/reach_<time> --steps 5000000
python play_grasp.py runs/grasp_<time> --phase grasp --episodes 50 --no-view

# stage 2b: lift + hold, starting from the grasp policy, light cube first
python train_grasp.py --phase lift --init runs/grasp_<time> --steps 10000000 --cube-mass 0.05
python play_grasp.py runs/lift_<time> --phase lift --episodes 50 --no-view --cube-mass 0.05
python diagnose_grip.py runs/lift_<time> --episodes 10

# watch a saved model from this repository
python play_reach.py models/stage1_reach --model final_model.zip
python play_grasp.py models/stage2a_grasp_v2 --phase grasp
python play_grasp.py models/stage2b_lift_50g --phase lift --cube-mass 0.05
python play_grasp.py models/stage2b_lift_100g --phase lift --cube-mass 0.10

# learning curves
tensorboard --logdir runs      # then open http://localhost:6006

# long runs: keep the laptop from sleeping while training
systemd-inhibit --what=sleep:idle:handle-lid-switch --why="RL training" python train_grasp.py ...
```

## Roadmap

1. Reach ✅
2. Grasp ✅ (62 % held grip) · Lift: 50 g ✅ (32 %) → 100 g ✅ (34 %) → 184 g (training)
3. Relocate the cube to a target (MyoSuite `myoChallengeRelocateP1-v0`)
4. Different objects: sphere, capsule, ellipsoid, cylinder, box; 50–200 g (`myoChallengeRelocateP2-v0`)
5. Perception layer: a depth camera and a grasp detector providing grasp targets to the policy
6. Transfer study: the same curriculum on a robot-hand model

## Built with

- [MuJoCo](https://mujoco.org) physics engine
- [MyoSuite](https://github.com/MyoHub/myosuite) musculoskeletal models and tasks
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) PPO implementation, [Gymnasium](https://gymnasium.farama.org) interface

## Author

Sajid Baig, M.Sc. Electromobility, FAU Erlangen-Nürnberg
