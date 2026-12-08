# MyoHand Curriculum RL: teaching a tendon-driven hand to reach, grasp and lift

A simulated human arm and hand, moved by **63 muscles pulling on tendons**, learns to reach for a cube, grasp it and lift it by **reinforcement learning (PPO)** in **MuJoCo**. The skill is taught as a curriculum: each stage starts from the policy trained in the stage before.

The project connects to my master's thesis on a cable-driven tensegrity ankle. There, joint torque = S × cable tensions was solved analytically for 3 cables; here MuJoCo computes the tendon moment arms for 63 cables, and the agent learns the tension distribution by trial and error.

## Results so far

| Stage | Task | Result | Test |
|---|---|---|---|
| 1 Reach | Palm to a cube placed anywhere on the table | **80 % success** (palm within 5 cm of the cube centre), mean final distance 3.2 cm | 20 episodes, deterministic policy, after 5M training steps |
| 2a Grasp (v1) | Close the fingers around the cube | Grip formed in **42 %** of episodes; still held at the end in **20 %** | 50 episodes, deterministic policy, after 5M further steps |
| 2a Grasp (v2) | Same, with a reward for holding the grip | training in progress | |
| 2b Lift + hold | Lift the cube 5 cm and hold it | planned | |

Stage 1 improved from 64 % to 80 % after continuing training with stabilised PPO updates (lower learning rate, `target_kl` early stopping).

## The learning problem

| | |
|---|---|
| **Model** | MyoSuite `myoarm_relocate.xml`: arm and hand with 42 bodies, 38 arm/hand joints, 63 muscles, 67 tendons, plus a table and a 5.7 cm cube |
| **State** (148 numbers) | 38 joint angles, 38 joint velocities, cube position, palm position, palm − cube vector, 63 muscle activations |
| **Action** (63 numbers) | One command per muscle in −1…+1, mapped to muscle excitation by a sigmoid |
| **Step** | 10 ms (five 2 ms physics steps) |
| **Episode** | Stage 1: 150 steps (1.5 s); stage 2: 250 steps (2.5 s) |
| **Algorithm** | PPO (Stable-Baselines3), actor and critic MLPs with 2 × 256 ReLU units, 6 parallel environments, observation and reward normalisation |

### Rewards
- **Stage 1 (reach):** `1 − tanh(10·d)` for palm-to-cube distance `d`, +1 inside 5 cm, − cube displacement, − muscle effort.
- **Stage 2a (grasp, v2):** reach term + fingertip closure + 0.2 per digit touching the cube + grip bonus + a hold bonus that grows with every step the grip lasts − a penalty for letting go. A grip is detected from MuJoCo contacts: thumb and at least one finger touching the cube from opposite sides.
- **Stage 2b (lift):** stage 2a + cube height (only while gripped) + a bonus for every step held 5 cm or more above the table.

## Repository layout

```
reach_env.py      stage 1 task: random cube position, extra observations, reach reward
train_reach.py    stage 1 training (PPO); --resume continues a run
play_reach.py     replay a reach policy in the viewer, report success rate
grasp_env.py      stage 2 task: contact-based grip detection, grasp / lift rewards, 250-step episodes
train_grasp.py    stage 2 training; --init starts from the previous stage, --resume continues
play_grasp.py     replay a grasp/lift policy, report grip rate, lift success, height, drops
explore_model.py  print the model's contents and open the interactive MuJoCo viewer
view_hand.py      look at the hand with random muscle activations
models/           trained policies (final_model.zip + vecnormalize.pkl per stage)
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

# stage 1: train, then watch and score
python train_reach.py --steps 3000000
python play_reach.py runs/reach_<time> --episodes 50 --no-view

# stage 2a: grasp, starting from the stage 1 policy
python train_grasp.py --phase grasp --init runs/reach_<time> --steps 5000000
python play_grasp.py runs/grasp_<time> --phase grasp --episodes 50 --no-view

# stage 2b: lift + hold, starting from the grasp policy
python train_grasp.py --phase lift --init runs/grasp_<time> --steps 10000000

# watch a saved model from this repository
python play_reach.py models/stage1_reach --model final_model.zip
python play_grasp.py models/stage2a_grasp_v1 --phase grasp

# learning curves
tensorboard --logdir runs      # then open http://localhost:6006
```

## Roadmap

1. Reach ✅
2. Grasp and lift (in progress)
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
