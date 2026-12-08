"""
Lesson 1 - explore the MuJoCo model we train on.

Prints what the model is made of, then opens the INTERACTIVE MuJoCo viewer.
In the viewer:
  * right panel -> "Control": one slider per muscle. Drag FDP2 (index finger
    flexor) to 1.0 and watch the index finger curl - that is one muscle pulling
    one tendon.
  * left panel -> "Rendering" -> enable "Tendon" to see the cables.
  * Space = pause/play, Backspace = reset.

    python explore_model.py
"""
import mujoco
from mujoco import viewer as mj_viewer
from myosuite import make_env

env = make_env("myoChallengeRelocateP1-v0")
env.reset(seed=0)
u = env.unwrapped
m, d = u.model, u.data

TRN = {0: "joint", 3: "tendon"}
hand_joints = [m.joint(i).name for i in range(m.njnt) if not m.joint(i).name.startswith("OBJ")]
obj_joints = [m.joint(i).name for i in range(m.njnt) if m.joint(i).name.startswith("OBJ")]
muscles = [m.actuator(i).name for i in range(m.nu)]
ligaments = [m.tendon(i).name for i in range(m.ntendon) if "ligament" in m.tendon(i).name]

print("=== myoarm_relocate.xml (MyoSuite) ===")
print(f"bodies  : {m.nbody}   (bones of shoulder, arm, wrist, 5 fingers + table + cube)")
print(f"joints  : {m.njnt} = {len(hand_joints)} arm/hand joints + {len(obj_joints)} cube joints (free x,y,z,rx,ry,rz)")
print(f"tendons : {m.ntendon} = {m.nu} muscle tendons + {len(ligaments)} shoulder ligaments")
print(f"muscles : {m.nu}  (actuators acting through a {TRN[int(m.actuator_trntype[0])]})")
print(f"timestep: {m.opt.timestep * 1000:.0f} ms physics, agent acts every "
      f"{m.opt.timestep * u.frame_skip * 1000:.0f} ms")

groups = {
    "shoulder": muscles[:15], "elbow/forearm": muscles[15:24], "wrist": muscles[24:32],
    "long finger + thumb (forearm)": muscles[32:50], "small hand muscles": muscles[50:],
}
for g, names in groups.items():
    print(f"  {g:<26}: {' '.join(names)}")

print("\nKey sites (named points) used for the task:")
for s in ["S_grasp_r", "THtip_r", "IFtip_r", "MFtip_r", "RFtip_r", "LFtip_r", "object_o", "target_o"]:
    print(f"  {s:<10} at {d.site(s).xpos.round(3)}")

print("\nOpening the interactive viewer (close the window to exit)...")
mj_viewer.launch(m, d)
