"""Day 1, step 4: steer the gripper to (x, y, z) points with inverse kinematics.

This is the controller the RL agent will use from day 3: the agent says
"move the gripper a little in this direction", and IK turns that into
joint commands.

Run from the repo root:
    python day1/04_move_to_point.py
Output: videos/day1_move_to_point.mp4 and a printed accuracy report
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import imageio
import mujoco
import numpy as np

from envs.panda_utils import (
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    REPO_ROOT,
    ik_step,
    load_panda,
    tcp_position,
    tcp_quat,
)

FPS = 30
SECONDS_PER_TARGET = 2.5
CONTROL_EVERY = 10  # run IK every 10 physics steps (50 Hz with a 2 ms timestep)

model, data = load_panda()
down_quat = tcp_quat(model, data)  # keep the gripper pointing down, as at home

# A small "pick and place" path in the air (metres, robot base at the origin)
targets = [
    (np.array([0.50, 0.00, 0.40]), GRIPPER_OPEN),
    (np.array([0.50, 0.20, 0.20]), GRIPPER_OPEN),   # above a pretend object
    (np.array([0.50, 0.20, 0.10]), GRIPPER_OPEN),   # go down
    (np.array([0.50, 0.20, 0.10]), GRIPPER_CLOSED),  # close the gripper
    (np.array([0.50, 0.20, 0.30]), GRIPPER_CLOSED),  # lift
    (np.array([0.40, -0.25, 0.30]), GRIPPER_CLOSED),  # move over the drop zone
    (np.array([0.40, -0.25, 0.30]), GRIPPER_OPEN),   # release
]

renderer = mujoco.Renderer(model, height=480, width=640)
camera = mujoco.MjvCamera()
camera.azimuth, camera.elevation, camera.distance = 150, -30, 1.8
camera.lookat[:] = [0.4, 0, 0.25]

frames = []
steps_per_frame = int(round(1.0 / (FPS * model.opt.timestep)))
steps_per_target = int(SECONDS_PER_TARGET / model.opt.timestep)

print("target (m)              reached (m)             error (mm)")
for target_pos, gripper in targets:
    for i in range(steps_per_target):
        if i % CONTROL_EVERY == 0:
            data.ctrl[:7] = ik_step(model, data, target_pos, down_quat)
            data.ctrl[7] = gripper
        mujoco.mj_step(model, data)
        if i % steps_per_frame == 0:
            renderer.update_scene(data, camera)
            frames.append(renderer.render())
    reached = tcp_position(model, data)
    err_mm = np.linalg.norm(reached - target_pos) * 1000
    print(f"{np.round(target_pos, 3)!s:22}  {np.round(reached, 3)!s:22}  {err_mm:6.1f}")

out = REPO_ROOT / "videos" / "day1_move_to_point.mp4"
out.parent.mkdir(exist_ok=True)
imageio.mimsave(out, frames, fps=FPS)
print(f"\nSaved {len(frames)} frames to {out}")
