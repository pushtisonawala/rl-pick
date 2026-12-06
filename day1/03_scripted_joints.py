"""Day 1, step 3: move the arm through a few joint poses and open/close the
gripper, and save the result as a video.

Run from the repo root:
    python day1/03_scripted_joints.py
Output: videos/day1_joints.mp4
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import imageio
import mujoco
import numpy as np

from envs.panda_utils import GRIPPER_CLOSED, GRIPPER_OPEN, REPO_ROOT, load_panda

FPS = 30
SECONDS_PER_POSE = 2.0

model, data = load_panda()
home = data.ctrl[:7].copy()

# Each waypoint: 7 joint angles (radians) + gripper command
waypoints = [
    (home, GRIPPER_OPEN),
    (home + np.array([0.8, 0.3, 0, -0.3, 0, 0.2, 0]), GRIPPER_OPEN),
    (home + np.array([0.8, 0.3, 0, -0.3, 0, 0.2, 0]), GRIPPER_CLOSED),
    (home + np.array([-0.8, 0.4, 0, -0.2, 0, 0.3, 0.5]), GRIPPER_CLOSED),
    (home + np.array([-0.8, 0.4, 0, -0.2, 0, 0.3, 0.5]), GRIPPER_OPEN),
    (home, GRIPPER_OPEN),
]

renderer = mujoco.Renderer(model, height=480, width=640)
camera = mujoco.MjvCamera()
camera.azimuth, camera.elevation, camera.distance = 135, -25, 2.0
camera.lookat[:] = [0.3, 0, 0.4]

frames = []
steps_per_frame = int(round(1.0 / (FPS * model.opt.timestep)))
steps_per_pose = int(SECONDS_PER_POSE / model.opt.timestep)

prev_q = data.ctrl[:7].copy()
for target_q, gripper in waypoints:
    for i in range(steps_per_pose):
        # Smoothly blend from the previous pose to the target (no jerky jumps)
        alpha = min(1.0, (i + 1) / (0.7 * steps_per_pose))
        data.ctrl[:7] = (1 - alpha) * prev_q + alpha * target_q
        data.ctrl[7] = gripper
        mujoco.mj_step(model, data)
        if i % steps_per_frame == 0:
            renderer.update_scene(data, camera)
            frames.append(renderer.render())
    prev_q = target_q

out = REPO_ROOT / "videos" / "day1_joints.mp4"
out.parent.mkdir(exist_ok=True)
imageio.mimsave(out, frames, fps=FPS)
print(f"Saved {len(frames)} frames to {out}")
