"""Day 5, step 1: see what the randomised scenes look like.

Draws 8 random scenes from the Day 5 ranges, prints what is in each, and saves
one picture of all 8 (the target to pick is always red).

Run from the repo root:
    python day5/01_random_scenes.py
Output: videos/day5_random_scenes.png
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import imageio
import mujoco
import numpy as np

from envs.day5_params import day5_params
from envs.panda_utils import REPO_ROOT
from envs.scene import PickScene

scene = PickScene(day5_params())
renderer = mujoco.Renderer(scene.model, height=260, width=260)
camera = mujoco.MjvCamera()
camera.azimuth, camera.elevation, camera.distance = 180, -65, 0.6
camera.lookat[:] = [*scene.params.bin_center, 0.0]

pictures = []
for seed in range(8):
    scene.reset(seed=seed)
    spec = scene.spec
    things = ", ".join(
        f"{'TARGET ' if i == spec.target else ''}{o.shape} "
        f"{o.size[0] * 100:.1f}x{o.size[1] * 100:.1f}x{o.size[2] * 100:.1f} cm {o.mass * 1000:.0f} g friction {o.friction:.2f}"
        for i, o in enumerate(spec.objects))
    print(f"scene {seed}: {things}")
    print(f"          damping {spec.joint_damping:.2f}, sensor noise {spec.obs_noise * 1000:.1f} mm, "
          f"action noise {spec.action_noise:.2f}, delay {spec.action_delay} steps")
    renderer.update_scene(scene.data, camera)
    pictures.append(renderer.render())

grid = np.concatenate([np.concatenate(pictures[:4], 1), np.concatenate(pictures[4:], 1)], 0)
out = REPO_ROOT / "videos" / "day5_random_scenes.png"
out.parent.mkdir(exist_ok=True)
imageio.imwrite(out, grid)
print(f"\nSaved {out}")
