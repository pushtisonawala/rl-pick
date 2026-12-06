"""Day 2, step 2: show what the random sampler makes.

Builds 8 random layouts (top row: 1 cube, bottom row: 4 cubes), checks that
no two cubes overlap and every cube is inside the bin, and saves one picture
of all 8.

Run from the repo root:
    python day2/02_random_scenes.py
Output: videos/day2_random_scenes.png
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import imageio
import mujoco
import numpy as np

from envs.panda_utils import REPO_ROOT
from envs.scene import PickScene, SceneParams, min_center_distance

camera = mujoco.MjvCamera()
camera.azimuth, camera.elevation, camera.distance = 180, -60, 0.55
camera.lookat[:] = [0.50, 0.15, 0.0]

rows = []
for n_objects in (1, 4):
    params = SceneParams(n_objects=n_objects)
    scene = PickScene(params)
    renderer = mujoco.Renderer(scene.model, height=240, width=240)
    pictures = []
    for seed in range(4):
        scene.reset(seed=seed)
        xy = np.array([scene.object_position(i)[:2] for i in range(n_objects)])

        # Check 1: every pair of cubes is far enough apart
        gaps = [np.linalg.norm(xy[i] - xy[j]) for i in range(n_objects) for j in range(i)]
        closest = min(gaps) if gaps else float("inf")
        # Check 2: every cube is inside the bin walls
        inside = np.all(np.abs(xy - params.bin_center) < np.array(params.bin_inner_size) / 2)

        spacing = (f"closest pair {closest * 100:.1f} cm apart "
                   f"(needs >= {min_center_distance(params) * 100:.1f})" if gaps else "only one cube")
        print(f"{n_objects} cube(s), layout {seed}: {spacing}, all inside bin: {bool(inside)}")
        renderer.update_scene(scene.data, camera)
        pictures.append(renderer.render())
    rows.append(np.concatenate(pictures, axis=1))

out = REPO_ROOT / "videos" / "day2_random_scenes.png"
out.parent.mkdir(exist_ok=True)
imageio.imwrite(out, np.concatenate(rows, axis=0))
print(f"\nSaved {out}")
