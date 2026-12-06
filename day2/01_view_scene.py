"""Day 2, step 1: open the pick scene in the interactive 3D viewer.

Run from the repo root:
    python day2/01_view_scene.py            (a random layout)
    python day2/01_view_scene.py 7          (layout number 7, same every time)
    python day2/01_view_scene.py 7 4        (layout 7 with 4 cubes)
On macOS use mjpython instead of python.

The robot holds its home pose. Double-click a cube, then Ctrl + right-drag
to throw it around and see the physics. Backspace resets.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import mujoco.viewer

from envs.scene import PickScene, SceneParams

seed = int(sys.argv[1]) if len(sys.argv) > 1 else None
n_objects = int(sys.argv[2]) if len(sys.argv) > 2 else 1

scene = PickScene(SceneParams(n_objects=n_objects))
poses = scene.reset(seed=seed)
for i, p in enumerate(poses):
    print(f"cube {i}: x={p.x:.3f} m, y={p.y:.3f} m, turned {p.yaw * 57.3:.0f} degrees")

model, data = scene.model, scene.data
with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        step_start = time.perf_counter()
        with viewer.lock():
            mujoco.mj_step(model, data)
        viewer.sync()
        time_until_next_step = model.opt.timestep - (time.perf_counter() - step_start)
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)
