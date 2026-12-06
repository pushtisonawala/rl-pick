"""Day 1, step 2: open the interactive 3D viewer.

Run from the repo root:
    python day1/02_view_panda.py
On macOS use:  mjpython day1/02_view_panda.py

In the viewer:
  - drag with the left mouse button to rotate, right button to pan, scroll to zoom
  - double-click a link, then Ctrl + right-drag to push it around
  - open the "Control" panel on the right and drag the actuator sliders
  - press Space to pause, Backspace to reset
Close the window to quit.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco.viewer

from envs.panda_utils import load_panda

model, data = load_panda()
with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        step_start = time.perf_counter()
        with viewer.lock():
            mujoco.mj_step(model, data)
        viewer.sync()
        time_until_next_step = model.opt.timestep - (time.perf_counter() - step_start)
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)
