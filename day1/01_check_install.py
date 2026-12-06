"""Day 1, step 1: check that everything is installed and the robot loads.

Run from the repo root:
    python day1/01_check_install.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gymnasium
import mujoco
import numpy as np
import stable_baselines3

from envs.panda_utils import load_panda, tcp_position

print(f"Python            {sys.version.split()[0]}")
print(f"MuJoCo            {mujoco.__version__}")
print(f"Gymnasium         {gymnasium.__version__}")
print(f"Stable-Baselines3 {stable_baselines3.__version__}")
print(f"NumPy             {np.__version__}")

model, data = load_panda()
print("\nPanda loaded.")
print(f"  bodies: {model.nbody}, joints: {model.njnt}, actuators: {model.nu}")
print(f"  timestep: {model.opt.timestep} s")
print(f"  gripper (TCP) position at home: {np.round(tcp_position(model, data), 3)}")

# Step the physics for 1 simulated second while holding the home pose
for _ in range(int(1.0 / model.opt.timestep)):
    mujoco.mj_step(model, data)
print(f"  after 1 s of simulation, TCP at: {np.round(tcp_position(model, data), 3)}")
print("\nAll good. Move on to 02_view_panda.py")
