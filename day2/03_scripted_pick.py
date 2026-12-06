"""Day 2, step 3: a hand-written pick, to prove the scene works.

Runs the scripted pick (envs/scripted_pick.py) on many random layouts and
reports how many succeed. Films the first 3 as a video.

Run from the repo root:
    python day2/03_scripted_pick.py          (20 layouts)
    python day2/03_scripted_pick.py 100      (100 layouts)
Output: videos/day2_scripted_pick.mp4 and a printed report
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import imageio
import mujoco
import numpy as np

from envs.panda_utils import REPO_ROOT
from envs.scene import PickScene
from envs.scripted_pick import scripted_pick

N_EPISODES = int(sys.argv[1]) if len(sys.argv) > 1 else 20
N_FILMED = 3
FPS = 30

scene = PickScene()
model, data = scene.model, scene.data

renderer = mujoco.Renderer(model, height=480, width=640)
camera = mujoco.MjvCamera()
camera.azimuth, camera.elevation, camera.distance = 145, -22, 1.75
camera.lookat[:] = [0.35, -0.05, 0.25]
steps_per_frame = int(round(1.0 / (FPS * model.opt.timestep)))
frames = []


def record(step: int) -> None:
    if step % steps_per_frame == 0:
        renderer.update_scene(data, camera)
        frames.append(renderer.render())


print("layout  cube x, y (m)    turned   lifted  placed  touched bin")
successes = 0
for seed in range(N_EPISODES):
    pose = scene.reset(seed=seed)[0]
    filming = seed < N_FILMED
    result = scripted_pick(scene, on_step=record if filming else None)
    successes += result.success
    print(f"{seed:6d}  {pose.x:.3f}, {pose.y:.3f}   {np.degrees(pose.yaw):5.0f} deg   "
          f"{'yes' if result.lifted else 'NO ':6s}  {'yes' if result.placed else 'NO ':6s}  "
          f"{'YES' if result.bin_touches else 'no'}")
    if filming:
        frames.extend([frames[-1]] * (FPS // 2))  # half a second pause between picks

print(f"\nSucceeded on {successes} of {N_EPISODES} layouts ({100 * successes / N_EPISODES:.0f}%)")

out = REPO_ROOT / "videos" / "day2_scripted_pick.mp4"
out.parent.mkdir(exist_ok=True)
imageio.mimsave(out, frames, fps=FPS)
print(f"Saved {len(frames)} frames to {out}")
