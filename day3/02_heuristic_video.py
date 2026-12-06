"""Day 3, step 2: film the hand-written policy playing the environment.

Proves the task can be solved through the same actions the RL agent will
use (move the gripper a little, open or close).

Run from the repo root:
    python day3/02_heuristic_video.py            (lift)
    python day3/02_heuristic_video.py place      (place)
Output: videos/day3_heuristic_<task>.mp4
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import imageio

from envs.heuristic_policy import heuristic_action
from envs.panda_utils import REPO_ROOT
from envs.pick_env_cpu import PickEnvCPU

task = sys.argv[1] if len(sys.argv) > 1 else "lift"
env = PickEnvCPU(task=task, randomize=False, render_mode="rgb_array")

obs, _ = env.reset(seed=0)
frames = [env.render()]
for t in range(env.max_episode_steps):
    obs, reward, terminated, truncated, info = env.step(heuristic_action(obs, task))
    frames.append(env.render())
    if terminated or truncated:
        break
print(f"{task}: success={info['is_success']} after {t + 1} steps")

out = REPO_ROOT / "videos" / f"day3_heuristic_{task}.mp4"
out.parent.mkdir(exist_ok=True)
imageio.mimsave(out, frames, fps=env.metadata["render_fps"])
print(f"Saved {len(frames)} frames to {out}")
