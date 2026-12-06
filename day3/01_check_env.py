"""Day 3, step 1: check the Gymnasium environment and look inside it.

1. Runs Gymnasium's official env checker (it tests that reset/step follow the
   rules every RL library expects).
2. Prints what the agent sees (observation) and controls (action).
3. Plays one episode with random actions and one with the hand-written
   policy, and prints how much of each reward term they earned.

Run from the repo root:
    python day3/01_check_env.py            (lift task)
    python day3/01_check_env.py place      (place task)
"""

import sys
import warnings
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from gymnasium.utils.env_checker import check_env

from envs.heuristic_policy import heuristic_action
from envs.pick_env_cpu import PickEnvCPU

task = sys.argv[1] if len(sys.argv) > 1 else "lift"

with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # "observation box is unbounded": expected
    check_env(PickEnvCPU(task=task), skip_render_check=True)
print("Gymnasium env checker: passed\n")

env = PickEnvCPU(task=task, randomize=False)
print(f"Task: {task}, {env.max_episode_steps} steps per episode, {1 / env.dt:.0f} steps per second")
print(f"Action space: {env.action_space}  ->  [dx, dy, dz, grip]")
print(f"Observation space: {env.observation_space.shape[0]} numbers\n")

obs, _ = env.reset(seed=0)
names = ["gripper x", "gripper y", "gripper z", "gripper vx", "gripper vy", "gripper vz",
         "finger gap", "cube x", "cube y", "cube z", "cube qw", "cube qx", "cube qy", "cube qz",
         "cube vx", "cube vy", "cube vz", "to cube x", "to cube y", "to cube z",
         "cube to zone x", "cube to zone y", "cube to zone z"]
print("First observation:")
for name, value in zip(names, obs):
    print(f"  {name:15s} {value:7.3f}")


def play(policy, label):
    obs, _ = env.reset(seed=0)
    totals = defaultdict(float)
    for t in range(env.max_episode_steps):
        obs, reward, terminated, truncated, info = env.step(policy(obs))
        for term, value in info["reward_terms"].items():
            totals[term] += value
        if terminated or truncated:
            break
    print(f"\n{label}: {t + 1} steps, success={info['is_success']}, "
          f"total reward {sum(totals.values()):.1f}")
    for term, value in totals.items():
        print(f"  {term:12s} {value:7.1f}")


rng = np.random.default_rng(0)
play(lambda obs: rng.uniform(-1, 1, 4).astype(np.float32), "Random actions")
play(lambda obs: heuristic_action(obs, task), "Hand-written policy")
