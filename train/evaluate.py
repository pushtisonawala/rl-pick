"""Day 4: measure how good a trained agent is.

Plays N episodes with the trained policy (no randomness in its actions) and
prints the success rate, plus the hand-written policy's score as a yardstick.

Run from the repo root:
    python train/evaluate.py --run runs/day4_lift_fixed
    python train/evaluate.py --run runs/day4_lift_fixed --episodes 50
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from envs.heuristic_policy import heuristic_action
from envs.panda_utils import REPO_ROOT
from train.policy_loader import load_policy


def play(env, act, episodes, seed=1000):
    stats = defaultdict(list)
    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        terms, grasped, height = defaultdict(float), False, 0.0
        for _ in range(env.max_episode_steps):
            obs, reward, terminated, truncated, info = env.step(act(obs))
            for k, v in info["reward_terms"].items():
                terms[k] += v
            grasped = grasped or info["grasped"]
            height = max(height, info["cube_height"])
            if terminated or truncated:
                break
        stats["success"].append(info["is_success"])
        stats["grasped"].append(grasped)
        stats["max_height_cm"].append(100 * height)
        stats["return"].append(sum(terms.values()))
        for k, v in terms.items():
            stats[f"term:{k}"].append(v)
    return {k: float(np.mean(v)) for k, v in stats.items()}


def report(name, s):
    print(f"\n{name}")
    print(f"  success rate     {100 * s['success']:5.0f} %")
    print(f"  grasped at least once {100 * s['grasped']:.0f} %")
    print(f"  highest lift     {s['max_height_cm']:5.1f} cm (average)")
    print(f"  episode reward   {s['return']:6.1f}")
    terms = {k[5:]: v for k, v in s.items() if k.startswith("term:")}
    print("  reward by term   " + ", ".join(f"{k} {v:.1f}" for k, v in terms.items()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="folder in runs/ with model.zip")
    parser.add_argument("--checkpoint", help="a checkpoint .zip instead of the final model")
    parser.add_argument("--episodes", type=int, default=20)
    args = parser.parse_args()

    run_dir = REPO_ROOT / args.run if not Path(args.run).is_absolute() else Path(args.run)
    env, act = load_policy(run_dir, args.checkpoint)
    task = json.loads((run_dir / "config.json").read_text())["env"]["task"]

    report(f"Trained PPO ({run_dir.name}), {args.episodes} episodes", play(env, act, args.episodes))
    report("Hand-written policy, same episodes",
           play(env, lambda obs: heuristic_action(obs, task), args.episodes))


if __name__ == "__main__":
    main()
