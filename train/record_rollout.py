"""Day 4: record a trained agent as a GIF (for the blog: "day 4 vs. day 21").

Run from the repo root:
    python train/record_rollout.py --run runs/day4_lift_fixed
    python train/record_rollout.py --run runs/day4_lift_fixed --out videos/day4_first_rollout.gif
    python train/record_rollout.py --run runs/day4_lift_fixed --checkpoint runs/day4_lift_fixed/checkpoints/ppo_100000_steps.zip --out videos/day4_100k.gif
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import imageio.v3 as iio

from envs.panda_utils import REPO_ROOT
from train.policy_loader import load_policy

FPS = 20  # the environment takes 20 actions per second, so this is real time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--out", default="videos/day4_first_rollout.gif")
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    run_dir = REPO_ROOT / args.run
    env, act = load_policy(run_dir, args.checkpoint, render_mode="rgb_array", render_size=(300, 400))

    frames = []
    for ep in range(args.episodes):
        obs, info = env.reset(seed=args.seed + ep)
        frames.append(env.render())
        for _ in range(env.max_episode_steps):
            obs, reward, terminated, truncated, info = env.step(act(obs))
            frames.append(env.render())
            if terminated or truncated:
                break
        print(f"episode {ep}: success={info['is_success']}, "
              f"grasped={info['grasped']}, cube height={100 * info['cube_height']:.1f} cm")
        frames.extend([frames[-1]] * (FPS // 2))  # short pause between episodes

    out = REPO_ROOT / args.out
    out.parent.mkdir(exist_ok=True)
    iio.imwrite(out, frames, duration=1000 / FPS, loop=0)  # duration = ms per frame
    print(f"Saved {len(frames)} frames to {out}")


if __name__ == "__main__":
    main()
