"""Day 4: train PPO (Stable-Baselines3) on the pick environment, on the CPU.

Run from the repo root:
    python train/train_ppo_cpu.py                                   (Day 4 settings)
    python train/train_ppo_cpu.py --config train/configs/day4_lift_fixed.json
    python train/train_ppo_cpu.py --timesteps 200000                (shorter run)

Watch it learn, in a second terminal:
    tensorboard --logdir runs
then open http://localhost:6006 in a browser. The most useful graphs:
    rollout/success_rate       share of recent episodes that ended in success
    reward_terms/reach ...     how much of each reward term the agent earns
    episode/grasp_rate         share of episodes where it grasped at least once

Saves everything to runs/<name>/: the trained model, the observation
normaliser, checkpoints and the TensorBoard logs.
"""

import argparse
import json
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from envs.panda_utils import REPO_ROOT
from envs.pick_env_cpu import PickEnvCPU

DEFAULT_CONFIG = REPO_ROOT / "train" / "configs" / "day4_lift_fixed.json"


class RewardTermLogger(BaseCallback):
    """Adds each reward term (summed over an episode) to TensorBoard.

    The total reward alone can hide problems: e.g. the agent might earn lots
    of "reach" but never "grasp". Seeing every term separately shows that.
    """

    def __init__(self):
        super().__init__()
        self.running = None  # per-env sums for the episode in progress
        self.finished = defaultdict(list)  # per-term sums of finished episodes

    def _on_step(self) -> bool:
        infos, dones = self.locals["infos"], self.locals["dones"]
        if self.running is None:
            self.running = [defaultdict(float) for _ in infos]
            self.grasped = [False] * len(infos)
            self.max_height = [0.0] * len(infos)
        for i, info in enumerate(infos):
            for term, value in info["reward_terms"].items():
                self.running[i][term] += value
            self.grasped[i] = self.grasped[i] or info["grasped"]
            self.max_height[i] = max(self.max_height[i], info["cube_height"])
            if dones[i]:
                for term, total in self.running[i].items():
                    self.finished[f"reward_terms/{term}"].append(total)
                self.finished["episode/grasp_rate"].append(float(self.grasped[i]))
                self.finished["episode/max_cube_height_cm"].append(100 * self.max_height[i])
                self.finished["episode/cube_lost_rate"].append(float(info["cube_lost"]))
                self.running[i] = defaultdict(float)
                self.grasped[i], self.max_height[i] = False, 0.0
        return True

    def _on_rollout_end(self) -> None:
        for key, values in self.finished.items():
            self.logger.record(key, float(np.mean(values)))
        self.finished.clear()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--timesteps", type=int, help="override total_timesteps")
    parser.add_argument("--n-envs", type=int, help="override n_envs (parallel copies)")
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text())
    total = args.timesteps or config["total_timesteps"]
    n_envs = args.n_envs or config["n_envs"]
    run_dir = REPO_ROOT / "runs" / config["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, run_dir / "config.json")

    # Several copies of the environment, each in its own process, so the
    # CPU cores step them at the same time.
    env = make_vec_env(
        PickEnvCPU, n_envs=n_envs, seed=config["seed"],
        env_kwargs=config["env"], vec_env_cls=SubprocVecEnv if n_envs > 1 else None,
    )
    # Rescales observations and rewards to around 0 +- 1, which PPO learns
    # from much better than raw metres.
    env = VecNormalize(env, norm_obs=True, norm_reward=True, gamma=config["ppo"]["gamma"])

    model = PPO(
        "MlpPolicy", env, seed=config["seed"], verbose=1,
        tensorboard_log=str(run_dir / "tb"), **config["ppo"],
    )

    checkpoints = CheckpointCallback(
        save_freq=max(100_000 // n_envs, 1), save_path=str(run_dir / "checkpoints"),
        name_prefix="ppo", save_vecnormalize=True,
    )
    start = time.time()
    model.learn(total_timesteps=total, callback=[RewardTermLogger(), checkpoints])
    minutes = (time.time() - start) / 60

    model.save(run_dir / "model.zip")
    env.save(str(run_dir / "vecnormalize.pkl"))
    env.close()
    print(f"\nTrained {total:,} steps in {minutes:.1f} min. Saved to {run_dir}")
    print(f"Next: python train/evaluate.py --run {run_dir.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
