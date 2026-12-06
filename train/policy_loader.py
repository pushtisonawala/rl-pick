"""Load a trained run (model + observation normaliser) as a plain function.

The policy was trained on normalised observations (VecNormalize), so the
same normalisation must be applied when playing it. This hides that detail:

    env, act = load_policy(Path("runs/day4_lift_fixed"))
    action = act(obs)
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from envs.pick_env_cpu import PickEnvCPU


def load_policy(run_dir: Path, checkpoint: str | None = None, render_mode=None, render_size=(480, 640)):
    config = json.loads((run_dir / "config.json").read_text())
    env = PickEnvCPU(render_mode=render_mode, render_size=render_size, **config["env"])

    if checkpoint:
        model_path = Path(checkpoint)
        # CheckpointCallback saves e.g. ppo_200000_steps.zip and
        # ppo_vecnormalize_200000_steps.pkl next to each other
        steps = model_path.stem.split("_")[-2]
        norm_path = model_path.with_name(f"ppo_vecnormalize_{steps}_steps.pkl")
    else:
        model_path, norm_path = run_dir / "model.zip", run_dir / "vecnormalize.pkl"

    model = PPO.load(model_path, device="cpu")
    with open(norm_path, "rb") as f:
        normaliser = pickle.load(f)
    mean, var = normaliser.obs_rms.mean, normaliser.obs_rms.var
    eps, clip = normaliser.epsilon, normaliser.clip_obs

    def act(obs: np.ndarray) -> np.ndarray:
        normed = np.clip((obs - mean) / np.sqrt(var + eps), -clip, clip).astype(np.float32)
        action, _ = model.predict(normed, deterministic=True)
        return action

    return env, act
