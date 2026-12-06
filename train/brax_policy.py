"""Load a Brax PPO checkpoint (trained on the GPU with MJX) as a plain function.

    act = load_brax_policy("…/checkpoints/000050000000")
    action = act(obs)          # obs: the 46 numbers, from either version

Brax 0.14.2's own checkpoint.load_policy crashes on its own checkpoints when a
setting was left empty (it tries to look up "None" as a layer initialiser),
so this rebuilds the network the same way, skipping empty settings.
"""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
from brax.training import networks
from brax.training.acme import running_statistics
from brax.training.agents.ppo import checkpoint
from brax.training.agents.ppo import networks as ppo_networks


def load_brax_policy(ckpt_dir: str | Path, deterministic: bool = True):
    ckpt_dir = Path(ckpt_dir).resolve()  # Orbax needs an absolute path
    config = json.loads((ckpt_dir / "ppo_network_config.json").read_text())
    kwargs = {k: v for k, v in config["network_factory_kwargs"].items() if v is not None}
    kwargs["activation"] = networks.ACTIVATION[kwargs["activation"]]
    for key in [k for k in kwargs if k.endswith("kernel_init_fn")]:
        kwargs[key] = networks.KERNEL_INITIALIZER[kwargs[key]]
    obs_size = config["observation_size"]
    obs_size = obs_size["shape"][0] if isinstance(obs_size, dict) else int(obs_size)
    normalize = running_statistics.normalize if config["normalize_observations"] else (lambda x, y: x)
    network = ppo_networks.make_ppo_networks(
        obs_size, config["action_size"], preprocess_observations_fn=normalize, **kwargs)
    params = checkpoint.load(ckpt_dir)
    policy = jax.jit(ppo_networks.make_inference_fn(network)(params, deterministic=deterministic))
    key = jax.random.PRNGKey(0)

    def act(obs: np.ndarray) -> np.ndarray:
        return np.asarray(policy(jp.asarray(obs, jp.float32), key)[0])

    return act
