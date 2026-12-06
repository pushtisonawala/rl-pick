"""Day 6: train Brax PPO on the MJX pick environment (GPU; Colab).

Run from the repo root:
    python train/train_brax_mjx.py --ckpt-dir /content/drive/MyDrive/rl-pick/day6_lift
    python train/train_brax_mjx.py --smoke --ckpt-dir runs/brax_smoke     (tiny CPU check)

What it does:
  1. Makes (or loads) a bank of training scenes with the CPU sampler, and a
     separate small "validation" bank for the evaluations during training.
     The fixed test sets in evals/ are never used here.
  2. Wraps the environment for Brax: many copies at once, a 150-step episode
     limit, and a brand-new scene from the bank after every episode
     (full_reset=True).
  3. Trains PPO and saves a checkpoint (policy weights) at every evaluation,
     so a Colab disconnect loses at most one evaluation's worth of work.
     Restart from the latest with --restore.
  4. Writes progress.json (reward, success, time) next to the checkpoints.
"""

import argparse
import functools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
import jax.numpy as jp


def _device_put_replicated(x, devices):
    """Stand-in for jax.device_put_replicated, which JAX 0.12 removed but
    Brax 0.14.2 still calls: one copy of x per device, stacked on a new
    first axis (what pmap expects), placed on those devices."""
    stacked = jax.tree.map(lambda a: jp.stack([jp.asarray(a)] * len(devices)), x)
    sharding = jax.sharding.NamedSharding(jax.sharding.Mesh(devices, ("d",)), jax.sharding.PartitionSpec("d"))
    return jax.device_put(stacked, sharding)


try:
    jax.device_put_replicated  # noqa: B018  (older JAX: still there)
except AttributeError:
    jax.device_put_replicated = _device_put_replicated

from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo
from mujoco_playground import wrapper

from envs.day5_params import day5_params
from envs.pick_env_mjx import PickEnvMJX
from envs.scene_bank import load_scene_bank, make_scene_bank, save_scene_bank

TRAIN_BANK_SEED = 1  # training scenes (the test sets use their own seed, never this)
VALID_BANK_SEED = 2  # validation scenes, only for evaluations during training

FULL = dict(  # close to MuJoCo Playground's Panda pick-cube settings
    num_timesteps=30_000_000, num_envs=2048, batch_size=512, num_minibatches=32,
    unroll_length=10, num_updates_per_batch=8, learning_rate=1e-3, entropy_cost=1e-2,
    discounting=0.97, reward_scaling=1.0, num_evals=16, num_eval_envs=256,
    bank_size=20_000, valid_size=512, episode_length=150, hidden=(256, 256, 256),
)
SMOKE = dict(  # just enough to prove it compiles, trains and saves (CPU, minutes)
    num_timesteps=800, num_envs=4, batch_size=2, num_minibatches=2,
    unroll_length=5, num_updates_per_batch=1, learning_rate=1e-3, entropy_cost=1e-2,
    discounting=0.97, reward_scaling=1.0, num_evals=2, num_eval_envs=2,
    bank_size=16, valid_size=4, episode_length=20, hidden=(32, 32),
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-dir", required=True, help="where checkpoints go (e.g. on Google Drive)")
    parser.add_argument("--task", default="lift", choices=["lift", "place"])
    parser.add_argument("--smoke", action="store_true", help="tiny run to check everything works")
    parser.add_argument("--timesteps", type=int)
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--bank", help="scene bank .npz to load or create (default: in ckpt-dir)")
    parser.add_argument("--restore", help="checkpoint folder to continue from")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg = dict(SMOKE if args.smoke else FULL)
    if args.timesteps:
        cfg["num_timesteps"] = args.timesteps
    if args.num_envs:
        cfg["num_envs"] = args.num_envs
    ckpt_dir = Path(args.ckpt_dir).resolve()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    params = day5_params()
    print(f"JAX devices: {jax.devices()}")

    # 1. Scene banks (made once with the CPU sampler, then reused)
    bank_path = Path(args.bank) if args.bank else ckpt_dir / f"scene_bank_{cfg['bank_size']}.npz"
    if bank_path.exists():
        bank = load_scene_bank(bank_path)
        print(f"Loaded {len(bank['target'])} training scenes from {bank_path}")
    else:
        start = time.time()
        bank = make_scene_bank(params, cfg["bank_size"], seed=TRAIN_BANK_SEED)
        save_scene_bank(bank, bank_path)
        print(f"Made {cfg['bank_size']} training scenes in {time.time() - start:.0f} s -> {bank_path}")
    valid = make_scene_bank(params, cfg["valid_size"], seed=VALID_BANK_SEED)

    overrides = {"task": args.task, "episode_length": cfg["episode_length"]}
    env = PickEnvMJX(params, bank, config_overrides=overrides)
    eval_env = PickEnvMJX(params, valid, config_overrides=overrides)

    # 2-3. Train
    log = []
    start = time.time()

    def progress(step, metrics):
        row = {"step": int(step), "minutes": round((time.time() - start) / 60, 2)}
        row.update({k: float(v) for k, v in metrics.items() if k.startswith("eval/")})
        log.append(row)
        (ckpt_dir / "progress.json").write_text(json.dumps(log, indent=1))
        steps = cfg["episode_length"]
        print(f"step {step:>11,}  {row['minutes']:7.1f} min  "
              f"reward {row.get('eval/episode_reward', float('nan')):8.1f}  "
              f"successful steps per episode {row.get('eval/episode_success', float('nan')):6.1f} / {steps}  "
              f"grasping steps {row.get('eval/episode_grasped', float('nan')):6.1f}")

    network_factory = functools.partial(
        ppo_networks.make_ppo_networks,
        policy_hidden_layer_sizes=cfg["hidden"], value_hidden_layer_sizes=cfg["hidden"],
    )
    make_policy, policy_params, _ = ppo.train(
        environment=env,
        eval_env=eval_env,
        wrap_env_fn=functools.partial(wrapper.wrap_for_brax_training, full_reset=True),
        num_timesteps=cfg["num_timesteps"],
        episode_length=cfg["episode_length"],
        num_envs=cfg["num_envs"],
        batch_size=cfg["batch_size"],
        num_minibatches=cfg["num_minibatches"],
        unroll_length=cfg["unroll_length"],
        num_updates_per_batch=cfg["num_updates_per_batch"],
        learning_rate=cfg["learning_rate"],
        entropy_cost=cfg["entropy_cost"],
        discounting=cfg["discounting"],
        reward_scaling=cfg["reward_scaling"],
        normalize_observations=True,
        num_evals=cfg["num_evals"],
        num_eval_envs=cfg["num_eval_envs"],
        network_factory=network_factory,
        progress_fn=progress,
        save_checkpoint_path=str(ckpt_dir / "checkpoints"),
        restore_checkpoint_path=args.restore,
        seed=args.seed,
    )
    (ckpt_dir / "train_config.json").write_text(json.dumps({**cfg, "task": args.task}, indent=1))
    print(f"\nDone in {(time.time() - start) / 60:.1f} min. Checkpoints in {ckpt_dir / 'checkpoints'}")


if __name__ == "__main__":
    main()
