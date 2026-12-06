"""Day 6, step 1: parity test. Do the CPU and GPU (MJX) versions agree?

Plays the same 100 scenes in both versions:
  1. CPU: the hand-written policy plays each scene; every action is recorded.
  2. MJX: the same scenes, started from the same settled state, replay
     exactly those actions (all 100 at once).
  3. Compare, per scene: the first observation, the reward at every step,
     the total reward and the success flags.

Random noise is switched off (the two versions draw different random
numbers); action delay, sizes, masses, frictions and damping stay random.
Contact physics is chaotic and MJX computes in 32-bit numbers, so after a
grasp the two drift apart a little: the test allows for that (see PASS).

Run from the repo root (slow on a laptop CPU, ~1 min on a GPU):
    python day6/01_parity_test.py              (100 scenes)
    python day6/01_parity_test.py --scenes 10  (quick check)
Output: printed report + evals/results/parity_cpu_mjx.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
import jax.numpy as jp
import numpy as np

from envs.day5_params import DAY5_PARAMS
from envs.heuristic_policy import heuristic_action
from envs.panda_utils import REPO_ROOT
from envs.pick_env_cpu import PickEnvCPU
from envs.pick_env_mjx import PickEnvMJX
from envs.scene import SceneParams, sample_scene
from envs.scene_bank import scene_bank_from_specs

PARITY_SEED = 6  # its own random stream: not training, not test sets
STEPS = 150

# What counts as "the same"
PASS = {
    "first_obs_max_diff": 1e-4,  # every scene starts identically
    "early_reward_median_diff": 1e-3,  # first 40 steps, before contact chaos
    "success_agreement": 0.90,  # success flag (at the end) agrees in >= 90% of scenes
    "episode_reward_median_rel_diff": 0.05,  # totals within 5% (median scene)
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", type=int, default=100)
    parser.add_argument("--task", default="lift")
    parser.add_argument("--batch", type=int, default=10, help="scenes run at once in MJX")
    args = parser.parse_args()

    params = SceneParams(**{**DAY5_PARAMS, "obs_noise_range": (0.0, 0.0), "action_noise_range": (0.0, 0.0)})
    rng = np.random.default_rng(PARITY_SEED)
    specs = [sample_scene(params, rng) for _ in range(args.scenes)]

    # 1. CPU: play with the hand-written policy, record everything
    start = time.time()
    cpu = PickEnvCPU(params=params, task=args.task, yaw_action=True, max_episode_steps=STEPS)
    actions = np.zeros((args.scenes, STEPS, 5), np.float32)
    cpu_rewards = np.zeros((args.scenes, STEPS))
    cpu_success = np.zeros((args.scenes, STEPS), bool)
    lengths = np.zeros(args.scenes, int)
    first_obs = []
    for i, spec in enumerate(specs):
        obs, _ = cpu.reset(options={"scene": spec})
        first_obs.append(obs)
        for t in range(STEPS):
            a = heuristic_action(obs, args.task, yaw_action=True)
            actions[i, t] = a
            obs, r, terminated, truncated, info = cpu.step(a)
            cpu_rewards[i, t], cpu_success[i, t] = r, info["is_success"]
            if terminated:
                break
        lengths[i] = t + 1
    print(f"CPU: {args.scenes} scenes played in {time.time() - start:.0f} s", flush=True)

    # 2. MJX: same scenes, same start, same actions, all at once
    start = time.time()
    bank = scene_bank_from_specs(specs, params)
    env = PickEnvMJX(params, bank, config_overrides={"task": args.task})

    def rollout(scene, acts):
        state = env.reset_to_scene(jax.random.PRNGKey(0), scene)

        def one_step(state, a):
            state = env.step(state, a)
            return state, (state.reward, state.metrics["success"])

        _, (rewards, success) = jax.lax.scan(one_step, state, acts)
        return state.obs, rewards, success

    # In batches, so a laptop CPU does not run out of memory (a GPU can take
    # all 100 at once: --batch 100).
    play = jax.jit(jax.vmap(rollout))
    first_mjx, mjx_rewards, mjx_success = [], [], []
    for lo in range(0, args.scenes, args.batch):
        hi = min(lo + args.batch, args.scenes)
        idx = np.arange(lo, hi)
        idx = np.concatenate([idx, np.full(args.batch - len(idx), idx[-1])])  # same shape every batch
        f, r, s = play(jax.tree.map(lambda x: jp.asarray(x[idx]), bank), jp.asarray(actions[idx]))
        first_mjx.append(np.asarray(f)[: hi - lo])
        mjx_rewards.append(np.asarray(r)[: hi - lo])
        mjx_success.append(np.asarray(s)[: hi - lo])
        print(f"  MJX: scenes {lo + 1}-{hi} done ({time.time() - start:.0f} s)", flush=True)
    first_mjx = np.concatenate(first_mjx)
    mjx_rewards = np.concatenate(mjx_rewards)
    mjx_success = np.concatenate(mjx_success) > 0.5
    print(f"MJX: {args.scenes} scenes played in {time.time() - start:.0f} s (incl. compiling)")

    # 3. Compare
    rows = []
    for i in range(args.scenes):
        n = lengths[i]
        early = min(40, n)
        cpu_total, mjx_total = cpu_rewards[i, :n].sum(), mjx_rewards[i, :n].sum()
        rows.append({
            "scene": i,
            "first_obs_max_diff": float(np.abs(np.asarray(first_mjx[i]) - first_obs[i]).max()),
            "early_reward_mean_diff": float(np.abs(cpu_rewards[i, :early] - mjx_rewards[i, :early]).mean()),
            "cpu_reward": float(cpu_total), "mjx_reward": float(mjx_total),
            "reward_rel_diff": float(abs(cpu_total - mjx_total) / max(abs(cpu_total), 1.0)),
            "cpu_success": bool(cpu_success[i, n - 1]), "mjx_success": bool(mjx_success[i, n - 1]),
            "cpu_ever_success": bool(cpu_success[i, :n].any()), "mjx_ever_success": bool(mjx_success[i, :n].any()),
        })

    summary = {
        "first_obs_max_diff": max(r["first_obs_max_diff"] for r in rows),
        "early_reward_median_diff": float(np.median([r["early_reward_mean_diff"] for r in rows])),
        "success_agreement": float(np.mean([r["cpu_success"] == r["mjx_success"] for r in rows])),
        "ever_success_agreement": float(np.mean([r["cpu_ever_success"] == r["mjx_ever_success"] for r in rows])),
        "episode_reward_median_rel_diff": float(np.median([r["reward_rel_diff"] for r in rows])),
        "cpu_success_rate": float(np.mean([r["cpu_success"] for r in rows])),
        "mjx_success_rate": float(np.mean([r["mjx_success"] for r in rows])),
    }
    checks = {
        "first_obs_max_diff": summary["first_obs_max_diff"] <= PASS["first_obs_max_diff"],
        "early_reward_median_diff": summary["early_reward_median_diff"] <= PASS["early_reward_median_diff"],
        "success_agreement": summary["success_agreement"] >= PASS["success_agreement"],
        "episode_reward_median_rel_diff": summary["episode_reward_median_rel_diff"] <= PASS["episode_reward_median_rel_diff"],
    }

    print(f"\nParity on {args.scenes} scenes ({args.task}):")
    print(f"  first observation, largest difference   {summary['first_obs_max_diff']:.2e}   (pass <= {PASS['first_obs_max_diff']:.0e})")
    print(f"  reward, first 40 steps, median diff      {summary['early_reward_median_diff']:.2e}   (pass <= {PASS['early_reward_median_diff']:.0e})")
    print(f"  success flag agrees                      {100 * summary['success_agreement']:.0f} %      (pass >= {100 * PASS['success_agreement']:.0f} %)")
    print(f"  'ever succeeded' agrees                  {100 * summary['ever_success_agreement']:.0f} %")
    print(f"  episode reward, median relative diff     {100 * summary['episode_reward_median_rel_diff']:.1f} %     (pass <= {100 * PASS['episode_reward_median_rel_diff']:.0f} %)")
    print(f"  success rate: CPU {100 * summary['cpu_success_rate']:.0f} %, MJX {100 * summary['mjx_success_rate']:.0f} %")
    passed = all(checks.values())
    print("\nPARITY " + ("PASSED" if passed else "FAILED: " + ", ".join(k for k, ok in checks.items() if not ok)))

    out = REPO_ROOT / "evals" / "results" / "parity_cpu_mjx.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "pass_rules": PASS, "checks": checks,
                               "passed": passed, "scenes": rows}, indent=1))
    print(f"Saved {out}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
