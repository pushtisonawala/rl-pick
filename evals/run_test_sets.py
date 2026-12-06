"""Day 5: score a policy on the fixed test sets.

Run from the repo root:
    python evals/run_test_sets.py --policy heuristic            (hand-written policy)
    python evals/run_test_sets.py --run runs/day4_lift_fixed    (a trained agent)
    python evals/run_test_sets.py --run runs/X --sets single_object hard
    python evals/run_test_sets.py --brax-ckpt <checkpoint folder>  (GPU-trained, Day 6)

Prints the success rate on each set and saves the full results to
evals/results/<name>.json. A trained agent is only tested on scenes its
world can hold (e.g. the Day 4 agent has one object slot and the small bin).
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from envs.day5_params import DAY5_PARAMS
from envs.heuristic_policy import heuristic_action
from envs.panda_utils import REPO_ROOT
from envs.pick_env_cpu import PickEnvCPU
from envs.scene import SceneParams
from evals.test_sets import TEST_SET_RECIPES, load


def fits(env: PickEnvCPU, scene) -> bool:
    """Can this environment's world hold this scene?"""
    p = env.params
    if len(scene.objects) > p.n_objects:
        return False
    half = np.array(p.bin_inner_size) / 2
    centre = np.array(p.bin_center)
    return all(np.all(np.abs(np.array([o.x, o.y]) - centre) + o.footprint_radius < half) for o in scene.objects)


def run(env, act, scenes):
    rows = []
    for scene in scenes:
        if not fits(env, scene):
            continue
        obs, info = env.reset(seed=0, options={"scene": scene})
        grasped = False
        for _ in range(env.max_episode_steps):
            obs, reward, terminated, truncated, info = env.step(act(obs))
            grasped = grasped or info["grasped"]
            if terminated or truncated:
                break
        rows.append({"scene": scene.name, "success": info["is_success"], "grasped": grasped,
                     "lost": info["cube_lost"], "n_objects": len(scene.objects)})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", choices=["heuristic"], help="the hand-written policy")
    parser.add_argument("--run", help="folder in runs/ with a trained model (Stable-Baselines3)")
    parser.add_argument("--brax-ckpt", help="a Brax PPO checkpoint folder (trained with MJX)")
    parser.add_argument("--task", default="lift")
    parser.add_argument("--sets", nargs="*", default=list(TEST_SET_RECIPES))
    args = parser.parse_args()

    if args.run:
        from train.policy_loader import load_policy

        env, act = load_policy(REPO_ROOT / args.run)
        label = Path(args.run).name
    elif args.brax_ckpt:
        from train.brax_policy import load_brax_policy

        # The MJX and CPU versions see the same observation, so the GPU-trained
        # policy can play the CPU environment directly.
        act = load_brax_policy(args.brax_ckpt)
        env = PickEnvCPU(params=SceneParams(**DAY5_PARAMS), task=args.task,
                         yaw_action=True, max_episode_steps=150 if args.task == "lift" else 200)
        label = f"brax_{Path(args.brax_ckpt).parent.parent.name}_{Path(args.brax_ckpt).name}"
    elif args.policy == "heuristic":
        env = PickEnvCPU(params=SceneParams(**DAY5_PARAMS), task=args.task,
                         yaw_action=True, max_episode_steps=150 if args.task == "lift" else 200)
        act = lambda obs: heuristic_action(obs, env.task, yaw_action=True)  # noqa: E731
        label = f"heuristic_{args.task}"
    else:
        sys.exit("Give --policy heuristic, --run runs/<name> or --brax-ckpt <folder>")

    results = {"policy": label, "task": env.task, "when": datetime.now().isoformat(timespec="seconds"), "sets": {}}
    print(f"{label} on the fixed test sets ({env.task}):")
    for name in args.sets:
        rows = run(env, act, load(name))
        if not rows:
            print(f"  {name:20s}  n/a (no scene fits this agent's world)")
            continue
        rate = np.mean([r["success"] for r in rows])
        grasp = np.mean([r["grasped"] for r in rows])
        results["sets"][name] = {"success_rate": float(rate), "grasp_rate": float(grasp),
                                 "scenes": len(rows), "episodes": rows}
        print(f"  {name:20s}  success {100 * rate:5.1f} %   grasped {100 * grasp:5.1f} %   ({len(rows)} scenes)")

    out = REPO_ROOT / "evals" / "results" / f"{label}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=1))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
