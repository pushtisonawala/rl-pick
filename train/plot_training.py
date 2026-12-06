"""Day 4: save the learning curves of a run as one picture.

TensorBoard is the live view; this makes a still image for notes and the blog.

Run from the repo root:
    python train/plot_training.py --run runs/day4_lift_fixed
Output: runs/<name>/learning_curves.png
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")  # draw to a file, no window
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from envs.panda_utils import REPO_ROOT

PANELS = [
    ("rollout/success_rate", "Success rate", 1.0),
    ("episode/grasp_rate", "Grasped at least once", 1.0),
    ("episode/max_cube_height_cm", "Highest lift (cm)", None),
    ("rollout/ep_rew_mean", "Episode reward", None),
]
TERMS = ["reach", "grasp", "lift", "success", "action", "bin_contact"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    run_dir = REPO_ROOT / args.run

    logs = sorted((run_dir / "tb").glob("*"))
    if not logs:
        sys.exit(f"No TensorBoard logs in {run_dir / 'tb'}")
    events = EventAccumulator(str(logs[-1]))  # the most recent training run
    events.Reload()
    available = set(events.Tags()["scalars"])

    def series(tag):
        points = events.Scalars(tag)
        return [p.step for p in points], [p.value for p in points]

    fig, axes = plt.subplots(1, 5, figsize=(22, 4))
    for ax, (tag, title, top) in zip(axes, PANELS):
        if tag in available:
            ax.plot(*series(tag), color="#2b6cb0")
        ax.set_title(title)
        ax.set_xlabel("training steps")
        if top:
            ax.set_ylim(-0.05, top + 0.05)
    ax = axes[-1]
    for term in TERMS:
        tag = f"reward_terms/{term}"
        if tag in available:
            ax.plot(*series(tag), label=term)
    ax.set_title("Reward per episode, by term")
    ax.set_xlabel("training steps")
    ax.legend(fontsize=8)
    fig.tight_layout()

    out = run_dir / "learning_curves.png"
    fig.savefig(out, dpi=110)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
