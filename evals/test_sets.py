"""Day 5: the fixed test sets.

A test set is a list of complete scenes (SceneSpec), generated once from a
fixed seed and saved to evals/test_sets/<name>.json. Every agent is measured
on exactly the same scenes, so scores can be compared across days.

Never train on them. They are kept apart in three ways:
  1. Their random numbers come from their own stream (TEST_SEED + set number),
     not from the training seeds.
  2. Training never reads evals/test_sets/. Only evaluation replays them,
     through env.reset(options={"scene": ...}).
  3. manifest.json stores a fingerprint (SHA-256) of every file. The tests
     check it, so a test set cannot change by accident: making a new one
     means a new name.

Build them (once):   python evals/make_test_sets.py
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from envs.day5_params import DAY5_PARAMS
from envs.scene import SceneParams, SceneSpec, sample_scene

TEST_SETS_DIR = Path(__file__).resolve().parent / "test_sets"
TEST_SEED = 20261205  # never used for training

# name -> (number of scenes, how to change the training ranges, what it measures)
TEST_SET_RECIPES = {
    "single_cube": (50, dict(
        bin_inner_size=(0.28, 0.28), n_objects=1, min_objects=1, shapes=("box",), width_range=None, height_range=None,
        mass_range=None, friction_range=(1.0, 1.0), joint_damping_range=(1.0, 1.0),
        obs_noise_range=(0.0, 0.0), action_noise_range=(0.0, 0.0), action_delay_range=(0, 0),
    ), "One 4 cm cube anywhere in the Day 2-4 bin area, no noise. The Day 4 skill, moved around."),
    "single_object": (100, dict(n_objects=1, min_objects=1),
                      "One random object (shape, size, mass, friction), with noise and delay."),
    "multi_object": (100, dict(min_objects=2),
                     "2-5 random objects; pick the red target without disturbing the rest."),
    "hard": (100, dict(
        min_objects=4, mass_range=(0.2, 0.3), friction_range=(0.6, 0.75),
        obs_noise_range=(0.004, 0.005), action_noise_range=(0.08, 0.1), action_delay_range=(2, 2),
        joint_damping_range=(1.5, 2.0),
    ), "Worst ends of every training range: crowded, heavy, slippery, noisy, late."),
    "out_of_distribution": (50, dict(
        n_objects=3, min_objects=1, width_range=(0.025, 0.055), height_range=(0.025, 0.065),
        mass_range=(0.3, 0.4), friction_range=(0.45, 0.6),
    ), "Just beyond the training ranges: smaller/larger, heavier, more slippery."),
}


def test_set_params(name: str) -> SceneParams:
    """The scene settings a test set is drawn from: the Day 5 training
    ranges, changed as its recipe says. Models always have 5 object slots."""
    _, changes, _ = TEST_SET_RECIPES[name]
    params = SceneParams(**DAY5_PARAMS)
    return replace(params, **changes)


def generate(name: str) -> list[SceneSpec]:
    count = TEST_SET_RECIPES[name][0]
    index = list(TEST_SET_RECIPES).index(name)
    rng = np.random.default_rng([TEST_SEED, index])  # its own random stream
    params = test_set_params(name)
    scenes = []
    for i in range(count):
        spec = sample_scene(params, rng)
        spec.name = f"{name}/{i:03d}"
        scenes.append(spec)
    return scenes


def fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name: str, check: bool = True) -> list[SceneSpec]:
    """Load a saved test set; with check, refuse it if it has changed."""
    path = TEST_SETS_DIR / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Build the test sets: python evals/make_test_sets.py")
    if check:
        manifest = json.loads((TEST_SETS_DIR / "manifest.json").read_text())
        if manifest["files"][path.name] != fingerprint(path):
            raise RuntimeError(f"{path.name} has changed since it was made. Test sets must not change.")
    data = json.loads(path.read_text())
    return [SceneSpec.from_dict(d) for d in data["scenes"]]
