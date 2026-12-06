"""Checks for the day 2 scene. Run from the repo root:  pytest tests/"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from envs.scene import (
    PickScene,
    SceneParams,
    min_center_distance,
    quat_to_yaw,
    sample_object_poses,
    yaw_to_quat,
)
from envs.scripted_pick import scripted_pick, wrap_quarter_turn


@pytest.mark.parametrize("n_objects", [1, 2, 3, 4])
def test_sampler_never_overlaps_and_stays_in_bin(n_objects):
    params = SceneParams(n_objects=n_objects)
    half = np.array(params.bin_inner_size) / 2 - params.wall_margin
    for seed in range(300):
        poses = sample_object_poses(params, np.random.default_rng(seed))
        xy = np.array([[p.x, p.y] for p in poses])
        assert len(poses) == n_objects
        assert np.all(np.abs(xy - params.bin_center) <= half + 1e-9)
        for i in range(n_objects):
            for j in range(i):
                assert np.linalg.norm(xy[i] - xy[j]) >= min_center_distance(params)


def test_sampler_is_repeatable():
    params = SceneParams(n_objects=3)
    a = sample_object_poses(params, np.random.default_rng(7))
    b = sample_object_poses(params, np.random.default_rng(7))
    assert a == b


def test_sampler_refuses_impossible_scene():
    with pytest.raises(RuntimeError):
        sample_object_poses(SceneParams(n_objects=30), np.random.default_rng(0))


def test_yaw_round_trip():
    for yaw in np.linspace(-3.1, 3.1, 13):
        assert quat_to_yaw(yaw_to_quat(yaw)) == pytest.approx(yaw)


def test_wrap_quarter_turn_range():
    for a in np.linspace(-7, 7, 101):
        w = wrap_quarter_turn(a)
        assert -np.pi / 4 <= w < np.pi / 4
        # differs from a by a whole number of quarter turns
        k = (a - w) / (np.pi / 2)
        assert k == pytest.approx(round(k))


def test_cubes_rest_on_bin_floor():
    params = SceneParams(n_objects=3)
    scene = PickScene(params)
    scene.reset(seed=0)
    for i in range(3):
        z = scene.object_position(i)[2]
        assert z == pytest.approx(params.bin_floor_z + params.cube_size / 2, abs=0.002)


def test_scripted_pick_works():
    scene = PickScene()
    for seed in range(5):
        scene.reset(seed=seed)
        result = scripted_pick(scene)
        assert result.success, f"layout {seed}: {result}"
        assert result.bin_touches == 0
