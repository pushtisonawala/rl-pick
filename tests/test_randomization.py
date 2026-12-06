"""Checks for Day 5: randomisation, targets and the fixed test sets.
Run from the repo root:  pytest tests/"""

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np
import pytest

import evals.test_sets as test_sets
from envs.day5_params import DAY5_PARAMS, day5_params
from envs.pick_env_cpu import PickEnvCPU
from envs.scene import PickScene, SceneParams, SceneSpec, sample_scene

STILL_OPEN = np.array([0, 0, 0, -1, 0], dtype=np.float32)


# ---------------------------------------------------------- the sampler
def test_default_params_give_the_day4_cube():
    spec = sample_scene(SceneParams(), np.random.default_rng(0))
    assert len(spec.objects) == 1 and spec.target == 0
    o = spec.objects[0]
    assert (o.shape, o.size, o.mass, o.friction) == ("box", (0.04, 0.04, 0.04), 0.05, 1.0)
    assert (spec.obs_noise, spec.action_noise, spec.action_delay, spec.joint_damping) == (0, 0, 0, 1.0)


def test_every_sampled_value_is_inside_its_range():
    p = day5_params()
    for seed in range(300):
        spec = sample_scene(p, np.random.default_rng(seed))
        assert p.fewest_objects <= len(spec.objects) <= p.n_objects
        assert 0 <= spec.target < len(spec.objects)
        assert p.joint_damping_range[0] <= spec.joint_damping <= p.joint_damping_range[1]
        assert p.obs_noise_range[0] <= spec.obs_noise <= p.obs_noise_range[1]
        assert p.action_noise_range[0] <= spec.action_noise <= p.action_noise_range[1]
        assert p.action_delay_range[0] <= spec.action_delay <= p.action_delay_range[1]
        for o in spec.objects:
            assert o.shape in p.shapes
            assert p.mass_range[0] <= o.mass <= p.mass_range[1]
            assert p.friction_range[0] <= o.friction <= p.friction_range[1]
            assert all(p.width_range[0] <= s <= p.width_range[1] for s in o.size[:2])
            if o.shape == "box":
                assert p.height_range[0] <= o.size[2] <= p.height_range[1]


def test_sampled_objects_never_overlap_and_stay_in_bin():
    p = day5_params()
    half = np.array(p.bin_inner_size) / 2
    for seed in range(300):
        objs = sample_scene(p, np.random.default_rng(seed)).objects
        for i, a in enumerate(objs):
            assert np.all(np.abs(np.array([a.x, a.y]) - p.bin_center) + a.footprint_radius < half)
            for b in objs[:i]:
                assert np.hypot(a.x - b.x, a.y - b.y) >= a.footprint_radius + b.footprint_radius + p.min_gap


def test_all_shapes_and_object_counts_appear():
    p = day5_params()
    specs = [sample_scene(p, np.random.default_rng(s)) for s in range(300)]
    assert {o.shape for s in specs for o in s.objects} == set(p.shapes)
    assert {len(s.objects) for s in specs} == set(range(p.fewest_objects, p.n_objects + 1))


def test_scene_spec_survives_json():
    spec = sample_scene(day5_params(), np.random.default_rng(1))
    again = SceneSpec.from_dict(json.loads(json.dumps(spec.to_dict())))
    assert again == spec


# ---------------------------------------------------------- the built scene
def test_objects_rest_at_their_own_height():
    scene = PickScene(day5_params())
    for seed in range(10):
        scene.reset(seed=seed)
        for i, o in enumerate(scene.spec.objects):
            expected = scene.params.bin_floor_z + o.size[2] / 2
            assert scene.object_position(i)[2] == pytest.approx(expected, abs=0.004)


def test_model_constants_match_a_full_mujoco_recompute():
    """We set masses and inverse weights by formula (the GPU version can't
    call mj_setConst); they must equal what MuJoCo itself would compute."""
    scene = PickScene(day5_params())
    scene.reset(seed=3)
    m = scene.model
    names = ["body_invweight0", "dof_invweight0", "dof_M0", "dof_length"]
    ours = {n: getattr(m, n).copy() for n in names}
    mujoco.mj_setConst(m, scene.data)
    for n in names:
        np.testing.assert_allclose(ours[n], getattr(m, n), rtol=1e-6, err_msg=n)


def test_no_physics_blowups_in_random_scenes():
    env = PickEnvCPU(params=day5_params(), yaw_action=True)
    rng = np.random.default_rng(0)
    for seed in range(5):
        env.reset(seed=seed)
        for _ in range(40):
            env.step(rng.uniform(-1, 1, 5).astype(np.float32))
            assert np.abs(env.data.qvel).max() < 50


# ---------------------------------------------------------- the environment
def test_observation_and_action_sizes():
    assert PickEnvCPU().observation_space.shape == (23,)  # Day 4 layout unchanged
    assert PickEnvCPU().action_space.shape == (4,)
    env = PickEnvCPU(params=day5_params(), yaw_action=True)
    assert env.observation_space.shape == (23 + 3 + 2 + 2 + 4 * 4,)
    assert env.action_space.shape == (5,)
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)


def test_target_is_the_object_the_agent_sees():
    env = PickEnvCPU(params=day5_params(), yaw_action=True)
    for seed in range(5):
        obs, _ = env.reset(seed=seed)
        spec = env.scene_spec
        true_pos = env.scene.object_position(spec.target)
        np.testing.assert_allclose(obs[7:10], true_pos, atol=5 * spec.obs_noise + 1e-6)
        np.testing.assert_allclose(obs[23:26], spec.objects[spec.target].size, atol=1e-6)


def test_observation_noise_changes_what_is_seen_not_the_world():
    params = SceneParams(**{**DAY5_PARAMS, "obs_noise_range": (0.005, 0.005)})
    env = PickEnvCPU(params=params, yaw_action=True)
    env.reset(seed=0)
    seen = [env._observation()[7:10] for _ in range(20)]
    assert np.std(seen, axis=0).mean() > 0.002  # different every time
    assert np.allclose(np.mean(seen, axis=0), env.scene.object_position(env.scene_spec.target), atol=0.004)


def test_action_delay_holds_back_commands():
    params = SceneParams(**{**DAY5_PARAMS, "action_delay_range": (2, 2), "action_noise_range": (0, 0)})
    env = PickEnvCPU(params=params, yaw_action=True)
    env.reset(seed=0)
    forward = np.array([1, 0, 0, -1, 0], dtype=np.float32)
    start = env._prev_tcp.copy()
    for _ in range(2):
        obs, *_ = env.step(forward)
    assert obs[0] - start[0] < 0.003  # first 2 commands were still "do nothing"
    for _ in range(3):
        obs, *_ = env.step(forward)
    assert obs[0] - start[0] > 0.01  # now it moves forward


def test_replaying_a_scene_is_exact():
    env = PickEnvCPU(params=day5_params(), yaw_action=True)
    env.reset(seed=4)
    spec = env.scene_spec
    a, _ = env.reset(seed=99, options={"scene": spec})
    b, _ = env.reset(seed=99, options={"scene": spec.to_dict()})
    np.testing.assert_array_equal(a, b)
    assert env.scene_spec == spec


def test_wrist_turn_action_turns_the_gripper():
    params = SceneParams(**{**DAY5_PARAMS, "action_delay_range": (0, 0), "action_noise_range": (0, 0)})
    env = PickEnvCPU(params=params, yaw_action=True)
    env.reset(seed=0)
    for _ in range(6):
        obs, *_ = env.step(np.array([0, 0, 0, -1, 1], dtype=np.float32))
    yaw = np.arctan2(obs[28], obs[29])
    assert yaw == pytest.approx(6 * 0.15, abs=1e-6)


# ---------------------------------------------------------- the test sets
def test_test_sets_load_and_are_unchanged():
    for name in test_sets.TEST_SET_RECIPES:
        scenes = test_sets.load(name)  # raises if a fingerprint does not match
        assert len(scenes) == test_sets.TEST_SET_RECIPES[name][0]
        assert scenes[0].name == f"{name}/000"


def test_test_sets_are_reproducible():
    saved = test_sets.load("hard")
    assert test_sets.generate("hard") == saved


def test_changed_test_set_is_refused(tmp_path, monkeypatch):
    for f in test_sets.TEST_SETS_DIR.iterdir():
        shutil.copy(f, tmp_path / f.name)
    path = tmp_path / "hard.json"
    data = json.loads(path.read_text())
    data["scenes"][0]["objects"][0]["mass"] = 9.9
    path.write_text(json.dumps(data))
    monkeypatch.setattr(test_sets, "TEST_SETS_DIR", tmp_path)
    with pytest.raises(RuntimeError, match="has changed"):
        test_sets.load("hard")


def test_training_scenes_never_equal_test_scenes():
    """Training draws scenes from env seeds; none may be a test scene."""
    test_keys = {json.dumps(s.to_dict() | {"name": ""}, sort_keys=True)
                 for name in test_sets.TEST_SET_RECIPES for s in test_sets.load(name)}
    p = day5_params()
    for seed in range(500):
        spec = sample_scene(p, np.random.default_rng(seed))
        assert json.dumps(spec.to_dict(), sort_keys=True) not in test_keys
