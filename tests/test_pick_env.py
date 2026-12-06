"""Checks for the day 3 Gymnasium environment. Run from the repo root:  pytest tests/"""

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from envs.heuristic_policy import heuristic_action
from envs.pick_env_cpu import PickEnvCPU

OPEN_AND_STILL = np.array([0, 0, 0, -1], dtype=np.float32)


def put_cube(env, x, y, z):
    """Teleport the cube to (x, y, z), not moving and not turned."""
    joint = env.model.joint("obj0_joint")
    q, v = joint.qposadr[0], joint.dofadr[0]
    env.data.qpos[q:q + 7] = [x, y, z, 1, 0, 0, 0]
    env.data.qvel[v:v + 6] = 0
    mujoco.mj_forward(env.model, env.data)


def run_policy(env, task, seed=0):
    """Play one episode with the hand-written policy; return the last info."""
    obs, info = env.reset(seed=seed)
    for _ in range(env.max_episode_steps):
        obs, reward, terminated, truncated, info = env.step(heuristic_action(obs, task))
        if terminated or truncated:
            break
    return info


# ------------------------------------------------------------- the basics
@pytest.mark.parametrize("task", ["lift", "place"])
def test_gymnasium_env_checker(task):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # it warns that the obs box is unbounded; that's fine
        check_env(PickEnvCPU(task=task), skip_render_check=True)


def test_reset_gives_valid_observation():
    env = PickEnvCPU()
    obs, info = env.reset(seed=0)
    assert obs.shape == (23,) and obs.dtype == np.float32
    assert env.observation_space.contains(obs)
    assert np.all(np.isfinite(obs))
    assert info["is_success"] is False and info["grasped"] is False


def test_reset_is_repeatable_and_random():
    env = PickEnvCPU(randomize=True)
    a, _ = env.reset(seed=3)
    b, _ = env.reset(seed=3)
    c, _ = env.reset(seed=4)
    np.testing.assert_array_equal(a, b)  # same seed, same layout
    assert not np.allclose(a[7:9], c[7:9])  # different seed, cube elsewhere


def test_fixed_reset_puts_cube_in_bin_centre():
    env = PickEnvCPU(randomize=False)
    for seed in range(3):
        obs, _ = env.reset(seed=seed)
        np.testing.assert_allclose(obs[7:9], env.params.bin_center, atol=1e-3)


def test_episode_is_cut_off_at_the_time_limit():
    env = PickEnvCPU(max_episode_steps=5)
    env.reset(seed=0)
    for i in range(5):
        _, _, terminated, truncated, _ = env.step(OPEN_AND_STILL)
    assert truncated and not terminated


def test_reward_is_the_sum_of_its_terms():
    env = PickEnvCPU(task="place")
    env.reset(seed=0)
    _, reward, _, _, info = env.step(env.action_space.sample())
    terms = info["reward_terms"]
    assert set(terms) == {"reach", "grasp", "lift", "place", "success", "action", "bin_contact", "failure"}
    assert reward == pytest.approx(sum(terms.values()))


def test_reach_reward_grows_as_gripper_gets_closer():
    env = PickEnvCPU(randomize=False)
    obs, _ = env.reset(seed=0)
    first = None
    for _ in range(75):  # move toward the cube with the hand-written policy
        obs, _, _, _, info = env.step(heuristic_action(obs, "lift"))
        first = first if first is not None else info["reward_terms"]["reach"]
    assert info["reward_terms"]["reach"] > first + 0.3


# ------------------------------------------------------------- success
def test_lift_success_with_hand_written_policy():
    info = run_policy(PickEnvCPU(task="lift", randomize=False), "lift")
    assert info["is_success"] and info["grasped"]
    assert info["cube_height"] >= 0.10


def test_place_success_with_hand_written_policy():
    info = run_policy(PickEnvCPU(task="place", randomize=False), "place")
    assert info["is_success"] and not info["grasped"]


def test_place_success_when_cube_rests_in_drop_zone():
    env = PickEnvCPU(task="place")
    env.reset(seed=0)
    x, y = env.params.drop_center
    put_cube(env, x, y, env.params.cube_size / 2)
    _, _, terminated, _, info = env.step(OPEN_AND_STILL)
    assert info["is_success"] and not terminated and not info["cube_lost"]


def test_no_success_while_cube_rests_in_bin():
    for task in ("lift", "place"):
        env = PickEnvCPU(task=task)
        env.reset(seed=0)
        _, _, _, _, info = env.step(OPEN_AND_STILL)
        assert not info["is_success"]


# ------------------------------------------------------------- out of the bin
def test_cube_in_bin_is_not_out_of_bin():
    env = PickEnvCPU()
    env.reset(seed=0)
    assert not env.cube_out_of_bin()


def test_cube_on_table_outside_bin_is_detected_and_ends_episode():
    env = PickEnvCPU(task="lift")
    env.reset(seed=0)
    # on the table between the bin and the drop zone
    put_cube(env, 0.50, -0.05, env.params.cube_size / 2)
    assert env.cube_out_of_bin()
    _, reward, terminated, _, info = env.step(OPEN_AND_STILL)
    assert terminated and info["cube_lost"]
    assert info["reward_terms"]["failure"] == -env.weights["failure"]


def test_cube_off_the_table_ends_episode():
    env = PickEnvCPU()
    env.reset(seed=0)
    put_cube(env, 1.5, 0.0, -0.3)  # beyond the table edge, falling
    _, _, terminated, _, info = env.step(OPEN_AND_STILL)
    assert terminated and info["cube_lost"]


def test_cube_in_drop_zone_is_not_lost_for_place_task():
    env = PickEnvCPU(task="place")
    env.reset(seed=0)
    put_cube(env, *env.params.drop_center, env.params.cube_size / 2)
    _, _, terminated, _, info = env.step(OPEN_AND_STILL)
    assert not terminated and not info["cube_lost"]
