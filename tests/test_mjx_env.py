"""Checks for the Day 6 MJX environment (needs requirements-gpu.txt).

Slow on a CPU (JAX compiles for a few minutes), so it only runs when asked:
    RUN_SLOW=1 pytest tests/test_mjx_env.py
The full 100-scene comparison is day6/01_parity_test.py.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("mujoco_playground")
if not os.environ.get("RUN_SLOW"):
    pytest.skip("slow: set RUN_SLOW=1 to run", allow_module_level=True)

import jax.numpy as jp

from envs.day5_params import DAY5_PARAMS
from envs.heuristic_policy import heuristic_action
from envs.pick_env_cpu import PickEnvCPU
from envs.pick_env_mjx import PickEnvMJX
from envs.scene import SceneParams, sample_scene
from envs.scene_bank import scene_bank_from_specs

PARAMS = SceneParams(**{**DAY5_PARAMS, "obs_noise_range": (0, 0), "action_noise_range": (0, 0)})


@pytest.fixture(scope="module")
def setup():
    specs = [sample_scene(PARAMS, np.random.default_rng(s)) for s in (11, 12)]
    bank = scene_bank_from_specs(specs, PARAMS)
    env = PickEnvMJX(PARAMS, bank)
    return specs, bank, env


def test_reset_from_bank_has_the_right_shapes(setup):
    _, _, env = setup
    state = jax.jit(env.reset)(jax.random.PRNGKey(0))
    assert state.obs.shape == (46,)
    assert env.action_size == 5
    assert np.isfinite(np.asarray(state.obs)).all()


def test_same_start_and_same_early_rewards_as_cpu(setup):
    specs, bank, env = setup
    cpu = PickEnvCPU(params=PARAMS, yaw_action=True, max_episode_steps=150)
    reset, step = jax.jit(env.reset_to_scene), jax.jit(env.step)
    for i, spec in enumerate(specs):
        obs, _ = cpu.reset(options={"scene": spec})
        state = reset(jax.random.PRNGKey(0), jax.tree.map(lambda x: jp.asarray(x[i]), bank))
        np.testing.assert_allclose(np.asarray(state.obs), obs, atol=1e-4)
        for _ in range(20):
            a = heuristic_action(obs, "lift", yaw_action=True)
            obs, r, *_ = cpu.step(a)
            state = step(state, jp.asarray(a))
            assert float(state.reward) == pytest.approx(r, abs=2e-3)
