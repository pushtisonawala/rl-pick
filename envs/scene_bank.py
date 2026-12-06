"""Day 6: a bank of ready-made scenes, shared by the CPU and GPU versions.

The GPU version (MJX) cannot run the Python scene sampler inside a training
step. So before training, the CPU version makes many scenes with exactly the
same sampler, lets each one settle, and stores the result as plain arrays:

    every slot's size, mass, friction, inverse weights (slot_values)
    the settled starting state: all positions (qpos) and speeds (qvel)
    the target, noise, delay and damping of the scene

The GPU version picks a random row at every reset. Because the starting
state was computed by the CPU version, both start every scene identically.

    bank = make_scene_bank(params, n_scenes=20000, seed=0)       # random scenes
    bank = scene_bank_from_specs(test_scenes, params)              # given scenes
    save_scene_bank(bank, "scene_bank.npz"); load_scene_bank(...)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from envs.scene import PickScene, SceneParams, SceneSpec, sample_scene, slot_values

SHAPE_INDEX = {"box": 0, "sphere": 1}


def _row(scene: PickScene, spec: SceneSpec) -> dict[str, np.ndarray]:
    """One scene as arrays, after letting it settle on the CPU."""
    scene.reset(spec=spec)
    params = scene.params
    n = params.n_objects
    v = slot_values(spec, params)
    size = np.zeros((n, 3))
    is_sphere = np.zeros(n)
    active = np.zeros(n)
    for i, o in enumerate(spec.objects):
        size[i] = o.size
        is_sphere[i] = SHAPE_INDEX[o.shape]
        active[i] = 1.0
    return {
        **{k: np.asarray(x, dtype=np.float32) for k, x in v.items() if not k.endswith("rgba")},
        "size": size.astype(np.float32),  # full size of each object (0 for empty slots)
        "is_sphere": is_sphere.astype(np.float32),
        "active": active.astype(np.float32),
        "target": np.int32(spec.target),
        "n_active": np.int32(len(spec.objects)),
        "joint_damping": np.float32(spec.joint_damping),
        "obs_noise": np.float32(spec.obs_noise),
        "action_noise": np.float32(spec.action_noise),
        "action_delay": np.int32(spec.action_delay),
        "qpos": scene.data.qpos.astype(np.float32).copy(),  # settled start
        "qvel": scene.data.qvel.astype(np.float32).copy(),
        "ctrl": scene.data.ctrl.astype(np.float32).copy(),
    }


def scene_bank_from_specs(specs: list[SceneSpec], params: SceneParams) -> dict[str, np.ndarray]:
    """Arrays for the given scenes, one row each (e.g. a fixed test set)."""
    scene = PickScene(params)
    rows = [_row(scene, s) for s in specs]
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def make_scene_bank(params: SceneParams, n_scenes: int, seed: int = 0) -> dict[str, np.ndarray]:
    """n_scenes random scenes from the ranges in params, with the training
    sampler (never the test-set seeds)."""
    rng = np.random.default_rng(seed)
    specs = [sample_scene(params, rng) for _ in range(n_scenes)]
    return scene_bank_from_specs(specs, params)


def save_scene_bank(bank: dict[str, np.ndarray], path: str | Path) -> None:
    np.savez_compressed(path, **bank)


def load_scene_bank(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path) as f:
        return {k: f[k] for k in f.files}
