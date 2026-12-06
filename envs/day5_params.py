"""Day 5: the randomised scene settings used for training from now on.

One place for the ranges, so training, the test sets and the GPU version all
use the same numbers.
"""

from envs.scene import SceneParams

# Everything random, within what the gripper can physically pick.
DAY5_PARAMS = dict(
    bin_inner_size=(0.36, 0.36),  # bigger bin: room for up to 5 objects + fingers
    n_objects=5,
    min_objects=1,
    shapes=("box", "sphere"),
    shape_probs=(0.8, 0.2),  # spheres roll, so fewer of them
    width_range=(0.03, 0.05),  # 3-5 cm: the gripper opens to 8 cm
    height_range=(0.03, 0.06),  # flat tiles to tall blocks
    mass_range=(0.03, 0.30),  # 30 g to 300 g
    friction_range=(0.6, 1.4),
    joint_damping_range=(0.5, 2.0),  # Menagerie default: 1
    obs_noise_range=(0.0, 0.005),  # up to 5 mm sensor noise
    action_noise_range=(0.0, 0.1),  # up to 10% of a full action
    action_delay_range=(0, 2),  # up to 2 steps (100 ms) late
    min_gap=0.015,
    simple_gripper_collisions=True,  # ~4x faster on the GPU (see SceneParams)
)


def day5_params() -> SceneParams:
    return SceneParams(**DAY5_PARAMS)
