"""Day 2: a hand-written (scripted) pick, no learning.

It proves the scene and the gripper physics work before any RL is added:
if a fixed recipe can pick the cube and drop it in the zone, then the cube,
the friction and the gripper are set up correctly, and any later RL failure
is the learner's fault, not the scene's.

The recipe, as gripper (TCP) targets:

    above    15 cm over the cube, gripper open, turned to line up with the cube
    descend  down until the fingertips are around the cube's middle
    close    squeeze
    lift     up 20 cm
    carry    over to the drop zone
    lower    down to just above the table
    release  open
    retreat  back up
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import mujoco
import numpy as np

from envs.panda_utils import GRIPPER_CLOSED, GRIPPER_OPEN, ik_step, tcp_position, tcp_quat
from envs.scene import PickScene

CONTROL_EVERY = 10  # IK every 10 physics steps = 50 Hz

# (name, seconds) of each phase, in order
# The IK aims each joint only a little ahead of where it is, so the joints
# turn at most about 0.5 rad/s. The first move from home is the longest.
PHASES = [
    ("above", 3.0),
    ("descend", 1.5),
    ("close", 0.8),
    ("lift", 1.5),
    ("carry", 2.5),
    ("lower", 1.5),
    ("release", 0.6),
    ("retreat", 1.0),
]

LIFT_HEIGHT = 0.20  # how far above the grasp to lift (m)
HOVER_HEIGHT = 0.15  # how far above the cube to start (m)
PLACE_HEIGHT = 0.05  # TCP height over the table when letting go (m)


def wrap_quarter_turn(angle: float) -> float:
    """Bring an angle into [-45 deg, +45 deg].

    A cube looks the same every 90 degrees, so the gripper never needs to turn
    more than 45 degrees either way to line up with two of its faces.
    """
    return float((angle + np.pi / 4) % (np.pi / 2) - np.pi / 4)


def turned_about_z(quat: np.ndarray, angle: float) -> np.ndarray:
    """quat, turned by angle (radians) about the world's vertical axis."""
    turn = np.array([np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)])
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, turn, quat)
    return out


@dataclass
class PickResult:
    lifted: bool  # cube was more than 10 cm above the bin floor after "lift"
    placed: bool  # cube ended up resting in the drop zone
    max_lift: float  # highest the cube got above the bin floor (m)
    bin_touches: int  # physics steps where the robot touched the bin
    final_position: np.ndarray = field(repr=False)

    @property
    def success(self) -> bool:
        return self.lifted and self.placed


def robot_touching_bin(scene: PickScene) -> bool:
    """Is any part of the robot touching the bin right now?"""
    model, data = scene.model, scene.data
    bin_id = model.body("bin").id
    for c in data.contact[: data.ncon]:
        b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
        other = b2 if b1 == bin_id else b1 if b2 == bin_id else None
        if other is not None and model.body(other).name.startswith(("link", "hand", "left_", "right_")):
            return True
    return False


def scripted_pick(
    scene: PickScene,
    object_index: int = 0,
    on_step: Callable[[int], None] | None = None,
) -> PickResult:
    """Run the pick recipe once on the scene as it is now.

    on_step(step_number) is called after every physics step, e.g. to record
    video frames.
    """
    model, data, params = scene.model, scene.data, scene.params
    dt = model.opt.timestep

    cube = scene.object_position(object_index)
    floor_z = params.bin_floor_z

    # Gripper orientation: pointing down as at home, turned to line up with
    # the cube. At home the fingers close along the world x axis.
    down = tcp_quat(model, data)
    grip_quat = turned_about_z(down, wrap_quarter_turn(scene.object_yaw(object_index)))

    grasp = np.array([cube[0], cube[1], cube[2]])  # fingertips around the middle
    drop = np.array([*params.drop_center, 0.0])
    targets = {
        "above": (grasp + [0, 0, HOVER_HEIGHT], grip_quat, GRIPPER_OPEN),
        "descend": (grasp, grip_quat, GRIPPER_OPEN),
        "close": (grasp, grip_quat, GRIPPER_CLOSED),
        "lift": (grasp + [0, 0, LIFT_HEIGHT], grip_quat, GRIPPER_CLOSED),
        # Keep the wrist turned the same way while holding the cube: twisting
        # it mid-air can shake the cube loose.
        "carry": (drop + [0, 0, grasp[2] + LIFT_HEIGHT], grip_quat, GRIPPER_CLOSED),
        "lower": (drop + [0, 0, PLACE_HEIGHT], grip_quat, GRIPPER_CLOSED),
        "release": (drop + [0, 0, PLACE_HEIGHT], grip_quat, GRIPPER_OPEN),
        "retreat": (drop + [0, 0, PLACE_HEIGHT + 0.2], grip_quat, GRIPPER_OPEN),
    }

    step = 0
    max_lift = 0.0
    bin_touches = 0
    lifted = False
    for phase, seconds in PHASES:
        goal_pos, target_quat, gripper = targets[phase]
        start_pos = tcp_position(model, data)
        n_steps = int(seconds / dt)
        for i in range(n_steps):
            if i % CONTROL_EVERY == 0:
                # Slide the target from where the gripper is to the goal over
                # the first 70% of the phase, then hold it. The gripper then
                # moves in a straight line instead of swinging, which keeps the
                # fingers clear of the bin walls.
                alpha = min(1.0, (i + 1) / (0.7 * n_steps))
                target_pos = (1 - alpha) * start_pos + alpha * goal_pos
                data.ctrl[:7] = ik_step(model, data, target_pos, target_quat)
                data.ctrl[7] = gripper
            mujoco.mj_step(model, data)
            step += 1
            max_lift = max(max_lift, scene.object_position(object_index)[2] - floor_z - params.cube_size / 2)
            bin_touches += robot_touching_bin(scene)
            if on_step is not None:
                on_step(step)
        if phase == "lift":
            lifted = scene.object_position(object_index)[2] - floor_z > 0.10

    # Let the cube settle after it is dropped
    for _ in range(int(0.5 / dt)):
        mujoco.mj_step(model, data)
        step += 1
        if on_step is not None:
            on_step(step)

    return PickResult(
        lifted=lifted,
        placed=scene.in_drop_zone(object_index),
        max_lift=max_lift,
        bin_touches=bin_touches,
        final_position=scene.object_position(object_index),
    )
