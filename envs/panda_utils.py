"""Shared helpers for the Franka Panda: loading the model, reading the gripper
position, and a small inverse-kinematics (IK) controller.

Used by the day 1 scripts now, and by the environments from day 2 onward.
"""

from __future__ import annotations

import os
from pathlib import Path

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

# Where the Menagerie robot files live. Override with the MENAGERIE_PATH
# environment variable if you cloned it somewhere else.
MENAGERIE_PATH = Path(
    os.environ.get("MENAGERIE_PATH", REPO_ROOT / "envs" / "assets" / "mujoco_menagerie")
)
PANDA_SCENE = MENAGERIE_PATH / "franka_emika_panda" / "scene.xml"

# Gripper actuator range in the Menagerie model: 0 = closed, 255 = fully open.
GRIPPER_OPEN = 255.0
GRIPPER_CLOSED = 0.0

# Distance from the "hand" body to the point between the fingertips (metres).
TCP_OFFSET = 0.1034

N_ARM_JOINTS = 7

# Preferred arm posture for the IK (radians): Franka's standard "ready" pose.
# Joint 2 is bent, which keeps joints 1 and 3 from lining up. When they line
# up (a "singularity"), the IK can make them fight each other.
POSTURE_Q = np.array([0, -0.785, 0, -2.356, 0, 1.571, 0.785])


def load_panda() -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Load the Panda scene and add a 'tcp' site between the fingertips.

    TCP = tool centre point: the spot we steer when we say "move the gripper
    to (x, y, z)".
    """
    model = panda_spec().compile()
    data = mujoco.MjData(model)
    reset_home(model, data)
    return model, data


def panda_spec() -> mujoco.MjSpec:
    """The Panda as an editable 'recipe' (MjSpec), not yet built.

    load_panda() builds it straight away. The day 2 scene (envs/scene.py)
    first adds a table, a bin and objects to it, then builds it.
    """
    if not PANDA_SCENE.exists():
        raise FileNotFoundError(
            f"Panda scene not found at {PANDA_SCENE}.\n"
            "Clone MuJoCo Menagerie into envs/assets/ (see README, Day 1 step 4), "
            "or set the MENAGERIE_PATH environment variable."
        )

    spec = mujoco.MjSpec.from_file(str(PANDA_SCENE))
    # Gravity compensation on the arm links, like the real Panda's controller.
    # Without it the arm sags a few millimetres below every target.
    for name in ["link1", "link2", "link3", "link4", "link5", "link6", "link7",
                 "hand", "left_finger", "right_finger"]:
        spec.body(name).gravcomp = 1.0

    hand = spec.body("hand")
    hand.add_site(name="tcp", pos=[0, 0, TCP_OFFSET], size=[0.01, 0, 0], rgba=[1, 0, 0, 1])
    return spec


def reset_home(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Put the robot in the 'home' pose defined in the Menagerie file."""
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)


def tcp_position(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
    return data.site_xpos[site_id].copy()


def tcp_quat(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, data.site_xmat[site_id])
    return quat


def ik_step(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    target_pos: np.ndarray,
    target_quat: np.ndarray,
    damping: float = 0.05,
    max_step: float = 0.05,
    posture_q: np.ndarray | None = POSTURE_Q,
    posture_gain: float = 0.1,
) -> np.ndarray:
    """One step of damped-least-squares IK.

    Returns joint targets (7 values) that move the TCP a little closer to
    target_pos while keeping its orientation at target_quat. Feed them into
    data.ctrl[:7]; the Panda's position actuators then track them.
    """
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp")

    # 6D error: position (3) + orientation (3)
    pos_err = target_pos - data.site_xpos[site_id]
    # Orientation error in the world frame: q_err = target * conj(current)
    cur_quat = tcp_quat(model, data)
    cur_conj = np.zeros(4)
    mujoco.mju_negQuat(cur_conj, cur_quat)
    q_err = np.zeros(4)
    mujoco.mju_mulQuat(q_err, target_quat, cur_conj)
    rot_err = np.zeros(3)
    mujoco.mju_quat2Vel(rot_err, q_err, 1.0)
    err = np.concatenate([pos_err, rot_err])

    # Jacobian of the TCP with respect to the 7 arm joints
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
    jac = np.vstack([jacp, jacr])[:, :N_ARM_JOINTS]

    # dq = J^T (J J^T + lambda^2 I)^-1 err
    jac_pinv = jac.T @ np.linalg.inv(jac @ jac.T + damping**2 * np.eye(6))
    dq = jac_pinv @ err

    # The Panda has 7 joints but the task needs only 6, so one direction of
    # motion is "free". Use it to drift gently toward a comfortable posture.
    if posture_q is not None:
        nullspace = np.eye(N_ARM_JOINTS) - jac_pinv @ jac
        dq += nullspace @ (posture_gain * (posture_q - data.qpos[:N_ARM_JOINTS]))

    dq = np.clip(dq, -max_step, max_step)

    q_target = data.qpos[:N_ARM_JOINTS] + dq
    low, high = model.jnt_range[:N_ARM_JOINTS].T
    return np.clip(q_target, low, high)
