"""A hand-written policy that plays the Gymnasium environment.

It sees only what the RL agent sees (the observation) and answers with the
same kind of action. If it can solve the task, the task is solvable through
this interface, so an RL agent that fails has a learning problem, not an
environment problem. Also useful as a yardstick: "PPO gets X%, the
hand-written policy gets Y%".
"""

from __future__ import annotations

import numpy as np

HOVER = 0.08  # line up this far above the cube before going down (m)
CARRY_Z = 0.17  # height to carry the cube at (m)


def _toward(vector) -> np.ndarray:
    """Action that moves the gripper along vector; 2 cm = a full +1."""
    return np.clip(np.asarray(vector, dtype=np.float32) / 0.02, -1, 1)


def _wrist_turn(obs: np.ndarray) -> float:
    """Turn action that lines the fingers up with the target's faces.

    Needs the extended observation: target shape at 26:28, wrist turn
    (sin, cos) at 28:30. A sphere needs no turning. A box looks the same
    every 90 degrees, so the turn needed is always under 45 degrees.
    """
    if obs[27] > 0.5:  # sphere
        return 0.0
    w, x, y, z = obs[10:14]
    object_yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    wrist_yaw = np.arctan2(obs[28], obs[29])
    needed = (object_yaw - wrist_yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return float(np.clip(needed / 0.15, -1, 1))  # 0.15 rad = a full turn action


def heuristic_action(obs: np.ndarray, task: str = "lift", yaw_action: bool = False) -> np.ndarray:
    """One action for the observation. yaw_action: also turn the wrist (5 numbers)."""
    action = _heuristic_move(obs, task)
    if not yaw_action:
        return action
    holding = obs[6] < 0.045 and np.linalg.norm(obs[17:20]) < 0.02
    turn = 0.0 if holding else _wrist_turn(obs)
    return np.append(action, np.float32(turn))


def _heuristic_move(obs: np.ndarray, task: str) -> np.ndarray:
    width, cube = obs[6], obs[7:10]
    to_cube, to_goal = obs[17:20], obs[20:23]
    action = np.zeros(4, dtype=np.float32)

    # "place": once the cube rests in the drop zone, let go and move up
    if task == "place" and np.linalg.norm(to_goal[:2]) < 0.06 and cube[2] < 0.04:
        action[2], action[3] = 1.0, -1.0
        return action

    holding = width < 0.045 and np.linalg.norm(to_cube) < 0.02
    if not holding:
        action[3] = -1.0  # keep the gripper open
        if np.linalg.norm(to_cube[:2]) > 0.01:
            action[:3] = _toward(to_cube + [0, 0, HOVER])  # get above the cube
        elif to_cube[2] < -0.005:
            action[:3] = _toward(to_cube)  # go down to it
        else:
            action[3] = 1.0  # in position: close
        return action

    action[3] = 1.0  # keep holding
    if task == "lift":
        action[:3] = _toward([0, 0, CARRY_Z - cube[2]])
        return action

    # "place". Two tolerances, so it can't flip back and forth: while carrying
    # high, keep going until the cube is within 1.5 cm of the zone's centre;
    # once lowering, only give up if it drifts more than 5 cm off.
    off_centre = np.linalg.norm(to_goal[:2])
    high = cube[2] > CARRY_Z - 0.03
    if (high and off_centre > 0.015) or (not high and off_centre > 0.05):
        if high:
            action[:3] = _toward([to_goal[0], to_goal[1], CARRY_Z - cube[2]])  # carry over
        else:
            action[:3] = _toward([0, 0, CARRY_Z - cube[2]])  # lift first
    else:
        action[:3] = _toward([0, 0, -0.05])  # above the zone: lower
        if cube[2] < 0.035:
            action[3] = -1.0  # nearly on the table: let go
    return action
