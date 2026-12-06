"""Day 3: the pick task as a Gymnasium environment (runs on the CPU, one scene).
Day 5: randomised scenes, 1-5 objects with a chosen target, wrist turning.

Gymnasium is the standard "game rules" format for reinforcement learning:

    obs, info = env.reset(seed=...)             start a new episode
    obs, reward, terminated, truncated, info = env.step(action)

Any RL library (here Stable-Baselines3) can then train on it.

The agent controls the gripper, not the joints. Each step it says:

    action = [dx, dy, dz, grip]          (or [dx, dy, dz, grip, turn])
             every number between -1 and +1

    dx, dy, dz  move the gripper up to 2 cm in each direction (the arm's
                motors cap it at about 0.8 cm per step in practice)
    grip        -1 = fully open, +1 = fully closed
    turn        only with yaw_action=True: turn the wrist up to 0.15 rad
                (8.6 degrees) per step, to line up with a rotated object

and the Day 1 IK controller turns that into joint targets. The gripper keeps
pointing straight down. One step = 0.05 s (20 steps per second).

Two tasks, always about the target object (the red one):
    "lift"   success = target held at least 10 cm above where it rested
    "place"  success = target resting in the green drop zone, not held

Observation. The first 23 numbers are the same as on Day 3/4 (gripper,
target object, arrows to the target and to the drop zone). With extended_obs
(automatic when the scene has several objects, random sizes or a turn
action), more follow: the target's size and shape, the gripper's turn, and
for every other object slot where it is relative to the target.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from envs.panda_utils import GRIPPER_OPEN, ik_step, tcp_position, tcp_quat
from envs.scene import ObjectPose, PickScene, SceneParams, SceneSpec, quat_to_yaw

# How much each reward term counts. Every term is logged separately in
# info["reward_terms"], so you can see which part the agent is earning.
DEFAULT_REWARD_WEIGHTS = {
    "reach": 1.0,  # gripper close to the target            (0 to 1 every step)
    "grasp": 0.5,  # both fingers touching the target       (0 or 1 every step)
    "lift": 2.0,  # target raised while held                (0 to 1 every step)
    "place": 2.0,  # lifted target close to the drop zone   (0 to 1, "place" task only)
    "success": 5.0,  # task done                            (0 or 1 every step)
    "action": 0.05,  # penalty for big, jerky moves          (0 to 3, subtracted)
    "bin_contact": 0.5,  # penalty while the robot touches the bin (subtracted)
    "failure": 10.0,  # penalty, once, if the target leaves the bin and is lost
}

MAX_MOVE = 0.02  # metres per step for a full +1 action
MAX_TURN = 0.15  # radians per step for a full +1 turn action
MAX_YAW = np.pi / 2  # the wrist may turn at most 90 degrees either way
PHYSICS_STEPS_PER_ACTION = 25  # 25 x 2 ms = 50 ms = 20 actions per second
IK_EVERY = 10  # re-run IK every 10 physics steps (50 Hz), as on Day 1
LIFT_TARGET = 0.10  # metres above the resting height that counts as lifted

# Box the gripper (TCP) is allowed to move in, in metres: (low, high)
WORKSPACE_LOW = np.array([0.25, -0.45, 0.015])
WORKSPACE_HIGH = np.array([0.80, 0.45, 0.50])

BASE_OBS = 23  # the Day 3/4 observation
SHAPE_NAMES = ("box", "sphere")


def turned_about_z(quat: np.ndarray, angle: float) -> np.ndarray:
    """quat, turned by angle (radians) about the world's vertical axis."""
    turn = np.array([np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)])
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, turn, quat)
    return out


class PickEnvCPU(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        params: SceneParams | dict | None = None,
        task: str = "lift",
        randomize: bool = True,
        fixed_poses: list[ObjectPose] | None = None,
        max_episode_steps: int | None = None,
        reward_weights: dict[str, float] | None = None,
        yaw_action: bool = False,
        extended_obs: bool | None = None,
        render_mode: str | None = None,
        render_size: tuple[int, int] = (480, 640),
    ):
        if task not in ("lift", "place"):
            raise ValueError(f"task must be 'lift' or 'place', not {task!r}")
        if isinstance(params, dict):  # e.g. straight from a JSON config
            params = SceneParams(**{k: tuple(v) if isinstance(v, list) else v for k, v in params.items()})
        self.task = task
        self.scene = PickScene(params)
        self.params = self.scene.params
        self.model, self.data = self.scene.model, self.scene.data
        self.randomize = randomize
        # Without randomness: one default cube in the middle of the bin, square on.
        self.fixed_poses = fixed_poses or [ObjectPose(*self.params.bin_center, 0.0)]
        self.max_episode_steps = max_episode_steps or (100 if task == "lift" else 200)
        self.weights = {**DEFAULT_REWARD_WEIGHTS, **(reward_weights or {})}
        self.yaw_action = yaw_action
        p = self.params
        varied = (p.n_objects > 1 or p.width_range is not None or p.height_range is not None
                  or len(p.shapes) > 1)
        self.extended_obs = (varied or yaw_action) if extended_obs is None else extended_obs
        self.render_mode = render_mode
        self.render_size = render_size
        self._renderer: mujoco.Renderer | None = None

        self.dt = PHYSICS_STEPS_PER_ACTION * self.model.opt.timestep
        self.down_quat = tcp_quat(self.model, self.data)  # gripper pointing down, at home

        n_actions = 5 if yaw_action else 4
        n_obs = BASE_OBS + (3 + 2 + 2 + 4 * (p.n_objects - 1) if self.extended_obs else 0)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(n_actions,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(n_obs,), dtype=np.float32)

        self._left = self.model.body("left_finger").id
        self._right = self.model.body("right_finger").id
        self._steps = 0
        self._yaw = 0.0
        self._prev_tcp = np.zeros(3)
        self._actions: deque = deque()
        self._noise_rng = np.random.default_rng()

    # --------------------------------------------------------------- the target
    @property
    def scene_spec(self) -> SceneSpec:
        """The current scene. (Not "spec": Gymnasium uses that name itself.)"""
        return self.scene.spec

    @property
    def _body(self) -> int:
        """Body id of the target object."""
        return self.scene.body_ids[self.scene_spec.target]

    @property
    def rest_z(self) -> float:
        """Height of the target's centre when it rests on the bin floor."""
        return self.params.bin_floor_z + self.scene_spec.objects[self.scene_spec.target].size[2] / 2

    # ------------------------------------------------------------------ reset
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        """Start a new episode.

        options={"scene": SceneSpec or its dict} replays exactly that scene
        (used for the fixed test sets in evals/; training never passes it).
        """
        super().reset(seed=seed)  # sets self.np_random from the seed
        scene = (options or {}).get("scene")
        if scene is not None:
            spec = scene if isinstance(scene, SceneSpec) else SceneSpec.from_dict(scene)
            self.scene.reset(spec=spec)
        elif self.randomize:
            self.scene.reset(seed=int(self.np_random.integers(2**31)))
        else:
            self.scene.reset(poses=self.fixed_poses)
        self._noise_rng = np.random.default_rng(int(self.np_random.integers(2**31)))
        self._steps = 0
        self._yaw = 0.0
        self._prev_tcp = tcp_position(self.model, self.data)
        n_actions = self.action_space.shape[0]
        self._actions = deque([np.zeros(n_actions)] * self.scene_spec.action_delay)
        return self._observation(), self._info({}, self.is_grasped(), success=False)

    # ------------------------------------------------------------------- step
    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        chosen = action  # what the agent asked for (used for the action penalty)

        # Robot imperfections: a little random error on every command, and
        # commands that arrive a few steps late.
        if self.scene_spec.action_noise > 0:
            action = np.clip(action + self._noise_rng.normal(0, self.scene_spec.action_noise, action.shape), -1, 1)
        self._actions.append(action)
        action = self._actions.popleft()

        # The controller: move the target a little from where the gripper is,
        # keep it inside the workspace, and let IK follow it for 50 ms.
        self._prev_tcp = tcp_position(self.model, self.data)
        target = np.clip(self._prev_tcp + action[:3] * MAX_MOVE, WORKSPACE_LOW, WORKSPACE_HIGH)
        grip_ctrl = GRIPPER_OPEN * (1.0 - action[3]) / 2.0  # -1 -> 255 (open), +1 -> 0 (closed)
        if self.yaw_action:
            self._yaw = float(np.clip(self._yaw + action[4] * MAX_TURN, -MAX_YAW, MAX_YAW))
        target_quat = turned_about_z(self.down_quat, self._yaw) if self._yaw else self.down_quat

        touched_bin = False
        for i in range(PHYSICS_STEPS_PER_ACTION):
            if i % IK_EVERY == 0:
                self.data.ctrl[:7] = ik_step(self.model, self.data, target, target_quat)
                self.data.ctrl[7] = grip_ctrl
            mujoco.mj_step(self.model, self.data)
            if i % 5 == 4:  # checking every 5th physics step (10 ms) is enough
                touched_bin = touched_bin or self._robot_touching_bin()
        self._steps += 1

        grasped = self.is_grasped()  # worked out once, used by everything below
        success = self._is_success(grasped)
        lost = self._cube_lost(grasped)
        terms = self._reward_terms(chosen, grasped, success, touched_bin, lost)
        reward = float(sum(terms.values()))

        terminated = lost  # the episode ends early only if the target is lost
        truncated = self._steps >= self.max_episode_steps
        info = self._info(terms, grasped, success, touched_bin=touched_bin, lost=lost)
        return self._observation(), reward, terminated, truncated, info

    # ---------------------------------------------------------- observation
    def _observation(self) -> np.ndarray:
        """What the agent sees (metres, m/s). Sensor noise is added to the
        object positions it sees, not to the real ones."""
        tcp = tcp_position(self.model, self.data)
        tcp_vel = (tcp - self._prev_tcp) / self.dt
        gripper_width = self.data.qpos[7] + self.data.qpos[8]  # 0 closed, 0.08 open
        noise = self.scene_spec.obs_noise
        cube = self.data.xpos[self._body].copy()
        if noise > 0:
            cube = cube + self._noise_rng.normal(0, noise, 3)
        cube_quat = self.data.xquat[self._body].copy()
        if cube_quat[0] < 0:  # q and -q are the same rotation: pick one
            cube_quat = -cube_quat
        dof = self.scene.dof_adr[self.scene_spec.target]
        cube_vel = self.data.qvel[dof:dof + 3]
        goal = np.array([*self.params.drop_center, self.scene_spec.objects[self.scene_spec.target].size[2] / 2])
        parts = [
            tcp,  # 3  where the gripper is
            tcp_vel,  # 3  how fast it moves
            [gripper_width],  # 1  how open it is
            cube,  # 3  where the target is
            cube_quat,  # 4  how the target is turned
            cube_vel,  # 3  how fast the target moves
            cube - tcp,  # 3  arrow from gripper to target
            goal - cube,  # 3  arrow from target to drop zone
        ]
        if self.extended_obs:
            target = self.scene_spec.objects[self.scene_spec.target]
            parts += [
                target.size,  # 3  the target's size
                [float(target.shape == s) for s in SHAPE_NAMES],  # 2  its shape
                [np.sin(self._yaw), np.cos(self._yaw)],  # 2  how far the wrist is turned
            ]
            for i in range(self.params.n_objects):  # 4 per other slot
                if i == self.scene_spec.target:
                    continue
                if i < self.scene.n_active:
                    other = self.data.xpos[self.scene.body_ids[i]]
                    if noise > 0:
                        other = other + self._noise_rng.normal(0, noise, 3)
                    parts += [other - cube, [1.0]]  # where it is, relative to the target
                else:
                    parts += [np.zeros(3), [0.0]]  # empty slot
        return np.concatenate(parts).astype(np.float32)

    # --------------------------------------------------------------- checks
    def is_grasped(self) -> bool:
        """Both fingers are touching the target."""
        if self.data.ncon == 0:
            return False
        left = right = False
        body_of = self.model.geom_bodyid
        target = self._body
        for c in self.data.contact[: self.data.ncon]:
            b1, b2 = body_of[c.geom1], body_of[c.geom2]
            if target not in (b1, b2):
                continue
            other = b2 if b1 == target else b1
            left = left or other == self._left
            right = right or other == self._right
        return left and right

    def cube_height(self) -> float:
        """How far the target is above where it rests on the bin floor (m)."""
        return float(self.data.xpos[self._body][2] - self.rest_z)

    def _is_success(self, grasped: bool) -> bool:
        if self.task == "lift":
            return grasped and self.cube_height() >= LIFT_TARGET
        return self.scene.in_drop_zone(self.scene_spec.target) and not grasped

    def cube_out_of_bin(self, grasped: bool | None = None) -> bool:
        """The target is resting somewhere outside the bin (not held, not lifted)."""
        if grasped is None:
            grasped = self.is_grasped()
        pos = self.data.xpos[self._body]
        half = np.array(self.params.bin_inner_size) / 2
        outside = np.any(np.abs(pos[:2] - np.array(self.params.bin_center)) > half)
        height = self.scene_spec.objects[self.scene_spec.target].size[2]
        low = pos[2] < self.params.bin_floor_z + height  # down at bin-floor level
        return bool(outside and low and not grasped)

    def _cube_lost(self, grasped: bool) -> bool:
        """Failure: the target fell off the table, or left the bin and is not in the drop zone."""
        if self.data.xpos[self._body][2] < -0.05:
            return True
        if self.task == "place" and self.scene.in_drop_zone(self.scene_spec.target):
            return False
        return self.cube_out_of_bin(grasped)

    def _robot_touching_bin(self) -> bool:
        from envs.scripted_pick import robot_touching_bin

        return robot_touching_bin(self.scene)

    # --------------------------------------------------------------- reward
    def _reward_terms(self, action, grasped, success, touched_bin, lost) -> dict[str, float]:
        """Each part of the reward, already multiplied by its weight."""
        w = self.weights
        tcp = tcp_position(self.model, self.data)
        cube = self.data.xpos[self._body]
        height = self.cube_height()

        terms = {
            "reach": w["reach"] * (1 - np.tanh(10 * np.linalg.norm(cube - tcp))),
            "grasp": w["grasp"] * float(grasped),
            "lift": w["lift"] * float(grasped) * np.clip(height / LIFT_TARGET, 0, 1),
        }
        if self.task == "place":
            goal_dist = np.linalg.norm(cube[:2] - np.array(self.params.drop_center))
            lifted = grasped and height > 0.02
            terms["place"] = w["place"] * float(lifted) * (1 - np.tanh(5 * goal_dist))
        terms["success"] = w["success"] * float(success)
        terms["action"] = -w["action"] * float(np.sum(action[:3] ** 2))
        terms["bin_contact"] = -w["bin_contact"] * float(touched_bin)
        terms["failure"] = -w["failure"] * float(lost)
        return {k: float(v) for k, v in terms.items()}

    def _info(self, terms, grasped, success, touched_bin=False, lost=False) -> dict[str, Any]:
        return {
            "reward_terms": terms,
            "is_success": bool(success),  # Stable-Baselines3 reads this name
            "grasped": bool(grasped),
            "cube_height": self.cube_height(),
            "touched_bin": bool(touched_bin),
            "cube_lost": bool(lost),
            "n_objects": self.scene.n_active,
            "scene_name": self.scene_spec.name,
        }

    # --------------------------------------------------------------- render
    def render(self):
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, *self.render_size)
            self._camera = mujoco.MjvCamera()
            self._camera.azimuth, self._camera.elevation, self._camera.distance = 145, -20, 1.15
            self._camera.lookat[:] = [0.45, -0.02, 0.15]
        self._renderer.update_scene(self.data, self._camera)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
