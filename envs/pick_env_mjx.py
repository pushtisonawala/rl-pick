"""Day 6: the pick task in JAX + MJX, for MuJoCo Playground and Brax.

The same task as envs/pick_env_cpu.py, rewritten so thousands of copies run
at once on a GPU:

    same scene      built from the same SceneParams (the model, its slots)
    same scenes     drawn from a scene bank made by the CPU sampler, starting
                    from the CPU-settled state (envs/scene_bank.py)
    same controller the Day 1 IK step, rewritten with jax.numpy
    same reward     the same terms and weights, logged separately (metrics)
    same success    lift: target held >= 10 cm up; place: resting in the zone

JAX rules that shape the code: no Python if/else on values that change
during training (use jp.where), no loops that depend on data (use
jax.lax.fori_loop), and everything an episode needs lives in state.info.

It follows MuJoCo Playground's classic MjxEnv interface (playground 0.2.0):
reset(rng) -> State and step(state, action) -> State. Train it with Brax PPO
via mujoco_playground.wrapper.wrap_for_brax_training(..., full_reset=True)
so every episode gets a new scene from the bank. See
notebooks/day6_brax_ppo_colab.ipynb.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env

from envs.panda_utils import GRIPPER_OPEN, POSTURE_Q
from envs.pick_env_cpu import (
    BASE_OBS, DEFAULT_REWARD_WEIGHTS, IK_EVERY, LIFT_TARGET, MAX_MOVE, MAX_TURN, MAX_YAW,
    PHYSICS_STEPS_PER_ACTION, WORKSPACE_HIGH, WORKSPACE_LOW,
)
from envs.scene import PickScene, SceneParams

CHECK_EVERY = 5  # check for robot-bin contact every 5 physics steps, as on the CPU
MAX_DELAY = 2  # longest action delay the buffer can hold


def default_config() -> config_dict.ConfigDict:
    return config_dict.create(
        ctrl_dt=PHYSICS_STEPS_PER_ACTION * 0.002,  # 0.05 s: 20 actions per second
        sim_dt=0.002,
        episode_length=150,
        action_repeat=1,
        task="lift",
        yaw_action=True,
        reward_weights=config_dict.create(**DEFAULT_REWARD_WEIGHTS),
    )


# ------------------------------------------------------------ small maths
def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return jp.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def quat_conj(q):
    return q * jp.array([1.0, -1.0, -1.0, -1.0])


def quat_to_rotvec(q):
    """Same as MuJoCo's mju_quat2Vel(q, dt=1): the turn as axis * angle."""
    axis = q[1:]
    s = jp.linalg.norm(axis)
    angle = 2.0 * jp.arctan2(s, q[0])
    angle = jp.where(angle > jp.pi, angle - 2.0 * jp.pi, angle)
    return jp.where(s > 1e-12, axis * angle / jp.maximum(s, 1e-12), jp.zeros(3))


def turned_about_z(quat, angle):
    turn = jp.array([jp.cos(angle / 2), 0.0, 0.0, jp.sin(angle / 2)])
    return quat_mul(turn, quat)


class PickEnvMJX(mjx_env.MjxEnv):
    """The pick task, many copies at once on a GPU."""

    def __init__(
        self,
        params: SceneParams,
        scene_bank: dict[str, np.ndarray],
        config: config_dict.ConfigDict | None = None,
        config_overrides: dict[str, Any] | None = None,
    ):
        super().__init__(config or default_config(), config_overrides)
        if self._config.task not in ("lift", "place"):
            raise ValueError("task must be 'lift' or 'place'")
        self.params = params
        self._scene = PickScene(params)  # the CPU scene: same model, same slots
        self._mj_model = self._scene.model
        self._mj_model.opt.timestep = self._config.sim_dt
        self._mjx_model = mjx.put_model(self._mj_model)
        self._bank = jax.tree.map(jp.asarray, dict(scene_bank))
        self._n_scenes = int(scene_bank["target"].shape[0])

        m, s = self._mj_model, self._scene
        n = params.n_objects
        self._n = n
        self._box_geoms = jp.asarray(s.box_geoms)
        self._sphere_geoms = jp.asarray(s.sphere_geoms)
        self._obj_bodies = jp.asarray(s.body_ids)
        self._obj_dofs = jp.asarray(np.concatenate([np.arange(a, a + 6) for a in s.dof_adr]))
        self._obj_qpos = jp.asarray(s.qpos_adr)
        self._obj_dof_adr = jp.asarray(s.dof_adr)
        self._hand = m.body("hand").id
        self._tcp = m.site("tcp").id
        self._left = m.body("left_finger").id
        self._right = m.body("right_finger").id
        self._bin = m.body("bin").id
        robot = [m.body(b).id for b in ["link0", "link1", "link2", "link3", "link4", "link5",
                                         "link6", "link7", "hand", "left_finger", "right_finger"]]
        self._geom_body = jp.asarray(m.geom_bodyid)
        self._is_robot_body = jp.zeros(m.nbody, bool).at[jp.asarray(robot)].set(True)
        self._jnt_low = jp.asarray(m.jnt_range[:7, 0])
        self._jnt_high = jp.asarray(m.jnt_range[:7, 1])
        self._posture = jp.asarray(POSTURE_Q)
        # Gripper pointing down, at home (the same quaternion the CPU env uses).
        self._down_quat = jp.asarray(self._scene.data.xquat[self._hand])
        self._weights = {k: float(v) for k, v in self._config.reward_weights.items()}
        self._extended = True
        self._n_actions = 5 if self._config.yaw_action else 4

    # -------------------------------------------------------- Playground API
    @property
    def xml_path(self) -> str:
        return ""  # built in code from SceneParams, not from an XML file

    @property
    def action_size(self) -> int:
        return self._n_actions

    @property
    def mj_model(self) -> mujoco.MjModel:
        return self._mj_model

    @property
    def mjx_model(self) -> mjx.Model:
        return self._mjx_model

    # -------------------------------------------------------------- the scene
    def model_for(self, scene: dict[str, jax.Array]) -> mjx.Model:
        """The model with one scene's sizes, masses and frictions written in
        (the same values the CPU version writes into MjModel)."""
        m = self._mjx_model
        box, sph, bodies, dofs = self._box_geoms, self._sphere_geoms, self._obj_bodies, self._obj_dofs
        return m.replace(
            geom_size=m.geom_size.at[box].set(scene["box_size"]).at[sph].set(scene["sphere_size"]),
            geom_rbound=m.geom_rbound.at[box].set(scene["box_rbound"]).at[sph].set(scene["sphere_rbound"]),
            geom_aabb=m.geom_aabb.at[box, 3:].set(scene["box_size"]).at[sph, 3:].set(scene["sphere_size"]),
            geom_friction=m.geom_friction.at[box, 0].set(scene["friction"]).at[sph, 0].set(scene["friction"]),
            body_mass=m.body_mass.at[bodies].set(scene["mass"]),
            body_subtreemass=m.body_subtreemass.at[bodies].set(scene["mass"]),
            body_inertia=m.body_inertia.at[bodies].set(scene["inertia"]),
            body_invweight0=m.body_invweight0.at[bodies].set(scene["invweight_body"]),
            dof_invweight0=m.dof_invweight0.at[dofs].set(scene["invweight_dof"].reshape(-1)),
            dof_M0=m.dof_M0.at[dofs].set(scene["dof_m0"].reshape(-1)),
            dof_damping=m.dof_damping.at[:7].set(scene["joint_damping"]),
        )

    def reset(self, rng: jax.Array) -> mjx_env.State:
        """New episode: a random scene from the bank."""
        rng, pick = jax.random.split(rng)
        index = jax.random.randint(pick, (), 0, self._n_scenes)
        scene = jax.tree.map(lambda x: x[index], self._bank)
        return self.reset_to_scene(rng, scene)

    def reset_to_scene(self, rng: jax.Array, scene: dict[str, jax.Array]) -> mjx_env.State:
        """New episode in exactly this scene (one row of a scene bank)."""
        model = self.model_for(scene)
        data = mjx.make_data(model)
        data = data.replace(qpos=scene["qpos"], qvel=scene["qvel"], ctrl=scene["ctrl"])
        data = mjx.forward(model, data)
        tcp = data.site_xpos[self._tcp]
        info = {
            "rng": rng,
            "scene": scene,
            "yaw": jp.zeros(()),
            "prev_tcp": tcp,
            "actions": jp.zeros((MAX_DELAY, self._n_actions)),
            "steps": jp.zeros((), jp.int32),
        }
        obs, info = self._observation(data, info)
        metrics = {f"reward/{k}": jp.zeros(()) for k in self._term_names()}
        metrics.update(success=jp.zeros(()), grasped=jp.zeros(()), cube_height=jp.zeros(()))
        return mjx_env.State(data, obs, jp.zeros(()), jp.zeros(()), metrics, info)

    # ------------------------------------------------------------- step
    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        info = dict(state.info)
        scene = info["scene"]
        model = self.model_for(scene)
        chosen = jp.clip(action, -1.0, 1.0)

        # Robot imperfections: noise on every command, and commands that
        # arrive scene["action_delay"] steps late (0, 1 or 2).
        rng, noise_key = jax.random.split(info["rng"])
        noisy = jp.clip(chosen + scene["action_noise"] * jax.random.normal(noise_key, chosen.shape), -1, 1)
        history = jp.concatenate([info["actions"], noisy[None]], axis=0)  # oldest ... newest
        applied = history[MAX_DELAY - scene["action_delay"]]
        info["actions"] = history[1:]

        # The controller, as on the CPU: a target a little away from the
        # gripper, inside the workspace; IK every 10 physics steps.
        data = state.data
        tcp = data.site_xpos[self._tcp]
        target = jp.clip(tcp + applied[:3] * MAX_MOVE, WORKSPACE_LOW, WORKSPACE_HIGH)
        grip_ctrl = GRIPPER_OPEN * (1.0 - applied[3]) / 2.0
        yaw = info["yaw"]
        if self._config.yaw_action:
            yaw = jp.clip(yaw + applied[4] * MAX_TURN, -MAX_YAW, MAX_YAW)
        target_quat = turned_about_z(self._down_quat, yaw)

        touched = jp.zeros((), bool)
        for chunk in range(PHYSICS_STEPS_PER_ACTION // CHECK_EVERY):
            if (chunk * CHECK_EVERY) % IK_EVERY == 0:  # physics steps 0, 10, 20
                ctrl = data.ctrl.at[:7].set(self._ik_step(model, data, target, target_quat)).at[7].set(grip_ctrl)
                data = data.replace(ctrl=ctrl)
            data = jax.lax.fori_loop(0, CHECK_EVERY, lambda _, d: mjx.step(model, d), data)
            touched = touched | self._robot_touching_bin(data)

        grasped = self._is_grasped(data, scene)
        height = self._target_height(data, scene)
        success = self._is_success(data, scene, grasped, height)
        lost = self._target_lost(data, scene, grasped)
        terms = self._reward_terms(data, scene, chosen, grasped, height, success, touched, lost)
        reward = sum(terms.values())

        info.update(rng=rng, yaw=yaw, prev_tcp=tcp, steps=info["steps"] + 1)
        obs, info = self._observation(data, info)
        metrics = dict(state.metrics)  # keep entries that Brax's wrappers add
        metrics.update({f"reward/{k}": v for k, v in terms.items()})
        metrics.update(success=success.astype(float), grasped=grasped.astype(float), cube_height=height)
        done = lost.astype(float)  # the episode length limit is added by Brax's EpisodeWrapper
        return state.replace(data=data, obs=obs, reward=reward, done=done, metrics=metrics, info=info)

    # ------------------------------------------------------------- the IK
    def _ik_step(self, model, data, target_pos, target_quat, damping=0.05, max_step=0.05, posture_gain=0.1):
        """envs/panda_utils.ik_step, in JAX. Returns 7 joint targets."""
        pos_err = target_pos - data.site_xpos[self._tcp]
        current = data.xquat[self._hand]  # the TCP site has the hand's rotation
        rot_err = quat_to_rotvec(quat_mul(target_quat, quat_conj(current)))
        err = jp.concatenate([pos_err, rot_err])
        jacp, jacr = mjx.jac(model, data, data.site_xpos[self._tcp], self._hand)
        jac = jp.concatenate([jacp.T, jacr.T])[:, :7]
        jac_pinv = jac.T @ jp.linalg.inv(jac @ jac.T + damping**2 * jp.eye(6))
        dq = jac_pinv @ err
        q = data.qpos[:7]
        dq = dq + (jp.eye(7) - jac_pinv @ jac) @ (posture_gain * (self._posture - q))
        dq = jp.clip(dq, -max_step, max_step)
        return jp.clip(q + dq, self._jnt_low, self._jnt_high)

    # ------------------------------------------------------------- checks
    def _contacts_between(self, data, body_mask_a, body_mask_b):
        """Is any geom of a body in mask a touching any geom of a body in mask b?"""
        c = data.contact
        b1, b2 = self._geom_body[c.geom1], self._geom_body[c.geom2]
        touching = c.dist < 0
        hit = (body_mask_a[b1] & body_mask_b[b2]) | (body_mask_a[b2] & body_mask_b[b1])
        return jp.any(hit & touching)

    def _target_mask(self, scene):
        body = self._obj_bodies[scene["target"]]
        return jp.zeros(self._mj_model.nbody, bool).at[body].set(True)

    def _is_grasped(self, data, scene):
        target = self._target_mask(scene)
        nb = self._mj_model.nbody
        left = jp.zeros(nb, bool).at[self._left].set(True)
        right = jp.zeros(nb, bool).at[self._right].set(True)
        return self._contacts_between(data, target, left) & self._contacts_between(data, target, right)

    def _robot_touching_bin(self, data):
        bin_mask = jp.zeros(self._mj_model.nbody, bool).at[self._bin].set(True)
        return self._contacts_between(data, self._is_robot_body, bin_mask)

    def _target_pos(self, data, scene):
        return data.xpos[self._obj_bodies[scene["target"]]]

    def _rest_z(self, scene):
        return self.params.bin_floor_z + scene["size"][scene["target"], 2] / 2

    def _target_height(self, data, scene):
        return self._target_pos(data, scene)[2] - self._rest_z(scene)

    def _in_drop_zone(self, data, scene):
        pos = self._target_pos(data, scene)
        half = jp.asarray(self.params.drop_size) / 2
        inside = jp.all(jp.abs(pos[:2] - jp.asarray(self.params.drop_center)) <= half)
        on_table = pos[2] < scene["size"][scene["target"], 2]
        return inside & on_table

    def _is_success(self, data, scene, grasped, height):
        if self._config.task == "lift":
            return grasped & (height >= LIFT_TARGET)
        return self._in_drop_zone(data, scene) & ~grasped

    def _target_lost(self, data, scene, grasped):
        pos = self._target_pos(data, scene)
        half = jp.asarray(self.params.bin_inner_size) / 2
        outside = jp.any(jp.abs(pos[:2] - jp.asarray(self.params.bin_center)) > half)
        low = pos[2] < self.params.bin_floor_z + scene["size"][scene["target"], 2]
        out_of_bin = outside & low & ~grasped
        if self._config.task == "place":
            out_of_bin = out_of_bin & ~self._in_drop_zone(data, scene)
        return (pos[2] < -0.05) | out_of_bin

    # ------------------------------------------------------------- reward
    def _term_names(self):
        names = ["reach", "grasp", "lift"] + (["place"] if self._config.task == "place" else [])
        return names + ["success", "action", "bin_contact", "failure"]

    def _reward_terms(self, data, scene, action, grasped, height, success, touched, lost):
        w = self._weights
        tcp = data.site_xpos[self._tcp]
        cube = self._target_pos(data, scene)
        g = grasped.astype(float)
        terms = {
            "reach": w["reach"] * (1 - jp.tanh(10 * jp.linalg.norm(cube - tcp))),
            "grasp": w["grasp"] * g,
            "lift": w["lift"] * g * jp.clip(height / LIFT_TARGET, 0, 1),
        }
        if self._config.task == "place":
            goal_dist = jp.linalg.norm(cube[:2] - jp.asarray(self.params.drop_center))
            lifted = (grasped & (height > 0.02)).astype(float)
            terms["place"] = w["place"] * lifted * (1 - jp.tanh(5 * goal_dist))
        terms["success"] = w["success"] * success.astype(float)
        terms["action"] = -w["action"] * jp.sum(action[:3] ** 2)
        terms["bin_contact"] = -w["bin_contact"] * touched.astype(float)
        terms["failure"] = -w["failure"] * lost.astype(float)
        return terms

    # ------------------------------------------------------------- observation
    def _observation(self, data, info):
        """Same 46 numbers, same order, as the CPU env's extended observation."""
        scene = info["scene"]
        rng, k1, k2 = jax.random.split(info["rng"], 3)
        info = {**info, "rng": rng}
        noise = scene["obs_noise"]
        tcp = data.site_xpos[self._tcp]
        tcp_vel = (tcp - info["prev_tcp"]) / self.dt
        gripper_width = data.qpos[7] + data.qpos[8]
        t = scene["target"]
        body = self._obj_bodies[t]
        cube = data.xpos[body] + noise * jax.random.normal(k1, (3,))
        quat = data.xquat[body]
        quat = jp.where(quat[0] < 0, -quat, quat)
        dof = self._obj_dof_adr[t]
        cube_vel = jax.lax.dynamic_slice(data.qvel, (dof,), (3,))
        goal = jp.array([*self.params.drop_center, 0.0]).at[2].set(scene["size"][t, 2] / 2)
        parts = [tcp, tcp_vel, gripper_width[None], cube, quat, cube_vel, cube - tcp, goal - cube,
                 scene["size"][t], jp.stack([1 - scene["is_sphere"][t], scene["is_sphere"][t]]),
                 jp.stack([jp.sin(info["yaw"]), jp.cos(info["yaw"])])]
        # Other slots in index order, skipping the target: where each is
        # relative to the target, and whether the slot is in use.
        others_noise = noise * jax.random.normal(k2, (self._n, 3))
        rel = data.xpos[self._obj_bodies] + others_noise - cube
        order = jp.argsort(jp.arange(self._n) == t, stable=True)[: self._n - 1]  # all but the target
        present = (jp.arange(self._n) < scene["n_active"]).astype(float)
        rel = jp.where(present[:, None] > 0, rel, 0.0)
        parts.append(jp.concatenate([rel[order], present[order][:, None]], axis=1).reshape(-1))
        return jp.concatenate([jp.ravel(p) for p in parts]).astype(jp.float32), info
