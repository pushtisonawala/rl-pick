"""The pick scene (Day 2), with randomisation (Day 5).

What is in it (robot base at the origin, x = forward, y = left, z = up):

    table      the robot is bolted to it; the table top is at z = 0
    bin        an open box on the table; objects start inside it
    drop zone  a flat green square on the table; objects should end up there
    objects    boxes or spheres to pick, placed at random inside the bin

SceneParams holds every size, position and randomisation range in one place,
so a later "curriculum" step can make scenes easier or harder by changing
numbers. Its defaults are the Day 2-4 scene: one 4 cm cube, nothing random.

sample_scene() draws one random scene from those ranges as a SceneSpec: the
exact objects, positions, target, noise, delay and damping. A SceneSpec can be
saved to JSON and replayed exactly (the fixed test sets in evals/ are lists of
them). PickScene builds the model once and applies a SceneSpec to it.

Object slots. The model always has n_objects object "slots". Each slot has a
box shape and a sphere shape. A scene uses only some slots, and in each used
slot only one shape is full size; the other shrinks to 1 mm inside it, where
it can never touch anything. Unused slots wait on the floor far from the
table. Sizes, masses and frictions are written straight into the model's
arrays. The model is never rebuilt, which is what the GPU version (MJX) needs:
it cannot rebuild a model inside a training run.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import mujoco
import numpy as np

from envs.panda_utils import panda_spec, reset_home

BOX = mujoco.mjtGeom.mjGEOM_BOX
SPHERE = mujoco.mjtGeom.mjGEOM_SPHERE
SHAPES = ("box", "sphere")  # MJX cannot collide cylinders with boxes or meshes
TINY = 0.001  # size of a switched-off shape (m)

TARGET_COLOUR = [0.85, 0.20, 0.20, 1]  # the object to pick is always red
OTHER_COLOURS = [
    [0.20, 0.45, 0.90, 1],  # blue
    [0.95, 0.75, 0.15, 1],  # yellow
    [0.60, 0.30, 0.80, 1],  # purple
    [0.95, 0.50, 0.15, 1],  # orange
    [0.20, 0.75, 0.75, 1],  # teal
]
CUBE_COLOURS = [TARGET_COLOUR] + OTHER_COLOURS  # kept for older scripts


@dataclass
class SceneParams:
    """Every size, position and randomisation range of the scene.

    Units: metres, kilograms, seconds. A range is (low, high); a value is drawn
    uniformly between them for every new scene. low == high means "fixed".
    """

    # Table. Its top is at z = 0, the same height as the robot's base.
    table_height: float = 0.75
    table_size: tuple[float, float] = (1.2, 1.2)  # x, y
    table_center_x: float = 0.30

    # Bin: an open box the objects start in.
    bin_center: tuple[float, float] = (0.50, 0.15)
    bin_inner_size: tuple[float, float] = (0.28, 0.28)  # x, y, inside the walls
    bin_wall_height: float = 0.045  # above the bin floor
    bin_wall_thickness: float = 0.012
    bin_floor_thickness: float = 0.01

    # Drop zone: where objects should end up.
    drop_center: tuple[float, float] = (0.50, -0.25)
    drop_size: tuple[float, float] = (0.16, 0.16)

    # How many objects. n_objects = number of slots in the model = the most a
    # scene can have. Each scene has between min_objects and n_objects.
    n_objects: int = 1
    min_objects: int | None = None  # None: always n_objects

    # The default object: a 4 cm cube of 50 g (the gripper opens to 8 cm).
    cube_size: float = 0.04
    cube_mass: float = 0.05

    # Object randomisation. None means "use the default cube's value".
    shapes: tuple[str, ...] = ("box",)  # any of SHAPES
    shape_probs: tuple[float, ...] | None = None  # None: all shapes equally likely
    width_range: tuple[float, float] | None = None  # box side along x and along y (drawn separately), sphere diameter
    height_range: tuple[float, float] | None = None  # box side along z
    mass_range: tuple[float, float] | None = None  # kg
    friction_range: tuple[float, float] = (1.0, 1.0)  # sliding friction of the object

    # Robot and sensor randomisation.
    joint_damping_range: tuple[float, float] = (1.0, 1.0)  # arm joints, N m s/rad (Menagerie: 1)
    obs_noise_range: tuple[float, float] = (0.0, 0.0)  # std of noise on observed positions (m)
    action_noise_range: tuple[float, float] = (0.0, 0.0)  # std of noise added to actions
    action_delay_range: tuple[int, int] = (0, 0)  # actions arrive this many steps late

    # Gripper squeeze, as a multiple of the Menagerie default. The default
    # squeezes with only about 2 newtons: the fingers spread and drop the cube
    # as soon as the arm starts to lift. 10x gives about 20 N, closer to a
    # real Panda. Open and closed positions do not change.
    gripper_strength: float = 10.0

    # Collisions for the arm links (not the hand and fingers). Off: the links
    # never reach the table or bin in this task, and checking their detailed
    # shapes makes the GPU version (MJX) many times slower.
    arm_collisions: bool = False

    # Simple gripper collisions: the hand and each finger collide as a box
    # (fingers trimmed level with their pads) plus the two finger pads that do
    # the gripping. They still look the same. The detailed shapes create
    # ~1000 possible contacts per scene; this makes the GPU version about 4x
    # faster and grips as well. Off for the Day 2-4 scene, on for Day 5+.
    simple_gripper_collisions: bool = False

    # Sampler rules.
    wall_margin: float = 0.07  # object centres stay this far from the inner walls (room for the open fingers)
    min_gap: float = 0.02  # free space kept between any two objects
    random_yaw: bool = True  # random rotation about the vertical axis

    @property
    def bin_floor_z(self) -> float:
        """Height of the top of the bin floor, where objects rest."""
        return self.bin_floor_thickness

    @property
    def fewest_objects(self) -> int:
        return self.n_objects if self.min_objects is None else self.min_objects


@dataclass
class ObjectPose:
    """Where an object sits: x, y on the bin floor and its rotation (yaw)."""

    x: float
    y: float
    yaw: float  # radians, about the vertical axis


@dataclass
class ObjectSpec:
    """One object in a scene, exactly."""

    shape: str  # "box" or "sphere"
    size: tuple[float, float, float]  # full size along x, y, z (sphere: diameter three times)
    mass: float
    friction: float
    x: float
    y: float
    yaw: float

    @property
    def footprint_radius(self) -> float:
        """Radius of the smallest circle around the object, seen from above."""
        if self.shape == "sphere":
            return self.size[0] / 2
        return float(np.hypot(self.size[0], self.size[1]) / 2)


@dataclass
class SceneSpec:
    """One complete scene: everything random about it, fixed. Saved as JSON."""

    objects: list[ObjectSpec]
    target: int = 0  # index of the object to pick
    joint_damping: float = 1.0
    obs_noise: float = 0.0
    action_noise: float = 0.0
    action_delay: int = 0
    name: str = ""  # e.g. "multi_object/017" for test-set scenes

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "SceneSpec":
        d = dict(d)
        d["objects"] = [ObjectSpec(**{**o, "size": tuple(o["size"])}) for o in d["objects"]]
        return SceneSpec(**d)


def default_object(params: SceneParams, x: float, y: float, yaw: float) -> ObjectSpec:
    c = params.cube_size
    return ObjectSpec("box", (c, c, c), params.cube_mass, 1.0, x, y, yaw)


def min_center_distance(params: SceneParams) -> float:
    """Smallest allowed distance between two default-cube centres.

    A cube turned to any angle always fits inside a circle as wide as its
    diagonal. Two such circles never overlap if the centres are at least one
    diagonal apart, whatever the two angles are. Plus the gap.
    """
    return params.cube_size * np.sqrt(2) + params.min_gap


def place_footprints(
    radii: list[float],
    params: SceneParams,
    rng: np.random.Generator,
    tries_per_object: int = 200,
    max_restarts: int = 50,
) -> list[tuple[float, float]]:
    """Random (x, y) spots in the bin for objects of the given footprint radii,
    with no two closer than their radii plus min_gap.

    Works by "rejection sampling": pick a random spot, and if it is too close
    to an object already placed, throw it away and try again. If an unlucky
    early object leaves no room for a later one, start the layout over.
    """
    center = np.array(params.bin_center)
    inner_half = np.array(params.bin_inner_size) / 2
    for _ in range(max_restarts):
        spots: list[tuple[float, float]] = []
        for r in radii:
            # Big objects keep their edge, not just their centre, clear of the walls.
            margin = max(params.wall_margin, r + 0.04)
            half = inner_half - margin
            if np.any(half < 0):
                raise ValueError("wall_margin is larger than half the bin, nothing fits")
            for _ in range(tries_per_object):
                xy = center + rng.uniform(-half, half)
                if all(np.hypot(xy[0] - sx, xy[1] - sy) >= r + sr + params.min_gap
                       for (sx, sy), sr in zip(spots, radii)):
                    spots.append((float(xy[0]), float(xy[1])))
                    break
            else:
                break  # this object did not fit: start the layout over
        if len(spots) == len(radii):
            return spots
    raise RuntimeError(
        f"Could not fit {len(radii)} objects in the bin after {max_restarts} "
        "attempts. Use fewer or smaller objects, or a smaller wall_margin."
    )


def sample_object_poses(params: SceneParams, rng: np.random.Generator) -> list[ObjectPose]:
    """Random poses for params.n_objects default cubes, none overlapping (Day 2)."""
    r = params.cube_size * np.sqrt(2) / 2
    spots = place_footprints([r] * params.n_objects, params, rng)
    return [ObjectPose(x, y, float(rng.uniform(-np.pi, np.pi)) if params.random_yaw else 0.0)
            for x, y in spots]


def _draw(rng: np.random.Generator, value_range, default: float) -> float:
    if value_range is None:
        return float(default)
    low, high = value_range
    return float(low) if low == high else float(rng.uniform(low, high))


def sample_scene(params: SceneParams, rng: np.random.Generator, max_redraws: int = 20) -> SceneSpec:
    """Draw one random scene from all the ranges in params.

    If the drawn objects cannot all fit in the bin, draw new objects (up to
    max_redraws times) before giving up.
    """
    probs = None if params.shape_probs is None else np.array(params.shape_probs) / np.sum(params.shape_probs)
    for attempt in range(max_redraws):
        n = int(rng.integers(params.fewest_objects, params.n_objects + 1))
        objects = []
        for _ in range(n):
            shape = str(rng.choice(params.shapes, p=probs)) if len(params.shapes) > 1 else params.shapes[0]
            if shape not in SHAPES:
                raise ValueError(f"unknown shape {shape!r}, use one of {SHAPES}")
            if shape == "sphere":
                d = _draw(rng, params.width_range, params.cube_size)
                size = (d, d, d)
            else:
                size = (_draw(rng, params.width_range, params.cube_size),
                        _draw(rng, params.width_range, params.cube_size),
                        _draw(rng, params.height_range, params.cube_size))
            mass = _draw(rng, params.mass_range, params.cube_mass)
            friction = _draw(rng, params.friction_range, 1.0)
            objects.append(ObjectSpec(shape, size, mass, friction, 0.0, 0.0, 0.0))
        try:
            spots = place_footprints([o.footprint_radius for o in objects], params, rng)
            break
        except RuntimeError:
            if attempt == max_redraws - 1:
                raise

    for o, (x, y) in zip(objects, spots):
        o.x, o.y = x, y
        o.yaw = float(rng.uniform(-np.pi, np.pi)) if params.random_yaw else 0.0

    lo, hi = params.action_delay_range
    return SceneSpec(
        objects=objects,
        target=int(rng.integers(n)),
        joint_damping=_draw(rng, params.joint_damping_range, 1.0),
        obs_noise=_draw(rng, params.obs_noise_range, 0.0),
        action_noise=_draw(rng, params.action_noise_range, 0.0),
        action_delay=int(rng.integers(lo, hi + 1)),
    )


def parking_spot(params: SceneParams, slot: int) -> np.ndarray:
    """Where an unused object slot waits: on the floor, far from the table."""
    return np.array([-1.5, -1.0 + 0.25 * slot, -params.table_height + TINY])


def slot_values(spec: SceneSpec, params: SceneParams) -> dict[str, np.ndarray]:
    """Per-slot model values for a scene: sizes, masses, frictions, colours.

    Used by both the CPU scene (written into MjModel) and the GPU version
    (written into the MJX model), so both always build the scene identically.
    Arrays have one row per slot; shapes "box" and "sphere" separately.
    """
    n = params.n_objects
    box_size = np.full((n, 3), TINY)
    sphere_size = np.full((n, 3), TINY)
    mass = np.full(n, 0.01)
    inertia = np.full((n, 3), 1e-6)
    friction = np.ones(n)
    box_rgba = np.zeros((n, 4))
    sphere_rgba = np.zeros((n, 4))
    others = iter(OTHER_COLOURS * 2)
    for i, o in enumerate(spec.objects):
        colour = TARGET_COLOUR if i == spec.target else next(others)
        sx, sy, sz = o.size
        if o.shape == "sphere":
            r = sx / 2
            sphere_size[i] = (r, r, r)
            sphere_rgba[i] = colour
            inertia[i] = 0.4 * o.mass * r * r
        else:
            box_size[i] = (sx / 2, sy / 2, sz / 2)
            box_rgba[i] = colour
            inertia[i] = o.mass / 12 * np.array([sy**2 + sz**2, sx**2 + sz**2, sx**2 + sy**2])
        mass[i] = o.mass
        friction[i] = o.friction
    # Bounding sphere and box of every shape: MuJoCo uses them to skip
    # collision checks between things that are far apart.
    box_rbound = np.linalg.norm(box_size, axis=1)
    sphere_rbound = sphere_size[:, 0]
    # "Inverse weights": how easily a push moves each object. MuJoCo works
    # them out once when the model is built and uses them to tune contacts;
    # left at the old values, light or heavy objects make the physics blow up.
    # For a free object they are simply 1/mass and the average 1/inertia.
    inv_rot = np.mean(1.0 / inertia, axis=1)
    invweight_body = np.stack([1.0 / mass, inv_rot], axis=1)
    invweight_dof = np.concatenate([np.repeat(1.0 / mass[:, None], 3, 1), np.repeat(inv_rot[:, None], 3, 1)], axis=1)
    # The rest of what MuJoCo works out once: the mass "seen" by each of the
    # 6 ways an object can move, and the object's size used for turning.
    dof_m0 = np.concatenate([np.repeat(mass[:, None], 3, 1), inertia], axis=1)
    dof_length = np.concatenate([np.ones((n, 3)), np.repeat(np.maximum(box_rbound, sphere_rbound)[:, None], 3, 1)], axis=1)
    return {
        "dof_m0": dof_m0, "dof_length": dof_length,
        "box_size": box_size, "box_rbound": box_rbound, "box_rgba": box_rgba,
        "sphere_size": sphere_size, "sphere_rbound": sphere_rbound, "sphere_rgba": sphere_rgba,
        "mass": mass, "inertia": inertia, "friction": friction,
        "invweight_body": invweight_body, "invweight_dof": invweight_dof,
    }


def object_start_qpos(spec: SceneSpec, params: SceneParams) -> np.ndarray:
    """Starting position + rotation (7 numbers) of every slot, one row each."""
    q = np.zeros((params.n_objects, 7))
    for i in range(params.n_objects):
        if i < len(spec.objects):
            o = spec.objects[i]
            q[i, :3] = (o.x, o.y, params.bin_floor_z + o.size[2] / 2)
            q[i, 3:] = yaw_to_quat(o.yaw)
        else:
            q[i, :3] = parking_spot(params, i)
            q[i, 3] = 1.0
    return q


def yaw_to_quat(yaw: float) -> np.ndarray:
    """Rotation about the vertical axis as a quaternion (w, x, y, z)."""
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def quat_to_yaw(quat: np.ndarray) -> float:
    """The rotation about the vertical axis, from a quaternion (w, x, y, z)."""
    w, x, y, z = quat
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def build_scene_spec(params: SceneParams) -> mujoco.MjSpec:
    """The Panda plus table, bin, drop zone and cubes, as an editable recipe."""
    spec = panda_spec()
    world = spec.worldbody

    # The floor moves down so the table can stand on it.
    spec.geom("floor").pos = [0, 0, -params.table_height]

    # Stronger gripper (see SceneParams.gripper_strength). The gripper motor
    # pushes with  gain * command - stiffness * opening - damping * speed.
    # Multiplying gain and stiffness by the same number keeps the open and
    # closed positions, but makes the push that many times harder.
    gripper = spec.actuator("actuator8")
    gain, bias = list(gripper.gainprm), list(gripper.biasprm)
    gain[0] *= params.gripper_strength
    bias[1] *= params.gripper_strength
    bias[2] *= np.sqrt(params.gripper_strength)  # damping grows more gently, to avoid shaking
    gripper.gainprm, gripper.biasprm = gain, bias

    tx, ty = params.table_size
    world.add_geom(
        name="table",
        type=BOX,
        size=[tx / 2, ty / 2, params.table_height / 2],
        pos=[params.table_center_x, 0, -params.table_height / 2],
        rgba=[0.62, 0.50, 0.38, 1],
    )

    # Bin: a floor plate and four walls, all fixed to the table.
    ix, iy = params.bin_inner_size
    t, ft, wh = params.bin_wall_thickness, params.bin_floor_thickness, params.bin_wall_height
    bin_rgba = [0.55, 0.57, 0.60, 1]
    bin_body = world.add_body(name="bin", pos=[*params.bin_center, 0])
    bin_body.add_geom(
        name="bin_floor", type=BOX, size=[ix / 2 + t, iy / 2 + t, ft / 2],
        pos=[0, 0, ft / 2], rgba=bin_rgba,
    )
    wall_z = ft + wh / 2
    for name, pos, size in [
        ("bin_wall_front", [ix / 2 + t / 2, 0, wall_z], [t / 2, iy / 2 + t, wh / 2]),
        ("bin_wall_back", [-ix / 2 - t / 2, 0, wall_z], [t / 2, iy / 2 + t, wh / 2]),
        ("bin_wall_left", [0, iy / 2 + t / 2, wall_z], [ix / 2, t / 2, wh / 2]),
        ("bin_wall_right", [0, -iy / 2 - t / 2, wall_z], [ix / 2, t / 2, wh / 2]),
    ]:
        bin_body.add_geom(name=name, type=BOX, size=size, pos=pos, rgba=bin_rgba)

    # Drop zone: only a picture on the table. contype/conaffinity = 0 means
    # nothing can bump into it.
    dx, dy = params.drop_size
    world.add_geom(
        name="drop_zone", type=BOX, size=[dx / 2, dy / 2, 0.001],
        pos=[*params.drop_center, 0.001], rgba=[0.2, 0.75, 0.3, 0.6],
        contype=0, conaffinity=0,
    )

    # Arm links: collisions off unless asked for (see SceneParams.arm_collisions).
    if not params.arm_collisions:
        for name in ["link0", "link1", "link2", "link3", "link4", "link5", "link6", "link7"]:
            for geom in spec.body(name).geoms:
                geom.contype, geom.conaffinity = 0, 0

    if params.simple_gripper_collisions:
        simplify_gripper_collisions(spec)

    # Object slots. A "free joint" lets a body move and turn in every
    # direction, so it can fall, slide and be carried. Each slot has a box and
    # a sphere shape; PickScene.apply() sizes them for each scene.
    c = params.cube_size / 2
    slot_qpos = []
    for i in range(params.n_objects):
        start = list(parking_spot(params, i))
        body = world.add_body(name=f"obj{i}", pos=start)
        body.add_freejoint(name=f"obj{i}_joint")
        body.add_geom(name=f"obj{i}_box", type=BOX, size=[c, c, c], mass=params.cube_mass,
                      rgba=CUBE_COLOURS[i % len(CUBE_COLOURS)], friction=[1.0, 0.005, 0.0001])
        body.add_geom(name=f"obj{i}_sphere", type=SPHERE, size=[TINY, 0, 0], mass=0,
                      rgba=[0, 0, 0, 0], friction=[1.0, 0.005, 0.0001])
        slot_qpos += start + [1, 0, 0, 0]

    # The saved "home" pose only knows the robot's joints. Add the slots so
    # its size matches the new scene.
    for key in spec.keys:
        key.qpos = list(key.qpos) + slot_qpos
    return spec


def _bounding_box(model: mujoco.MjModel, geom: int) -> tuple[np.ndarray, np.ndarray]:
    """A mesh's bounding box in its body's frame: (centre, half-size)."""
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, model.geom_quat[geom])
    rot = rot.reshape(3, 3)
    centre = model.geom_pos[geom] + rot @ model.geom_aabb[geom, :3]
    half = np.abs(rot) @ model.geom_aabb[geom, 3:]
    return centre, half


def simplify_gripper_collisions(spec: mujoco.MjSpec) -> None:
    """Swap the hand's and fingers' detailed collision shapes for boxes.

    hand     its detailed shape becomes its bounding box
    fingers  each detailed shape becomes its bounding box, trimmed so its
             inner face lines up with the finger pad: the pads still do the
             gripping, as on the real robot (an untrimmed box sticks out 3 mm
             past the pads and grips worse)
    pads     the two main pads stay; the 8 tiny edge pads go

    Measured on the test sets with the hand-written policy, this grips as
    well as the detailed shapes (slightly better) and makes the GPU version
    about 4x faster. Visual shapes are not touched.
    """
    ref = panda_spec().compile()  # to read the detailed shapes' sizes

    def collidable(body_id, geom_type):
        return [g for g in range(ref.ngeom) if ref.geom_bodyid[g] == body_id
                and (ref.geom_contype[g] or ref.geom_conaffinity[g]) and ref.geom_type[g] == geom_type]

    for body_name in ["hand", "left_finger", "right_finger"]:
        body = spec.body(body_name)
        for geom in body.geoms:
            if not (geom.contype or geom.conaffinity):
                continue
            if geom.type == mujoco.mjtGeom.mjGEOM_MESH or (geom.type == BOX and geom.size[0] < 0.005):
                geom.contype, geom.conaffinity = 0, 0

        body_id = ref.body(body_name).id
        mesh = collidable(body_id, mujoco.mjtGeom.mjGEOM_MESH)[0]
        centre, half = _bounding_box(ref, mesh)
        if body_name != "hand":
            # Trim along the closing direction (the finger joint's axis) so the
            # box's inner face is level with the pad's inner face.
            pad = [g for g in collidable(body_id, BOX) if ref.geom_size[g][0] >= 0.005][0]
            joint = [j for j in range(ref.njnt) if ref.jnt_bodyid[j] == body_id][0]
            axis = int(np.argmax(np.abs(ref.jnt_axis[joint])))
            rot = np.zeros(9)
            mujoco.mju_quat2Mat(rot, ref.geom_quat[pad])
            pad_half = np.abs(rot.reshape(3, 3)) @ ref.geom_size[pad]
            inward = np.sign(ref.geom_pos[pad][axis] - centre[axis])
            pad_inner = ref.geom_pos[pad][axis] + inward * pad_half[axis]
            box_inner = centre[axis] + inward * half[axis]
            outer = centre[axis] - inward * half[axis]
            if inward * (box_inner - pad_inner) > 0:
                half[axis] = abs(pad_inner - outer) / 2
                centre[axis] = (pad_inner + outer) / 2
        body.add_geom(
            name=f"{body_name}_collision_box", type=BOX, size=half, pos=centre,
            rgba=[0, 0, 0, 0], group=3, friction=ref.geom_friction[mesh],
        )


class PickScene:
    """The built scene, ready to reset to random layouts and step."""

    def __init__(self, params: SceneParams | None = None):
        self.params = params or SceneParams()
        self.model = build_scene_spec(self.params).compile()
        self.data = mujoco.MjData(self.model)
        m = self.model
        n = self.params.n_objects
        self.body_ids = np.array([m.body(f"obj{i}").id for i in range(n)])
        self.box_geoms = np.array([m.geom(f"obj{i}_box").id for i in range(n)])
        self.sphere_geoms = np.array([m.geom(f"obj{i}_sphere").id for i in range(n)])
        self.qpos_adr = np.array([m.joint(f"obj{i}_joint").qposadr[0] for i in range(n)])
        self.dof_adr = np.array([m.joint(f"obj{i}_joint").dofadr[0] for i in range(n)])
        self.spec: SceneSpec | None = None
        self.poses: list[ObjectPose] = []
        reset_home(self.model, self.data)

    # ------------------------------------------------------------ scenes
    def default_spec(self, poses: list[ObjectPose]) -> SceneSpec:
        """A scene of default cubes at the given poses (the Day 2-4 scene)."""
        return SceneSpec(objects=[default_object(self.params, p.x, p.y, p.yaw) for p in poses])

    def reset(
        self,
        seed: int | None = None,
        settle_seconds: float = 0.3,
        poses: list[ObjectPose] | None = None,
        spec: SceneSpec | None = None,
    ) -> list[ObjectPose]:
        """Robot to home, objects into the bin.

        Which objects and where, in order of priority:
            spec   exactly this scene (e.g. one from a saved test set)
            poses  default cubes at exactly these poses
            seed   a new random scene from the ranges in SceneParams

        Then lets physics run briefly with the arm holding still, so the
        objects settle before anything starts.
        """
        if spec is None:
            if poses is not None:
                spec = self.default_spec(poses)
            else:
                spec = sample_scene(self.params, np.random.default_rng(seed))
        self.apply(spec)
        reset_home(self.model, self.data)
        q = object_start_qpos(spec, self.params)
        for i in range(self.params.n_objects):
            self.data.qpos[self.qpos_adr[i]:self.qpos_adr[i] + 7] = q[i]
            self.data.qvel[self.dof_adr[i]:self.dof_adr[i] + 6] = 0
        mujoco.mj_forward(self.model, self.data)
        for _ in range(int(settle_seconds / self.model.opt.timestep)):
            mujoco.mj_step(self.model, self.data)
        return self.poses

    def apply(self, spec: SceneSpec) -> None:
        """Write a scene's sizes, masses, frictions and colours into the model."""
        if len(spec.objects) > self.params.n_objects:
            raise ValueError(f"scene has {len(spec.objects)} objects, model has {self.params.n_objects} slots")
        m, v = self.model, slot_values(spec, self.params)
        m.geom_size[self.box_geoms] = v["box_size"]
        m.geom_rbound[self.box_geoms] = v["box_rbound"]
        m.geom_aabb[self.box_geoms, 3:] = v["box_size"]
        m.geom_rgba[self.box_geoms] = v["box_rgba"]
        m.geom_size[self.sphere_geoms] = v["sphere_size"]
        m.geom_rbound[self.sphere_geoms] = v["sphere_rbound"]
        m.geom_aabb[self.sphere_geoms, 3:] = v["sphere_size"]
        m.geom_rgba[self.sphere_geoms] = v["sphere_rgba"]
        m.geom_friction[self.box_geoms, 0] = v["friction"]
        m.geom_friction[self.sphere_geoms, 0] = v["friction"]
        # MuJoCo also keeps a bounding-box tree per body (the "BVH") that it
        # uses to skip collision checks. It was built for the shapes' first
        # sizes, so it must follow: leaves = one shape each, root = both.
        for i, body in enumerate(self.body_ids):
            for node in range(m.body_bvhadr[body], m.body_bvhadr[body] + m.body_bvhnum[body]):
                geom = m.bvh_nodeid[node]
                if geom == self.box_geoms[i]:
                    m.bvh_aabb[node, 3:] = v["box_size"][i]
                elif geom == self.sphere_geoms[i]:
                    m.bvh_aabb[node, 3:] = v["sphere_size"][i]
                else:
                    m.bvh_aabb[node, 3:] = np.maximum(v["box_size"][i], v["sphere_size"][i])
        m.body_mass[self.body_ids] = v["mass"]
        m.body_inertia[self.body_ids] = v["inertia"]
        m.body_invweight0[self.body_ids] = v["invweight_body"]
        m.body_subtreemass[self.body_ids] = v["mass"]
        for i in range(self.params.n_objects):
            dofs = slice(self.dof_adr[i], self.dof_adr[i] + 6)
            m.dof_invweight0[dofs] = v["invweight_dof"][i]
            m.dof_M0[dofs] = v["dof_m0"][i]
            m.dof_length[dofs] = v["dof_length"][i]
        m.dof_damping[:7] = spec.joint_damping
        self.spec = spec
        self.poses = [ObjectPose(o.x, o.y, o.yaw) for o in spec.objects]

    def set_object_poses(self, poses: list[ObjectPose]) -> None:
        """Move existing objects to new poses on the bin floor (sizes unchanged)."""
        for i, pose in enumerate(poses):
            q, v = self.qpos_adr[i], self.dof_adr[i]
            self.data.qpos[q:q + 3] = [pose.x, pose.y, self.params.bin_floor_z + self.object_height(i) / 2]
            self.data.qpos[q + 3:q + 7] = yaw_to_quat(pose.yaw)
            self.data.qvel[v:v + 6] = 0
        mujoco.mj_forward(self.model, self.data)

    # ------------------------------------------------------------ queries
    @property
    def n_active(self) -> int:
        return len(self.spec.objects) if self.spec else 0

    @property
    def target(self) -> int:
        return self.spec.target if self.spec else 0

    def object_height(self, i: int = 0) -> float:
        return self.spec.objects[i].size[2] if self.spec else self.params.cube_size

    def object_position(self, i: int = 0) -> np.ndarray:
        return self.data.xpos[self.body_ids[i]].copy()

    def object_yaw(self, i: int = 0) -> float:
        return quat_to_yaw(self.data.xquat[self.body_ids[i]])

    def in_drop_zone(self, i: int = 0) -> bool:
        """Is object i resting inside the green square?"""
        pos = self.object_position(i)
        half = np.array(self.params.drop_size) / 2
        inside = np.all(np.abs(pos[:2] - np.array(self.params.drop_center)) <= half)
        on_table = pos[2] < self.object_height(i)  # not hanging in the air
        return bool(inside and on_table)
