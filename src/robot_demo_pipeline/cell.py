"""Randomized pick-and-place cell built on MuJoCo.

Each call to `Cell.reset(seed)` draws a new layout (object poses and colours, bin
position, lighting, camera pose, start pose of the arm) from a seeded RNG, so any
episode can be regenerated exactly from its seed. This is the "controlled variability"
a real training cell provides: the same task, never the exact same scene twice.

Action (8,): 7 arm joint position targets in radians, then a gripper command in [0, 1]
(0 = open, 1 = closed).
"""

from __future__ import annotations

import colorsys
from dataclasses import asdict, dataclass
from importlib import resources

import mujoco
import numpy as np

from .menagerie import panda_dir

CAMERAS = ("front", "wrist")
ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 8))
OBJECTS = ("cube", "cylinder", "block")
TARGET = "cube"
HOME_ARM_QPOS = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])
TCP_OFFSET = 0.1034  # flange to fingertip centre, metres (Franka Hand)
GRASP_FORCE_THRESHOLD = 0.1  # newtons; above this a finger is touching something
GRIPPER_STIFFNESS_SCALE = 10.0


@dataclass(frozen=True)
class CellConfig:
    """Everything that defines the cell's variability. Change it here, not in code."""

    image_height: int = 240
    image_width: int = 320
    control_hz: int = 20
    spawn_x: tuple[float, float] = (0.38, 0.62)
    spawn_y: tuple[float, float] = (-0.05, 0.28)
    min_object_gap: float = 0.09
    arm_start_jitter: float = 0.05  # rad, per joint
    bin_jitter: float = 0.02  # m
    camera_pos_jitter: float = 0.02  # m
    camera_rot_jitter: float = 0.03  # rad
    light_scale: tuple[float, float] = (0.6, 1.3)
    light_pos_jitter: float = 0.3  # m
    settle_time: float = 0.3  # s of physics after reset so objects come to rest


@dataclass(frozen=True)
class Layout:
    """The sampled scene for one episode. Stored with each episode for later analysis."""

    seed: int
    object_xy_yaw: dict[str, tuple[float, float, float]]
    object_rgb: dict[str, tuple[float, float, float]]
    bin_xy: tuple[float, float]
    light_scale: float
    arm_start: tuple[float, ...]

    def to_dict(self) -> dict:
        return asdict(self)


def load_model() -> mujoco.MjModel:
    """Compile the cell: cell.xml + Panda + wrist camera, TCP site and touch sensors."""
    robot_dir = panda_dir()
    # cell.xml includes panda.xml, so it has to sit in the same folder to resolve paths.
    cell_path = robot_dir / "rdp_cell.xml"
    cell_path.write_text(
        resources.files("robot_demo_pipeline").joinpath("models/cell.xml").read_text()
    )

    spec = mujoco.MjSpec.from_file(str(cell_path))
    spec.delete(spec.key("home"))  # Menagerie's keyframe has no entries for our objects.

    # Menagerie's gripper squeezes with only ~2 N, so grasped objects slip while carried.
    # Scale its stiffness 10x (~20 N grip; the real Franka Hand does 70 N). The
    # control-to-position mapping is unchanged because gain and bias scale together.
    gripper = spec.actuator("actuator8")
    gripper.gainprm[0] *= GRIPPER_STIFFNESS_SCALE
    gripper.biasprm[1] *= GRIPPER_STIFFNESS_SCALE
    gripper.biasprm[2] *= GRIPPER_STIFFNESS_SCALE

    hand = spec.body("hand")
    hand.add_site(name="tcp", pos=[0, 0, TCP_OFFSET], size=[0.005, 0, 0], group=5)
    # Mounted on the back of the hand, looking along the fingers (+z of the hand),
    # rolled so the fingertips sit at the bottom of the image.
    hand.add_camera(name="wrist", pos=[0.065, 0.0, 0.02], quat=[0, 0.7071, 0.7071, 0], fovy=75)
    for finger in ("left_finger", "right_finger"):
        spec.body(finger).add_site(
            name=f"{finger}_pad",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.011, 0.007, 0.013],
            pos=[0, 0.0055, 0.045],
            group=5,
        )
        spec.add_sensor(
            name=f"{finger}_force",
            type=mujoco.mjtSensor.mjSENS_TOUCH,
            objtype=mujoco.mjtObj.mjOBJ_SITE,
            objname=f"{finger}_pad",
        )
    return spec.compile()


class Cell:
    """The simulated cell. Use as a context manager so the renderer is released."""

    def __init__(self, config: CellConfig | None = None):
        self.config = config or CellConfig()
        self.model = load_model()
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(
            self.model, self.config.image_height, self.config.image_width
        )
        self.n_substeps = round(1.0 / (self.config.control_hz * self.model.opt.timestep))
        self.layout: Layout | None = None

        m = self.model
        self._arm_qpos = np.array([m.jnt_qposadr[m.joint(j).id] for j in ARM_JOINTS])
        self._arm_qvel = np.array([m.jnt_dofadr[m.joint(j).id] for j in ARM_JOINTS])
        self._finger_qpos = np.array(
            [m.jnt_qposadr[m.joint(f"finger_joint{i}").id] for i in (1, 2)]
        )
        self._obj_qpos = {o: m.jnt_qposadr[m.joint(f"{o}_joint").id] for o in OBJECTS}
        self._obj_half_height = {o: _half_height(m.geom(o)) for o in OBJECTS}
        self._bin_body = m.body("bin").id
        self._front_cam = m.camera("front").id

        # Nominal values, restored before every randomization.
        self._nominal = {
            "bin_pos": m.body_pos[self._bin_body].copy(),
            "cam_pos": m.cam_pos[self._front_cam].copy(),
            "cam_quat": m.cam_quat[self._front_cam].copy(),
            "light_pos": m.light_pos.copy(),
            "light_diffuse": m.light_diffuse.copy(),
            "table_rgba": m.geom("table").rgba.copy(),
        }

        # Some OpenGL drivers (software rendering in particular) initialise GPU state
        # lazily, so the first frames of a new context can differ by a few pixel values.
        # One throwaway episode primes the renderer: every episode is then
        # bit-reproducible from its seed.
        self.reset(seed=0)
        self.layout = None

    # ------------------------------------------------------------------ episode API

    def reset(self, seed: int) -> dict[str, np.ndarray]:
        """Start a new episode with a layout drawn from `seed`. Returns the first observation."""
        rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        self.layout = self._randomize(rng, seed)

        arm = np.array(self.layout.arm_start)
        self.data.qpos[self._arm_qpos] = arm
        self.data.qpos[self._finger_qpos] = 0.04
        self.data.ctrl[:7] = arm
        self.data.ctrl[7] = 255.0  # open
        for name, (x, y, yaw) in self.layout.object_xy_yaw.items():
            adr = self._obj_qpos[name]
            z = self._obj_half_height[name] + 0.001
            self.data.qpos[adr : adr + 7] = [x, y, z, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]

        mujoco.mj_forward(self.model, self.data)
        for _ in range(round(self.config.settle_time / self.model.opt.timestep)):
            mujoco.mj_step(self.model, self.data)
        self.data.time = 0.0
        return self.observe()

    def sample_layout(self, seed: int) -> Layout:
        """The layout `reset(seed)` would use, without running any physics.

        Changes the model's colours and lights like a reset does; the next `reset`
        restores everything from the nominal values.
        """
        return self._randomize(np.random.default_rng(seed), seed)

    def step(self, action: np.ndarray) -> dict[str, np.ndarray]:
        """Apply one action for 1 / control_hz seconds. Returns the next observation."""
        action = np.asarray(action, dtype=float)
        if action.shape != (8,):
            raise ValueError(f"action must have shape (8,), got {action.shape}")
        lo, hi = self.model.actuator_ctrlrange[:7].T
        self.data.ctrl[:7] = np.clip(action[:7], lo, hi)
        self.data.ctrl[7] = 255.0 * (1.0 - np.clip(action[7], 0.0, 1.0))
        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)
        return self.observe()

    def observe(self) -> dict[str, np.ndarray]:
        """What a real cell would record: two cameras, proprioception, fingertip force."""
        d = self.data
        obs = {cam: self.render(cam) for cam in CAMERAS}
        obs["joint_pos"] = d.qpos[self._arm_qpos].copy()
        obs["joint_vel"] = d.qvel[self._arm_qvel].copy()
        obs["gripper_width"] = np.array([d.qpos[self._finger_qpos].sum()])
        obs["finger_force"] = np.array(
            [d.sensor("left_finger_force").data[0], d.sensor("right_finger_force").data[0]]
        )
        tcp = d.site("tcp")
        obs["tcp_pos"] = tcp.xpos.copy()
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, tcp.xmat)
        obs["tcp_quat"] = quat
        obs["time"] = np.array([d.time])
        return obs

    def render(self, camera: str) -> np.ndarray:
        self.renderer.update_scene(self.data, camera=camera)
        return self.renderer.render()

    # --------------------------------------------------------------- privileged state

    def object_pos(self, name: str) -> np.ndarray:
        return self.data.body(name).xpos.copy()

    def is_grasping(self) -> bool:
        force = [self.data.sensor(f"{f}_force").data[0] for f in ("left_finger", "right_finger")]
        return min(force) > GRASP_FORCE_THRESHOLD

    def is_success(self) -> bool:
        """The cube is inside the bin and released."""
        zone = self.data.site("bin_zone")
        local = zone.xmat.reshape(3, 3).T @ (self.object_pos(TARGET) - zone.xpos)
        inside = np.all(np.abs(local) <= self.model.site("bin_zone").size)
        return bool(inside and not self.is_grasping())

    # ---------------------------------------------------------------- randomization

    def _randomize(self, rng: np.random.Generator, seed: int) -> Layout:
        c, m, nom = self.config, self.model, self._nominal

        # Objects: rejection-sample positions with a minimum gap, random yaw.
        placed: dict[str, tuple[float, float, float]] = {}
        while len(placed) < len(OBJECTS):
            xy = rng.uniform([c.spawn_x[0], c.spawn_y[0]], [c.spawn_x[1], c.spawn_y[1]])
            if all(np.hypot(*(xy - p[:2])) >= c.min_object_gap for p in placed.values()):
                yaw = rng.uniform(-np.pi, np.pi)
                placed[OBJECTS[len(placed)]] = (float(xy[0]), float(xy[1]), float(yaw))

        # Colours: three well-separated hues, so shape (not colour) identifies the target.
        hue0 = rng.uniform()
        rgb = {}
        for i, name in enumerate(OBJECTS):
            hue = (hue0 + i / 3 + rng.uniform(-0.05, 0.05)) % 1.0
            rgb[name] = colorsys.hsv_to_rgb(hue, rng.uniform(0.55, 0.9), rng.uniform(0.6, 0.95))
            m.geom(name).rgba[:3] = rgb[name]
        m.geom("table").rgba[:3] = np.clip(nom["table_rgba"][:3] * rng.uniform(0.8, 1.2), 0, 1)

        # Bin position.
        m.body_pos[self._bin_body] = nom["bin_pos"]
        m.body_pos[self._bin_body, :2] += rng.uniform(-c.bin_jitter, c.bin_jitter, 2)

        # Lighting: brightness and light positions.
        scale = rng.uniform(*c.light_scale)
        m.light_diffuse[:] = np.clip(nom["light_diffuse"] * scale, 0, 1)
        jitter = c.light_pos_jitter
        m.light_pos[:] = nom["light_pos"] + rng.uniform(-jitter, jitter, nom["light_pos"].shape)

        # Front camera: small shift and rotation, as if the mount were bumped.
        shift = rng.uniform(-c.camera_pos_jitter, c.camera_pos_jitter, 3)
        m.cam_pos[self._front_cam] = nom["cam_pos"] + shift
        axis = rng.normal(size=3)
        angle = rng.uniform(0, c.camera_rot_jitter)
        tilt = np.empty(4)
        mujoco.mju_axisAngle2Quat(tilt, axis / np.linalg.norm(axis), angle)
        quat = np.empty(4)
        mujoco.mju_mulQuat(quat, nom["cam_quat"], tilt)
        m.cam_quat[self._front_cam] = quat

        arm = HOME_ARM_QPOS + rng.uniform(-c.arm_start_jitter, c.arm_start_jitter, 7)
        return Layout(
            seed=seed,
            object_xy_yaw={k: tuple(float(v) for v in p) for k, p in placed.items()},
            object_rgb={k: tuple(float(v) for v in col) for k, col in rgb.items()},
            bin_xy=tuple(float(v) for v in m.body_pos[self._bin_body, :2]),
            light_scale=float(scale),
            arm_start=tuple(float(v) for v in arm),
        )

    # -------------------------------------------------------------------- lifecycle

    def close(self) -> None:
        self.renderer.close()

    def __enter__(self) -> Cell:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _half_height(geom) -> float:
    """Half height of a box or cylinder geom resting flat on the table."""
    if geom.type == mujoco.mjtGeom.mjGEOM_BOX:
        return float(geom.size[2])
    if geom.type == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return float(geom.size[1])
    raise ValueError(f"unsupported object geom type {geom.type}")
