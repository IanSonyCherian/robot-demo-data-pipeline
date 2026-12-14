"""End-effector control: turn a gripper target into arm joint targets.

Both the keyboard teleoperator and the scripted expert think in terms of where the
fingertips should be (x, y, z) and how the gripper is turned around the vertical
axis (yaw), always pointing down. `IKController` converts that target into the 7
joint position targets the cell accepts, with damped least-squares inverse kinematics.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from .cell import HOME_ARM_QPOS

# Gripper orientation at yaw = 0: pointing down, fingers closing along world x.
_R_DOWN = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])

# Keep targets inside a box the arm can reach comfortably (metres).
WORKSPACE_LOW = np.array([0.25, -0.45, 0.005])
WORKSPACE_HIGH = np.array([0.75, 0.45, 0.45])
YAW_LIMIT = np.pi / 2
MAX_JOINT_STEP = 0.05  # rad per control step (1 rad/s at 20 Hz)


@dataclass
class EETarget:
    """Fingertip target: position (m), yaw (rad) and gripper command (0 open, 1 closed)."""

    pos: np.ndarray
    yaw: float = 0.0
    gripper: float = 0.0

    def clipped(self) -> EETarget:
        return EETarget(
            pos=np.clip(self.pos, WORKSPACE_LOW, WORKSPACE_HIGH),
            yaw=float(np.clip(self.yaw, -YAW_LIMIT, YAW_LIMIT)),
            gripper=float(np.clip(self.gripper, 0.0, 1.0)),
        )


def target_rotation(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return rz @ _R_DOWN


class IKController:
    """Damped least-squares IK on the `tcp` site, with a pull towards the home posture."""

    def __init__(
        self,
        model: mujoco.MjModel,
        iterations: int = 15,
        damping: float = 1e-2,
        posture_gain: float = 0.05,
    ):
        self.model = model
        self.data = mujoco.MjData(model)  # private copy: IK never touches the simulation
        self.iterations = iterations
        self.damping = damping
        self.posture_gain = posture_gain
        self._site = model.site("tcp").id
        self._dofs = np.array([model.jnt_dofadr[model.joint(f"joint{i}").id] for i in range(1, 8)])
        self._qadr = np.array([model.jnt_qposadr[model.joint(f"joint{i}").id] for i in range(1, 8)])
        self._lo, self._hi = model.jnt_range[[model.joint(f"joint{i}").id for i in range(1, 8)]].T
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    def solve(self, q_start: np.ndarray, target: EETarget) -> np.ndarray:
        """Joint positions (7,) that put the fingertips at `target`, starting from `q_start`."""
        target = target.clipped()
        rot_target = np.empty(4)
        mujoco.mju_mat2Quat(rot_target, target_rotation(target.yaw).flatten())
        q = np.array(q_start, dtype=float)
        err = np.zeros(6)
        rot_now = np.empty(4)

        for _ in range(self.iterations):
            self.data.qpos[self._qadr] = q
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            site = self.data.site(self._site)

            err[:3] = target.pos - site.xpos
            mujoco.mju_mat2Quat(rot_now, site.xmat)
            # mju_subQuat gives the rotation in the site's frame; the Jacobian is in world frame.
            mujoco.mju_subQuat(err[3:], rot_target, rot_now)
            err[3:] = site.xmat.reshape(3, 3) @ err[3:]
            if np.linalg.norm(err[:3]) < 1e-4 and np.linalg.norm(err[3:]) < 1e-3:
                break

            mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self._site)
            jac = np.vstack([self._jacp[:, self._dofs], self._jacr[:, self._dofs]])
            jjt = jac @ jac.T + self.damping**2 * np.eye(6)
            dq = jac.T @ np.linalg.solve(jjt, err)
            # Use the redundant 7th degree of freedom to stay close to the home posture.
            null = np.eye(7) - np.linalg.pinv(jac) @ jac
            dq += null @ (self.posture_gain * (HOME_ARM_QPOS - q))
            q = np.clip(q + dq, self._lo, self._hi)
        return q

    def forward(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Fingertip position (3,) and rotation matrix (3, 3) for joint positions `q`."""
        self.data.qpos[self._qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        site = self.data.site(self._site)
        return site.xpos.copy(), site.xmat.reshape(3, 3).copy()


def limit_step(q_prev: np.ndarray, q_next: np.ndarray, max_step: float) -> np.ndarray:
    """Cap how far each joint target may move in one control step (rad)."""
    return q_prev + np.clip(q_next - q_prev, -max_step, max_step)


def yaw_of(rotation: np.ndarray) -> float:
    """Inverse of `target_rotation`: the yaw of a downward-pointing gripper."""
    return float(np.arctan2(rotation[1, 1], rotation[0, 1]))


def grasp_yaw(object_yaw: float) -> float:
    """Gripper yaw for a square object: its yaw folded into [-45°, 45°] (90° symmetry)."""
    return float((object_yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4)
