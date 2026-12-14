"""A scripted demonstrator with human-like variation.

It reads the true object and bin positions from the simulator (privileged
information a policy never gets) and follows the waypoints a person would:
hover over the cube, descend, grasp, lift, carry, release over the bin, retreat.

To look less robotic it samples a speed per episode and adds noise to each waypoint
and to every step, so some demos are slower, some wobble, and a few fail. That
spread is useful later: the quality gate and the diversity score need imperfect data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cell import TARGET, Cell
from .control import EETarget, grasp_yaw


@dataclass(frozen=True)
class ExpertConfig:
    speed: tuple[float, float] = (0.15, 0.30)  # m/s, sampled once per episode
    yaw_speed: float = 1.5  # rad/s
    waypoint_noise: float = 0.004  # m, added to every waypoint
    step_noise: float = 0.0015  # m, added to every command
    hover_height: float = 0.15
    grasp_height: float = 0.015  # fingertip centre height when closing on the cube
    carry_height: float = 0.20
    release_height: float = 0.14
    close_time: float = 0.6  # s
    open_time: float = 0.5  # s
    reach_tolerance: float = 0.004  # m


@dataclass
class _Waypoint:
    pos: np.ndarray
    yaw: float
    gripper: float
    hold: float = 0.0  # seconds to wait once reached


class ScriptedExpert:
    """Call `reset` after `Cell.reset`, then `act` once per control step until `done`."""

    def __init__(self, config: ExpertConfig | None = None):
        self.config = config or ExpertConfig()
        self.done = True

    def reset(self, cell: Cell, start: EETarget, seed: int) -> None:
        c = self.config
        self._rng = np.random.default_rng(seed + 1_000_003)  # independent of the layout RNG
        self._dt = 1.0 / cell.config.control_hz
        self._speed = self._rng.uniform(*c.speed)
        self._cmd = EETarget(pos=start.pos.copy(), yaw=start.yaw, gripper=0.0)

        cube = cell.object_pos(TARGET)
        yaw = grasp_yaw(cell.layout.object_xy_yaw[TARGET][2])
        bin_xy = cell.data.body("bin").xpos[:2]

        def noisy(x: float, y: float, z: float) -> np.ndarray:
            return np.array([x, y, z]) + self._rng.normal(0.0, c.waypoint_noise, 3)

        # The gripper keeps its grasp yaw all the way: turning while carrying makes the cube slip.
        self._plan = [
            _Waypoint(noisy(*cube[:2], c.hover_height), yaw, 0.0),
            _Waypoint(noisy(*cube[:2], c.grasp_height), yaw, 0.0),
            _Waypoint(noisy(*cube[:2], c.grasp_height), yaw, 1.0, hold=c.close_time),
            _Waypoint(noisy(*cube[:2], c.carry_height), yaw, 1.0),
            _Waypoint(noisy(*bin_xy, c.carry_height), yaw, 1.0),
            _Waypoint(noisy(*bin_xy, c.release_height), yaw, 1.0),
            _Waypoint(noisy(*bin_xy, c.release_height), yaw, 0.0, hold=c.open_time),
            _Waypoint(noisy(*bin_xy, c.carry_height), yaw, 0.0),
        ]
        self._plan[1].pos[2] = max(self._plan[1].pos[2], 0.008)  # never aim into the table
        self._plan[2].pos = self._plan[1].pos.copy()
        self._held = 0.0
        self.done = False

    def act(self) -> EETarget:
        """The next fingertip command."""
        if self.done:
            return self._cmd
        c, wp, cmd = self.config, self._plan[0], self._cmd

        # Move position and yaw towards the waypoint at the episode's speed.
        delta = wp.pos - cmd.pos
        dist = np.linalg.norm(delta)
        step = self._speed * self._dt
        cmd.pos = wp.pos.copy() if dist <= step else cmd.pos + delta / dist * step
        dyaw = wp.yaw - cmd.yaw
        cmd.yaw += float(np.clip(dyaw, -c.yaw_speed * self._dt, c.yaw_speed * self._dt))
        cmd.gripper = wp.gripper

        if dist <= c.reach_tolerance and abs(dyaw) < 0.02:
            self._held += self._dt
            if self._held >= wp.hold:
                self._plan.pop(0)
                self._held = 0.0
                self.done = not self._plan

        noise = self._rng.normal(0.0, c.step_noise, 3)
        return EETarget(pos=cmd.pos + noise, yaw=cmd.yaw, gripper=cmd.gripper)
