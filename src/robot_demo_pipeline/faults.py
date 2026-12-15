"""Corrupt a clean episode on purpose, to prove the quality gate catches each fault.

Every injector returns a modified copy and leaves the original untouched. Faults are
placed where the arm is moving fastest, because that is where they hurt training most
and where some of them (a lagging or frozen camera) are hardest to hide.
"""

from __future__ import annotations

import copy
from collections.abc import Callable

import numpy as np

from .episodes import Episode

Injector = Callable[[Episode], Episode]


def _busiest_frame(ep: Episode, travel: bool = False) -> int:
    """Index in the middle of the fastest arm motion (or fastest gripper travel)."""
    if travel:
        pos = ep.vectors["observation.tcp_pose"][:, :3]
        speed = np.r_[0.0, np.linalg.norm(np.diff(pos, axis=0), axis=1)]
    else:
        speed = np.abs(ep.vectors["observation.joint_vel"]).max(axis=1)
    smooth = np.convolve(speed, np.ones(9) / 9, mode="same")
    margin = min(20, ep.num_frames // 4)
    return int(margin + np.argmax(smooth[margin:-margin]))


def failed_task(ep: Episode) -> Episode:
    """The robot did not finish: the cube never reached the bin."""
    out = copy.deepcopy(ep)
    out.meta["success"] = False
    return out


def timestamp_offset(ep: Episode, seconds: float = 0.1) -> Episode:
    """The front camera's clock runs 100 ms ahead of the joint-state clock."""
    out = copy.deepcopy(ep)
    column = out.names["observation.sensor_time"].index("front")
    out.vectors["observation.sensor_time"][:, column] += seconds
    return out


def camera_lag(ep: Episode, frames: int = 4) -> Episode:
    """The wrist images arrive 4 frames late, but are stamped as if on time."""
    out = copy.deepcopy(ep)
    images = out.images["wrist"]
    images[frames:] = ep.images["wrist"][:-frames]
    images[:frames] = ep.images["wrist"][0]
    return out


def dropped_frames(ep: Episode, count: int = 6) -> Episode:
    """Six consecutive frames are lost from every stream."""
    k = _busiest_frame(ep)
    keep = np.r_[0:k, k + count : ep.num_frames]
    out = copy.deepcopy(ep)
    out.vectors = {key: value[keep] for key, value in out.vectors.items()}
    out.images = {cam: frames[keep] for cam, frames in out.images.items()}
    return out


def idle_stretch(ep: Episode, seconds: float = 4.0) -> Episode:
    """The operator stops for 4 s mid-task: everything holds still, time keeps running."""
    k, n = _busiest_frame(ep), int(seconds * ep.fps)
    out = copy.deepcopy(ep)

    def hold(array: np.ndarray) -> np.ndarray:
        return np.concatenate(
            [array[: k + 1], np.repeat(array[k : k + 1], n, axis=0), array[k + 1 :]]
        )

    out.vectors = {key: hold(value) for key, value in out.vectors.items()}
    out.vectors["observation.joint_vel"][k + 1 : k + 1 + n] = 0.0
    # Time keeps running through the pause and after it.
    times = out.vectors["observation.sensor_time"]
    times[k + 1 :] = times[k] + np.arange(1, len(times) - k)[:, None] / ep.fps
    out.images = {cam: hold(frames) for cam, frames in out.images.items()}
    return out


def action_spike(ep: Episode, size: float = 0.4) -> Episode:
    """One joint target jumps by 0.4 rad for a single step (a glitch in the input device)."""
    out = copy.deepcopy(ep)
    out.vectors["action"][_busiest_frame(ep), 1] += size
    return out


def gripper_flicker(ep: Episode, toggles: int = 6) -> Episode:
    """The gripper command flips open/closed every frame for a moment."""
    out = copy.deepcopy(ep)
    k = _busiest_frame(ep)
    command = out.vectors["action"][k : k + toggles, 7]
    command[:] = (np.arange(len(command)) + (command[0] < 0.5)) % 2
    return out


def frozen_camera(ep: Episode, seconds: float = 1.0) -> Episode:
    """The front camera repeats the same image for 1 s while the gripper travels."""
    out = copy.deepcopy(ep)
    k, n = _busiest_frame(ep, travel=True), int(seconds * ep.fps)
    out.images["front"][k : k + n] = ep.images["front"][k]
    return out


def black_frames(ep: Episode, count: int = 5) -> Episode:
    """Five black frames from the wrist camera (a loose cable)."""
    out = copy.deepcopy(ep)
    k = _busiest_frame(ep)
    out.images["wrist"][k : k + count] = 0
    return out


def non_finite(ep: Episode) -> Episode:
    """One joint velocity reading is NaN."""
    out = copy.deepcopy(ep)
    out.vectors["observation.joint_vel"][_busiest_frame(ep), 2] = np.nan
    return out


# fault name -> (injector, the check that must catch it)
FAULTS: dict[str, tuple[Injector, str]] = {
    "failed task": (failed_task, "outcome"),
    "camera clock offset (100 ms)": (timestamp_offset, "camera_sync"),
    "camera lag, correct timestamps (4 frames)": (camera_lag, "motion_lag"),
    "dropped frames (6)": (dropped_frames, "frame_gaps"),
    "idle stretch (4 s)": (idle_stretch, "idle"),
    "action spike (0.4 rad)": (action_spike, "action_jumps"),
    "gripper flicker": (gripper_flicker, "gripper_flicker"),
    "frozen camera (1 s)": (frozen_camera, "frozen_camera"),
    "black frames (5)": (black_frames, "dark_frames"),
    "NaN in joint velocity": (non_finite, "non_finite"),
}
