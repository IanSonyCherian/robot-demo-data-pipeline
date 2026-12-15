"""The quality gate: automatic checks that decide whether an episode is fit for training.

Each check looks for one way a demo goes bad on a real cell. All thresholds live in
`GateConfig`. An episode is accepted only if every check passes.

| Check            | Catches                                                        |
| ---------------- | -------------------------------------------------------------- |
| outcome          | the task was not completed                                     |
| duration         | episodes too short to contain a demonstration                  |
| non_finite       | NaN / inf values in any recorded vector                        |
| camera_sync      | camera timestamps that disagree with the joint-state timestamps |
| frame_gaps       | dropped or duplicated frames (irregular state timestamps)      |
| motion_lag       | a camera lagging the robot even though its timestamps look fine |
| idle             | long stretches where nothing moves and no command changes      |
| action_jumps     | joint targets that jump further than the controller allows     |
| gripper_flicker  | the gripper command toggling back and forth within 0.25 s      |
| frozen_camera    | a picture that stays the same while the gripper moves 2+ cm    |
| dark_frames      | black or nearly black camera frames                            |

`motion_lag` is the subtle one: timestamps can be wrong in the same way as the data
they describe. It compares how much each camera image changes from frame to frame with
how much the arm moved, and finds the time shift that lines them up best. On a healthy
recording that shift is zero.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .cell import CAMERAS
from .control import MAX_JOINT_STEP
from .episodes import Episode


@dataclass(frozen=True)
class GateConfig:
    min_duration_s: float = 1.0
    max_sync_error_frames: float = 0.5  # camera vs state timestamp, in frame periods
    frame_period_tolerance: float = 0.5  # state intervals must be within (1 ± this) periods
    max_motion_lag_frames: int = 1
    motion_lag_search_frames: int = 10
    min_motion_correlation: float = 0.25  # below this the lag estimate is not trusted
    min_lag_gain: float = 0.1  # a lag must fit this much better than no lag to count
    idle_joint_speed: float = 0.02  # rad/s
    idle_action_change: float = 1e-3  # rad per step
    max_idle_s: float = 3.0
    max_action_step: float = 1.5 * MAX_JOINT_STEP  # rad per control step
    min_gripper_toggle_interval_s: float = 0.25
    frozen_image_change: float = 0.1  # grey levels per pixel; a stuck camera after video coding
    min_frozen_s: float = 0.5  # unchanged pictures this long are suspicious...
    frozen_travel_m: float = 0.02  # ...if the gripper travelled this far meanwhile
    frozen_turn_rad: float = 0.2  # ...or turned this much (wrist camera only)
    min_brightness: float = 10.0  # mean grey level, 0-255


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str
    skipped: bool = False


@dataclass
class Verdict:
    episode_index: int
    accepted: bool
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def failed(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.passed]

    def to_dict(self) -> dict:
        return {
            "episode_index": self.episode_index,
            "accepted": self.accepted,
            "failed_checks": [c.name for c in self.failed],
            "details": {c.name: c.detail for c in self.checks},
        }


def evaluate(ep: Episode, config: GateConfig | None = None) -> Verdict:
    """Run every check on one episode. Image checks are skipped if images aren't loaded."""
    cfg = config or GateConfig()
    checks = [check(ep, cfg) for check in _VECTOR_CHECKS]
    for check in _IMAGE_CHECKS:
        if ep.images:
            checks.append(check(ep, cfg))
        else:
            checks.append(CheckResult(check.__name__.removeprefix("_check_"), True, "", True))
    return Verdict(ep.index, all(c.passed for c in checks), checks)


# ---------------------------------------------------------------- vector checks


def _check_outcome(ep: Episode, cfg: GateConfig) -> CheckResult:
    ok = bool(ep.meta["success"])
    return CheckResult("outcome", ok, "task completed" if ok else "task not completed")


def _check_duration(ep: Episode, cfg: GateConfig) -> CheckResult:
    seconds = ep.num_frames / ep.fps
    return CheckResult("duration", seconds >= cfg.min_duration_s, f"{seconds:.1f} s")


def _check_non_finite(ep: Episode, cfg: GateConfig) -> CheckResult:
    bad = {k: int((~np.isfinite(v)).sum()) for k, v in ep.vectors.items()}
    bad = {k: n for k, n in bad.items() if n}
    return CheckResult("non_finite", not bad, ", ".join(f"{k}: {n}" for k, n in bad.items()))


def _check_camera_sync(ep: Episode, cfg: GateConfig) -> CheckResult:
    state_t = ep.stream_time("state")
    worst = max(np.abs(ep.stream_time(cam) - state_t).max() for cam in CAMERAS)
    limit = cfg.max_sync_error_frames / ep.fps
    return CheckResult("camera_sync", worst <= limit, f"max offset {worst * 1000:.0f} ms")


def _check_frame_gaps(ep: Episode, cfg: GateConfig) -> CheckResult:
    dt = np.diff(ep.stream_time("state")) * ep.fps  # in frame periods
    bad = np.abs(dt - 1.0) > cfg.frame_period_tolerance
    detail = f"{int(bad.sum())} irregular intervals"
    if bad.any():
        detail += f", largest {dt.max():.1f} frame periods"
    return CheckResult("frame_gaps", not bad.any(), detail)


def _check_idle(ep: Episode, cfg: GateConfig) -> CheckResult:
    still = np.abs(ep.vectors["observation.joint_vel"]).max(axis=1) < cfg.idle_joint_speed
    action_change = np.abs(np.diff(ep.vectors["action"], axis=0, prepend=np.nan)).max(axis=1)
    no_command = ~(action_change > cfg.idle_action_change)  # the first frame counts as idle
    seconds = _longest_run(still & no_command) / ep.fps
    return CheckResult("idle", seconds <= cfg.max_idle_s, f"longest idle stretch {seconds:.1f} s")


def _check_action_jumps(ep: Episode, cfg: GateConfig) -> CheckResult:
    step = np.abs(np.diff(ep.vectors["action"][:, :7], axis=0))
    worst = float(step.max()) if len(step) else 0.0
    return CheckResult(
        "action_jumps", worst <= cfg.max_action_step, f"largest joint-target step {worst:.3f} rad"
    )


def _check_gripper_flicker(ep: Episode, cfg: GateConfig) -> CheckResult:
    closed = ep.vectors["action"][:, 7] > 0.5
    toggles = np.flatnonzero(np.diff(closed.astype(int)))
    gaps = np.diff(toggles) / ep.fps
    shortest = float(gaps.min()) if len(gaps) else np.inf
    # Many toggles far apart are deliberate re-grasps (useful recovery data); only rapid
    # back-and-forth is a fault.
    ok = shortest >= cfg.min_gripper_toggle_interval_s
    detail = f"{len(toggles)} toggles"
    if len(gaps):
        detail += f", shortest gap {shortest:.2f} s"
    return CheckResult("gripper_flicker", ok, detail)


# ----------------------------------------------------------------- image checks


def _check_motion_lag(ep: Episode, cfg: GateConfig) -> CheckResult:
    # What moves each picture: the front camera sees the gripper travel across the scene;
    # the wrist camera rides on the arm, so every joint (including wrist rotation) moves it.
    reference = {
        "front": np.linalg.norm(np.diff(ep.vectors["observation.tcp_pose"][:, :3], axis=0), axis=1),
        "wrist": np.linalg.norm(np.diff(ep.vectors["observation.state"][:, :7], axis=0), axis=1),
    }
    parts, ok = [], True
    for cam in CAMERAS:
        lag, peak, at_zero = _best_lag(
            _image_change(ep.images[cam]), reference[cam], cfg.motion_lag_search_frames
        )
        if peak < cfg.min_motion_correlation:
            parts.append(f"{cam}: too little motion to tell")
            continue
        # With weak signals the best shift wanders by a frame or two; only a shift that
        # fits clearly better than no shift at all is evidence of a lagging camera.
        lagging = abs(lag) > cfg.max_motion_lag_frames and peak - at_zero > cfg.min_lag_gain
        ok &= not lagging
        parts.append(f"{cam}: {lag:+d} frames (r={peak:.2f}, r at 0 = {at_zero:.2f})")
    return CheckResult("motion_lag", ok, "; ".join(parts))


def _check_frozen_camera(ep: Episode, cfg: GateConfig) -> CheckResult:
    # A stuck camera repeats the same picture: after video coding the frame-to-frame change
    # is ~0. Such a stretch is only a fault if the camera should have seen something change
    # meanwhile. The front camera sees the gripper travel; the wrist camera also turns with
    # it. Turning in place barely changes the front view, so it does not count there.
    pose = ep.vectors["observation.tcp_pose"]
    travel = np.linalg.norm(np.diff(pose[:, :3], axis=0), axis=1)
    dot = np.clip(np.abs(np.sum(pose[1:, 3:] * pose[:-1, 3:], axis=1)), 0.0, 1.0)
    turn = 2 * np.arccos(dot)
    min_frames = int(round(cfg.min_frozen_s * ep.fps))
    found = []
    for cam in CAMERAS:
        unchanged = _image_change(ep.images[cam]) < cfg.frozen_image_change
        for start, stop in _runs(unchanged):
            if stop - start < min_frames:
                continue
            moved = travel[start:stop].sum()
            turned = turn[start:stop].sum() if cam == "wrist" else 0.0
            if moved > cfg.frozen_travel_m or turned > cfg.frozen_turn_rad:
                found.append(
                    f"{cam}: unchanged for {(stop - start) / ep.fps:.2f} s while the gripper "
                    f"moved {moved * 100:.0f} cm" + (f", turned {turned:.2f} rad" if turned else "")
                )
    return CheckResult("frozen_camera", not found, "; ".join(found) or "none")


def _check_dark_frames(ep: Episode, cfg: GateConfig) -> CheckResult:
    dark = {
        cam: int((ep.images[cam].mean(axis=(1, 2, 3)) < cfg.min_brightness).sum())
        for cam in CAMERAS
    }
    dark = {cam: n for cam, n in dark.items() if n}
    return CheckResult(
        "dark_frames", not dark, ", ".join(f"{c}: {n} frames" for c, n in dark.items()) or "none"
    )


_VECTOR_CHECKS = (
    _check_outcome,
    _check_duration,
    _check_non_finite,
    _check_camera_sync,
    _check_frame_gaps,
    _check_idle,
    _check_action_jumps,
    _check_gripper_flicker,
)
_IMAGE_CHECKS = (_check_motion_lag, _check_frozen_camera, _check_dark_frames)
CHECK_NAMES = tuple(c.__name__.removeprefix("_check_") for c in (*_VECTOR_CHECKS, *_IMAGE_CHECKS))


# -------------------------------------------------------------------- helpers


def _image_change(frames: np.ndarray) -> np.ndarray:
    """Mean grey-level change between consecutive frames, at quarter resolution. (T-1,)"""
    grey = frames[:, ::4, ::4].mean(axis=-1, dtype=np.float32)
    return np.abs(np.diff(grey, axis=0)).mean(axis=(1, 2))


def _best_lag(signal: np.ndarray, reference: np.ndarray, max_lag: int) -> tuple[int, float, float]:
    """Shift (frames) by which `signal` trails `reference`, the correlation there, and at 0."""
    s = (signal - signal.mean()) / (signal.std() + 1e-9)
    r = (reference - reference.mean()) / (reference.std() + 1e-9)
    corr = {}
    for lag in range(-max_lag, max_lag + 1):
        a, b = (s[lag:], r[: len(r) - lag]) if lag >= 0 else (s[:lag], r[-lag:])
        if len(a) > 10:
            corr[lag] = float(np.mean(a * b))
    best = max(corr, key=corr.get)
    return best, corr[best], corr[0]


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, stop) index pairs of the True stretches in `mask`."""
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True))


def _longest_run(mask: np.ndarray) -> int:
    longest = current = 0
    for value in mask:
        current = current + 1 if value else 0
        longest = max(longest, current)
    return longest
