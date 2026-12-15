"""Teleoperation without a screen: fake key presses drive a real session."""

import os
from types import SimpleNamespace

import numpy as np
import pytest

os.environ["SDL_VIDEODRIVER"] = "dummy"  # no window, whatever the desktop sets
pygame = pytest.importorskip("pygame")

from robot_demo_pipeline.cell import Cell, CellConfig  # noqa: E402
from robot_demo_pipeline.recorder import Recorder, read_episodes  # noqa: E402
from robot_demo_pipeline.teleop import SPEED, TeleopSession, command_from_keys  # noqa: E402

KEYS = {k: i for i, k in enumerate(["w", "s", "a", "d", "r", "f", "q", "e", "shift"])}


def test_keys_map_to_camera_relative_motion():
    held = {"w", "d", "r"}
    velocity, yaw_rate = command_from_keys(lambda k: k in {KEYS[h] for h in held}, KEYS)
    np.testing.assert_allclose(velocity, [-SPEED, SPEED, SPEED])
    assert yaw_rate == 0


def test_shift_slows_everything_down():
    fast, _ = command_from_keys(lambda k: k == KEYS["s"], KEYS)
    slow, _ = command_from_keys(lambda k: k in (KEYS["s"], KEYS["shift"]), KEYS)
    assert 0 < slow[0] < fast[0]


def test_session_records_and_saves_an_episode(tmp_path):
    script = {i: [pygame.K_w] for i in range(10)}  # tick -> keys held
    tick = [0]

    def events():
        t = tick[0]
        tick[0] += 1
        if t == 5:
            return [SimpleNamespace(type=pygame.KEYDOWN, key=pygame.K_SPACE)]
        if t == 12:
            return [SimpleNamespace(type=pygame.KEYDOWN, key=pygame.K_RETURN)]
        if t == 13:
            return [SimpleNamespace(type=pygame.KEYDOWN, key=pygame.K_ESCAPE)]
        return []

    def pressed(key):
        return key in script.get(tick[0] - 1, [])

    small = CellConfig(image_height=48, image_width=64)
    with Cell(small) as cell, Recorder(tmp_path / "ds", "local/test", cell) as recorder:
        session = TeleopSession(cell, recorder, pressed=pressed, events=events, realtime=False)
        assert session.run() == 1

    (episode,) = read_episodes(tmp_path / "ds")
    assert episode["source"] == "teleop"
    assert episode["num_frames"] == 12  # recording starts with the first key press


def _session(root, wait_ticks, held_ticks=15):
    """A teleop session where the operator waits `wait_ticks` before holding W."""
    tick = [0]

    def events():
        t = tick[0]
        tick[0] += 1
        if t == wait_ticks + held_ticks + 2:
            return [SimpleNamespace(type=pygame.KEYDOWN, key=pygame.K_RETURN)]
        if t == wait_ticks + held_ticks + 3:
            return [SimpleNamespace(type=pygame.KEYDOWN, key=pygame.K_ESCAPE)]
        return []

    def pressed(key):
        return key == pygame.K_w and wait_ticks <= tick[0] - 1 < wait_ticks + held_ticks

    small = CellConfig(image_height=48, image_width=64)
    with Cell(small) as cell, Recorder(root, "local/test", cell) as recorder:
        TeleopSession(cell, recorder, pressed=pressed, events=events, realtime=False).run()


def test_waiting_before_the_first_key_does_not_break_replay(tmp_path):
    from robot_demo_pipeline.episodes import load_frames
    from robot_demo_pipeline.replay import replay_episode

    _session(tmp_path / "ds", wait_ticks=30)
    (episode,) = read_episodes(tmp_path / "ds")
    rows = load_frames(tmp_path / "ds", columns=("observation.state", "action"))
    with Cell(CellConfig(image_height=48, image_width=64)) as cell:
        replayed, _ = replay_episode(cell, episode["seed"], np.stack(rows["action"].to_numpy()))
    assert np.abs(replayed - np.stack(rows["observation.state"].to_numpy())).max() < 1e-4


def test_replay_recovers_a_wait_in_a_running_simulation():
    """Teleop data recorded before the simulation paused for the first key press."""
    from robot_demo_pipeline.control import IKController
    from robot_demo_pipeline.replay import _idle_steps, find_preroll, replay_episode

    with Cell(CellConfig(image_height=48, image_width=64)) as cell:
        ik = IKController(cell.model)
        cell.reset(5)
        idle = _idle_steps(cell, ik)
        states = [next(idle) for _ in range(12)]  # the simulation ran 11 steps unrecorded
        n = find_preroll(cell, ik, 5, states[-1].astype(np.float32))
        assert n is not None
        actions = np.tile(np.r_[cell.layout.arm_start, 0.0].astype(np.float32), (5, 1))
        replayed, _ = replay_episode(cell, 5, actions, preroll=n, ik=ik)
        assert np.abs(replayed[0] - states[-1]).max() < 1e-5
