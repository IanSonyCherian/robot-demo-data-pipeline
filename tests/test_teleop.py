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
