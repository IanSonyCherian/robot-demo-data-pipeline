"""End-to-end: scripted expert -> LeRobot dataset -> load -> exact replay."""

import numpy as np
import pytest

from robot_demo_pipeline.cell import CAMERAS, Cell, CellConfig
from robot_demo_pipeline.collect import scripted_episode
from robot_demo_pipeline.control import IKController
from robot_demo_pipeline.episodes import load_frames
from robot_demo_pipeline.expert import ScriptedExpert
from robot_demo_pipeline.recorder import Recorder, read_episodes
from robot_demo_pipeline.replay import replay_episode

SMALL = CellConfig(image_height=48, image_width=64)  # small frames keep the test fast


@pytest.fixture(scope="module")
def cell():
    with Cell(SMALL) as c:
        yield c


def test_scripted_expert_mostly_succeeds(cell):
    real_render = cell.render
    cell.render = lambda camera: np.zeros((1, 1, 3), np.uint8)  # physics only
    try:
        ik, expert = IKController(cell.model), ScriptedExpert()
        outcomes = [scripted_episode(cell, ik, expert, seed) for seed in range(10)]
    finally:
        cell.render = real_render
    assert sum(outcomes) >= 9


def test_record_load_and_replay(cell, tmp_path):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = tmp_path / "ds"
    ik, expert = IKController(cell.model), ScriptedExpert()
    with Recorder(root, "local/test", cell) as recorder:
        for seed in (3, 4):
            success = scripted_episode(cell, ik, expert, seed, on_frame=recorder.add)
            recorder.save(seed, "scripted", success, cell.layout.to_dict())

    episodes = read_episodes(root)
    assert [e["seed"] for e in episodes] == [3, 4]

    dataset = LeRobotDataset("local/test", root=root)
    assert dataset.meta.total_episodes == 2
    assert len(dataset) == sum(e["num_frames"] for e in episodes)
    item = dataset[0]
    for cam in CAMERAS:
        assert item[f"observation.images.{cam}"].shape == (3, SMALL.image_height, SMALL.image_width)
    assert item["observation.state"].shape == (8,)
    assert item["action"].shape == (8,)

    frames = load_frames(root)
    for ep in episodes:
        rows = frames[frames.episode_index == ep["episode_index"]]
        actions = np.stack(rows["action"].to_numpy())
        recorded = np.stack(rows["observation.state"].to_numpy())
        replayed, success = replay_episode(cell, ep["seed"], actions)
        assert np.abs(replayed - recorded).max() < 1e-4
        assert success == ep["success"]
