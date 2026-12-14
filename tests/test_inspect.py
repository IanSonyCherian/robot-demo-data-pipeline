"""Reading episodes back, the Rerun recording, and the MCAP export."""

import base64
import io
import json
import shutil
import subprocess

import numpy as np
import pytest
import rerun as rr
from mcap.reader import make_reader
from PIL import Image

from robot_demo_pipeline.cell import CAMERAS, Cell, CellConfig
from robot_demo_pipeline.collect import scripted_episode
from robot_demo_pipeline.control import IKController
from robot_demo_pipeline.episodes import load_episode
from robot_demo_pipeline.expert import ScriptedExpert
from robot_demo_pipeline.export_mcap import TOPICS, export_episode
from robot_demo_pipeline.recorder import Recorder
from robot_demo_pipeline.view import blueprint, log_episode

SMALL = CellConfig(image_height=48, image_width=64)
SEEDS = (11, 12)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("inspect") / "ds"
    with Cell(SMALL) as cell, Recorder(root, "local/test", cell) as recorder:
        ik, expert = IKController(cell.model), ScriptedExpert()
        for seed in SEEDS:
            success = scripted_episode(cell, ik, expert, seed, on_frame=recorder.add)
            recorder.save(seed, "scripted", success, cell.layout.to_dict())
    return root


def test_load_episode_returns_aligned_streams(dataset):
    ep = load_episode(dataset, 1)  # the second episode: its video starts mid-file
    assert ep.meta["seed"] == SEEDS[1]
    for cam in CAMERAS:
        assert ep.images[cam].shape == (ep.num_frames, SMALL.image_height, SMALL.image_width, 3)
    for stream in (*CAMERAS, "state"):
        assert np.all(np.diff(ep.stream_time(stream)) > 0)

    # The first decoded frame is this episode's first frame, not the previous episode's.
    with Cell(SMALL) as cell:
        first = cell.reset(SEEDS[1])
    for cam in CAMERAS:
        error = np.abs(ep.images[cam][0].astype(int) - first[cam].astype(int)).mean()
        assert error < 8, f"{cam}: decoded frame does not match the recorded scene"


def test_rerun_recording_is_valid(dataset, tmp_path):
    path = tmp_path / "episode.rrd"
    rec = rr.RecordingStream("robot_demo_pipeline_test")
    rec.save(path, default_blueprint=blueprint())
    log_episode(load_episode(dataset, 0), rec)
    rec.flush()
    rec.disconnect()
    assert path.stat().st_size > 10_000
    if shutil.which("rerun"):
        subprocess.run(["rerun", "rrd", "verify", str(path)], check=True, capture_output=True)


def test_mcap_export_round_trip(dataset, tmp_path):
    ep = load_episode(dataset, 0)
    path = tmp_path / "episode.mcap"
    counts = export_episode(ep, path)
    assert counts == dict.fromkeys(TOPICS, ep.num_frames)

    with open(path, "rb") as f:
        reader = make_reader(f)
        (metadata,) = list(reader.iter_metadata())
        assert metadata.metadata["seed"] == str(SEEDS[0])
        seen = dict.fromkeys(TOPICS, 0)
        last_time = dict.fromkeys(TOPICS, -1)
        for schema, channel, message in reader.iter_messages():
            assert schema.name == TOPICS[channel.topic]
            assert message.log_time > last_time[channel.topic]
            last_time[channel.topic] = message.log_time
            seen[channel.topic] += 1
            body = json.loads(message.data)
            if channel.topic == "/camera/front" and seen[channel.topic] == 1:
                image = Image.open(io.BytesIO(base64.b64decode(body["data"])))
                assert image.size == (SMALL.image_width, SMALL.image_height)
            if channel.topic == "/joint_states":
                assert len(body["position"]) == len(body["velocity"]) == 7
    assert seen == counts
