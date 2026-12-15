"""The quality gate accepts clean demos and catches every injected fault."""

import copy

import numpy as np
import pytest

from robot_demo_pipeline.cell import Cell, CellConfig
from robot_demo_pipeline.collect import scripted_episode
from robot_demo_pipeline.control import IKController
from robot_demo_pipeline.episodes import load_episode
from robot_demo_pipeline.expert import ScriptedExpert
from robot_demo_pipeline.faults import FAULTS
from robot_demo_pipeline.gate import accepted_episodes, run_gate
from robot_demo_pipeline.quality import evaluate
from robot_demo_pipeline.recorder import Recorder

HALF = CellConfig(image_height=120, image_width=160)  # image checks need some resolution
SEEDS = (20, 21, 22)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("quality") / "ds"
    with Cell(HALF) as cell, Recorder(root, "local/test", cell) as recorder:
        ik, expert = IKController(cell.model), ScriptedExpert()
        for seed in SEEDS:
            success = scripted_episode(cell, ik, expert, seed, on_frame=recorder.add)
            assert success, "these seeds are known to succeed"
            recorder.save(seed, "scripted", success, cell.layout.to_dict())
    return root


@pytest.fixture(scope="module")
def clean(dataset):
    return [load_episode(dataset, i) for i in range(len(SEEDS))]


def test_clean_episodes_are_accepted(clean):
    for ep in clean:
        verdict = evaluate(ep)
        assert verdict.accepted, [(c.name, c.detail) for c in verdict.failed]


@pytest.mark.parametrize("fault", list(FAULTS))
def test_injected_fault_is_caught(clean, fault):
    inject, expected_check = FAULTS[fault]
    for ep in clean:
        verdict = evaluate(inject(ep))
        assert not verdict.accepted
        assert expected_check in {c.name for c in verdict.failed}


def test_injection_leaves_the_original_untouched(clean):
    ep = clean[0]
    before = ep.vectors["action"].copy(), ep.images["front"].copy()
    for inject, _ in FAULTS.values():
        inject(ep)
    assert (ep.vectors["action"] == before[0]).all()
    assert (ep.images["front"] == before[1]).all()


# Regression tests for false alarms first seen on human teleoperation data.


def test_deliberate_regrasps_are_not_flicker(clean):
    ep = copy.deepcopy(clean[0])
    command = ep.vectors["action"][:, 7]
    command[:] = 0.0
    for start in range(10, len(command) - 20, ep.fps):  # close/open once per second
        command[start : start + ep.fps // 2] = 1.0
    verdict = evaluate(ep)
    assert "gripper_flicker" not in {c.name for c in verdict.failed}


def test_turning_in_place_does_not_look_like_a_frozen_front_camera(clean):
    ep = copy.deepcopy(clean[0])
    k, n = 30, 2 * ep.fps  # 2 s of turning on the spot: position fixed, picture fixed
    pose = ep.vectors["observation.tcp_pose"]
    pose[k : k + n, :3] = pose[k, :3]
    ep.images["front"][k : k + n] = ep.images["front"][k]
    verdict = evaluate(ep)
    assert "frozen_camera" not in {c.name for c in verdict.failed}


def test_frozen_camera_needs_the_gripper_to_move(clean):
    ep = copy.deepcopy(clean[0])
    k, n = 30, ep.fps
    ep.images["front"][k : k + n] = ep.images["front"][k]
    pose = ep.vectors["observation.tcp_pose"]
    moved = np.linalg.norm(np.diff(pose[k : k + n, :3], axis=0), axis=1).sum()
    failed = {c.name for c in evaluate(ep).failed}
    assert ("frozen_camera" in failed) == (moved > 0.02)


def test_gate_writes_verdicts(dataset):
    records = run_gate(dataset)
    assert len(records) == len(SEEDS)
    assert accepted_episodes(dataset) == list(range(len(SEEDS)))
