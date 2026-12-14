import numpy as np
import pytest

from robot_demo_pipeline.cell import HOME_ARM_QPOS, Cell
from robot_demo_pipeline.control import (
    EETarget,
    IKController,
    grasp_yaw,
    limit_step,
    target_rotation,
    yaw_of,
)


@pytest.fixture(scope="module")
def ik():
    with Cell() as cell:
        yield IKController(cell.model)


def test_ik_reaches_random_targets(ik):
    rng = np.random.default_rng(0)
    for _ in range(50):
        target = EETarget(
            pos=rng.uniform([0.35, -0.35, 0.01], [0.65, 0.3, 0.3]), yaw=rng.uniform(-1.4, 1.4)
        )
        q = ik.solve(ik.solve(HOME_ARM_QPOS, target), target)
        pos, rot = ik.forward(q)
        assert np.linalg.norm(pos - target.pos) < 1e-3
        assert np.allclose(rot, target_rotation(target.yaw), atol=1e-3)


def test_targets_are_clipped_to_the_workspace(ik):
    q = ik.solve(HOME_ARM_QPOS, EETarget(pos=np.array([0.5, 0.0, -0.2])))
    pos, _ = ik.forward(q)
    assert pos[2] > 0.0, "the gripper must never be sent into the table"


def test_yaw_round_trip():
    for yaw in np.linspace(-1.5, 1.5, 7):
        assert yaw_of(target_rotation(yaw)) == pytest.approx(yaw)


def test_grasp_yaw_uses_the_cube_symmetry():
    assert grasp_yaw(0.1) == pytest.approx(0.1)
    assert grasp_yaw(0.1 + np.pi / 2) == pytest.approx(0.1)
    assert grasp_yaw(np.pi) == pytest.approx(0.0)
    assert all(abs(grasp_yaw(y)) <= np.pi / 4 + 1e-9 for y in np.linspace(-4, 4, 50))


def test_limit_step_caps_each_joint():
    q = limit_step(np.zeros(7), np.array([1, -1, 0.01, 0, 0, 0, 0.5]), 0.05)
    np.testing.assert_allclose(q, [0.05, -0.05, 0.01, 0, 0, 0, 0.05])
