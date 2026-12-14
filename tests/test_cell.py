import mujoco
import numpy as np
import pytest

from robot_demo_pipeline.cell import CAMERAS, OBJECTS, TARGET, Cell, CellConfig


@pytest.fixture(scope="module")
def cell():
    with Cell() as c:
        yield c


def test_same_seed_gives_identical_episode(cell):
    first = cell.reset(7)
    layout = cell.layout
    second = cell.reset(7)
    assert cell.layout == layout
    for cam in CAMERAS:
        np.testing.assert_array_equal(first[cam], second[cam])


def test_different_seeds_give_different_layouts(cell):
    layouts = []
    for seed in range(5):
        cell.reset(seed)
        layouts.append(cell.layout.object_xy_yaw[TARGET])
    assert len(set(layouts)) == 5


def test_objects_rest_on_table_and_keep_their_distance(cell):
    gap = CellConfig().min_object_gap
    for seed in range(10):
        cell.reset(seed)
        positions = {name: cell.object_pos(name) for name in OBJECTS}
        for pos in positions.values():
            assert 0.0 < pos[2] < 0.05, "object fell through or was launched"
        xy = np.array([p[:2] for p in positions.values()])
        dists = [np.linalg.norm(a - b) for i, a in enumerate(xy) for b in xy[i + 1 :]]
        assert min(dists) > gap - 0.01


def test_observation_contents(cell):
    obs = cell.reset(0)
    cfg = cell.config
    for cam in CAMERAS:
        assert obs[cam].shape == (cfg.image_height, cfg.image_width, 3)
        assert obs[cam].dtype == np.uint8
    assert obs["joint_pos"].shape == obs["joint_vel"].shape == (7,)
    assert obs["finger_force"].shape == (2,)
    assert obs["tcp_pos"].shape == (3,) and obs["tcp_quat"].shape == (4,)
    assert obs["gripper_width"][0] == pytest.approx(0.08, abs=1e-3)
    assert obs["time"][0] == 0.0


def test_arm_tracks_joint_targets(cell):
    cell.reset(0)
    target = np.array(cell.layout.arm_start) + np.array([0.2, -0.1, 0.1, 0.1, 0.0, -0.1, 0.2])
    for _ in range(40):
        obs = cell.step(np.r_[target, 0.0])
    np.testing.assert_allclose(obs["joint_pos"], target, atol=0.02)


def test_gripper_closes_on_command(cell):
    cell.reset(0)
    for _ in range(20):
        obs = cell.step(np.r_[cell.layout.arm_start, 1.0])
    assert obs["gripper_width"][0] < 0.01


def test_success_only_when_cube_is_in_bin(cell):
    cell.reset(0)
    assert not cell.is_success()

    adr = cell.model.jnt_qposadr[cell.model.joint(f"{TARGET}_joint").id]
    bin_xy = cell.data.body("bin").xpos[:2]
    cell.data.qpos[adr : adr + 7] = [*bin_xy, 0.05, 1, 0, 0, 0]
    cell.data.qvel[:] = 0
    for _ in range(300):
        mujoco.mj_step(cell.model, cell.data)
    assert cell.is_success()


def test_rejects_wrong_action_shape(cell):
    cell.reset(0)
    with pytest.raises(ValueError):
        cell.step(np.zeros(7))
