"""Diversity metrics behave as defined, and the analysis runs end to end."""

import numpy as np
import pytest

from robot_demo_pipeline.cell import TARGET, Cell, CellConfig
from robot_demo_pipeline.collect import scripted_episode
from robot_demo_pipeline.control import IKController
from robot_demo_pipeline.diversity import (
    ALL_SITUATIONS,
    analyse,
    embed_episode,
    load_encoder,
    near_duplicates,
    similarity,
    situation,
    suggest_seeds,
    vendi_score,
)
from robot_demo_pipeline.episodes import load_episode
from robot_demo_pipeline.expert import ScriptedExpert
from robot_demo_pipeline.recorder import Recorder

SMALL = CellConfig(image_height=48, image_width=64)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def test_vendi_counts_distinct_items():
    rng = np.random.default_rng(0)
    distinct = unit(rng.normal(size=(10, 256)))  # random directions: nearly orthogonal
    assert vendi_score(similarity(distinct)) == pytest.approx(10, abs=0.1)
    copies = np.repeat(distinct[:1], 10, axis=0)
    assert vendi_score(similarity(copies)) == pytest.approx(1, abs=1e-6)
    doubled = np.concatenate([distinct, distinct])
    assert vendi_score(similarity(doubled)) == pytest.approx(10, abs=0.1)


def test_near_duplicates_are_found():
    rng = np.random.default_rng(1)
    x = unit(rng.normal(size=(5, 64)))
    x = np.concatenate([x, unit(x[2:3] + 1e-4)])  # episode 5 nearly repeats episode 2
    assert [(a, b) for a, b, _ in near_duplicates(similarity(x))] == [(2, 5)]


def test_situations_cover_the_spawn_area_and_fold_the_grasp_angle():
    cfg = CellConfig()
    corner = {"object_xy_yaw": {TARGET: (cfg.spawn_x[0], cfg.spawn_y[0], 0.0)}}
    far = {"object_xy_yaw": {TARGET: (cfg.spawn_x[1], cfg.spawn_y[1], 0.0)}}
    assert situation(corner, cfg).x == 0 and situation(far, cfg).y == 3
    turned = {"object_xy_yaw": {TARGET: (cfg.spawn_x[0], cfg.spawn_y[0], np.pi / 2)}}
    assert situation(turned, cfg) == situation(corner, cfg)  # a cube turned 90° is the same
    assert len(ALL_SITUATIONS) == 48


def test_planned_layouts_match_what_reset_produces():
    with Cell(SMALL) as cell:
        planned = cell.sample_layout(123)
        cell.reset(123)
        assert cell.layout == planned


def test_suggested_seeds_fill_uncovered_situations():
    with Cell(SMALL) as cell:
        covered = {situation(cell.sample_layout(s), cell.config) for s in range(20)}
        suggestions = suggest_seeds(cell, covered, first_seed=20, count=5)
        found = [situation(layout, cell.config) for _, layout in suggestions]
    assert len(suggestions) == 5
    assert not covered & set(found)
    assert len(set(found)) == 5


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("diversity") / "ds"
    with Cell(SMALL) as cell, Recorder(root, "local/test", cell) as recorder:
        ik, expert = IKController(cell.model), ScriptedExpert()
        for seed in (1, 2, 3):
            success = scripted_episode(cell, ik, expert, seed, on_frame=recorder.add)
            recorder.save(seed, "scripted", success, cell.layout.to_dict())
    return root


def test_episode_embedding_is_a_deterministic_unit_vector(dataset):
    model = load_encoder(pretrained=False)
    ep = load_episode(dataset, 0)
    a, b = embed_episode(model, ep), embed_episode(model, ep)
    assert a.shape == (1024,)
    assert np.linalg.norm(a) == pytest.approx(1.0, abs=1e-5)
    np.testing.assert_allclose(a, b, atol=1e-6)


def test_analysis_and_figure(dataset, tmp_path):
    from robot_demo_pipeline.diversity_plot import plot

    report = analyse(dataset, include_rejected=True, suggest=3, pretrained=False)
    data = report.pop("_plot")
    assert report["episodes"] == 3
    assert 1.0 <= report["vendi"] <= 3.0
    assert report["situations_covered"] <= 3
    assert len(report["suggested_seeds"]) == 3
    assert min(report["suggested_seeds"]) > 3  # never a seed that is already recorded
    out = tmp_path / "diversity.png"
    plot(report, data, out)
    assert out.stat().st_size > 20_000
