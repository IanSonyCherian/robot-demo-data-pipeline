"""The README results block and the Hub dataset card, from synthetic pipeline outputs."""

import json

import pytest

from robot_demo_pipeline import publish
from robot_demo_pipeline.report import END, START, results_markdown, update_readme


@pytest.fixture
def root(tmp_path):
    meta = tmp_path / "ds" / "meta"
    meta.mkdir(parents=True)
    episodes = [
        {
            "episode_index": 0,
            "seed": 0,
            "source": "scripted",
            "success": True,
            "num_frames": 140,
            "duration_s": 7.0,
        },
        {
            "episode_index": 1,
            "seed": 1,
            "source": "scripted",
            "success": False,
            "num_frames": 600,
            "duration_s": 30.0,
        },
        {
            "episode_index": 2,
            "seed": 2,
            "source": "teleop",
            "success": True,
            "num_frames": 640,
            "duration_s": 32.0,
        },
    ]
    (meta / "rdp_episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episodes))
    verdicts = [
        {"episode_index": 0, "accepted": True, "failed_checks": []},
        {"episode_index": 1, "accepted": False, "failed_checks": ["outcome", "idle"]},
        {"episode_index": 2, "accepted": True, "failed_checks": []},
    ]
    (meta / "rdp_quality.jsonl").write_text("".join(json.dumps(v) + "\n" for v in verdicts))
    (meta / "rdp_replay.json").write_text(json.dumps({"episodes": 3, "reproduced": 3}))
    (meta / "rdp_selftest.json").write_text(
        json.dumps({"clean_episodes": 2, "clean_accepted": 2, "detected": 20, "injected": 20})
    )
    (meta / "rdp_diversity.json").write_text(
        json.dumps(
            {
                "episodes": 2,
                "vendi": 1.9,
                "near_duplicates": [],
                "situations_covered": 2,
                "situations_total": 48,
                "to_cover_all": {"targeted_episodes": 46, "random_episodes": 230},
                "by_source": {
                    "scripted": {"episodes": 1, "mean_duration_s": 7.0, "situations_covered": 1},
                    "teleop": {"episodes": 1, "mean_duration_s": 32.0, "situations_covered": 1},
                },
            }
        )
    )
    return tmp_path / "ds"


def test_results_come_from_the_pipeline_files(root):
    block = results_markdown(root)
    assert block.startswith(START) and block.endswith(END)
    for expected in (
        "| Episodes recorded | 3 (2 scripted, 1 teleop), 1,380 frames, 1.1 min at 20 Hz |",
        "| Task success | 2/3 |",
        "| Replay check | 3/3 episodes reproduce exactly |",
        "| Accepted by the quality gate | 2/3 (rejections: `outcome` 1, `idle` 1) |",
        "| Gate self-test | 20/20 injected faults detected, 0 of 2 clean episodes rejected |",
        "| Situations covered | 2/48 |",
        "| Teleop demos (accepted) | 1, 32.0 s on average, 1 situations |",
    ):
        assert expected in block


def test_results_skip_what_has_not_been_run(root):
    (root / "meta" / "rdp_selftest.json").unlink()
    (root / "meta" / "rdp_diversity.json").unlink()
    block = results_markdown(root)
    assert "Gate self-test" not in block and "Vendi" not in block


def test_only_the_marked_block_of_the_readme_changes(root, tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(f"# Title\n\nintro\n\n{START}\nold\n{END}\n\n## After\ntext\n")
    update_readme(readme, results_markdown(root))
    text = readme.read_text()
    assert text.startswith("# Title\n\nintro\n\n") and text.endswith("\n\n## After\ntext\n")
    assert "old" not in text and "| Task success | 2/3 |" in text
    readme.write_text("# no markers\n")
    with pytest.raises(SystemExit):
        update_readme(readme, "x")


def test_dataset_card_is_complete(root):
    from lerobot.datasets.utils import create_lerobot_dataset_card

    fields = publish.card_fields(root, "someone/pick-cube", "https://github.com/someone/repo")
    card = str(
        create_lerobot_dataset_card(
            tags=publish.TAGS,
            license="mit",
            repo_id="someone/pick-cube",
            dataset_structure="files",
            **fields,
        )
    )
    assert "[More Information Needed]" not in card
    assert "| Task success | 2/3 |" in card
    assert 'LeRobotDataset("someone/pick-cube", episodes=accepted)' in card
    assert "https://github.com/someone/repo" in card


def test_publish_refuses_without_gate_and_diversity(root, monkeypatch):
    (root / "meta" / "rdp_quality.jsonl").unlink()
    monkeypatch.setattr("sys.argv", ["rdp-publish", "--repo-id", "a/b", "--root", str(root)])
    with pytest.raises(SystemExit, match="rdp-gate"):
        publish.main()


def test_git_remotes_become_browser_urls():
    assert publish.https_url("git@github.com:me/repo.git") == "https://github.com/me/repo"
    assert publish.https_url("https://github.com/me/repo.git") == "https://github.com/me/repo"
