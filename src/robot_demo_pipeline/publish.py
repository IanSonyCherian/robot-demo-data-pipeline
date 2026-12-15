"""Publish the dataset to the Hugging Face Hub, quality verdicts and diversity report included.

    hf auth login                                         # once, with a write token
    rdp-publish --repo-id <your-username>/robot-demo-pick-cube

Uploads the LeRobot dataset (parquet, videos, meta/) and writes a dataset card with the
results table and instructions for loading only the episodes that passed the gate.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from .gate import QUALITY_FILE
from .report import results_markdown

TAGS = ["simulation", "mujoco", "franka-panda", "teleoperation", "pick-and-place", "data-quality"]
REQUIRED = (QUALITY_FILE, "meta/rdp_diversity.json")


def github_url() -> str | None:
    """https URL of this repo's `origin` remote, if there is one."""
    try:
        remote = subprocess.run(
            ["git", "remote", "get-url", "origin"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return https_url(remote)


def https_url(remote: str) -> str | None:
    """Browser URL for a git remote (https or ssh form)."""
    if remote.startswith("git@github.com:"):
        remote = "https://github.com/" + remote.removeprefix("git@github.com:")
    return remote.removesuffix(".git") or None


def card_fields(root: Path, repo_id: str, homepage: str | None) -> dict:
    """Values for LeRobot's dataset-card template, so no field says 'More Information Needed'."""
    results = results_markdown(root).split("\n", 2)[2].rsplit("\n", 1)[0]  # drop the markers
    name = repo_id.split("/")[-1]
    description = f"""\
Pick-and-place demonstrations from a simulated Franka Panda cell (MuJoCo): put the cube in the
bin, with a cylinder and a block as distractors. Every episode uses a randomized layout
(object poses and colours, lighting, camera pose) that can be regenerated exactly from its seed.
Demos come from a scripted expert with human-like variation and from keyboard teleoperation.

{results}

**Extra files in `meta/`** (written by the pipeline):

- `rdp_episodes.jsonl`: seed, source (`scripted` or `teleop`), success and full layout per episode
- `rdp_quality.jsonl`: quality-gate verdict per episode, with the checks that failed
- `rdp_diversity.json`: Vendi score, situation coverage, near-duplicates, suggested next seeds
- `rdp_embeddings.npz`: ResNet-18 embedding per accepted episode

**Load only the episodes that passed the quality gate:**

```python
import json
from huggingface_hub import hf_hub_download
from lerobot.datasets.lerobot_dataset import LeRobotDataset

verdicts = hf_hub_download("{repo_id}", "meta/rdp_quality.jsonl", repo_type="dataset")
accepted = [r["episode_index"] for r in map(json.loads, open(verdicts)) if r["accepted"]]
dataset = LeRobotDataset("{repo_id}", episodes=accepted)
```
"""
    citation = f"""@misc{{{name.replace("-", "_")},
  title  = {{{name}: simulated pick-and-place demonstrations with quality and diversity labels}},
  author = {{{repo_id.split("/")[0]}}},
  year   = {{2026}},
  url    = {{https://huggingface.co/datasets/{repo_id}}}
}}"""
    return {
        "dataset_description": description,
        "url": homepage or f"https://huggingface.co/datasets/{repo_id}",
        "paper": "None (engineering project, see homepage)",
        "citation_bibtex": citation,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish the dataset to the Hugging Face Hub.")
    parser.add_argument("--repo-id", required=True, help="<username>/<dataset-name> on the Hub")
    parser.add_argument("--root", type=Path, default=Path("data/pick_cube"))
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--homepage", help="defaults to this repo's GitHub URL")
    args = parser.parse_args()

    missing = [f for f in REQUIRED if not (args.root / f).exists()]
    if missing:
        raise SystemExit(f"run rdp-gate and rdp-diversity first (missing: {', '.join(missing)})")

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    url = f"https://huggingface.co/datasets/{args.repo_id}"
    hub_file = args.root / "meta" / "rdp_hub.json"
    hub_file.write_text(json.dumps({"repo_id": args.repo_id, "url": url}, indent=2))

    dataset = LeRobotDataset(args.repo_id, root=args.root)
    fields = card_fields(args.root, args.repo_id, args.homepage or github_url())
    print(f"Uploading {dataset.meta.total_episodes} episodes to {url} ...")
    dataset.push_to_hub(tags=TAGS, license="mit", private=args.private or None, **fields)
    print(f"Published: {url}")


if __name__ == "__main__":
    main()
