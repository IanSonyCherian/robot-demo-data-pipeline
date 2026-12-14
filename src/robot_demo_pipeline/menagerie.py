"""Fetch the Franka Panda model from MuJoCo Menagerie at a pinned commit.

The model (~35 MB of meshes) is not vendored into this repo. It is downloaded once
with a sparse git checkout into a local cache, so every run uses the exact same model.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

MENAGERIE_URL = "https://github.com/google-deepmind/mujoco_menagerie.git"
MENAGERIE_COMMIT = "c78175e250ba36b0c131b8886bdce64eb77bb22a"
ROBOT_DIR = "franka_emika_panda"


def cache_dir() -> Path:
    """Where Menagerie is stored. Override with the RDP_CACHE environment variable."""
    root = os.environ.get("RDP_CACHE") or Path.home() / ".cache" / "robot_demo_pipeline"
    return Path(root) / "mujoco_menagerie"


def panda_dir(fetch: bool = True) -> Path:
    """Return the Panda model directory, downloading it first if needed."""
    path = cache_dir() / ROBOT_DIR
    if not (path / "panda.xml").exists():
        if not fetch:
            raise FileNotFoundError(f"Panda model not found at {path}. Run `rdp-fetch-assets`.")
        fetch_panda()
    return path


def fetch_panda() -> Path:
    """Sparse-checkout only the Panda folder of Menagerie at MENAGERIE_COMMIT."""
    if shutil.which("git") is None:
        raise RuntimeError("git is required to fetch the Panda model.")
    dest = cache_dir()
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)

    def git(*args: str, cwd: Path | None = None) -> None:
        subprocess.run(["git", *args], cwd=cwd, check=True)

    print(f"Fetching Franka Panda from MuJoCo Menagerie @ {MENAGERIE_COMMIT[:7]} -> {dest}")
    git("clone", "--quiet", "--filter=blob:none", "--no-checkout", MENAGERIE_URL, str(dest))
    git("sparse-checkout", "set", ROBOT_DIR, cwd=dest)
    git("checkout", "--quiet", MENAGERIE_COMMIT, cwd=dest)
    return dest / ROBOT_DIR


def main() -> None:
    print(f"Panda model ready at {fetch_panda()}")


if __name__ == "__main__":
    main()
