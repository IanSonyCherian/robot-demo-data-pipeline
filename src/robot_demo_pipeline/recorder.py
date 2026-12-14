"""Write episodes in LeRobot dataset format, plus a per-episode metadata file.

Layout on disk (LeRobot v3):

    data/pick_cube/
    ├── data/…/*.parquet            # one row per frame: state, action, timestamps
    ├── videos/<camera>/…/*.mp4     # one video stream per camera
    └── meta/
        ├── info.json, stats.json, tasks.parquet, episodes/…   # written by LeRobot
        └── rdp_episodes.jsonl      # ours: seed, source, success, layout per episode

The seed in `rdp_episodes.jsonl` regenerates the exact scene of an episode, which is
what makes replay checks and the diversity analysis possible.
"""

from __future__ import annotations

import json
import logging
import os
import warnings
from pathlib import Path

import numpy as np

from .cell import CAMERAS, Cell

TASK = "put the cube in the bin"
ROBOT_TYPE = "franka_panda"
EPISODES_FILE = "meta/rdp_episodes.jsonl"
JOINTS = [f"joint{i}" for i in range(1, 8)]


def features(image_height: int, image_width: int) -> dict:
    """The LeRobot feature spec: what every frame contains."""
    spec = {
        f"observation.images.{cam}": {
            "dtype": "video",
            "shape": (image_height, image_width, 3),
            "names": ["height", "width", "channels"],
        }
        for cam in CAMERAS
    }
    vector = {
        "observation.state": [*JOINTS, "gripper_width"],
        "observation.joint_vel": JOINTS,
        "observation.finger_force": ["left", "right"],
        "observation.tcp_pose": ["x", "y", "z", "qw", "qx", "qy", "qz"],
        # When each stream was captured (s). Equal in simulation; on a real cell they
        # drift apart, and the quality gate checks them.
        "observation.sensor_time": [*CAMERAS, "state"],
        "action": [*(f"{j}_target" for j in JOINTS), "gripper_command"],
    }
    for key, names in vector.items():
        spec[key] = {"dtype": "float32", "shape": (len(names),), "names": names}
    return spec


def to_frame(obs: dict[str, np.ndarray], action: np.ndarray) -> dict:
    """One LeRobot frame from a cell observation and the action taken after it."""
    t = float(obs["time"][0])
    frame = {f"observation.images.{cam}": obs[cam] for cam in CAMERAS}
    frame["observation.state"] = np.r_[obs["joint_pos"], obs["gripper_width"]]
    frame["observation.joint_vel"] = obs["joint_vel"]
    frame["observation.finger_force"] = obs["finger_force"]
    frame["observation.tcp_pose"] = np.r_[obs["tcp_pos"], obs["tcp_quat"]]
    frame["observation.sensor_time"] = np.full(len(CAMERAS) + 1, t)
    frame["action"] = action
    for key, value in frame.items():
        if not key.startswith("observation.images."):
            frame[key] = np.asarray(value, dtype=np.float32)
    frame["task"] = TASK
    return frame


class Recorder:
    """Append episodes to a LeRobot dataset. Creates it, or resumes an existing one."""

    def __init__(self, root: Path, repo_id: str, cell: Cell):
        _quiet_encoders()
        from lerobot.datasets.lerobot_dataset import LeRobotDataset  # heavy import

        self.root = Path(root)
        if (self.root / "meta" / "info.json").exists():
            self.dataset = LeRobotDataset.resume(repo_id, root=self.root)
        else:
            self.dataset = LeRobotDataset.create(
                repo_id=repo_id,
                fps=cell.config.control_hz,
                features=features(cell.config.image_height, cell.config.image_width),
                root=self.root,
                robot_type=ROBOT_TYPE,
                use_videos=True,
            )
        self._frames = 0

    @property
    def num_episodes(self) -> int:
        return self.dataset.meta.total_episodes

    def add(self, obs: dict[str, np.ndarray], action: np.ndarray) -> None:
        self.dataset.add_frame(to_frame(obs, action))
        self._frames += 1

    def save(self, seed: int, source: str, success: bool, layout: dict) -> int:
        """Write the buffered episode. Returns its episode index."""
        index = self.num_episodes
        self.dataset.save_episode()
        record = {
            "episode_index": index,
            "seed": seed,
            "source": source,
            "success": success,
            "num_frames": self._frames,
            "duration_s": round(self._frames / self.dataset.fps, 3),
            "layout": layout,
        }
        with open(self.root / EPISODES_FILE, "a") as f:
            f.write(json.dumps(record) + "\n")
        self._frames = 0
        return index

    def discard(self) -> None:
        self.dataset.clear_episode_buffer()
        self._frames = 0

    def close(self) -> None:
        if self.dataset.has_pending_frames():
            self.discard()
        self.dataset.finalize()

    def __enter__(self) -> Recorder:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _quiet_encoders() -> None:
    """Silence per-episode progress bars and video-encoder banners on the console."""
    os.environ.setdefault("SVT_LOG", "1")  # AV1 encoder: errors only
    os.environ.setdefault("HF_DATASETS_DISABLE_PROGRESS_BARS", "1")  # also in worker processes
    import av
    import datasets

    datasets.disable_progress_bars()
    warnings.filterwarnings("ignore", message="Cannot enable progress bars")
    av.logging.set_level(av.logging.ERROR)
    logging.getLogger("lerobot").setLevel(logging.ERROR)


def read_episodes(root: Path) -> list[dict]:
    """The per-episode records written by `Recorder.save`."""
    path = Path(root) / EPISODES_FILE
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
