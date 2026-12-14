"""Read recorded episodes back from a LeRobot v3 dataset, without loading the whole thing.

Vectors come from the parquet files; camera frames are decoded straight from each
camera's MP4 with PyAV, sequentially, which is much faster than random access.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .cell import CAMERAS
from .recorder import read_episodes

VECTORS = (
    "observation.state",
    "observation.joint_vel",
    "observation.finger_force",
    "observation.tcp_pose",
    "observation.sensor_time",
    "action",
)


@dataclass
class Episode:
    index: int
    fps: int
    meta: dict  # our record from meta/rdp_episodes.jsonl: seed, source, success, layout
    names: dict[str, list[str]]  # feature -> names of its components
    vectors: dict[str, np.ndarray]  # feature -> (T, k) float32
    images: dict[str, np.ndarray]  # camera -> (T, H, W, 3) uint8; empty if not loaded

    @property
    def num_frames(self) -> int:
        return len(self.vectors["action"])

    def stream_time(self, stream: str) -> np.ndarray:
        """Capture times (s) of one stream: a camera name or "state"."""
        column = self.names["observation.sensor_time"].index(stream)
        return self.vectors["observation.sensor_time"][:, column].astype(float)


def load_frames(root: Path, columns: tuple[str, ...] = VECTORS) -> pd.DataFrame:
    """All frames of a dataset (indices + the given columns), sorted, without video."""
    files = sorted((Path(root) / "data").glob("chunk-*/file-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no LeRobot data files under {root}/data")
    cols = ["episode_index", "frame_index", *columns]
    frames = pd.concat([pd.read_parquet(f, columns=cols) for f in files])
    return frames.sort_values(["episode_index", "frame_index"]).reset_index(drop=True)


def load_episode(root: Path, index: int, images: bool = True) -> Episode:
    root = Path(root)
    info = json.loads((root / "meta" / "info.json").read_text())
    records = {r["episode_index"]: r for r in read_episodes(root)}
    if index not in records:
        raise KeyError(f"episode {index} not found in {root} (has {len(records)} episodes)")

    frames = load_frames(root)
    rows = frames[frames.episode_index == index]
    vectors = {key: np.stack(rows[key].to_numpy()).astype(np.float32) for key in VECTORS}
    names = {key: info["features"][key]["names"] for key in VECTORS}

    decoded = {}
    if images:
        episode_meta = _episode_table(root).set_index("episode_index").loc[index]
        for cam in CAMERAS:
            decoded[cam] = _decode_video(root, info, episode_meta, cam, len(rows))
    return Episode(index, info["fps"], records[index], names, vectors, decoded)


def _episode_table(root: Path) -> pd.DataFrame:
    files = sorted((root / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files])


def _decode_video(root: Path, info: dict, meta: pd.Series, cam: str, length: int) -> np.ndarray:
    """The `length` frames of one episode from the camera's (shared) MP4 file."""
    import av

    key = f"observation.images.{cam}"
    path = root / info["video_path"].format(
        video_key=key,
        chunk_index=int(meta[f"videos/{key}/chunk_index"]),
        file_index=int(meta[f"videos/{key}/file_index"]),
    )
    start = float(meta[f"videos/{key}/from_timestamp"])
    half_frame = 0.5 / info["fps"]
    out = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        container.seek(int(start / stream.time_base), stream=stream, backward=True)
        for frame in container.decode(stream):
            if frame.time is None or frame.time < start - half_frame:
                continue
            out.append(frame.to_ndarray(format="rgb24"))
            if len(out) == length:
                break
    if len(out) != length:
        raise ValueError(f"{path}: decoded {len(out)} frames for episode, expected {length}")
    return np.stack(out)
