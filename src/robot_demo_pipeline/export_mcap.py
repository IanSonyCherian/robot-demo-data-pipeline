"""Export episodes as MCAP files, the standard log format for robot data.

    rdp-export-mcap --episodes 0 57      # -> exports/episode_000000.mcap, ...
    rdp-export-mcap --all

Messages are JSON with JSON schemas. Camera frames and the fingertip pose use
Foxglove's well-known schemas, so Foxglove shows them as images and 3D poses without
any setup; joint states, gripper and actions are plain JSON that any tool can plot.
Each message is stamped with its stream's own capture time.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from mcap.writer import Writer
from PIL import Image

from . import __version__
from .cell import CAMERAS
from .episodes import Episode, load_episode
from .recorder import read_episodes

JPEG_QUALITY = 85

_TIME = {"type": "object", "properties": {"sec": {"type": "integer"}, "nsec": {"type": "integer"}}}
_VEC3 = {"type": "object", "properties": {k: {"type": "number"} for k in "xyz"}}
_QUAT = {"type": "object", "properties": {k: {"type": "number"} for k in "xyzw"}}
_NUMBERS = {"type": "array", "items": {"type": "number"}}

SCHEMAS = {
    "foxglove.CompressedImage": {
        "timestamp": _TIME,
        "frame_id": {"type": "string"},
        "data": {"type": "string", "contentEncoding": "base64"},
        "format": {"type": "string"},
    },
    "foxglove.PoseInFrame": {
        "timestamp": _TIME,
        "frame_id": {"type": "string"},
        "pose": {"type": "object", "properties": {"position": _VEC3, "orientation": _QUAT}},
    },
    "rdp.JointState": {
        "timestamp": _TIME,
        "name": {"type": "array", "items": {"type": "string"}},
        "position": _NUMBERS,
        "velocity": _NUMBERS,
    },
    "rdp.Gripper": {
        "timestamp": _TIME,
        "width": {"type": "number"},
        "force_left": {"type": "number"},
        "force_right": {"type": "number"},
    },
    "rdp.Action": {
        "timestamp": _TIME,
        "joint_targets": _NUMBERS,
        "gripper_command": {"type": "number"},
    },
}

TOPICS = {
    **{f"/camera/{cam}": "foxglove.CompressedImage" for cam in CAMERAS},
    "/tcp_pose": "foxglove.PoseInFrame",
    "/joint_states": "rdp.JointState",
    "/gripper": "rdp.Gripper",
    "/action": "rdp.Action",
}


def export_episode(ep: Episode, path: Path) -> dict[str, int]:
    """Write one episode to `path`. Returns the number of messages per topic."""
    counts = dict.fromkeys(TOPICS, 0)
    with open(path, "wb") as f:
        writer = Writer(f)
        writer.start(profile="", library=f"robot-demo-data-pipeline {__version__}")
        schema_ids = {
            name: writer.register_schema(
                name=name,
                encoding="jsonschema",
                data=json.dumps({"type": "object", "properties": props}).encode(),
            )
            for name, props in SCHEMAS.items()
        }
        channels = {
            topic: writer.register_channel(
                topic=topic, message_encoding="json", schema_id=schema_ids[schema]
            )
            for topic, schema in TOPICS.items()
        }
        writer.add_metadata(
            "episode",
            {
                "episode_index": str(ep.index),
                "seed": str(ep.meta["seed"]),
                "source": ep.meta["source"],
                "success": str(ep.meta["success"]).lower(),
                "fps": str(ep.fps),
                "layout": json.dumps(ep.meta["layout"]),
            },
        )

        def write(topic: str, t: float, message: dict) -> None:
            ns = int(round(t * 1e9))
            message = {"timestamp": {"sec": ns // 10**9, "nsec": ns % 10**9}, **message}
            writer.add_message(
                channel_id=channels[topic],
                log_time=ns,
                publish_time=ns,
                sequence=counts[topic],
                data=json.dumps(message).encode(),
            )
            counts[topic] += 1

        v, names = ep.vectors, ep.names
        state_t = ep.stream_time("state")
        cam_t = {cam: ep.stream_time(cam) for cam in CAMERAS}
        for i in range(ep.num_frames):
            for cam in CAMERAS:
                write(
                    f"/camera/{cam}",
                    cam_t[cam][i],
                    {"frame_id": cam, "data": _jpeg_b64(ep.images[cam][i]), "format": "jpeg"},
                )
            x, y, z, qw, qx, qy, qz = (float(a) for a in v["observation.tcp_pose"][i])
            pose = {
                "position": {"x": x, "y": y, "z": z},
                "orientation": {"x": qx, "y": qy, "z": qz, "w": qw},
            }
            write("/tcp_pose", state_t[i], {"frame_id": "world", "pose": pose})
            write(
                "/joint_states",
                state_t[i],
                {
                    "name": names["observation.state"][:7],
                    "position": v["observation.state"][i, :7].tolist(),
                    "velocity": v["observation.joint_vel"][i].tolist(),
                },
            )
            left, right = v["observation.finger_force"][i].tolist()
            width = float(v["observation.state"][i, 7])
            write(
                "/gripper", state_t[i], {"width": width, "force_left": left, "force_right": right}
            )
            write(
                "/action",
                state_t[i],
                {
                    "joint_targets": v["action"][i, :7].tolist(),
                    "gripper_command": float(v["action"][i, 7]),
                },
            )
        writer.finish()
    return counts


def _jpeg_b64(frame: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(frame).save(buffer, format="JPEG", quality=JPEG_QUALITY)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export recorded episodes as MCAP files.")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--episodes", type=int, nargs="+", help="episode indices")
    which.add_argument("--all", action="store_true", help="every episode in the dataset")
    parser.add_argument("--root", type=Path, default=Path("data/pick_cube"))
    parser.add_argument("--out", type=Path, default=Path("exports"))
    args = parser.parse_args()

    indices = args.episodes or [r["episode_index"] for r in read_episodes(args.root)]
    args.out.mkdir(parents=True, exist_ok=True)
    for index in indices:
        path = args.out / f"episode_{index:06d}.mcap"
        counts = export_episode(load_episode(args.root, index), path)
        size_mb = path.stat().st_size / 1e6
        print(f"{path}  {sum(counts.values())} messages, {len(counts)} topics, {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
