"""Inspect a recorded episode in the Rerun viewer: every stream on one timeline.

    rdp-view --episode 57                  # opens the Rerun viewer
    rdp-view --episode 57 --save ep57.rrd  # writes a recording file instead

Each stream is placed at its own capture time (`observation.sensor_time`), not at the
frame index, so if cameras and joint states ever drift apart it shows up here.
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from PIL import Image

from .cell import CAMERAS
from .episodes import Episode, load_episode

APP_ID = "robot_demo_pipeline"
JPEG_QUALITY = 85  # keeps a 60 s episode at a few tens of MB instead of ~1 GB raw
TIMELINE = "time"


def blueprint() -> rrb.Blueprint:
    """Viewer layout: cameras and 3D path on top, signals below, episode card on the side."""
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(
                rrb.Horizontal(
                    *(rrb.Spatial2DView(name=cam, origin=f"cameras/{cam}") for cam in CAMERAS),
                    rrb.Spatial3DView(name="fingertip path", origin="world"),
                ),
                rrb.Horizontal(
                    rrb.TimeSeriesView(name="joint positions (rad)", origin="robot/joint_pos"),
                    rrb.TimeSeriesView(name="joint targets (rad)", origin="action/joint_targets"),
                    rrb.TimeSeriesView(name="finger force (N)", origin="gripper/finger_force"),
                    rrb.TimeSeriesView(name="gripper", origin="gripper/state"),
                ),
                row_shares=[3, 2],
            ),
            rrb.TextDocumentView(name="episode", origin="episode"),
            column_shares=[6, 1],
        ),
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
        rrb.TimePanel(state="expanded"),
    )


def log_episode(ep: Episode, rec: rr.RecordingStream) -> None:
    """Send one episode to a Rerun recording."""
    rec.log("episode", rr.TextDocument(_episode_card(ep), media_type="text/markdown"), static=True)

    # Cameras: one JPEG per frame, each at that camera's own capture time.
    for cam in CAMERAS:
        times = ep.stream_time(cam)
        for i, frame in enumerate(ep.images[cam]):
            rec.set_time("frame", sequence=i)
            rec.set_time(TIMELINE, duration=times[i])
            rec.log(
                f"cameras/{cam}", rr.EncodedImage(contents=_jpeg(frame), media_type="image/jpeg")
            )

    # Signals: whole columns at once, on the state stream's clock.
    t = ep.stream_time("state")
    index = [
        rr.TimeColumn(TIMELINE, duration=t),
        rr.TimeColumn("frame", sequence=np.arange(len(t))),
    ]
    state, action = ep.vectors["observation.state"], ep.vectors["action"]
    signals = {
        "robot/joint_pos": (state[:, :7], ep.names["observation.state"][:7]),
        "action/joint_targets": (action[:, :7], ep.names["action"][:7]),
        "gripper/state/width": (state[:, 7:8] / 0.08, ["opening (1 = fully open)"]),
        "gripper/state/command": (action[:, 7:8], ["command (1 = close)"]),
        "gripper/finger_force": (
            ep.vectors["observation.finger_force"],
            ep.names["observation.finger_force"],
        ),
    }
    for path, (values, names) in signals.items():
        rec.log(path, rr.SeriesLines(names=names), static=True)
        rec.send_columns(path, indexes=index, columns=rr.Scalars.columns(scalars=values))

    # 3D: the whole fingertip path, a moving marker, and where the cube and bin started.
    rec.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    tcp = ep.vectors["observation.tcp_pose"][:, :3]
    rec.log(
        "world/path", rr.LineStrips3D([tcp], colors=[[120, 160, 255]], radii=0.002), static=True
    )
    rec.send_columns(
        "world/fingertip",
        indexes=index,
        columns=rr.Points3D.columns(positions=tcp, radii=np.full(len(tcp), 0.01)),
    )
    layout = ep.meta["layout"]
    cube_x, cube_y, _ = layout["object_xy_yaw"]["cube"]
    cube_rgb = [int(255 * c) for c in layout["object_rgb"]["cube"]]
    bin_x, bin_y = layout["bin_xy"]
    boxes = {
        "world/cube_start": ([cube_x, cube_y, 0.02], [0.02, 0.02, 0.02], cube_rgb),
        "world/bin": ([bin_x, bin_y, 0.035], [0.09, 0.09, 0.035], [90, 90, 100]),
        "world/table": ([0.45, 0.0, -0.005], [0.35, 0.45, 0.005], [140, 115, 90]),
    }
    for path, (center, half_size, colour) in boxes.items():
        rec.log(
            path,
            rr.Boxes3D(centers=[center], half_sizes=[half_size], colors=[colour]),
            static=True,
        )


def _episode_card(ep: Episode) -> str:
    m = ep.meta
    return "\n".join(
        [
            f"## Episode {ep.index}",
            f"- **Result:** {'success' if m['success'] else 'failed'}",
            f"- **Source:** {m['source']}",
            f"- **Seed:** {m['seed']}",
            f"- **Length:** {ep.num_frames} frames, {ep.num_frames / ep.fps:.1f} s",
            f"- **Light scale:** {m['layout']['light_scale']:.2f}",
        ]
    )


def _jpeg(frame: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(frame).save(buffer, format="JPEG", quality=JPEG_QUALITY)
    return buffer.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description="Open a recorded episode in the Rerun viewer.")
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument("--root", type=Path, default=Path("data/pick_cube"))
    parser.add_argument(
        "--save", type=Path, help="write an .rrd file instead of opening the viewer"
    )
    args = parser.parse_args()

    ep = load_episode(args.root, args.episode)
    rec = rr.RecordingStream(APP_ID, recording_id=f"episode_{args.episode}")
    if args.save:
        rec.save(args.save, default_blueprint=blueprint())
    else:
        rec.spawn(default_blueprint=blueprint())
    log_episode(ep, rec)
    rec.flush()
    print(f"episode {ep.index}: {ep.num_frames} frames" + (f" -> {args.save}" if args.save else ""))


if __name__ == "__main__":
    main()
