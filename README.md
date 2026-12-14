# Robot Demo Data Pipeline

[![CI](https://github.com/IanSonyCherian/robot-demo-data-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/IanSonyCherian/robot-demo-data-pipeline/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue)
![MuJoCo](https://img.shields.io/badge/MuJoCo-4.1-orange)
![LeRobot](https://img.shields.io/badge/LeRobot-0.7-yellow)
![Rerun](https://img.shields.io/badge/Rerun-0.46-purple)
![License](https://img.shields.io/badge/license-MIT-green)

A simulated robot training cell that records time-synced teleoperation demos, rejects bad ones automatically, and measures how varied the dataset is.

![A scripted demo: front camera (left) and wrist camera (right).](docs/media/scripted_demo.gif)

## Why

Robots that learn from human demonstrations are limited by data. Real-world demos are slow and expensive to collect, so every episode has to be usable. Bad episodes (cameras out of sync, idle stretches, jerky actions, failed grasps) quietly degrade training. More episodes of the same situation add little: **variety matters more than volume.**

This project rebuilds that data loop in miniature, the way a physical-AI training cell runs it:

**randomized cell → teleoperation → time-synced recording → quality gate → diversity report → what to record next**

## Status

| Step | What | Status |
| --- | --- | --- |
| 1 | Randomized MuJoCo cell: Franka Panda, 3 objects, bin, 2 cameras, fingertip force | ✅ Done |
| 2 | Keyboard teleoperation and a scripted expert, recorded in LeRobot format, verified by replay | ✅ Done |
| 3 | Rerun viewer with every stream on one timeline, MCAP export | ✅ Done |
| 4 | Automated quality gate, tested against injected faults | ⏳ Next |
| 5 | Dataset diversity score with PyTorch image embeddings | ⏳ |
| 6 | Dataset published to the Hugging Face Hub | ⏳ |

## Quickstart

```bash
git clone https://github.com/IanSonyCherian/robot-demo-data-pipeline.git
cd robot-demo-data-pipeline
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"      # installs MuJoCo, LeRobot and PyTorch
export MUJOCO_GL=egl          # Linux: offscreen rendering (use osmesa without a GPU)

rdp-fetch-assets              # downloads the Franka Panda model once (~35 MB, pinned commit)
rdp-collect --episodes 50     # 50 scripted demos -> data/pick_cube
rdp-teleop                    # record your own demos with the keyboard
rdp-replay                    # verify every episode by replaying it
rdp-view --episode 0          # inspect an episode in the Rerun viewer
rdp-export-mcap --all         # export episodes as MCAP log files -> exports/
pytest                        # 21 tests
```

## Recording demos

Two sources write to the same dataset, so human and scripted demos can be compared later.

### Keyboard teleoperation

![The teleoperation window: front and wrist cameras, recording status, controls.](docs/media/teleop_window.png)

You drive the robot from the same two camera views the policy will see. Directions are relative to the front camera.

| Key | Action |
| --- | --- |
| W / S | Move away from / towards the camera |
| A / D | Move left / right |
| R / F | Move up / down |
| Q / E | Rotate the gripper |
| Shift | Hold for slow, precise moves |
| Space | Close / open the gripper |
| Enter | Save the episode |
| Backspace | Discard it and retry the same scene |
| Esc | Quit |

Recording starts with your first key press. An episode saves itself once the cube has rested in the bin for 0.5 s, or after 60 s (labelled as failed).

### Scripted expert

`rdp-collect` runs a demonstrator that knows the true object positions and follows the waypoints a person would: hover, descend, grasp, lift, carry, release, retreat. Speed, waypoints and every command are randomized, so demos vary and a few fail, which is realistic and gives the quality gate something to catch. It succeeds in 98 of the first 100 seeds.

Both sources command the fingertips in Cartesian space. Damped least-squares inverse kinematics (with a pull towards the home posture) turns that into joint targets, rate-limited to 1 rad/s per joint.

### Dataset format

Episodes are stored as a [LeRobot](https://github.com/huggingface/lerobot) v3 dataset: parquet for vectors, AV1 video per camera.

| Feature | Shape | Content |
| --- | --- | --- |
| `observation.images.front`, `.wrist` | 240 × 320 × 3 | Camera video |
| `observation.state` | 8 | 7 joint positions + gripper width |
| `observation.joint_vel` | 7 | Joint velocities |
| `observation.finger_force` | 2 | Fingertip pad forces (N) |
| `observation.tcp_pose` | 7 | Fingertip position + quaternion |
| `observation.sensor_time` | 3 | Capture time of front, wrist and state streams (s) |
| `action` | 8 | 7 joint targets + gripper command |

`meta/rdp_episodes.jsonl` adds one record per episode: seed, source (`teleop` or `scripted`), success, length and the full sampled layout.

### Replay check

`rdp-replay` rebuilds each episode's scene from its seed, applies the recorded actions, and compares the result with the recording. Actions are rounded to float32 *before* they are applied, exactly as stored, so a correct dataset reproduces bit for bit (state error ~1e-7). Any mismatch means the recording and the simulation have drifted apart.

## Inspecting episodes

### Rerun viewer

![An episode in the Rerun viewer: cameras, fingertip path, joint signals, gripper force.](docs/media/rerun_viewer.png)

```bash
rdp-view --episode 57                  # opens the viewer
rdp-view --episode 57 --save ep57.rrd  # or writes a shareable recording file
```

Everything recorded in an episode on one timeline: both cameras, the fingertip path in 3D (with the cube's start and the bin), joint positions next to the commanded targets, fingertip forces, and gripper opening against the gripper command. Each stream is placed at its own capture time from `observation.sensor_time`, not at its frame number, so if a camera ever lags the joint data, it shows.

Reading an episode back is fast: vectors come from the parquet files and camera frames are decoded sequentially from each camera's MP4 with PyAV.

### MCAP export

```bash
rdp-export-mcap --episodes 0 57   # or --all
```

[MCAP](https://mcap.dev) is the standard container for robot logs (ROS 2 records to it). Each episode becomes one file with six time-stamped topics. Camera frames and the fingertip pose use Foxglove's well-known schemas, so they are meant to open as images and 3D poses in [Foxglove](https://foxglove.dev); the rest is plain JSON any tool can plot.

| Topic | Schema | Content |
| --- | --- | --- |
| `/camera/front`, `/camera/wrist` | `foxglove.CompressedImage` | JPEG frames |
| `/tcp_pose` | `foxglove.PoseInFrame` | Fingertip pose in the world frame |
| `/joint_states` | `rdp.JointState` | Joint names, positions, velocities |
| `/gripper` | `rdp.Gripper` | Opening, left and right fingertip force |
| `/action` | `rdp.Action` | Joint targets and gripper command |

The episode's seed, source, success and layout are stored as MCAP metadata. `rerun mcap check` passes on the exported files.

## The cell

**Task:** put the cube in the bin. The cylinder and the block are distractors. Colours are randomized, so the target is defined by its shape, not its colour.

![Four randomized layouts. Top: front camera. Bottom: wrist camera.](docs/media/cell_preview.png)

### Controlled variability

Every `reset(seed)` draws a new layout from a seeded generator. Any episode can be regenerated exactly from its seed.

| Factor | Range |
| --- | --- |
| Object position | x 0.38–0.62 m, y −0.05–0.28 m, at least 9 cm apart |
| Object yaw | −180° to 180° |
| Object colour | 3 hues ~120° apart, random saturation and brightness |
| Table colour | ±20 % brightness |
| Bin position | ±2 cm |
| Lighting | 0.6–1.3× brightness, light positions ±30 cm |
| Front camera | ±2 cm shift, up to 1.7° rotation |
| Arm start pose | ±0.05 rad per joint |

All ranges live in `CellConfig`. Control runs at 20 Hz, physics at 500 Hz.

### Physics notes

- **Grip strength:** Menagerie's Panda gripper squeezes with ~2 N, so cubes slipped out during carrying. Its stiffness is scaled 10× (~20 N; the real Franka Hand does 70 N).
- **Contact model:** elliptic friction cones with `impratio=10`, MuJoCo's recommended setting for grasping, which stops held objects from creeping out of the fingers.

## Project layout

```
src/robot_demo_pipeline/
├── cell.py          # randomized cell: reset, step, observe, success check
├── control.py       # fingertip targets -> joint targets (inverse kinematics)
├── expert.py        # scripted demonstrator with human-like variation
├── teleop.py        # rdp-teleop: keyboard teleoperation window
├── recorder.py      # LeRobot dataset writer + per-episode metadata
├── collect.py       # rdp-collect: headless scripted recording
├── replay.py        # rdp-replay: verify a dataset by replaying it
├── episodes.py      # read episodes back: vectors from parquet, frames from MP4
├── view.py          # rdp-view: Rerun viewer layout and logging
├── export_mcap.py   # rdp-export-mcap: MCAP files with Foxglove schemas
├── preview.py       # rdp-preview: README images
├── menagerie.py     # fetches the Panda model at a pinned commit
└── models/cell.xml  # scene: table, bin, objects, lights, front camera
tests/               # determinism, physics, IK, expert, recording, replay, teleop, viewer, MCAP
```

## Credits

The Franka Emika Panda model comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache-2.0), fetched at a pinned commit and not redistributed here.

## License

MIT
