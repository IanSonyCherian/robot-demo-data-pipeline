# Robot Demo Data Pipeline

[![CI](https://github.com/IanSonyCherian/robot-demo-data-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/IanSonyCherian/robot-demo-data-pipeline/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue)
![MuJoCo](https://img.shields.io/badge/MuJoCo-4.1-orange)
![LeRobot](https://img.shields.io/badge/LeRobot-0.7-yellow)
![Rerun](https://img.shields.io/badge/Rerun-0.46-purple)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet--18-red)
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
| 4 | Automated quality gate: 11 checks, 120/120 injected faults caught | ✅ Done |
| 5 | Diversity: PyTorch embeddings, Vendi score, scene coverage, which demos to record next | ✅ Done |
| 6 | Dataset published to the Hugging Face Hub | ⏳ Next |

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
rdp-gate                      # accept or reject every episode, with reasons
rdp-gate --self-test          # prove the gate catches 10 kinds of injected faults
rdp-diversity                 # how varied is the data, and which demos to record next
pytest                        # 44 tests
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

## Quality gate

```bash
rdp-gate               # verdict per episode -> meta/rdp_quality.jsonl
rdp-gate --self-test   # corrupt clean episodes on purpose and measure what is caught
```

Every episode goes through 11 automatic checks, each aimed at one way a demonstration goes bad on a real cell. An episode is accepted only if all pass, and every rejection comes with a reason (`idle: longest idle stretch 6.2 s`).

| Check | Rejects an episode when |
| --- | --- |
| `outcome` | the cube did not end up in the bin |
| `duration` | it is shorter than 1 s |
| `non_finite` | any recorded value is NaN or infinite |
| `camera_sync` | a camera's timestamps differ from the joint-state timestamps by more than half a frame |
| `frame_gaps` | frames are missing or duplicated (irregular intervals) |
| `motion_lag` | a camera's picture lags the arm's motion, **even if its timestamps look right** |
| `idle` | nothing moves and no command changes for more than 3 s |
| `action_jumps` | a joint target jumps further than the controller's rate limit allows |
| `gripper_flicker` | the gripper command toggles twice within 0.25 s (slower re-grasps are fine) |
| `frozen_camera` | a camera's picture stays the same for 0.5 s or more while the gripper moves 2 cm or more |
| `dark_frames` | a camera delivers black frames |

**`motion_lag`** handles the hardest case: a camera that delivers late frames but stamps them as on time. It measures how much each image changes from frame to frame and finds the time shift that best lines that up with how much the arm moved (the gripper's travel for the front camera, all joints for the wrist camera). In a healthy recording the shift is zero.

### Proof: fault injection

`rdp-gate --self-test` takes successful episodes, corrupts copies of them in 10 specific ways, and checks that the right check catches each one. On 12 full-resolution scripted episodes:

| Injected fault | Caught by | Detected |
| --- | --- | --- |
| Task not completed | `outcome` | 12/12 |
| Camera clock 100 ms ahead | `camera_sync` | 12/12 |
| Wrist camera 4 frames late, timestamps correct | `motion_lag` | 12/12 |
| 6 dropped frames | `frame_gaps` | 12/12 |
| 4 s idle pause mid-task | `idle` | 12/12 |
| 0.4 rad spike in one joint target | `action_jumps` | 12/12 |
| Gripper command flickering | `gripper_flicker` | 12/12 |
| Front camera frozen for 1 s | `frozen_camera` | 12/12 |
| 5 black wrist frames | `dark_frames` | 12/12 |
| NaN in a joint velocity | `non_finite` | 12/12 |

**120/120 faults detected, 0 of 12 clean episodes rejected.**

### Calibrating on human data

The first version passed this self-test perfectly, then rejected most of the real teleoperation demos. Run on 68 recorded episodes (50 scripted, 18 by keyboard), it flagged:

| False alarm | Episodes | Cause | Fix |
| --- | --- | --- | --- |
| `frozen_camera` | 15 teleop | Operators turn the gripper in place and move slowly over the plain table: the front image barely changes although the camera is fine. The check counted any joint motion as "the camera should see change". | "Frozen" now means what a stuck camera actually produces: no change at all (< 0.1 grey levels after video coding) for 0.5 s or more, while the gripper moved at least 2 cm. For the wrist camera, turning 0.2 rad also counts; for the front camera turning in place does not. |
| `motion_lag` | 3 scripted | On episodes with weak wrist-camera signal (r ≈ 0.28) the best-fitting shift wandered to +2 frames by chance. | A lag only counts if it fits clearly better than no lag (correlation gain > 0.1). A real 4-frame lag gains 0.4–0.6. |
| `gripper_flicker` | 2 teleop | 6 toggles over many seconds were deliberate re-grasps, useful recovery data. | Only rapid toggling (twice within 0.25 s) is a fault. |

Checks were then re-validated: the three scripted episodes regenerated from their seeds (same weak wrist signal, r = 0.27–0.29) now pass; emulated human motions (slow moves, turning in place) pass; and a camera that really froze *during recording*, then went through AV1 encoding like real data, is caught ("unchanged for 0.95 s while the gripper moved 11 cm"). The self-test still detects 120/120, and each false alarm has a regression test. The lesson: thresholds tuned on scripted data have to be checked on human data before they are trusted.

Training code loads only accepted episodes:

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from robot_demo_pipeline.gate import accepted_episodes

root = "data/pick_cube"
dataset = LeRobotDataset("local/pick_cube", root=root, episodes=accepted_episodes(root))
```

## Diversity: what to record next

```bash
rdp-diversity                       # report + docs/media/diversity.png
rdp-collect --seeds 18 19 22 ...    # record the scenes it proposes
```

![Left: where the cube started in each accepted demo, and the scenes proposed next. Right: the demos' image embeddings.](docs/media/diversity.png)

A quality gate tells you which demos are *usable*; it says nothing about whether together they teach the robot enough. `rdp-diversity` answers that in two complementary ways, on the accepted episodes only.

**What the cameras saw (PyTorch).** A pretrained ResNet-18 embeds 8 evenly spaced frames from each camera; their averages form one 1024-number vector per episode. From these:

- **Vendi score**: the effective number of distinct episodes, from 1 (all the same) to N (all different) ([Friedman & Dieng, 2023](https://arxiv.org/abs/2210.02410)). It uses a Gaussian kernel on cosine distance with a fixed scale (0.01), so scores are comparable between datasets.
- **Near-duplicates**: pairs of episodes with similarity above 0.995.
- **Novelty**: each episode's distance to its closest neighbour.

**What the scene was (ground truth).** Each episode stores its layout, so coverage is exact. The cube's start area is a 4 × 4 grid and its grasp angle has 3 bins: 48 *situations*. The tool counts the situations with at least one accepted demo and searches unused seeds for layouts that land in the empty ones. Layouts are computed without running physics, so the search is instant.

### Why both views matter

On a check with 12 scripted episodes, the Vendi score was 11.6 of 12: every randomly seeded scene really is different. Yet those 12 episodes covered only **12 of 48 situations**. Diverse is not the same as complete. Recording the 4 proposed seeds raised coverage to exactly 16/48 (each new demo filled a new situation, and all passed the gate). To cover all 48 from there, the tool estimates **32 targeted demos versus ~113 recorded seed after seed: 3.5× fewer demos** for the same coverage.

### Getting the metric right

The first version centred the embeddings before comparing them. A test with 12 near-identical copies of one episode exposed the flaw: it scored them as 10.9 "distinct episodes", because centring and re-normalising amplifies tiny differences. Uncentred cosine similarity was correct in direction but too compressed to be useful, since a network trained on everyday photos sees all scenes in this cell as nearly the same (similarity 0.965–0.986). The fixed-scale kernel gives near-copies a score of ~1 and duplicated datasets no extra credit; these properties are now unit tests.

The embedding distances between episodes correlate only weakly with how far apart their cube start positions were (rank correlation +0.20 to +0.30): the embeddings also respond to lighting, colours and the motion itself. That is why coverage is measured on the ground-truth layout, and the embeddings are used for duplicates and overall variety.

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
├── quality.py       # the 11 quality checks and their thresholds
├── faults.py        # 10 fault injectors used to prove the checks work
├── gate.py          # rdp-gate: run the gate or its self-test
├── diversity.py     # rdp-diversity: embeddings, Vendi score, coverage, next seeds
├── diversity_plot.py  # the diversity figure
├── preview.py       # rdp-preview: README images
├── menagerie.py     # fetches the Panda model at a pinned commit
└── models/cell.xml  # scene: table, bin, objects, lights, front camera
tests/               # physics, IK, expert, recording, replay, teleop, viewer, MCAP, gate, diversity
```

## Credits

The Franka Emika Panda model comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache-2.0), fetched at a pinned commit and not redistributed here.

## License

MIT
