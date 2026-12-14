# Robot Demo Data Pipeline

[![CI](https://github.com/IanSonyCherian/robot-demo-data-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/IanSonyCherian/robot-demo-data-pipeline/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
![MuJoCo](https://img.shields.io/badge/MuJoCo-4.1-orange)
![License](https://img.shields.io/badge/license-MIT-green)

A simulated robot training cell that records time-synced teleoperation demos, rejects bad ones automatically, and measures how varied the dataset is.

![Four randomized layouts. Top: front camera. Bottom: wrist camera.](docs/media/cell_preview.png)
<sub>Four seeds, four layouts. Top row: front camera. Bottom row: wrist camera.</sub>

## Why

Robots that learn from human demonstrations are limited by data. Real-world demos are slow and expensive to collect, so every episode has to be usable. Bad episodes (cameras out of sync, idle stretches, jerky actions, failed grasps) quietly degrade training. More episodes of the same situation add little: **variety matters more than volume.**

This project rebuilds that data loop in miniature, the way a physical-AI training cell runs it:

**randomized cell → teleoperation → time-synced recording → quality gate → diversity report → what to record next**

## Status

| Step | What | Status |
| --- | --- | --- |
| 1 | Randomized MuJoCo cell: Franka Panda, 3 objects, bin, 2 cameras, fingertip force | ✅ Done |
| 2 | Teleoperation and recording in LeRobot dataset format | ⏳ Next |
| 3 | MCAP logs and a Rerun viewer on one timeline | ⏳ |
| 4 | Automated quality gate, tested against injected faults | ⏳ |
| 5 | Dataset diversity score with PyTorch image embeddings | ⏳ |
| 6 | Dataset published to the Hugging Face Hub | ⏳ |

## Quickstart

```bash
git clone https://github.com/IanSonyCherian/robot-demo-data-pipeline.git
cd robot-demo-data-pipeline
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

rdp-fetch-assets   # downloads the Franka Panda model once (~35 MB, pinned commit)
rdp-preview        # renders docs/media/cell_preview.png
pytest             # 8 tests
```

On a headless Linux machine, set `export MUJOCO_GL=egl` (GPU) or `export MUJOCO_GL=osmesa` (CPU) first.

```python
import numpy as np
from robot_demo_pipeline.cell import Cell

with Cell() as cell:
    obs = cell.reset(seed=42)  # new layout, reproducible from the seed
    action = np.r_[cell.layout.arm_start, 1.0]  # hold the arm still, close the gripper
    obs = cell.step(action)
    print(cell.layout.to_dict(), cell.is_success())
```

## The cell

**Task:** put the cube in the bin. The cylinder and the block are distractors. Colours are randomized, so the target is defined by its shape, not its colour.

### Controlled variability

Every `reset(seed)` draws a new layout from a seeded generator. Any episode can be regenerated exactly from its seed, and the sampled layout is returned with the episode for later analysis.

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

All ranges live in `CellConfig`.

### Interface

| | Shape | Meaning |
| --- | --- | --- |
| **Action** | (8,) | 7 joint position targets (rad), gripper command 0 = open, 1 = closed |
| `front`, `wrist` | (240, 320, 3) uint8 | RGB cameras |
| `joint_pos`, `joint_vel` | (7,) | Arm joint positions (rad) and velocities (rad/s) |
| `gripper_width` | (1,) | Finger opening (m) |
| `finger_force` | (2,) | Normal force on each fingertip pad (N) |
| `tcp_pos`, `tcp_quat` | (3,), (4,) | Fingertip centre pose in the world frame |
| `time` | (1,) | Episode time (s) |

Control runs at 20 Hz; physics at 500 Hz.

## Project layout

```
src/robot_demo_pipeline/
├── cell.py          # the randomized cell: reset, step, observe, success check
├── menagerie.py     # fetches the Panda model at a pinned commit
├── preview.py       # rdp-preview: renders the layout grid
└── models/cell.xml  # scene: table, bin, objects, lights, front camera
tests/               # determinism, physics sanity, control, success check
```

## Credits

The Franka Emika Panda model comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache-2.0), fetched at a pinned commit and not redistributed here.

## License

MIT
