"""Check a recorded dataset by replaying it in simulation.

For every episode: rebuild the scene from its seed, apply the recorded actions one by
one, and compare. A dataset passes when the replayed joint states match the recorded
ones and the replayed outcome (success or failure) matches the recorded label.

    rdp-replay --root data/pick_cube
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .cell import Cell
from .recorder import read_episodes

STATE_TOLERANCE = 1e-3  # rad / m


def load_frames(root: Path) -> pd.DataFrame:
    """All frames of a LeRobot v3 dataset (state, action, indices), without the videos."""
    files = sorted((Path(root) / "data").glob("chunk-*/file-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no LeRobot data files under {root}/data")
    columns = ["episode_index", "frame_index", "observation.state", "action"]
    frames = pd.concat([pd.read_parquet(f, columns=columns) for f in files])
    return frames.sort_values(["episode_index", "frame_index"]).reset_index(drop=True)


def replay_episode(cell: Cell, seed: int, actions: np.ndarray) -> tuple[np.ndarray, bool]:
    """Replay `actions` from the scene of `seed`. Returns the states seen and the outcome."""
    obs = cell.reset(seed)
    states = []
    for action in actions:
        states.append(np.r_[obs["joint_pos"], obs["gripper_width"]])
        obs = cell.step(action)
    return np.array(states), cell.is_success()


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay a recorded dataset and verify it.")
    parser.add_argument("--root", type=Path, default=Path("data/pick_cube"))
    parser.add_argument("--min-match", type=float, default=0.9, help="fraction that must match")
    args = parser.parse_args()

    frames = load_frames(args.root)
    episodes = read_episodes(args.root)
    matches = 0
    with Cell() as cell:
        cell.render = lambda camera: np.zeros((1, 1, 3), np.uint8)  # images not needed here
        for ep in episodes:
            rows = frames[frames.episode_index == ep["episode_index"]]
            actions = np.stack(rows["action"].to_numpy()).astype(np.float32)
            recorded = np.stack(rows["observation.state"].to_numpy())
            replayed, success = replay_episode(cell, ep["seed"], actions)
            error = float(np.abs(replayed - recorded).max())
            ok = error < STATE_TOLERANCE and success == ep["success"]
            matches += ok
            print(
                f"episode {ep['episode_index']:3d}  seed {ep['seed']:5d}  "
                f"max state error {error:.1e}  recorded {'success' if ep['success'] else 'fail'}"
                f"  replayed {'success' if success else 'fail'}  {'OK' if ok else 'MISMATCH'}"
            )

    rate = matches / len(episodes)
    print(f"\n{matches}/{len(episodes)} episodes reproduce exactly ({rate:.0%}).")
    sys.exit(0 if rate >= args.min_match else 1)


if __name__ == "__main__":
    main()
