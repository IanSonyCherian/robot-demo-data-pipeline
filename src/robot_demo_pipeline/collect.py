"""Record demos with the scripted expert, headless.

rdp-collect --episodes 50 --root data/pick_cube
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .cell import Cell
from .control import MAX_JOINT_STEP, EETarget, IKController, limit_step, yaw_of
from .expert import ScriptedExpert
from .recorder import Recorder

MAX_SECONDS = 30.0


def start_target(ik: IKController, q: np.ndarray) -> EETarget:
    """The fingertip target that matches joint positions `q`, gripper open."""
    pos, rot = ik.forward(q)
    return EETarget(pos=pos, yaw=yaw_of(rot), gripper=0.0)


def scripted_episode(
    cell: Cell,
    ik: IKController,
    expert: ScriptedExpert,
    seed: int,
    on_frame: Callable[[dict, np.ndarray], None] | None = None,
) -> bool:
    """Run one scripted episode. `on_frame(obs, action)` sees every recorded step."""
    obs = cell.reset(seed)
    q = np.array(cell.layout.arm_start)
    expert.reset(cell, start_target(ik, q), seed)

    for _ in range(int(MAX_SECONDS * cell.config.control_hz)):
        target = expert.act()
        q = limit_step(q, ik.solve(q, target), MAX_JOINT_STEP)
        # Round to float32 before applying: exactly what the dataset stores, so a replay
        # of the recorded actions reproduces the episode bit for bit.
        action = np.r_[q, target.gripper].astype(np.float32)
        q = action[:7].astype(float)
        if on_frame is not None:
            on_frame(obs, action)
        obs = cell.step(action)
        if expert.done:
            break
    return cell.is_success()


def main() -> None:
    parser = argparse.ArgumentParser(description="Record scripted demos in LeRobot format.")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--root", type=Path, default=Path("data/pick_cube"))
    parser.add_argument("--repo-id", default="local/pick_cube")
    parser.add_argument("--seed-offset", type=int, default=0, help="episode seed = offset + index")
    parser.add_argument("--seeds", type=int, nargs="+", help="record exactly these seeds")
    args = parser.parse_args()

    with Cell() as cell, Recorder(args.root, args.repo_id, cell) as recorder:
        ik, expert = IKController(cell.model), ScriptedExpert()
        successes = 0
        planned = args.seeds or [None] * args.episodes
        for planned_seed in planned:
            seed = (
                planned_seed
                if planned_seed is not None
                else args.seed_offset + recorder.num_episodes
            )
            start = time.perf_counter()
            success = scripted_episode(cell, ik, expert, seed, on_frame=recorder.add)
            frames = recorder._frames
            index = recorder.save(seed, "scripted", success, cell.layout.to_dict())
            successes += success
            print(
                f"episode {index:3d}  seed {seed:5d}  {'success' if success else 'FAILED '}  "
                f"{frames:3d} frames  {time.perf_counter() - start:5.1f} s"
            )
    print(f"\n{successes}/{len(planned)} successful. Dataset: {args.root}")


if __name__ == "__main__":
    main()
