"""Check a recorded dataset by replaying it in simulation.

For every episode: rebuild the scene from its seed, apply the recorded actions one by
one, and compare. A dataset passes when the replayed joint states match the recorded
ones and the replayed outcome (success or failure) matches the recorded label.

    rdp-replay --root data/pick_cube
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .cell import Cell
from .collect import start_target
from .control import MAX_JOINT_STEP, IKController, limit_step
from .episodes import load_frames
from .recorder import read_episodes

STATE_TOLERANCE = 1e-3  # rad / m


MAX_PREROLL_STEPS = 20 * 60 * 5  # up to 5 minutes of waiting at 20 Hz
EXACT = 1e-6  # float32 rounding of recorded states
PREROLL_SEARCH = 10  # neighbouring step counts tried if the best first-frame match drifts


def _idle_steps(cell: Cell, ik: IKController):
    """The teleop loop with no key held: hold the start pose. Yields the state before each step."""
    q = np.array(cell.layout.arm_start)
    target = start_target(ik, q)
    obs = cell.observe()
    while True:
        yield np.r_[obs["joint_pos"], obs["gripper_width"]]
        q = limit_step(q, ik.solve(q, target), MAX_JOINT_STEP)
        action = np.r_[q, target.gripper].astype(np.float32)
        q = action[:7].astype(float)
        obs = cell.step(action)


def find_preroll(
    cell: Cell, ik: IKController, seed: int, first_state: np.ndarray, limit: int = MAX_PREROLL_STEPS
) -> int | None:
    """How many idle steps ran before recording began (teleop data recorded before the
    window paused the simulation until the first key press). None if no count matches."""
    # While the arm settles, many step counts come close; only the true one matches to
    # float32 precision. Take the closest, and stop early once it is exact.
    cell.reset(seed)
    best, best_error = None, STATE_TOLERANCE
    for n, state in enumerate(_idle_steps(cell, ik)):
        error = np.abs(state - first_state).max()
        if error < best_error:
            best, best_error = n, error
            if error < EXACT:
                break
        if n >= limit:
            break
    return best


def replay_episode(
    cell: Cell, seed: int, actions: np.ndarray, preroll: int = 0, ik: IKController | None = None
) -> tuple[np.ndarray, bool]:
    """Replay `actions` from the scene of `seed`, after `preroll` idle steps.

    Returns the states seen and the outcome."""
    obs = cell.reset(seed)
    if preroll:
        idle = _idle_steps(cell, ik or IKController(cell.model))
        for _ in range(preroll + 1):
            next(idle)
        obs = cell.observe()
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

    frames = load_frames(args.root, columns=("observation.state", "action"))
    episodes = read_episodes(args.root)
    matches = prerolled = 0
    with Cell() as cell:
        cell.render = lambda camera: np.zeros((1, 1, 3), np.uint8)  # images not needed here
        ik = IKController(cell.model)
        for ep in episodes:
            rows = frames[frames.episode_index == ep["episode_index"]]
            actions = np.stack(rows["action"].to_numpy()).astype(np.float32)
            recorded = np.stack(rows["observation.state"].to_numpy())
            preroll = 0
            replayed, success = replay_episode(cell, ep["seed"], actions)
            if np.abs(replayed[0] - recorded[0]).max() >= STATE_TOLERANCE:
                # The scene moved on before recording started; find out by how much.
                found = find_preroll(cell, ik, ep["seed"], recorded[0])
                if found is not None:
                    preroll = found
                    replayed, success = replay_episode(cell, ep["seed"], actions, preroll, ik)
                    prerolled += 1
                    # Once the arm has settled, neighbouring counts look the same at the first
                    # frame; if the full replay drifts, try them and keep the best.
                    if np.abs(replayed - recorded).max() >= STATE_TOLERANCE:
                        for n in range(max(0, found - PREROLL_SEARCH), found + PREROLL_SEARCH + 1):
                            trial, trial_success = replay_episode(cell, ep["seed"], actions, n, ik)
                            if np.abs(trial - recorded).max() < np.abs(replayed - recorded).max():
                                preroll, replayed, success = n, trial, trial_success
            error = float(np.abs(replayed - recorded).max())
            ok = error < STATE_TOLERANCE and success == ep["success"]
            matches += ok
            note = " (recovered the wait before recording)" if preroll else ""
            print(
                f"episode {ep['episode_index']:3d}  seed {ep['seed']:5d}  "
                f"max state error {error:.1e}  recorded {'success' if ep['success'] else 'fail'}"
                f"  replayed {'success' if success else 'fail'}  {'OK' if ok else 'MISMATCH'}{note}"
            )

    rate = matches / len(episodes)
    print(f"\n{matches}/{len(episodes)} episodes reproduce exactly ({rate:.0%}).")
    if prerolled:
        print(f"{prerolled} recorded after a wait in a running simulation; the wait was recovered.")
    result = {"episodes": len(episodes), "reproduced": matches, "idle_start_recovered": prerolled}
    (args.root / "meta" / "rdp_replay.json").write_text(json.dumps(result, indent=2))
    sys.exit(0 if rate >= args.min_match else 1)


if __name__ == "__main__":
    main()
