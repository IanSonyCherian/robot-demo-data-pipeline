"""Render the README images.

`rdp-preview` writes docs/media/cell_preview.png (4 layouts x 2 cameras).
`rdp-preview --demo-gif 5` also writes docs/media/scripted_demo.gif (the episode of seed 5).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from .cell import CAMERAS, Cell

MEDIA = Path("docs/media")


def render_grid(seeds: list[int]) -> np.ndarray:
    """One column per seed, one row per camera."""
    with Cell() as cell:
        columns = []
        for seed in seeds:
            obs = cell.reset(seed)
            columns.append(np.concatenate([obs[cam] for cam in CAMERAS], axis=0))
    return np.concatenate(columns, axis=1)


def render_demo_gif(seed: int, out: Path, every: int = 2) -> int:
    """A scripted episode, both cameras side by side. Returns the number of GIF frames."""
    from .collect import scripted_episode
    from .control import IKController
    from .expert import ScriptedExpert

    frames: list[Image.Image] = []
    with Cell() as cell:
        ik, expert = IKController(cell.model), ScriptedExpert()

        def keep(obs: dict, _action: np.ndarray) -> None:
            if len(frames) * every <= obs["time"][0] * cell.config.control_hz:
                frames.append(Image.fromarray(np.concatenate([obs[c] for c in CAMERAS], axis=1)))

        scripted_episode(cell, ik, expert, seed, on_frame=keep)
        duration_ms = round(1000 * every / cell.config.control_hz)

    # One palette for the whole GIF, built from frames across the episode, so colours
    # stay true and don't flicker between frames.
    sample = frames[:: max(1, len(frames) // 8)]
    mosaic = Image.new("RGB", (frames[0].width, frames[0].height * len(sample)))
    for i, frame in enumerate(sample):
        mosaic.paste(frame, (0, i * frame.height))
    palette = mosaic.quantize(colors=256)
    gif = [frame.quantize(palette=palette) for frame in frames]
    gif[0].save(out, save_all=True, append_images=gif[1:], duration=duration_ms, loop=0)
    return len(frames)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render the README images.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--demo-gif", type=int, metavar="SEED", help="also render a demo GIF")
    args = parser.parse_args()

    MEDIA.mkdir(parents=True, exist_ok=True)
    Image.fromarray(render_grid(args.seeds)).save(MEDIA / "cell_preview.png")
    print(f"Saved {MEDIA / 'cell_preview.png'} (columns: seeds {args.seeds})")
    if args.demo_gif is not None:
        n = render_demo_gif(args.demo_gif, MEDIA / "scripted_demo.gif")
        print(f"Saved {MEDIA / 'scripted_demo.gif'} ({n} frames, seed {args.demo_gif})")


if __name__ == "__main__":
    main()
