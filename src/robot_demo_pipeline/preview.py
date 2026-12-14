"""Render a grid of randomized layouts: one column per seed, one row per camera.

rdp-preview --seeds 0 1 2 3 --out docs/media/cell_preview.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from .cell import CAMERAS, Cell


def render_grid(seeds: list[int]) -> np.ndarray:
    with Cell() as cell:
        columns = []
        for seed in seeds:
            obs = cell.reset(seed)
            columns.append(np.concatenate([obs[cam] for cam in CAMERAS], axis=0))
    return np.concatenate(columns, axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--out", type=Path, default=Path("docs/media/cell_preview.png"))
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(render_grid(args.seeds)).save(args.out)
    print(f"Saved {args.out} (rows: {', '.join(CAMERAS)}; columns: seeds {args.seeds})")


if __name__ == "__main__":
    main()
