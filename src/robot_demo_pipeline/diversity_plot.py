"""The diversity figure for the README: coverage map and embedding map."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .diversity import POSITION_BINS, YAW_BINS, Situation  # noqa: E402

# Reference palette, light mode (categorical slots 1 and 2, validated for scatter).
SOURCE_COLOURS = {"scripted": "#257de0", "teleop": "#f47230"}
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"
COVERED_FILL = "#f2f2f2"


def plot(report: dict, data: dict, out: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": TEXT,
            "axes.labelcolor": TEXT_SECONDARY,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "axes.edgecolor": GRID,
        }
    )
    fig, (ax_map, ax_emb) = plt.subplots(1, 2, figsize=(11, 4.8), dpi=150)
    _coverage_map(ax_map, report, data)
    _embedding_map(ax_emb, report, data)
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def _coverage_map(ax, report: dict, data: dict) -> None:
    config = data["config"]
    (x0, x1), (y0, y1) = config.spawn_x, config.spawn_y
    dx, dy = (x1 - x0) / POSITION_BINS, (y1 - y0) / POSITION_BINS
    covered: set[Situation] = data["covered"]

    # Grid: robot y across, x (distance from the robot) up. Each cell shows how many of
    # its 3 grasp-angle bins have an accepted demo.
    for i in range(POSITION_BINS):
        for j in range(POSITION_BINS):
            n = sum(Situation(i, j, a) in covered for a in range(YAW_BINS))
            left, bottom = y0 + j * dy, x0 + i * dx
            ax.add_patch(
                plt.Rectangle(
                    (left, bottom),
                    dy,
                    dx,
                    facecolor=COVERED_FILL if n else "white",
                    edgecolor=GRID,
                    hatch=None if n else "////",
                    linewidth=1,
                )
            )
            ax.text(
                left + dy - 0.004,
                bottom + 0.004,
                f"{n}/{YAW_BINS}",
                ha="right",
                va="bottom",
                fontsize=7,
                color=TEXT_SECONDARY,
                zorder=5,
                bbox={
                    "boxstyle": "round,pad=0.15",
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.85,
                },
            )

    cube, sources = data["cube"], data["sources"]
    for source, colour in SOURCE_COLOURS.items():
        rows = [k for k, s in enumerate(sources) if s == source]
        if rows:
            ax.scatter(
                cube[rows, 1],
                cube[rows, 0],
                s=40,
                color=colour,
                edgecolor="white",
                linewidth=1.2,
                label=f"{source} ({len(rows)})",
                zorder=3,
            )
    if data["suggested"]:
        sx, sy = np.array(data["suggested"]).T
        ax.scatter(
            sy,
            sx,
            s=70,
            facecolor="none",
            edgecolor=TEXT,
            linewidth=1.4,
            label=f"record next ({len(sx)})",
            zorder=4,
        )

    ax.set_xlim(y0 - 0.01, y1 + 0.01)
    ax.set_ylim(x0 - 0.01, x1 + 0.01)
    ax.set_aspect("equal")
    ax.set_xlabel("cube start y (m)")
    ax.set_ylabel("cube start x (m), away from the robot")
    ax.set_title(
        f"Situations covered: {report['situations_covered']}/{report['situations_total']}\n"
        "cell label = grasp-angle bins with a demo; hatched = no demo",
        fontsize=10,
        loc="left",
        color=TEXT,
    )
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=9)


def _embedding_map(ax, report: dict, data: dict) -> None:
    emb = data["embedding"] - data["embedding"].mean(axis=0)
    _, _, vt = np.linalg.svd(emb, full_matrices=False)
    xy = emb @ vt[:2].T
    for source, colour in SOURCE_COLOURS.items():
        rows = [k for k, s in enumerate(data["sources"]) if s == source]
        if rows:
            ax.scatter(
                xy[rows, 0],
                xy[rows, 1],
                s=40,
                color=colour,
                edgecolor="white",
                linewidth=1.2,
                zorder=3,
            )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("principal component 1")
    ax.set_ylabel("principal component 2")
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.set_title(
        f"What the cameras saw: Vendi score {report['vendi']:.1f}"
        f" of {report['episodes']} episodes\n"
        "ResNet-18 embeddings of both cameras, projected to 2D",
        fontsize=10,
        loc="left",
        color=TEXT,
    )
