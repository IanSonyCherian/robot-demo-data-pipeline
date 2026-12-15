"""How varied is the dataset, and what should be recorded next?

Two complementary views:

1. **What the robot saw** (PyTorch). A pretrained ResNet-18 turns sampled frames of
   both cameras into a 1024-number embedding per episode. From those:
   - the Vendi score: the effective number of distinct episodes (1 = all the same,
     N = all completely different; Friedman & Dieng, 2023),
   - near-duplicates: pairs of episodes that look almost the same,
   - novelty: how different each episode is from its closest neighbour.

2. **What the scene was** (ground truth). Every episode stores the layout it was
   recorded in, so coverage is exact: the cube's start area is split into a 4 x 4
   grid and its grasp angle into 3 bins, and coverage is the share of those 48
   situations that have at least one accepted demo. Seeds whose layouts fall into
   the empty situations are proposed as the next demos to record.

The two are cross-checked: if the embeddings mean anything, episodes recorded in
nearby layouts should have nearby embeddings (reported as a rank correlation).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .cell import CAMERAS, TARGET, Cell, CellConfig, Layout
from .control import grasp_yaw
from .episodes import Episode, load_episode
from .recorder import read_episodes

FRAMES_PER_EPISODE = 8
POSITION_BINS = 4  # per axis
YAW_BINS = 3  # over the grasp angle range [-45°, 45°)
DUPLICATE_SIMILARITY = 0.995
# Kernel scale for the Vendi score, in cosine distance. Fixed, not fitted to the data, so
# scores are comparable across datasets: a pair 0.01 apart counts as 37 % "the same".
# For reference, different scenes in this cell are 0.015-0.035 apart; re-recordings of
# one scene with the same motion are < 0.001 apart.
VENDI_SCALE = 0.01
EMBEDDINGS_FILE = "meta/rdp_embeddings.npz"
REPORT_FILE = "meta/rdp_diversity.json"
MODEL_NAME = "resnet18-imagenet1k-v1"
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ------------------------------------------------------------------ embeddings


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_encoder(pretrained: bool = True, device: torch.device | None = None) -> torch.nn.Module:
    """ResNet-18 without its classification layer: image -> 512 features."""
    from torchvision.models import ResNet18_Weights, resnet18

    torch.manual_seed(0)  # only matters without pretrained weights (tests)
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    model.fc = torch.nn.Identity()
    return model.eval().to(device or pick_device())


@torch.no_grad()
def embed_episode(
    model: torch.nn.Module, ep: Episode, frames: int = FRAMES_PER_EPISODE
) -> np.ndarray:
    """One unit-length vector per episode: mean frame features of each camera, joined."""
    device = next(model.parameters()).device
    index = np.linspace(0, ep.num_frames - 1, frames).round().astype(int)
    parts = []
    for cam in CAMERAS:
        x = torch.from_numpy(ep.images[cam][index]).permute(0, 3, 1, 2).float() / 255.0
        x = ((x - IMAGENET_MEAN) / IMAGENET_STD).to(device)
        features = model(x).mean(dim=0)
        parts.append(torch.nn.functional.normalize(features, dim=0))
    joined = torch.cat(parts)
    return torch.nn.functional.normalize(joined, dim=0).cpu().numpy()


def episode_embeddings(root: Path, indices: list[int], model: torch.nn.Module) -> np.ndarray:
    """Embeddings for `indices`, reusing meta/rdp_embeddings.npz where possible."""
    path = Path(root) / EMBEDDINGS_FILE
    cache: dict[int, np.ndarray] = {}
    if path.exists():
        stored = np.load(path, allow_pickle=False)
        if str(stored["model"]) == MODEL_NAME:
            cache = dict(zip(stored["index"].tolist(), stored["embedding"], strict=True))
    for i in indices:
        if i not in cache:
            cache[i] = embed_episode(model, load_episode(root, i))
            print(f"  embedded episode {i}")
    keys = sorted(cache)
    np.savez(
        path, index=np.array(keys), embedding=np.stack([cache[k] for k in keys]), model=MODEL_NAME
    )
    return np.stack([cache[i] for i in indices])


# --------------------------------------------------------------------- metrics


def similarity(embeddings: np.ndarray) -> np.ndarray:
    """Cosine similarity between unit-length episode embeddings."""
    return np.clip(embeddings @ embeddings.T, -1.0, 1.0)


def vendi_score(sim: np.ndarray, scale: float = VENDI_SCALE) -> float:
    """Effective number of distinct items: exp(entropy of the eigenvalues of K / n).

    K = exp(-(1 - cosine) / scale) is a Gaussian kernel on unit vectors: positive
    semi-definite with ones on the diagonal, as the Vendi score requires.
    """
    n = len(sim)
    if n == 0:
        return 0.0
    kernel = np.exp(-(1.0 - sim) / scale)
    eigenvalues = np.clip(np.linalg.eigvalsh(kernel / n), 0.0, None)
    eigenvalues = eigenvalues[eigenvalues > 1e-12]
    return float(np.exp(-np.sum(eigenvalues * np.log(eigenvalues))))


def near_duplicates(
    sim: np.ndarray, threshold: float = DUPLICATE_SIMILARITY
) -> list[tuple[int, int, float]]:
    """Pairs (i, j, similarity) of rows that are almost identical, most similar first."""
    i, j = np.triu_indices(len(sim), k=1)
    keep = sim[i, j] > threshold
    pairs = sorted(zip(i[keep], j[keep], sim[i, j][keep], strict=True), key=lambda p: -p[2])
    return [(int(a), int(b), float(s)) for a, b, s in pairs]


def novelty(sim: np.ndarray) -> np.ndarray:
    """1 - similarity to the closest other episode (higher = more unusual)."""
    masked = sim.copy()
    np.fill_diagonal(masked, -np.inf)
    return 1.0 - masked.max(axis=1)


def rank_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation."""
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


# -------------------------------------------------------------------- coverage


@dataclass(frozen=True)
class Situation:
    """A cell of the coverage grid: cube start column, row, and grasp-angle bin."""

    x: int
    y: int
    yaw: int


def situation(layout: dict | Layout, config: CellConfig) -> Situation:
    layout = layout.to_dict() if isinstance(layout, Layout) else layout
    x, y, yaw = layout["object_xy_yaw"][TARGET]

    def bin_of(value: float, low: float, high: float, bins: int) -> int:
        return int(np.clip((value - low) / (high - low) * bins, 0, bins - 1))

    return Situation(
        bin_of(x, *config.spawn_x, POSITION_BINS),
        bin_of(y, *config.spawn_y, POSITION_BINS),
        bin_of(grasp_yaw(yaw), -np.pi / 4, np.pi / 4, YAW_BINS),
    )


ALL_SITUATIONS = [
    Situation(x, y, a)
    for x in range(POSITION_BINS)
    for y in range(POSITION_BINS)
    for a in range(YAW_BINS)
]


def suggest_seeds(
    cell: Cell, covered: set[Situation], first_seed: int, count: int, search: int = 5000
) -> list[tuple[int, Layout]]:
    """Unused seeds whose layouts land in situations no accepted demo covers yet."""
    missing = {s for s in ALL_SITUATIONS if s not in covered}
    found: dict[Situation, tuple[int, Layout]] = {}
    for seed in range(first_seed, first_seed + search):
        layout = cell.sample_layout(seed)
        s = situation(layout, cell.config)
        if s in missing and s not in found:
            found[s] = (seed, layout)
            if len(found) == min(count, len(missing)):
                break
    return sorted(found.values(), key=lambda p: p[0])


def random_episodes_to_cover_all(
    cell: Cell, covered: set[Situation], first_seed: int, limit: int = 5000
) -> int | None:
    """How many more episodes, recorded seed after seed, until every situation is covered."""
    seen = set(covered)
    for n, seed in enumerate(range(first_seed, first_seed + limit), start=1):
        seen.add(situation(cell.sample_layout(seed), cell.config))
        if len(seen) == len(ALL_SITUATIONS):
            return n
    return None


# ------------------------------------------------------------------------ main


def analyse(root: Path, include_rejected: bool, suggest: int, pretrained: bool = True) -> dict:
    root = Path(root)
    episodes = read_episodes(root)
    quality_path = root / "meta" / "rdp_quality.jsonl"
    if not include_rejected and quality_path.exists():
        with open(quality_path) as f:
            accepted = {r["episode_index"] for r in map(json.loads, f) if r["accepted"]}
        episodes = [e for e in episodes if e["episode_index"] in accepted]
    if len(episodes) < 2:
        raise SystemExit("need at least 2 episodes to measure diversity")

    print(f"Embedding {len(episodes)} episodes with ResNet-18 on {pick_device()} ...")
    indices = [e["episode_index"] for e in episodes]
    emb = episode_embeddings(root, indices, load_encoder(pretrained))
    sim = similarity(emb)

    with Cell() as cell:
        config = cell.config
        covered = {situation(e["layout"], config) for e in episodes}
        next_seed = max(e["seed"] for e in read_episodes(root)) + 1
        suggestions = suggest_seeds(cell, covered, next_seed, suggest) if suggest else []
        random_needed = random_episodes_to_cover_all(cell, covered, next_seed)

    cube = np.array([e["layout"]["object_xy_yaw"][TARGET][:2] for e in episodes])
    iu = np.triu_indices(len(episodes), k=1)
    layout_distance = np.linalg.norm(cube[:, None] - cube[None], axis=-1)[iu]
    embedding_distance = (1.0 - sim)[iu]

    sources = sorted({e["source"] for e in episodes})
    by_source = {}
    for source in sources:
        rows = [k for k, e in enumerate(episodes) if e["source"] == source]
        by_source[source] = {
            "episodes": len(rows),
            "vendi": round(vendi_score(sim[np.ix_(rows, rows)]), 2) if len(rows) > 1 else None,
            "situations_covered": len({situation(episodes[k]["layout"], config) for k in rows}),
            "mean_duration_s": round(float(np.mean([episodes[k]["duration_s"] for k in rows])), 1),
        }

    nov = novelty(sim)
    report = {
        "episodes": len(episodes),
        "only_accepted": not include_rejected and quality_path.exists(),
        "vendi": round(vendi_score(sim), 2),
        "near_duplicates": [
            {"episodes": [indices[a], indices[b]], "similarity": round(s, 3)}
            for a, b, s in near_duplicates(sim)
        ],
        "most_novel": [indices[k] for k in np.argsort(-nov)[:5]],
        "least_novel": [indices[k] for k in np.argsort(nov)[:5]],
        "situations_covered": len(covered),
        "situations_total": len(ALL_SITUATIONS),
        "embedding_vs_layout_rank_correlation": round(
            rank_correlation(embedding_distance, layout_distance), 2
        ),
        "by_source": by_source,
        "suggested_seeds": [seed for seed, _ in suggestions],
        "to_cover_all": {
            "targeted_episodes": len(ALL_SITUATIONS) - len(covered),
            "random_episodes": random_needed,
        },
        "model": MODEL_NAME if pretrained else "resnet18-random",
    }
    report["_plot"] = {
        "cube": cube,
        "sources": [e["source"] for e in episodes],
        "embedding": emb,
        "suggested": [layout.object_xy_yaw[TARGET][:2] for _, layout in suggestions],
        "covered": covered,
        "config": config,
    }
    return report


def print_report(r: dict) -> None:
    scope = "accepted" if r["only_accepted"] else "all"
    print(f"\nDiversity of {r['episodes']} {scope} episodes")
    print(f"  Vendi score (effective distinct episodes): {r['vendi']:.1f} of {r['episodes']}")
    print(
        f"  Situations covered: {r['situations_covered']}/{r['situations_total']}"
        " (cube cell x grasp angle)"
    )
    print(
        f"  Near-duplicate pairs (similarity > {DUPLICATE_SIMILARITY}): {len(r['near_duplicates'])}"
    )
    for d in r["near_duplicates"][:5]:
        print(f"    episodes {d['episodes'][0]} and {d['episodes'][1]}: {d['similarity']:.3f}")
    print(
        "  Embedding distance vs layout distance: rank correlation "
        f"{r['embedding_vs_layout_rank_correlation']:+.2f}"
    )
    print("  By source:")
    for source, s in r["by_source"].items():
        vendi = f"Vendi {s['vendi']:.1f}" if s["vendi"] is not None else "Vendi n/a"
        print(
            f"    {source:9s} {s['episodes']:3d} episodes  {vendi}  "
            f"{s['situations_covered']:2d} situations  {s['mean_duration_s']:4.1f} s on average"
        )
    need = r["to_cover_all"]
    print(
        f"  To cover all {r['situations_total']} situations: {need['targeted_episodes']} targeted "
        f"episodes, or about {need['random_episodes']} recorded seed after seed"
    )
    if r["suggested_seeds"]:
        seeds = " ".join(map(str, r["suggested_seeds"]))
        print(f"\nRecord next (each fills an uncovered situation):\n  rdp-collect --seeds {seeds}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure dataset diversity and plan the next demos."
    )
    parser.add_argument("--root", type=Path, default=Path("data/pick_cube"))
    parser.add_argument(
        "--include-rejected", action="store_true", help="also use rejected episodes"
    )
    parser.add_argument("--suggest", type=int, default=10, help="how many seeds to propose")
    parser.add_argument("--plot", type=Path, default=Path("docs/media/diversity.png"))
    args = parser.parse_args()

    report = analyse(args.root, args.include_rejected, args.suggest)
    plot_data = report.pop("_plot")
    print_report(report)
    (args.root / REPORT_FILE).write_text(json.dumps(report, indent=2))
    from .diversity_plot import plot

    args.plot.parent.mkdir(parents=True, exist_ok=True)
    plot(report, plot_data, args.plot)
    print(f"\nReport: {args.root / REPORT_FILE}\nFigure: {args.plot}")


if __name__ == "__main__":
    main()
