"""Run the quality gate over a dataset, or prove it works with injected faults.

    rdp-gate                      # check every episode -> meta/rdp_quality.jsonl
    rdp-gate --self-test          # corrupt clean episodes 10 ways, report what is caught

Training code can then load only accepted episodes:
    LeRobotDataset(repo_id, root=root, episodes=accepted_episodes(root))
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from .episodes import load_episode
from .faults import FAULTS
from .quality import CHECK_NAMES, GateConfig, evaluate
from .recorder import read_episodes

QUALITY_FILE = "meta/rdp_quality.jsonl"
SELFTEST_FILE = "meta/rdp_selftest.json"


def run_gate(root: Path, config: GateConfig | None = None) -> list[dict]:
    """Check every episode, print one line each, and write meta/rdp_quality.jsonl."""
    records = []
    for meta in read_episodes(root):
        ep = load_episode(root, meta["episode_index"])
        verdict = evaluate(ep, config)
        record = verdict.to_dict() | {"source": meta["source"], "seed": meta["seed"]}
        records.append(record)
        reasons = "; ".join(f"{c.name}: {c.detail}" for c in verdict.failed)
        status = "ACCEPT" if verdict.accepted else "REJECT"
        print(f"episode {ep.index:3d}  {meta['source']:8s}  {status}  {reasons}")

    with open(Path(root) / QUALITY_FILE, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in records)
    return records


def accepted_episodes(root: Path) -> list[int]:
    """Indices of the episodes that passed the last `rdp-gate` run."""
    with open(Path(root) / QUALITY_FILE) as f:
        return [r["episode_index"] for r in map(json.loads, f) if r["accepted"]]


def self_test(root: Path, episodes: int, config: GateConfig | None = None) -> tuple[int, int]:
    """Inject every fault into clean, successful episodes. Returns (caught, injected)."""
    clean = [m["episode_index"] for m in read_episodes(root) if m["success"]][:episodes]
    if not clean:
        raise SystemExit("no successful episodes to test with")

    false_rejects = []
    caught = Counter()
    for index in clean:
        ep = load_episode(root, index)
        verdict = evaluate(ep, config)
        if not verdict.accepted:
            false_rejects.append((index, [c.name for c in verdict.failed]))
            continue
        for name, (inject, expected) in FAULTS.items():
            failed = {c.name for c in evaluate(inject(ep), config).failed}
            caught[name] += expected in failed

    tested = len(clean) - len(false_rejects)
    print(f"\nClean episodes: {tested}/{len(clean)} accepted")
    for index, checks in false_rejects:
        print(f"  episode {index} rejected by {', '.join(checks)} (not used for fault tests)")
    print(f"\n{'Injected fault':45s} {'Caught by':16s} Detected")
    for name, (_, expected) in FAULTS.items():
        print(f"{name:45s} {expected:16s} {caught[name]}/{tested}")
    total = sum(caught.values())
    print(f"\n{total}/{tested * len(FAULTS)} injected faults detected.")
    result = {
        "clean_episodes": len(clean),
        "clean_accepted": tested,
        "faults": {
            name: {"check": check, "detected": caught[name], "of": tested}
            for name, (_, check) in FAULTS.items()
        },
        "detected": total,
        "injected": tested * len(FAULTS),
    }
    (Path(root) / SELFTEST_FILE).write_text(json.dumps(result, indent=2))
    return total, tested * len(FAULTS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Quality gate for recorded demos.")
    parser.add_argument("--root", type=Path, default=Path("data/pick_cube"))
    parser.add_argument(
        "--self-test", action="store_true", help="measure detection on injected faults"
    )
    parser.add_argument("--episodes", type=int, default=10, help="clean episodes for the self-test")
    args = parser.parse_args()

    if args.self_test:
        caught, injected = self_test(args.root, args.episodes)
        sys.exit(0 if caught == injected else 1)

    records = run_gate(args.root)
    accepted = sum(r["accepted"] for r in records)
    reasons = Counter(name for r in records for name in r["failed_checks"])
    print(f"\n{accepted}/{len(records)} episodes accepted.")
    for name in CHECK_NAMES:
        if reasons[name]:
            print(f"  rejected by {name}: {reasons[name]}")
    print(f"Verdicts written to {args.root / QUALITY_FILE}")


if __name__ == "__main__":
    main()
