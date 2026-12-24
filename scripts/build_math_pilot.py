"""Build the 40-item pilot for the simplified Planner prompt.

- ``math500_pilot_20.jsonl``: 4 items per MATH-500 difficulty level (1-5).
- ``scibench_pilot_20.jsonl``: 20 items from the existing SciBench 70 subset,
  proportionally sampled by source (calculus / diff / statistics).

Both are drawn from the already-evaluated subsets, so every pilot item has a
baseline row from the 100/70 runs. Fixed seed for reproducibility.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "eval" / "math"
SEED = 42


def _read(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{path.relative_to(ROOT)}: {len(rows)} items")


def build_math500() -> None:
    rows = _read(DATA / "math500_strat_100.jsonl")
    by_level: dict[int, list[dict]] = {}
    for row in rows:
        level = int((row.get("meta") or {}).get("level") or 0)
        by_level.setdefault(level, []).append(row)

    rng = random.Random(SEED)
    picked: list[dict] = []
    for level in sorted(by_level):
        picked.extend(rng.sample(by_level[level], min(4, len(by_level[level]))))
    picked.sort(key=lambda r: r["id"])
    _write(DATA / "math500_pilot_20.jsonl", picked)


def build_scibench() -> None:
    rows = _read(DATA / "scibench_math_70.jsonl")
    by_source: dict[str, list[dict]] = {}
    for row in rows:
        source = (row.get("meta") or {}).get("source") or ""
        by_source.setdefault(source, []).append(row)

    total = len(rows)
    allocations = {
        source: round(len(pool) / total * 20)
        for source, pool in by_source.items()
    }
    diff = 20 - sum(allocations.values())
    if diff:
        largest = max(by_source, key=lambda s: len(by_source[s]))
        allocations[largest] += diff

    rng = random.Random(SEED)
    picked: list[dict] = []
    for source in sorted(by_source):
        pool = by_source[source]
        picked.extend(rng.sample(pool, allocations[source]))
    picked.sort(key=lambda r: r["id"])

    for source in sorted(by_source):
        print(f"  {source}: pool={len(by_source[source])}, picked={allocations[source]}")
    _write(DATA / "scibench_pilot_20.jsonl", picked)


if __name__ == "__main__":
    build_math500()
    build_scibench()
