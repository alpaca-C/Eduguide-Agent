"""Build the two level-targeted math subsets used for the 2026-11-03 run.

- ``math500_strat_100.jsonl``: 20 items per MATH-500 difficulty level (1-5).
- ``scibench_math_70.jsonl``: calculus / differential equations / statistics
  from SciBench, proportionally sampled to 70, figure-dependent items removed.

Both use a fixed seed so the selection is reproducible.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "eval" / "math"
RAW_SCIBENCH = DATA / "raw" / "scibench"
SEED = 42


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{path.relative_to(ROOT)}: {len(rows)} items")


def build_math500() -> None:
    rows = [
        json.loads(line)
        for line in (DATA / "math500.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_level: dict[int, list[dict]] = {}
    for row in rows:
        level = int((row.get("meta") or {}).get("level") or 0)
        by_level.setdefault(level, []).append(row)

    rng = random.Random(SEED)
    picked: list[dict] = []
    for level in sorted(by_level):
        pool = by_level[level]
        count = min(20, len(pool))
        picked.extend(rng.sample(pool, count))
    picked.sort(key=lambda r: r["id"])
    _write_jsonl(DATA / "math500_strat_100.jsonl", picked)


def _is_figure_dependent(text: str) -> bool:
    low = (text or "").lower()
    return any(word in low for word in ("figure", "shown", "image"))


_UNIT_SCALE_RE = re.compile(r"10\s*\^\s*\{?\s*([-+]?\d+)\s*\}?")


def _scaled_answer(answer: str, unit: str) -> str:
    """Apply a unit prefix to SciBench's numeric gold.

    SciBench stores ``answer_number="1.19"`` with ``unit="10^{-4} cm^3/s"``;
    the actual answer is 1.19e-4. A unit of ``%`` similarly means the number is
    a percentage (7.25 → 0.0725). Keeping the raw number would either reject a
    correct model answer or (worse) accept it by matching the mantissa.
    """
    try:
        value = float(answer)
    except ValueError:
        return answer
    if "%" in (unit or ""):
        value /= 100.0
    match = _UNIT_SCALE_RE.search(unit or "")
    if match:
        value *= 10 ** int(match.group(1))
    return format(value, ".12g")


def build_scibench() -> None:
    domains = ["calculus", "diff", "stat"]
    pools: dict[str, list[dict]] = {}
    for domain in domains:
        raw = json.loads((RAW_SCIBENCH / f"{domain}.json").read_text(encoding="utf-8"))
        kept = []
        for item in raw:
            text = item.get("problem_text") or ""
            answer = (item.get("answer_number") or "").strip()
            if not text or not answer or _is_figure_dependent(text):
                continue
            problem_id = (item.get("problemid") or "").strip().replace(" ", "_")
            kept.append({
                "id": f"scibench-{domain}-{problem_id}",
                "question": text.strip(),
                "answer": _scaled_answer(answer, item.get("unit") or ""),
                "dataset": "scibench",
                "meta": {
                    "source": domain,
                    "problemid": (item.get("problemid") or "").strip(),
                    "unit": (item.get("unit") or "").strip(),
                    "answer_latex": (item.get("answer_latex") or "").strip(),
                    "answer_number_raw": answer,
                },
            })
        pools[domain] = kept

    total = sum(len(pool) for pool in pools.values())
    target = 70
    allocations = {
        domain: round(len(pool) / total * target) for domain, pool in pools.items()
    }
    # Rounding can miss the target by one; adjust the largest pool.
    diff = target - sum(allocations.values())
    if diff:
        largest = max(pools, key=lambda d: len(pools[d]))
        allocations[largest] += diff

    rng = random.Random(SEED)
    picked: list[dict] = []
    for domain in domains:
        pool = pools[domain]
        picked.extend(rng.sample(pool, allocations[domain]))
    picked.sort(key=lambda r: r["id"])

    for domain in domains:
        print(f"  {domain}: pool={len(pools[domain])}, picked={allocations[domain]}")
    _write_jsonl(DATA / "scibench_math_70.jsonl", picked)


if __name__ == "__main__":
    build_math500()
    build_scibench()
