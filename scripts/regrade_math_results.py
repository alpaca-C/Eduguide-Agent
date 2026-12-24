"""Re-grade saved math-eval answers after a deterministic-grader fix.

The harness stores every raw answer, so a grader change can be applied offline
without paying for another model run. This rewrites ``extracted``,
``gold_extracted``, ``correct`` and ``grade_method`` in the JSONL, then rebuilds
the summary from the same records.

Usage:
    python scripts/regrade_math_results.py data/eval/math_results/foo.jsonl [...]
    python scripts/regrade_math_results.py results.jsonl \
        --gold-from data/eval/math/scibench_math_70.jsonl

``--gold-from`` is for dataset-conversion fixes (e.g. applying a SciBench
power-of-ten unit prefix); without it the stored gold is used.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.math_eval.answers import grade_answer  # noqa: E402
from src.evaluation.math_eval.runner import summarize  # noqa: E402


def _load_items(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _load_gold(path: Path) -> dict[str, str]:
    return {str(item["id"]): str(item.get("answer") or "") for item in _load_items(path)}


def _load_units(path: Path) -> dict[str, str]:
    units: dict[str, str] = {}
    for item in _load_items(path):
        meta = item.get("meta") or {}
        nested = meta.get("meta") if isinstance(meta, dict) else {}
        units[str(item["id"])] = str(
            (nested or {}).get("unit") or (meta or {}).get("unit") or ""
        )
    return units


def regrade(path: Path, gold_from: Path | None = None) -> None:
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    gold_map = _load_gold(gold_from) if gold_from else {}
    unit_map = _load_units(gold_from) if gold_from else {}
    changed = 0
    for record in records:
        if record.get("item_id") in gold_map:
            record["gold"] = gold_map[record["item_id"]]
        unit = unit_map.get(record.get("item_id"), "")
        record["unit"] = unit
        grade = grade_answer(
            record.get("answer") or "",
            record.get("gold") or "",
            record.get("dataset") or "auto",
            unit,
        )
        if record.get("correct") != grade.correct:
            changed += 1
        record["extracted"] = grade.predicted
        record["gold_extracted"] = grade.gold
        record["correct"] = grade.correct
        record["grade_method"] = grade.method

    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
        encoding="utf-8",
    )

    summary = summarize(records)
    summary_path = path.with_suffix(".summary.json")
    if summary_path.exists():
        old = json.loads(summary_path.read_text(encoding="utf-8"))
        if "config" in old:
            summary["config"] = old["config"]
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"{path}: {len(records)} records, {changed} changed")
    for system, row in summary["by_system"].items():
        print(f"  {system:<12} {row['correct']}/{row['n']} = {row['accuracy']:.2%}")


if __name__ == "__main__":
    args = sys.argv[1:]
    gold_from = None
    if "--gold-from" in args:
        index = args.index("--gold-from")
        gold_from = Path(args[index + 1])
        del args[index:index + 2]
    for arg in args:
        regrade(Path(arg), gold_from=gold_from)
