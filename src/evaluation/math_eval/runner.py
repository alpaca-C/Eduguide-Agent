"""Run math-eval arms over a local dataset and write auditable JSONL + summary."""

from __future__ import annotations

import asyncio
import json
import logging
import statistics
import time
from pathlib import Path
from typing import Any, Callable, Iterable

from ...config import Configuration
from .answers import extract_prediction, grade_answer
from .arms import ArmResult, build_arm
from .datasets import MathItem

logger = logging.getLogger(__name__)

ArmFactory = Callable[[str], Any]


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))
    return ordered[idx]


def _record(
    *,
    system: str,
    item: MathItem,
    result: ArmResult,
) -> dict:
    meta = item.meta or {}
    nested = meta.get("meta") if isinstance(meta.get("meta"), dict) else {}
    unit = str(nested.get("unit") or meta.get("unit") or "")
    grade = grade_answer(result.answer, item.answer, item.dataset or "auto", unit)
    return {
        "item_id": item.id,
        "dataset": item.dataset,
        "question": item.question,
        "gold": item.answer,
        "unit": unit,
        "system": system,
        "answer": result.answer,
        "extracted": grade.predicted,
        "gold_extracted": grade.gold,
        "correct": grade.correct,
        "grade_method": grade.method,
        "success": result.success,
        "error": result.error,
        "rounds": result.rounds,
        "llm_calls": result.llm_calls,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "tool_calls": result.tool_calls,
        "latency_ms": round(result.latency_ms, 1),
        "metadata": result.metadata,
        "trace": result.trace,
        "timestamp": time.time(),
    }


def _error_record(system: str, item: MathItem, error: str) -> dict:
    return {
        "item_id": item.id,
        "dataset": item.dataset,
        "question": item.question,
        "gold": item.answer,
        "system": system,
        "answer": "",
        "extracted": "",
        "gold_extracted": extract_prediction(item.answer, item.dataset),
        "correct": False,
        "grade_method": "none",
        "success": False,
        "error": error,
        "rounds": 0,
        "llm_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "tool_calls": 0,
        "latency_ms": 0.0,
        "metadata": {},
        "trace": [],
        "timestamp": time.time(),
    }


def _summarize_group(rows: list[dict]) -> dict:
    n = len(rows)
    correct = sum(1 for r in rows if r["correct"])
    latencies = [r["latency_ms"] for r in rows if r["success"]]
    tokens = [r["prompt_tokens"] + r["completion_tokens"] for r in rows]
    return {
        "n": n,
        "correct": correct,
        "accuracy": round(correct / n, 4) if n else 0.0,
        "errors": sum(1 for r in rows if not r["success"]),
        "empty_answers": sum(1 for r in rows if not r["answer"]),
        "avg_latency_ms": round(statistics.mean(latencies), 1) if latencies else 0.0,
        "p50_latency_ms": round(statistics.median(latencies), 1) if latencies else 0.0,
        "p95_latency_ms": round(_p95(latencies), 1),
        "avg_rounds": round(statistics.mean([r["rounds"] for r in rows]), 2) if n else 0.0,
        "avg_llm_calls": round(statistics.mean([r["llm_calls"] for r in rows]), 2) if n else 0.0,
        "avg_tool_calls": round(statistics.mean([r["tool_calls"] for r in rows]), 2) if n else 0.0,
        "avg_tokens": round(statistics.mean(tokens), 1) if tokens else 0.0,
        "grade_methods": _counts(r["grade_method"] for r in rows),
    }


def _counts(values: Iterable[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for value in values:
        out[value] = out.get(value, 0) + 1
    return out


def summarize(records: list[dict]) -> dict:
    systems = sorted({r["system"] for r in records})
    datasets = sorted({r["dataset"] or "auto" for r in records})
    by_system = {
        system: _summarize_group([r for r in records if r["system"] == system])
        for system in systems
    }
    by_dataset = {
        system: {
            dataset: _summarize_group([
                r for r in records
                if r["system"] == system and (r["dataset"] or "auto") == dataset
            ])
            for dataset in datasets
        }
        for system in systems
    }
    return {
        "n_records": len(records),
        "systems": systems,
        "datasets": datasets,
        "by_system": by_system,
        "by_dataset": by_dataset,
    }


def format_summary(summary: dict) -> str:
    lines = ["=" * 86, "Math evaluation summary", "=" * 86]
    header = (
        f"{'system':<14} {'n':>4} {'acc':>7} {'err':>4} {'rounds':>7} "
        f"{'llm':>6} {'tools':>6} {'tok':>8} {'p50(s)':>8} {'p95(s)':>8}"
    )
    lines.append(header)
    lines.append("-" * 86)
    for system, row in summary["by_system"].items():
        lines.append(
            f"{system:<14} {row['n']:>4} {row['accuracy']:>7.2%} "
            f"{row['errors']:>4} {row['avg_rounds']:>7.2f} "
            f"{row['avg_llm_calls']:>6.2f} {row['avg_tool_calls']:>6.2f} "
            f"{row['avg_tokens']:>8.0f} {row['p50_latency_ms']/1000:>8.1f} "
            f"{row['p95_latency_ms']/1000:>8.1f}"
        )
    lines.append("")
    lines.append("By dataset:")
    for system, datasets in summary["by_dataset"].items():
        for dataset, row in datasets.items():
            if row["n"] == 0:
                continue
            lines.append(
                f"  {system:<12} {dataset:<12} n={row['n']:<4} "
                f"acc={row['accuracy']:.2%} errors={row['errors']}"
            )
    lines.append("=" * 86)
    return "\n".join(lines)


async def run_eval(
    *,
    items: list[MathItem],
    systems: list[str],
    config: Configuration,
    output: str | Path,
    retrieval: str = "closed",
    closed_book_mode: str = "adapted",
    react_tools: str = "calculator",
    react_steps: int = 5,
    timeout_s: float = 240.0,
    concurrency: int = 1,
    open_context: Any = None,
    arm_factory: ArmFactory | None = None,
) -> dict:
    """Run every item × system, append JSONL, write summary JSON.

    A fresh arm is built per item so concurrent runs cannot share the
    calculating pipeline's per-request mutable state (``_user_id`` etc.).
    """
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    summary_path = output.with_suffix(".summary.json")

    def factory(system: str):
        if arm_factory is not None:
            return arm_factory(system)
        return build_arm(
            system, config,
            retrieval=retrieval,
            closed_book_mode=closed_book_mode,
            react_tools=react_tools,
            react_steps=react_steps,
            open_context=open_context,
        )

    sem = asyncio.Semaphore(max(1, concurrency))
    records: list[dict] = []

    async def run_one(system: str, item: MathItem) -> dict:
        async with sem:
            arm = factory(system)
            try:
                result: ArmResult = await asyncio.wait_for(
                    arm.answer(item.question), timeout=timeout_s,
                )
            except asyncio.TimeoutError:
                return _error_record(system, item, f"TimeoutError: >{timeout_s}s")
            except Exception as exc:  # noqa: BLE001 - one bad item must not stop the run
                logger.exception("math eval item failed: %s / %s", system, item.id)
                return _error_record(system, item, f"{type(exc).__name__}: {exc}")
            return _record(system=system, item=item, result=result)

    tasks = [
        asyncio.create_task(run_one(system, item))
        for item in items
        for system in systems
    ]

    with output.open("w", encoding="utf-8") as fh:
        for task in asyncio.as_completed(tasks):
            record = await task
            records.append(record)
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()
            status = "✓" if record["correct"] else "✗"
            logger.info(
                "[%s] %s/%s %s error=%s",
                record["system"], record["item_id"], record["dataset"],
                status, record["error"][:80],
            )

    summary = summarize(records)
    summary["config"] = {
        "retrieval": retrieval,
        "closed_book_mode": closed_book_mode,
        "react_tools": react_tools,
        "react_steps": react_steps,
        "timeout_s": timeout_s,
        "concurrency": concurrency,
        "model": config.llm_model_id,
        "records_path": str(output),
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def records_from_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
