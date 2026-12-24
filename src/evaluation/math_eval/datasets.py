"""Local dataset adapters for the math evaluation harness.

The harness never downloads anything on its own. Convert a public benchmark to
the small JSONL schema below once, then pass the file to ``scripts/eval_math.py``:

    {"id": "gsm8k-0", "question": "...", "answer": "#### 42",
     "dataset": "gsm8k", "meta": {"split": "test"}}

Supported source fields (first non-empty wins):
  question: question | problem | prompt | input | query
  answer:   answer | final_answer | ground_truth | target | label | solution

The ``solution`` fallback is intentional: MATH's official files store the final
answer inside the full solution as ``\\boxed{...}``, and ``extract_prediction``
knows how to find it.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

logger = logging.getLogger(__name__)

_QUESTION_KEYS = ("question", "problem", "prompt", "input", "query")
_ANSWER_KEYS = ("answer", "final_answer", "ground_truth", "target", "label", "solution")
_ID_KEYS = ("id", "question_id", "problem_id", "unique_id", "uid")


@dataclass(frozen=True)
class MathItem:
    id: str
    question: str
    answer: str
    dataset: str = ""
    meta: dict = field(default_factory=dict)


def _first(raw: dict, keys: Iterable[str]) -> str:
    for key in keys:
        value = raw.get(key)
        if value is None:
            continue
        if isinstance(value, (dict, list)):
            continue
        text = str(value).strip()
        if text:
            return text
    return ""


def adapt_item(raw: dict, dataset: str = "", index: int = 0) -> MathItem:
    """Normalize one raw record into ``MathItem``."""
    if not isinstance(raw, dict):
        raise ValueError(f"item {index}: expected an object, got {type(raw).__name__}")

    question = _first(raw, _QUESTION_KEYS)
    answer = _first(raw, _ANSWER_KEYS)
    if not question:
        raise ValueError(f"item {index}: missing question field")
    if not answer:
        raise ValueError(f"item {index}: missing answer field")

    item_id = _first(raw, _ID_KEYS) or f"{dataset or 'math'}-{index}"
    meta = {
        key: value for key, value in raw.items()
        if key not in {*_QUESTION_KEYS, *_ANSWER_KEYS, *_ID_KEYS}
    }
    return MathItem(
        id=item_id,
        question=question,
        answer=answer,
        dataset=(dataset or str(raw.get("dataset") or "")).strip(),
        meta=meta,
    )


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
    return rows


def _read_json(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("items", "data", "questions", "problems"):
            value = data.get(key)
            if isinstance(value, list):
                return value
    raise ValueError(
        f"{path}: expected a JSON array, or an object with one of "
        f"items/data/questions/problems as an array"
    )


def load_items(
    path: str | Path,
    *,
    dataset: str = "",
    limit: int | None = None,
    offset: int = 0,
) -> list[MathItem]:
    """Load a local JSON/JSONL math dataset.

    Raises with the source line/item number on malformed rows, because a silent
    skip turns into a misleading accuracy denominator.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"dataset not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        rows = _read_jsonl(path)
    elif suffix == ".json":
        rows = _read_json(path)
    else:
        raise ValueError(f"{path}: expected .json or .jsonl, got {suffix!r}")

    items: list[MathItem] = []
    seen: dict[str, int] = {}
    for idx, raw in enumerate(rows):
        item = adapt_item(raw, dataset=dataset, index=idx)
        if item.id in seen:
            seen[item.id] += 1
            item = MathItem(
                id=f"{item.id}#{seen[item.id]}",
                question=item.question,
                answer=item.answer,
                dataset=item.dataset,
                meta=item.meta,
            )
        else:
            seen[item.id] = 0
        items.append(item)

    if offset:
        items = items[offset:]
    if limit is not None:
        items = items[: max(0, limit)]
    logger.info("Loaded %d math items from %s (dataset=%s)", len(items), path, dataset or "auto")
    return items


def write_template(path: str | Path) -> None:
    """Write a tiny schema example — useful before real datasets are present."""
    path = Path(path)
    example = {
        "id": "example-1",
        "question": "小明有 3 个苹果，又买了 2 个，一共有几个？",
        "answer": "5",
        "dataset": "example",
        "meta": {},
    }
    path.write_text(json.dumps(example, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
