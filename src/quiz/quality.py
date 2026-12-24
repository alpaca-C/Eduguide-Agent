"""Parse, validate and dampen LLM-generated questions.

Models return mostly-usable JSON with a few predictable defects: a code
fence, trailing prose, 1-based option indices, duplicate options, an answer
that is not grounded in the chapter.  Everything here is deterministic and
offline — no extra model call — so a bad item is dropped before the user
ever sees it.

The grounding check reuses the knowledge layer's normalization: PDF text
often has spaces between CJK characters, so raw substring checks would
reject correct questions.  Each accepted question is anchored to the chunk
that shares the most 4-grams with it, which supplies the page number.
"""

from __future__ import annotations

import json
import re
from typing import Any

from ..knowledge.textnorm import normalize_cjk

ALLOWED_TYPES = ("single", "multi", "judge", "fill", "short")
ALLOWED_DIFFICULTY = ("easy", "medium", "hard")
MIN_STEM_CHARS = 4
DUPLICATE_THRESHOLD = 0.75
# A shared 4-gram is too weak: "系统负责" appears in any textbook, so a
# question about operating systems passed as grounded in a database chapter.
# Five consecutive characters is the shortest run that behaves like evidence.
GROUNDING_NGRAM = 5

_TRUE = {"正确", "对", "是", "√", "t", "true", "yes"}
_FALSE = {"错误", "错", "否", "×", "x", "f", "false", "no"}

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _strip_fences(text: str) -> str:
    return _FENCE_RE.sub("", (text or "").strip()).strip()


def _decode(text: str) -> Any:
    """json.loads, with a raw_decode fallback for trailing prose."""
    cleaned = _strip_fences(text)
    try:
        return json.loads(cleaned)
    except (TypeError, ValueError):
        pass
    decoder = json.JSONDecoder()
    starts = [i for i in (cleaned.find("["), cleaned.find("{")) if i >= 0]
    if not starts:
        raise ValueError("no JSON found in model output")
    try:
        data, _end = decoder.raw_decode(cleaned, min(starts))
    except ValueError as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc
    return data


def parse_question_list(text: str) -> list[dict]:
    """Return the question objects in a model response, or raise ValueError."""
    data = _decode(text)
    if isinstance(data, dict):
        for key in ("questions", "items", "data", "result", "results"):
            value = data.get(key)
            if isinstance(value, list):
                data = value
                break
        else:
            data = [data]
    if not isinstance(data, list):
        raise ValueError("expected a JSON array of questions")
    items = [item for item in data if isinstance(item, dict)]
    if not items:
        raise ValueError("empty question array")
    return items


def parse_json_object(text: str) -> dict:
    data = _decode(text)
    if isinstance(data, dict):
        return data
    if isinstance(data, list) and data and isinstance(data[0], dict):
        return data[0]
    raise ValueError("expected a JSON object")


def option_indices(answer: Any, option_count: int) -> list[int]:
    """Public wrapper used by the verification pass."""
    return _indices(answer, option_count)


def _as_list(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _indices(answer: Any, option_count: int) -> list[int]:
    """Option indices from ints, letters ("A"/["A","C"]) or numeric strings."""
    raw: list[int] = []
    saw_letter = False
    for value in _as_list(answer):
        if isinstance(value, bool):
            raw.append(0 if value else 1)
        elif isinstance(value, int):
            raw.append(value)
        elif isinstance(value, float) and value.is_integer():
            raw.append(int(value))
        elif isinstance(value, str):
            s = value.strip()
            parts = re.split(r"[,，、/;；\s]+", s)
            if len(parts) > 1 and all(re.fullmatch(r"[A-Za-z]|\d+", p) for p in parts):
                raw.extend(_indices(parts, option_count))
                saw_letter = saw_letter or any(re.fullmatch(r"[A-Za-z]", p) for p in parts)
            elif re.fullmatch(r"[A-Za-z]", s):
                raw.append(ord(s.upper()) - 65)
                saw_letter = True
            elif re.fullmatch(r"-?\d+", s):
                raw.append(int(s))
            elif s.lower() in _TRUE:
                raw.append(0)
            elif s.lower() in _FALSE:
                raw.append(1)
    # Models sometimes number options from 1.  Shift only numeric answers when
    # some index is exactly ``option_count`` (impossible 0-based, valid
    # 1-based) and none is 0.  "E" on a 4-option question is a genuine error,
    # not a 1-based "D", so letters are never shifted.
    if (
        not saw_letter
        and raw
        and 0 not in raw
        and all(1 <= i <= option_count for i in raw)
        and option_count in raw
    ):
        raw = [i - 1 for i in raw]
    return sorted({i for i in raw if 0 <= i < option_count})


def _judge_index(answer: Any) -> int | None:
    indices = _indices(answer, 2)
    return indices[0] if len(indices) == 1 else None


def _answer_texts(answer: Any) -> list[str]:
    values = [str(v).strip() for v in _as_list(answer) if str(v).strip()]
    if len(values) == 1 and "\n" in values[0]:
        values = [part.strip() for part in values[0].splitlines() if part.strip()]
    seen: list[str] = []
    for value in values:
        if value not in seen:
            seen.append(value)
    return seen[:6]


def _grams(text: str, n: int = 4) -> set[str]:
    text = normalize_cjk(text)
    if not text:
        return set()
    if len(text) <= n:
        return {text}
    return {text[i:i + n] for i in range(len(text) - n + 1)}


def best_chunk(
    probe: str, chunks: list[dict], *, chapter_text_norm: str | None = None
) -> tuple[dict | None, int]:
    """The chunk sharing the most 4-grams with ``probe`` and that score."""
    probe_grams = _grams(probe)
    if not probe_grams:
        return None, 0
    best: dict | None = None
    best_score = 0
    for chunk in chunks:
        score = len(probe_grams & _grams(chunk.get("text") or ""))
        if score > best_score:
            best = chunk
            best_score = score
    if best is None and chapter_text_norm:
        # The probe may split the evidence across two chunks; the caller's
        # chapter-level check already decided grounding, so anchor the first.
        if probe_grams & _grams(chapter_text_norm):
            best = chunks[0] if chunks else None
    return best, best_score


def _chunks_text(chunks: list[dict]) -> str:
    return "\n".join(chunk.get("text") or "" for chunk in chunks)


def _match_knowledge_point(
    raw_id: str,
    raw_name: str,
    allowed: dict[str, dict],
) -> tuple[str, str] | None:
    """Resolve a model's KP label to a canonical inventory entry.

    The id is authoritative; the free-text name is a fallback because models
    sometimes omit the id or paraphrase the name.  Both are matched on the
    same normalization used elsewhere in the graph.
    """
    if raw_id and raw_id in allowed:
        return raw_id, str(allowed[raw_id].get("name") or raw_name)

    name_key = normalize_key(raw_name)
    if name_key:
        for kp_id, info in allowed.items():
            if normalize_key(str(info.get("name") or "")) == name_key:
                return kp_id, str(info.get("name") or raw_name)
    return None


def validate_question(
    raw: dict,
    chunks: list[dict],
    *,
    chapter_title: str = "",
    chapter_text_norm: str | None = None,
    allowed_kps: dict[str, dict] | None = None,
) -> dict | None:
    """Turn one raw model object into a stored question, or return None.

    When ``allowed_kps`` is provided, the question must belong to that
    chapter's knowledge-point inventory; an unknown label means the model
    invented a topic, so the question is dropped rather than stored under a
    fake point.
    """
    if not isinstance(raw, dict):
        return None
    qtype = str(raw.get("type") or "").strip().lower()
    if qtype not in ALLOWED_TYPES:
        return None

    stem = str(raw.get("stem") or "").strip()
    if len(normalize_cjk(stem)) < MIN_STEM_CHARS:
        return None
    explanation = str(raw.get("explanation") or "").strip()
    knowledge_point = str(raw.get("knowledge_point") or "").strip()[:60]
    raw_primary_id = str(raw.get("knowledge_point_id") or "").strip()
    raw_ids = raw.get("knowledge_point_ids")
    if isinstance(raw_ids, str):
        raw_ids = [raw_ids]
    ordered_ids: list[str] = []
    for concept_id in [raw_primary_id] + (
        raw_ids if isinstance(raw_ids, (list, tuple)) else []
    ):
        concept_id = str(concept_id or "").strip()
        if concept_id and concept_id not in ordered_ids:
            ordered_ids.append(concept_id)

    if allowed_kps:
        matched = _match_knowledge_point(
            raw_primary_id, knowledge_point, allowed_kps
        )
        if matched is None:
            return None
        knowledge_point_id, knowledge_point = matched
        knowledge_point_ids = [knowledge_point_id] + [
            cid for cid in ordered_ids
            if cid != knowledge_point_id and cid in allowed_kps
        ][:3]
    else:
        knowledge_point_ids = ordered_ids[:4]
        knowledge_point_id = raw_primary_id or (
            knowledge_point_ids[0] if knowledge_point_ids else ""
        )
    difficulty = str(raw.get("difficulty") or "").strip().lower()
    if difficulty not in ALLOWED_DIFFICULTY:
        difficulty = "medium"

    options: list[str] = []
    answer: list[int] | list[str]
    if qtype in ("single", "multi"):
        options = [
            str(opt).strip() for opt in _as_list(raw.get("options")) if str(opt).strip()
        ]
        if len(options) < 3 or len(set(options)) != len(options):
            return None
        indices = _indices(raw.get("answer"), len(options))
        if qtype == "single" and len(indices) != 1:
            return None
        if qtype == "multi" and len(indices) < 2:
            return None
        answer = indices
    elif qtype == "judge":
        options = ["正确", "错误"]
        index = _judge_index(raw.get("answer"))
        if index is None:
            return None
        answer = [index]
    else:  # fill / short
        answer = _answer_texts(raw.get("answer"))
        if not answer:
            return None

    if qtype in ("single", "multi", "judge"):
        evidence = [stem, explanation, *(options[i] for i in answer if i < len(options))]
    else:
        evidence = [stem, explanation, *[str(a) for a in answer]]
    probe = " ".join(part for part in evidence if part)
    if len(normalize_cjk(probe)) < MIN_STEM_CHARS:
        return None

    chapter_text_norm = (
        chapter_text_norm
        if chapter_text_norm is not None
        else normalize_cjk(_chunks_text(chunks))
    )
    probe_evidence = _grams(probe, GROUNDING_NGRAM) & _grams(
        chapter_text_norm, GROUNDING_NGRAM
    )
    if not probe_evidence:
        return None

    anchor, _score = best_chunk(probe, chunks, chapter_text_norm=chapter_text_norm)
    pages: list[int] = []
    chunk_ids: list[str] = []
    if anchor:
        chunk_ids = [anchor.get("chunk_id") or ""]
        start = int(anchor.get("page_start") or 0)
        end = int(anchor.get("page_end") or start)
        if start > 0:
            pages = [start, max(start, end)]
        chapter_title = chapter_title or anchor.get("chapter_title") or ""

    return {
        "id": "",
        "type": qtype,
        "difficulty": difficulty,
        "stem": stem,
        "options": options,
        "answer": answer,
        "explanation": explanation,
        "knowledge_point": knowledge_point,
        "knowledge_point_id": knowledge_point_id,
        "knowledge_point_ids": knowledge_point_ids,
        "source": {
            "chapter": chapter_title,
            "pages": pages,
            "chunk_ids": chunk_ids,
        },
        "check": "skipped",
        "check_detail": {},
    }


def apply_question_fields(
    question: dict,
    *,
    stem: str | None = None,
    options: list[str] | None = None,
    answer: list[Any] | None = None,
    explanation: str | None = None,
    knowledge_point: str | None = None,
    difficulty: str | None = None,
) -> dict:
    """Apply user-supplied edits to a question, raising ``ValueError`` if invalid.

    The per-question PATCH endpoint and manual-add share this so both enforce
    the same structural rules.  The type is never changed here, and grounding
    is not re-checked — the user edits against source text they can see.
    Any edit resets the model check, since an old verdict may no longer apply.
    """
    edited = dict(question)
    qtype = str(edited.get("type") or "").strip().lower()
    if qtype not in ALLOWED_TYPES:
        raise ValueError("题型无效")

    if stem is not None:
        stem_text = str(stem).strip()
        if not stem_text:
            raise ValueError("题干不能为空")
        edited["stem"] = stem_text
    if explanation is not None:
        edited["explanation"] = str(explanation).strip()
    if knowledge_point is not None:
        edited["knowledge_point"] = str(knowledge_point).strip()[:60]
    if difficulty is not None:
        value = str(difficulty).strip().lower()
        if value not in ALLOWED_DIFFICULTY:
            raise ValueError("难度值无效")
        edited["difficulty"] = value

    if qtype == "judge":
        edited["options"] = ["正确", "错误"]
    elif qtype in ("single", "multi"):
        if options is not None:
            cleaned = [str(opt).strip() for opt in options if str(opt).strip()]
            if len(cleaned) < 3 or len(set(cleaned)) != len(cleaned):
                raise ValueError("单选/多选题至少需要 3 个互不相同的选项")
            edited["options"] = cleaned
        elif len(edited.get("options") or []) < 3:
            raise ValueError("单选/多选题至少需要 3 个互不相同的选项")
    else:  # fill / short carry no options
        edited["options"] = []

    if answer is not None:
        if qtype in ("single", "multi", "judge"):
            edited["answer"] = option_indices(answer, len(edited.get("options") or []))
        else:
            texts = [str(a).strip() for a in answer if str(a).strip()]
            if not texts:
                raise ValueError("填空/简答题至少需要一个答案")
            edited["answer"] = texts[:6]

    if qtype in ("single", "multi", "judge"):
        option_count = len(edited.get("options") or [])
        indices = [i for i in edited.get("answer") or [] if isinstance(i, int)]
        edited["answer"] = sorted({i for i in indices if 0 <= i < option_count})
        if qtype == "single" and len(edited["answer"]) != 1:
            raise ValueError("单选题必须恰好有一个正确选项")
        if qtype == "multi" and len(edited["answer"]) < 2:
            raise ValueError("多选题至少要有两个正确选项")
        if qtype == "judge" and len(edited["answer"]) != 1:
            raise ValueError("判断题必须选择“正确”或“错误”")
    elif not edited.get("answer"):
        raise ValueError("填空/简答题至少需要一个答案")

    edited["check"] = "skipped"
    edited["check_detail"] = {}
    return edited


def next_question_id(questions: list[dict]) -> str:
    """The first unused ``qNN`` id, so manual additions stay addressable."""
    used = {q.get("id") for q in questions if isinstance(q, dict)}
    number = 1
    while f"q{number:02d}" in used:
        number += 1
    return f"q{number:02d}"


def question_grams(text: str) -> set[str]:
    return _grams(text, 3)


def near_duplicate(stem: str, other_stems: list[str], threshold: float = DUPLICATE_THRESHOLD) -> bool:
    """True when a stem overlaps an existing one enough to be the same item."""
    new_grams = question_grams(stem)
    if not new_grams:
        return False
    for other in other_stems:
        other_grams = question_grams(other)
        if not other_grams:
            continue
        union = new_grams | other_grams
        if union and len(new_grams & other_grams) / len(union) >= threshold:
            return True
    return False


def normalize_key(text: str) -> str:
    return normalize_cjk(text or "").casefold()
